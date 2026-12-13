"""The Talent Market Scout graph.

intake -> assess_request --(unclear)--> clarify (interrupt) --> assess_request ...
                         --(clear)----> plan_search --(opt.)--> approve_plan (interrupt)
       --> fetch_postings (LLM + search_jobs tool) --> dedupe_filter
       --(too few, <2 retries)--> broaden_search --> fetch_postings
       --(enough or retries used)--> Send x N --> analyse_batch --> aggregate
       --> write_brief --> assemble_brief --> END
Dead ends (unsupported location / no postings) go to empty_brief --> END.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt
from pydantic import ValidationError

from . import fx as fx_module
from . import prompts
from .brief import build_brief, data_warnings, fallback_draft, scrub_draft
from .config import CURRENCY_BY_COUNTRY, SUPPORTED_COUNTRIES, Settings
from .llm import LLMGateway, LLMOutputError, LLMRateLimitError
from .render import render_markdown
from .schemas import (
    QA, BatchAnalysis, BriefDraft, ClarityAssessment, MarketStats, RunNotes, SearchPlan,
)
from .state import ScoutState
from .stats import (
    allowed_evidence_keys, bad_of_phrases, chunk, claims_benchmark, claims_supply, compute_stats, mislabeled_range, number_context, dedupe_postings, heuristic_outlook, is_title_relevant,
    order_and_cap, outlook_signals, unsupported_numbers,
)
from .tools import search_jobs

log = logging.getLogger("scout.graph")

_APPROVE_WORDS = {"approve", "approved", "yes", "y", "ok", "okay", "go", "looks good", "lgtm", "true"}


class BatchInput(TypedDict):
    batch_no: int
    role: str
    location: str
    postings: list[dict]


def _uniq(items: list[str]) -> list[str]:
    return list(dict.fromkeys(i for i in items if i))


def _all_variants(state: ScoutState) -> list[str]:
    out: list[str] = []
    for p in state.get("plan_history", []) or [state.get("plan", {})]:
        out += p.get("title_variants", [])
    return _uniq(out)


def _normalise_answers(raw: Any, questions: list[str]) -> list[str]:
    """Accept a list, a dict keyed by question/index, or one string; return one answer per question."""
    n = len(questions)
    if isinstance(raw, dict):
        return [str(raw.get(q, raw.get(str(i), raw.get(i, "")))) for i, q in enumerate(questions)]
    if isinstance(raw, (list, tuple)):
        ans = [str(a) for a in raw][:n]
        return ans + [""] * (n - len(ans))
    return [str(raw if raw is not None else "")] * n


class ScoutAgent:
    def __init__(self, settings: Optional[Settings] = None, llm_factory: Optional[Callable] = None,
                 tools: Optional[list] = None, fx_lookup: Optional[Callable] = None):
        self.s = settings or Settings.from_env()
        self.gateway = LLMGateway(self.s, llm_factory)
        self.tools = tools or [search_jobs]
        self.fx_lookup = fx_lookup or fx_module.get_rate

    # ===================================================================== Step 1
    def intake(self, state: ScoutState, *, store: Optional[BaseStore] = None):
        raw = state.get("raw_request") or {}

        def s(k):
            v = raw.get(k)
            return v.strip() if isinstance(v, str) and v.strip() else None

        wm = (s("work_mode") or "").lower().replace("-", "").replace(" ", "")
        req = {
            "role": s("role") or "", "location": s("location") or "", "seniority": s("seniority"),
            "work_mode": wm if wm in ("remote", "hybrid", "onsite") else None,
            "currency": (s("currency") or "").upper() or None, "details": s("details"),
        }
        prefs, notes = {}, []
        uid = state.get("user_id")
        if store is not None and uid:
            item = store.get(("scout_prefs", uid), "prefs")
            if item is not None:
                prefs = dict(item.value)
        if not req["currency"] and prefs.get("currency"):
            req["currency"] = prefs["currency"]
            notes.append(f"Reporting pay in {prefs['currency']} (saved preference from an earlier run).")
        return {"request": req, "prefs": prefs, "pref_notes": notes, "clarify_rounds": 0,
                "broaden_count": 0, "assumptions": [], "plan_edited_by_user": False}

    # ===================================================================== Step 2: Request clear?
    def assess_request(self, state: ScoutState):
        req, rounds = state["request"], state.get("clarify_rounds", 0)
        left = max(0, self.s.max_clarify_rounds - rounds)
        qa = state.get("qa_log", [])
        msgs = [SystemMessage(prompts.assess_system()),
                HumanMessage(prompts.assess_user(req, qa, left, state.get("prefs", {})))]
        warnings: list[str] = []
        try:
            a = self.gateway.structured(ClarityAssessment, msgs, label="assess_request")
        except LLMOutputError as e:
            warnings.append(f"Could not assess the request with the model ({e}); falling back to generic questions.")
            have = bool(req["role"] and req["location"])
            a = ClarityAssessment(
                is_clear=have and left == 0, resolved_role=req["role"], resolved_location=req["location"],
                country_code=(state.get("prefs") or {}).get("default_country"),
                questions=[] if left == 0 else [
                    "What exact job title do you want to hire for?",
                    "Which city and country should we search in?"],
                assumptions=["The model was unavailable during intake, so the request was used as written."])

        cc = (a.country_code or "").lower() or None
        if cc not in SUPPORTED_COUNTRIES:
            cc = None
        questions = list(a.questions)
        is_clear = a.is_clear
        if is_clear and cc is None and left > 0:
            is_clear = False
            questions = (questions + [
                "Which country is this location in? Supported: " + ", ".join(SUPPORTED_COUNTRIES.values()) + "."])[:3]
        if not is_clear and not questions and left > 0:
            questions = ["Can you give a more specific job title and location?"]
        assumptions = list(a.assumptions)
        if not is_clear and left == 0:  # out of questions: proceed on assumptions, and say so
            is_clear = True
            assumptions += [f"Proceeded without resolving: {x}" for x in a.ambiguities]
            questions = []

        merged = dict(req)
        merged.update(role=a.resolved_role or req["role"], location=a.resolved_location or req["location"],
                      seniority=a.seniority or req.get("seniority"), work_mode=a.work_mode or req.get("work_mode"))
        out = {"request": merged, "country_code": cc, "is_clear": is_clear, "questions": questions,
               "assumptions": _uniq(assumptions)}
        if warnings:
            out["warnings"] = warnings
        return out

    def route_clarity(self, state: ScoutState) -> str:
        if not state.get("is_clear"):
            return "clarify"
        return "plan_search" if state.get("country_code") else "empty_brief"

    # ===================================================================== Step 2: HITL pause #1
    def clarify(self, state: ScoutState):
        # NOTE: on resume this node re-executes from the top, so keep everything
        # before interrupt() side-effect free.
        qs, rounds = state.get("questions", []), state.get("clarify_rounds", 0)
        answers = interrupt({"type": "clarify", "round": rounds + 1, "questions": qs})
        answers = _normalise_answers(answers, qs)
        return {"qa_log": [{"question": q, "answer": a, "round": rounds + 1} for q, a in zip(qs, answers)],
                "clarify_rounds": rounds + 1}

    # ===================================================================== Step 3: plan
    def plan_search(self, state: ScoutState):
        req, cc = state["request"], state["country_code"]
        msgs = [SystemMessage(prompts.plan_system()),
                HumanMessage(prompts.plan_user(req, state.get("qa_log", []), state.get("assumptions", []),
                                               cc, self.s.default_target_postings))]
        warnings = []
        try:
            plan = self.gateway.structured(SearchPlan, msgs, label="plan_search")
        except LLMOutputError as e:
            warnings.append(f"Search planning failed ({e}); used a basic plan.")
            plan = SearchPlan(title_variants=[req["role"]], location=req["location"], country_code=cc,
                              max_days_old=30, target_postings=self.s.default_target_postings)
        variants = list(plan.title_variants)
        if req["role"].lower() not in [v.lower() for v in variants]:
            variants.insert(0, req["role"])
        plan = plan.model_copy(update={
            "country_code": cc, "title_variants": variants[:8],
            "location": plan.location or req["location"],
            "target_postings": min(plan.target_postings, self.s.max_postings),
            "seniority": plan.seniority or req.get("seniority"), "work_mode": plan.work_mode or req.get("work_mode")})
        out = {"plan": plan.model_dump(), "plan_history": [plan.model_dump()]}
        if warnings:
            out["warnings"] = warnings
        return out

    def route_plan(self, state: ScoutState) -> str:
        return "approve_plan" if state.get("plan_approval") else "fetch_postings"

    # ===================================================================== Step 3: HITL pause #2 (optional)
    def approve_plan(self, state: ScoutState):
        plan = state["plan"]
        decision = interrupt({
            "type": "approve_plan", "plan": plan,
            "help": "Resume with True / 'approve' to accept, or a dict of edits such as "
                    "{'title_variants': [...], 'location': '...', 'max_days_old': 60, 'target_postings': 150}.",
        })
        new, changed, warning = self._apply_plan_decision(plan, decision)
        out: dict = {"plan": new}
        if changed:
            out.update(plan_history=[new], plan_edited_by_user=True)
        if warning:
            out["warnings"] = [warning]
        return out

    def _apply_plan_decision(self, plan: dict, decision: Any) -> tuple[dict, bool, Optional[str]]:
        if decision is True or (isinstance(decision, str) and decision.strip().lower() in _APPROVE_WORDS):
            return plan, False, None
        if isinstance(decision, dict):
            edits = decision.get("plan", decision)
            edits = {k: v for k, v in edits.items() if k in SearchPlan.model_fields and k != "action"}
            if not edits:
                return plan, False, None
            if isinstance(edits.get("title_variants"), str):
                edits["title_variants"] = [t.strip() for t in edits["title_variants"].replace("\n", ",").split(",")]
            try:
                merged = SearchPlan.model_validate({**plan, **edits})
                if merged.country_code not in SUPPORTED_COUNTRIES:
                    raise ValueError(f"unsupported country {merged.country_code}")
            except (ValidationError, ValueError) as e:
                return plan, False, f"The edited plan was invalid ({str(e)[:120]}); kept the original plan."
            new = merged.model_dump()
            return new, new != plan, None
        return plan, False, "The plan response was not understood; kept the original plan."

    # ===================================================================== Step 3: fetch (tool calling)
    def fetch_postings(self, state: ScoutState):
        plan = state["plan"]
        prior = [e["sig"] for e in state.get("fetch_log", [])]
        have = len(state.get("raw_postings", []))
        tools = {t.name: t for t in self.tools}
        seen = set(prior)
        budget = self.s.max_api_calls_per_fetch
        postings: list[dict] = []
        log_entries: list[dict] = []
        errors: list[str] = []
        warnings: list[str] = []
        used = 0

        def run_call(name: str, args: dict, call_id: str) -> ToolMessage:
            nonlocal used
            args = dict(args)
            # The plan is the contract: the model chooses what/which page, not where/when.
            args.update(where=plan["location"], country_code=plan["country_code"],
                        max_days_old=plan["max_days_old"], title_only=plan.get("title_only", True))
            args.setdefault("page", 1)
            args["results_per_page"] = min(int(args.get("results_per_page", 50) or 50), self.s.results_per_page)
            sig = json.dumps({k: args.get(k) for k in ("what", "where", "page", "max_days_old", "title_only")}, sort_keys=True)
            if sig in seen:
                return ToolMessage(content="Duplicate call skipped: already fetched.", tool_call_id=call_id, name=name)
            if used >= budget:
                return ToolMessage(content="API call budget exhausted. Stop and reply DONE.", tool_call_id=call_id, name=name)
            seen.add(sig)
            used += 1
            try:
                msg = tools[name].invoke({"name": name, "args": args, "id": call_id, "type": "tool_call"})
            except Exception as e:  # tools should not raise, but never let one kill the run
                errors.append(f"{name} raised {type(e).__name__}")
                return ToolMessage(content=f"Tool error: {type(e).__name__}", tool_call_id=call_id, name=name, status="error")
            art = msg.artifact if isinstance(getattr(msg, "artifact", None), dict) else {}
            got = art.get("postings", [])
            postings.extend(got)
            if art.get("error"):
                errors.append(art["error"])
            log_entries.append({"sig": sig, "what": args.get("what"), "page": args.get("page"),
                                "returned": len(got), "total_available": art.get("total_available"),
                                "error": art.get("error")})
            return msg

        try:
            if self.gateway.exhausted(self.s.model):
                raise RuntimeError("model quota reached; skipped the tool-calling step")
            model = self.gateway.tool_model(self.tools)
            messages = [SystemMessage(prompts.fetch_system(budget)),
                        HumanMessage(prompts.fetch_user(plan, have, prior))]
            for _ in range(self.s.max_tool_rounds):
                ai = model.invoke(messages)
                messages.append(ai)
                calls = getattr(ai, "tool_calls", None) or []
                if not calls:
                    break
                for tc in calls:
                    if tc["name"] not in tools:
                        messages.append(ToolMessage(content="Unknown tool.", tool_call_id=tc["id"], name=tc["name"]))
                        continue
                    messages.append(run_call(tc["name"], tc.get("args", {}), tc["id"]))
        except Exception as e:
            warnings.append(f"The tool-calling model failed during fetch ({type(e).__name__}: {str(e)[:120]}).")

        if used == 0:  # model produced no usable call: do the obvious searches ourselves
            warnings.append("The model made no search calls, so the plan's title variants were fetched directly.")
            for i, v in enumerate(plan["title_variants"][:4]):
                run_call("search_jobs", {"what": v, "page": 1}, f"direct-{state.get('broaden_count', 0)}-{i}")

        out = {"raw_postings": postings, "fetch_log": log_entries, "api_errors": errors}
        if warnings:
            out["warnings"] = warnings
        return out

    # ===================================================================== Step 3: dedupe + "Enough postings?"
    def dedupe_filter(self, state: ScoutState):
        deduped, removed = dedupe_postings(state.get("raw_postings", []))
        variants = _all_variants(state)
        ordered, over = order_and_cap(deduped, variants, self.s.max_postings)
        heur = sum(1 for p in deduped if is_title_relevant(p.get("title", ""), variants))
        return {"postings": ordered, "dedupe_removed": removed, "over_cap_dropped": over, "heuristic_relevant": heur}

    def route_after_dedupe(self, state: ScoutState):
        if state.get("heuristic_relevant", 0) < self.s.min_postings and state.get("broaden_count", 0) < self.s.max_broadens:
            return "broaden_search"
        postings = state.get("postings", [])
        if not postings:
            return "empty_brief"
        req = state["request"]
        return [Send("analyse_batch", {"batch_no": i, "role": req["role"], "location": req["location"], "postings": b})
                for i, b in enumerate(chunk(postings, self.s.batch_size), 1)]

    def broaden_search(self, state: ScoutState):
        n = state.get("broaden_count", 0) + 1
        old = state["plan"]
        msgs = [SystemMessage(prompts.broaden_system(n)),
                HumanMessage(prompts.broaden_user(old, state["request"], state.get("heuristic_relevant", 0), self.s.min_postings))]
        warnings = []
        try:
            new = self.gateway.structured(SearchPlan, msgs, label=f"broaden_{n}").model_dump()
        except LLMOutputError as e:
            warnings.append(f"Broadening with the model failed ({e}); widened the date window instead.")
            new = dict(old)
        # Code enforces that every retry is genuinely broader and stays on the same country.
        new["country_code"] = old["country_code"]
        new["max_days_old"] = min(90, max(new.get("max_days_old", 0), old["max_days_old"] * (2 if n == 1 else 1.5)))
        new["max_days_old"] = int(new["max_days_old"])
        new["title_variants"] = _uniq(old["title_variants"] + new.get("title_variants", []))[:8]
        if n == 2:
            new["title_only"] = False
        new["target_postings"] = old["target_postings"]
        new["location"] = new.get("location") or old["location"]
        changes = [f"date window {old['max_days_old']} to {new['max_days_old']} days"]
        added = [t for t in new["title_variants"] if t not in old["title_variants"]]
        if added:
            changes.append("added titles " + ", ".join(added))
        if new["location"] != old["location"]:
            changes.append(f"location '{old['location']}' to '{new['location']}'")
        if new["title_only"] != old.get("title_only", True):
            changes.append("matched keywords anywhere in the posting, not only the title")
        note = (f"Round {n}: only {state.get('heuristic_relevant', 0)} relevant postings (wanted {self.s.min_postings}); "
                + "; ".join(changes) + ".")
        out = {"plan": new, "plan_history": [new], "broaden_count": n, "broaden_notes": [note]}
        if warnings:
            out["warnings"] = warnings
        return out

    # ===================================================================== Step 4: map (Send) ...
    def _analyse_once(self, payload: BatchInput, label: str) -> list[dict]:
        """Analyse one batch of postings; returns validated items or raises LLMOutputError."""
        ids = {str(p["id"]) for p in payload["postings"]}
        msgs = [SystemMessage(prompts.analyse_system()),
                HumanMessage(prompts.analyse_user(payload["role"], payload["location"], payload["postings"]))]

        def validate(b: BatchAnalysis):
            got = {str(i.id) for i in b.items} & ids
            if len(got) < 0.5 * len(ids):
                raise ValueError(f"returned {len(got)} valid ids for {len(ids)} postings; return one item per posting id")

        res = self.gateway.structured(BatchAnalysis, msgs, label=label, validate=validate)
        seen, items = set(), []
        for it in res.items:
            iid = str(it.id)
            if iid in ids and iid not in seen:  # ignore invented / repeated ids
                seen.add(iid)
                d = it.model_dump()
                d["id"] = iid
                items.append(d)
        return items

    def _analyse_split(self, payload: BatchInput, label: str, depth: int = 0) -> tuple[list[dict], int]:
        """Try the batch; on failure split it in half and retry each half (max 2 levels deep).

        Returns (items, postings_lost). A smaller request is far more likely to succeed on a small model.
        """
        try:
            return self._analyse_once(payload, label), 0
        except LLMRateLimitError:
            return [], len(payload["postings"])    # splitting cannot help against a quota
        except LLMOutputError:
            posts = payload["postings"]
            if depth >= 2 or len(posts) < 4:
                return [], len(posts)
            mid = len(posts) // 2
            items, lost = [], 0
            for k, half in enumerate((posts[:mid], posts[mid:])):
                it, l = self._analyse_split({**payload, "postings": half}, f"{label}.{k + 1}", depth + 1)
                items += it
                lost += l
            return items, lost

    def analyse_batch(self, payload: BatchInput):
        items, lost = self._analyse_split(payload, f"analyse_batch_{payload['batch_no']}")
        n = len(payload["postings"])
        if lost == n:
            return {"batch_results": [{"batch_no": payload["batch_no"], "ok": False, "items": [],
                                       "error": "analysis failed after retries"}],
                    "warnings": [f"Batch {payload['batch_no']} failed analysis ({n} postings not analysed by the model)."]}
        out = {"batch_results": [{"batch_no": payload["batch_no"], "ok": True, "items": items}]}
        if lost:
            out["warnings"] = [f"Batch {payload['batch_no']}: {lost} of {n} postings could not be analysed even after "
                               "splitting the batch; relevance for those used the title heuristic."]
        return out

    # ===================================================================== ... and reduce
    def aggregate(self, state: ScoutState):
        cc = state["country_code"]
        local = CURRENCY_BY_COUNTRY[cc]
        target = (state["request"].get("currency") or local).upper()
        fx, warnings = None, []
        if target != local:
            fx = self.fx_lookup(local, target)
            if fx is None:
                warnings.append(f"Could not get an exchange rate {local} to {target}; pay is reported in {local}.")
                target = local
        totals = [e.get("total_available") for e in state.get("fetch_log", []) if isinstance(e.get("total_available"), int)]
        stats = compute_stats(
            postings=state.get("postings", []), batch_results=state.get("batch_results", []),
            variants=_all_variants(state), local_currency=local, target_currency=target, fx=fx,
            window_days=state["plan"]["max_days_old"], n_raw=len(state.get("raw_postings", [])),
            n_dupes=state.get("dedupe_removed", 0), n_over_cap=state.get("over_cap_dropped", 0),
            api_total=max(totals) if totals else None)
        out = {"stats": stats.model_dump()}
        if warnings:
            out["warnings"] = warnings
        return out

    def route_after_aggregate(self, state: ScoutState) -> str:
        return "write_brief" if state["stats"]["demand"]["n_relevant"] > 0 else "empty_brief"

    # ===================================================================== Step 5: brief
    def write_brief(self, state: ScoutState):
        stats = MarketStats.model_validate(state["stats"])
        plan, req = state["plan"], state["request"]
        allowed, heur = allowed_evidence_keys(stats), heuristic_outlook(stats)
        notes = data_warnings(stats, seniority=state["request"].get("seniority"), broaden_count=state.get("broaden_count", 0),
                              heuristic_relevant=state.get("heuristic_relevant", 0), settings=self.s)

        last: dict = {}

        def validate(d: BriefDraft):
            last["draft"] = d
            if len(d.insights) < 3:
                raise ValueError("write at least 4 insights")
            bad_keys = [i.evidence_key for i in d.insights if i.evidence_key not in allowed]
            if bad_keys:
                raise ValueError(f"evidence_key values not in ALLOWED_EVIDENCE_KEYS: {bad_keys}")
            text = " ".join([d.summary, d.outlook_reason, d.suggested_title] + [i.text for i in d.insights])
            if claims_supply(text) or claims_benchmark(text):
                raise ValueError("you made a claim about candidate supply, applicants, or a market/industry benchmark. "
                                 "We only see job postings (demand) for this one search; we have no candidate data and "
                                 "no benchmarks. Rewrite those sentences in terms of the postings, employers, pay and "
                                 "skills in STATS only.")
            for piece in [d.summary, d.outlook_reason] + [i.text for i in d.insights]:
                if bad_of_phrases(piece, stats):
                    raise ValueError(f"this comparison does not match the statistics: {bad_of_phrases(piece, stats)} in "
                                     f"{piece!r}. 'X of Y' must be a real count out of its real total from STATS "
                                     "(e.g. '14 of 89 postings disclose pay'). Rewrite or drop the sentence.")
                if mislabeled_range(piece, stats):
                    raise ValueError(f"in {piece!r} the 25th and 75th percentile pay figures are not the full range of "
                                     "salaries. Call them 'the middle 50% of disclosed pay (25th to 75th percentile)'.")
            bad = unsupported_numbers(text, stats, extra=plan)
            if bad:
                where = "; ".join(f"{b} in {number_context(text, b)!r}" for b in bad[:3])
                raise ValueError(f"these numbers are not in STATS: {where}. Rewrite those sentences without them: use "
                                 "only numbers from STATS, copy salary.display strings verbatim, and never "
                                 "compute new numbers (no sums, differences or ratios).")

        msgs = [SystemMessage(prompts.brief_system()),
                HumanMessage(prompts.brief_user(req, plan, stats.model_dump(), outlook_signals(stats), allowed, heur,
                                                state.get("assumptions", []), notes))]
        warnings = []
        try:
            draft = self.gateway.structured(BriefDraft, msgs, label="write_brief", validate=validate,
                                          model_name=self.s.brief_model)
        except LLMOutputError as e:
            if last.get("draft") is not None and len(last["draft"].insights) >= 3:
                # The model wrote a usable brief but kept slipping in untraceable numbers: keep what is
                # verifiable and replace only the offending sentences with statistics-based ones.
                draft, n = scrub_draft(
                    last["draft"], stats, plan, req["role"], req["location"],
                    lambda t: unsupported_numbers(t, stats, extra=plan)
                    or (["unsupported claim"] if claims_supply(t) or claims_benchmark(t) else [])
                    or bad_of_phrases(t, stats) or (["mislabeled range"] if mislabeled_range(t, stats) else []))
                warnings.append(f"{n} sentence(s) in the model's brief had numbers that are not in the statistics or "
                                "made unsupported claims (candidate supply, benchmarks); they were replaced with statistics-based wording.")
            else:
                warnings.append(f"The model could not produce a valid brief ({str(e)[:150]}); a template brief built "
                                "directly from the statistics was used.")
                draft = fallback_draft(stats, plan, req["role"], req["location"])
        out = {"draft": draft.model_dump()}
        if warnings:
            out["warnings"] = warnings
        return out

    def _run_notes(self, state: ScoutState, stats: MarketStats, extra_warnings: list[str]) -> RunNotes:
        ok_items = {str(i["id"]) for r in state.get("batch_results", []) if r.get("ok") for i in r["items"]}
        return RunNotes(
            model=self.s.model,
            questions_asked=[QA(question=q["question"], answer=q["answer"]) for q in state.get("qa_log", [])],
            clarification_rounds=state.get("clarify_rounds", 0),
            assumptions=_uniq(list(state.get("pref_notes", [])) + list(state.get("assumptions", []))),
            search_rounds=1 + state.get("broaden_count", 0), broadening=list(state.get("broaden_notes", [])),
            plan_edited_by_user=bool(state.get("plan_edited_by_user")), final_search_plan=state.get("plan", {}),
            postings_fetched_raw=len(state.get("raw_postings", [])), postings_after_dedupe=stats.demand.n_after_dedupe,
            postings_relevant=stats.demand.n_relevant, postings_analysed_by_llm=len(ok_items),
            batches_total=len(state.get("batch_results", [])),
            batches_failed=sum(1 for r in state.get("batch_results", []) if not r.get("ok")),
            api_errors=_uniq(state.get("api_errors", []))[:8],
            warnings=_uniq(([f"The LLM provider's rate limit or daily token quota for {self.s.model} was reached during "
                             "this run, so parts of this brief use statistics-based wording instead of model analysis. "
                             "Wait for the quota to reset, or set SCOUT_FALLBACK_MODEL to another model."]
                            if self.gateway.quota_hit else [])
                           + list(state.get("warnings", [])) + extra_warnings))

    def assemble_brief(self, state: ScoutState, *, store: Optional[BaseStore] = None):
        stats = MarketStats.model_validate(state["stats"])
        req = state["request"]
        extra = data_warnings(stats, seniority=state["request"].get("seniority"), broaden_count=state.get("broaden_count", 0),
                              heuristic_relevant=state.get("heuristic_relevant", 0), settings=self.s)
        brief = build_brief(role=req["role"], location=req["location"], draft=BriefDraft.model_validate(state["draft"]),
                            stats=stats, settings=self.s, notes=self._run_notes(state, stats, extra))
        uid = state.get("user_id")
        if store is not None and uid:  # long-term memory: remember preferences across runs
            prefs = dict(state.get("prefs") or {})
            prefs["default_country"] = state.get("country_code")
            explicit = (state.get("raw_request") or {}).get("currency")
            if explicit:
                prefs["currency"] = str(explicit).upper()
            store.put(("scout_prefs", uid), "prefs", prefs)
        return {"brief": brief.model_dump(mode="json"), "brief_markdown": render_markdown(brief)}

    def empty_brief(self, state: ScoutState):
        req = state["request"]
        cc = state.get("country_code")
        errs = _uniq(state.get("api_errors", []))
        if not cc:
            status = "unsupported_location"
            summary = ("The location could not be matched to a country the jobs API covers, so no postings were searched. "
                       "Supported countries: " + ", ".join(SUPPORTED_COUNTRIES.values()) + ".")
        elif errs and not state.get("raw_postings"):
            status = "no_data"
            summary = "No postings could be retrieved because the jobs API kept failing: " + "; ".join(errs[:3]) + "."
        else:
            status = "no_data"
            summary = (f"No relevant postings were found for {req['role']} in {req['location']} in the searched window, "
                       f"even after {state.get('broaden_count', 0)} broadening attempt(s). The role may be niche, or the "
                       "location too small for this data source.")
        stats = MarketStats.model_validate(state["stats"]) if state.get("stats") else MarketStats()
        brief = build_brief(role=req["role"], location=req["location"], draft=None, stats=stats, settings=self.s,
                            notes=self._run_notes(state, stats, []), status=status, summary=summary)
        return {"brief": brief.model_dump(mode="json"), "brief_markdown": render_markdown(brief)}

    # ===================================================================== wiring
    def compile(self, checkpointer=None, store: Optional[BaseStore] = None):
        g = StateGraph(ScoutState)
        for name in ("intake", "assess_request", "clarify", "plan_search", "approve_plan", "fetch_postings",
                     "dedupe_filter", "broaden_search", "aggregate", "write_brief", "assemble_brief", "empty_brief"):
            g.add_node(name, getattr(self, name))
        g.add_node("analyse_batch", self.analyse_batch, input_schema=BatchInput)

        g.add_edge(START, "intake")
        g.add_edge("intake", "assess_request")
        g.add_conditional_edges("assess_request", self.route_clarity,
                                {"clarify": "clarify", "plan_search": "plan_search", "empty_brief": "empty_brief"})
        g.add_edge("clarify", "assess_request")                       # loop: re-assess with the answers
        g.add_conditional_edges("plan_search", self.route_plan,
                                {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"})
        g.add_edge("approve_plan", "fetch_postings")
        g.add_edge("fetch_postings", "dedupe_filter")
        g.add_conditional_edges("dedupe_filter", self.route_after_dedupe,
                                ["broaden_search", "analyse_batch", "empty_brief"])
        g.add_edge("broaden_search", "fetch_postings")                # loop: fetch again
        g.add_edge("analyse_batch", "aggregate")                      # join after all Send branches
        g.add_conditional_edges("aggregate", self.route_after_aggregate,
                                {"write_brief": "write_brief", "empty_brief": "empty_brief"})
        g.add_edge("write_brief", "assemble_brief")
        g.add_edge("assemble_brief", END)
        g.add_edge("empty_brief", END)
        return g.compile(checkpointer=checkpointer or MemorySaver(), store=store)


def build_graph(settings: Optional[Settings] = None, llm_factory: Optional[Callable] = None,
                tools: Optional[list] = None, checkpointer=None, store: Optional[BaseStore] = None,
                fx_lookup: Optional[Callable] = None):
    return ScoutAgent(settings, llm_factory, tools, fx_lookup).compile(checkpointer=checkpointer, store=store)
