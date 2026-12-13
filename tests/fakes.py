"""Offline test doubles: a fake Adzuna HTTP layer and a scripted chat model.

The fake HTTP layer is patched in underneath the REAL `search_jobs` tool, so retries,
normalisation and artifacts are exercised for real. The scripted model implements only
the interface the graph uses: with_structured_output(schema, include_raw=True) and bind_tools().
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from langchain_core.messages import AIMessage, ToolMessage

from scout.schemas import (
    BatchAnalysis, BriefDraft, ClarityAssessment, InsightDraft, PostingAnalysis, SearchPlan,
)


# =========================================================================== fake Adzuna
class FakeResponse:
    def __init__(self, status: int = 200, payload: Optional[dict] = None, headers: Optional[dict] = None):
        self.status_code, self._payload, self.headers = status, payload, headers or {}
        self.text = json.dumps(payload) if payload is not None else ""

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


SKILL_TEXT = [
    "Python, SQL and Postgres required", "Strong SQL, PostgreSQL, Excel", "Power BI, Tableau and SQL",
    "Python, pandas and PostgreSQL experience", "Excel, SQL, stakeholder reporting", "Tableau, Python and Postgres",
]
COMPANIES = 37


class FakeAdzuna:
    """Callable standing in for requests.get against api.adzuna.com."""

    def __init__(self, total: int = 120, script: Optional[list] = None, always: Optional[int] = None,
                 salary_scale: float = 1.0):
        self.total, self.script, self.always, self.scale = total, list(script or []), always, salary_scale
        self.calls: list[dict] = []

    def __call__(self, url, params=None, timeout=None):
        params = dict(params or {})
        page = int(url.rsplit("/", 1)[-1])
        self.calls.append({"url": url, "page": page, "params": params})
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, BaseException):
                raise item
            return FakeResponse(item, {} if item != 200 else None)
        if self.always:
            return FakeResponse(self.always, {})
        what = params.get("what") or params.get("title_only") or ""
        slug = re.sub(r"\W+", "-", what.lower())
        per = int(params.get("results_per_page", 50))
        now = datetime.now(timezone.utc)
        results = []
        for i in range((page - 1) * per, min(page * per, self.total)):
            kind = i % 4
            pay: dict = {}
            if kind == 1:
                pay = {"salary_min": 70_000 * self.scale + i * 100, "salary_max": 90_000 * self.scale + i * 100,
                       "salary_is_predicted": "0"}
            elif kind == 2:
                pay = {"salary_min": 50_000 * self.scale, "salary_max": 60_000 * self.scale, "salary_is_predicted": "1"}
            elif kind == 3 and i % 8 == 3:
                pay = {"salary_min": 40, "salary_max": 50, "salary_is_predicted": "0"}  # hourly, USD-style
            irrelevant = i % 10 == 9
            title = "Sales Executive" if irrelevant else what.title() if i % 3 else f"Senior {what.title()}"
            results.append({
                "id": f"shared-{i}" if i % 5 == 0 else f"{slug}-{i}",
                "title": f"<strong>{title}</strong>",
                "company": {"display_name": f"Company {i % COMPANIES} Inc"},
                "location": {"display_name": "Austin, Texas"},
                "description": SKILL_TEXT[i % len(SKILL_TEXT)] + (" Remote friendly." if i % 7 == 0 else ""),
                "created": (now - timedelta(days=i % 25, hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "contract_time": "full_time", "redirect_url": f"https://example.test/{slug}-{i}", **pay,
            })
        return FakeResponse(200, {"count": self.total, "results": results})


# =========================================================================== scripted model
def extract_json(text: str, marker: str) -> Any:
    start = text.index(marker) + len(marker)
    rest = text[start:].lstrip()
    obj, _ = json.JSONDecoder().raw_decode(rest)
    return obj


def user_text(msgs, marker: str) -> str:
    """The message carrying our data marker (repair attempts append a later message)."""
    for m in reversed(msgs):
        if isinstance(m.content, str) and marker in m.content:
            return m.content
    raise ValueError(f"no message with marker {marker!r}")


class _Structured:
    def __init__(self, llm: "ScriptedLLM", schema, include_raw: bool):
        self.llm, self.schema, self.include_raw = llm, schema, include_raw

    def invoke(self, messages, config=None):
        self.llm.calls[self.schema.__name__] += 1
        try:
            if self.llm.failures.get(self.schema, 0) > 0:
                self.llm.failures[self.schema] -= 1
                raise ValueError("simulated malformed output")
            handler = self.llm.handlers[self.schema]
            parsed = handler(messages)
            parsed = parsed if isinstance(parsed, self.schema) else self.schema.model_validate(parsed)
            res = {"raw": None, "parsed": parsed, "parsing_error": None}
        except Exception as e:
            res = {"raw": None, "parsed": None, "parsing_error": e}
        return res if self.include_raw else res["parsed"]


class _ToolBound:
    def __init__(self, llm: "ScriptedLLM"):
        self.llm = llm

    def invoke(self, messages, config=None):
        self.llm.calls["tool_model"] += 1
        return self.llm.tool_handler(messages)


class ScriptedLLM:
    def __init__(self, name: str = "primary", overrides: Optional[dict] = None, failures: Optional[dict] = None,
                 tool_handler: Optional[Callable] = None):
        self.name = name
        self.calls: Counter = Counter()
        self.failures = dict(failures or {})
        self.handlers = {
            ClarityAssessment: self._assess, SearchPlan: self._plan, BatchAnalysis: self._batch, BriefDraft: self._brief,
        }
        self.handlers.update(overrides or {})
        self.tool_handler = tool_handler or self._fetch

    def with_structured_output(self, schema, include_raw: bool = False, **kw):
        return _Structured(self, schema, include_raw)

    def bind_tools(self, tools, **kw):
        return _ToolBound(self)

    # ---------------------------------------------------------------- Step 2
    def _assess(self, msgs):
        text = user_text(msgs, "CLARIFICATIONS SO FAR (JSON):")
        req = extract_json(text, "REQUEST (JSON):")
        qa = extract_json(text, "CLARIFICATIONS SO FAR (JSON):")
        left = int(re.search(r"rounds_left: (\d+)", text).group(1))
        role, loc = req["role"], req["location"]
        answers = " ".join(q["answer"] for q in qa).lower()
        vague = bool(qa) and any(w in answers for w in ("whatever", "any", "idk", "not sure"))
        if qa and not vague:
            if "software" in answers:
                role = "Software Engineer"
            if "austin" in answers:
                loc = "Austin, Texas"
        ambiguous = (role.strip().lower() in {"engineer", "developer"} and role == req["role"]) or \
                    (loc.strip().lower() == "texas" and loc == req["location"])
        if vague and left > 0:
            ambiguous = True
        low = loc.lower()
        cc = next((c for k, c in {"bangalore": "in", "texas": "us", "austin": "us", "london": "gb",
                                  "tokyo": None}.items() if k in low), None)
        if ambiguous and left > 0:
            return ClarityAssessment(
                is_clear=False, resolved_role=role, resolved_location=loc, country_code=cc,
                ambiguities=["role or location too broad"],
                questions=["Which kind of engineer: software, civil or mechanical?",
                           "Texas-wide, or a specific city such as Austin?"])
        return ClarityAssessment(
            is_clear=True, resolved_role=role, resolved_location=loc, country_code=cc,
            assumptions=(["Assumed the most common interpretation (software, statewide)."] if ambiguous else []))

    # ---------------------------------------------------------------- Step 3
    def _plan(self, msgs):
        text = user_text(msgs, "default target_postings")
        req = extract_json(text, "REQUEST (JSON):")
        cc = re.search(r"country_code: (\w+)", text).group(1)
        role = req["role"]
        return SearchPlan(title_variants=[role, f"Business {role}"], location=req["location"], country_code=cc,
                          max_days_old=30, target_postings=100, rationale="test plan")

    def _fetch(self, msgs):
        plan = extract_json(msgs[1].content, "SEARCH PLAN (JSON):")
        tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
        n = len(tool_msgs)
        if n == 0:
            return AIMessage(content="", tool_calls=[
                {"name": "search_jobs", "id": f"c0-{k}", "type": "tool_call",
                 "args": {"what": v, "where": "WRONG PLACE", "country_code": "gb", "page": 1, "max_days_old": 999}}
                for k, v in enumerate(plan["title_variants"])])
        per_what: dict[str, dict] = {}
        for m in tool_msgs:
            try:
                d = json.loads(m.content)
            except ValueError:
                continue
            if "what" in d and "returned" in d:
                s = per_what.setdefault(d["what"], {"got": 0, "page": 0, "total": d.get("total_available") or 0})
                s["got"] += d["returned"]
                s["page"] = max(s["page"], d["page"])
        fetched = sum(s["got"] for s in per_what.values())
        calls = []
        for k, (what, s) in enumerate(per_what.items()):
            if fetched < plan["target_postings"] and s["got"] < s["total"] and s["got"] > 0:
                calls.append({"name": "search_jobs", "id": f"c{n}-{k}", "type": "tool_call",
                              "args": {"what": what, "page": s["page"] + 1}})
        return AIMessage(content="", tool_calls=calls) if calls else AIMessage(content="DONE")

    # ---------------------------------------------------------------- Step 4
    def _batch(self, msgs):
        text = user_text(msgs, "TARGET ROLE:")
        role = re.search(r"TARGET ROLE: (.*)", text).group(1).strip().lower()
        postings = extract_json(text, "POSTINGS (JSON):")
        keywords = ["python", "sql", "postgresql", "postgres", "power bi", "excel", "tableau", "pandas"]
        items = []
        for p in postings:
            blob = p["text"].lower()
            skills = [k if k != "power bi" else "PowerBI" for k in keywords if k in blob]
            wm = "remote" if "remote" in blob else "unknown"
            rel = role.split()[-1] in p["title"].lower()
            items.append(PostingAnalysis(id=p["id"], relevant=rel, skills=skills, work_mode=wm))
        return BatchAnalysis(items=items)

    # ---------------------------------------------------------------- Step 5
    def _brief(self, msgs):
        text = user_text(msgs, "STATS (JSON):")
        stats = extract_json(text, "STATS (JSON):")
        d, s, e, sk = stats["demand"], stats["salary"], stats["employers"], stats["skills"]
        insights = [InsightDraft(text=f"{d['n_relevant']} relevant postings were analysed.", evidence_key="demand")]
        if e["top"]:
            insights.append(InsightDraft(text=f"{e['top'][0]['name']} is the most active employer with "
                                              f"{e['top'][0]['count']} postings.", evidence_key="employers"))
        if s["disclosure_rate"] is not None:
            insights.append(InsightDraft(
                text=f"{round(s['disclosure_rate'] * 100)}% of postings disclose pay.", evidence_key="pay_disclosure"))
        if s["median"] is not None:
            insights.append(InsightDraft(text=f"Median annual pay is {s['display']['median']}.", evidence_key="salary"))
        for it in sk["top"][:2]:
            insights.append(InsightDraft(
                text=f"{it['skill']} appears in {it['count']} postings.", evidence_key=f"skill:{it['skill']}"))
        while len(insights) < 3:
            insights.append(InsightDraft(text="Evidence is thin.", evidence_key="demand"))
        return BriefDraft(
            summary=f"{d['n_relevant']} relevant postings were found.", insights=insights,
            suggested_title=(d["top_titles"][0]["name"] if d["top_titles"] else "Analyst"),
            lead_skills=[x["skill"] for x in sk["top"][:5]],
            hiring_outlook="Competitive", outlook_reason="Many employers are hiring for the same profile.")


def factory_for(primary: ScriptedLLM, fallback: Optional[ScriptedLLM] = None):
    def factory(name: str):
        return primary if name == "primary" else (fallback or primary)
    return factory
