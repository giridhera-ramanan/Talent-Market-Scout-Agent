import math

import pytest
from langgraph.types import Command

from scout.runner import drive, make_config, make_input, pending_interrupt
from scout.schemas import BriefDraft, InsightDraft, MarketBrief, SearchPlan
from tests.fakes import FakeAdzuna, ScriptedLLM, extract_json


def run(graph, role, location, responder=lambda p: "approve", **kw):
    cfg = make_config("t-" + role + location)
    out, pauses = drive(graph, make_input(role, location, **kw), cfg, responder)
    return out, pauses, cfg


def brief_of(out) -> MarketBrief:
    return MarketBrief.model_validate(out["brief"])


# ============================================================ clear request: no pause
def test_clear_request_goes_straight_through(build):
    graph, llm, fake = build(total=120)
    out, pauses, cfg = run(graph, "Data Analyst", "Austin, Texas")
    assert pauses == [] and pending_interrupt(out) is None
    b = brief_of(out)
    assert b.status == "ok" and b.hiring_outlook in ("Favourable", "Competitive", "Hard to fill")
    assert b.run_notes.questions_asked == [] and b.run_notes.clarification_rounds == 0
    assert out["brief_markdown"].startswith("# Talent Market Brief")
    assert b.recommendations.suggested_title and b.recommendations.lead_skills


def test_numbers_trace_back_to_postings(build):
    graph, _, fake = build(total=120)
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b, st = brief_of(out), brief_of(out).stats
    raw, uniq = len(out["raw_postings"]), len(out["postings"])
    assert st.demand.n_fetched_raw == raw and st.demand.n_after_dedupe == uniq <= raw
    assert 0 < st.demand.n_relevant <= uniq
    # every insight carries a tag and the number of postings behind it
    assert b.insights and all(i.confidence in ("High", "Medium", "Low") and i.postings_count >= 0 for i in b.insights)
    # spelling variants merged: Postgres + PostgreSQL are one skill, counted at most once per posting
    names = [s.skill for s in st.skills.top]
    assert "PostgreSQL" in names and "Postgres" not in names
    assert all(s.count <= st.skills.n_with_skills for s in st.skills.top)
    # predicted pay is not a disclosure; hourly pay was annualised
    assert st.salary.n_predicted_excluded > 0 and st.salary.n_hourly_converted > 0
    assert st.salary.n_usable <= st.salary.n_disclosed <= st.demand.n_relevant
    assert st.salary.median and st.salary.p25 <= st.salary.median <= st.salary.p75


def test_model_chooses_calls_but_plan_constrains_them(build):
    """The fake model asks for WRONG PLACE / gb / 999 days; the node must pin those to the plan."""
    graph, _, fake = build(total=60)
    run(graph, "Data Analyst", "Austin, Texas")
    assert fake.calls
    for c in fake.calls:
        assert c["params"]["where"] == "Austin, Texas" and "/us/" in c["url"] and c["params"]["max_days_old"] == 30


# ============================================================ pause 1: clarify
def test_ambiguous_request_pauses_then_resumes_on_same_thread(build):
    graph, llm, _ = build(total=120)
    cfg = make_config("thread-A")
    first = graph.invoke(make_input("Engineer", "Texas"), cfg)
    payload = pending_interrupt(first)
    assert payload["type"] == "clarify" and 1 <= len(payload["questions"]) <= 3
    # state is parked at the clarify node on this thread, nothing was fetched yet
    snap = graph.get_state(cfg)
    assert snap.next == ("clarify",) and not snap.values.get("raw_postings")
    assert llm.calls["tool_model"] == 0

    done = graph.invoke(Command(resume=["Software engineer", "Austin"]), cfg)
    assert pending_interrupt(done) is None
    b = brief_of(done)
    assert b.role == "Software Engineer" and b.location == "Austin, Texas"
    assert [q.answer for q in b.run_notes.questions_asked] == ["Software engineer", "Austin"]
    assert b.run_notes.clarification_rounds == 1 and b.status == "ok"


def test_resume_accepts_a_single_string_or_dict(build):
    graph, _, _ = build(total=60)
    cfg = make_config("thread-B")
    p = pending_interrupt(graph.invoke(make_input("Engineer", "Texas"), cfg))
    done = graph.invoke(Command(resume={p["questions"][0]: "software", p["questions"][1]: "Austin"}), cfg)
    assert brief_of(done).role == "Software Engineer"


def test_vague_answers_do_not_loop_forever(build):
    graph, llm, _ = build(total=60)
    out, pauses, _ = run(graph, "Engineer", "Texas", responder=lambda p: "whatever")
    assert len(pauses) == 2                         # max_clarify_rounds
    b = brief_of(out)
    assert b.status == "ok" and b.run_notes.clarification_rounds == 2
    assert any("most common interpretation" in a or "Proceeded" in a for a in b.run_notes.assumptions)


def test_unsupported_location_ends_gracefully(build):
    graph, _, fake = build(total=60)
    out, pauses, _ = run(graph, "Data Analyst", "Tokyo", responder=lambda p: "Tokyo")
    b = brief_of(out)
    assert b.status == "unsupported_location" and b.hiring_outlook is None
    assert not fake.calls and "supported" in b.summary.lower()


# ============================================================ pause 2: plan approval
def test_plan_pause_allows_editing(build):
    graph, _, fake = build(total=60)
    cfg = make_config("thread-C")
    first = graph.invoke(make_input("Data Analyst", "Austin, Texas", plan_approval=True), cfg)
    payload = pending_interrupt(first)
    assert payload["type"] == "approve_plan" and payload["plan"]["max_days_old"] == 30
    assert graph.get_state(cfg).next == ("approve_plan",) and not fake.calls   # nothing fetched before approval
    done = graph.invoke(Command(resume={"max_days_old": 60, "title_variants": "Data Analyst, BI Analyst"}), cfg)
    b = brief_of(done)
    assert b.run_notes.plan_edited_by_user and b.run_notes.final_search_plan["max_days_old"] == 60
    assert {c["params"]["max_days_old"] for c in fake.calls} == {60}
    assert {c["params"].get("title_only") for c in fake.calls} == {"Data Analyst", "BI Analyst"}


def test_plan_approve_and_invalid_edit(build):
    graph, _, _ = build(total=60)
    out, pauses, _ = run(graph, "Data Analyst", "Austin, Texas", plan_approval=True, responder=lambda p: "approve")
    assert not brief_of(out).run_notes.plan_edited_by_user
    graph2, _, _ = build(total=60)
    out2, _, _ = run(graph2, "Data Analyst", "Austin, Texas", plan_approval=True,
                     responder=lambda p: {"country_code": "jp"})
    b = brief_of(out2)
    assert not b.run_notes.plan_edited_by_user and any("invalid" in w for w in b.run_notes.warnings)


# ============================================================ "Enough postings?" retry loop
def test_too_few_postings_broadens_twice_then_continues(build):
    graph, _, fake = build(total=12)
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    assert out["broaden_count"] == 2 and b.run_notes.search_rounds == 3 and len(b.run_notes.broadening) == 2
    assert b.status == "ok" and any("limited data" in w for w in b.run_notes.warnings)
    days = [p["max_days_old"] for p in out["plan_history"]]
    assert days == sorted(days) and days[-1] > days[0]                     # each retry is broader
    assert out["plan_history"][-1]["title_only"] is False
    assert "Round 1" in b.run_notes.broadening[0]


def test_enough_postings_means_no_broadening(build):
    graph, _, _ = build(total=120)
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    assert out["broaden_count"] == 0


def test_no_postings_at_all_gives_no_data_brief(build):
    graph, _, _ = build(total=0)
    out, _, _ = run(graph, "Quantum Gardener", "Austin, Texas")
    b = brief_of(out)
    assert b.status == "no_data" and b.hiring_outlook is None and b.insights == []
    assert b.run_notes.search_rounds == 3 and "No relevant postings" in b.summary
    assert "no_data" in out["brief_markdown"].replace(" ", "_") or "no data" in out["brief_markdown"]


# ============================================================ >200 postings: batches via Send
def test_large_result_sets_are_batched_and_merged(build):
    def big_plan(msgs):
        return SearchPlan(title_variants=["Data Analyst", "Business Data Analyst", "Reporting Analyst"],
                          location="Austin, Texas", country_code="us", max_days_old=30, target_postings=600)

    llm = ScriptedLLM("primary", overrides={SearchPlan: big_plan})
    graph, llm, fake = build(total=700, llm=llm)
    cfg = make_config("big")
    out, _ = drive(graph, make_input("Data Analyst", "Austin, Texas"), cfg, lambda p: "approve")
    n = len(out["postings"])
    assert n > 200
    assert llm.calls["BatchAnalysis"] == math.ceil(n / 40) > 5
    assert len(out["batch_results"]) == math.ceil(n / 40)
    b = brief_of(out)
    analysed = sum(len(r["items"]) for r in out["batch_results"])
    assert analysed == n == b.run_notes.postings_analysed_by_llm and b.run_notes.batches_failed == 0
    ids = [i["id"] for r in out["batch_results"] for i in r["items"]]
    assert len(ids) == len(set(ids))                                        # no posting analysed twice
    assert b.stats.skills.top[0].count <= b.stats.skills.n_with_skills <= b.stats.demand.n_relevant
    assert len(fake.calls) <= 8                                             # API budget respected


def test_failed_batch_degrades_instead_of_crashing(build):
    def bad_batch(msgs):
        raise ValueError("model broke")

    from scout.schemas import BatchAnalysis
    llm = ScriptedLLM("primary", overrides={BatchAnalysis: bad_batch})
    graph, _, _ = build(total=60, llm=llm)
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    assert b.status == "ok" and b.run_notes.batches_failed >= 1 and b.stats.skills.n_with_skills == 0
    assert b.stats.demand.n_relevant > 0                                    # title heuristic kept demand numbers
    assert any("batch" in w.lower() for w in b.run_notes.warnings)


# ============================================================ jobs API failures
def test_api_down_returns_explanatory_brief(build):
    graph, _, fake = build(adzuna=FakeAdzuna(always=500))
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    assert b.status == "no_data" and "failing" in b.summary and b.run_notes.api_errors
    assert b.run_notes.search_rounds == 3


def test_transient_rate_limit_recovers(build):
    graph, _, fake = build(adzuna=FakeAdzuna(total=60, script=[429, 429]))
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    assert brief_of(out).status == "ok"


def test_model_that_makes_no_tool_calls_still_gets_data(build):
    from langchain_core.messages import AIMessage
    llm = ScriptedLLM("primary", tool_handler=lambda msgs: AIMessage(content="DONE"))
    graph, _, fake = build(total=60, llm=llm)
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    assert b.status == "ok" and any("directly" in w for w in b.run_notes.warnings)


# ============================================================ malformed LLM output
def test_repair_attempt_recovers(build):
    llm = ScriptedLLM("primary", failures={BriefDraft: 1})
    graph, llm, _ = build(total=60, llm=llm)
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    assert brief_of(out).status == "ok" and llm.calls["BriefDraft"] == 2
    assert not any("template" in w for w in brief_of(out).run_notes.warnings)


def test_fallback_model_is_used_when_primary_keeps_failing(build):
    primary = ScriptedLLM("primary", failures={BriefDraft: 99})
    fallback = ScriptedLLM("fallback")
    graph, primary, _ = build(total=60, llm=primary, fallback=fallback)
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    assert primary.calls["BriefDraft"] == 2 and fallback.calls["BriefDraft"] == 1
    assert not any("template" in w for w in brief_of(out).run_notes.warnings)


def test_template_brief_when_every_model_fails(build):
    llm = ScriptedLLM("primary", failures={BriefDraft: 99})
    graph, _, _ = build(total=60, llm=llm, fallback=ScriptedLLM("fallback", failures={BriefDraft: 99}))
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    assert b.status == "ok" and b.hiring_outlook and any("template" in w for w in b.run_notes.warnings)


def test_hallucinated_numbers_are_rejected_and_repaired(build):
    state = {"n": 0}
    base = ScriptedLLM("x")

    def sometimes_hallucinate(msgs):
        state["n"] += 1
        d = base._brief(msgs)
        if state["n"] == 1:
            d.summary = "There are 48,213 open roles and pay averages 12.5 LPA."
        return d

    llm = ScriptedLLM("primary", overrides={BriefDraft: sometimes_hallucinate})
    graph, _, _ = build(total=60, llm=llm)
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    assert state["n"] == 2 and "48,213" not in b.summary


def test_unknown_evidence_key_is_rejected(build):
    state = {"n": 0}
    base = ScriptedLLM("x")

    def bad_key(msgs):
        state["n"] += 1
        d = base._brief(msgs)
        if state["n"] == 1:
            d.insights[0] = InsightDraft(text="Made-up claim.", evidence_key="candidate_supply")
        return d

    graph, _, _ = build(total=60, llm=ScriptedLLM("primary", overrides={BriefDraft: bad_key}))
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    assert state["n"] == 2 and all(i.evidence_key != "candidate_supply" for i in brief_of(out).insights)


# ============================================================ confidence + outlook rules
def test_thin_evidence_is_tagged_low(build):
    graph, _, _ = build(total=8)
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    assert all(i.confidence == "Low" for i in b.insights if i.postings_count < 10)
    assert b.recommendations.salary_band is None and "reliable band" in b.recommendations.salary_note


def test_rich_evidence_can_be_high(build):
    graph, _, _ = build(total=200)
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    demand = next(i for i in b.insights if i.evidence_key == "demand")
    assert demand.confidence == "High" and demand.postings_count == b.stats.demand.n_relevant
    skills = [i for i in b.insights if i.evidence_key.startswith("skill:")]
    assert skills and all(i.confidence != "High" for i in skills)         # snippet cap
    assert b.recommendations.salary_band and b.recommendations.salary_band.low < b.recommendations.salary_band.high


# ============================================================ long-term memory + currency
def test_store_remembers_currency_across_runs(build, memory_store):
    fx = lambda base, target: {"from": base, "to": target, "rate": 1.25, "date": "2026-12-11", "source": "test"}
    graph, _, _ = build(total=60, store=memory_store, fx_lookup=fx)
    out1, _, _ = run(graph, "Data Analyst", "London", user_id="u1", currency="usd")
    b1 = brief_of(out1)
    assert b1.stats.salary.currency == "USD" and b1.stats.salary.fx["rate"] == 1.25
    assert memory_store.get(("scout_prefs", "u1"), "prefs").value["currency"] == "USD"

    graph2, _, _ = build(total=60, store=memory_store, fx_lookup=fx)           # brand-new thread, same user
    out2, _, _ = run(graph2, "Data Analyst", "London", user_id="u1")
    b2 = brief_of(out2)
    assert b2.stats.salary.currency == "USD" and any("saved preference" in a for a in b2.run_notes.assumptions)
    graph3, _, _ = build(total=60, store=memory_store, fx_lookup=fx)           # different user: nothing remembered
    out3, _, _ = run(graph3, "Data Analyst", "London", user_id="u2")
    assert brief_of(out3).stats.salary.currency == "GBP"


def test_failed_fx_lookup_falls_back_to_local_currency(build):
    graph, _, _ = build(total=60, fx_lookup=lambda b, t: None)
    out, _, _ = run(graph, "Data Analyst", "London", currency="USD")
    b = brief_of(out)
    assert b.stats.salary.currency == "GBP" and any("exchange rate" in w for w in b.run_notes.warnings)


def test_markdown_contains_required_sections(build):
    graph, _, _ = build(total=120)
    out, _, _ = run(graph, "Engineer", "Texas", responder=lambda p: ["software", "Austin"])
    md = out["brief_markdown"]
    for section in ("## Summary", "## Insights", "## Recommendations", "## Run notes", "Hiring outlook:",
                    "Questions asked and answers given"):
        assert section in md


# ============================================================ split-on-failure + key-aware fallback
def test_failed_batch_is_split_and_recovered(build):
    """A model that chokes on big batches but handles small ones must still yield full analysis."""
    from scout.schemas import BatchAnalysis
    base = ScriptedLLM("x")

    def picky(msgs):
        postings = extract_json(msgs[1].content if "POSTINGS (JSON):" in msgs[1].content else msgs[-1].content,
                                "POSTINGS (JSON):")
        if len(postings) > 15:
            raise ValueError("too long for me")
        return base._batch(msgs)

    llm = ScriptedLLM("primary", overrides={BatchAnalysis: picky})
    graph, _, _ = build(total=120, llm=llm)
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    assert b.run_notes.batches_failed == 0
    analysed = sum(len(r["items"]) for r in out["batch_results"])
    assert analysed == len(out["postings"])                       # nothing lost after splitting


def test_fallback_dropped_when_its_key_is_missing(monkeypatch):
    from scout.config import Settings
    monkeypatch.setenv("SCOUT_FALLBACK_MODEL", "anthropic:claude-haiku-5-5")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert Settings.from_env().fallback_model is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert Settings.from_env().fallback_model == "anthropic:claude-haiku-5-5"


def test_bad_numbers_are_scrubbed_not_the_whole_brief(build):
    base = ScriptedLLM("x")

    def always_one_bad_sentence(msgs):
        d = base._brief(msgs)
        d.insights.append(InsightDraft(text="Demand grew 73.9% last quarter.", evidence_key="demand"))
        return d

    graph, _, _ = build(total=60, llm=ScriptedLLM("primary", overrides={BriefDraft: always_one_bad_sentence}))
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    assert all("73.9" not in i.text for i in b.insights) and len(b.insights) >= 4
    assert any("replaced" in w for w in b.run_notes.warnings)
    assert not any("template brief" in w for w in b.run_notes.warnings)     # model's good sentences were kept


def test_salvage_json_from_groq_error_body():
    from scout.llm import salvage_from_error
    from scout.schemas import BatchAnalysis

    class Err(Exception):
        def __init__(self, text):
            self.body = {"error": {"code": "tool_use_failed", "failed_generation": text}}

    fenced = '```json\n[{"id": "1", "relevant": true, "skills": ["SQL"]}, {"id": "2", "relevant": false}]\n```'
    assert [i.id for i in salvage_from_error(Err(fenced), BatchAnalysis).items] == ["1", "2"]
    wrapped = '{"name": "BatchAnalysis", "arguments": {"items": [{"id": "9", "relevant": true}]}}'
    assert salvage_from_error(Err(wrapped), BatchAnalysis).items[0].id == "9"
    assert salvage_from_error(Err(""), BatchAnalysis) is None
    assert salvage_from_error(Err("max completion tokens reached before generating a valid document"), BatchAnalysis) is None
    assert salvage_from_error(ValueError("no body"), BatchAnalysis) is None


def test_supply_claims_are_rejected_then_scrubbed(build):
    base = ScriptedLLM("x")

    def claims(msgs):
        d = base._brief(msgs)
        d.hiring_outlook, d.outlook_reason = "Favourable", "Many employers suggest a healthy supply of candidates."
        return d

    graph, _, _ = build(total=60, llm=ScriptedLLM("primary", overrides={BriefDraft: claims}))
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    assert "healthy supply" not in b.hiring_outlook_reason and b.hiring_outlook_reason.startswith("Signals:") or \
        "No strong demand-side" in b.hiring_outlook_reason
    assert "candidate supply is not observed" in out["brief_markdown"]


def test_pay_figure_in_an_insight_gets_salary_confidence(build):
    base = ScriptedLLM("x")

    def mixed(msgs):
        d = base._brief(msgs)
        stats = extract_json(msgs[-1].content, "STATS (JSON):")
        med = stats["salary"]["display"]["median"]
        d.insights[0] = InsightDraft(text=f"Pay is rarely disclosed, but the median is {med}.", evidence_key="pay_disclosure")
        return d

    graph, _, _ = build(total=60, llm=ScriptedLLM("primary", overrides={BriefDraft: mixed}))
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    ins = next(i for i in b.insights if "rarely disclosed" in i.text)
    assert ins.evidence_key == "salary" and ins.postings_count == b.stats.salary.n_usable


def test_cli_writes_utf8_on_any_platform(tmp_path):
    import os, subprocess, sys, json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "r"
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}  # simulate a Windows console
    r = subprocess.run([sys.executable, "run_cli.py", "--role", "Data Analyst", "--location", "London", "--demo",
                        "--currency", "INR", "--out", str(out)], cwd=root, capture_output=True, text=True, encoding="utf-8", env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "₹" in (out / "brief.md").read_text(encoding="utf-8")


# ============================================================ rate limits / quota
RATE_MSG = ("Error code: 429 - Rate limit reached for model `x` on tokens per day (TPD): Limit 200000, Used 199999. "
            "Please try again in {wait}.")


def test_quota_exhaustion_stops_calling_the_model(build):
    from scout.schemas import BatchAnalysis
    base = ScriptedLLM("x")

    def limited(msgs):
        raise ValueError(RATE_MSG.format(wait="14m30.5s"))

    llm = ScriptedLLM("primary", overrides={BatchAnalysis: limited, BriefDraft: limited})
    graph, llm, _ = build(total=60, llm=llm)
    out, _ = drive(graph, make_input("Data Analyst", "Austin, Texas"), make_config("q", max_concurrency=1), lambda p: "approve")
    b = brief_of(out)
    # one call each to the primary and the fallback model, then both are blocked: no repair retries,
    # no batch splitting, and no calls at all for the remaining batches or the brief
    assert llm.calls["BatchAnalysis"] == 2 and llm.calls["BriefDraft"] == 0
    assert b.status == "ok" and b.hiring_outlook and b.run_notes.batches_failed >= 1
    assert any("quota" in w for w in b.run_notes.warnings)


def test_short_rate_limit_waits_and_retries(build, monkeypatch):
    from scout.schemas import BatchAnalysis
    base, state, slept = ScriptedLLM("x"), {"n": 0}, []
    monkeypatch.setattr("scout.llm.time.sleep", lambda s: slept.append(s))

    def once_limited(msgs):
        state["n"] += 1
        if state["n"] == 1:
            raise ValueError(RATE_MSG.format(wait="2.5s"))
        return base._batch(msgs)

    graph, _, _ = build(total=30, llm=ScriptedLLM("primary", overrides={BatchAnalysis: once_limited}))
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    assert slept and 3 <= slept[0] <= 4 and brief_of(out).run_notes.batches_failed == 0


def test_rate_limit_hint_parsing():
    from scout.llm import retry_after_seconds
    assert retry_after_seconds(ValueError("try again in 7m49.584s.")) == 7 * 60 + 49.584
    assert retry_after_seconds(ValueError("try again in 1m0.04s")) == 60.04
    assert retry_after_seconds(ValueError("Please try again in 14.5s")) == 14.5
    assert retry_after_seconds(ValueError("try again in 1h2m3s")) == 3723
    assert retry_after_seconds(ValueError("no hint")) is None


def test_requested_seniority_is_flagged_as_not_filterable(build):
    graph, _, _ = build(total=60)
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas", seniority="entry")
    b = brief_of(out)
    assert any("NOT specific to entry" in w for w in b.run_notes.warnings)


def test_benchmark_claims_are_removed_from_the_brief(build):
    base = ScriptedLLM("x")

    def benchmarky(msgs):
        d = base._brief(msgs)
        d.insights[1] = InsightDraft(text="Pay disclosure is below the median rate across the market.", evidence_key="pay_disclosure")
        return d

    graph, _, _ = build(total=60, llm=ScriptedLLM("primary", overrides={BriefDraft: benchmarky}))
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    b = brief_of(out)
    assert all("across the market" not in i.text for i in b.insights) and len(b.insights) >= 4


def test_brief_model_is_used_for_the_brief_only(build):
    from scout.config import Settings
    brief_llm = ScriptedLLM("brief")
    main = ScriptedLLM("primary")
    st = Settings(model="primary", fallback_model=None, brief_model="strong", min_postings=30, batch_size=40,
                  http_retries=3, backoff_base=1.0)

    def factory(name):
        return brief_llm if name == "strong" else main

    from scout.graph import ScoutAgent
    import scout.tools as tools_mod
    from tests.fakes import FakeAdzuna
    from langgraph.checkpoint.memory import MemorySaver
    tools_mod.requests.get = FakeAdzuna(total=60)
    graph = ScoutAgent(st, factory).compile(checkpointer=MemorySaver())
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    assert brief_of(out).status == "ok"
    assert brief_llm.calls["BriefDraft"] == 1 and brief_llm.calls["BatchAnalysis"] == 0
    assert main.calls["BriefDraft"] == 0 and main.calls["BatchAnalysis"] > 0


def test_nonsense_of_phrase_and_range_label_are_scrubbed(build):
    base = ScriptedLLM("x")

    def sloppy(msgs):
        d = base._brief(msgs)
        stats = extract_json(msgs[-1].content, "STATS (JSON):")
        disp = stats["salary"]["display"]
        d.insights[1] = InsightDraft(text="Only 11 of the top 10 employers post often.", evidence_key="employers")
        d.insights[2] = InsightDraft(text=f"Salaries range from {disp['p25']} to {disp['p75']}.", evidence_key="salary")
        return d

    graph, _, _ = build(total=120, llm=ScriptedLLM("primary", overrides={BriefDraft: sloppy}))
    out, _, _ = run(graph, "Data Analyst", "Austin, Texas")
    texts = " ".join(i.text for i in brief_of(out).insights)
    assert "11 of the top 10" not in texts and "Salaries range from" not in texts
