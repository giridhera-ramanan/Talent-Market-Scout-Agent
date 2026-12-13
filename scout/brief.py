"""Turning stats + the LLM's draft into the final, auditable MarketBrief."""
from __future__ import annotations

from typing import Optional

from .config import Settings
from .schemas import (
    BriefDraft, Insight, InsightDraft, MarketBrief, MarketStats, Recommendations, RunNotes, SalaryBand,
)
from .stats import (
    canonical_skill, confidence_for, heuristic_outlook, money, resolve_evidence,
)


def fallback_draft(stats: MarketStats, plan: dict, role: str, location: str) -> BriefDraft:
    """Deterministic brief used only if the LLM cannot produce a valid one."""
    d, s, e, sk = stats.demand, stats.salary, stats.employers, stats.skills
    insights = [InsightDraft(
        text=f"{d.n_relevant} relevant postings were analysed (from {d.n_after_dedupe} unique postings in the last "
             f"{stats.recency.window_days} days).", evidence_key="demand")]
    if e.top:
        names = ", ".join(f"{x.name} ({x.count})" for x in e.top[:3])
        insights.append(InsightDraft(
            text=f"Most active employers: {names}; {e.n_distinct} distinct employers in total.", evidence_key="employers"))
    if s.disclosure_rate is not None:
        insights.append(InsightDraft(
            text=f"{round(s.disclosure_rate * 100)}% of relevant postings disclose pay ({s.n_disclosed} of {s.n_relevant}).",
            evidence_key="pay_disclosure"))
    if s.median is not None:
        insights.append(InsightDraft(
            text=f"Median annual pay is {s.display['median']}; the middle 50% is {s.display['p25']} to {s.display['p75']}.",
            evidence_key="salary"))
    for it in sk.top[:2]:
        insights.append(InsightDraft(
            text=f"{it.skill} is requested in {it.count} of {sk.n_with_skills} analysed postings.",
            evidence_key=f"skill:{it.skill}"))
    outlook, reason = heuristic_outlook(stats)
    title = d.top_titles[0].name if d.top_titles else (plan.get("title_variants") or [role])[0]
    return BriefDraft(
        summary=f"{d.n_relevant} relevant postings were found for {role} in {location}. "
                f"Pay is disclosed in {round((s.disclosure_rate or 0) * 100)}% of them.",
        insights=insights, suggested_title=title,
        lead_skills=[x.skill for x in sk.top[:6]],
        hiring_outlook=outlook, outlook_reason=reason,
    )


def scrub_draft(draft: BriefDraft, stats: MarketStats, plan: dict, role: str, location: str,
                bad_numbers) -> tuple[BriefDraft, int]:
    """Repair a draft whose only problem is untraceable numbers: drop the offending sentences.

    `bad_numbers(text) -> list` reports untraceable numbers. Insights with a bad number or an unknown
    evidence key are dropped, and any field with a bad number is replaced by the template version.
    Returns (clean_draft, number_of_pieces_replaced).
    """
    from .stats import allowed_evidence_keys

    template = fallback_draft(stats, plan, role, location)
    ok_keys = set(allowed_evidence_keys(stats))
    kept = [i for i in draft.insights if i.evidence_key in ok_keys and not bad_numbers(i.text)]
    replaced = len(draft.insights) - len(kept)
    have = {i.evidence_key for i in kept}
    for t in template.insights:  # top up so the brief still covers demand, employers, pay, skills
        if len(kept) >= 4:
            break
        if t.evidence_key not in have:
            kept.append(t)
            have.add(t.evidence_key)

    def pick(field: str):
        nonlocal replaced
        val = getattr(draft, field)
        if bad_numbers(val):
            replaced += 1
            return getattr(template, field)
        return val

    reason = pick("outlook_reason")
    outlook = template.hiring_outlook if reason != draft.outlook_reason else draft.hiring_outlook  # label goes with its reason
    return draft.model_copy(update={
        "insights": kept, "summary": pick("summary"), "outlook_reason": reason, "hiring_outlook": outlook,
        "suggested_title": pick("suggested_title")}), replaced


def build_brief(*, role: str, location: str, draft: Optional[BriefDraft], stats: MarketStats,
                settings: Settings, notes: RunNotes, status: str = "ok", summary: str = "") -> MarketBrief:
    if status != "ok" or draft is None:
        return MarketBrief(status=status, role=role, location=location, summary=summary,
                           stats=stats, run_notes=notes)

    degraded = stats.skills.batches_failed > 0
    insights: list[Insight] = []
    pay_figures = [v for v in stats.salary.display.values() if v]
    for ins in draft.insights:
        if any(v in ins.text for v in pay_figures) and ins.evidence_key != "salary":
            ins = ins.model_copy(update={"evidence_key": "salary"})  # a pay figure rests on the postings that disclose pay
        ev = resolve_evidence(stats, ins.evidence_key)
        if ev is None:
            continue
        n, sup, kind = ev
        conf, why = confidence_for(n, kind, settings, supporting=sup, degraded=degraded)
        insights.append(Insight(text=ins.text, confidence=conf, postings_count=n, supporting_count=sup,
                                evidence_key=ins.evidence_key, confidence_reason=why))

    # lead skills: only skills actually present in the stats, in the stats' order of popularity
    known = {s.skill.lower(): s.skill for s in stats.skills.top}
    wanted = []
    for raw in draft.lead_skills:
        c = canonical_skill(raw)
        disp = known.get(c[1].lower()) if c else None
        if disp and disp not in wanted:
            wanted.append(disp)
    for s in stats.skills.top:
        if len(wanted) >= 3:
            break
        if s.skill not in wanted:
            wanted.append(s.skill)

    sal = stats.salary
    band, note = None, None
    if sal.n_usable >= settings.medium_n and sal.p25 is not None and sal.p75 is not None:
        band = SalaryBand(currency=sal.currency, low=round(sal.p25, -2), high=round(sal.p75, -2),
                          basis_postings=sal.n_usable)
    else:
        note = (f"Only {sal.n_usable} postings disclose usable pay (need at least {settings.medium_n}); "
                "no reliable band can be given.")

    return MarketBrief(
        status="ok", role=role, location=location, summary=draft.summary, insights=insights,
        recommendations=Recommendations(suggested_title=draft.suggested_title, salary_band=band,
                                        salary_note=note, lead_skills=wanted[:8]),
        hiring_outlook=draft.hiring_outlook, hiring_outlook_reason=draft.outlook_reason,
        stats=stats, run_notes=notes,
    )


def data_warnings(stats: MarketStats, *, broaden_count: int, heuristic_relevant: int, settings: Settings,
                  seniority: Optional[str] = None) -> list[str]:
    w = []
    if seniority:
        w.append(f"Seniority '{seniority}' was requested, but the jobs API cannot filter by seniority, so postings of all "
                 f"levels are included: pay and skill figures are NOT specific to {seniority} roles.")
    if heuristic_relevant < settings.min_postings:
        w.append(f"Only {heuristic_relevant} title-matching postings were found (minimum wanted {settings.min_postings}) "
                 f"after {broaden_count} broadening attempt(s); findings rest on limited data.")
    if stats.demand.n_over_cap_dropped:
        w.append(f"{stats.demand.n_over_cap_dropped} postings beyond the cap of {settings.max_postings} were not analysed.")
    if stats.salary.n_predicted_excluded:
        w.append(f"{stats.salary.n_predicted_excluded} postings carried API-predicted pay; these were NOT counted as "
                 "disclosed and are excluded from pay figures.")
    if stats.salary.n_outliers_dropped:
        w.append(f"{stats.salary.n_outliers_dropped} postings had implausible pay values and were dropped from pay figures.")
    if stats.salary.n_hourly_converted or stats.salary.n_monthly_converted:
        w.append(f"Pay normalised to annual: {stats.salary.n_hourly_converted} hourly and "
                 f"{stats.salary.n_monthly_converted} monthly figures were converted.")
    if stats.skills.batches_failed:
        w.append(f"{stats.skills.batches_failed} analysis batch(es) failed; skills/work-mode figures cover only the "
                 "postings in successful batches, and relevance for the rest used a title-match heuristic.")
    return w
