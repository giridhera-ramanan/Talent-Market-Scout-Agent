"""Markdown rendering of a MarketBrief."""
from __future__ import annotations

from .schemas import MarketBrief
from .stats import money

_BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "🔴 Low"}


def _pct(x) -> str:
    return "n/a" if x is None else f"{round(x * 100)}%"


def render_markdown(b: MarketBrief) -> str:
    n, st = b.run_notes, b.stats
    out = [f"# Talent Market Brief: {b.role}, {b.location}", ""]
    if b.status != "ok":
        out += [f"> **Status: {b.status.replace('_', ' ')}.** No hiring outlook is given because there is not "
                "enough data to support one.", ""]
    if b.hiring_outlook:
        out += [f"**Hiring outlook: {b.hiring_outlook}**: {b.hiring_outlook_reason}",
                "_Inferred from job postings only (demand side); candidate supply is not observed._", ""]
    out += ["## Summary", b.summary, ""]

    if b.status == "ok":
        s = st.salary
        out += ["## Key numbers", "| Metric | Value |", "|---|---|",
                f"| Relevant postings analysed | {st.demand.n_relevant} (of {st.demand.n_after_dedupe} unique, "
                f"{st.demand.n_fetched_raw} fetched) |"]
        if st.demand.api_total_available is not None:
            out.append(f"| Listings matching the search (API-reported) | {st.demand.api_total_available} |")
        if st.recency.median_age_days is not None:
            out.append(f"| Median posting age | {st.recency.median_age_days} days "
                       f"({_pct(st.recency.share_within_7d)} posted in the last 7 days) |")
        if st.employers.top:
            top = ", ".join(f"{e.name} ({e.count})" for e in st.employers.top[:5])
            out.append(f"| Top hiring employers | {top} |")
        out.append(f"| Postings disclosing pay | {_pct(s.disclosure_rate)} ({s.n_disclosed} of {s.n_relevant}); "
                   f"{s.n_usable} usable |")
        if s.median is not None:
            out.append(f"| Pay, annual {s.currency} | median {s.display['median']}; middle 50% "
                       f"{s.display['p25']} to {s.display['p75']} |")
        out.append("")

        out += ["## Insights", "| Finding | Confidence | Postings behind it |", "|---|---|---|"]
        for i in b.insights:
            sup = f" ({i.supporting_count} show it)" if i.supporting_count is not None else ""
            out.append(f"| {i.text} | {_BADGE[i.confidence]} | {i.postings_count}{sup} |")
        out.append("")

        r = b.recommendations
        if r:
            out += ["## Recommendations", f"- **Job title:** {r.suggested_title}"]
            if r.salary_band:
                sb = r.salary_band
                out.append(f"- **Salary band (annual):** {money(sb.low, sb.currency)} to {money(sb.high, sb.currency)} "
                           f"(based on {sb.basis_postings} postings that disclose pay)")
            elif r.salary_note:
                out.append(f"- **Salary band:** {r.salary_note}")
            if r.lead_skills:
                out.append(f"- **Lead the job description with:** {', '.join(r.lead_skills)}")
            out.append("")

    out += ["## Run notes"]
    if n.questions_asked:
        out.append("**Questions asked and answers given**")
        out += [f"- Q: {q.question}  \n  A: {q.answer or '(no answer)'}" for q in n.questions_asked]
    else:
        out.append("- No clarifying questions were needed.")
    out += [
        f"- Postings: {n.postings_fetched_raw} fetched, {n.postings_after_dedupe} after de-duplication, "
        f"{n.postings_relevant} judged relevant; {n.postings_analysed_by_llm} analysed by the LLM "
        f"in {n.batches_total} batch(es) ({n.batches_failed} failed).",
        f"- Search rounds: {n.search_rounds}"
        + (" (plan edited by the user)" if n.plan_edited_by_user else ""),
    ]
    out += [f"- Broadening: {x}" for x in n.broadening]
    out += [f"- Assumption: {a}" for a in n.assumptions]
    out += [f"- Warning: {w}" for w in n.warnings]
    if n.api_errors:
        out.append(f"- Jobs API errors seen: {'; '.join(n.api_errors[:5])}")
    if st.salary.fx:
        fx = st.salary.fx
        out.append(f"- Pay converted {fx['from']} to {fx['to']} at {fx['rate']} ({fx.get('date')}, {fx.get('source')}).")
    out += ["", f"_Generated {b.generated_at}{' with ' + n.model if n.model else ''}._"]
    return "\n".join(out)
