"""Prompts. Each embeds its data after a fixed marker ("REQUEST (JSON):" etc.)."""
from __future__ import annotations

import json
from typing import Optional

from .config import SUPPORTED_COUNTRIES


def j(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


# --------------------------------------------------------------------------- Step 2
def assess_system() -> str:
    countries = ", ".join(f"{k} ({v})" for k, v in SUPPORTED_COUNTRIES.items())
    return f"""You are the intake step of a talent-market scouting agent. You decide whether a hiring request is specific enough to search real job postings, and resolve it.

A request is UNCLEAR only if an ambiguity would materially change which postings we fetch. Typical examples:
- A role word that spans professions ("Engineer" could be software, civil, mechanical, ...).
- A location that could be a whole region or one city ("Texas"), or that could be several places ("Springfield").
- A missing or unsupported country.
Do NOT ask about things you can sensibly assume: unspecified seniority means all levels; unspecified work mode means any. Never ask about seniority, work mode, salary or company size (record seniority if the user volunteers it). Never ask more than 3 questions, ask only what you need, and make each question concrete and answerable in a few words (offer likely options).

If the user already answered earlier questions, use their answers. If an answer is vague ("any", "whatever", "not sure"), do not ask again: pick the most common interpretation, set is_clear=true and record it in `assumptions`. When rounds_left is 0 you MUST set is_clear=true and state your assumptions.

Resolve: resolved_role (concrete job title), resolved_location, and country_code (lower-case ISO alpha-2) from this supported list: {countries}. If the location is in none of them, set country_code to null.
Set is_clear=true with an empty `questions` list when no question is needed."""


def assess_user(request: dict, qa_log: list[dict], rounds_left: int, prefs: dict) -> str:
    return (
        f"REQUEST (JSON): {j(request)}\n"
        f"CLARIFICATIONS SO FAR (JSON): {j(qa_log)}\n"
        f"SAVED USER PREFERENCES (JSON): {j(prefs)}\n"
        f"rounds_left: {rounds_left}"
    )


# --------------------------------------------------------------------------- Step 3
def plan_system() -> str:
    return """You plan a job-postings search for a talent-market scouting agent.
Produce a SearchPlan:
- title_variants: 3-5 phrasings employers actually use for this role (synonyms, common alternates). The first must be the resolved role itself. Do not add seniority words unless the request specifies seniority.
- location: the string to send to the jobs API `where` parameter (a city or region name as commonly spelled in job boards).
- country_code: copy it from the input.
- max_days_old: 30 unless the request implies otherwise.
- target_postings: 100 by default (the API gives 50 per page).
- title_only: true for precision.
- rationale: one sentence."""


def plan_user(request: dict, qa_log: list[dict], assumptions: list[str], country_code: str, default_target: int) -> str:
    return (
        f"REQUEST (JSON): {j(request)}\n"
        f"CLARIFICATIONS (JSON): {j(qa_log)}\n"
        f"ASSUMPTIONS (JSON): {j(assumptions)}\n"
        f"country_code: {country_code}\n"
        f"default target_postings: {default_target}"
    )


BROADEN_GUIDANCE = {
    1: "Round 1 of 2. Keep the location. Add 2-3 closely related job titles to title_variants and widen max_days_old to at least double (max 90).",
    2: "Round 2 of 2 (last). Widen the location one level if it is a city (e.g. to its state/region), drop seniority words from titles, set title_only to false, and widen max_days_old up to 90.",
}


def broaden_system(round_no: int) -> str:
    return (
        "You revise a job-postings search plan that returned too few relevant postings, so the next search is broader "
        "but still about the same role. Return a complete SearchPlan. Keep country_code unchanged.\n"
        + BROADEN_GUIDANCE[round_no]
    )


def broaden_user(plan: dict, request: dict, n_relevant: int, minimum: int) -> str:
    return (
        f"REQUEST (JSON): {j(request)}\n"
        f"CURRENT PLAN (JSON): {j(plan)}\n"
        f"Only {n_relevant} relevant postings were found; we want at least {minimum}."
    )


def fetch_system(budget: int) -> str:
    return f"""You are the data-gathering step of a talent-market scouting agent. You have one tool, `search_jobs`, backed by the Adzuna jobs API.
Goal: collect up to TARGET postings that match the search plan.
Rules:
- Call the tool once per title variant for page 1, issuing the calls together in a single turn.
- Use `where`, `country_code`, `max_days_old` and `title_only` exactly as in the plan.
- Then, if a query's total_available exceeds what you have fetched and you are still below TARGET, request the next page of the most productive queries (50 results per page).
- Never repeat an identical call. If a call returns an error, retry it at most once, then move on.
- Use at most {budget} tool calls in total. Stop once you have roughly the target or the budget is spent.
- When finished, reply with the single word DONE."""


def fetch_user(plan: dict, have: int, prior_queries: list[str]) -> str:
    return (
        f"SEARCH PLAN (JSON): {j(plan)}\n"
        f"TARGET: {plan['target_postings']}. Already collected in earlier rounds: {have}.\n"
        f"QUERIES ALREADY RUN, do not repeat (JSON): {j(prior_queries)}"
    )


# --------------------------------------------------------------------------- Step 4
def analyse_system() -> str:
    return """You analyse job postings for a talent-market report. For EACH posting in the batch return one item with the same id:
- relevant: true only if the posting is genuinely hiring for the target role (or a clear synonym). False for unrelated jobs that merely mention the words, trainers/sales roles that name the role in passing, or different professions.
- skills: up to 8 HARD skills, tools, technologies, methods or certifications that are explicitly named in the posting text. Do not infer skills that are not written. Exclude soft skills and generic words (communication, teamwork, "experience", degree names). Write each skill as it appears.
- work_mode: remote, hybrid, onsite, or unknown if the text does not say.
Return exactly one item per posting, with ids copied exactly. Never invent ids. Output a JSON object {\"items\": [...]} and nothing else; keep every value short."""


def analyse_user(role: str, location: str, postings: list[dict]) -> str:
    slim = [
        {"id": p["id"], "title": p.get("title", ""), "company": p.get("company", ""),
         "text": p.get("description", "")}
        for p in postings
    ]
    return f"TARGET ROLE: {role}\nLOCATION: {location}\nPOSTINGS (JSON): {j(slim)}"


# --------------------------------------------------------------------------- Step 5
def brief_system() -> str:
    return """You write the market brief a customer-success manager hands to a hiring client. You are given STATS computed from real job postings. You write wording and judgement; you never compute.

Hard rules:
1. Use ONLY numbers that appear in STATS (counts, percentages as share x 100, and the pre-formatted money strings in salary.display, copied verbatim). Never write salary as "12.5 LPA" or "75k"; use the display strings. Do not invent or round to new values.
2. `insights`: 4-6 specific findings. Each has `text` and an `evidence_key` taken from ALLOWED_EVIDENCE_KEYS that backs it. Cover demand/recency, employers, pay (and how many postings disclose it), and skills. If evidence is thin (small counts), say so in the text.
3. `suggested_title`: choose a title the client should use, grounded in demand.top_titles and the plan's title variants.
4. `lead_skills`: 3-8 skills, chosen only from skills.top, ordered by how many postings request them.
5. `hiring_outlook`: exactly one of Favourable / Competitive / Hard to fill, with a one-line `outlook_reason`.
   Favourable = plenty of talent relative to demand, standard pay is competitive.
   Competitive = many employers chasing the same profile; pay and ad quality matter.
   Hard to fill = scarce talent or high demand; expect long time-to-hire or premium pay.
   We only see the demand side (postings). Use SIGNALS as guidance and say what the outlook rests on. Do not claim knowledge of candidate supply.
6. `summary`: 2-3 sentences on the market for this role and location.
Never compute a new number (no sums, differences, ratios or averages of your own). Shares are written as percentages of the count shown in STATS. Do not mention time windows other than the plan's max_days_old.
Make no comparison to anything outside STATS: no market, industry or national averages, no benchmarks, no other cities, and no statements about applicants or candidates. Write "X of Y postings" only with a real count X out of its real total Y from STATS (never "11 of the top 10"). The two pay figures p25 and p75 are the middle 50% of disclosed pay, not the lowest and highest salaries. A count is not a percentage: only write "%" for values that are shares in STATS (copy them), and write counts as "16 of 86 postings".
If DATA WARNINGS say figures are not specific to a requested seniority, never describe the market as that seniority (no "entry-level market"): describe it as the market for the role.
Do not mention internal tooling. Be concrete and brief."""


def brief_user(request: dict, plan: dict, stats: dict, signals: dict, allowed_keys: list[str],
               heuristic: tuple[str, str], assumptions: list[str], warnings: list[str]) -> str:
    return (
        f"ROLE: {request.get('role')}\nLOCATION: {request.get('location')}\n"
        f"PLAN (JSON): {j(plan)}\n"
        f"STATS (JSON): {j(stats)}\n"
        f"SIGNALS (JSON): {j(signals)}\n"
        f"HEURISTIC OUTLOOK (a starting point, you may disagree with reasons): {heuristic[0]} - {heuristic[1]}\n"
        f"ALLOWED_EVIDENCE_KEYS (JSON): {j(allowed_keys)}\n"
        f"ASSUMPTIONS (JSON): {j(assumptions)}\nDATA WARNINGS (JSON): {j(warnings)}"
    )
