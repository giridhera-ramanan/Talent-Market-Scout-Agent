"""Typed graph state.

Plain dicts / JSON-native values only, so the checkpointer can serialise every
field without custom type registration. Fields annotated with a reducer
(operator.add) are *appended to* by nodes; all others are overwritten.
"""
import operator
from typing import Annotated, Optional, TypedDict


class Posting(TypedDict, total=False):
    id: str
    title: str
    company: str
    location: str
    description: str          # snippet only (Adzuna truncates)
    created: str              # ISO timestamp
    salary_min: Optional[float]
    salary_max: Optional[float]
    salary_is_predicted: bool
    contract_time: Optional[str]
    url: str
    query: str                # which search call found it


class ScoutState(TypedDict, total=False):
    # ---- input -------------------------------------------------------------
    raw_request: dict             # role, location, details, seniority, work_mode, currency
    user_id: str                  # key for long-term memory (LangGraph Store)
    plan_approval: bool           # second pause: let the user approve/edit the plan

    # ---- Step 1-2: intake + clarification (human in the loop) --------------
    prefs: dict                   # saved preferences loaded from the Store
    request: dict                 # resolved HiringRequest (role/location/seniority/...)
    country_code: Optional[str]   # Adzuna country, resolved from the location
    is_clear: bool                # routing flag for the "Request clear?" decision
    questions: list[str]          # 1-3 questions currently put to the user
    clarify_rounds: int           # how many times we have paused to ask
    qa_log: Annotated[list[dict], operator.add]   # every question/answer pair
    assumptions: list[str]        # assumptions made instead of asking (overwritten each assess)
    pref_notes: list[str]         # where a saved preference filled a gap (set once at intake)

    # ---- Step 3: plan + gather ---------------------------------------------
    plan: dict                    # current SearchPlan
    plan_history: Annotated[list[dict], operator.add]
    plan_edited_by_user: bool
    broaden_count: int            # retries used (max 2)
    broaden_notes: Annotated[list[str], operator.add]
    raw_postings: Annotated[list[Posting], operator.add]   # everything fetched, pre-dedupe
    fetch_log: Annotated[list[dict], operator.add]         # one entry per tool call
    api_errors: Annotated[list[str], operator.add]
    postings: list[Posting]       # deduped, capped, relevance-ordered
    dedupe_removed: int
    over_cap_dropped: int
    heuristic_relevant: int       # cheap title-match count used for the "enough?" decision

    # ---- Step 4: analysis (map-reduce with Send) ---------------------------
    batch_results: Annotated[list[dict], operator.add]
    stats: dict                   # MarketStats, computed in code

    # ---- Step 5: output -----------------------------------------------------
    draft: dict                   # BriefDraft (LLM wording + judgement)
    brief: dict                   # final MarketBrief
    brief_markdown: str
    warnings: Annotated[list[str], operator.add]
