"""Pydantic models: LLM structured outputs and the final brief.

Rule of thumb used throughout: the LLM produces judgement and wording; anything
numeric is computed in code (scout/stats.py) so it can be traced to postings.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
WorkMode = Literal["remote", "hybrid", "onsite"]


# --------------------------------------------------------------------------- request
class HiringRequest(BaseModel):
    role: str = ""
    location: str = ""
    seniority: Optional[str] = None
    work_mode: Optional[WorkMode] = None
    currency: Optional[str] = Field(None, description="ISO 4217 code for reporting pay, e.g. USD")
    details: Optional[str] = None


class ClarityAssessment(BaseModel):
    """Output of the 'is this request clear enough to search?' decision."""

    is_clear: bool = Field(description="True if a useful search can run without asking anything else.")
    resolved_role: str = Field(description="The job title to search for, as specifically as the request supports.")
    resolved_location: str = Field(description="The location to search, as specifically as the request supports.")
    country_code: Optional[str] = Field(
        None, description="Lower-case ISO alpha-2 country code from the supported list, or null if unknown."
    )
    seniority: Optional[str] = None
    work_mode: Optional[WorkMode] = None
    ambiguities: list[str] = Field(default_factory=list, description="What is unclear, if anything.")
    questions: list[str] = Field(
        default_factory=list, description="1-3 targeted questions for the user. Empty when is_clear is true."
    )
    assumptions: list[str] = Field(
        default_factory=list, description="Assumptions you made to resolve the request without asking."
    )

    @field_validator("questions")
    @classmethod
    def _trim_questions(cls, v: list[str]) -> list[str]:
        return [q.strip() for q in v if q and q.strip()][:3]


# --------------------------------------------------------------------------- search plan
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        description="1-6 job-title phrasings to search, most important first (e.g. synonyms)."
    )
    location: str = Field(description="Location string passed to the jobs API 'where' parameter.")
    country_code: str = Field(description="Lower-case ISO alpha-2 code of the country being searched.")
    max_days_old: int = Field(30, description="Only postings from the last N days.")
    target_postings: int = Field(100, description="How many postings to aim for in total.")
    title_only: bool = Field(True, description="Match keywords only in the job title (higher precision).")
    seniority: Optional[str] = None
    work_mode: Optional[WorkMode] = None
    rationale: str = Field("", description="One sentence on why this plan.")

    @field_validator("title_variants")
    @classmethod
    def _clean_titles(cls, v: list[str]) -> list[str]:
        out, seen = [], set()
        for t in v:
            t = (t or "").strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        if not out:
            raise ValueError("title_variants must contain at least one non-empty title")
        return out[:8]

    @field_validator("country_code")
    @classmethod
    def _lower_cc(cls, v: str) -> str:
        return (v or "").strip().lower()

    @field_validator("max_days_old")
    @classmethod
    def _clamp_days(cls, v: int) -> int:
        return max(1, min(int(v), 365))

    @field_validator("target_postings")
    @classmethod
    def _clamp_target(cls, v: int) -> int:
        return max(10, min(int(v), 1000))


# --------------------------------------------------------------------------- batch analysis
class PostingAnalysis(BaseModel):
    id: str
    relevant: bool = Field(description="True only if the posting is genuinely hiring for the target role.")
    skills: list[str] = Field(
        default_factory=list,
        description="Up to 12 hard skills, tools, technologies or certifications explicitly named in the posting.",
    )
    work_mode: Literal["remote", "hybrid", "onsite", "unknown"] = "unknown"

    @field_validator("skills")
    @classmethod
    def _cap_skills(cls, v: list[str]) -> list[str]:
        return [s for s in v if isinstance(s, str)][:15]


class BatchAnalysis(BaseModel):
    items: list[PostingAnalysis]

    @model_validator(mode="before")
    @classmethod
    def _accept_bare_list(cls, v):
        # Small models often answer with the list itself instead of {"items": [...]}.
        return {"items": v} if isinstance(v, list) else v


# --------------------------------------------------------------------------- statistics (computed in code)
class CountItem(BaseModel):
    name: str
    count: int


class SkillItem(BaseModel):
    skill: str
    count: int
    share: float = Field(description="count / postings_with_skills (0-1)")


class DemandStats(BaseModel):
    n_fetched_raw: int = 0
    n_duplicates_removed: int = 0
    n_after_dedupe: int = 0
    n_over_cap_dropped: int = 0
    n_relevant: int = 0
    api_total_available: Optional[int] = Field(
        None, description="Largest 'total matching listings' count the API reported across queries."
    )
    top_titles: list[CountItem] = Field(default_factory=list)


class RecencyStats(BaseModel):
    window_days: int = 30
    n_dated: int = 0
    median_age_days: Optional[float] = None
    share_within_7d: Optional[float] = None
    share_within_14d: Optional[float] = None


class EmployerStats(BaseModel):
    n_with_employer: int = 0
    n_distinct: int = 0
    top: list[CountItem] = Field(default_factory=list)
    top3_share: Optional[float] = None


class SalaryStats(BaseModel):
    currency: str = ""
    period: Literal["annual"] = "annual"
    n_relevant: int = 0
    n_disclosed: int = Field(0, description="Relevant postings with employer-stated (non-predicted) pay fields.")
    n_predicted_excluded: int = Field(0, description="Postings whose pay was predicted by the API: not counted as disclosed.")
    n_usable: int = Field(0, description="Disclosed postings that passed sanity checks; the basis of every pay figure.")
    n_outliers_dropped: int = 0
    n_hourly_converted: int = 0
    n_monthly_converted: int = 0
    disclosure_rate: Optional[float] = Field(None, description="n_disclosed / n_relevant (0-1)")
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    display: dict[str, str] = Field(default_factory=dict, description="Pre-formatted money strings to copy verbatim.")
    fx: Optional[dict] = Field(None, description="Currency conversion applied to every figure, if any.")


class SkillStats(BaseModel):
    n_with_skills: int = Field(0, description="Relevant postings whose skills were extracted (the denominator).")
    avg_skills_per_posting: Optional[float] = None
    top: list[SkillItem] = Field(default_factory=list)
    batches_failed: int = 0


class WorkModeStats(BaseModel):
    n_analysed: int = 0
    counts: dict[str, int] = Field(default_factory=dict)


class MarketStats(BaseModel):
    demand: DemandStats = Field(default_factory=DemandStats)
    recency: RecencyStats = Field(default_factory=RecencyStats)
    employers: EmployerStats = Field(default_factory=EmployerStats)
    salary: SalaryStats = Field(default_factory=SalaryStats)
    skills: SkillStats = Field(default_factory=SkillStats)
    work_mode: WorkModeStats = Field(default_factory=WorkModeStats)


# --------------------------------------------------------------------------- brief
class InsightDraft(BaseModel):
    text: str = Field(description="One specific finding in plain English. Use only numbers from STATS.")
    evidence_key: str = Field(description="Which statistic backs this finding; must be one of ALLOWED_EVIDENCE_KEYS.")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(description="4-6 findings.")
    suggested_title: str = Field(description="Job title the client should use in the ad.")
    lead_skills: list[str] = Field(description="3-8 skills to lead the job description with, from STATS skills only.")
    hiring_outlook: Outlook
    outlook_reason: str = Field(description="One line justifying the outlook.")


class Insight(BaseModel):
    text: str
    confidence: Confidence
    postings_count: int = Field(description="Postings with usable data behind this finding (the base).")
    supporting_count: Optional[int] = Field(None, description="Postings that exhibit the finding, where applicable.")
    evidence_key: str
    confidence_reason: str


class SalaryBand(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    low: float
    high: float
    basis_postings: int
    note: str = "Middle 50% of disclosed pay (25th-75th percentile)."


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[SalaryBand] = None
    salary_note: Optional[str] = None
    lead_skills: list[str] = Field(default_factory=list)


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    model: str = ""
    questions_asked: list[QA] = Field(default_factory=list)
    clarification_rounds: int = 0
    assumptions: list[str] = Field(default_factory=list)
    search_rounds: int = 1
    broadening: list[str] = Field(default_factory=list)
    plan_edited_by_user: bool = False
    final_search_plan: dict = Field(default_factory=dict)
    postings_fetched_raw: int = 0
    postings_after_dedupe: int = 0
    postings_relevant: int = 0
    postings_analysed_by_llm: int = 0
    batches_total: int = 0
    batches_failed: int = 0
    api_errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    status: Literal["ok", "no_data", "unsupported_location"] = "ok"
    role: str
    location: str
    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Optional[Recommendations] = None
    hiring_outlook: Optional[Outlook] = None
    hiring_outlook_reason: str = ""
    stats: MarketStats = Field(default_factory=MarketStats)
    run_notes: RunNotes = Field(default_factory=RunNotes)
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @model_validator(mode="after")
    def _outlook_required_when_ok(self):
        # Spec: exactly one outlook per brief. The only exception is a run with no
        # data at all, where inventing an outlook would be dishonest.
        if self.status == "ok" and self.hiring_outlook is None:
            raise ValueError("hiring_outlook is required when status == 'ok'")
        return self
