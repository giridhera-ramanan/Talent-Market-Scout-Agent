"""Central configuration: tunable thresholds, supported countries, currency tables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

# Countries the Adzuna API covers (country code is part of the URL).
SUPPORTED_COUNTRIES = {
    "at": "Austria", "au": "Australia", "be": "Belgium", "br": "Brazil",
    "ca": "Canada", "ch": "Switzerland", "de": "Germany", "es": "Spain",
    "fr": "France", "gb": "United Kingdom", "in": "India", "it": "Italy",
    "mx": "Mexico", "nl": "Netherlands", "nz": "New Zealand", "pl": "Poland",
    "sg": "Singapore", "us": "United States", "za": "South Africa",
}

CURRENCY_BY_COUNTRY = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD",
    "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP",
    "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD",
    "pl": "PLN", "sg": "SGD", "us": "USD", "za": "ZAR",
}

CURRENCY_SYMBOL = {
    "USD": "$", "GBP": "£", "EUR": "€", "INR": "₹", "AUD": "A$", "CAD": "C$",
    "CHF": "CHF ", "BRL": "R$", "MXN": "MX$", "NZD": "NZ$", "PLN": "PLN ",
    "SGD": "S$", "ZAR": "R",
}

# Lowest plausible FULL-TIME ANNUAL salary per currency. Used only to detect
# hourly / monthly figures and to drop junk values (see stats.annual_salary).
ANNUAL_FLOOR = {
    "USD": 15_000, "GBP": 10_000, "EUR": 10_000, "AUD": 20_000, "CAD": 15_000,
    "CHF": 20_000, "INR": 100_000, "BRL": 10_000, "MXN": 40_000, "NZD": 20_000,
    "PLN": 20_000, "SGD": 15_000, "ZAR": 50_000,
}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # --- models (LangChain "provider:model" strings)
    model: str = "anthropic:claude-sonnet-5-5"
    fallback_model: Optional[str] = "anthropic:claude-haiku-5-5"
    brief_model: Optional[str] = None   # optional stronger model used ONLY for the final brief (one call per run)

    # --- search / retry policy
    min_postings: int = 30          # below this (relevant postings) we broaden
    max_broadens: int = 2           # spec: at most two retries
    max_clarify_rounds: int = 2     # after this we proceed on stated assumptions
    default_target_postings: int = 100
    max_postings: int = 600         # hard cap on postings analysed per run
    max_tool_rounds: int = 4        # LLM <-> tool turns per fetch
    max_api_calls_per_fetch: int = 8
    results_per_page: int = 50
    snippet_chars: int = 500        # Adzuna only returns a snippet anyway

    # --- analysis
    batch_size: int = 40            # postings per LLM batch
    max_concurrency: int = 4        # parallel batch calls
    max_rate_limit_wait: float = 60.0   # sleep+retry once if the provider says 'try again in <= this many seconds'

    # --- confidence thresholds (number of postings behind a finding)
    high_n: int = 30
    medium_n: int = 10
    skills_conf_cap: str = "Medium"  # skills are mined from ~500-char snippets

    # --- HTTP
    http_timeout: float = 20.0
    http_retries: int = 3
    backoff_base: float = 1.5

    @classmethod
    def from_env(cls) -> "Settings":
        fb = os.getenv("SCOUT_FALLBACK_MODEL", cls.fallback_model)
        if fb and not has_provider_key(fb):
            fb = None  # no key for the fallback's provider: don't try it and fail
        bm = os.getenv("SCOUT_BRIEF_MODEL") or None
        if bm and not has_provider_key(bm):
            bm = None
        return cls(
            model=os.getenv("SCOUT_MODEL", cls.model),
            fallback_model=fb or None,
            brief_model=bm,
            min_postings=_int("SCOUT_MIN_POSTINGS", cls.min_postings),
            max_postings=_int("SCOUT_MAX_POSTINGS", cls.max_postings),
            batch_size=_int("SCOUT_BATCH_SIZE", cls.batch_size),
            max_concurrency=_int("SCOUT_MAX_CONCURRENCY", cls.max_concurrency),
        )


PROVIDER_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY",
                 "google_genai": "GOOGLE_API_KEY", "groq": "GROQ_API_KEY"}


def has_provider_key(model: Optional[str]) -> bool:
    if not model:
        return False
    env = PROVIDER_KEYS.get(model.split(":", 1)[0])
    return True if env is None else bool(os.getenv(env))


def adzuna_credentials() -> tuple[Optional[str], Optional[str]]:
    return os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
