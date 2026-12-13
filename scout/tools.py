"""The jobs API as a LangChain tool (Adzuna).

The tool never raises on API trouble: it retries transient failures with backoff,
and otherwise returns an error *message* so the model can adapt instead of crashing.
It uses response_format="content_and_artifact": the model sees a compact summary,
while the full postings travel in the ToolMessage artifact (keeps the context small).
"""
from __future__ import annotations

import html
import json
import re
import time
from typing import Optional

import requests
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .config import SUPPORTED_COUNTRIES, Settings, adzuna_credentials

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
_TAG = re.compile(r"<[^>]+>")


def clean_text(s: Optional[str]) -> str:
    """Adzuna wraps matched keywords in <strong>; strip tags and entities."""
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub("", s or ""))).strip()


class SearchJobsInput(BaseModel):
    what: str = Field(description="Job title / keywords to search, e.g. 'data analyst'.")
    where: str = Field(description="Location text, e.g. 'Bangalore' or 'Texas'.")
    country_code: str = Field(description="Adzuna 2-letter country code, e.g. 'in', 'us', 'gb'.")
    page: int = Field(1, ge=1, le=10, description="1-based result page (50 results per page).")
    max_days_old: int = Field(30, ge=1, le=365, description="Only postings from the last N days.")
    title_only: bool = Field(True, description="Match the keywords only in the job title.")
    results_per_page: int = Field(50, ge=1, le=50)


def _get_json(url: str, params: dict, settings: Settings) -> tuple[Optional[dict], Optional[str]]:
    """GET with retries. Returns (json, None) or (None, error message). Never leaks the API key."""
    err = "unknown error"
    for attempt in range(1, settings.http_retries + 1):
        delay = settings.backoff_base ** attempt
        try:
            r = requests.get(url, params=params, timeout=settings.http_timeout)
        except (requests.Timeout, requests.ConnectionError) as e:
            err = f"{type(e).__name__} contacting Adzuna"
        else:
            code = r.status_code
            if code == 200:
                try:
                    return r.json(), None
                except ValueError:
                    err = "Adzuna returned invalid JSON"
            elif code in (401, 403):
                return None, f"Adzuna rejected the credentials (HTTP {code}); check ADZUNA_APP_ID / ADZUNA_APP_KEY"
            elif code in (400, 404, 422):
                return None, f"Adzuna rejected the request (HTTP {code}); check location/country"
            elif code == 429 or code >= 500:
                err = f"Adzuna HTTP {code} ({'rate limited' if code == 429 else 'server error'})"
                try:
                    delay = max(delay, min(float(r.headers.get("Retry-After", 0)), 30))
                except (TypeError, ValueError):
                    pass
            else:
                return None, f"Unexpected HTTP {code} from Adzuna"
        if attempt < settings.http_retries:
            time.sleep(delay)
    return None, f"{err} after {settings.http_retries} attempts"


def _normalise(r: dict, query: str, snippet_chars: int) -> dict:
    return {
        "id": str(r.get("id", "")),
        "title": clean_text(r.get("title")),
        "company": clean_text((r.get("company") or {}).get("display_name")),
        "location": clean_text((r.get("location") or {}).get("display_name")),
        "description": clean_text(r.get("description"))[:snippet_chars],
        "created": r.get("created") or "",
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        "salary_is_predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "contract_time": r.get("contract_time"),
        "url": r.get("redirect_url", ""),
        "query": query,
    }


@tool("search_jobs", args_schema=SearchJobsInput, response_format="content_and_artifact")
def search_jobs(what: str, where: str, country_code: str, page: int = 1, max_days_old: int = 30,
                title_only: bool = True, results_per_page: int = 50) -> tuple[str, dict]:
    """Search live job postings through the Adzuna API.

    Returns a short summary (count returned, total matching listings, sample titles)
    and, as an artifact, the normalised postings. Call once per title variant, and
    request further pages only when more results exist than you have fetched.
    """
    settings = Settings.from_env()
    artifact: dict = {"postings": [], "total_available": None, "error": None, "page": page, "what": what}
    cc = (country_code or "").lower()
    if cc not in SUPPORTED_COUNTRIES:
        artifact["error"] = f"Unsupported country '{country_code}'. Supported: {', '.join(sorted(SUPPORTED_COUNTRIES))}"
        return json.dumps({"error": artifact["error"]}), artifact
    app_id, app_key = adzuna_credentials()
    if not app_id or not app_key:
        artifact["error"] = "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set"
        return json.dumps({"error": artifact["error"]}), artifact

    params = {
        "app_id": app_id, "app_key": app_key, "what": what, "where": where,
        "results_per_page": results_per_page, "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    if title_only:
        params["title_only"] = what
        params.pop("what")
    data, err = _get_json(ADZUNA_URL.format(country=cc, page=page), params, settings)
    if err:
        artifact["error"] = err
        return json.dumps({"error": err, "what": what, "page": page}), artifact

    query = f"{what}|{where}|p{page}"
    results = data.get("results") or []
    postings = [_normalise(r, query, settings.snippet_chars) for r in results if isinstance(r, dict)]
    total = data.get("count")
    artifact.update(postings=postings, total_available=total if isinstance(total, int) else None)
    summary = {
        "what": what, "where": where, "page": page, "returned": len(postings),
        "total_available": artifact["total_available"],
        "with_salary_fields": sum(1 for p in postings if p["salary_min"] or p["salary_max"]),
        "sample_titles": [p["title"] for p in postings[:5]],
    }
    return json.dumps(summary), artifact
