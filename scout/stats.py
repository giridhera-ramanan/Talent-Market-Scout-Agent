"""Deterministic analysis. Every number in the brief is computed here, from postings.

The LLM extracts per-posting facts (relevance, skills); code does the counting,
salary normalisation and percentile maths so figures are reproducible and traceable.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from .config import ANNUAL_FLOOR, CURRENCY_SYMBOL, Settings
from .schemas import (
    CountItem, DemandStats, EmployerStats, MarketStats, RecencyStats, SalaryStats,
    SkillItem, SkillStats, WorkModeStats,
)

# =========================================================================== text helpers
_TITLE_STOP = {"the", "a", "an", "of", "and", "for", "in", "at", "to", "with", "or"}
_COMPANY_SUFFIX = {
    "inc", "ltd", "llc", "pvt", "private", "limited", "corp", "corporation",
    "co", "plc", "gmbh", "lp", "llp", "technologies", "technology",
}


def _norm(s: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _title_tokens(title: str) -> set[str]:
    toks = []
    for t in re.findall(r"[a-z0-9+#]+", (title or "").lower()):
        if t in _TITLE_STOP:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]  # crude plural stem: analysts -> analyst
        toks.append(t)
    return set(toks)


def is_title_relevant(title: str, variants: Iterable[str], threshold: float = 0.6) -> bool:
    """Cheap relevance test: a posting title shares most tokens with some title variant."""
    pt = _title_tokens(title)
    for v in variants:
        vt = _title_tokens(v)
        if vt and len(vt & pt) / len(vt) >= threshold:
            return True
    return False


def _company_key(name: Optional[str]) -> str:
    toks = [t for t in _norm(name).split() if t not in _COMPANY_SUFFIX]
    return " ".join(toks)


# =========================================================================== dedupe
def _richness(p: dict) -> tuple:
    has_pay = bool(p.get("salary_min") or p.get("salary_max")) and not p.get("salary_is_predicted")
    return (has_pay, len(p.get("description") or ""))


def dedupe_postings(postings: list[dict]) -> tuple[list[dict], int]:
    """Remove duplicates: same API id, or same (title, employer, city).

    Aggregators repost the same job under different ids, so id alone is not enough.
    When duplicates differ, keep the richer one (disclosed pay, longer text).
    """
    seen_ids: set[str] = set()
    by_key: dict[tuple, dict] = {}
    removed = 0
    for p in postings:
        pid = str(p.get("id") or "")
        if pid and pid in seen_ids:
            removed += 1
            continue
        city = _norm((p.get("location") or "").split(",")[0])
        company = _company_key(p.get("company"))
        key = (_norm(p.get("title")), company, city)
        if not company:  # no employer: do not merge distinct anonymous ads
            key += (_norm((p.get("description") or "")[:80]),)
        if key in by_key:
            removed += 1
            if _richness(p) > _richness(by_key[key]):
                by_key[key] = p
            if pid:
                seen_ids.add(pid)
            continue
        by_key[key] = p
        if pid:
            seen_ids.add(pid)
    return list(by_key.values()), removed


def order_and_cap(postings: list[dict], variants: list[str], cap: int) -> tuple[list[dict], int]:
    """Put title-matching postings first, then cap the analysis set."""
    ranked = sorted(postings, key=lambda p: 0 if is_title_relevant(p.get("title", ""), variants) else 1)
    return ranked[:cap], max(0, len(ranked) - cap)


def chunk(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


# =========================================================================== salary
def annual_salary(p: dict, currency: str) -> tuple[Optional[float], str]:
    """Normalise a posting's pay to one annual figure.

    Returns (annual_midpoint | None, reason) where reason is one of:
      none | predicted | outlier | ok | hourly | monthly
    - API-predicted salaries are NOT disclosures, so they are excluded.
    - Hourly / monthly values are detected by magnitude vs a per-currency
      plausible annual floor, then annualised (2080 h/yr, 12 months).
    """
    vals = [float(v) for v in (p.get("salary_min"), p.get("salary_max")) if isinstance(v, (int, float)) and v > 0]
    if not vals:
        return None, "none"
    if p.get("salary_is_predicted"):
        return None, "predicted"
    if len(vals) == 2 and max(vals) / min(vals) > 4:
        return None, "outlier"  # junk range such as 10k-200k
    mid = sum(vals) / len(vals)
    floor = ANNUAL_FLOOR.get(currency, 10_000)
    reason = "ok"
    if mid < floor / 50:                   # e.g. USD < 300/h-looking
        mid, reason = mid * 2080, "hourly"
    elif floor / 12 <= mid < floor:        # below any real annual wage, plausible monthly
        mid, reason = mid * 12, "monthly"
    elif mid < floor:                      # in-between values (daily/weekly/typo)
        return None, "outlier"
    if mid < floor or mid > floor * 60:
        return None, "outlier"
    return mid, reason


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("empty")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def money(value: float, currency: str) -> str:
    sym = CURRENCY_SYMBOL.get(currency, f"{currency} ")
    return f"{sym}{round(value, -2):,.0f}"


# =========================================================================== skills
_CANON: dict[str, list[str]] = {
    "Python": ["python", "python3", "python 3"],
    "SQL": ["sql", "t sql", "tsql", "pl sql", "plsql", "structured query language"],
    "PostgreSQL": ["postgres", "postgresql", "postgre sql", "psql"],
    "MySQL": ["mysql", "my sql"],
    "SQL Server": ["sql server", "ms sql", "mssql", "microsoft sql server", "ms sql server"],
    "MongoDB": ["mongo", "mongodb", "mongo db"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi", "microsoft power bi", "ms power bi"],
    "Tableau": ["tableau"],
    "Looker": ["looker", "looker studio"],
    "R": ["r", "r programming", "r language"],
    "JavaScript": ["javascript", "js", "java script", "ecmascript", "es6"],
    "TypeScript": ["typescript", "ts"],
    "Node.js": ["node", "nodejs", "node js"],
    "React": ["react", "reactjs", "react js"],
    "Angular": ["angular", "angularjs", "angular js"],
    "Vue.js": ["vue", "vuejs", "vue js"],
    "Java": ["java", "core java", "java 8", "java 11", "java 17"],
    "Spring Boot": ["spring boot", "springboot", "spring"],
    "C#": ["c#", "c sharp", "csharp"],
    "C++": ["c++", "cpp"],
    "Go": ["go", "golang"],
    ".NET": [".net", "dotnet", "dot net", "asp.net", "asp net"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "CI/CD": ["ci cd", "ci/cd", "cicd", "continuous integration"],
    "Git": ["git", "github", "gitlab", "version control"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning", "dl"],
    "NLP": ["nlp", "natural language processing"],
    "LLMs": ["llm", "llms", "large language models"],
    "scikit-learn": ["scikit learn", "sklearn", "scikit-learn"],
    "TensorFlow": ["tensorflow", "tf"],
    "PyTorch": ["pytorch", "torch"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Spark": ["spark", "apache spark", "pyspark"],
    "Hadoop": ["hadoop"],
    "Kafka": ["kafka", "apache kafka"],
    "Airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt"],
    "Snowflake": ["snowflake"],
    "Databricks": ["databricks"],
    "REST APIs": ["rest", "restful", "rest api", "rest apis", "restful api", "restful apis"],
    "GraphQL": ["graphql"],
    "Linux": ["linux", "unix"],
    "Jira": ["jira"],
    "Agile": ["agile", "scrum", "agile scrum"],
    "SAP": ["sap"],
    "Salesforce": ["salesforce", "sfdc"],
    "ETL": ["etl", "elt", "etl elt"],
    "Data Visualization": ["data visualization", "data visualisation", "dashboarding", "dashboards"],
    "Statistics": ["statistics", "statistical analysis", "statistical modelling", "statistical modeling"],
    "AutoCAD": ["autocad", "auto cad"],
    "Revit": ["revit"],
    "SolidWorks": ["solidworks", "solid works"],
    "PLC": ["plc", "plcs"],
    "Data Modeling": ["data modeling", "data modelling"],
}
_ALIAS = {alias: canon for canon, aliases in _CANON.items() for alias in aliases}
_NOISE = {
    "skills", "experience", "degree", "bachelor s degree", "communication", "communication skills",
    "teamwork", "team player", "problem solving", "english", "leadership", "attention to detail",
    "interpersonal skills", "time management", "ms office", "microsoft office",
}


def canonical_skill(raw: str) -> Optional[tuple[str, str]]:
    """Return (key, display) for a skill string, merging spelling variants; None if noise."""
    if not isinstance(raw, str):
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip().strip(".,;:()[]"))
    if not cleaned or len(cleaned) > 40:
        return None
    key = re.sub(r"[\s_\-]+", " ", cleaned.lower())
    if key in _NOISE:
        return None
    if key in _ALIAS:
        canon = _ALIAS[key]
        return canon.lower(), canon
    display = cleaned if any(c.isupper() for c in cleaned) else cleaned.title()
    return key, display


def skills_for_posting(skills: Iterable[str]) -> dict[str, str]:
    """{key: display} with each canonical skill appearing once per posting."""
    out: dict[str, str] = {}
    for s in skills:
        c = canonical_skill(s)
        if c:
            out.setdefault(c[0], c[1])
    return out


# =========================================================================== recency
def _parse_dt(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# =========================================================================== main computation
def compute_stats(
    *,
    postings: list[dict],
    batch_results: list[dict],
    variants: list[str],
    local_currency: str,
    target_currency: str,
    fx: Optional[dict],
    window_days: int,
    n_raw: int,
    n_dupes: int,
    n_over_cap: int,
    api_total: Optional[int],
    now: Optional[datetime] = None,
) -> MarketStats:
    now = now or datetime.now(timezone.utc)
    analyses: dict[str, dict] = {}
    failed = 0
    for br in batch_results:
        if br.get("ok"):
            for it in br.get("items", []):
                analyses[str(it["id"])] = it
        else:
            failed += 1

    # relevance: LLM verdict where we have one, title heuristic otherwise
    relevant: list[dict] = []
    for p in postings:
        a = analyses.get(str(p.get("id")))
        rel = a["relevant"] if a is not None else is_title_relevant(p.get("title", ""), variants)
        if rel:
            relevant.append(p)
    n_rel = len(relevant)

    # ---- demand
    titles = Counter(_norm(p.get("title")) for p in relevant)
    first_title: dict[str, str] = {}
    for p in relevant:
        first_title.setdefault(_norm(p.get("title")), p.get("title", ""))
    demand = DemandStats(
        n_fetched_raw=n_raw, n_duplicates_removed=n_dupes, n_after_dedupe=len(postings) + n_over_cap,
        n_over_cap_dropped=n_over_cap, n_relevant=n_rel, api_total_available=api_total,
        top_titles=[CountItem(name=first_title[k], count=c) for k, c in titles.most_common(5) if k],
    )

    # ---- recency
    ages = []
    for p in relevant:
        dt = _parse_dt(p.get("created"))
        if dt:
            ages.append(max(0.0, (now - dt).total_seconds() / 86400))
    rec = RecencyStats(window_days=window_days, n_dated=len(ages))
    if ages:
        ages.sort()
        rec.median_age_days = round(percentile(ages, 0.5), 1)
        rec.share_within_7d = round(sum(a <= 7 for a in ages) / len(ages), 3)
        rec.share_within_14d = round(sum(a <= 14 for a in ages) / len(ages), 3)

    # ---- employers
    names: dict[str, str] = {}
    emp = Counter()
    for p in relevant:
        k = _company_key(p.get("company"))
        if k:
            emp[k] += 1
            names.setdefault(k, p.get("company", ""))
    employers = EmployerStats(
        n_with_employer=sum(emp.values()), n_distinct=len(emp),
        top=[CountItem(name=names[k], count=c) for k, c in emp.most_common(10)],
        top3_share=round(sum(c for _, c in emp.most_common(3)) / sum(emp.values()), 3) if emp else None,
    )

    # ---- salary (in local currency first, then one FX multiplication)
    reasons = Counter()
    usable: list[float] = []
    disclosed = 0
    for p in relevant:
        val, why = annual_salary(p, local_currency)
        reasons[why] += 1
        if why in ("ok", "hourly", "monthly", "outlier"):
            disclosed += 1
        if val is not None:
            usable.append(val)
    rate = fx["rate"] if fx else 1.0
    sal = SalaryStats(
        currency=target_currency, n_relevant=n_rel, n_disclosed=disclosed,
        n_predicted_excluded=reasons["predicted"], n_usable=len(usable),
        n_outliers_dropped=reasons["outlier"], n_hourly_converted=reasons["hourly"],
        n_monthly_converted=reasons["monthly"],
        disclosure_rate=round(disclosed / n_rel, 3) if n_rel else None, fx=fx,
    )
    if usable:
        usable = sorted(v * rate for v in usable)
        sal.median = round(percentile(usable, 0.5), 2)
        sal.p25 = round(percentile(usable, 0.25), 2)
        sal.p75 = round(percentile(usable, 0.75), 2)
        sal.display = {k: money(getattr(sal, k), target_currency) for k in ("median", "p25", "p75")}

    # ---- skills (counted once per posting, variants merged)
    counts: Counter = Counter()
    display: dict[str, str] = {}
    n_with = 0
    total_skills = 0
    wm = Counter()
    n_wm = 0
    for p in relevant:
        a = analyses.get(str(p.get("id")))
        if a is None:
            continue
        n_with += 1
        found = skills_for_posting(a.get("skills", []))
        total_skills += len(found)
        for k, d in found.items():
            counts[k] += 1
            display.setdefault(k, d)
        wm[a.get("work_mode", "unknown")] += 1
        n_wm += 1
    skills = SkillStats(
        n_with_skills=n_with, batches_failed=failed,
        avg_skills_per_posting=round(total_skills / n_with, 1) if n_with else None,
        top=[SkillItem(skill=display[k], count=c, share=round(c / n_with, 3)) for k, c in counts.most_common(15)],
    )

    return MarketStats(
        demand=demand, recency=rec, employers=employers, salary=sal, skills=skills,
        work_mode=WorkModeStats(n_analysed=n_wm, counts=dict(wm)),
    )


# =========================================================================== confidence
LEVELS = ["Low", "Medium", "High"]


def resolve_evidence(stats: MarketStats, key: str) -> Optional[tuple[int, Optional[int], str]]:
    """Map an evidence key to (base_n, supporting_n, kind). None if the key is unknown."""
    d = stats
    if key == "demand":
        return d.demand.n_relevant, None, "demand"
    if key == "recency":
        return d.recency.n_dated, None, "recency"
    if key == "employers":
        return d.employers.n_with_employer, None, "employers"
    if key == "salary":
        return d.salary.n_usable, None, "salary"
    if key == "pay_disclosure":
        return d.salary.n_relevant, d.salary.n_disclosed, "salary"
    if key == "work_mode":
        return d.work_mode.n_analysed, None, "workmode"
    if key == "skills":
        return d.skills.n_with_skills, None, "skills"
    if key.startswith("skill:"):
        name = key[6:].strip().lower()
        for s in d.skills.top:
            if s.skill.lower() == name:
                return d.skills.n_with_skills, s.count, "skills"
    return None


def allowed_evidence_keys(stats: MarketStats) -> list[str]:
    keys = ["demand", "recency", "employers", "salary", "pay_disclosure", "work_mode", "skills"]
    keys += [f"skill:{s.skill}" for s in stats.skills.top]
    return keys


def confidence_for(n: int, kind: str, settings: Settings, supporting: Optional[int] = None,
                   degraded: bool = False) -> tuple[str, str]:
    """Confidence tag + one-line justification.

    Thresholds (n = postings with usable data behind the finding):
      High   n >= settings.high_n (30)   - and, for a specific skill, >= 5 postings mention it
      Medium n >= settings.medium_n (10) - or capped for the reasons below
      Low    otherwise
    Caps: skill findings never exceed `skills_conf_cap` (skills come from ~500-char
    snippets, so shares are underestimates); a finding resting on < 3 mentions is Low;
    failed analysis batches cap skill findings at Medium.
    """
    level = 2 if n >= settings.high_n else 1 if n >= settings.medium_n else 0
    why = [f"{n} postings with usable data"]
    if supporting is not None and kind == "skills":   # "how many postings mention this skill"
        if supporting < 3:
            level = 0
            why.append(f"only {supporting} postings show it")
        elif supporting < 5:
            level = min(level, 1)
            why.append(f"only {supporting} postings show it")
    if kind == "skills":
        cap = LEVELS.index(settings.skills_conf_cap)
        if level > cap:
            level = cap
            why.append("skills are read from truncated posting snippets, so shares are underestimates")
        if degraded:
            level = min(level, 1)
            why.append("some analysis batches failed")
    return LEVELS[level], "; ".join(why)


# =========================================================================== outlook fallback
def outlook_signals(stats: MarketStats) -> dict[str, Any]:
    sal = stats.salary
    iqr_ratio = None
    if sal.median and sal.p25 is not None and sal.p75 is not None:
        iqr_ratio = round((sal.p75 - sal.p25) / sal.median, 2)
    return {
        "relevant_postings": stats.demand.n_relevant,
        "api_total_available": stats.demand.api_total_available,
        "distinct_employers": stats.employers.n_distinct,
        "top3_employer_share": stats.employers.top3_share,
        "pay_disclosure_rate": sal.disclosure_rate,
        "pay_spread_iqr_over_median": iqr_ratio,
        "avg_skills_per_posting": stats.skills.avg_skills_per_posting,
    }


def heuristic_outlook(stats: MarketStats) -> tuple[str, str]:
    """Rule-of-thumb outlook used as a fallback and as guidance to the LLM.

    NOTE: we only observe the demand side (postings). There is no candidate-supply
    data, so this is a proxy, not a measurement.
    """
    s = outlook_signals(stats)
    points, reasons = 0, []
    if (s["api_total_available"] or 0) >= 1000 or s["relevant_postings"] >= 100:
        points += 1
        reasons.append("high posting volume")
    if s["distinct_employers"] >= 25:
        points += 1
        reasons.append(f"{s['distinct_employers']} distinct employers competing")
    if (s["avg_skills_per_posting"] or 0) >= 7:
        points += 1
        reasons.append("demanding skill stacks")
    if (s["pay_spread_iqr_over_median"] or 0) >= 0.6:
        points += 1
        reasons.append("wide pay spread")
    outlook = "Favourable" if points <= 1 else "Competitive" if points == 2 else "Hard to fill"
    reason = ("Signals: " + ", ".join(reasons)) if reasons else "No strong demand-side pressure signals in the postings"
    return outlook, reason + " (demand-side proxy; no candidate-supply data)."


# =========================================================================== number audit
_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def _collect_numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
        out.add(float(round(obj)))
        out.add(round(float(obj), 1))
        out.add(round(float(obj), -2))
        out.add(round(float(obj), -3))
        if 0 < abs(obj) <= 1:  # shares -> percentages
            out.add(round(obj * 100, 1))
            out.add(float(round(obj * 100)))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, out)
    elif isinstance(obj, str):
        for m in _NUM.findall(obj):
            try:
                out.add(float(m.replace(",", "")))
            except ValueError:
                pass


_SUPPLY_CLAIM = re.compile(
    r"\b(candidate supply|supply of (candidates|talent|workers|professionals)|talent (pool|supply)|"
    r"(pool|shortage|surplus|abundance|lack) of (talent|candidates|professionals)|"
    r"(plenty|abundance|ample|scarcity) of (talent|candidates)|(available|abundant|scarce) (talent|candidates)|"
    r"healthy supply|tight labou?r market)", re.I)


_NEGATED_SUPPLY = re.compile(
    r"\b(no|not|without|never)\s+(observed\s+|observe\s+)?(candidate[\s-])?supply( data)?"
    r"|(candidate[\s-])?supply\s+(is|was|are|were)\s+(not|never)\s+\w+", re.I)


def claims_supply(text: str) -> bool:
    """True if `text` asserts something about candidate supply, which we never observe (postings only).

    Statements that merely say supply is NOT observed ("no candidate-supply data") are allowed.
    """
    cleaned = _NEGATED_SUPPLY.sub("", text or "")
    return bool(_SUPPLY_CLAIM.search(cleaned) or re.search(r"\bsupply\b(?!\s+chain)", cleaned, re.I))


# Time-window numbers ("last 7 / 14 / 30 days") are descriptive, not data claims.
WINDOW_NUMBERS = {7, 14, 30, 60, 90}


def number_context(text: str, num: str, width: int = 45) -> str:
    """Short excerpt of `text` around the first occurrence of `num`, for error messages."""
    i = (text or "").find(num)
    return "..." + text[max(0, i - width): i + len(num) + width].replace("\n", " ") + "..." if i >= 0 else num


_BENCHMARK_CLAIM = re.compile(
    r"(across the (entire |whole )?(market|industry|country|region)|(industry|national|market|nationwide|global) "
    r"(average|median|norm|standard|benchmark|rate)|\bbenchmark|compared (to|with) (other|the (national|industry|market))|"
    r"(above|below) (the )?(average|norm|typical))", re.I)
_APPLICANT_CLAIM = re.compile(r"\b(applicants?|job ?seekers?|candidate pool|applicant pool)\b", re.I)


_OF = re.compile(r"(\d[\d,]*)\s+of\s+(?:the\s+)?(?:top\s+)?(\d[\d,]*)", re.I)


def valid_of_pairs(stats: MarketStats) -> set[tuple[int, int]]:
    """(count, base) pairs that really exist in the stats, for checking phrases like '14 of 89 postings'."""
    d, s, e, sk, wm = stats.demand, stats.salary, stats.employers, stats.skills, stats.work_mode
    pairs = {(d.n_relevant, d.n_after_dedupe), (d.n_relevant, d.n_fetched_raw), (d.n_after_dedupe, d.n_fetched_raw),
             (s.n_disclosed, s.n_relevant), (s.n_usable, s.n_relevant), (s.n_usable, s.n_disclosed),
             (s.n_predicted_excluded, s.n_relevant), (e.n_with_employer, d.n_relevant), (e.n_distinct, e.n_with_employer),
             (e.n_distinct, d.n_relevant), (sk.n_with_skills, d.n_relevant), (wm.n_analysed, d.n_relevant)}
    for it in sk.top:
        pairs |= {(it.count, sk.n_with_skills), (it.count, d.n_relevant)}
    for emp in e.top:
        pairs |= {(emp.count, e.n_with_employer), (emp.count, d.n_relevant)}
    for t in d.top_titles:
        pairs.add((t.count, d.n_relevant))
    for c in wm.counts.values():
        pairs |= {(c, wm.n_analysed), (c, d.n_relevant)}
    return pairs


def bad_of_phrases(text: str, stats: MarketStats) -> list[str]:
    """'X of Y' phrases whose (X, Y) is not a real count/base pair in the stats (e.g. '11 of the top 10')."""
    ok = valid_of_pairs(stats)
    bad = []
    for m in _OF.finditer(text or ""):
        a, b = int(m.group(1).replace(",", "")), int(m.group(2).replace(",", ""))
        if (a, b) not in ok:
            bad.append(m.group(0))
    return bad


def mislabeled_range(text: str, stats: MarketStats) -> bool:
    """True if the 25th and 75th percentile pay figures are presented as the full range of salaries."""
    d = stats.salary.display
    if d.get("p25") and d.get("p75") and d["p25"] in text and d["p75"] in text:
        return not re.search(r"middle|25th|75th|quartile|interquartile|IQR", text, re.I)
    return False


def claims_benchmark(text: str) -> bool:
    """True if `text` compares against a benchmark / market average / applicants, none of which we have data for."""
    return bool(_BENCHMARK_CLAIM.search(text or "") or _APPLICANT_CLAIM.search(text or ""))


def _collect_percents(obj: Any, out: set[float]) -> None:
    """Percentages that really exist in the stats: every fractional float (0-1) x 100."""
    if isinstance(obj, float) and 0 < obj <= 1:
        out.add(round(obj * 100, 1))
        out.add(float(round(obj * 100)))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_percents(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_percents(v, out)


def unsupported_numbers(text: str, stats: MarketStats, extra: Optional[dict] = None) -> list[str]:
    """Numbers in `text` that cannot be traced to the stats (or plan).

    Small integers (<=5) and plausible years are allowed ("top 3", "2026").
    """
    allowed: set[float] = set()
    _collect_numbers(stats.model_dump(), allowed)
    if extra:
        _collect_numbers(extra, allowed)
    # "the middle 50%" names the interquartile range; it is a definition, not a data claim
    text = re.sub(r"middle\s+50\s?%", "middle half", text or "", flags=re.I)
    pcts: set[float] = set()
    _collect_percents(stats.model_dump(), pcts)
    bad = []
    for mt in _NUM.finditer(text or ""):
        m = mt.group(0)
        if (text or "")[mt.end(): mt.end() + 2].lower() in ("st", "nd", "rd", "th"):
            continue  # ordinals such as "25th percentile"
        try:
            x = float(m.replace(",", ""))
        except ValueError:
            continue
        if (text or "")[mt.end(): mt.end() + 3].lstrip().startswith("%"):
            # A percentage must be a real percentage from the stats, not a count that happens to match
            # ("16 of 86" is 19%, not "16%").
            if x not in (0, 100) and not any(abs(x - p) <= 0.51 for p in pcts):
                bad.append(m + "%")
            continue
        if x <= 5 or x in WINDOW_NUMBERS or 2000 <= x <= 2100 and x == int(x):
            continue
        if any(abs(x - a) <= max(0.51 if a >= 1 else 0.0051, 0.005 * abs(a)) for a in allowed):
            continue
        bad.append(m)
    return bad
