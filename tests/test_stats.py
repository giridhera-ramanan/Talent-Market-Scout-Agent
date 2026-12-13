from scout.config import Settings
from scout.schemas import MarketStats, SalaryStats, SkillItem, SkillStats
from scout.stats import (
    bad_of_phrases, mislabeled_range,
    claims_benchmark,
    claims_supply,
    annual_salary, canonical_skill, compute_stats, confidence_for, dedupe_postings, is_title_relevant,
    percentile, skills_for_posting, unsupported_numbers,
)


def P(**kw):
    base = {"id": "1", "title": "Data Analyst", "company": "Acme Inc", "location": "Austin, Texas",
            "description": "", "created": "", "salary_min": None, "salary_max": None, "salary_is_predicted": False}
    base.update(kw)
    return base


# ------------------------------------------------------------------ salary
def test_salary_annual_passes_through():
    assert annual_salary(P(salary_min=60_000, salary_max=80_000), "USD") == (70_000, "ok")


def test_salary_hourly_is_annualised():
    val, why = annual_salary(P(salary_min=40, salary_max=50), "USD")
    assert why == "hourly" and val == 45 * 2080


def test_salary_monthly_is_annualised():
    val, why = annual_salary(P(salary_min=5_000, salary_max=7_000), "USD")
    assert why == "monthly" and val == 6_000 * 12


def test_salary_inr_monthly_and_annual():
    assert annual_salary(P(salary_min=50_000, salary_max=50_000), "INR")[1] == "monthly"
    assert annual_salary(P(salary_min=600_000, salary_max=900_000), "INR")[1] == "ok"


def test_predicted_salary_is_not_a_disclosure():
    assert annual_salary(P(salary_min=60_000, salary_max=80_000, salary_is_predicted=True), "USD") == (None, "predicted")


def test_missing_and_junk_salary():
    assert annual_salary(P(), "USD") == (None, "none")
    assert annual_salary(P(salary_min=10_000, salary_max=200_000), "USD")[1] == "outlier"   # junk range
    assert annual_salary(P(salary_min=600, salary_max=700), "USD")[1] == "outlier"          # ambiguous magnitude
    assert annual_salary(P(salary_min=50_000_000, salary_max=50_000_000), "USD")[1] == "outlier"


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([10], 0.25) == 10
    assert percentile([0, 100], 0.25) == 25


# ------------------------------------------------------------------ skills
def test_spelling_variants_merge():
    assert canonical_skill("Postgres")[1] == canonical_skill("PostgreSQL")[1] == "PostgreSQL"
    assert canonical_skill("powerbi")[1] == canonical_skill("Power BI")[1] == "Power BI"
    assert canonical_skill("JS")[1] == "JavaScript"


def test_noise_is_dropped():
    assert canonical_skill("communication skills") is None
    assert canonical_skill("x" * 60) is None


def test_skills_counted_once_per_posting():
    found = skills_for_posting(["SQL", "sql", "Postgres", "PostgreSQL", "Python"])
    assert sorted(found.values()) == ["PostgreSQL", "Python", "SQL"]


# ------------------------------------------------------------------ dedupe / relevance
def test_dedupe_by_id_and_by_content():
    posts = [
        P(id="a"), P(id="a"),                                   # same id
        P(id="b", company="Acme Ltd"),                          # same job, company suffix differs
        P(id="c", company="Other Co"),
    ]
    out, removed = dedupe_postings(posts)
    assert len(out) == 2 and removed == 2


def test_dedupe_keeps_richer_duplicate():
    a = P(id="a")
    b = P(id="b", salary_min=1, salary_max=2)
    out, _ = dedupe_postings([a, b])
    assert out[0]["id"] == "b"


def test_dedupe_does_not_merge_anonymous_ads_with_different_text():
    out, removed = dedupe_postings([P(id="a", company="", description="alpha"), P(id="b", company="", description="beta")])
    assert len(out) == 2 and removed == 0


def test_title_relevance():
    assert is_title_relevant("Senior Data Analysts - Marketing", ["Data Analyst"])
    assert not is_title_relevant("Data Entry Clerk", ["Data Analyst"])
    assert not is_title_relevant("Civil Engineer", ["Software Engineer"])


# ------------------------------------------------------------------ confidence
def test_confidence_thresholds():
    s = Settings()
    assert confidence_for(50, "salary", s)[0] == "High"
    assert confidence_for(15, "salary", s)[0] == "Medium"
    assert confidence_for(4, "salary", s)[0] == "Low"


def test_skill_confidence_is_capped_and_needs_support():
    s = Settings()
    assert confidence_for(200, "skills", s, supporting=150)[0] == "Medium"   # snippet cap
    assert confidence_for(200, "skills", s, supporting=2)[0] == "Low"
    # a disclosure RATE with few disclosers is still well supported: the base is all relevant postings
    assert confidence_for(48, "salary", s, supporting=4)[0] == "High"


# ------------------------------------------------------------------ number audit
def _stats():
    return MarketStats(
        salary=SalaryStats(currency="USD", n_relevant=40, n_disclosed=20, n_usable=18, median=85000.0, p25=70000.0,
                           p75=99000.0, disclosure_rate=0.5, display={"median": "$85,000", "p25": "$70,000", "p75": "$99,000"}),
        skills=SkillStats(n_with_skills=40, top=[SkillItem(skill="Python", count=22, share=0.55)]))


def test_audit_accepts_traceable_numbers():
    txt = "Median pay is $85,000 and 55% of 40 postings want Python (22 postings). Half (50%) disclose pay."
    assert unsupported_numbers(txt, _stats()) == []


def test_audit_flags_invented_numbers():
    bad = unsupported_numbers("There are 9,999 openings and pay is 12.5 LPA.", _stats())
    assert "9,999" in bad and "12.5" in bad


# ------------------------------------------------------------------ compute_stats end to end
def test_compute_stats_counts_and_merges():
    posts = [P(id=str(i), title="Data Analyst", company=f"C{i % 3}", created="2026-12-10T00:00:00Z",
               salary_min=60_000 + i * 1000, salary_max=70_000 + i * 1000) for i in range(6)]
    posts.append(P(id="x", title="Chef", company="Kitchen"))
    items = [{"id": str(i), "relevant": True, "skills": ["Postgres", "PostgreSQL", "SQL"], "work_mode": "remote"}
             for i in range(6)] + [{"id": "x", "relevant": False, "skills": [], "work_mode": "unknown"}]
    st = compute_stats(postings=posts, batch_results=[{"ok": True, "items": items}], variants=["Data Analyst"],
                       local_currency="USD", target_currency="USD", fx=None, window_days=30, n_raw=9, n_dupes=2,
                       n_over_cap=0, api_total=500)
    assert st.demand.n_relevant == 6 and st.demand.n_after_dedupe == 7
    assert st.skills.top[0].skill in {"PostgreSQL", "SQL"} and st.skills.top[0].count == 6   # once per posting
    assert [s.skill for s in st.skills.top].count("PostgreSQL") == 1
    assert st.salary.n_usable == 6 and st.salary.disclosure_rate == 1.0
    assert st.employers.n_distinct == 3 and st.employers.top3_share == 1.0


def test_compute_stats_falls_back_to_title_heuristic_when_batch_failed():
    posts = [P(id="1"), P(id="2", title="Chef")]
    st = compute_stats(postings=posts, batch_results=[{"ok": False, "items": []}], variants=["Data Analyst"],
                       local_currency="USD", target_currency="USD", fx=None, window_days=30, n_raw=2, n_dupes=0,
                       n_over_cap=0, api_total=None)
    assert st.demand.n_relevant == 1 and st.skills.n_with_skills == 0 and st.skills.batches_failed == 1


def test_fx_conversion_applies_once():
    posts = [P(id=str(i), salary_min=100_000, salary_max=100_000) for i in range(3)]
    st = compute_stats(postings=posts, batch_results=[], variants=["Data Analyst"], local_currency="GBP",
                       target_currency="USD", fx={"from": "GBP", "to": "USD", "rate": 1.25}, window_days=30, n_raw=3,
                       n_dupes=0, n_over_cap=0, api_total=None)
    assert st.salary.median == 125_000 and st.salary.currency == "USD"


def test_window_numbers_are_not_flagged():
    assert unsupported_numbers("Posted within the last 14 days, 7 days for a third.", _stats()) == []


def test_ordinals_are_not_flagged():
    assert unsupported_numbers("the 25th percentile and the 75th percentile", _stats()) == []
    assert unsupported_numbers("a total of 9,999 openings", _stats()) == ["9,999"]


def test_supply_claims_detected():
    assert claims_supply("Many employers and recent postings suggest a healthy supply of candidates.")
    assert claims_supply("The talent pool is deep.")
    assert not claims_supply("Many employers are hiring, so employers compete for the same profile.")


def test_supply_detection_is_broad_but_allows_negations():
    assert claims_supply("The supply appears balanced, but competition is high.")
    assert claims_supply("Candidate supply looks ample.")
    assert not claims_supply("Inferred from postings only (demand-side proxy; no candidate-supply data).")
    assert not claims_supply("Candidate supply is not observed.")
    assert not claims_supply("Supply chain analyst roles are common.")


def test_percentages_must_be_real_percentages_not_counts():
    st = _stats()                                  # disclosure_rate 0.5, skill Python share 0.55, 22 of 40
    assert unsupported_numbers("Half (50%) disclose pay and 55 % want Python.", st) == []
    assert unsupported_numbers("Only 22% want Python.", st) == ["22%"]          # 22 is a count, not a percentage
    assert unsupported_numbers("22 of 40 postings want Python.", st) == []
    assert unsupported_numbers("Only 20 % disclose pay.", st) == ["20%"]


def test_benchmark_and_applicant_claims_detected():
    assert claims_benchmark("below the median disclosure rate of 18.6% across the market")
    assert claims_benchmark("indicating a fairly dispersed applicant pool")
    assert claims_benchmark("above the industry average")
    assert not claims_benchmark("The top three employers account for 23.3% of postings.")


def test_of_phrases_must_be_real_count_base_pairs():
    st = _stats()   # n_relevant 40, 20 disclosed, 18 usable; skill Python 22 of 40
    assert bad_of_phrases("22 of 40 postings want Python", st) == []
    assert bad_of_phrases("20 of 40 disclose pay", st) == []
    assert bad_of_phrases("only 11 of the top 10 employers", st) == ["11 of the top 10"]
    assert bad_of_phrases("7 of 40 postings", st) == ["7 of 40"]


def test_p25_p75_must_not_be_called_the_range():
    st = _stats()
    assert mislabeled_range("Salaries range from $70,000 to $99,000.", st)
    assert not mislabeled_range("The middle 50% is $70,000 to $99,000.", st)
    assert not mislabeled_range("Median is $85,000.", st)


def test_middle_50_percent_phrase_is_allowed():
    assert unsupported_numbers("The middle 50% of disclosed pay is $70,000 to $99,000.", _stats()) == []
    assert unsupported_numbers("Middle 50 % of pay.", _stats()) == []
    assert unsupported_numbers("Only 50% of postings mention pay.", _stats()) == []   # real share 0.5 in stats
