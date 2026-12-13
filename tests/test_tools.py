import json

import requests

from scout.tools import clean_text, search_jobs
from tests.fakes import FakeAdzuna


def call(monkeypatch, fake, **kw):
    monkeypatch.setattr("scout.tools.requests.get", fake)
    args = {"what": "data analyst", "where": "Austin", "country_code": "us", **kw}
    msg = search_jobs.invoke({"name": "search_jobs", "args": args, "id": "t1", "type": "tool_call"})
    return msg, msg.artifact


def test_success_returns_summary_and_artifact(monkeypatch):
    msg, art = call(monkeypatch, FakeAdzuna(total=60))
    summary = json.loads(msg.content)
    assert summary["returned"] == 50 and summary["total_available"] == 60
    assert len(art["postings"]) == 50 and art["error"] is None
    p = art["postings"][1]
    assert "<strong>" not in p["title"] and p["salary_is_predicted"] is False and p["salary_min"]


def test_title_only_uses_title_only_param(monkeypatch):
    fake = FakeAdzuna(total=5)
    call(monkeypatch, fake)
    assert fake.calls[0]["params"]["title_only"] == "data analyst" and "what" not in fake.calls[0]["params"]
    fake2 = FakeAdzuna(total=5)
    call(monkeypatch, fake2, title_only=False)
    assert fake2.calls[0]["params"]["what"] == "data analyst"


def test_rate_limit_then_success_is_retried(monkeypatch):
    fake = FakeAdzuna(total=10, script=[429, 503])
    _, art = call(monkeypatch, fake)
    assert art["error"] is None and len(art["postings"]) == 10 and len(fake.calls) == 3


def test_persistent_server_error_returns_error_not_exception(monkeypatch):
    fake = FakeAdzuna(always=500)
    msg, art = call(monkeypatch, fake)
    assert art["error"] and "500" in art["error"] and art["postings"] == []
    assert len(fake.calls) == 3 and "error" in json.loads(msg.content)


def test_timeout_is_handled(monkeypatch):
    fake = FakeAdzuna(total=5, script=[requests.Timeout(), requests.ConnectionError(), requests.Timeout()])
    _, art = call(monkeypatch, fake)
    assert art["error"] and "Timeout" in art["error"] or "attempts" in art["error"]


def test_bad_credentials_not_retried_and_key_not_leaked(monkeypatch):
    fake = FakeAdzuna(always=401)
    msg, art = call(monkeypatch, fake)
    assert len(fake.calls) == 1 and "credentials" in art["error"]
    assert "test-secret-key" not in msg.content and "test-secret-key" not in art["error"]


def test_missing_credentials(monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID")
    _, art = call(monkeypatch, FakeAdzuna())
    assert "not set" in art["error"]


def test_unsupported_country(monkeypatch):
    _, art = call(monkeypatch, FakeAdzuna(), country_code="jp")
    assert "Unsupported country" in art["error"]


def test_invalid_json_is_retried(monkeypatch):
    class Bad:
        status_code, headers = 200, {}

        def json(self):
            raise ValueError("bad")

    calls = []

    def fake(url, params=None, timeout=None):
        calls.append(1)
        return Bad()

    _, art = call(monkeypatch, fake)
    assert len(calls) == 3 and "invalid JSON" in art["error"]


def test_clean_text():
    assert clean_text("Senior <strong>Python</strong>  Dev &amp; Lead") == "Senior Python Dev & Lead"
