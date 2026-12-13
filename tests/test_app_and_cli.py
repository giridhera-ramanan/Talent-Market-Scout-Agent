"""Smoke tests for the UI and CLI using the offline demo mode (no keys, synthetic data)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def fast_streamlit(monkeypatch):
    # Streamlit's is_repl() calls inspect.stack(), which takes ~30s under pytest's deep stack.
    monkeypatch.setattr("streamlit.env_util.is_repl", lambda: False)


def test_streamlit_ui_handles_the_pause(monkeypatch):
    monkeypatch.setenv("SCOUT_DEMO_MODE", "1")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    at.text_input(key="role").input("Engineer")
    at.text_input(key="location").input("Texas")
    at.button(key="go").click().run()
    assert not at.exception and not at.error
    # the run is paused: the UI is asking the clarifying questions
    assert "A few quick questions" in [s.value for s in at.subheader]
    fields = [t for t in at.text_input if t.key and t.key.startswith("ans_")]
    assert 1 <= len(fields) <= 3
    fields[0].input("software")
    fields[1].input("Austin")
    next(b for b in at.button if b.label == "Continue").click().run()
    assert not at.exception and not at.error
    body = " ".join(m.value for m in at.markdown)
    assert "Talent Market Brief: Software Engineer" in body and "Questions asked and answers given" in body


def test_streamlit_ui_plan_approval(monkeypatch):
    monkeypatch.setenv("SCOUT_DEMO_MODE", "1")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.text_input(key="role").input("Data Analyst")
    at.text_input(key="location").input("Austin, Texas")
    at.checkbox(key="approve_plan").check()
    at.button(key="go").click().run()
    assert "Review the search plan" in [s.value for s in at.subheader]
    next(b for b in at.button if b.label == "Approve as is").click().run()
    assert not at.exception and "Talent Market Brief" in " ".join(m.value for m in at.markdown)


def test_cli_demo_writes_sample_files(tmp_path):
    out = tmp_path / "run"
    r = subprocess.run(
        [sys.executable, "run_cli.py", "--role", "Engineer", "--location", "Texas", "--demo",
         "--answers", json.dumps(["software", "Austin"]), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr
    assert json.loads((out / "brief.json").read_text(encoding="utf-8"))["status"] == "ok"
    assert (out / "brief.md").read_text(encoding="utf-8").startswith("# Talent Market Brief")
    q = json.loads((out / "questions.json").read_text(encoding="utf-8"))
    assert q["pauses"][0]["type"] == "clarify" and q["pauses"][0]["answers"] == ["software", "Austin"]


def test_cli_reports_missing_keys(tmp_path):
    env = {**os.environ, "ADZUNA_APP_ID": "", "ADZUNA_APP_KEY": ""}  # empty also stops .env filling them
    r = subprocess.run([sys.executable, "run_cli.py", "--role", "x", "--location", "y"], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", env=env, timeout=60)
    assert r.returncode == 2 and "ADZUNA" in r.stderr
