import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("ADZUNA_APP_ID", "test-id")
os.environ.setdefault("ADZUNA_APP_KEY", "test-secret-key")

from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.store.memory import InMemoryStore  # noqa: E402

from scout.config import Settings  # noqa: E402
from scout.graph import ScoutAgent  # noqa: E402
from tests.fakes import FakeAdzuna, ScriptedLLM, factory_for  # noqa: E402


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("scout.tools.time.sleep", lambda s: None)


@pytest.fixture
def settings():
    return Settings(model="primary", fallback_model="fallback", min_postings=30, batch_size=40,
                    http_retries=3, backoff_base=1.0)


@pytest.fixture
def build(monkeypatch, settings):
    """build(total=120, llm=None, fallback=None, plan_approval..., store=None) -> (graph, llm, adzuna)."""
    def _build(total=120, llm=None, fallback=None, adzuna=None, store=None, settings_override=None, fx_lookup=None, **kw):
        fake = adzuna or FakeAdzuna(total=total, **kw)
        monkeypatch.setattr("scout.tools.requests.get", fake)
        llm = llm or ScriptedLLM("primary")
        agent = ScoutAgent(settings_override or settings, factory_for(llm, fallback), fx_lookup=fx_lookup)
        return agent.compile(checkpointer=MemorySaver(), store=store), llm, fake
    return _build


@pytest.fixture
def memory_store():
    return InMemoryStore()
