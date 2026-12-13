"""Offline demo mode: the real graph, but with a scripted model and synthetic postings.

Lets you see the pause/resume flow (CLI or UI) without any API keys. Output is SYNTHETIC
and must never be submitted as a sample run.
"""
from __future__ import annotations

import os

from langgraph.checkpoint.memory import MemorySaver


def build_demo_graph(checkpointer=None, store=None):
    import scout.tools as tools_module
    from scout.config import Settings
    from scout.graph import ScoutAgent
    from tests.fakes import FakeAdzuna, ScriptedLLM, factory_for

    os.environ.setdefault("ADZUNA_APP_ID", "demo")
    os.environ.setdefault("ADZUNA_APP_KEY", "demo")
    tools_module.requests.get = FakeAdzuna(total=160)  # patches requests.get for this process only
    settings = Settings(model="primary", fallback_model=None)
    agent = ScoutAgent(settings, factory_for(ScriptedLLM("primary")),
                       fx_lookup=lambda b, t: {"from": b, "to": t, "rate": 1.25, "date": "demo", "source": "synthetic"})
    return agent.compile(checkpointer=checkpointer or MemorySaver(), store=store)
