"""Helpers to run the graph and handle its pauses (used by the CLI, tests and demos)."""
from __future__ import annotations

import uuid
from typing import Any, Callable, Optional

from langgraph.types import Command


def make_input(role: str, location: str, *, details: str = "", seniority: str = "", work_mode: str = "",
               currency: str = "", plan_approval: bool = False, user_id: str = "") -> dict:
    return {
        "raw_request": {"role": role, "location": location, "details": details, "seniority": seniority,
                        "work_mode": work_mode, "currency": currency},
        "plan_approval": plan_approval, "user_id": user_id or "",
        "qa_log": [], "plan_history": [], "raw_postings": [], "fetch_log": [], "api_errors": [],
        "batch_results": [], "warnings": [], "broaden_notes": [],
    }


def make_config(thread_id: Optional[str] = None, max_concurrency: int = 4) -> dict:
    return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())},
            "max_concurrency": max_concurrency, "recursion_limit": 80}


def pending_interrupt(result: dict) -> Optional[dict]:
    """Payload of the pause the graph is waiting on, or None if the run finished."""
    intr = result.get("__interrupt__") if isinstance(result, dict) else None
    return intr[0].value if intr else None


def drive(graph, initial: dict, config: dict, responder: Callable[[dict], Any], max_pauses: int = 8):
    """Run to completion, answering each pause with responder(payload). Returns (final_state, pauses)."""
    out = graph.invoke(initial, config)
    pauses = []
    for _ in range(max_pauses):
        payload = pending_interrupt(out)
        if payload is None:
            break
        answer = responder(payload)
        pauses.append((payload, answer))
        out = graph.invoke(Command(resume=answer), config)
    return out, pauses
