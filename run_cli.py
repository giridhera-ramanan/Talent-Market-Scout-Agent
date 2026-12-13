#!/usr/bin/env python
"""Command-line runner for the Talent Market Scout agent.

Examples
  python run_cli.py --role "Data Analyst" --location "Bangalore" --out samples/01_clear_data_analyst_bangalore
  python run_cli.py --role "Engineer" --location "Texas" --out samples/02_ambiguous_engineer_texas
  python run_cli.py --role "Data Analyst" --location "London" --currency USD --approve-plan
  python run_cli.py --role "Engineer" --location "Texas" --demo     # offline, synthetic data, no keys
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from scout.config import Settings
from scout.runner import drive, make_config, make_input


def check_env(settings: Settings) -> list[str]:
    missing = []
    if not (os.getenv("ADZUNA_APP_ID") and os.getenv("ADZUNA_APP_KEY")):
        missing.append("ADZUNA_APP_ID / ADZUNA_APP_KEY (free key: https://developer.adzuna.com/)")
    provider = settings.model.split(":", 1)[0]
    key = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "google_genai": "GOOGLE_API_KEY", "groq": "GROQ_API_KEY"}.get(provider)
    if key and not os.getenv(key):
        missing.append(key)
    return missing


def main() -> int:
    ap = argparse.ArgumentParser(description="Talent Market Scout agent")
    ap.add_argument("--role", required=True)
    ap.add_argument("--location", required=True)
    ap.add_argument("--details", default="")
    ap.add_argument("--seniority", default="")
    ap.add_argument("--work-mode", default="", help="remote | hybrid | onsite")
    ap.add_argument("--currency", default="", help="report pay in this ISO currency, e.g. USD")
    ap.add_argument("--approve-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--user-id", default="", help="enables remembering preferences within this process")
    ap.add_argument("--answers", default="", help="JSON list of answers for non-interactive clarification")
    ap.add_argument("--out", default="", help="folder to save brief.json, brief.md, questions.json")
    ap.add_argument("--demo", action="store_true", help="offline demo with synthetic data (no API keys)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows defaults to cp1252

    settings = Settings.from_env()
    store = InMemoryStore()
    if args.demo:
        from scout.demo import build_demo_graph
        graph = build_demo_graph(MemorySaver(), store)
        print("[DEMO MODE: synthetic postings and a scripted model. Not a real run.]\n")
    else:
        missing = check_env(settings)
        if missing:
            print("Missing configuration (see .env.example):\n  - " + "\n  - ".join(missing), file=sys.stderr)
            return 2
        from scout.graph import build_graph
        graph = build_graph(settings, checkpointer=MemorySaver(), store=store)

    scripted = json.loads(args.answers) if args.answers else None
    log: list[dict] = []

    def responder(payload: dict):
        if payload["type"] == "clarify":
            print(f"\nThe agent needs a little more information (round {payload['round']}):")
            if scripted is not None:
                answers = scripted
                for q, a in zip(payload["questions"], answers):
                    print(f"  ? {q}\n    > {a}")
            else:
                answers = [input(f"  ? {q}\n    > ") for q in payload["questions"]]
            log.append({"type": "clarify", "questions": payload["questions"], "answers": answers})
            return answers
        print("\nProposed search plan:\n" + json.dumps(payload["plan"], indent=2))
        if scripted is not None:
            decision: object = "approve"
        else:
            raw = input("Press Enter to approve, or paste JSON edits (e.g. {\"max_days_old\": 60}): ").strip()
            decision = json.loads(raw) if raw else "approve"
        log.append({"type": "approve_plan", "plan": payload["plan"], "decision": decision})
        return decision

    initial = make_input(args.role, args.location, details=args.details, seniority=args.seniority,
                         work_mode=args.work_mode, currency=args.currency, plan_approval=args.approve_plan,
                         user_id=args.user_id or "cli-user")
    print(f"Scouting: {args.role}, {args.location} ...")
    out, _ = drive(graph, initial, make_config(max_concurrency=settings.max_concurrency), responder)
    print("\n" + out["brief_markdown"])

    if args.out:
        d = Path(args.out)
        d.mkdir(parents=True, exist_ok=True)
        (d / "brief.json").write_text(json.dumps(out["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
        (d / "brief.md").write_text(out["brief_markdown"], encoding="utf-8")
        qa = [e for e in log if e["type"] == "clarify"]
        (d / "questions.json").write_text(json.dumps(
            {"request": {"role": args.role, "location": args.location}, "pauses": log,
             "note": "No clarifying questions were asked." if not qa else ""}, indent=2, ensure_ascii=False),
            encoding="utf-8")
        print(f"\nSaved to {d}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
