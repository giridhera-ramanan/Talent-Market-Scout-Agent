"""Minimal Streamlit UI. Handles both pauses (clarifying questions, plan approval).

Run:  streamlit run app.py
Offline demo (no keys, synthetic data):  SCOUT_DEMO_MODE=1 streamlit run app.py
"""
import json
import os
import uuid

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.config import Settings
from scout.runner import make_config, make_input, pending_interrupt

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")
DEMO = os.getenv("SCOUT_DEMO_MODE") == "1"


@st.cache_resource
def get_graph():
    saver, store = MemorySaver(), InMemoryStore()
    if DEMO:
        from scout.demo import build_demo_graph
        return build_demo_graph(saver, store)
    from scout.graph import build_graph
    return build_graph(Settings.from_env(), checkpointer=saver, store=store)


def missing_config() -> list[str]:
    if DEMO:
        return []
    miss = []
    if not (os.getenv("ADZUNA_APP_ID") and os.getenv("ADZUNA_APP_KEY")):
        miss.append("ADZUNA_APP_ID / ADZUNA_APP_KEY")
    provider = Settings.from_env().model.split(":", 1)[0]
    key = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "google_genai": "GOOGLE_API_KEY", "groq": "GROQ_API_KEY"}.get(provider)
    if key and not os.getenv(key):
        miss.append(key)
    return miss


def run_graph(payload):
    """Invoke the graph (fresh input or a Command(resume=...)) on this session's thread."""
    graph = get_graph()
    with st.spinner("Agent working..."):
        try:
            st.session_state.result = graph.invoke(payload, st.session_state.cfg)
            st.session_state.error = None
        except Exception as e:  # show, don't crash the page
            st.session_state.error = f"{type(e).__name__}: {e}"


st.title("🔎 Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief. Pauses to ask you when it needs to.")
if DEMO:
    st.warning("DEMO MODE: synthetic postings and a scripted model. Not real market data.")
if (m := missing_config()):
    st.error("Missing configuration: " + ", ".join(m) + ". See .env.example (locally) or app secrets (deployed).")
    st.stop()

with st.sidebar:
    st.header("Hiring request")
    role = st.text_input("Role", key="role", placeholder="Data Analyst")
    location = st.text_input("Location", key="location", placeholder="Bangalore")
    seniority = st.text_input("Seniority (optional)", key="seniority")
    work_mode = st.selectbox("Work mode (optional)", ["", "remote", "hybrid", "onsite"], key="work_mode")
    currency = st.text_input("Report pay in currency (optional, e.g. USD)", key="currency")
    approve = st.checkbox("Let me review the search plan before fetching", key="approve_plan")
    user_id = st.text_input("User id (remembers your preferences)", key="user_id", value="demo-user")
    go = st.button("Scout the market", type="primary", key="go")

if go and not (role.strip() and location.strip()):
    st.warning("Please enter both a role and a location.")
elif go:
    st.session_state.cfg = make_config(str(uuid.uuid4()), max_concurrency=Settings.from_env().max_concurrency)
    st.session_state.result = None
    run_graph(make_input(role, location, seniority=seniority, work_mode=work_mode, currency=currency,
                         plan_approval=approve, user_id=user_id))

result = st.session_state.get("result")
if st.session_state.get("error"):
    st.error(st.session_state.error)

if result:
    payload = pending_interrupt(result)
    if payload and payload["type"] == "clarify":
        st.subheader("A few quick questions")
        st.info("The agent paused because the request is ambiguous. Your answers resume the same run.")
        with st.form(f"clarify_{payload['round']}"):
            answers = [st.text_input(q, key=f"ans_{payload['round']}_{i}") for i, q in enumerate(payload["questions"])]
            if st.form_submit_button("Continue", type="primary"):
                run_graph(Command(resume=answers))
                st.rerun()
    elif payload and payload["type"] == "approve_plan":
        plan = payload["plan"]
        st.subheader("Review the search plan")
        with st.form("plan"):
            titles = st.text_area("Job titles to search (one per line)", "\n".join(plan["title_variants"]))
            loc = st.text_input("Location", plan["location"])
            days = st.number_input("Postings from the last N days", 1, 365, plan["max_days_old"])
            target = st.number_input("Target number of postings", 10, 1000, plan["target_postings"])
            c1, c2 = st.columns(2)
            ok = c1.form_submit_button("Approve as is", type="primary")
            edit = c2.form_submit_button("Apply my edits and continue")
            if ok or edit:
                decision = "approve" if ok else {"title_variants": [t for t in titles.splitlines() if t.strip()],
                                                  "location": loc, "max_days_old": int(days), "target_postings": int(target)}
                run_graph(Command(resume=decision))
                st.rerun()
    elif "brief" in result:
        st.markdown(result["brief_markdown"])
        c1, c2 = st.columns(2)
        c1.download_button("Download Markdown", result["brief_markdown"], "market_brief.md", key="dl_md")
        c2.download_button("Download JSON", json.dumps(result["brief"], indent=2), "market_brief.json", key="dl_json")
else:
    st.write("Enter a role and location in the sidebar, then press **Scout the market**.")
