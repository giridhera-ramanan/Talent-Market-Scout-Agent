# Talent Market Scout Agent

A human-in-the-loop AI agent (LangGraph + LangChain) that turns a hiring request such as
*"Data Analyst, Bangalore"* into an evidence-backed **talent market brief**: how many jobs are open,
what they pay, which skills employers ask for, and how hard the role will be to hire.

It asks you when the request is ambiguous, pulls real postings from the Adzuna API through a tool-calling
model, analyses them in parallel batches, and writes a structured brief (JSON + Markdown) in which every
number is computed in code from the postings.

## How it works

```mermaid
graph TD;
  START([start]) --> intake --> assess_request
  assess_request -- unclear --> clarify["clarify  ⏸ interrupt()"]
  clarify -- "resume(answers)" --> assess_request
  assess_request -- clear --> plan_search
  assess_request -- "no supported country" --> empty_brief
  plan_search -- "plan_approval on" --> approve_plan["approve_plan  ⏸ interrupt()"]
  plan_search -- off --> fetch_postings
  approve_plan --> fetch_postings["fetch_postings (LLM + search_jobs tool)"]
  fetch_postings --> dedupe_filter
  dedupe_filter -- "too few, retries < 2" --> broaden_search --> fetch_postings
  dedupe_filter -- "enough, or retries used up" --> analyse_batch["analyse_batch × N (Send, parallel)"]
  dedupe_filter -- "nothing at all" --> empty_brief
  analyse_batch --> aggregate
  aggregate -- "0 relevant" --> empty_brief
  aggregate --> write_brief --> assemble_brief --> END([end])
  empty_brief --> END
```

(Generated from the compiled graph: `graph.get_graph().draw_mermaid()`.)

### The two routing decisions (conditional edges)
| Decision | Router | Outcomes |
|---|---|---|
| **Request clear?** | `route_clarity` | unclear → `clarify` (pause) · clear → `plan_search` · no supported country → `empty_brief` |
| **Enough postings?** | `route_after_dedupe` | `< 30` title-matching postings and `< 2` retries → `broaden_search` → fetch again · otherwise → fan out batches · zero postings → `empty_brief` |

Plus two optional ones: `route_plan` (approve the plan or not) and `route_after_aggregate` (no relevant postings).

### Typed state, field by field (`scout/state.py`)
| Field | Purpose |
|---|---|
| `raw_request`, `user_id`, `plan_approval` | Input: role/location/details, key for long-term memory, whether to pause on the plan |
| `prefs`, `pref_notes` | Preferences loaded from the LangGraph **Store** (saved currency, default country) and a note when one filled a gap |
| `request`, `country_code` | The *resolved* request (after clarification) and the Adzuna country it maps to |
| `is_clear`, `questions`, `clarify_rounds` | Drive the "Request clear?" decision and the pause |
| `qa_log` *(append)* | Every question and answer, surfaced in the brief's run notes |
| `assumptions` | What the agent assumed instead of asking (overwritten each assessment so stale ones vanish) |
| `plan`, `plan_history` *(append)*, `plan_edited_by_user` | Current search plan, every plan used (so relevance sees all title variants), whether the user edited it |
| `broaden_count`, `broaden_notes` *(append)* | Retry counter (max 2) and a human-readable record of each widening |
| `raw_postings` *(append)*, `fetch_log` *(append)*, `api_errors` *(append)* | Everything fetched across rounds, one entry per tool call, API problems |
| `postings`, `dedupe_removed`, `over_cap_dropped`, `heuristic_relevant` | De-duplicated, capped, relevance-ordered postings and the count that drives "enough?" |
| `batch_results` *(append)* | One result per `Send` branch; the reducer is what makes parallel fan-in safe |
| `stats` | `MarketStats`: all numbers, computed in code |
| `draft`, `brief`, `brief_markdown` | The LLM's wording/judgement, the final validated `MarketBrief`, and its rendering |
| `warnings` *(append)* | Degradations (failed batch, fallback used, ...) shown in the brief |

*(append)* = reducer `operator.add`; all other fields are overwritten. State holds plain JSON types only, so any checkpointer can serialise it.

## Design decisions worth knowing

- **The LLM judges, code counts.** Models extract per-posting facts (relevant? which skills?) and write wording. Counts, medians, percentiles, shares, confidence tags and the salary band are computed in `scout/stats.py`, so every figure traces to postings and is reproducible. The brief also stores the full `stats` object.
- **Number audit.** After the model writes the brief, a check rejects any number that is not traceable to the stats (and any `evidence_key` that does not exist). The model is told exactly what was wrong and retries.
- **Tool calling with guardrails.** `search_jobs` is a `@tool` bound to the model; the model decides which title variants to query and whether to fetch more pages. The node pins `where`, `country_code`, `max_days_old` and `title_only` to the approved plan, caps total API calls (8 per fetch), skips duplicate calls, and falls back to direct fetching if the model makes no calls. The tool returns a compact summary to the model and the full postings as the `ToolMessage` artifact, which keeps context small.
- **Pay is handled honestly.** API-*predicted* salaries are **not** counted as disclosed. Hourly and monthly figures are detected by magnitude against a per-currency floor and annualised; junk ranges and implausible values are dropped. All of this is reported in the run notes. Currency conversion (optional) is one multiplication with a public ECB rate, and falls back to local currency if the lookup fails.
- **Skills** are counted once per posting after merging variants ("Postgres" = "PostgreSQL" = "psql"; "JS" = "JavaScript").
- **Batching.** Postings are analysed in batches of 40 via `Send` (parallel, `max_concurrency=4`) rather than only above 200, because per-item extraction quality drops on long lists; with 200+ postings you simply get 5+ batches. A failed batch degrades that part of the analysis (title heuristic for relevance, skills omitted) instead of failing the run.
- **Structured output everywhere** via Pydantic. `LLMGateway.structured` tries the primary model, then once more with the validation error fed back, then a fallback model. If all fail the node degrades (e.g. a template brief built from the stats).

### Confidence tags (thresholds are in `Settings`, rationale in `stats.confidence_for`)
`n` = postings with usable data behind the finding.

| Tag | Rule |
|---|---|
| **High** | `n >= 30`, and (for a specific skill) at least 5 postings mention it |
| **Medium** | `10 <= n < 30`, or capped (below) |
| **Low** | `n < 10`, or a finding that rests on fewer than 3 mentions |

Caps: skill findings never exceed **Medium** because skills are mined from Adzuna's ~500-character snippets, so shares are underestimates; failed batches cap skill findings at Medium. Each insight also stores a one-line `confidence_reason`.

### Hiring outlook
The model picks exactly one of *Favourable / Competitive / Hard to fill* using the rubric from the brief and demand-side signals (volume, number of employers, skill-stack depth, pay spread), with a rule-based fallback. **We only see postings, not candidate supply**, so this is a proxy and the brief says so.
With zero usable data the brief has `status: "no_data"` and *no* outlook, instead of inventing one (deliberate deviation from "exactly one outlook", and the only one).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in GROQ_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
```

- Free Adzuna key: https://developer.adzuna.com/ (the free tier is rate-limited, so each run is capped at 8 API calls per search round).
- The sample runs use Groq's free tier (`openai/gpt-oss-120b`), which `.env.example` is set up for. Free tiers have small token limits, so batches are small (10) and run one at a time.
- Another provider: change `SCOUT_MODEL` (for example `openai:gpt-4.1`) and install its LangChain package.

## Run

```bash
# CLI (interactive: it will ask you the clarifying questions in the terminal)
python run_cli.py --role "Data Analyst" --location "Bangalore"
python run_cli.py --role "Engineer" --location "Texas" --out samples/02_ambiguous_engineer_texas
python run_cli.py --role "Data Analyst" --location "London" --currency USD --approve-plan

# Web UI (handles both pauses)
streamlit run app.py
```

**No keys? Offline demo:** `python run_cli.py --role Engineer --location Texas --demo` or `SCOUT_DEMO_MODE=1 streamlit run app.py` runs the real graph with a scripted model and synthetic postings, so you can see the pause and resume. Its output is synthetic: never use it as a sample run.

Two sample runs (one clear, one ambiguous) are in [`samples/`](samples/).

### Deploying the UI
Streamlit Community Cloud: point it at `app.py`, add `GROQ_API_KEY`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` and the `SCOUT_*` settings from `.env.example` as app secrets (top-level secrets are exposed as environment variables). The checkpointer and store are in-memory, so they live as long as the server process.

## Tests

```bash
python -m pytest -q
```
85 offline tests (no network, no keys): the real `@tool` code runs against a fake Adzuna HTTP layer and the graph runs against a scripted chat model. They cover the clear and ambiguous flows (including that the run is parked at `clarify` on the same thread and resumes), vague answers, the retry loop, >200 postings in batches, API failures and rate limits, malformed LLM output (repair, fallback model, template), hallucinated numbers, plan editing, long-term memory, currency conversion, the Streamlit UI through its pause, and the CLI.

## Edge cases and how they are handled
| Case | Behaviour |
|---|---|
| >200 postings | Batches of 40 in parallel via `Send`, merged deterministically; cap of 600 analysed (rest reported in warnings) |
| Niche role / small location | Broadens at most twice (more titles + wider dates, then wider location and any-field match), then continues and says so |
| Vague request or vague answer | Max 2 clarification rounds; then proceeds on stated assumptions |
| Unsupported country | Asks which country; if still unknown, returns a `unsupported_location` brief without searching |
| Missing / hourly / monthly / predicted pay | See "Pay is handled honestly"; counts of each are in the run notes |
| API 429 / 5xx / timeout / bad JSON | Retries with backoff; then returns an error to the model; a run with no data returns a `no_data` brief explaining why |
| LLM returns malformed output | Repair attempt, fallback model, then graceful degradation |

## Known limitations
See [`WRITEUP.md`](WRITEUP.md) for the honest list. In short: skills come from truncated snippets; most postings do not disclose pay; the outlook is demand-side only; the relevance pre-check is a title heuristic; checkpointer and store are in-memory; and the free-tier token quota can cut model analysis short.

## Layout
```
scout/        config, schemas (Pydantic), state, stats (all numbers), tools (@tool), llm (gateway),
              prompts, graph (nodes + wiring), brief (assembly), render (Markdown), runner, demo, fx
app.py        Streamlit UI          run_cli.py   CLI
tests/        offline tests + fakes samples/     two sample runs
```
