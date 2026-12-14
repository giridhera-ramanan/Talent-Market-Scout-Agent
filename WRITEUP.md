# Talent Market Scout: write-up

## Architecture
A LangGraph `StateGraph` over a typed `ScoutState` (fields documented in the README). Nodes: `intake → assess_request → (clarify) → plan_search → (approve_plan) → fetch_postings → dedupe_filter → (broaden_search) → analyse_batch ×N → aggregate → write_brief → assemble_brief`. Both routing decisions are conditional edges that read state: *Request clear?* and *Enough postings?* (broaden at most twice, then continue and say so).

The central design choice is a **split of labour**: the LLM does judgement and wording (is the request clear, which postings are relevant, which skills a posting names, how to phrase insights, the outlook), while **code does all arithmetic** (counts, median/IQR, shares, confidence tags, salary band). So every number traces to postings, and a post-hoc audit rejects any number the model writes that is not in the stats. `fetch_postings` binds the Adzuna `@tool` to the model, which chooses queries and pages, but the node pins location, country and date window to the approved plan and caps API calls. Analysis is a `Send` map-reduce: postings are analysed in batches that merge through an `operator.add` reducer (the default is 40 per batch in parallel; the sample runs used 10, one at a time, to fit Groq's free tier).

The state uses only plain types because they can be saved cleanly by any checkpointer. Some fields use `operator.add` so that results from parallel branches are combined instead of overwriting each other. It also keeps the postings from earlier rounds when the search is broadened.

## Human-in-the-loop
Two pauses, both `interrupt()` inside a small node, with a `MemorySaver` and a `thread_id`. **`clarify`**: if `assess_request` finds an ambiguity that changes the search (e.g. "Engineer", "Texas"), the graph stops with 1-3 questions in the interrupt payload; `Command(resume=answers)` on the same thread writes the answers into `qa_log` and routes back to `assess_request`, so the run continues from the same point with nothing refetched. A vague answer is not asked twice: after 2 rounds the agent proceeds on recorded assumptions. **`approve_plan`** (optional) shows the search plan and accepts approval or edits. Because LangGraph re-executes the interrupted node from its top on resume, both nodes do nothing before `interrupt()`.

## Failure modes (be honest)
- **Skills come from ~500-character snippets**, not full job descriptions, so skill shares are underestimates; I cap skill findings at Medium for that reason.
- **Pay disclosure is low.** Many postings carry no pay, and Adzuna's own *predicted* salaries are excluded, so salary figures can rest on few postings (then they are tagged Low and no band is given). In a Data Analyst, Bangalore run only 5 of 43 postings disclosed pay, so no salary band is given.
- **Some errors get past the checks.** An earlier run said "52 of 52 fetched postings match" when 106 were fetched. In the Texas sample, the model suggested "Structural Engineer" for a civil engineer search and also listed it as a skill.
- **The hiring outlook is a demand-side proxy.** We see postings, not candidate supply or time-to-hire, so "Hard to fill" is an inference.
- **Relevance has two stages.** The "enough postings?" decision uses a title-token heuristic that can miss synonyms (triggering needless broadening) while the final relevance comes from the LLM per posting.
- **Location matching is delegated to Adzuna's `where` search**, so unusual spellings or very small places may return nothing or a wider area; the API's "total matching listings" is keyword-based and loose.
- **The number audit is regex-based**: it can reject valid prose (and misses number words like "a third"). It fails safe: after retries, offending sentences are replaced with wording built from the stats, or a template brief is used if there is no usable draft.
- **Free-tier quota.** In one Engineer, Texas run Groq's limit was reached and all 5 analysis batches failed. The run still finished with a brief built from the statistics, with warnings, but it had no skills.
- Checkpointer and store are in-memory: a restart loses paused runs and remembered preferences.

## What's next
1. Full job-description text (publisher or ATS feeds) so skills and pay-in-text can be extracted properly, with salary parsed from descriptions.
2. Candidate-supply and time-to-hire signals so the outlook is measured, not inferred.
3. A persistent checkpointer/store (Postgres) and tracing (LangSmith).
4. An eval set of ~20 role/location pairs with human-checked briefs, plus regression tests on prompt changes.
5. Cross-source de-duplication and a smarter relevance model (embedding similarity) replacing the title heuristic.
