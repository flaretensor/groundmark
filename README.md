# Groundmark

**Live-web search with a cited answer and a claim-by-claim check of what the fetched pages actually say.**

Ask a question. Groundmark decides what to search for and which pages to read, writes an answer with numbered links to its sources, and then checks each claim in that answer against passages from the pages it cites. You see the answer, the evidence behind every claim, and where the sources disagree or fall short.

Groundmark started as an entry in the ODSC × Nebius hackathon challenge *Build a research agent that brings its sources*.

- **Demo video:** https://youtu.be/ekJM5Sufw5w (the November 20, 2026 submission; the pipeline has changed since, as described below)
- **Author:** Flare Tensor ([@flaretensor](https://github.com/flaretensor))

## What you get

- **Answer.** A direct answer, as detailed as the question asks for. A fact taken from a source has a numbered link that opens the page; where the sources fall short, the model fills the gap from its own knowledge, and those facts have no number.
- **Claims.** The source-backed facts of the answer as short, checkable claims. Each claim is marked **Supported**, **Refuted**, **Conflicting Evidence/Cherrypicking** or **Not Enough Evidence**. Open a claim to see the exact passages the checker relied on and its one-sentence reason. If a source contradicts the answer, a warning appears under it.
- **Conflicts and gaps.** Disagreements between sources, and facts the sources didn't settle.
- **Sources.** Every search result kept for the run, marked as read for the answer or retrieved only.
- **Search details.** Each step the agent took (search, read pages, finish) with the reason it gave, stage timings, token usage, Tavily credits and estimated cost, and the full trace as JSON.

## How it works

```mermaid
flowchart LR
    Q[Question] --> D{Decide}
    D -- search --> S[Tavily Search]
    D -- read pages --> X[Tavily Extract]
    S --> D
    X --> D
    D -- finish --> W[Write answer and claims]
    W --> F[Fetch cited pages]
    F --> C[Check each claim against page passages]
    C --> R[Answer, claims, sources, trace]
```

The agent is a LangGraph `StateGraph`. `nvidia/Nemotron-3.5-Super-VL` on Nebius Token Factory makes every decision, writes the answer and checks the claims. Every model call returns a strict JSON schema.

1. **Decide.** At each step the model sees the question, the current date, the sources found so far and its remaining budget, and chooses one action: search with a new query, read up to five retrieved pages, or finish. Code enforces the limits (three searches, one page-reading call and six steps by default), refuses repeated queries and drops any source ID the model wasn't given.
2. **Search.** Tavily Search returns up to 10 results per query. Groundmark keeps its own provider-neutral record of each result (only the URL is required), removes duplicates by canonical URL and content, and gives each result an ID the model must cite exactly.
3. **Read pages.** Tavily Extract returns each page as Markdown. Groundmark splits it into structural units (headings, paragraphs, list items, table rows with their headers) with exact character offsets, ranks windows of units against the question with `Qwen/Qwen3-Embedding-8B`, and shows the best windows to the model.
4. **Write.** From up to ten sources, the model writes a cited answer, atomic claims for the facts the sources support, the conflicts it noticed and what is still missing. Where the sources don't cover part of the question, it answers that part from its own knowledge without a link. If the question can't be answered yet, for example a result that hasn't been announced, it says so and makes no claims.
5. **Check.** Groundmark fetches every page a claim cites (and reuses pages already read). For each source it picks the passages most relevant to the claims, using embeddings and, in Docker, a CPU cross-encoder, and asks the checker to judge every claim against them. A verdict of supports or refutes counts only if it names passage IDs the checker was actually shown. Otherwise it is recorded but not counted.
6. **Combine.** A claim is Supported if some source supports it and none refutes it, Refuted if the reverse, and Conflicting if both happen. A claim with neither is Not Enough Evidence, which means the fetched text doesn't establish it, not that it is false.

`GROUNDMARK_ANSWER_MODE=supported_only` restores the hackathon behavior, where the answer is rebuilt from Supported claims only.

**Safety.** Web content reaches the model as untrusted data blocks, and every prompt tells the model to ignore instructions inside them. API keys are redacted from questions and search text, and URLs or fetched pages that contain a key are dropped. The answer prompt forbids URLs and HTML, and any source ID the model invents is stripped. The UI escapes web text so a page can't inject Markdown.

**Cost control.** Before each provider call, Groundmark reserves a worst-case estimate in an append-only ledger, then records the actual usage. Default limits are 6 Tavily credits and $0.15 per run, and 1,000 credits and $5 in total. These are software estimates, not provider invoices or hard spending caps.

## Evaluation

All evaluation data is pinned to a dataset revision and file hash, and every split is frozen in [`eval/splits`](eval/splits) before any run. The `groundmark-eval` command fetches the data, runs the arms and writes private receipts with per-call usage.

### Choosing the answer judge

Benchmark answers are graded by an LLM judge against the reference answer, using the SimpleQA Verified rubric. To pick the judge, five candidates graded the same 600 human-labeled answers from EVOUNA (Natural Questions and TriviaQA, 150 per dataset × human-correct/incorrect, one answer per question). The candidates were every Nebius text model priced at or below `gpt-oss-120b`, the original judge, excluding the Nemotron family that writes the answers.

| Judge | Agrees with humans | Accepts a wrong answer | Rejects a right answer | USD per 1,000 calls |
|---|---:|---:|---:|---:|
| `MiniMaxAI/MiniMax-M3.1-Flash` | 94.3% (566/600) | 6.3% (19/300) | 5.0% (15/300) | $0.056 |
| `openai/gpt-oss-120b` | 92.8% (557/600) | 5.7% (17/300) | 8.7% (26/300) | $0.334 |
| `zai-org/GLM-5.3-Flash` | 92.8% (557/600) | 9.0% (27/300) | 5.3% (16/300) | $0.236 |
| `google/gemma-3-27b-it` | 91.0% (546/600) | 15.0% (45/300) | 3.0% (9/300) | $0.083 |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | 90.7% (536/591) | 15.6% (46/295) | 3.0% (9/296) | $0.174 |

MiniMax agreed with the human labels significantly more often than Gemma and Qwen (paired exact McNemar, Holm-adjusted p = 0.007 and 0.003). Against `gpt-oss-120b` and GLM it was 1.5 points higher, with a 95% bootstrap interval of −0.3 to +3.3 points, so that difference isn't established. MiniMax was chosen because it had the highest observed agreement, no failed calls and the lowest cost. Caveats: `gpt-oss-120b` ran earlier, with a 1,024-token output cap instead of 8,192, and its cost is averaged over a run that used two rubrics; Qwen had 9 server errors, which are excluded; GLM's 4 truncated outputs count as not correct; costs are estimates from token usage. EVOUNA answers are short, so this doesn't validate the judge on longer multi-part answers.

### FRAMES: does model-directed search help?

The main question is whether letting the model direct an iterative search beats a single search with the same generator, and at what cost in credits, tokens and latency. It is measured on [FRAMES](https://huggingface.co/datasets/google/frames-benchmark) (824 multi-hop questions with reference Wikipedia pages), split into a 50-question DEV set, whose first five questions form the smoke set, and an ordered 300-question TEST pool from which a run takes the first n.

| Arm | What changes |
|---|---|
| A0 | No search; the model answers from memory (diagnostic only) |
| A1 | One search with the question as the query (baseline) |
| A2 | One search with a query the agent writes |
| A3 | The agent loop, up to three searches |
| A4 | The FRAMES reference pages, fetched and ranked instead of searched (diagnostic) |

A1 to A4 share the generator, the answer prompt, the page-reading cap and the evidence selection; A0 uses the same model and sampling settings without sources. The primary comparison is A3 against A1 on judged correctness, with paired bootstrap intervals and exact McNemar tests. The report also gives cost, p50/p95 latency including failures, how many reference pages were found and read, and results by FRAMES reasoning type. Arms follow different search paths, so a difference compares two policies end to end rather than isolating one component, and A4 is not an upper bound: other pages can answer too, and only ranked windows of each reference page are shown.

**Status:** a five-question smoke run confirmed that every arm works end to end with the real providers (30 Tavily credits and about $0.08 of model calls before judging). Five questions say nothing about accuracy, and no DEV or TEST results exist yet.

An earlier study compared six local NLI and fact-checking models with the hosted checker on DRUID's human-labeled web evidence (`groundmark-eval checker`). It used the previous quote-based checking protocol, so its numbers don't carry over to the current checker.

## Run it

You need a Nebius Token Factory API key and a Tavily API key.

```bash
git clone https://github.com/flaretensor/groundmark
cd groundmark
cp .env.example .env    # add NEBIUS_API_KEY and TAVILY_API_KEY; .env is git-ignored
```

**Docker Compose (recommended).** This starts the API, the Streamlit UI, Postgres for LangGraph checkpoints and MLflow for traces, and turns on the CPU cross-encoder.

```bash
scripts/compose.sh up               # add --monitoring for Prometheus and Grafana
# UI http://127.0.0.1:8601 · API http://127.0.0.1:8100 · MLflow http://127.0.0.1:5100
scripts/compose.sh down
```

If a default port is taken, the script picks the next free one and writes it to `.cache/compose-ports.env`.

**Local with uv** (Python 3.13). Checkpoints go to SQLite and the cross-encoder is off.

```bash
uv sync
uv run groundmark ask "Who won the 2026 Nobel Prize in Physics, and for what?"
uv run streamlit run src/groundmark/ui.py
uv run groundmark report            # DuckDB summary of past runs
```

**Organizer entry point** (Python 3.13):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/agent.py "Your research question"
```

**Other interfaces:**
- `uv run uvicorn groundmark.api:app` serves `POST /research`, `POST /research/stream` (server-sent events), `/health` and `/metrics`.
- `uv run groundmark-mcp` exposes a `research` tool over MCP stdio.

**Settings** are read from `.env` or the environment:

| Variable | Default | Effect |
|---|---|---|
| `GROUNDMARK_ANSWER_MODE` | `synthesized` | `supported_only` rebuilds the answer from Supported claims |
| `GROUNDMARK_VERIFY_CLAIMS` | `true` | Turn the claim check off |
| `GROUNDMARK_MAX_SEARCHES` | `3` | Searches the agent may run |
| `GROUNDMARK_MAX_RESULTS` | `10` | Results kept per search (Tavily's default) |
| `GROUNDMARK_CHECKER` | `nebius` | `local-nli` checks claims with a local DeBERTa NLI model (needs the `eval` extra) |
| `GROUNDMARK_MAX_TAVILY_CREDITS`, `GROUNDMARK_MAX_USD` | `6`, `0.15` | Per-run limits |

## Trace and observability

Every run has a `run_id` and a redacted trace with the agent's steps and stop reason, per-stage latency and OpenTelemetry spans, token counts including reasoning tokens, Tavily credits and estimated cost. API keys, hidden reasoning and page text never go into the trace. In Docker, spans are exported to MLflow. Each run also writes Parquet records of its sources, claims, every claim-source check (verdict, passage IDs, page hash, status) and evidence units, which `groundmark report` summarizes with DuckDB. An optional Prometheus and Grafana profile shows live metrics.

## Limitations

- **The checker is a model, and by default the same one that writes the answer.** A verdict is the model's judgment over passages it was shown, tied to passage IDs that must exist. It isn't proof. The local NLI checker is an alternative, but its passage selection hasn't been validated on the current pipeline.
- **The answer is not filtered.** In the default mode a claim that fails the check stays in the answer and is flagged under it. Use `supported_only` to drop it.
- **Only fetched pages are checked.** Claims are checked against the pages they cite and pages the agent already read. Other sources read for the answer are listed but not checked.
- **Extracted pages can be incomplete.** Tavily's Markdown can flatten tables or drop rows, and very long pages are cut at whole units after 200,000 characters. The parser keeps every cell it receives and marks uncertain table headers, but it can't restore what the extractor left out.
- **Source quality isn't scored.** The prompts prefer official and primary sources, but nothing ranks sources by authority.
- **No accuracy results yet.** See [Evaluation](#evaluation).
- **One run at a time.** The API serves one run at a time. There's no conversational follow-up and no resume after a crash, even though checkpoints are saved.
- **The web changes.** Answers depend on what the web says when you ask. The optional replay cache is keyed by query only.
- Several limits, such as the window size and the number of passages per source, are documented defaults that haven't been tuned.

## Hackathon judging criteria

| Criterion | Weight | Where to look |
|---|---|---|
| Sourced and verifiable answers | 30% | [What you get](#what-you-get), [How it works](#how-it-works) |
| Works end to end | 25% | [Run it](#run-it), demo video |
| Usefulness | 20% | [What you get](#what-you-get) |
| Agent design | 15% | [How it works](#how-it-works), [Trace and observability](#trace-and-observability) |
| Use of Token Factory and Tavily | 10% | [How it works](#how-it-works), [Evaluation](#evaluation) |

## License

Groundmark's code is released under the [MIT License](LICENSE). Models, datasets, web pages and API services are subject to their own terms. Groundmark isn't affiliated with NVIDIA, Nebius, Tavily, Google, MiniMax or ODSC.
