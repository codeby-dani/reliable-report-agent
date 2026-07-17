# Reliable Report Agent — a small study in production agent behavior

A minimal FastAPI + LangChain (LCEL) service that turns a raw query into a formatted
report summary — the same **parser → formatter → runner** pattern I shipped in production
ad-reporting automation, distilled here to demonstrate the three things that separate a
demo from a system you can put in front of users:

1. **Reliability despite non-deterministic models** — the runner retries with backoff and,
   if the model keeps failing or returns empty, degrades to a deterministic fallback so a
   caller *always* gets a well-formed response instead of a 500. (`chain.py::ReportAgent`)
2. **Persistent context / memory** — an in-memory **vector-similarity store** (embeddings +
   cosine retrieval, persisted to JSON) recalls the most similar prior turns and feeds them
   back to the agent, so context survives across calls and restarts. (`memory.py`)
3. **A lightweight eval harness** — golden input→expectation cases scored on structure and
   key facts, exiting non-zero on drift so it drops into CI. (`evals/run_evals.py`)

> Honest scope note: this is a personal demo of *patterns*, not a re-upload of production
> code. It runs fully offline with **no API key** (a `FakeListLLM` + a local deterministic
> embedding stand in); set `OPENAI_API_KEY` to use `gpt-4o-mini` and OpenAI embeddings instead.
> The vector store is a numpy cosine-similarity index — the same retrieval logic swaps onto a
> managed vector DB without changing the agent.

## Run

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

## Try it

```bash
# generate a report (recalls similar prior turns, then stores this one)
curl -s -X POST http://127.0.0.1:8000/report \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize this week'\''s ad spend across Google and Meta."}' | python -m json.tool

# deep health check (agent + memory)
curl -s http://127.0.0.1:8000/health | python -m json.tool

# inspect persistent memory
curl -s http://127.0.0.1:8000/memory | python -m json.tool
```

Call `/report` twice with related queries and watch `recalled` populate on the second call —
that's the persistent-context loop.

## Evals

```bash
python evals/run_evals.py            # all golden cases pass
python evals/run_evals.py --demo-fail  # injects a drift case to prove the harness catches it (exits non-zero)
```

## Multi-agent orchestration (LangGraph)

A tiered orchestration pattern expressed as a LangGraph state machine:

```
Tier 1  router       -> classifies + routes the request
Tier 2  specialists  -> reporting | faq   (domain agents)
Tier 3  utility      -> calc, formatter   (+ terminal graceful-fallback state)
```

Each specialist runs through a retry helper; any unrecoverable failure degrades into a
deterministic fallback instead of crashing the graph. The accumulated `path` gives simple
stdout tracing — the seam where LangSmith/Datadog would attach.

```bash
python orchestration/run_demo.py   # shows routing to different specialists + a forced fallback
```

> Honest scope note: this is a personal demo of the *pattern* (tiered routing, state-machine
> control flow, per-node reliability), not enterprise-scale production orchestration. It runs
> offline (deterministic router with no API key; LLM classifier when `OPENAI_API_KEY` is set).

## Files
- `chain.py` — prompt + `ReportAgent` (retry / timeout budget / graceful fallback / context injection)
- `memory.py` — `VectorMemory` (pluggable embedder, cosine search, JSON persistence)
- `main.py` — FastAPI endpoints: `/report`, `/health` (deep), `/memory`
- `evals/` — `golden.json` cases + `run_evals.py` scorer
- `orchestration/` — `graph.py` (LangGraph tiered state machine) + `run_demo.py`
