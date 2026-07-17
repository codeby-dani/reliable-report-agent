"""FastAPI service: memory-aware, reliability-wrapped report agent.

Endpoints:
  POST /report  -> generate a report; recalls similar prior turns and stores the new one
  GET  /health  -> deep check (agent constructed, memory readable)
  GET  /memory  -> inspect stored turns (demo/debug aid)
"""
from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from chain import ReportAgent
from memory import VectorMemory

app = FastAPI(title="Reliable Report Agent")

MEMORY_PATH = os.getenv("MEMORY_PATH", "memory_store.json")
agent = ReportAgent()
memory = VectorMemory(path=MEMORY_PATH)


class ReportRequest(BaseModel):
    query: str
    use_memory: bool = True


@app.post("/report")
def generate_report(request: ReportRequest) -> JSONResponse:
    query = (request.query or "").strip()
    if not query:
        return JSONResponse(status_code=422, content={"error": "query must not be empty"})

    recalled = memory.recall(query) if request.use_memory else []
    result = agent.run(query, context=recalled)
    memory.add(query, result["summary"])

    return JSONResponse(
        content={
            "summary": result["summary"],
            "degraded": result["degraded"],
            "attempts": result["attempts"],
            "recalled": recalled,
        }
    )


@app.get("/health")
def health() -> JSONResponse:
    checks = {"agent": False, "memory": False}
    try:
        checks["agent"] = agent.chain is not None
    except Exception:
        pass
    try:
        checks["memory"] = memory.size() >= 0  # readable
    except Exception:
        pass
    ok = all(checks.values())
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ok" if ok else "degraded", "checks": checks},
    )


@app.get("/memory")
def dump_memory() -> dict:
    return {
        "turns": memory.size(),
        "records": [{"query": r.query, "summary": r.summary} for r in memory.records],
    }
