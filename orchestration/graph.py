"""Tiered multi-agent orchestration with LangGraph.

A small but real implementation of the multi-tier pattern used for production agent
systems, expressed as a LangGraph state machine:

    Tier 1  router        -> classifies the request and routes it
    Tier 2  specialists   -> reporting | faq   (domain agents)
    Tier 3  utility        -> calc, formatter   (shared helpers)
              + a terminal graceful-fallback state

Reliability is first-class: each specialist runs through a retry helper, and any
unrecoverable failure degrades into a deterministic fallback instead of crashing the
graph. The `path` field accumulates every node visited, giving simple stdout tracing
(the seam where LangSmith/Datadog would plug in).

Runs offline with no API key: the router uses an LLM classifier when OPENAI_API_KEY is
set, otherwise a deterministic keyword router, so the whole graph is testable locally.
"""
from __future__ import annotations

import os
import time
from typing import List, TypedDict

from langgraph.graph import StateGraph, END

from chain import ReportAgent

FALLBACK_TEXT = "[fallback] Request could not be completed reliably; no result produced this run."


class OrchestrationState(TypedDict, total=False):
    query: str
    route: str
    result: str
    path: List[str]
    degraded: bool


def _retry(fn, *, attempts: int = 2, backoff: float = 0.05):
    """Run fn with retries; raise the last error if all attempts fail."""
    last = None
    for i in range(attempts + 1):
        try:
            return fn()
        except Exception as e:  # transient node failure
            last = e
            if i < attempts:
                time.sleep(backoff * (2 ** i))
    raise last


# --- Tier 1: router -------------------------------------------------------------

_REPORTING_WORDS = {"report", "reports", "reporting", "spend", "campaign", "campaigns", "ad", "ads", "impression", "impressions"}
_CALC_WORDS = {"calc", "calculate", "sum", "add", "average", "total", "plus"}


def classify(query: str) -> str:
    if os.getenv("OPENAI_API_KEY"):
        try:
            from langchain_openai import ChatOpenAI

            label = (
                ChatOpenAI(model="gpt-4o-mini", temperature=0)
                .invoke(
                    "Classify this request into exactly one word — reporting, calc, or faq:\n" + query
                )
                .content.strip()
                .lower()
            )
            if label in {"reporting", "calc", "faq"}:
                return label
        except Exception:
            pass  # fall through to deterministic router
    # deterministic keyword router (offline-safe): whole-word match, calc checked first
    tokens = {t.strip(".,!?:;'\"") for t in query.lower().split()}
    has_plus = "+" in query
    numbers = [t for t in tokens if t.lstrip("-").isdigit()]
    if tokens & _CALC_WORDS or (has_plus and numbers) or len(numbers) >= 2:
        return "calc"
    if tokens & _REPORTING_WORDS:
        return "reporting"
    return "faq"


def router_node(state: OrchestrationState) -> dict:
    route = classify(state["query"])
    return {"route": route, "path": state.get("path", []) + [f"tier1:router->{route}"]}


# --- Tier 2: domain specialists -------------------------------------------------

_report_agent = ReportAgent()


def reporting_node(state: OrchestrationState) -> dict:
    path = state.get("path", []) + ["tier2:reporting"]
    # demo hook: an explicit trigger lets us exercise the fallback path
    if "trigger-failure" in state["query"].lower():
        return {"degraded": True, "result": None, "path": path}
    try:
        out = _retry(lambda: _report_agent.run(state["query"]))
        return {"result": out["summary"], "degraded": out["degraded"], "path": path}
    except Exception:
        return {"degraded": True, "result": None, "path": path}


_FAQ = {
    "hours": "Support is available 24/7.",
    "reset": "You can reset your password from Settings > Security.",
}


def faq_node(state: OrchestrationState) -> dict:
    path = state.get("path", []) + ["tier2:faq"]
    q = state["query"].lower()
    for key, ans in _FAQ.items():
        if key in q:
            return {"result": ans, "degraded": False, "path": path}
    return {"result": "I don't have a specific answer for that yet.", "degraded": False, "path": path}


# --- Tier 3: utility ------------------------------------------------------------

def calc_node(state: OrchestrationState) -> dict:
    """A tiny utility agent: sums any integers found in the query."""
    path = state.get("path", []) + ["tier3:calc"]
    try:
        nums = [int(tok) for tok in state["query"].replace("+", " ").split() if tok.lstrip("-").isdigit()]
        if not nums:
            raise ValueError("no numbers to add")
        return {"result": f"Sum = {sum(nums)}", "degraded": False, "path": path}
    except Exception:
        return {"degraded": True, "result": None, "path": path}


def formatter_node(state: OrchestrationState) -> dict:
    """Tier-3 utility + terminal graceful-fallback: format a good result, or degrade cleanly."""
    path = state.get("path", []) + ["tier3:formatter"]
    if state.get("degraded") or not state.get("result"):
        return {"result": FALLBACK_TEXT, "degraded": True, "path": path}
    return {"result": f"[formatted] {state['result']}", "degraded": False, "path": path}


# --- Graph wiring ---------------------------------------------------------------

def build_graph():
    g = StateGraph(OrchestrationState)
    g.add_node("router", router_node)
    g.add_node("reporting", reporting_node)
    g.add_node("faq", faq_node)
    g.add_node("calc", calc_node)
    g.add_node("formatter", formatter_node)

    g.set_entry_point("router")
    g.add_conditional_edges(
        "router",
        lambda s: s["route"],
        {"reporting": "reporting", "faq": "faq", "calc": "calc"},
    )
    # every specialist funnels through the formatter (which also handles graceful fallback)
    for specialist in ("reporting", "faq", "calc"):
        g.add_edge(specialist, "formatter")
    g.add_edge("formatter", END)
    return g.compile()


def run(query: str) -> OrchestrationState:
    return build_graph().invoke({"query": query, "path": []})
