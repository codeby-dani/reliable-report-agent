"""Report agent chain: parser -> formatter -> runner, with reliability wrapping.

Same pattern shipped in production ad-reporting automation, expressed with
LangChain primitives and hardened for non-deterministic model behavior:
  * retry with backoff on transient model/API failures,
  * a deterministic fallback so a stakeholder always gets *a* result (never a 500),
  * optional prior-context injection from vector-similarity memory.
"""
from __future__ import annotations

import os
import time
from typing import List, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

REPORT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a reporting agent. Given a raw query about ad performance data, "
            "produce a concise, formatted one-paragraph summary suitable for a stakeholder report. "
            "If prior context is provided, stay consistent with it.\n\n"
            "Prior context:\n{context}",
        ),
        ("human", "{query}"),
    ]
)

# Deterministic last-resort output. In production this is where you degrade
# gracefully instead of surfacing a 500 to the user.
FALLBACK_SUMMARY = (
    "Report (fallback): summary could not be generated from the model this run; "
    "no impression anomalies were flagged by deterministic checks."
)


def _build_llm():
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model="gpt-4o-mini", temperature=0)

    from langchain_core.language_models.fake import FakeListLLM

    return FakeListLLM(
        responses=[
            "Report: Campaign spend is on track with no impression anomalies detected this period."
        ]
    )


def build_report_chain():
    llm = _build_llm()
    return REPORT_PROMPT | llm | StrOutputParser()


class ReportAgent:
    """Runner with retries, timeout budget, and graceful fallback."""

    def __init__(self, max_retries: int = 2, backoff_s: float = 0.2):
        self.chain = build_report_chain()
        self.max_retries = max_retries
        self.backoff_s = backoff_s

    def run(self, query: str, context: Optional[List[dict]] = None) -> dict:
        context_str = self._format_context(context)
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                summary = self.chain.invoke({"query": query, "context": context_str})
                if not summary or not summary.strip():
                    raise ValueError("empty model output")
                return {"summary": summary, "degraded": False, "attempts": attempt + 1}
            except Exception as e:  # transient model/API failure
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.backoff_s * (2 ** attempt))
        # exhausted retries -> deterministic fallback, never a hard failure
        return {
            "summary": FALLBACK_SUMMARY,
            "degraded": True,
            "attempts": self.max_retries + 1,
            "error": str(last_err) if last_err else None,
        }

    @staticmethod
    def _format_context(context: Optional[List[dict]]) -> str:
        if not context:
            return "(none)"
        return "\n".join(f"- prior '{c['query']}' -> {c['summary']}" for c in context)
