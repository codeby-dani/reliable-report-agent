"""Drive the tiered orchestration graph and print the path each request takes.

Shows Tier-1 routing to different Tier-2/3 specialists, plus a forced failure that
degrades into the terminal graceful-fallback state. The printed `path` is the seam
where real tracing (LangSmith/Datadog) would attach.

    python orchestration/run_demo.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestration.graph import run  # noqa: E402

QUERIES = [
    "Summarize this week's ad spend across Google and Meta.",  # -> reporting
    "How do I reset my password?",                              # -> faq
    "add 12 + 30 + 100",                                        # -> calc
    "trigger-failure: generate the campaign report",           # -> reporting -> fallback
]


def main() -> int:
    for q in QUERIES:
        state = run(q)
        print(f"\nQUERY: {q}")
        print(f"  path:    {' -> '.join(state['path'])}")
        print(f"  degraded:{state.get('degraded', False)}")
        print(f"  result:  {state['result']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
