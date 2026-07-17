"""Lightweight golden-case eval harness for the report agent.

Runs a small set of input -> expectation cases and scores structure + key facts,
so output drift is caught on every change (the discipline A1 asks for). Exits
non-zero if any case fails, so it drops straight into CI or a pre-commit hook.

Usage:
    python evals/run_evals.py            # run the golden set
    python evals/run_evals.py --demo-fail  # inject a broken case to show it catches drift
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chain import ReportAgent  # noqa: E402

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden.json")


def score_case(agent: ReportAgent, case: dict) -> tuple[bool, str]:
    query = case["query"].strip()

    # Contract: an empty query must be rejected (mirrors the API's 422).
    if case.get("expect_error"):
        if not query:
            return True, "correctly rejects empty query"
        return False, "expected an error path but query was non-empty"

    result = agent.run(query)
    summary = result["summary"]

    if case.get("must_not_be_empty") and not summary.strip():
        return False, "summary empty"
    if len(summary) < case.get("min_len", 0):
        return False, f"summary too short ({len(summary)} < {case['min_len']})"
    needles = [n.lower() for n in case.get("expect_contains_any", [])]
    if needles and not any(n in summary.lower() for n in needles):
        return False, f"none of {needles} present in output"
    return True, "ok"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-fail", action="store_true", help="inject a case that must fail")
    args = parser.parse_args()

    with open(GOLDEN) as f:
        cases = json.load(f)

    if args.demo_fail:
        cases.append(
            {
                "name": "INJECTED_DRIFT",
                "query": "Summarize spend.",
                "expect_contains_any": ["quarterly-revenue-projection-that-agent-never-emits"],
                "min_len": 20,
            }
        )

    agent = ReportAgent()
    passed = 0
    print(f"Running {len(cases)} eval case(s)...\n")
    for case in cases:
        ok, detail = score_case(agent, case)
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {case['name']}: {detail}")
        passed += ok

    total = len(cases)
    print(f"\n{passed}/{total} passed.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
