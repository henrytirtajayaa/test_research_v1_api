"""Compare the pipeline variants side by side (an ablation).

    method1               single agent, structured prompt
    method1+2             single agent, plus the pseudocode step
    multi_agent           Preprocessor + Classifier + Synthesizer + Validator, NO retry (Method 4)
    multi_agent+feedback  the same with the retry loop, default 3 retries (Methods 3 and 4)

    python -m app.compare_methods cases.json --runs 3 --out compare_results.json

cases.json: [{"name": "...", "text": "...", "input_type": "real_code",
              "expected_algorithm": "dijkstra", "expected_result": {"path_length": 8.0}}, ...]
`input_type`, `expected_algorithm` and `expected_result` are optional.
`expected_result` holds values the algorithm result must contain (for example path_length or
total_weight). Use it only for cases that give the graph explicitly, where the right answer is known.

How to read the numbers:
- validity_rate_pct uses the SAME constraints the Validator Agent enforces, so the multi-agent
  modes are partly graded on what they are trained to satisfy. Treat it as "constraint compliance".
- algorithm_accuracy_pct and result_accuracy_pct compare against answers you wrote in the case file.
  They do not depend on the Validator, so they are the fair measures across modes.
- A generation that raises an error scores validity 0 and counts as incorrect where an answer is expected.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import defaultdict
from functools import partial

from app.agents.graph_planner import run_graph_planner
from app.agents.pseudocode_planner import run_pseudocode_graph_planner
from app.multi_agent.models import PipelineConfig
from app.multi_agent.pipeline import run_multi_agent_graph_planner
from app.validity import check_validity, validity_rate

MODES = {
    "method1": run_graph_planner,
    "method1+2": run_pseudocode_graph_planner,
    "multi_agent": partial(run_multi_agent_graph_planner, config=PipelineConfig(max_retries=0)),
    "multi_agent+feedback": run_multi_agent_graph_planner,
}
RESULT_TOLERANCE = 1e-6


def _result_matches(spec: dict, expected: dict) -> bool:
    """True if every expected key is in the algorithm result with the same value."""
    actual = spec.get("algorithm_result") or {}
    for key, value in expected.items():
        if key not in actual:
            return False
        got = actual[key]
        same = abs(got - value) <= RESULT_TOLERANCE if isinstance(value, (int, float)) and isinstance(got, (int, float)) else got == value
        if not same:
            return False
    return True


async def generate(planner, case: dict) -> dict:
    """Run one generation and return one result row (never raises)."""
    expected_algorithm, expected_result = case.get("expected_algorithm"), case.get("expected_result")
    # An error counts as incorrect wherever an answer is expected, so a crash is never a free pass.
    row = {"case": case["name"], "input_type": case.get("input_type", "unlabelled"),
           "error": None, "algorithm": None,
           "algorithm_correct": None if expected_algorithm is None else False,
           "result_correct": None if expected_result is None else False,
           "validity": 0.0, "violated": [], "tokens": 0, "pseudocode_status": None,
           "attempts": None, "pipeline_status": None}
    start = time.perf_counter()
    try:
        spec, tokens = await planner(case["text"])
    except Exception as exc:
        row["error"] = str(exc)
    else:
        result = check_validity(spec)
        pipeline = spec.get("pipeline") or {}
        row.update(algorithm=spec["algorithm"], validity=result.score, violated=list(result.violated),
                   tokens=tokens, pseudocode_status=spec.get("pseudocode_status"),
                   attempts=pipeline.get("attempts"), pipeline_status=pipeline.get("status"))
        if expected_algorithm is not None:
            row["algorithm_correct"] = spec["algorithm"] == expected_algorithm
        if expected_result is not None:
            row["result_correct"] = _result_matches(spec, expected_result)
    row["seconds"] = round(time.perf_counter() - start, 2)
    return row


def _stats(rows: list[dict]) -> dict:
    graded = [r["algorithm_correct"] for r in rows if r["algorithm_correct"] is not None]
    results = [r["result_correct"] for r in rows if r["result_correct"] is not None]
    attempts = [r["attempts"] for r in rows if r["attempts"] is not None]
    return {
        "generations": len(rows),
        "errors": sum(r["error"] is not None for r in rows),
        "validity_rate_pct": round(validity_rate([r["validity"] for r in rows]), 2),
        "algorithm_accuracy_pct": round(100 * sum(graded) / len(graded), 2) if graded else None,
        "result_accuracy_pct": round(100 * sum(results) / len(results), 2) if results else None,
        "avg_attempts": round(sum(attempts) / len(attempts), 2) if attempts else None,
        "exhausted": sum(r["pipeline_status"] == "exhausted" for r in rows),
        "avg_tokens": round(sum(r["tokens"] for r in rows) / len(rows)) if rows else 0,
        "avg_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 2) if rows else 0,
        "pseudocode_fallbacks": sum(r["pseudocode_status"] not in (None, "ok") for r in rows),
    }


def summarize(rows: list[dict]) -> dict:
    """Overall and per-input-type statistics for each mode."""
    summary: dict = {}
    for mode in MODES:
        mode_rows = [r for r in rows if r["mode"] == mode]
        by_type = defaultdict(list)
        for r in mode_rows:
            by_type[r["input_type"]].append(r)
        summary[mode] = {"overall": _stats(mode_rows), "by_input_type": {t: _stats(v) for t, v in by_type.items()}}
    return summary


async def compare(cases: list[dict], runs: int, delay: float) -> list[dict]:
    rows = []
    for case in cases:
        for run in range(runs):
            for mode, planner in MODES.items():  # alternate modes so both see similar load
                row = await generate(planner, case)
                rows.append({**row, "mode": mode, "run": run})
                await asyncio.sleep(delay)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases_file")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to wait between calls (rate limits)")
    parser.add_argument("--out", default="compare_results.json")
    args = parser.parse_args()
    with open(args.cases_file, encoding="utf-8") as f:
        cases = json.load(f)
    rows = asyncio.run(compare(cases, args.runs, args.delay))
    summary = summarize(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2))
    print(f"\nPer-generation rows saved to {args.out}")


if __name__ == "__main__":
    main()
