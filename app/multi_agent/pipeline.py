"""Orchestrator of the multi-agent graph planner  (Method 4, with Method 3's retry loop).

    Preprocessor (Method 2)                      runs once
        |
    +-> Classifier Agent   : what graph is required?
    |       |
    |   Synthesizer Agent  : build it
    |       |
    |   Validator Agent    : run the algorithm and check every constraint
    |       |
    +-- violations? --> feedback goes back to the Classifier (at most `max_retries` times)
            |
         no violations --> return the spec

If the retries run out, the best attempt is returned and `spec["pipeline"]["status"]` is "exhausted".
The single-agent `run_graph_planner` is not touched; this module is a separate entry point.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Awaitable, TypeVar

from app.multi_agent import classifier, synthesizer, validator
from app.multi_agent.models import (
    AgentOutputError, Feedback, PipelineConfig, Requirements, StageRecord, ValidationReport, Violation,
)
from app.multi_agent.preprocessor import prepare_input

T = TypeVar("T")


@dataclass(frozen=True)
class _Attempt:
    number: int
    requirements: Requirements | None
    report: ValidationReport


async def _run_llm_stage(trace: list[StageRecord], attempt: int, stage: str, call: Awaitable[tuple[T, int]]) -> T:
    """Await an LLM agent call and record its tokens and time, also when it fails."""
    start = time.perf_counter()
    try:
        value, tokens = await call
    except AgentOutputError as err:
        trace.append(StageRecord(attempt, stage, err.tokens, round(time.perf_counter() - start, 2), "unusable output"))
        raise
    trace.append(StageRecord(attempt, stage, tokens, round(time.perf_counter() - start, 2)))
    return value


def _run_validator(trace, attempt, original, requirements, raw_spec) -> ValidationReport:
    start = time.perf_counter()
    report = validator.validate(original, requirements, raw_spec)
    detail = "passed" if report.passed else f"{len(report.violations)} violation(s)"
    trace.append(StageRecord(attempt, "validator", 0, round(time.perf_counter() - start, 2), detail))
    return report


async def _attempt(number, prepared, feedback, trace) -> tuple[_Attempt, dict | None]:
    """One pass through Classifier, Synthesizer and Validator. Returns the attempt and the raw graph."""
    requirements, raw_spec = None, None
    try:
        requirements = await _run_llm_stage(trace, number, "classifier", classifier.classify(prepared.planner_input, feedback))
        raw_spec = await _run_llm_stage(trace, number, "synthesizer",
                                        synthesizer.synthesize(prepared.planner_input, requirements, feedback))
    except AgentOutputError as err:
        report = ValidationReport((Violation("invalid_agent_output", str(err)),), None, 0.0)
    else:
        report = _run_validator(trace, number, prepared.original, requirements, raw_spec)
    return _Attempt(number, requirements, report), raw_spec


def _pipeline_summary(best: _Attempt, attempts: int, config: PipelineConfig, trace: list[StageRecord]) -> dict:
    return {
        "status": "passed" if best.report.passed else "exhausted",
        "attempts": attempts,
        "returned_attempt": best.number,
        "max_retries": config.max_retries,
        "classification": best.requirements.as_dict() if best.requirements else None,
        "violations": [v.as_dict() for v in best.report.violations],
        "validity": round(best.report.validity, 4),
        "trace": [r.as_dict() for r in trace],
    }


async def run_multi_agent_graph_planner(text: str, config: PipelineConfig | None = None) -> tuple[dict, int]:
    """Return (spec, total_tokens), like `run_graph_planner`.

    The spec also carries `original_input`, `pseudocode`, `pseudocode_status` and `pipeline`
    (status, attempts, classification, remaining violations, per-stage trace).
    Raises ValueError if no attempt produced a usable graph.
    """
    config = config or PipelineConfig()
    trace: list[StageRecord] = []

    start = time.perf_counter()
    prepared = await prepare_input(text, config.use_pseudocode)
    trace.append(StageRecord(0, "preprocessor", prepared.tokens, round(time.perf_counter() - start, 2), prepared.status))

    best: _Attempt | None = None
    feedback: Feedback | None = None
    for number in range(1, config.max_retries + 2):
        attempt, raw_spec = await _attempt(number, prepared, feedback, trace)
        if best is None or attempt.report.rank < best.report.rank:
            best = attempt
        if attempt.report.passed:
            break
        feedback = Feedback(number, attempt.report.violations, attempt.requirements, raw_spec)

    if best.report.spec is None:
        problems = "; ".join(f"{v.code}: {v.message}" for v in best.report.violations)
        raise ValueError(f"No usable graph after {number} attempt(s). Last problems: {problems}")

    spec = dict(best.report.spec)
    spec["original_input"] = text
    spec["pseudocode"] = prepared.pseudocode
    spec["pseudocode_status"] = prepared.status
    spec["pipeline"] = _pipeline_summary(best, number, config, trace)
    return spec, sum(record.tokens for record in trace)
