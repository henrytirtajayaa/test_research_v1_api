"""Agent 3: Validator Agent  (rule-based, no LLM)

Role      : decide whether the graph meets the requirements, and say exactly what is wrong if not.
Reads     : the original input, the Classifier's Requirements, the Synthesizer's raw graph.
Produces  : ValidationReport (violations, the executed spec, its validity score).
LLM       : no. It only runs code, so it cannot hallucinate and gives the same verdict every time.
Methods   : 3 Executed Feedback (it RUNS the algorithm with NetworkX and reports what happened),
            1 Constraint checking, 4 Multi-agent.

What it checks, in order:
  1. Structure of the raw graph, BEFORE `_validate` repairs it (duplicate ids, dangling edges, ...).
  2. Consistency with the Classifier (directed, source, target as named in the input).
  3. The algorithm runs, and every constraint of `app.validity` for this algorithm holds.
"""
from __future__ import annotations

import re
from collections import Counter

from app.agents.graph_planner import _apply_algorithm_result, _run_algorithm, _validate
from app.multi_agent.constraints import DESCRIPTIONS, MAX_EDGES, MAX_NODES, structural_codes
from app.multi_agent.models import Requirements, ValidationReport, Violation
from app.validity import check_validity

MAX_LISTED = 5


def _listed(items) -> str:
    items = [str(i) for i in items]
    extra = f" and {len(items) - MAX_LISTED} more" if len(items) > MAX_LISTED else ""
    return ", ".join(items[:MAX_LISTED]) + extra


def _node_ids(raw: dict) -> list[str]:
    return [str(n.get("id", "")).strip() for n in raw["nodes"]]


def _is_number(value) -> bool:
    if isinstance(value, bool):
        return False
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


# ---- 1. structural checks on the raw graph: each returns a detail string if violated, else None ----

def _min_size(raw, original):
    if len(raw["nodes"]) < 2 or len(raw["edges"]) < 1:
        return f"It has {len(raw['nodes'])} nodes and {len(raw['edges'])} edges."


def _unique_node_ids(raw, original):
    ids = _node_ids(raw)
    duplicates = [i for i, count in Counter(ids).items() if count > 1 and i]
    problems = ([f"duplicate ids: {_listed(duplicates)}"] if duplicates else []) + (["an empty id"] if "" in ids else [])
    return "; ".join(problems) or None


def _edges_reference_nodes(raw, original):
    known = set(_node_ids(raw))
    bad = [f"{e.get('source')}->{e.get('target')}" for e in raw["edges"]
           if str(e.get("source", "")).strip() not in known or str(e.get("target", "")).strip() not in known]
    return f"unknown endpoints in edges: {_listed(bad)}" if bad else None


def _size_limits(raw, original):
    if len(raw["nodes"]) > MAX_NODES or len(raw["edges"]) > MAX_EDGES:
        return f"It has {len(raw['nodes'])} nodes and {len(raw['edges'])} edges."


def _edge_weights_numeric(raw, original):
    bad = [f"{e.get('source')}->{e.get('target')}" for e in raw["edges"] if not _is_number(e.get("weight"))]
    return f"edges without a numeric weight: {_listed(bad)}" if bad else None


def _nodes_from_input(raw, original):
    def in_input(node: dict) -> bool:
        node_id, label = str(node.get("id", "")).strip(), str(node.get("label") or "").strip()
        by_id = node_id and re.search(rf"(?<!\w){re.escape(node_id)}(?!\w)", original, re.IGNORECASE)
        by_label = label and label.lower() in original.lower()
        return bool(by_id or by_label)

    missing = [str(n.get("id")) for n in raw["nodes"] if not in_input(n)]
    return f"nodes not found in the input: {_listed(missing)}" if missing else None


STRUCTURAL_CHECKS = {
    "min_size": _min_size,
    "unique_node_ids": _unique_node_ids,
    "edges_reference_nodes": _edges_reference_nodes,
    "size_limits": _size_limits,
    "edge_weights_numeric": _edge_weights_numeric,
    "nodes_from_input": _nodes_from_input,
}


def _structural_violations(raw: dict, requirements: Requirements, original: str) -> list[Violation]:
    violations = []
    for code in structural_codes(requirements.algorithm, requirements.data_source):
        detail = STRUCTURAL_CHECKS[code](raw, original)
        if detail:
            violations.append(Violation(code, f"{DESCRIPTIONS[code]} Found: {detail}"))
    return violations


# ---- 2. consistency with the Classifier ----

def _requirement_violations(spec: dict, requirements: Requirements) -> list[Violation]:
    violations = []
    if requirements.directed is not None and spec["directed"] != requirements.directed:
        wanted = str(requirements.directed).lower()
        violations.append(Violation("directed_matches_input",
                                    f"The input specifies this, so directed must be {wanted}."))
    for key in ("source_node", "target_node"):
        wanted = getattr(requirements, key)
        if wanted is not None and str(spec.get(key)) != wanted:
            violations.append(Violation(f"{key}_matches_input",
                                        f"{key} must be '{wanted}', as named in the input."))
    return violations


# ---- 3. execution and validity ----

def _check_violation(code: str, spec: dict) -> Violation:
    message = DESCRIPTIONS[code]
    warning = (spec.get("algorithm_result") or {}).get("warning")
    if code == "algorithm_executed" and warning:
        message += f" The algorithm reported: {warning}"
    return Violation(code, message)


def validate(original_text: str, requirements: Requirements, raw_spec: dict) -> ValidationReport:
    violations = _structural_violations(raw_spec, requirements, original_text)
    if any(v.code == "min_size" for v in violations):
        return ValidationReport(tuple(violations), None, 0.0)
    try:
        spec = _validate(raw_spec)  # the single-agent sanitiser, reused unchanged
    except (ValueError, TypeError) as err:
        violations.append(Violation("invalid_graph", f"The graph could not be read: {err}"))
        return ValidationReport(tuple(violations), None, 0.0)

    result = _run_algorithm(spec)  # executes the algorithm with NetworkX
    if result:
        spec = _apply_algorithm_result(spec, result)
        spec["algorithm_result"] = result

    violations += _requirement_violations(spec, requirements)
    validity = check_validity(spec)
    violations += [_check_violation(code, spec) for code in validity.violated]
    return ValidationReport(tuple(violations), spec, validity.score)
