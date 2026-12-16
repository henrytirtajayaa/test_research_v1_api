"""Agent 1: Classifier Agent  (LLM)

Role      : decide WHAT graph is required. It never builds the graph.
Reads     : the prepared input and, on a retry, the Validator's feedback.
Produces  : Requirements (algorithm, graph type, input format, data source, directed, source, target).
LLM       : yes, one call per attempt.
Methods   : 1 Structured Prompting (every answer is restricted to a fixed list of values),
            4 Multi-agent. The graph type is not asked from the model: it follows from the algorithm.
"""
from __future__ import annotations

from app.agents.graph_planner import _extract_json
from app.llm import call_llm
from app.multi_agent.feedback import render_feedback
from app.multi_agent.models import (
    ALGORITHMS, DATA_SOURCES, FREE_GRAPH_TYPES, INPUT_FORMATS, AgentOutputError, Feedback, Requirements,
)
from app.prompts.classifier import CLASSIFIER_RETRY_NOTE, CLASSIFIER_SYSTEM, CLASSIFIER_USER
from app.validity import GRAPH_TYPE_FOR


def _choice(raw: dict, key: str, allowed: tuple[str, ...]) -> str:
    value = raw.get(key)
    if value not in allowed:
        raise AgentOutputError(f"{key} must be one of {list(allowed)}, got {value!r}")
    return value


def _node_id(value) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def parse_requirements(raw: dict) -> Requirements:
    """Validate the Classifier's JSON. Invalid values are an error, never silently repaired."""
    if not isinstance(raw, dict):
        raise AgentOutputError("the reply is not a JSON object")
    algorithm = _choice(raw, "algorithm", ALGORITHMS)
    directed = raw.get("directed")
    if directed is not None and not isinstance(directed, bool):
        raise AgentOutputError(f"directed must be true, false or null, got {directed!r}")
    free_type = raw.get("graph_type") if raw.get("graph_type") in FREE_GRAPH_TYPES else "force_directed"
    return Requirements(
        algorithm=algorithm,
        graph_type=GRAPH_TYPE_FOR.get(algorithm, free_type),
        input_format=_choice(raw, "input_format", INPUT_FORMATS),
        data_source=_choice(raw, "data_source", DATA_SOURCES),
        directed=directed,
        source_node=_node_id(raw.get("source_node")),
        target_node=_node_id(raw.get("target_node")),
    )


async def classify(planner_input: str, feedback: Feedback | None = None) -> tuple[Requirements, int]:
    """Return (requirements, tokens). Raises AgentOutputError if the reply is unusable."""
    note = render_feedback(feedback)
    user = CLASSIFIER_USER.format(text=planner_input) + (f"\n{note}{CLASSIFIER_RETRY_NOTE}" if note else "")
    reply, tokens = await call_llm(CLASSIFIER_SYSTEM, user)
    try:
        return parse_requirements(_extract_json(reply)), tokens
    except ValueError as err:
        raise AgentOutputError(f"Classifier Agent: {err}", tokens) from err
