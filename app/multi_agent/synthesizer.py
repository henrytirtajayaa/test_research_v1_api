"""Agent 2: Synthesizer Agent  (LLM)

Role      : build the graph the Classifier asked for, by extracting it from the input or inventing it.
Reads     : the prepared input, the Classifier's Requirements, the constraint list for that
            algorithm, and on a retry the Validator's feedback.
Produces  : a raw graph spec (not yet validated or executed).
LLM       : yes, one call per attempt.
Methods   : 1 Structured Prompting and Constraint (the model sees exactly the constraints that apply),
            4 Multi-agent. The fields that belong to the Classifier (algorithm, graph type, data
            source, input format) are written by the pipeline, so the Synthesizer cannot contradict them.
"""
from __future__ import annotations

from app.agents.graph_planner import _extract_json
from app.llm import call_llm
from app.multi_agent.constraints import constraint_texts
from app.multi_agent.feedback import render_feedback
from app.multi_agent.models import AgentOutputError, Feedback, Requirements
from app.prompts.synthesizer import SYNTHESIZER_RETRY_NOTE, SYNTHESIZER_SYSTEM, SYNTHESIZER_USER

NOT_SPECIFIED = "not specified"


def _show(value) -> str:
    if value is None:
        return NOT_SPECIFIED
    return str(value).lower() if isinstance(value, bool) else str(value)


def build_user_prompt(planner_input: str, requirements: Requirements, feedback: Feedback | None) -> str:
    constraints = "\n".join(f"- {t}" for t in constraint_texts(requirements.algorithm, requirements.data_source))
    prompt = SYNTHESIZER_USER.format(
        text=planner_input,
        algorithm=requirements.algorithm,
        data_source=requirements.data_source,
        directed=_show(requirements.directed),
        source_node=_show(requirements.source_node),
        target_node=_show(requirements.target_node),
        constraints=constraints,
    )
    note = render_feedback(feedback)
    return prompt + (f"\n{note}{SYNTHESIZER_RETRY_NOTE}" if note else "")


def assemble_raw_spec(requirements: Requirements, graph: dict) -> dict:
    """Merge the Synthesizer's graph with the Classifier's fields. The Classifier's fields win."""
    return {
        **graph,
        "graph_type": requirements.graph_type,
        "algorithm": requirements.algorithm,
        "data_source": requirements.data_source,
        "input_format": requirements.input_format,
    }


def _check_shape(graph) -> None:
    if not isinstance(graph, dict):
        raise AgentOutputError("the reply is not a JSON object")
    for key in ("nodes", "edges"):
        items = graph.get(key)
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            raise AgentOutputError(f"{key} must be a list of objects")


async def synthesize(
    planner_input: str, requirements: Requirements, feedback: Feedback | None = None
) -> tuple[dict, int]:
    """Return (raw_spec, tokens). Raises AgentOutputError if the reply is unusable."""
    reply, tokens = await call_llm(SYNTHESIZER_SYSTEM, build_user_prompt(planner_input, requirements, feedback))
    try:
        graph = _extract_json(reply)
        _check_shape(graph)
    except ValueError as err:
        raise AgentOutputError(f"Synthesizer Agent: {err}", tokens) from err
    return assemble_raw_spec(requirements, graph), tokens
