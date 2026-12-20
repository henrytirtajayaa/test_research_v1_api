"""Turns a Validator report into the text the next attempt reads (Method 3: Executed Feedback)."""
from __future__ import annotations

import json

from app.multi_agent.models import Feedback

MAX_GRAPH_CHARS = 3000


def render_feedback(feedback: Feedback | None) -> str:
    """Empty string on the first attempt."""
    if feedback is None:
        return ""
    lines = [f"PREVIOUS ATTEMPT {feedback.attempt} WAS REJECTED BY THE VALIDATOR.", "Violations:"]
    lines += [f"- {v.code}: {v.message}" for v in feedback.violations]
    if feedback.requirements is not None:
        lines += ["", "Previous classification:", json.dumps(feedback.requirements.as_dict())]
    if feedback.graph is not None:
        lines += ["", "Previous graph:", json.dumps(feedback.graph)[:MAX_GRAPH_CHARS]]
    return "\n".join(lines)
