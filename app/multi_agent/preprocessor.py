"""Stage 0: Pseudocode Preprocessor  (Method 2: Graph Reasoning via Pseudo-code Prompting)

Role      : turn the raw input into simplified pseudocode and keep the original next to it.
            It runs once, before the agents, and is not part of the retry loop.
Reads     : the user's text.
Produces  : PreparedInput (original, pseudocode, status, combined text for the agents).
LLM       : yes, one call (reuses `convert_to_pseudocode` from Method 2).
Fallback  : if the conversion fails or is empty, the agents read the original alone.
"""
from __future__ import annotations

import logging

from app.agents.pseudocode_planner import MAX_ORIGINAL_CHARS, convert_to_pseudocode
from app.multi_agent.models import PreparedInput
from app.prompts.pseudocode import COMBINED_INPUT

logger = logging.getLogger(__name__)

MAX_PLAIN_INPUT_CHARS = 8000  # same cap as the single-agent planner


async def prepare_input(text: str, use_pseudocode: bool = True) -> PreparedInput:
    if not use_pseudocode:
        return PreparedInput(text, "", "skipped", text[:MAX_PLAIN_INPUT_CHARS], 0)

    pseudocode, tokens, status = "", 0, "ok"
    try:
        pseudocode, tokens = await convert_to_pseudocode(text)
    except Exception as exc:  # any provider error: recorded in the status, not hidden
        logger.warning("Pseudocode conversion failed: %s", exc)
        status = f"failed: {exc}"

    if not pseudocode:
        status = status if status != "ok" else "empty"
        return PreparedInput(text, "", status, text[:MAX_PLAIN_INPUT_CHARS], tokens)

    combined = COMBINED_INPUT.format(original=text[:MAX_ORIGINAL_CHARS], pseudocode=pseudocode)
    return PreparedInput(text, pseudocode, "ok", combined, tokens)
