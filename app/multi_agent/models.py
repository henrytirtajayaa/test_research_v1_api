"""Shared vocabulary and data types of the multi-agent pipeline.

Nothing here talks to an LLM or to NetworkX. Every other module in this package imports from here.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.validity import GRAPH_TYPE_FOR

# ---- allowed values (the Classifier is restricted to these) ----
ALGORITHMS = (*GRAPH_TYPE_FOR, "none")
INPUT_FORMATS = ("explicit_data", "pseudocode", "real_code", "natural_language_problem")
DATA_SOURCES = ("extracted", "synthesized")
FREE_GRAPH_TYPES = ("force_directed", "tree", "dag")  # only choosable when algorithm == "none"

DEFAULT_MAX_RETRIES = 3


class AgentOutputError(ValueError):
    """An LLM agent replied, but its reply cannot be used. Carries the tokens already spent."""

    def __init__(self, message: str, tokens: int = 0):
        super().__init__(message)
        self.tokens = tokens


@dataclass(frozen=True)
class PipelineConfig:
    max_retries: int = DEFAULT_MAX_RETRIES  # retries after the first attempt; 0 turns executed feedback off
    use_pseudocode: bool = True             # Method 2 stage on or off

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")


@dataclass(frozen=True)
class PreparedInput:
    """Output of the Pseudocode Preprocessor."""
    original: str
    pseudocode: str
    status: str          # "ok" | "empty" | "skipped" | "failed: <reason>"
    planner_input: str   # exactly what the Classifier and the Synthesizer read
    tokens: int


@dataclass(frozen=True)
class Requirements:
    """Output of the Classifier Agent: what the graph must be."""
    algorithm: str
    graph_type: str
    input_format: str
    data_source: str
    directed: bool | None       # None: the input does not say
    source_node: str | None
    target_node: str | None

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Violation:
    code: str
    message: str

    def as_dict(self) -> dict:
        return {"code": self.code, "message": self.message}


@dataclass(frozen=True)
class ValidationReport:
    """Output of the Validator Agent."""
    violations: tuple[Violation, ...]
    spec: dict | None   # sanitised spec with the algorithm result applied; None if it could not be built
    validity: float     # Validity of `spec` (satisfied / applicable constraints)

    @property
    def passed(self) -> bool:
        return not self.violations

    @property
    def rank(self) -> tuple:
        """Lower is better; used to keep the best attempt."""
        return (self.spec is None, len(self.violations), -self.validity)


@dataclass(frozen=True)
class Feedback:
    """What the Validator tells the next attempt (Method 3: Executed Feedback)."""
    attempt: int
    violations: tuple[Violation, ...]
    requirements: Requirements | None
    graph: dict | None


@dataclass(frozen=True)
class StageRecord:
    """One line of the per-stage cost trace."""
    attempt: int   # 0 = the preprocessor, which runs once before the loop
    stage: str
    tokens: int
    seconds: float
    detail: str = ""

    def as_dict(self) -> dict:
        return dict(self.__dict__)
