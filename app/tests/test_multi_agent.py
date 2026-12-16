import asyncio
import json

import pytest

from app.agents.graph_planner import _validate
from app.multi_agent import classifier, preprocessor, synthesizer
from app.multi_agent.classifier import parse_requirements
from app.multi_agent.constraints import DESCRIPTIONS, constraint_codes, constraint_texts, structural_codes
from app.multi_agent.feedback import render_feedback
from app.multi_agent.models import (
    ALGORITHMS, DATA_SOURCES, INPUT_FORMATS, AgentOutputError, PipelineConfig, Requirements,
)
from app.multi_agent.pipeline import run_multi_agent_graph_planner
from app.multi_agent.validator import STRUCTURAL_CHECKS, validate
from app.prompts.classifier import CLASSIFIER_SYSTEM
from app.validity import checks_for

PSEUDO = "ALGORITHM: dijkstra\nGOAL: shortest path\nGRAPH: NO DATA GIVEN\nSTEPS:\n1. relax edges"
TEXT = "Given a weighted undirected graph and a source, find the shortest distance to every vertex."

GOOD_EDGES = [("A", "B", 2), ("A", "C", 4), ("B", "D", 3), ("C", "D", 1), ("D", "E", 5), ("E", "F", 2), ("D", "F", 7)]


def classification(**over):
    base = {"algorithm": "dijkstra", "input_format": "natural_language_problem", "data_source": "synthesized",
            "directed": False, "source_node": None, "target_node": None, "graph_type": "force_directed"}
    return json.dumps({**base, **over})


def graph(edges=GOOD_EDGES, nodes="ABCDEF", **over):
    base = {"title": "t", "source_summary": "invented", "directed": False, "source_node": "A", "target_node": "F",
            "nodes": [{"id": n, "label": n, "group": None, "value": None} for n in nodes],
            "edges": [{"source": s, "target": t, "weight": w, "label": None} for s, t, w in edges]}
    return json.dumps({**base, **over})


NEGATIVE = [("A", "B", -2)] + GOOD_EDGES[1:]
ONE_ROUTE = [("A", "B", -2), ("B", "D", 3), ("D", "F", 7), ("C", "E", 1)]


class Fake:
    """Scripted replies for the Classifier and the Synthesizer. Records the user prompts."""

    def __init__(self, monkeypatch, classifier_replies, synthesizer_replies, tokens=(10, 30)):
        self.prompts = {"classifier": [], "synthesizer": []}
        self.replies = {"classifier": list(classifier_replies), "synthesizer": list(synthesizer_replies)}
        for name, module, cost in (("classifier", classifier, tokens[0]), ("synthesizer", synthesizer, tokens[1])):
            monkeypatch.setattr(module, "call_llm", self._make(name, cost))

        async def fake_convert(text):
            return PSEUDO, 20

        monkeypatch.setattr(preprocessor, "convert_to_pseudocode", fake_convert)

    def _make(self, name, cost):
        async def call(system, user, **kwargs):
            self.prompts[name].append(user)
            return self.replies[name].pop(0), cost
        return call


def run(text=TEXT, config=None):
    return asyncio.run(run_multi_agent_graph_planner(text, config))


# ---------------- pipeline ----------------

def test_passes_on_first_attempt(monkeypatch):
    Fake(monkeypatch, [classification()], [graph()])
    spec, tokens = run()
    assert spec["pipeline"]["status"] == "passed" and spec["pipeline"]["attempts"] == 1
    assert [r["stage"] for r in spec["pipeline"]["trace"]] == ["preprocessor", "classifier", "synthesizer", "validator"]
    assert tokens == 20 + 10 + 30
    assert spec["algorithm"] == "dijkstra" and spec["graph_type"] == "shortest_path"
    assert spec["original_input"] == TEXT and spec["pseudocode"] == PSEUDO and spec["pseudocode_status"] == "ok"
    assert spec["algorithm_result"]["path"][0] == "A"


def test_retry_sends_validator_feedback_to_both_agents(monkeypatch):
    fake = Fake(monkeypatch, [classification()] * 2, [graph(NEGATIVE), graph()])
    spec, _ = run()
    assert spec["pipeline"]["status"] == "passed" and spec["pipeline"]["attempts"] == 2
    assert "PREVIOUS ATTEMPT" not in fake.prompts["classifier"][0] + fake.prompts["synthesizer"][0]
    for agent in ("classifier", "synthesizer"):
        assert "PREVIOUS ATTEMPT 1" in fake.prompts[agent][1]
        assert "non_negative_weights" in fake.prompts[agent][1]


def test_exhausted_returns_best_attempt_and_says_so(monkeypatch):
    Fake(monkeypatch, [classification()] * 2, [graph(ONE_ROUTE), graph(NEGATIVE)])
    spec, _ = run(config=PipelineConfig(max_retries=1))
    summary = spec["pipeline"]
    assert summary["status"] == "exhausted" and summary["attempts"] == 2 and summary["returned_attempt"] == 2
    # NetworkX itself refuses negative weights under Dijkstra, so execution fails as well
    assert {v["code"] for v in summary["violations"]} == {"non_negative_weights", "algorithm_executed"}


def test_zero_retries_means_a_single_attempt(monkeypatch):
    Fake(monkeypatch, [classification()], [graph(NEGATIVE)])
    spec, _ = run(config=PipelineConfig(max_retries=0))
    assert spec["pipeline"]["attempts"] == 1 and spec["pipeline"]["status"] == "exhausted"


def test_default_retries_is_three(monkeypatch):
    Fake(monkeypatch, [classification()] * 4, [graph(NEGATIVE)] * 4)
    spec, _ = run()
    assert spec["pipeline"]["attempts"] == 4 and spec["pipeline"]["max_retries"] == 3


def test_unusable_classifier_reply_costs_an_attempt_but_tokens_are_counted(monkeypatch):
    Fake(monkeypatch, ["this is not json", classification()], [graph()])
    spec, tokens = run()
    assert spec["pipeline"]["attempts"] == 2
    assert any(r["detail"] == "unusable output" for r in spec["pipeline"]["trace"])
    assert tokens == 20 + 10 + 10 + 30


def test_raises_when_no_attempt_gives_a_graph(monkeypatch):
    Fake(monkeypatch, ["nope", "still nope"], [])
    with pytest.raises(ValueError, match="Classifier Agent"):
        run(config=PipelineConfig(max_retries=1))


def test_pseudocode_stage_can_be_switched_off(monkeypatch):
    fake = Fake(monkeypatch, [classification()], [graph()])
    spec, _ = run(config=PipelineConfig(use_pseudocode=False))
    assert spec["pseudocode_status"] == "skipped" and spec["pseudocode"] == ""
    assert "PSEUDOCODE (a simplified" not in fake.prompts["classifier"][0]


def test_preprocessor_failure_falls_back_to_original(monkeypatch):
    fake = Fake(monkeypatch, [classification()], [graph()])

    async def boom(text):
        raise RuntimeError("rate limit")

    monkeypatch.setattr(preprocessor, "convert_to_pseudocode", boom)
    spec, _ = run()
    assert spec["pseudocode_status"] == "failed: rate limit" and TEXT in fake.prompts["classifier"][0]


def test_config_validation():
    assert PipelineConfig().max_retries == 3
    with pytest.raises(ValueError):
        PipelineConfig(max_retries=-1)


# ---------------- validator ----------------

def req(**over):
    base = dict(algorithm="dijkstra", graph_type="shortest_path", input_format="natural_language_problem",
                data_source="synthesized", directed=None, source_node=None, target_node=None)
    return Requirements(**{**base, **over})


def raw(**over):
    spec = {**json.loads(graph()), "graph_type": "shortest_path", "algorithm": "dijkstra",
            "data_source": "synthesized", "input_format": "natural_language_problem"}
    spec.update(over)
    return spec


def codes(report):
    return {v.code for v in report.violations}


def test_validator_accepts_a_good_graph():
    report = validate(TEXT, req(), raw())
    assert report.passed and report.validity == 1.0 and report.spec["algorithm_result"]["path_length"] > 0


def test_validator_sees_problems_that_the_sanitiser_would_repair_silently():
    bad = raw(edges=[{"source": "A", "target": "Z", "weight": 1}, {"source": "A", "target": "B"}] + json.loads(graph())["edges"])
    assert {"edges_reference_nodes", "edge_weights_numeric"} <= codes(validate(TEXT, req(), bad))


def test_validator_duplicate_ids_and_min_size():
    dup = raw(nodes=[{"id": "A"}, {"id": "A"}, {"id": "B"}])
    assert "unique_node_ids" in codes(validate(TEXT, req(), dup))
    tiny = validate(TEXT, req(), raw(nodes=[{"id": "A"}], edges=[]))
    assert codes(tiny) == {"min_size"} and tiny.spec is None


def test_validator_requirement_consistency():
    report = validate(TEXT, req(directed=True, source_node="B", target_node="F"), raw())
    assert {"directed_matches_input", "source_node_matches_input"} <= codes(report)
    assert "target_node_matches_input" not in codes(report)


def test_validator_reports_the_execution_warning():
    cycle = raw(algorithm="bellman_ford", directed=True, nodes=[{"id": n} for n in "ABC"],
                edges=[{"source": "A", "target": "B", "weight": 1}, {"source": "B", "target": "C", "weight": -3},
                       {"source": "C", "target": "B", "weight": 1}], target_node="C", source_node="A")
    report = validate(TEXT, req(algorithm="bellman_ford", graph_type="shortest_path"), cycle)
    message = next(v.message for v in report.violations if v.code == "algorithm_executed")
    assert "Negative-weight cycle" in message


def test_extracted_data_must_come_from_the_input_and_is_not_forced_into_shape():
    original = "graph = {'A': {'B': 4}, 'B': {'C': 1}}. Shortest path from A to C."
    extracted = raw(data_source="extracted", nodes=[{"id": n} for n in "ABC"],
                    edges=[{"source": "A", "target": "B", "weight": 4}, {"source": "B", "target": "C", "weight": 1}],
                    directed=True, target_node="C")
    assert validate(original, req(data_source="extracted"), extracted).passed   # one route is fine for real data
    invented = dict(extracted, nodes=extracted["nodes"] + [{"id": "Z", "label": "Zed"}])
    assert "nodes_from_input" in codes(validate(original, req(data_source="extracted"), invented))


# ---------------- Classifier / Synthesizer contracts ----------------

def test_parse_requirements_derives_graph_type_from_algorithm():
    parsed = parse_requirements(json.loads(classification(algorithm="topological", graph_type="tree")))
    assert parsed.graph_type == "dag"


def test_parse_requirements_lets_the_model_choose_only_when_no_algorithm():
    assert parse_requirements(json.loads(classification(algorithm="none", graph_type="tree"))).graph_type == "tree"
    assert parse_requirements(json.loads(classification(algorithm="none", graph_type="heatmap"))).graph_type == "force_directed"


@pytest.mark.parametrize("bad", [{"algorithm": "sorting"}, {"directed": "yes"}, {"data_source": "guessed"}, {"input_format": None}])
def test_parse_requirements_rejects_invalid_values(bad):
    with pytest.raises(AgentOutputError):
        parse_requirements(json.loads(classification(**bad)))


def test_parse_requirements_normalises_node_ids():
    parsed = parse_requirements(json.loads(classification(source_node=0, target_node="  ")))
    assert parsed.source_node == "0" and parsed.target_node is None


def test_classifier_fields_override_the_synthesizer():
    merged = synthesizer.assemble_raw_spec(req(), {"algorithm": "bfs", "graph_type": "tree", "nodes": [], "edges": []})
    assert merged["algorithm"] == "dijkstra" and merged["graph_type"] == "shortest_path"


def test_synthesizer_prompt_shows_only_constraints_that_apply():
    synthesized = synthesizer.build_user_prompt("x", req(), None)
    extracted = synthesizer.build_user_prompt("x", req(data_source="extracted"), None)
    assert "at least 2 different routes" in synthesized and "6 to 10 nodes" in synthesized
    assert "at least 2 different routes" not in extracted and "appear in the ORIGINAL INPUT" in extracted
    assert "graph_type must match" not in synthesized
    assert "directed: not specified" in synthesized


def test_synthesizer_rejects_malformed_graphs():
    for bad in ('{"nodes": [1], "edges": []}', '{"nodes": [], "edges": "x"}', "[]"):
        with pytest.raises(AgentOutputError):
            synthesizer._check_shape(json.loads(bad))


# ---------------- guards against drift between modules ----------------

def test_every_constraint_has_a_description_and_every_structural_code_an_implementation():
    for algorithm in ALGORITHMS:
        for source in DATA_SOURCES:
            for code in constraint_codes(algorithm, source):
                assert code in DESCRIPTIONS
            for check in checks_for(algorithm, source):
                assert check.name in DESCRIPTIONS
            assert all(c in STRUCTURAL_CHECKS for c in structural_codes(algorithm, source))
            assert len(constraint_texts(algorithm, source)) == len(constraint_codes(algorithm, source))


def test_allowed_values_are_accepted_by_the_single_agent_sanitiser():
    minimal = {"nodes": [{"id": "A"}, {"id": "B"}], "edges": [{"source": "A", "target": "B"}]}
    for algorithm in ALGORITHMS:
        assert _validate({**minimal, "algorithm": algorithm})["algorithm"] == algorithm
    for value in DATA_SOURCES:
        assert _validate({**minimal, "data_source": value})["data_source"] == value
    for value in INPUT_FORMATS:
        assert _validate({**minimal, "input_format": value})["input_format"] == value


def test_classifier_prompt_lists_every_algorithm():
    assert all(name in CLASSIFIER_SYSTEM for name in ALGORITHMS)


def test_feedback_is_empty_on_the_first_attempt():
    assert render_feedback(None) == ""
