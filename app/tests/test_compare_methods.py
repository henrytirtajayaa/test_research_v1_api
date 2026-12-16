import asyncio

from app.compare_methods import MODES, _result_matches, compare, generate, summarize


def spec(**over):
    base = {"algorithm": "dijkstra", "graph_type": "shortest_path", "data_source": "extracted", "directed": False,
            "source_node": "A", "target_node": "C", "nodes": [{"id": i} for i in "ABC"],
            "edges": [{"source": "A", "target": "B", "weight": 1}, {"source": "B", "target": "C", "weight": 2}],
            "algorithm_result": {"path": ["A", "B", "C"], "path_length": 3.0}}
    base.update(over)
    return base


def test_result_matches_uses_tolerance_and_requires_the_key():
    assert _result_matches(spec(), {"path_length": 3})
    assert not _result_matches(spec(), {"path_length": 4})
    assert not _result_matches(spec(), {"total_weight": 3})
    assert _result_matches(spec(), {"path": ["A", "B", "C"]})


def test_error_counts_as_incorrect_where_an_answer_is_expected():
    async def broken(text):
        raise RuntimeError("rate limit")

    row = asyncio.run(generate(broken, {"name": "c", "text": "x", "expected_algorithm": "dijkstra",
                                        "expected_result": {"path_length": 3}}))
    assert row["error"] == "rate limit" and row["algorithm_correct"] is False and row["result_correct"] is False
    ungraded = asyncio.run(generate(broken, {"name": "c", "text": "x"}))
    assert ungraded["algorithm_correct"] is None and ungraded["result_correct"] is None


def test_pipeline_fields_flow_into_the_row_and_summary():
    async def planner(text):
        return {**spec(), "pipeline": {"attempts": 2, "status": "passed"}}, 100

    row = asyncio.run(generate(planner, {"name": "c", "text": "x", "expected_algorithm": "dijkstra",
                                         "expected_result": {"path_length": 3}}))
    assert row["attempts"] == 2 and row["algorithm_correct"] and row["result_correct"]
    stats = summarize([{**row, "mode": "multi_agent+feedback"}])["multi_agent+feedback"]["overall"]
    assert stats["avg_attempts"] == 2.0 and stats["result_accuracy_pct"] == 100.0 and stats["exhausted"] == 0


def test_all_four_modes_run_through_the_runner(monkeypatch):
    async def fake(text):
        return spec(), 10

    for mode in MODES:
        monkeypatch.setitem(MODES, mode, fake)
    rows = asyncio.run(compare([{"name": "c", "text": "x"}], runs=2, delay=0))
    assert len(rows) == 2 * len(MODES) and {r["mode"] for r in rows} == set(MODES)
