"""Constraint knowledge (Method 1: Structured Prompting and Constraint).

The executable checks live in `app.validity`, the same ones the evaluation uses. This module adds
the plain-English text for every constraint. That text is shown to the Synthesizer before it builds
the graph, and reported back by the Validator when the constraint is violated.
"""
from __future__ import annotations

from app.validity import checks_for

MAX_NODES = 50    # must match the limits applied by graph_planner._validate
MAX_EDGES = 200
WEIGHTED_ALGORITHMS = frozenset({"dijkstra", "bellman_ford", "kruskal", "prim", "mst_replacement", "floyd"})
SET_BY_PIPELINE = frozenset({"graph_type_matches"})  # the pipeline fills graph_type, so it is not shown

DESCRIPTIONS: dict[str, str] = {
    # structural: checked by the Validator on the raw graph, before any repair
    "min_size": "The graph must have at least 2 nodes and at least 1 edge.",
    "unique_node_ids": "Node ids must be non-empty and unique.",
    "edges_reference_nodes": "Every edge source and target must be the id of a node in nodes.",
    "size_limits": f"Use at most {MAX_NODES} nodes and {MAX_EDGES} edges.",
    "edge_weights_numeric": "Every edge must have a numeric weight.",
    "nodes_from_input": "Every node must appear in the ORIGINAL INPUT, as its id or its label.",
    # algorithm and graph checks: defined in app.validity
    "algorithm_executed": "The algorithm must run on the graph without error.",
    "graph_type_matches": "graph_type must match the algorithm.",
    "synthesized_size": "An invented graph must have 6 to 10 nodes.",
    "non_negative_weights": "All edge weights must be >= 0.",
    "endpoints_set": "source_node and target_node must both be ids of nodes in the graph.",
    "target_reachable": "target_node must be reachable from source_node, following edge direction.",
    "two_routes": "There must be at least 2 different routes from source_node to target_node.",
    "directed": "directed must be true.",
    "undirected": "directed must be false.",
    "source_set": "source_node must be the id of a node in the graph.",
    "all_reachable": "Every node must be reachable from source_node.",
    "connected": "The graph must be connected.",
    "has_cycle": "The graph must contain at least one cycle.",
    "distinct_weights": "All edge weights must be different, so that the spanning tree is unique.",
    "node_with_two_incoming": "At least one node must have 2 or more incoming edges.",
    "no_isolated_nodes": "Every node must have at least one edge.",
    "two_communities": "The graph must contain at least 2 clusters, densely connected inside "
                       "and loosely connected to each other.",
    "acyclic": "The graph must contain no directed cycle.",
}


def structural_codes(algorithm: str, data_source: str) -> list[str]:
    """Structural constraints that apply, in the order they are shown and checked."""
    codes = ["min_size", "unique_node_ids", "edges_reference_nodes", "size_limits"]
    if algorithm in WEIGHTED_ALGORITHMS:
        codes.append("edge_weights_numeric")
    if data_source == "extracted":
        codes.append("nodes_from_input")
    return codes


def constraint_codes(algorithm: str, data_source: str) -> list[str]:
    """Every constraint code the Synthesizer is shown for this classification."""
    checks = [c.name for c in checks_for(algorithm, data_source) if c.name not in SET_BY_PIPELINE]
    return structural_codes(algorithm, data_source) + checks


def constraint_texts(algorithm: str, data_source: str) -> list[str]:
    return [DESCRIPTIONS[code] for code in constraint_codes(algorithm, data_source)]
