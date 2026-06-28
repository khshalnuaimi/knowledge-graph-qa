"""Tests for the from-scratch knowledge graph and its traversals."""

from __future__ import annotations

import pytest

from kg_qa.graph import KnowledgeGraph, Triple


def _tiny_graph() -> KnowledgeGraph:
    """A small, fully known graph used across the tests.

    Layout (directed)::

        A --r1--> B --r2--> C --r3--> D
        A --r4--> E

    Undirected, the shortest path from A to D is A-B-C-D (3 edges); E hangs off A.
    """
    triples = [
        Triple("A", "r1", "B"),
        Triple("B", "r2", "C"),
        Triple("C", "r3", "D"),
        Triple("A", "r4", "E"),
    ]
    return KnowledgeGraph(triples)


# --- construction -----------------------------------------------------------


def test_entities_and_relations():
    kg = _tiny_graph()
    assert kg.entities == {"A", "B", "C", "D", "E"}
    assert kg.relations == {"r1", "r2", "r3", "r4"}
    assert len(kg) == 4


def test_duplicate_triples_deduplicated():
    kg = KnowledgeGraph(
        [Triple("A", "r", "B"), Triple("A", "r", "B"), Triple("A", "r", "C")]
    )
    assert len(kg) == 2
    assert kg.objects("A", "r") == ["B", "C"]


def test_contains():
    kg = _tiny_graph()
    assert "A" in kg
    assert "Z" not in kg


# --- 1-hop lookups ----------------------------------------------------------


def test_objects_direct_lookup():
    kg = _tiny_graph()
    assert kg.objects("A", "r1") == ["B"]
    assert kg.objects("A", "r4") == ["E"]
    assert kg.objects("A", "missing") == []


def test_objects_sorted_and_multi():
    kg = KnowledgeGraph(
        [Triple("X", "r", "Z"), Triple("X", "r", "A"), Triple("X", "r", "M")]
    )
    assert kg.objects("X", "r") == ["A", "M", "Z"]


def test_subjects_reverse_lookup():
    kg = _tiny_graph()
    assert kg.subjects("r1", "B") == ["A"]
    assert kg.subjects("r2", "C") == ["B"]


def test_neighbors_outgoing_then_incoming():
    kg = _tiny_graph()
    neigh = kg.neighbors("B")
    # B has one outgoing (B-r2->C) and one incoming (A-r1->B).
    assert Triple("B", "r2", "C") in neigh
    assert Triple("A", "r1", "B") in neigh
    assert len(neigh) == 2
    # Outgoing comes before incoming.
    assert neigh[0] == Triple("B", "r2", "C")


def test_outgoing_relations():
    kg = _tiny_graph()
    assert kg.outgoing_relations("A") == {"r1", "r4"}
    assert kg.outgoing_relations("B") == {"r2"}
    # A pure-object node (D) has no outgoing edges.
    assert kg.outgoing_relations("D") == set()


def test_unknown_entity_raises():
    kg = _tiny_graph()
    with pytest.raises(KeyError):
        kg.objects("Z", "r1")
    with pytest.raises(KeyError):
        kg.neighbors("Z")
    with pytest.raises(KeyError):
        kg.subjects("r1", "Z")
    with pytest.raises(KeyError):
        kg.outgoing_relations("Z")


# --- traversal --------------------------------------------------------------


def test_traverse_relation_chain():
    kg = _tiny_graph()
    assert kg.traverse("A", ["r1", "r2", "r3"]) == ["D"]
    assert kg.traverse("A", ["r1", "r2"]) == ["C"]


def test_traverse_empty_chain_returns_start():
    kg = _tiny_graph()
    assert kg.traverse("A", []) == ["A"]


def test_traverse_broken_chain_is_empty():
    kg = _tiny_graph()
    assert kg.traverse("A", ["r1", "r3"]) == []


def test_n_hop_reachability():
    kg = _tiny_graph()
    # 1 hop from A (undirected): B and E.
    assert kg.n_hop("A", 1) == {"B", "E"}
    # 2 hops adds C.
    assert kg.n_hop("A", 2) == {"B", "E", "C"}
    # 3 hops reaches everything else.
    assert kg.n_hop("A", 3) == {"B", "C", "D", "E"}


def test_n_hop_zero_is_empty():
    kg = _tiny_graph()
    assert kg.n_hop("A", 0) == set()


def test_n_hop_negative_raises():
    kg = _tiny_graph()
    with pytest.raises(ValueError):
        kg.n_hop("A", -1)


# --- shortest path (the from-scratch BFS) -----------------------------------


def test_shortest_path_exact_trail():
    kg = _tiny_graph()
    path = kg.shortest_path("A", "D")
    assert path is not None
    assert path == [
        Triple("A", "r1", "B"),
        Triple("B", "r2", "C"),
        Triple("C", "r3", "D"),
    ]


def test_shortest_path_is_symmetric_in_length():
    kg = _tiny_graph()
    fwd = kg.shortest_path("A", "D")
    rev = kg.shortest_path("D", "A")
    assert fwd is not None and rev is not None
    assert len(fwd) == len(rev) == 3
    # The reverse path crosses the same edges (as triples), reversed.
    assert [t for t in reversed(rev)] == fwd


def test_self_path_is_empty():
    kg = _tiny_graph()
    assert kg.shortest_path("A", "A") == []


def test_disconnected_returns_none():
    kg = KnowledgeGraph([Triple("A", "r", "B"), Triple("C", "r", "D")])
    assert kg.shortest_path("A", "D") is None


def test_shortest_path_picks_shorter_of_two_routes():
    # Two routes A->D: long (A-B-C-D, 3) and short (A-E-D, 2).
    kg = KnowledgeGraph(
        [
            Triple("A", "r1", "B"),
            Triple("B", "r2", "C"),
            Triple("C", "r3", "D"),
            Triple("A", "r4", "E"),
            Triple("E", "r5", "D"),
        ]
    )
    path = kg.shortest_path("A", "D")
    assert path is not None
    assert len(path) == 2
    assert path == [Triple("A", "r4", "E"), Triple("E", "r5", "D")]


def test_shortest_path_deterministic_tiebreak():
    # Two equal-length routes A->C: via B and via D. Lexicographic tie-break
    # expands B before D, so the path goes through B.
    kg = KnowledgeGraph(
        [
            Triple("A", "r", "B"),
            Triple("A", "r", "D"),
            Triple("B", "r", "C"),
            Triple("D", "r", "C"),
        ]
    )
    path1 = kg.shortest_path("A", "C")
    path2 = kg.shortest_path("A", "C")
    assert path1 == path2  # deterministic
    assert path1 is not None and len(path1) == 2
    assert path1[0].obj == "B"


def test_shortest_path_unknown_entity_raises():
    kg = _tiny_graph()
    with pytest.raises(KeyError):
        kg.shortest_path("A", "Z")
    with pytest.raises(KeyError):
        kg.shortest_path("Z", "A")


# --- bundled graph connectivity (blocker 4: graph really IS connected) -------


def _connected_components(kg: KnowledgeGraph) -> list[set[str]]:
    """Undirected connected components of a graph, computed via BFS reach."""
    remaining = set(kg.entities)
    components: list[set[str]] = []
    while remaining:
        seed = next(iter(remaining))
        # n_hop over enough hops to reach the whole component.
        reach = kg.n_hop(seed, max_hops=len(kg.entities)) | {seed}
        components.append(reach)
        remaining -= reach
    return components


def test_bundled_graph_is_connected():
    from data.sample_kg import load_sample_triples

    kg = KnowledgeGraph(load_sample_triples())
    components = _connected_components(kg)
    # A single component covering every entity == the graph is connected.
    assert len(components) == 1, (
        f"graph has {len(components)} components, not connected: "
        f"{[sorted(c) for c in components]}"
    )
    assert components[0] == kg.entities


def test_bundled_graph_scientist_reaches_continent():
    from data.sample_kg import load_sample_triples

    kg = KnowledgeGraph(load_sample_triples())
    # A scientist and a continent are in the same component -> a path exists.
    path = kg.shortest_path("Marie Curie", "Europe")
    assert path is not None
    assert path[0].subject == "Marie Curie"
    assert path[-1].obj == "Europe"
