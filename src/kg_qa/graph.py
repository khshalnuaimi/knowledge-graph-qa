"""A small directed knowledge graph and the traversals a QA system needs.

The graph is a set of ``(subject, relation, object)`` triples. From them this
module builds the indices a question-answering pipeline reads:

- forward adjacency (``subject -> [(relation, object)]``) for 1-hop lookups and
  relation-chain traversal,
- reverse adjacency (``object -> [(relation, subject)]``) so a question can be
  answered from either end of a relation,
- an *undirected* edge view used for "how are X and Y related?" queries, where
  direction is irrelevant and the answer is a connecting path.

Everything is pure Python plus NumPy-free standard library; the breadth-first
:meth:`KnowledgeGraph.shortest_path` is written by hand (no third-party graph
library in the core), and is the from-scratch network-algorithm component of the
toolkit. Networkx, when present, is used only to lay out the figure in the
example script -- never here.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Triple", "KnowledgeGraph"]


@dataclass(frozen=True)
class Triple:
    """A single directed fact: ``subject --relation--> obj``.

    Parameters
    ----------
    subject : str
        The head entity (e.g. ``"France"``).
    relation : str
        The relation/edge label (e.g. ``"capital"``).
    obj : str
        The tail entity or value (e.g. ``"Paris"``).
    """

    subject: str
    relation: str
    obj: str

    def __str__(self) -> str:
        return f"({self.subject}) -[{self.relation}]-> ({self.obj})"


class KnowledgeGraph:
    """A directed knowledge graph built from a list of triples.

    On construction the graph indexes the triples into forward and reverse
    adjacency maps and an undirected edge view. Lookups and traversals run
    against those indices; the original triple list is preserved for provenance.

    Parameters
    ----------
    triples : Iterable[Triple]
        The facts that make up the graph. Duplicate triples are de-duplicated
        while preserving first-seen order.

    Examples
    --------
    >>> kg = KnowledgeGraph([Triple("France", "capital", "Paris")])
    >>> kg.objects("France", "capital")
    ['Paris']
    """

    def __init__(self, triples: Iterable[Triple]) -> None:
        seen: set[tuple[str, str, str]] = set()
        self._triples: list[Triple] = []
        for t in triples:
            key = (t.subject, t.relation, t.obj)
            if key in seen:
                continue
            seen.add(key)
            self._triples.append(t)

        self._entities: set[str] = set()
        self._relations: set[str] = set()
        # subject -> list of (relation, obj)
        self._forward: dict[str, list[tuple[str, str]]] = {}
        # obj -> list of (relation, subject)
        self._reverse: dict[str, list[tuple[str, str]]] = {}
        # undirected neighbor view: entity -> list of (neighbor, Triple, forward?)
        self._undirected: dict[str, list[tuple[str, Triple, bool]]] = {}

        for t in self._triples:
            self._entities.add(t.subject)
            self._entities.add(t.obj)
            self._relations.add(t.relation)
            self._forward.setdefault(t.subject, []).append((t.relation, t.obj))
            self._reverse.setdefault(t.obj, []).append((t.relation, t.subject))
            self._undirected.setdefault(t.subject, []).append((t.obj, t, True))
            self._undirected.setdefault(t.obj, []).append((t.subject, t, False))

    # -- basic accessors ---------------------------------------------------

    @property
    def triples(self) -> list[Triple]:
        """All triples in the graph, de-duplicated and in insertion order."""
        return list(self._triples)

    @property
    def entities(self) -> set[str]:
        """The set of all entity strings (subjects and objects)."""
        return set(self._entities)

    @property
    def relations(self) -> set[str]:
        """The set of all relation labels."""
        return set(self._relations)

    def __len__(self) -> int:
        return len(self._triples)

    def __contains__(self, entity: object) -> bool:
        return entity in self._entities

    def _require_entity(self, entity: str) -> None:
        """Raise ``KeyError`` if ``entity`` is not in the graph."""
        if entity not in self._entities:
            raise KeyError(f"unknown entity: {entity!r}")

    # -- 1-hop lookups -----------------------------------------------------

    def neighbors(self, entity: str) -> list[Triple]:
        """Return every triple in which ``entity`` is the subject or object.

        Parameters
        ----------
        entity : str
            An entity present in the graph.

        Returns
        -------
        list[Triple]
            Outgoing triples first (sorted by relation then object), then
            incoming triples (sorted by relation then subject). Deterministic.

        Raises
        ------
        KeyError
            If ``entity`` is not in the graph.
        """
        self._require_entity(entity)
        out = [
            Triple(entity, rel, obj)
            for rel, obj in sorted(self._forward.get(entity, []))
        ]
        inc = [
            Triple(subj, rel, entity)
            for rel, subj in sorted(self._reverse.get(entity, []))
        ]
        return out + inc

    def objects(self, subject: str, relation: str) -> list[str]:
        """Direct 1-hop lookup: objects reached from ``subject`` via ``relation``.

        Parameters
        ----------
        subject : str
            The head entity.
        relation : str
            The relation to follow.

        Returns
        -------
        list[str]
            Matching objects, sorted for determinism (possibly empty if the
            subject has no edge with that relation).

        Raises
        ------
        KeyError
            If ``subject`` is not in the graph.
        """
        self._require_entity(subject)
        return sorted(
            obj for rel, obj in self._forward.get(subject, []) if rel == relation
        )

    def outgoing_relations(self, entity: str) -> set[str]:
        """Return the set of relation labels on edges leaving ``entity``.

        Useful for coarse type inference (a node that emits ``nationality`` is a
        person, one that emits ``city_in_country`` is a city, and so on).

        Parameters
        ----------
        entity : str
            An entity present in the graph.

        Returns
        -------
        set[str]
            Relation labels of the entity's outgoing edges (empty if it has
            none -- e.g. a pure object like a continent).

        Raises
        ------
        KeyError
            If ``entity`` is not in the graph.
        """
        self._require_entity(entity)
        return {rel for rel, _obj in self._forward.get(entity, [])}

    def subjects(self, relation: str, obj: str) -> list[str]:
        """Reverse 1-hop lookup: subjects that reach ``obj`` via ``relation``.

        Parameters
        ----------
        relation : str
            The relation to follow backwards.
        obj : str
            The tail entity.

        Returns
        -------
        list[str]
            Matching subjects, sorted for determinism (possibly empty).

        Raises
        ------
        KeyError
            If ``obj`` is not in the graph.
        """
        self._require_entity(obj)
        return sorted(
            subj for rel, subj in self._reverse.get(obj, []) if rel == relation
        )

    # -- multi-hop traversal ----------------------------------------------

    def traverse(self, start: str, relation_chain: list[str]) -> list[str]:
        """Follow a chain of relations forward from ``start``.

        At each step every currently-reached entity is expanded by the next
        relation in the chain; the set of reachable entities after the final
        relation is returned (sorted, de-duplicated).

        Parameters
        ----------
        start : str
            The entity to begin from.
        relation_chain : list[str]
            Relations to follow in order. An empty chain returns ``[start]``.

        Returns
        -------
        list[str]
            Entities reachable by following the whole chain (possibly empty if
            the chain breaks).

        Raises
        ------
        KeyError
            If ``start`` is not in the graph.
        """
        self._require_entity(start)
        frontier: set[str] = {start}
        for relation in relation_chain:
            nxt: set[str] = set()
            for node in frontier:
                for rel, obj in self._forward.get(node, []):
                    if rel == relation:
                        nxt.add(obj)
            frontier = nxt
            if not frontier:
                break
        if relation_chain:
            frontier.discard(start)
        return sorted(frontier)

    def n_hop(self, entity: str, max_hops: int) -> set[str]:
        """Return entities reachable from ``entity`` within ``max_hops`` steps.

        Traversal is over the *undirected* edge view, so reachability ignores
        edge direction. The start entity is excluded from the result.

        Parameters
        ----------
        entity : str
            The entity to begin from.
        max_hops : int
            Maximum number of edges to traverse (``>= 0``).

        Returns
        -------
        set[str]
            Reachable entities (excluding ``entity`` itself).

        Raises
        ------
        KeyError
            If ``entity`` is not in the graph.
        ValueError
            If ``max_hops`` is negative.
        """
        self._require_entity(entity)
        if max_hops < 0:
            raise ValueError("max_hops must be non-negative")
        seen: set[str] = {entity}
        frontier: set[str] = {entity}
        for _ in range(max_hops):
            nxt: set[str] = set()
            for node in frontier:
                for neighbor, _triple, _forward in self._undirected.get(node, []):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        nxt.add(neighbor)
            frontier = nxt
            if not frontier:
                break
        seen.discard(entity)
        return seen

    def shortest_path(self, a: str, b: str) -> list[Triple] | None:
        """Shortest connecting path between ``a`` and ``b`` (from-scratch BFS).

        Runs breadth-first search over the *undirected* edge view and returns
        the discovered path as an ordered list of the triples crossed, in the
        direction they connect ``a`` to ``b`` (each triple is reported with its
        true subject/relation/object, regardless of which way it was traversed).
        This is the provenance trail for a "how are X and Y related?" answer.

        Ties are broken deterministically: neighbors are expanded in sorted
        order, so among equally-short paths the lexicographically smallest is
        returned.

        Parameters
        ----------
        a : str
            Source entity.
        b : str
            Target entity.

        Returns
        -------
        list[Triple] or None
            The path triples from ``a`` to ``b``. ``[]`` (empty list) when
            ``a == b``. ``None`` when no path exists.

        Raises
        ------
        KeyError
            If either ``a`` or ``b`` is not in the graph.
        """
        self._require_entity(a)
        self._require_entity(b)
        if a == b:
            return []

        # BFS, recording the (predecessor, triple) used to reach each node.
        came_from: dict[str, tuple[str, Triple]] = {}
        visited: set[str] = {a}
        queue: deque[str] = deque([a])
        while queue:
            node = queue.popleft()
            # Deterministic expansion: sort by neighbor name, then triple text.
            edges = sorted(
                self._undirected.get(node, []),
                key=lambda e: (e[0], str(e[1])),
            )
            for neighbor, triple, _forward in edges:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                came_from[neighbor] = (node, triple)
                if neighbor == b:
                    return self._reconstruct(came_from, a, b)
                queue.append(neighbor)
        return None

    @staticmethod
    def _reconstruct(
        came_from: dict[str, tuple[str, Triple]], a: str, b: str
    ) -> list[Triple]:
        """Walk ``came_from`` predecessors back from ``b`` to ``a``."""
        path: list[Triple] = []
        node = b
        while node != a:
            prev, triple = came_from[node]
            path.append(triple)
            node = prev
        path.reverse()
        return path
