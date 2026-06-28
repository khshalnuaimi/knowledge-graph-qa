"""Question answering over a knowledge graph.

A small, self-contained toolkit that turns a natural-language question into an
answer plus the provenance path that justifies it:

- **graph** -- a from-scratch directed knowledge graph
  (:class:`KnowledgeGraph`) over ``(subject, relation, object)`` triples, with
  1-hop lookups, relation-chain traversal, and a hand-written breadth-first
  :meth:`KnowledgeGraph.shortest_path`.
- **embeddings** -- encode short texts into vectors (sentence-transformers when
  installed, a deterministic hashing fallback otherwise) and derive cosine
  similarities.
- **linking** -- map question text to graph symbols: an
  :class:`EntityLinker` (exact / alias / token-overlap / embedding) and a
  :class:`RelationLinker` (lexical, keyword-only cue phrases, deny-by-default --
  no embeddings).
- **qa** -- the end-to-end pipeline (:func:`answer_question`) that classifies a
  question, links it, queries or traverses the graph, and returns an
  :class:`Answer` with a confidence and a provenance trail.

The public API is intentionally small::

    from kg_qa import KnowledgeGraph, Triple, answer_question, get_embedder

See the README for the method description and a worked example.
"""

from __future__ import annotations

from .embeddings import (
    Embedder,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    cosine_distance_matrix,
    cosine_similarity_matrix,
    encode_one,
    get_embedder,
    sentence_transformers_available,
)
from .graph import KnowledgeGraph, Triple
from .linking import Candidate, EntityLinker, RelationLinker
from .qa import Answer, answer_question, classify_question

__version__ = "0.1.0"

__all__ = [
    # graph
    "KnowledgeGraph",
    "Triple",
    # embeddings
    "Embedder",
    "SentenceTransformerEmbedder",
    "HashingEmbedder",
    "get_embedder",
    "encode_one",
    "sentence_transformers_available",
    "cosine_similarity_matrix",
    "cosine_distance_matrix",
    # linking
    "Candidate",
    "EntityLinker",
    "RelationLinker",
    # qa
    "Answer",
    "answer_question",
    "classify_question",
    "__version__",
]
