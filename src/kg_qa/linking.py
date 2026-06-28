"""Link natural-language spans to graph entities and relations.

A question-answering pipeline must turn surface text ("the capital of the USA")
into graph symbols (the entity ``United States`` and the relation ``capital``).
Two linkers do this:

- :class:`EntityLinker` maps a span to the best-matching entity, trying exact /
  alias matches (on token boundaries) first, then content-token overlap, then
  an embedding cosine step that only re-ranks the lexically-grounded
  candidates. A span with no lexical signal links to nothing -- the linker
  refuses to invent an embedding-only match for an out-of-vocabulary span.
- :class:`RelationLinker` maps question phrasing to a relation by **cue phrases,
  which are required**: a relation is a candidate only if one of its cue phrases
  appears in the question. Embeddings only break ties *among the cue-matched
  relations* -- they never introduce an un-cued relation. So a question about a
  property the graph has no relation for (population, GDP, birth date, ...)
  matches no cue and links to nothing, rather than the nearest relation.

Both linkers return ranked ``(symbol, score, method)`` candidates so the caller
can inspect *why* a match was chosen and threshold on confidence. Both work with
the offline :class:`~kg_qa.embeddings.HashingEmbedder`, so linking degrades to
lexical matching when no real sentence encoder is installed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .embeddings import Embedder, encode_one

__all__ = [
    "Candidate",
    "EntityLinker",
    "RelationLinker",
    "DEFAULT_RELATION_CUES",
]

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Function words that carry no entity signal. They are removed before token-
# overlap matching so a span like "capital of duke" cannot link to "Laws of
# Motion" merely because both contain "of".
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
        "from", "in", "is", "it", "its", "of", "on", "or", "the", "to", "was",
        "were", "what", "which", "who", "whom", "where", "how", "that", "this",
        "with", "you", "your", "i", "we", "they", "tell", "me", "about", "into",
        "country", "city",
    }
)


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace for casefold comparison."""
    return " ".join(text.casefold().split())


def _tokens(text: str) -> set[str]:
    """Lowercase alphanumeric token set of ``text``."""
    return set(_TOKEN_RE.findall(text.lower()))


def _token_list(text: str) -> list[str]:
    """Lowercase alphanumeric token list of ``text`` (order preserved)."""
    return _TOKEN_RE.findall(text.lower())


def _contains_token_run(haystack: list[str], needle: list[str]) -> bool:
    """Return ``True`` if ``needle`` appears as a contiguous run of whole tokens.

    This is whole-token, boundary-safe containment: ``["uk"]`` matches the span
    ``"the uk economy"`` but NOT ``"duke"`` (which tokenizes to ``["duke"]``) and
    NOT ``"unknown"`` (``["unknown"]``). Substring matching is deliberately not
    used, because it fabricates links inside unrelated words.
    """
    if not needle:
        return False
    n, m = len(haystack), len(needle)
    for i in range(n - m + 1):
        if haystack[i : i + m] == needle:
            return True
    return False


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors (0 for a zero vector)."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@dataclass(frozen=True)
class Candidate:
    """A ranked linking candidate.

    Parameters
    ----------
    symbol : str
        The matched entity or relation.
    score : float
        Match score in ``[0, 1]``; higher is better.
    method : str
        Which strategy produced the match: ``"exact"``, ``"alias"``,
        ``"overlap"``, or ``"embedding"``.
    """

    symbol: str
    score: float
    method: str


# Methods backed by a literal lexical signal (exact symbol, alias token-run, or
# shared tokens). An "embedding"-only candidate has none of these, so callers
# should treat it as a weak, semantics-only guess.
LEXICAL_METHODS = frozenset({"exact", "alias", "overlap"})


# Default natural-language cues for the relations used in the bundled KG. The
# graph carries the relation symbols; these phrases let a question reach them.
DEFAULT_RELATION_CUES: dict[str, list[str]] = {
    "capital": ["capital", "capitals", "capital city"],
    "currency": ["currency", "currencies", "money", "legal tender"],
    "country_in_continent": ["continent", "continents"],
    # city_in_country cues are predicate-specific containment phrasings -- they
    # require the word "country" together with a containment sense ("is in",
    # "located in", "the country of"). Bare "which country" alone is NOT a cue,
    # so "which country BORDERS / is a MEMBER of / is HEADQUARTERED in X" does
    # not match this relation (those carry their own stronger predicate cues).
    "city_in_country": [
        "which country is",
        "what country is",
        "in which country",
        "the country of",
        "country is located in",
    ],
    "primary_language": [
        "language",
        "languages",
        "primary language",
        "main language",
        "spoken",
        "speak",
    ],
    "borders": ["border", "borders", "neighbor", "adjacent"],
    "member_of": [
        "member of",
        "members of",
        "member",
        "members",
        "belongs to",
        "belong to",
        "membership",
    ],
    "field": ["field", "discipline", "area of study", "branch of science"],
    "known_for": ["known for", "famous for", "discovered", "contribution", "noted for"],
    # Nationality requires an explicit ORIGIN cue. "from" is an origin marker
    # (covers "the country X is from", "what country is X from", "where is X
    # from"); a bare locational "where is X" with NO "from" is deliberately not
    # a nationality cue, so "Where is Einstein?" links no relation -> IDK, while
    # "Where is Einstein from?" / "What country is Einstein from?" correctly
    # link nationality. Origin markers never include "famous in" / "worked in".
    "nationality": ["nationality", "citizen of", "born in", "from"],
    "headquartered_in": ["headquarters", "headquartered", "based in"],
}


# Relations whose cue, when it fires, is a *weak / bridge default* that loses to
# a stronger answer predicate. Two cases:
#   - ``city_in_country`` is weak containment: "which country BORDERS X" must be
#     answered by ``borders``, not by the generic "located in" containment.
#   - ``nationality`` is a chain *bridge*: in "the currency of the country X is
#     from", the "is from" marks the bridge country, not the asked relation, so
#     when a stronger answer predicate (currency / continent / ...) co-occurs,
#     ``nationality`` is suppressed as an answer and used only as the chain hop.
# When NO stronger predicate co-occurs, the default is NOT suppressed -- so
# "What is the nationality of X?" still resolves to ``nationality``.
_WEAK_OR_BRIDGE_RELATIONS = frozenset({"city_in_country", "nationality"})


class EntityLinker:
    """Link a text span to the best-matching graph entity.

    Strategy, in priority order:

    1. **Exact / alias match.** Casefold the span and look it up against the
       entity names and the alias map. A hit scores ``1.0``. An alias also
       matches when its *whole-token sequence* appears as a contiguous run in
       the span (so ``"UK"`` matches ``"the uk economy"`` but never ``"Duke"``
       or ``"unknown"``).
    2. **Token overlap.** Jaccard-style overlap between the span tokens and each
       entity's tokens; cheap lexical matching for partial spans.
    3. **Embedding cosine.** When there is a lexical signal (token overlap),
       embeddings re-rank those candidates by cosine similarity. With *no*
       lexical signal at all -- no exact match, no alias token-run, no shared
       token -- the linker returns **no candidate** rather than letting the
       embedding similarity invent one. This is what stops an unlinkable span
       like ``"Gotham"`` from being silently bound to some unrelated entity (a
       real risk with the offline hashing embedder, whose vectors are lexical
       noise for out-of-vocabulary spans).

    Parameters
    ----------
    entities : Sequence[str]
        The entity names to link against.
    embedder : Embedder
        Backend used for the embedding fallback.
    aliases : Mapping[str, str], optional
        Map from surface alias (e.g. ``"USA"``) to canonical entity (e.g.
        ``"United States"``). Matched case-insensitively, on token boundaries.
    """

    def __init__(
        self,
        entities: Sequence[str],
        embedder: Embedder,
        aliases: Mapping[str, str] | None = None,
    ) -> None:
        self.entities = list(entities)
        self.embedder = embedder
        self.aliases = dict(aliases or {})
        self._by_norm = {_normalize(e): e for e in self.entities}
        self._alias_by_norm = {
            _normalize(alias): target for alias, target in self.aliases.items()
        }
        # Alias token sequences for boundary-safe containment matching.
        self._alias_token_seqs: list[tuple[list[str], str]] = [
            (_token_list(alias), target)
            for alias, target in self.aliases.items()
            if _token_list(alias)
        ]
        # Content tokens per entity (stopwords removed) for overlap matching.
        self._entity_tokens = {e: _tokens(e) - _STOPWORDS for e in self.entities}
        # Cache entity embeddings once.
        if self.entities:
            self._entity_vecs = embedder.encode(self.entities)
        else:
            self._entity_vecs = np.zeros((0, 1), dtype=np.float64)

    def link(self, span: str, *, top_k: int = 3) -> list[Candidate]:
        """Return up to ``top_k`` ranked candidate entities for ``span``.

        Parameters
        ----------
        span : str
            The surface text to link.
        top_k : int, default 3
            Maximum number of candidates to return.

        Returns
        -------
        list[Candidate]
            Candidates sorted by descending score. **Empty** when the span has
            no lexical signal at all (no exact match, no alias token-run, no
            shared token) -- the linker does not invent an embedding-only match
            for an out-of-vocabulary span. The ranking is also **deny-by-default
            on ties**: if the top score is shared by two or more *distinct*
            entities (an ambiguous partial like "United" -> United Kingdom /
            Nations / States), the list is empty so the caller answers IDK
            rather than picking an arbitrary first.
        """
        norm = _normalize(span)

        # 1. Exact / alias match (whole-string) -- always unique.
        if norm in self._by_norm:
            return [Candidate(self._by_norm[norm], 1.0, "exact")]
        if norm in self._alias_by_norm:
            return [Candidate(self._alias_by_norm[norm], 1.0, "alias")]

        # Alias token-run: alias tokens appear contiguously, on token
        # boundaries, inside the span. (Never substring -- "Duke" != "UK".)
        span_token_list = _token_list(span)
        for alias_seq, target in self._alias_token_seqs:
            if _contains_token_run(span_token_list, alias_seq):
                return [Candidate(target, 0.95, "alias")]

        # 2. Token overlap (Jaccard) on CONTENT tokens (stopwords removed) -- so
        # "capital of duke" does not link to "Laws of Motion" via "of". Only
        # entities that share >=1 content token are candidates: the lexical gate.
        span_tokens = set(span_token_list) - _STOPWORDS
        overlap: list[Candidate] = []
        if span_tokens:
            for entity, etoks in self._entity_tokens.items():
                if not etoks:
                    continue
                inter = span_tokens & etoks
                if not inter:
                    continue
                union = span_tokens | etoks
                score = len(inter) / len(union)
                overlap.append(Candidate(entity, score, "overlap"))

        if not overlap:
            # No lexical signal anywhere -> refuse to guess from embeddings.
            return []

        overlap.sort(key=lambda c: (-c.score, c.symbol))
        # DENY-BY-DEFAULT ON A LEXICAL TIE: if the best overlap score is shared
        # by >= 2 distinct entities (an ambiguous partial like "United" ->
        # United Kingdom / Nations / States, or "International" -> IOC / ITU),
        # there is no unique winner -> refuse rather than pick the first or let
        # the noisy embedding re-rank break the tie arbitrarily.
        top_overlap = overlap[0].score
        tied_top = {c.symbol for c in overlap if c.score == top_overlap}
        if len(tied_top) > 1:
            return []

        # A full-entity-name hit (Jaccard 1.0) is decisive (and now unique).
        if overlap[0].score >= 0.99:
            return overlap[:top_k]

        # 3. Embedding cosine, but only to RE-RANK the lexically-grounded
        # candidates -- never to introduce a new, overlap-free entity.
        if self.entities:
            qvec = encode_one(self.embedder, span)
            entity_index = {e: i for i, e in enumerate(self.entities)}
            embedding: dict[str, Candidate] = {}
            for cand in overlap:
                evec = self._entity_vecs[entity_index[cand.symbol]]
                sim = _cosine(qvec, evec)
                embedding[cand.symbol] = Candidate(
                    cand.symbol, (sim + 1.0) / 2.0, "embedding"
                )
            # Keep, per entity, whichever of {overlap, embedding} scores higher.
            best: dict[str, Candidate] = {}
            for cand in [*overlap, *embedding.values()]:
                cur = best.get(cand.symbol)
                if cur is None or cand.score > cur.score:
                    best[cand.symbol] = cand
            merged = sorted(best.values(), key=lambda c: (-c.score, c.symbol))
            return merged[:top_k]

        return overlap[:top_k]

    def best(self, span: str) -> Candidate | None:
        """Return the single best candidate for ``span`` (or ``None`` if empty/tied)."""
        ranked = self.link(span, top_k=1)
        return ranked[0] if ranked else None


class RelationLinker:
    """Link question phrasing to a graph relation via cue phrases (deny-by-default).

    Relation linking is purely lexical and **deny-by-default**: a relation is a
    candidate only if one of its cue phrases matches the question, a weak
    containment default is suppressed when a stronger predicate also matched, and
    an ambiguous question (more than one distinct predicate still matching) links
    to nothing. So a question about an unsupported property (population, GDP,
    birth date, ...) or with an ambiguous head predicate returns no relation, and
    the pipeline answers "I don't know" rather than fabricating. Embeddings are
    deliberately *not* used here -- a fuzzy nearest-relation guess is exactly the
    failure mode this class exists to prevent.

    Parameters
    ----------
    relations : Sequence[str]
        The relation symbols present in the graph. Only relations that also
        have cues are linkable.
    embedder : Embedder
        Accepted for a uniform linker interface; relation linking does not use
        it (cue matching is lexical and deny-by-default).
    cues : Mapping[str, Sequence[str]], optional
        Map from relation symbol to its natural-language cue phrases. Defaults
        to :data:`DEFAULT_RELATION_CUES`, filtered to ``relations``.
    """

    def __init__(
        self,
        relations: Sequence[str],
        embedder: Embedder,
        cues: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.relations = list(relations)
        self.embedder = embedder  # accepted for interface symmetry; unused here
        source = cues if cues is not None else DEFAULT_RELATION_CUES
        # Keep only cues for relations actually in the graph.
        self.cues = {
            rel: list(phrases)
            for rel, phrases in source.items()
            if rel in set(self.relations)
        }

    def link(self, question: str, *, top_k: int = 3) -> list[Candidate]:
        """Return up to ``top_k`` ranked candidate relations for ``question``.

        Parameters
        ----------
        question : str
            The natural-language question (or relation phrase).
        top_k : int, default 3
            Maximum number of candidates to return.

        Returns
        -------
        list[Candidate]
            The cue-matched relations -- **but the linker is deny-by-default**:

            - No cue phrase matches -> ``[]`` (a property the graph has no
              relation for: population, GDP, birth date, colour, ...).
            - Exactly one relation matches -> that relation.
            - A *weak containment* relation (``city_in_country``) matches
              alongside a stronger predicate relation -> the weak one is
              suppressed (so "which country BORDERS X" answers via ``borders``,
              never via containment).
            - Two or more *distinct predicate* relations still match after
              suppression -> the question is **ambiguous**, so ``[]`` is
              returned and the caller answers "I don't know" rather than guess.

            Refusing is always safe; the only failure mode is fabricating, so
            an ambiguous head predicate never silently resolves to one relation.
        """
        norm = _normalize(question)

        # Keyword hits: a relation is a candidate ONLY if one of its cue phrases
        # appears as a whole-phrase match in the question. No cue hit -> no
        # candidate (the no-fabrication gate, mirroring the entity linker).
        keyword: list[Candidate] = []
        for rel, phrases in self.cues.items():
            best_len = 0
            for phrase in phrases:
                p = _normalize(phrase)
                if p and re.search(rf"(?<!\w){re.escape(p)}(?!\w)", norm):
                    best_len = max(best_len, len(p))
            if best_len > 0:
                # Longer, more specific phrases score higher.
                score = min(0.99, 0.7 + 0.01 * best_len)
                keyword.append(Candidate(rel, score, "keyword"))

        if not keyword:
            return []

        matched = {c.symbol for c in keyword}

        # Origin beats generic containment: an explicit origin marker ("from",
        # "born in", "nationality", ...) means "what country is <person> FROM"
        # is an ORIGIN question, not a city-in-country containment question, so
        # nationality outranks the weak city_in_country default. (Plain "which
        # country is Geneva in" has no origin marker -> city_in_country stays.)
        if "nationality" in matched and "city_in_country" in matched:
            keyword = [c for c in keyword if c.symbol != "city_in_country"]
            matched.discard("city_in_country")

        # Suppress weak containment / bridge relations when a stronger answer
        # predicate also matched. (If only weak/bridge relations matched, keep
        # them -- e.g. "What is the nationality of X?" -> nationality.)
        strong = matched - _WEAK_OR_BRIDGE_RELATIONS
        if strong:
            keyword = [c for c in keyword if c.symbol in strong]
            matched = strong

        # Deny-by-default: a single surviving relation answers; anything still
        # ambiguous (>1 distinct predicate) refuses.
        if len(matched) != 1:
            return []
        return keyword[:top_k]

    def best(self, question: str) -> Candidate | None:
        """Return the single relation candidate, or ``None`` if no/ambiguous cue."""
        ranked = self.link(question, top_k=1)
        return ranked[0] if ranked else None

    def has_cue(self, question: str) -> bool:
        """Whether ANY relation cue phrase appears in ``question``.

        Unlike :meth:`best` (which returns ``None`` on an *ambiguous* multi-cue
        match), this is True even when several relation cues match. It lets a
        caller detect "this is a relation question" (e.g. "the capital and
        currency of France") and route it through the factoid/ambiguity gate
        rather than a describe dump.
        """
        norm = _normalize(question)
        for phrases in self.cues.values():
            for phrase in phrases:
                p = _normalize(phrase)
                if p and re.search(rf"(?<!\w){re.escape(p)}(?!\w)", norm):
                    return True
        return False
