"""Answer natural-language questions over a knowledge graph.

This is the end-to-end pipeline that ties the other modules together:

1. **Classify** the question into a type from light surface cues (a relational
   "how are X and Y related?", a 1-hop factoid, a multi-hop chain, or a
   "describe X" neighborhood query).
2. **Link** the mentioned entities (:class:`~kg_qa.linking.EntityLinker`) and,
   for factoid/multi-hop questions, the relation
   (:class:`~kg_qa.linking.RelationLinker`).
3. **Query / traverse** the graph: a direct 1-hop lookup, a relation-chain
   traversal, or a breadth-first :meth:`~kg_qa.graph.KnowledgeGraph.shortest_path`.
4. **Assemble** an :class:`Answer` carrying the text answer, the provenance path
   (the triples used), and a confidence derived from the linking scores.

When entity or relation linking fails, the pipeline returns a low-confidence
``"I don't know ..."`` answer with an empty path. Every other answer is built from
triples in the graph, but linking can bind a longer name to a shorter entity or
ignore part of the question, so check the linked entities and relation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .embeddings import Embedder, get_embedder
from .graph import KnowledgeGraph, Triple
from .linking import Candidate, EntityLinker, RelationLinker

__all__ = ["Answer", "answer_question", "classify_question"]


@dataclass(frozen=True)
class Answer:
    """The result of answering a question.

    Parameters
    ----------
    question : str
        The original question text.
    answer : str
        The natural-language answer (``"I don't know ..."`` when unanswerable).
    question_type : str
        One of ``"relation"``, ``"factoid"``, ``"multi_hop"``, ``"describe"``,
        or ``"unknown"``.
    entities : list[str]
        The graph entities the question was linked to.
    relation : str or None
        The linked relation, when the question type uses one.
    path : list[Triple]
        Provenance: the triples that justify the answer (empty when unknown).
    confidence : float
        A heuristic confidence in ``[0, 1]`` (see :func:`answer_question`).
    """

    question: str
    answer: str
    question_type: str
    entities: list[str] = field(default_factory=list)
    relation: str | None = None
    path: list[Triple] = field(default_factory=list)
    confidence: float = 0.0


# Phrases that signal a "how are X and Y related?" question.
_RELATION_PATTERNS = [
    re.compile(r"how (?:is|are) (.+?) (?:related|connected) to (.+?)\??$", re.I),
    re.compile(r"(?:connection|relationship|link) between (.+?) and (.+?)\??$", re.I),
    re.compile(r"(?:path|route) (?:from|between) (.+?) (?:to|and) (.+?)\??$", re.I),
    re.compile(r"how (?:do|does) (.+?) (?:relate|connect) to (.+?)\??$", re.I),
]

# Phrases that signal a "describe / tell me about X" neighborhood query.
_DESCRIBE_PATTERNS = [
    re.compile(r"(?:what do you know about|tell me about) (.+?)\??$", re.I),
    re.compile(r"(?:facts about|describe|summari[sz]e) (.+?)\??$", re.I),
]
# "who is/was X" is a describe ONLY when no relation predicate is present.
# "Who is France a member of?" carries the member_of predicate and must route
# through the typed factoid path, not dump a neighborhood description.
_WHO_DESCRIBE_PATTERN = re.compile(r"who (?:is|was) (.+?)\??$", re.I)

# A factoid head like "what is the capital of France" / "where is Egypt located".
_FACTOID_PATTERNS = [
    re.compile(r"(?:what|which) (?:is|are) the (.+?) of (.+?)\??$", re.I),
    re.compile(r"(?:what|which) (.+?) (?:is|are) (.+?) (?:in|on|of)\??$", re.I),
    re.compile(r"where (?:is|are) (.+?) (.+?)\??$", re.I),
]


def classify_question(question: str) -> str:
    """Classify ``question`` into a coarse type from surface cues.

    Parameters
    ----------
    question : str
        The natural-language question.

    Returns
    -------
    str
        One of ``"relation"``, ``"describe"``, ``"factoid"``. The caller decides
        whether a factoid is really a multi-hop chain after relation linking;
        this function only reads surface phrasing.
    """
    q = question.strip()
    for pat in _RELATION_PATTERNS:
        if pat.search(q):
            return "relation"
    for pat in _DESCRIBE_PATTERNS:
        if pat.search(q):
            return "describe"
    if _WHO_DESCRIBE_PATTERN.search(q):
        # Surface-level: "who is/was X" looks like describe. The caller may
        # re-route it to the factoid path when a relation predicate is present
        # (see :func:`answer_question`).
        return "describe"
    return "factoid"


def _relation_entities(question: str) -> tuple[str, str] | None:
    """Extract the two entity spans from a relational question, if present."""
    for pat in _RELATION_PATTERNS:
        m = pat.search(question.strip())
        if m:
            return m.group(1).strip(), m.group(2).strip()
    return None


def _describe_entity(question: str) -> str | None:
    """Extract the single entity span from a describe question, if present."""
    for pat in (*_DESCRIBE_PATTERNS, _WHO_DESCRIBE_PATTERN):
        m = pat.search(question.strip())
        if m:
            return m.group(1).strip()
    return None


def _strip_question_words(question: str) -> str:
    """Drop leading interrogatives so the residue is mostly entity/relation text."""
    q = question.strip().rstrip("?")
    q = re.sub(
        r"^(what|which|where|who|how|is|are|the|of|do|does)\b\s*",
        "",
        q,
        flags=re.I,
    )
    return q.strip()


def _describe_path(kg: KnowledgeGraph, entity: str) -> list[Triple]:
    """All neighbor triples of ``entity`` (its local provenance)."""
    return kg.neighbors(entity)


def _join_objects(objects: list[str]) -> str:
    """Join answer objects into a natural English list ("A, B and C")."""
    if len(objects) == 1:
        return objects[0]
    if len(objects) == 2:
        return f"{objects[0]} and {objects[1]}"
    return f"{', '.join(objects[:-1])} and {objects[-1]}"


def _ends_sentence(text: str) -> bool:
    """Return ``True`` if ``text`` already ends with sentence punctuation."""
    return text.rstrip().endswith((".", "!", "?"))


def _period(text: str) -> str:
    """Append a period unless the text already ends with sentence punctuation."""
    return text if _ends_sentence(text) else text + "."


# Relation-specific answer templates. Each takes the subject string and the
# already-joined object string and returns a natural-English clause (no trailing
# period -- :func:`_period` adds one, avoiding doubled punctuation such as
# "Washington, D.C.."). A relation with no template falls back to a generic
# phrasing, so the system still answers relations added by the caller.
_FACTOID_TEMPLATES: dict[str, str] = {
    "capital": "The capital of {subj} is {obj}",
    "currency": "The currency of {subj} is {obj}",
    "country_in_continent": "{subj} is located in {obj}",
    "city_in_country": "{subj} is located in {obj}",
    "primary_language": "A primary language of {subj} is {obj}",
    "borders": "{subj} borders {obj}",
    "member_of": "{subj} is a member of {obj}",
    "field": "{subj} worked in the field of {obj}",
    "known_for": "{subj} is known for {obj}",
    "nationality": "{subj} was from {obj}",
    "headquartered_in": "{subj} is headquartered in {obj}",
}


# Friendly noun for a relation symbol, for prose / "I don't know" messages.
_RELATION_NOUNS: dict[str, str] = {
    "capital": "capital",
    "currency": "currency",
    "country_in_continent": "continent",
    "city_in_country": "country",
    "primary_language": "primary language",
    "borders": "bordering country",
    "member_of": "membership",
    "field": "field",
    "known_for": "best-known contribution",
    "nationality": "nationality",
    "headquartered_in": "headquarters city",
}


def _relation_noun(relation: str) -> str:
    """Return a readable noun phrase for a relation symbol."""
    return _RELATION_NOUNS.get(relation, _humanize_relation(relation))


def _humanize_relation(relation: str) -> str:
    """Turn a relation symbol into readable words (``country_in_continent`` ->
    ``country in continent``) so no raw underscore label leaks into prose."""
    return relation.replace("_", " ")


# Subjects whose ``headquartered_in`` fact is a *de facto main seat* rather than
# a single official HQ (the EU's institutions are split across several cities).
_DE_FACTO_SEAT_SUBJECTS = frozenset({"European Union"})


def _render_factoid(relation: str, subject: str, objects: list[str]) -> str:
    """Render a natural-English answer for a 1-hop factoid."""
    obj = _join_objects(objects)
    # Languages can be plural; phrase them naturally when there are several.
    if relation == "primary_language":
        if len(objects) > 1:
            return _period(f"The primary languages of {subject} are {obj}")
        return _period(f"The primary language of {subject} is {obj}")
    # The EU has no single HQ; phrase its seat honestly.
    if relation == "headquartered_in" and subject in _DE_FACTO_SEAT_SUBJECTS:
        return _period(f"{subject} has its de facto main seat in {obj}")
    template = _FACTOID_TEMPLATES.get(relation)
    if template is None:
        # Caller-defined relation with no template: humanize the label so no
        # raw underscore-joined symbol leaks into the prose answer.
        text = f"The {_humanize_relation(relation)} of {subject} is {obj}"
    else:
        text = template.format(subj=subject, obj=obj)
    return _period(text)


def _render_triple_clause(triple: Triple, entity: str) -> str:
    """Render one triple as a short clause, relative to the described ``entity``.

    Outgoing edges (``entity`` is the subject) read as statements about the
    entity ("its capital is X"); incoming edges (``entity`` is the object) name
    the other side ("Y is located in it").
    """
    if triple.subject == entity:
        outgoing: dict[str, str] = {
            "capital": "its capital is {obj}",
            "currency": "its currency is {obj}",
            "country_in_continent": "it is located in {obj}",
            "city_in_country": "it is located in {obj}",
            "primary_language": "a primary language is {obj}",
            "borders": "it borders {obj}",
            "member_of": "it is a member of {obj}",
            "field": "its field is {obj}",
            "known_for": "it is known for {obj}",
            "nationality": "its nationality is {obj}",
            "headquartered_in": "it is headquartered in {obj}",
        }
        template = outgoing.get(triple.relation)
        if template is not None:
            return template.format(obj=triple.obj)
        return f"its {triple.relation.replace('_', ' ')} is {triple.obj}"
    # Incoming edge: the described entity is the object.
    incoming: dict[str, str] = {
        "capital": "{subj} has it as a capital",
        "country_in_continent": "{subj} is located in it",
        "city_in_country": "{subj} is located in it",
        "borders": "{subj} borders it",
        "member_of": "{subj} is a member of it",
        "headquartered_in": "{subj} is headquartered in it",
        "nationality": "{subj} has it as a nationality",
        "field": "{subj} works in it",
    }
    template = incoming.get(triple.relation)
    if template is not None:
        return template.format(subj=triple.subject)
    return f"{triple.subject} {triple.relation.replace('_', ' ')} it"


def _render_step_prose(triple: Triple, source: str) -> tuple[str, str]:
    """Render one path step as a prose clause, oriented from ``source``.

    Returns ``(clause, next_node)`` where ``clause`` reads naturally in the
    direction of travel and ``next_node`` is the entity reached. The triple is
    stored canonically (subject -> object); if we are traversing it backwards
    (``source`` is the object), the clause is phrased accordingly. The raw
    ``-[relation]->`` notation is never used here -- only in ``Answer.path``.
    """
    forward_templates: dict[str, str] = {
        "capital": "{a}'s capital is {b}",
        "currency": "{a}'s currency is {b}",
        "country_in_continent": "{a} is located in {b}",
        "city_in_country": "{a} is located in {b}",
        "primary_language": "a primary language of {a} is {b}",
        "borders": "{a} borders {b}",
        "member_of": "{a} is a member of {b}",
        "field": "{a} worked in the field of {b}",
        "known_for": "{a} is known for {b}",
        "nationality": "{a} was from {b}",
        "headquartered_in": "{a} is headquartered in {b}",
    }
    backward_templates: dict[str, str] = {
        "capital": "{a} is the capital of {b}",
        "country_in_continent": "{a} contains {b}",
        "city_in_country": "{a} is home to the city {b}",
        "borders": "{a} borders {b}",
        "member_of": "{a} has {b} as a member",
        "headquartered_in": "{a} is the headquarters city of {b}",
        "nationality": "{a} is the nationality of {b}",
        "field": "{a} is the field of {b}",
    }
    if triple.subject == source:
        nxt = triple.obj
        tmpl = forward_templates.get(triple.relation)
        if tmpl is None:
            return f"{source} {_humanize_relation(triple.relation)} {nxt}", nxt
        return tmpl.format(a=source, b=nxt), nxt
    # Traversing backwards: source is the object.
    nxt = triple.subject
    tmpl = backward_templates.get(triple.relation)
    if tmpl is None:
        rel_words = _humanize_relation(triple.relation)
        return f"{source} is linked to {nxt} via {rel_words}", nxt
    return tmpl.format(a=source, b=nxt), nxt


def _render_relation_prose(start: str, path: list[Triple]) -> str:
    """Render a connecting path from ``start`` as a single prose sentence."""
    clauses: list[str] = []
    node = start
    for triple in path:
        clause, node = _render_step_prose(triple, node)
        clauses.append(clause)
    return _period(", and ".join(clauses))


def _render_multi_hop(
    relation: str, subject: str, intermediate: str, objects: list[str]
) -> str:
    """Render a natural-English answer for a 2-hop chain, naming the bridge.

    The phrasing names the bridge entity explicitly ("via Germany") so the
    two-hop reasoning is transparent, then states the leaf fact with the same
    relation-specific wording the 1-hop templates use.
    """
    leaf = _render_factoid(relation, intermediate, objects).rstrip(".")
    # Lower-case the leading article of the leaf clause so it reads as a
    # continuation ("..., the capital of Switzerland is Bern").
    first_word = leaf.split(" ", 1)[0]
    if first_word in {"The", "A", "An"}:
        leaf = leaf[0].lower() + leaf[1:]
    return _period(f"Via {intermediate} ({subject}'s 1-hop link), {leaf}")


def _render_hop_to_country(
    subject: str, relation: str, intermediate: str, countries: list[str]
) -> str:
    """Render a head-correcting chain answer, naming the bridge entity.

    Currently the only such chain is org --headquartered_in--> city
    --city_in_country--> country, e.g. "UNESCO is headquartered in Paris, which
    is in France." For a de-facto-seat subject (the EU) the seat is rendered
    honestly. Falls back to a generic bridge phrasing for other relations.
    """
    country = _join_objects(countries)
    if relation == "headquartered_in":
        if subject in _DE_FACTO_SEAT_SUBJECTS:
            return _period(
                f"{subject}'s institutions are split across several cities; its "
                f"de facto main seat, {intermediate}, is in {country}"
            )
        return _period(
            f"{subject} is headquartered in {intermediate}, which is in {country}"
        )
    return _period(
        f"Via {intermediate}, {subject} resolves to {country}"
    )


def answer_question(
    kg: KnowledgeGraph,
    question: str,
    *,
    embedder: Embedder | None = None,
    aliases: dict[str, str] | None = None,
    relation_cues: dict[str, list[str]] | None = None,
    link_threshold: float = 0.35,
    embedding_link_threshold: float = 0.6,
) -> Answer:
    """Answer ``question`` against the knowledge graph ``kg``.

    Parameters
    ----------
    kg : KnowledgeGraph
        The graph to query.
    question : str
        The natural-language question.
    embedder : Embedder, optional
        Embedding backend for the linkers. Defaults to
        :func:`~kg_qa.embeddings.get_embedder` (real embeddings if installed,
        the deterministic hashing fallback otherwise).
    aliases : dict[str, str], optional
        Surface-alias to canonical-entity map passed to the entity linker.
    relation_cues : dict[str, list[str]], optional
        Relation-to-cue-phrases map passed to the relation linker. Defaults to
        :data:`~kg_qa.linking.DEFAULT_RELATION_CUES`.
    link_threshold : float, default 0.35
        Minimum score to accept an entity match found by a *lexical* method
        (exact / alias / token overlap). Below it the pipeline returns an
        "I don't know" answer rather than guessing.
    embedding_link_threshold : float, default 0.6
        Higher minimum applied when the best entity candidate was produced by
        the *embedding* method (no exact/alias/token hit). Embedding similarity
        is a weak signal -- especially under the offline hashing backend -- so
        it must clear a stricter bar before the pipeline will answer from it.

    Returns
    -------
    Answer
        The answer with its provenance path and a heuristic confidence. The
        confidence is the product of the entity-link score and (for factoid /
        multi-hop questions) the relation-link score, scaled to ``[0, 1]``; a
        ``"describe"`` answer uses the entity-link score alone, and an
        unanswerable question returns confidence ``0``. For two-hop answers the
        confidence is further multiplied by 0.8 (the country-of-origin chain
        leaves the entity score out), how-related answers use the lower of the
        two entity scores, and questions about several entities at once leave
        the entity scores out.
    """
    embedder = embedder if embedder is not None else get_embedder()
    entity_linker = EntityLinker(sorted(kg.entities), embedder, aliases=aliases)
    relation_linker = RelationLinker(sorted(kg.relations), embedder, cues=relation_cues)

    # Every dispatch path produces ``result``; the single function exit then runs
    # the UNIVERSAL type-gate choke-point (_finalize_answer) so NO path -- current
    # or future -- can return a relation-bound answer whose delivered type
    # mismatches the asked head / a locative predicate.
    result = _dispatch(
        kg,
        question,
        entity_linker,
        relation_linker,
        link_threshold,
        embedding_link_threshold,
    )
    return _finalize_answer(result, question)


def _dispatch(
    kg: KnowledgeGraph,
    question: str,
    entity_linker: EntityLinker,
    relation_linker: RelationLinker,
    link_threshold: float,
    embedding_threshold: float,
) -> Answer:
    """Route ``question`` to a renderer. The caller applies the final type gate."""
    qtype = classify_question(question)

    # ---- EMBEDDED-ORIGIN GATE (entry-point invariant, runs before conjunction) -
    # "the <relation> of the country/place <X> [and <Y>...] is/are from" means the
    # answer subject is the DERIVED country of X (and Y, ...), NOT X itself. This
    # frame must be recognized REGARDLESS of conjunction, so a country-named
    # conjunct ("the country France and Germany are from") can never strip the
    # wrapper and leak a direct country fact. Only the whitelisted person->country
    # chain may answer (single person, or all-person conjunction); any non-person
    # conjunct makes the "country X is from" wrapper meaningless -> IDK.
    if _has_embedded_country_subject(question):
        return _answer_embedded_origin(
            kg, question, entity_linker, relation_linker,
            link_threshold, embedding_threshold,
        )

    # A relationship-path query ("how are X and Y related?", "connection between
    # X and Y") naturally has TWO endpoints joined by "and"; that is its normal
    # form, NOT a conjoined operand. Dispatch it to the relation renderer, which
    # itself refuses when an endpoint is internally conjoined (>2 entities).
    if qtype == "relation":
        return _answer_relation(
            kg, question, entity_linker, link_threshold, embedding_threshold
        )

    # ---- PRE-DISPATCH CONJUNCTION GATE (structural, applies to ALL renderers) --
    # A top-level conjunction of entity mentions ("A and B") in a NON-relation
    # question is resolved HERE, before any renderer is chosen, so factoid /
    # describe / bare-locative / chain renderers can NEVER see an unguarded
    # conjunction. Every conjunct must resolve to a unique entity (any
    # unresolved -> IDK, never partial); supported types answer all subjects
    # through the one type gate; unsupported/ambiguous types refuse. This is the
    # single guarantee that no renderer returns a partial / first-only answer.
    conj = _conjoined_subjects(
        question, entity_linker, link_threshold, embedding_threshold
    )
    if conj.is_conjunction:
        return _answer_conjunction(
            kg, question, conj, entity_linker, relation_linker
        )

    # DESCRIBE IS A FUNNEL, NOT A SIDE-DOOR. A "describe X" / "tell me about X" /
    # "who is X" question routes to the neighborhood dump ONLY when its span is a
    # bare single entity. If the span carries ANY relation cue ("describe the
    # currency of Japan", "describe the capital and currency of France") or an
    # explicit typed head, re-route it through the closed factoid parser so it
    # funnels through the type gate (multi-relation ambiguity -> IDK there).
    # (Conjunctions were already handled by the pre-dispatch gate above.)
    if qtype == "describe":
        span = _describe_entity(question) or question
        # A typed which/what <head> (NOT the bare "who"/"where" every describe
        # carries) signals a factoid, as does any relation cue in the span.
        has_typed_head = _asked_head_type(question) not in (None, "who", "where")
        if relation_linker.has_cue(span) or has_typed_head:
            qtype = "factoid"

    if qtype == "relation":
        return _answer_relation(
            kg, question, entity_linker, link_threshold, embedding_threshold
        )
    if qtype == "describe":
        return _answer_describe(
            kg, question, entity_linker, link_threshold, embedding_threshold
        )
    return _answer_factoid(
        kg,
        question,
        entity_linker,
        relation_linker,
        link_threshold,
        embedding_threshold,
    )


def _accept(cand: Candidate, link_threshold: float, embedding_threshold: float) -> bool:
    """Whether a linked candidate clears its method-specific acceptance bar."""
    if cand.method == "embedding":
        return cand.score >= embedding_threshold
    return cand.score >= link_threshold


def _unknown(question: str, qtype: str, reason: str) -> Answer:
    """Build a zero-confidence 'I don't know' answer (never fabricates)."""
    return Answer(
        question=question,
        answer=f"I don't know -- {reason}.",
        question_type=qtype,
        confidence=0.0,
    )


def _answer_relation(
    kg: KnowledgeGraph,
    question: str,
    entity_linker: EntityLinker,
    link_threshold: float,
    embedding_threshold: float,
) -> Answer:
    """Answer 'how are X and Y related?' via the shortest connecting path."""
    spans = _relation_entities(question)
    if spans is None:
        return _unknown(question, "relation", "could not find two entities")
    # A relationship path has exactly two endpoints. If EITHER endpoint is itself
    # a conjunction of >= 2 distinct entities ("how are France AND Atlantis
    # related to Europe"), the operand is unsupported -> IDK, never a one-sided
    # answer. (The plain "X and Y" split between the two endpoints is normal.)
    for span in spans:
        endpoint_conj = _conjoined_subjects(
            span, entity_linker, link_threshold, embedding_threshold
        )
        if endpoint_conj.is_conjunction:
            return _unknown(
                question,
                "relation",
                "a relationship-path endpoint cannot be a conjunction of entities",
            )
    a_cand = entity_linker.best(spans[0])
    b_cand = entity_linker.best(spans[1])
    if a_cand is None or b_cand is None:
        return _unknown(question, "relation", "could not link the entities")
    if not _accept(a_cand, link_threshold, embedding_threshold) or not _accept(
        b_cand, link_threshold, embedding_threshold
    ):
        return _unknown(question, "relation", "could not confidently link both ends")

    path = kg.shortest_path(a_cand.symbol, b_cand.symbol)
    if path is None:
        return Answer(
            question=question,
            answer=(
                f"{a_cand.symbol} and {b_cand.symbol} are not connected "
                "in the graph."
            ),
            question_type="relation",
            entities=[a_cand.symbol, b_cand.symbol],
            path=[],
            confidence=min(a_cand.score, b_cand.score) * 0.5,
        )

    if not path:  # a == b
        text = f"{a_cand.symbol} and {b_cand.symbol} are the same entity."
    else:
        prose = _render_relation_prose(a_cand.symbol, path)
        hops = f"{len(path)} step" if len(path) == 1 else f"{len(path)} steps"
        text = (
            f"{a_cand.symbol} connects to {b_cand.symbol} in {hops}: {prose}"
        )
    return Answer(
        question=question,
        answer=text,
        question_type="relation",
        entities=[a_cand.symbol, b_cand.symbol],
        path=path,
        confidence=min(a_cand.score, b_cand.score),
    )


def _answer_describe(
    kg: KnowledgeGraph,
    question: str,
    entity_linker: EntityLinker,
    link_threshold: float,
    embedding_threshold: float,
) -> Answer:
    """Answer 'tell me about X' by listing the entity's neighbor facts."""
    span = _describe_entity(question)
    if span is None:
        return _unknown(question, "describe", "could not find an entity")
    cand = entity_linker.best(span)
    if cand is None or not _accept(cand, link_threshold, embedding_threshold):
        return _unknown(question, "describe", f"could not link {span!r}")

    facts = _describe_path(kg, cand.symbol)
    # ``borders`` is symmetric and stored both ways, so an incoming borders edge
    # restates an outgoing one -- drop the incoming duplicates to avoid "it
    # borders France; France borders it".
    facts = [
        t
        for t in facts
        if not (t.relation == "borders" and t.obj == cand.symbol)
    ]
    if not facts:
        return Answer(
            question=question,
            answer=f"I have no facts about {cand.symbol}.",
            question_type="describe",
            entities=[cand.symbol],
            path=[],
            confidence=cand.score * 0.5,
        )
    # Render outgoing facts (subject == entity) as clauses about the entity;
    # state incoming facts from the other side. Keeps the summary readable.
    clauses = [_render_triple_clause(t, cand.symbol) for t in facts]
    summary = "; ".join(clauses)
    plural = "fact" if len(facts) == 1 else "facts"
    text = f"{cand.symbol} -- {len(facts)} {plural}: {summary}."
    return Answer(
        question=question,
        answer=text,
        question_type="describe",
        entities=[cand.symbol],
        path=facts,
        confidence=cand.score,
    )


# Runs of capitalized words (proper-noun spans) like "United States" or
# "Albert Einstein", or single capitalized tokens like "Einstein"/"Japan".
_PROPER_NOUN_RE = re.compile(r"\b([A-Z][\w.]*(?:\s+[A-Z][\w.]*)*)")


def _candidate_entity_spans(question: str) -> list[str]:
    """Candidate entity spans for a factoid question, most-specific first.

    Returns several spans to link, because the entity may be nested inside the
    question ("the currency of the country *Einstein* is from"). Proper-noun
    runs come first (an exact / alias hit on one of them is the strongest
    signal), then the ``... of <tail>`` span, then the stripped residue. The
    caller links each and keeps the best-scoring entity, so a confident exact
    match beats a noisy embedding guess on a longer span.
    """
    spans: list[str] = []
    # Proper-noun runs (longest matches the regex yields, then trailing tokens).
    for m in _PROPER_NOUN_RE.finditer(question):
        run = m.group(1).strip().rstrip(".?")
        if run and run.lower() not in {"what", "which", "where", "who", "how"}:
            spans.append(run)
            # Also offer the last word alone (e.g. surname-style aliases).
            last = run.split()[-1]
            if last != run:
                spans.append(last)
    # The "... of <tail>" span.
    of_match = re.search(r"\bof\s+(?:the\s+)?(.+?)\s*\??$", question, flags=re.I)
    if of_match:
        spans.append(of_match.group(1).strip())
    # Stripped residue as a last resort.
    spans.append(_strip_question_words(question))
    # De-duplicate, preserve order.
    seen: set[str] = set()
    unique: list[str] = []
    for s in spans:
        key = s.casefold()
        if s and key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


def _best_entity(
    entity_linker: EntityLinker,
    spans: list[str],
    link_threshold: float,
    embedding_threshold: float,
) -> Candidate | None:
    """Link every candidate span and return the highest-scoring accepted entity.

    An exact / alias hit (score ``>= 0.95``) short-circuits immediately, since
    no embedding guess on another span should override it. Otherwise the best
    candidate that clears its method-specific acceptance bar is kept.
    """
    best: Candidate | None = None
    for span in spans:
        cand = entity_linker.best(span)
        if cand is None:
            continue
        if cand.method in {"exact", "alias"} and cand.score >= 0.95:
            return cand
        if _accept(cand, link_threshold, embedding_threshold) and (
            best is None or cand.score > best.score
        ):
            best = cand
    return best


# A CASE-INSENSITIVE run of connector-joined candidate entity MENTIONS, e.g.
# "France and Japan", "france, Germany and italy", "Paris & Geneva". Each
# mention is 1-3 words (letters/digits/dots), of ANY capitalization, so a
# lowercase conjunct ("france") can never slip the gate and give a silent
# partial answer. Connectors are "and" / "," / "&". The captured run is then
# split and EACH mention is validated by the (casefolding) entity linker --
# resolution, not capitalization, is the real gate, so over-capture only yields
# IDK (never a partial).
_MENTION = r"[A-Za-z][\w.]*(?:\s+[A-Za-z][\w.]*){0,2}"
_CONNECTOR = r"(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*)"
_CONJOINED_RUNS_RE = re.compile(
    rf"\b({_MENTION})(?:{_CONNECTOR}{_MENTION})+\b", re.I
)
_RUN_SPLIT_RE = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*", re.I)


@dataclass(frozen=True)
class _ConjunctionParse:
    """Result of looking for a multi-subject conjunction in a question.

    ``is_conjunction`` is True when the question contains two or more
    connector-joined mentions that resolve to >= 2 *distinct* entities (any
    capitalization). ``subjects`` are those distinct entities. ``all_resolved``
    is False when a conjoined mention failed to link -- the caller then returns
    IDK rather than silently answering only the resolved ones.
    """

    is_conjunction: bool
    subjects: list[str]
    all_resolved: bool


# Words that are never entity mentions on their own; dropped from the split so a
# stray connector/article fragment is not counted as an unresolved conjunct.
_NON_MENTION_WORDS = frozenset({"and", "the", "a", "an", "of"})


def _conjoined_subjects(
    question: str,
    entity_linker: EntityLinker,
    link_threshold: float,
    embedding_threshold: float,
) -> _ConjunctionParse:
    """Frame-independent, CASE-INSENSITIVE multi-subject conjunction parse.

    Finds a maximal run of connector-joined ("and"/","/"&") candidate mentions
    of any capitalization anywhere in the question, splits it, and links each
    mention through the casefolding entity linker. It is treated as a
    conjunction only when >= 2 mentions resolve to *distinct* entities (so an
    ordinary "X and the Y" prose phrase with one entity is not mis-parsed).
    Distinguishes "no conjunction" (single-subject path runs) from "conjunction
    present but a mention didn't resolve" (caller returns IDK, never a partial).
    """
    m = _CONJOINED_RUNS_RE.search(question)
    if m is None:
        return _ConjunctionParse(False, [], True)
    matched = m.group(0).strip()
    # Guard: a single entity that itself contains a comma ("Washington, D.C.")
    # must not be mis-split. Only a WHOLE-STRING exact match counts as single --
    # an alias token-run matching one conjunct ("Einstein" inside "France and
    # Einstein") must NOT suppress the split.
    whole = entity_linker.best(matched)
    if whole is not None and whole.method == "exact":
        return _ConjunctionParse(False, [], True)
    mentions = [
        p.strip()
        for p in _RUN_SPLIT_RE.split(matched)
        if p.strip() and p.strip().lower() not in _NON_MENTION_WORDS
    ]
    if len(mentions) < 2:
        return _ConjunctionParse(False, [], True)
    symbols: list[str] = []
    resolved = 0
    for mention in mentions:
        cand = _best_entity(
            entity_linker, [mention], link_threshold, embedding_threshold
        )
        if cand is None:
            continue
        resolved += 1
        if cand.symbol not in symbols:
            symbols.append(cand.symbol)
    # It is a CONJUNCTION ATTEMPT when the list structure (>= 2 connector-joined
    # mentions) carries at least one real entity. We must NOT downgrade "France
    # and atlantis" (one bad conjunct) to "not a conjunction" -- that would let
    # the single-subject path answer France alone. So:
    #   - >= 1 mention resolves  -> it IS a conjunction; all_resolved tells the
    #     caller whether to answer all subjects or refuse (IDK, never partial).
    #   - 0 mentions resolve     -> ordinary prose "and", not a conjunction.
    if resolved == 0:
        return _ConjunctionParse(False, [], True)
    all_resolved = resolved == len(mentions) and len(symbols) == len(mentions)
    return _ConjunctionParse(True, symbols, all_resolved)


def _entity_type(kg: KnowledgeGraph, entity: str) -> str:
    """Infer a coarse type for ``entity`` from its outgoing relations.

    The bundled graph keys node types by which relations they emit. This is used
    to gate two-hop chains so, e.g., a *person* is never treated as a place that
    sits in a continent.

    Returns one of ``"person"``, ``"city"``, ``"country"``, ``"organization"``,
    or ``"other"``.
    """
    out_relations = kg.outgoing_relations(entity)
    if "nationality" in out_relations:
        return "person"
    if "city_in_country" in out_relations:
        return "city"
    if "country_in_continent" in out_relations:
        return "country"
    if "headquartered_in" in out_relations:
        return "organization"
    return "other"


# A whitelisted two-hop chain. ``hop1``/``hop2`` are the relation symbols to
# follow; ``source_type`` is the entity type the source must be; and
# ``needs_country_ref`` requires the question to explicitly reference the
# intermediate place ("the country X is from", "where X is") -- which is what
# distinguishes a genuine chain question from a bare type-error like
# "which continent is Einstein in?".
@dataclass(frozen=True)
class _ChainRule:
    source_type: str
    hop1: str
    hop2: str
    needs_country_ref: bool


# Maps the *answer relation* (what the question asks for) to the allowed chains
# that produce it. Only these chains may ever fire; anything else -> IDK.
_CHAIN_WHITELIST: dict[str, list[_ChainRule]] = {
    "currency": [
        # "the currency of the country X is from"  (person -> country -> currency)
        _ChainRule("person", "nationality", "currency", needs_country_ref=True),
        # "the currency where city X is"           (city  -> country -> currency)
        _ChainRule("city", "city_in_country", "currency", needs_country_ref=False),
    ],
    "country_in_continent": [
        # "which continent is the country X is from in"
        _ChainRule(
            "person", "nationality", "country_in_continent", needs_country_ref=True
        ),
        # "which continent is city X in"           (city -> country -> continent)
        _ChainRule(
            "city", "city_in_country", "country_in_continent", needs_country_ref=False
        ),
    ],
}

# CLOSED WHITELIST of explicit ORIGIN-ONLY phrasings that license a person ->
# nationality chain. A bare preposition ("famous in", "worked in", "based in")
# must NOT qualify -- a person can be famous-in / work-in many places, and that
# is not their nationality. Each pattern requires an unambiguous origin sense.
# (The person's name sits in the ``.*?`` between the structural words.)
_ORIGIN_PHRASE_RES: tuple[re.Pattern[str], ...] = (
    # "the country/nation <person> is/are from" / "comes/come from" (the is/are
    # and singular/plural alternations also license the plural conjunction frame
    # "the countries X and Y are from")
    re.compile(r"\b(?:countr(?:y|ies)|nations?)\b.*?\b(?:is|are) from\b", re.I),
    re.compile(r"\b(?:countr(?:y|ies)|nations?)\b.*?\b(?:comes?|come) from\b", re.I),
    # "where <person> is/are from" / "where <person> comes/come from"
    re.compile(r"\bwhere\b.*?\b(?:is|are) from\b", re.I),
    re.compile(r"\bwhere\b.*?\b(?:comes?|come) from\b", re.I),
    # "<person>'s nationality" / "the nationality of <person>"
    re.compile(r"\bnationality\b", re.I),
    # "<person> is a citizen of" / "the country <person> is a citizen of"
    re.compile(r"\bcitizen of\b", re.I),
    # "<person> was born in" / "the country <person> was born in" (birth=origin)
    re.compile(r"\bborn in\b", re.I),
)


def _question_references_country(question: str) -> bool:
    """True only for a whitelisted, explicit *origin* phrasing.

    Deny-by-default: anything not matching one of the closed origin patterns
    above (in particular a bare "famous in"/"worked in"/"based in"/"is in")
    does NOT license chaining through a person's nationality.
    """
    return any(p.search(question) for p in _ORIGIN_PHRASE_RES)


# A NARROWER set than the origin patterns: phrasings where the answer SUBJECT is
# a *derived country* ("the country/nation/place <X> is/are from", "where <X>
# is/are from"). These mean "answer about the country X is from", so a direct
# fact about X must NOT be returned. Bare "nationality of X" / "X is a citizen
# of" / "X was born in" are DIRECT facts and are NOT included. The "is/are"
# alternation also catches the plural conjunction frame ("the country France and
# Germany ARE from"), which must funnel through the same embedded-origin gate.
_EMBEDDED_COUNTRY_SUBJECT_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:countr(?:y|ies)|nations?|places?)\b.*?\b(?:is|are) from\b", re.I),
    re.compile(
        r"\b(?:countr(?:y|ies)|nations?|places?)\b.*?\b(?:comes?|come) from\b", re.I
    ),
    re.compile(r"\bwhere\b.*?\b(?:is|are) from\b", re.I),
    re.compile(r"\bwhere\b.*?\b(?:comes?|come) from\b", re.I),
)


def _has_embedded_country_subject(question: str) -> bool:
    """True when the answer subject is a country DERIVED from a person's origin.

    Distinct from :func:`_question_references_country`: this matches only the
    "of the country <person> is from" constructions, NOT a direct "nationality
    of <person>" query. Used to block answering a direct person fact for an
    embedded-origin question.
    """
    return any(p.search(question) for p in _EMBEDDED_COUNTRY_SUBJECT_RES)


# The node TYPE that each relation's object is. Used to type-gate every answer
# (direct factoid AND chain) against the answer-head the question asks for, so a
# "which CITY is the currency of Japan?" can never be answered with a currency.
_RELATION_TARGET_TYPE: dict[str, str] = {
    "capital": "city",
    "currency": "currency",
    "country_in_continent": "continent",
    "city_in_country": "country",
    "borders": "country",
    "member_of": "organization",
    "field": "field",
    "known_for": "contribution",
    "headquartered_in": "city",
    "nationality": "country",
    "primary_language": "language",
}


# Head NOUN (already lower-cased, singular OR plural) -> canonical head type.
# Singular and plural are ONE code path: the noun is normalized via this table,
# so "country"/"countries", "city"/"cities", "currency"/"currencies", etc. all
# map to the same gated head type. Add a noun here to gate a new head word.
_HEAD_NOUN_TO_TYPE: dict[str, str] = {
    "country": "country",
    "countries": "country",
    "city": "city",
    "cities": "city",
    "continent": "continent",
    "continents": "continent",
    "language": "language",
    "languages": "language",
    "field": "field",
    "fields": "field",
    "organization": "organization",
    "organizations": "organization",
    "organisation": "organization",
    "organisations": "organization",
    "org": "organization",
    "orgs": "organization",
    "currency": "currency",
    "currencies": "currency",
    "contribution": "contribution",
    "contributions": "contribution",
}

# Head-noun parser. Captures the NOUN-PHRASE span that follows which/what (after
# an optional copula + article), up to the relation/preposition/clause boundary,
# then scans EVERY token in that span for a gated head noun, because an adjective
# can precede it ("which EUROPEAN country ..."). A noun that is not in the table
# gives None, and the type gate is skipped. Scanning the whole NP means "which
# European country", "which major organization", "which capital city", "what is
# the large continent of" all resolve to their head (country / organization /
# city / continent).
_WHICH_WHAT_NP_RE = re.compile(
    r"\b(?:which|what)\s+(?:(?:is|are|was|were|do|does)\s+)?(?:the\s+|a\s+|an\s+)?"
    r"((?:[a-z]+\s+){0,4}[a-z]+)\b",
    re.I,
)
# "in/of/... which|what <NP>" -- the noun phrase after a preposition + which/what.
_PREP_WHICH_NP_RE = re.compile(
    r"\b(?:in|of|to|from|on|at)\s+(?:which|what)\s+(?:the\s+)?"
    r"((?:[a-z]+\s+){0,4}[a-z]+)\b",
    re.I,
)
# Tokens that END the head noun phrase -- once we hit a relation/clause boundary
# word, the head NP is over (so we don't scan into the rest of the question and
# pick up a relation-cue noun by accident).
_NP_BOUNDARY_WORDS = frozenset(
    {
        "is", "are", "was", "were", "do", "does", "of", "in", "for", "to",
        "from", "on", "at", "that", "which", "borders", "border", "located",
        "headquartered", "spoken", "member", "members",
    }
)
# Person-head interrogatives: who / whom / whose.
_WHO_HEAD_RE = re.compile(r"\b(?:who|whom|whose)\b", re.I)
# Locative interrogative -- only as the LEADING word ("Where is X..."), never
# embedded ("the currency of WHERE Einstein is from" must not parse "where" as
# the answer head; that is an origin-chain phrasing, not a location question).
_WHERE_HEAD_RE = re.compile(r"^\s*where\b", re.I)

# Which relation target types each asked head is compatible with. "where" is a
# locative wildcard over places; "who/whom/whose" expects a person OR an
# organization (e.g. "who is France a member of?" -> an organization).
_HEAD_COMPATIBLE_TARGETS: dict[str, frozenset[str]] = {
    "country": frozenset({"country"}),
    "city": frozenset({"city"}),
    "continent": frozenset({"continent"}),
    "language": frozenset({"language"}),
    "field": frozenset({"field"}),
    "organization": frozenset({"organization"}),
    "currency": frozenset({"currency"}),
    "contribution": frozenset({"contribution"}),
    "where": frozenset({"city", "country", "continent"}),
    "who": frozenset({"person", "organization"}),
}


def _head_type_in_np(np_span: str) -> str | None:
    """Return the gated head type of the first recognized head noun in ``np_span``.

    Inspects EVERY token in the captured noun-phrase span (stopping at a
    relation/clause boundary word), so adjective modifiers before the head noun
    ("European country", "major organization", "capital city") never hide it.
    Returns ``None`` if no token is a gated head noun.
    """
    for token in np_span.lower().split():
        if token in _NP_BOUNDARY_WORDS:
            break  # head NP ended; don't scan into the relation/clause
        head_type = _HEAD_NOUN_TO_TYPE.get(token)
        if head_type is not None:
            return head_type
    return None


def _asked_head_type(question: str) -> str | None:
    """Return the explicit answer-head type a question asks for, or ``None``.

    Recognizes a gated head noun (singular OR plural, via
    :data:`_HEAD_NOUN_TO_TYPE`) anywhere in the noun phrase that follows
    which/what (direct, copula, or prepositional form), so adjective-modified
    heads resolve too ("which European country" -> country). Also the
    person-head "who/whom/whose" and the leading locative "where". A noun phrase
    with no gated head noun is ignored (so "what is the currency of X" yields the
    currency head, "what is the capital of X" yields None because 'capital' is
    not a head-type noun). ``None`` only for a genuinely head-less question.
    """
    # Scan every NP after which/what (and the prepositional form) left-to-right;
    # the asked head sits at the front ("what is the COUNTRY of the capital ...").
    candidates: list[tuple[int, str]] = []
    for m in _WHICH_WHAT_NP_RE.finditer(question):
        candidates.append((m.start(), m.group(1)))
    for m in _PREP_WHICH_NP_RE.finditer(question):
        candidates.append((m.start(), m.group(1)))
    for _pos, np_span in sorted(candidates):
        head_type = _head_type_in_np(np_span)
        if head_type is not None:
            return head_type
    if _WHO_HEAD_RE.search(question):
        return "who"
    if _WHERE_HEAD_RE.search(question):
        return "where"
    return None


def _head_compatible(asked_head: str | None, target_type: str) -> bool:
    """Whether an answer of ``target_type`` satisfies the asked head type.

    No explicit head -> always compatible. An explicit head is compatible only
    if the relation's target type is in its allowed set (so "which city ..." is
    incompatible with a ``currency``/``country`` answer, etc.).
    """
    if asked_head is None:
        return True
    return target_type in _HEAD_COMPATIBLE_TARGETS.get(asked_head, frozenset())


# Readable noun for an asked head type in "I don't know the <X> asked for ..."
# messages (so "where" reads as "location/place", "who" as "person/organization").
_HEAD_LABELS: dict[str, str] = {
    "where": "location/place",
    "who": "person or organization",
}


def _head_noun_label(asked_head: str) -> str:
    """Readable noun for an asked head type, for IDK prose."""
    return _HEAD_LABELS.get(asked_head, asked_head)


# Locative-containment predicate ("located in", "situated in") -- the answer
# must be a PLACE (city/country/continent). This stops a question like "which
# currency is Egypt located in?" from being answered with Egypt's currency just
# because the head noun "currency" coincided with the currency cue: the "located
# in" predicate is incompatible with a currency answer, so it returns IDK.
_LOCATIVE_PREDICATE_RE = re.compile(r"\b(?:located|situated)\b", re.I)
_PLACE_TARGET_TYPES = frozenset({"city", "country", "continent"})


def _locative_predicate_violation(question: str, target_type: str) -> bool:
    """True if the question is locative but the relation's target isn't a place."""
    return bool(
        _LOCATIVE_PREDICATE_RE.search(question)
        and target_type not in _PLACE_TARGET_TYPES
    )


# Answer kinds EXEMPT from the type gate: a pure single-entity neighborhood
# describe and a relationship-path "how related" answer -- neither has a single
# answer-relation/target to type-check (their ``path`` is a heterogeneous
# neighborhood / connecting trail). The exemption is keyed on ``question_type``
# (NOT on ``relation is None``) so a *fact*-bearing answer that merely leaves
# ``relation`` unset -- e.g. a mixed-relation locative multi-subject ("where are
# Geneva and France located?") -- is still gated.
_TYPE_GATE_EXEMPT_KINDS = frozenset({"describe", "relation"})


def _delivered_target_type(answer: Answer) -> str | None:
    """The node type the answer actually DELIVERS, for the universal type gate.

    The delivered type is that of the answer's FINAL provenance hop: an
    org -> city -> country head-correcting chain binds ``headquartered_in`` but
    its last edge is ``city_in_country``, so it delivers a *country* (not the
    city the nominal relation would). Read the last provenance edge's relation
    when a path exists, else the bound relation. ``None`` only when there is no
    path AND no bound relation.
    """
    if answer.path:
        return _RELATION_TARGET_TYPE.get(answer.path[-1].relation, "other")
    if answer.relation is not None:
        return _RELATION_TARGET_TYPE.get(answer.relation, "other")
    return None


def _finalize_answer(answer: Answer, question: str) -> Answer:
    """UNIVERSAL type-gate choke-point applied to every produced answer.

    Validates the question's asked head type, when it names a known head noun
    (and any locative predicate), against the type the answer actually DELIVERS,
    regardless of which renderer produced it -- so an entry-point path (embedded-origin,
    conjunction, chain, ...) can never bypass the head/locative compatibility
    check that protects the others. On a mismatch, the answer is replaced with IDK.

    Exempt (by EXPLICIT answer kind, not by ``relation is None``): answers that
    already say "I don't know" (confidence 0, no path); and pure single-entity
    describe / relationship-path answers (:data:`_TYPE_GATE_EXEMPT_KINDS`), which
    have no single answer-type to check.
    """
    # Already an IDK / no-fact answer -> nothing to validate.
    if answer.confidence == 0.0 and not answer.path:
        return answer
    if answer.question_type in _TYPE_GATE_EXEMPT_KINDS:
        return answer
    target_type = _delivered_target_type(answer)
    if target_type is None:
        return answer  # no deliverable type at all -> nothing to gate
    asked_head = _asked_head_type(question)
    if asked_head is not None and not _head_compatible(asked_head, target_type):
        return _unknown(
            question,
            answer.question_type,
            f"the {_head_noun_label(asked_head)} asked for does not match the "
            "answer's type",
        )
    if _locative_predicate_violation(question, target_type):
        return _unknown(
            question,
            answer.question_type,
            "a locative question needs a place answer",
        )
    return answer


# Whitelisted type-correcting chains: when the directly-linked relation's target
# type does NOT match the asked head type, follow ``(hop1, hop2)`` to reach the
# asked type. Keyed by (linked_relation, asked_head). Each lands on a node whose
# type equals the asked head, by construction of the type-explicit relations.
_HEAD_CORRECTING_CHAINS: dict[tuple[str, str], tuple[str, str]] = {
    # "which country is <org> headquartered in?" -> org -> city -> country
    ("headquartered_in", "country"): ("headquartered_in", "city_in_country"),
}


def _try_head_correcting_chain(
    kg: KnowledgeGraph, source: str, relation: str, asked_head: str
) -> tuple[list[str], str, list[Triple]] | None:
    """Chain to the asked head type when the direct relation has the wrong type.

    Returns ``(targets, intermediate, path)`` for a whitelisted (relation,
    asked_head) chain, or ``None`` -- whereupon the caller returns IDK rather
    than rendering a type-wrong direct fact.
    """
    spec = _HEAD_CORRECTING_CHAINS.get((relation, asked_head))
    if spec is None:
        return None
    hop1, hop2 = spec
    for intermediate in kg.objects(source, hop1):
        targets = kg.objects(intermediate, hop2)
        if not targets:
            continue
        path = [Triple(source, hop1, intermediate)]
        path += [Triple(intermediate, hop2, t) for t in targets]
        return targets, intermediate, path
    return None


def _try_whitelisted_chain(
    kg: KnowledgeGraph,
    question: str,
    source: str,
    source_type: str,
    answer_relation: str,
) -> tuple[list[str], str, list[Triple]] | None:
    """Attempt a whitelisted, type-gated two-hop chain.

    Returns ``(answers, intermediate, path)`` only when a whitelisted chain rule
    matches the question shape AND the source entity type, the first hop exists,
    and the second hop lands on a real node of the expected target type. Returns
    ``None`` otherwise -- the caller then answers "I don't know" rather than
    fabricating a chain through an unrelated edge.
    """
    rules = _CHAIN_WHITELIST.get(answer_relation, [])
    for rule in rules:
        if rule.source_type != source_type:
            continue
        if rule.needs_country_ref and not _question_references_country(question):
            continue
        # Hop 1: source --hop1--> intermediate(s).
        intermediates = kg.objects(source, rule.hop1)
        for intermediate in intermediates:
            # Hop 2: intermediate --hop2--> target(s). Because relations are
            # type-explicit, a non-empty result is guaranteed to be the right
            # target type (e.g. country_in_continent only yields continents).
            targets = kg.objects(intermediate, rule.hop2)
            if not targets:
                continue
            path = [Triple(source, rule.hop1, intermediate)]
            path += [Triple(intermediate, rule.hop2, t) for t in targets]
            return targets, intermediate, path
    return None


def _answer_embedded_origin(
    kg: KnowledgeGraph,
    question: str,
    entity_linker: EntityLinker,
    relation_linker: RelationLinker,
    link_threshold: float,
    embedding_threshold: float,
) -> Answer:
    """Answer an embedded-origin frame: "the <rel> of the country <X..> is/are from".

    The answer subject is the DERIVED country of each named entity, so a direct
    fact about the named entity must NOT be returned. Only the whitelisted
    person -> country chain may answer:

    - every named conjunct must be a PERSON (a "country X is from" wrapper is
      meaningless for a country / city / org -> IDK);
    - each person's whitelisted chain (nationality -> <answer relation>) must
      resolve -> answer all, joined; otherwise IDK.

    This runs as an entry-point invariant *before* the conjunction gate, so a
    country-named conjunct can never strip the wrapper and leak a direct fact.
    """
    rel_cand = relation_linker.best(question)
    if rel_cand is None or rel_cand.score <= 0.0:
        return _unknown(
            question, "multi_hop", "could not link a relation for the origin frame"
        )
    relation = rel_cand.symbol

    # HEAD-TYPE / LOCATIVE GATE (same checks the other renderers apply, mirrored
    # here so a mismatched typed head -- "which CITY is the currency of ..." --
    # is refused before the chain runs). The universal _finalize_answer
    # choke-point also catches this, but checking here gives a precise message.
    asked_head = _asked_head_type(question)
    target_type = _RELATION_TARGET_TYPE.get(relation, "other")
    if asked_head is not None and not _head_compatible(asked_head, target_type):
        return _unknown(
            question,
            "multi_hop",
            f"the {_head_noun_label(asked_head)} asked for does not match a "
            f"{relation.replace('_', ' ')} fact",
        )
    if _locative_predicate_violation(question, target_type):
        return _unknown(
            question, "multi_hop", "a locative question needs a place answer"
        )

    # Collect the named entities in the frame: a conjunction of them, or a single.
    conj = _conjoined_subjects(
        question, entity_linker, link_threshold, embedding_threshold
    )
    if conj.is_conjunction:
        if not conj.all_resolved or len(conj.subjects) < 2:
            return _unknown(
                question,
                "multi_hop",
                "could not resolve every entity in the origin conjunction",
            )
        subjects = conj.subjects
    else:
        spans = _candidate_entity_spans(question)
        ent = _best_entity(entity_linker, spans, link_threshold, embedding_threshold)
        if ent is None:
            return _unknown(
                question, "multi_hop", "could not link an entity in the origin frame"
            )
        subjects = [ent.symbol]

    # Every subject must be a PERSON; otherwise the origin wrapper is meaningless.
    if any(_entity_type(kg, s) != "person" for s in subjects):
        return _unknown(
            question,
            "multi_hop",
            "the 'country X is from' frame requires a person, not a country/place",
        )

    # Run the whitelisted person -> country -> <relation> chain per person.
    clauses: list[str] = []
    path: list[Triple] = []
    for person in subjects:
        chain = _try_whitelisted_chain(
            kg, question, person, "person", relation
        )
        if chain is None:
            return _unknown(
                question,
                "multi_hop",
                f"no whitelisted origin chain for {person}",
            )
        answers, intermediate, hop_path = chain
        clause = _render_multi_hop(relation, person, intermediate, answers).rstrip(".")
        if clauses:
            first = clause.split(" ", 1)[0]
            if first in {"Via", "The", "A", "An"}:
                clause = clause[0].lower() + clause[1:]
        clauses.append(clause)
        path += hop_path
    return Answer(
        question=question,
        answer=_period("; ".join(clauses)),
        question_type="multi_hop",
        entities=subjects,
        relation=relation,
        path=path,
        confidence=rel_cand.score * 0.8,
    )


def _answer_conjunction(
    kg: KnowledgeGraph,
    question: str,
    conj: _ConjunctionParse,
    entity_linker: EntityLinker,
    relation_linker: RelationLinker,
) -> Answer:
    """Single pre-dispatch answerer for a top-level entity conjunction.

    Guarantees no renderer ever sees an unguarded conjunction:

    - any conjunct unresolved (or < 2 distinct subjects) -> IDK (never partial);
    - a single linked relation -> answer EVERY subject through the type gate;
    - no relation but a bare-locative ("where are A and B located?") -> answer
      each subject's typed containment edge, or IDK;
    - anything else (ambiguous multi-relation, unsupported) -> IDK.

    (Relationship-path queries are routed to :func:`_answer_relation` *before*
    this gate; that renderer refuses a conjoined endpoint itself.)
    """
    if not conj.all_resolved or len(conj.subjects) < 2:
        return _unknown(
            question, "factoid", "could not resolve every entity in the conjunction"
        )

    subjects = conj.subjects
    rel_cand = relation_linker.best(question)
    if rel_cand is not None and rel_cand.score > 0.0:
        relation = rel_cand.symbol
        asked_head = _asked_head_type(question)
        target_type = _RELATION_TARGET_TYPE.get(relation, "other")
        return _answer_multi_subject(
            kg, question, subjects, relation, asked_head, target_type, rel_cand
        )

    # No single relation linked. A bare-locative "where are A and B located?"
    # answers each subject's typed containment edge; anything else -> IDK.
    if _BARE_LOCATIVE_RE.search(question):
        return _answer_multi_subject_locative(kg, question, subjects)

    return _unknown(
        question, "factoid", "could not link a single relation for the conjunction"
    )


def _answer_multi_subject_locative(
    kg: KnowledgeGraph, question: str, subjects: list[str]
) -> Answer:
    """Answer "where are A and B located?" for every subject, or IDK.

    Each subject answers its typed containment edge (city -> country, country ->
    continent). If any subject has no containment edge, refuse the whole answer.
    """
    clauses: list[str] = []
    path: list[Triple] = []
    used_relations: set[str] = set()
    for subject in subjects:
        rendered: str | None = None
        for relation in ("city_in_country", "country_in_continent"):
            objects = kg.objects(subject, relation)
            if objects:
                clause = _render_factoid(relation, subject, objects).rstrip(".")
                if clauses:
                    first = clause.split(" ", 1)[0]
                    if first in {"The", "A", "An"}:
                        clause = clause[0].lower() + clause[1:]
                rendered = clause
                path += [Triple(subject, relation, o) for o in objects]
                used_relations.add(relation)
                break
        if rendered is None:
            return _unknown(
                question, "factoid", f"no containment fact for {subject}"
            )
        clauses.append(rendered)
    # Honest metadata: report the single relation when all subjects used the same
    # containment edge, else None (subjects mixed city_in_country with
    # country_in_continent). The provenance path always lists the true edges.
    answer_relation = next(iter(used_relations)) if len(used_relations) == 1 else None
    return Answer(
        question=question,
        answer=_period("; ".join(clauses)),
        question_type="factoid",
        entities=subjects,
        relation=answer_relation,
        path=path,
        confidence=1.0,
    )


def _answer_multi_subject(
    kg: KnowledgeGraph,
    question: str,
    subjects: list[str],
    relation: str,
    asked_head: str | None,
    target_type: str,
    rel_cand: Candidate,
) -> Answer:
    """Answer "the <relation> of A and B" for every subject, or IDK.

    Funnels through the SAME head-type gate as the single-subject path, then
    does a 1-hop lookup per subject. If any subject lacks the fact (or the head
    type is incompatible), returns IDK rather than a partial / type-wrong answer.
    """
    if asked_head is not None and not _head_compatible(asked_head, target_type):
        return _unknown(
            question,
            "factoid",
            f"the {_head_noun_label(asked_head)} asked for does not match a "
            f"{relation.replace('_', ' ')} fact",
        )
    if _locative_predicate_violation(question, target_type):
        return _unknown(
            question, "factoid", "a locative question needs a place answer"
        )

    clauses: list[str] = []
    path: list[Triple] = []
    for subject in subjects:
        objects = kg.objects(subject, relation)
        if not objects:
            # One subject lacks the fact -> refuse the whole multi-subject answer.
            return Answer(
                question=question,
                answer=_period(
                    f"I don't know the {_relation_noun(relation)} of {subject} "
                    "-- the graph has no such fact"
                ),
                question_type="factoid",
                entities=subjects,
                relation=relation,
                path=[],
                confidence=0.0,
            )
        clause = _render_factoid(relation, subject, objects).rstrip(".")
        # Lower-case the leading article on continuation clauses so the joined
        # sentence reads naturally ("...; the currency of Japan is ...").
        if clauses:
            first_word = clause.split(" ", 1)[0]
            if first_word in {"The", "A", "An"}:
                clause = clause[0].lower() + clause[1:]
        clauses.append(clause)
        path += [Triple(subject, relation, o) for o in objects]
    return Answer(
        question=question,
        answer=_period("; ".join(clauses)),
        question_type="factoid",
        entities=subjects,
        relation=relation,
        path=path,
        confidence=rel_cand.score,
    )


# "Where is <X> located?" / "Where is <X>?" with a containment ("located")
# sense -- a bare locative containment question carrying no explicit head noun.
_BARE_LOCATIVE_RE = re.compile(r"^\s*where\b.*\blocated\b", re.I)


def _answer_bare_locative(
    kg: KnowledgeGraph,
    question: str,
    entity_linker: EntityLinker,
    link_threshold: float,
    embedding_threshold: float,
) -> Answer | None:
    """Answer "Where is <X> located?" by the entity's typed containment edge.

    A city answers its ``city_in_country`` (its country); a country answers its
    ``country_in_continent`` (its continent). Returns ``None`` (caller falls
    through to its own IDK) when the pattern doesn't apply or the entity has no
    containment edge -- never fabricates.
    """
    if not _BARE_LOCATIVE_RE.search(question):
        return None
    spans = _candidate_entity_spans(question)
    ent_cand = _best_entity(entity_linker, spans, link_threshold, embedding_threshold)
    if ent_cand is None:
        return None
    # Type-explicit: a city has city_in_country; a country has
    # country_in_continent. Answer whichever the entity actually has.
    for relation in ("city_in_country", "country_in_continent"):
        objects = kg.objects(ent_cand.symbol, relation)
        if objects:
            return Answer(
                question=question,
                answer=_render_factoid(relation, ent_cand.symbol, objects),
                question_type="factoid",
                entities=[ent_cand.symbol],
                relation=relation,
                path=[Triple(ent_cand.symbol, relation, o) for o in objects],
                confidence=ent_cand.score,
            )
    return None


def _answer_factoid(
    kg: KnowledgeGraph,
    question: str,
    entity_linker: EntityLinker,
    relation_linker: RelationLinker,
    link_threshold: float,
    embedding_threshold: float,
) -> Answer:
    """Answer a 1-hop factoid, or a *whitelisted, type-gated* 2-hop chain.

    The 2-hop step is NOT a generic "expand any outgoing edge" fallback (that
    fabricates type-wrong answers like "the currency of Albert Einstein is
    Euro"). It only fires for an explicit chain shape on an allowlisted,
    type-checked relation pair; everything else returns "I don't know".
    """
    rel_cand = relation_linker.best(question)
    if rel_cand is None or rel_cand.score <= 0.0:
        # BARE LOCATIVE CONTAINMENT: "Where is <X> located?" has no relation cue
        # but is a well-formed containment question. Resolve by entity TYPE --
        # a city answers its city_in_country, a country its country_in_continent
        # (both type-explicit, so this is safe). Anything else -> IDK.
        locative = _answer_bare_locative(
            kg, question, entity_linker, link_threshold, embedding_threshold
        )
        if locative is not None:
            return locative
        return _unknown(question, "factoid", "could not link a relation")

    relation = rel_cand.symbol
    asked_head = _asked_head_type(question)
    target_type = _RELATION_TARGET_TYPE.get(relation, "other")

    # MULTI-SUBJECT GATE: "the <relation> of A and B" must answer EVERY subject
    # (or IDK), never silently drop a conjunct. Handled before single-entity
    # linking, funnelling through the same head-type gate.
    conj = _conjoined_subjects(
        question, entity_linker, link_threshold, embedding_threshold
    )
    if conj.is_conjunction:
        if not conj.all_resolved or len(conj.subjects) < 2:
            # A conjunct didn't resolve -> refuse rather than answer a subset.
            return _unknown(
                question,
                "factoid",
                "could not resolve every entity in the conjunction",
            )
        return _answer_multi_subject(
            kg, question, conj.subjects, relation, asked_head, target_type, rel_cand
        )

    spans = _candidate_entity_spans(question)
    ent_cand = _best_entity(entity_linker, spans, link_threshold, embedding_threshold)
    if ent_cand is None:
        return _unknown(
            question, "factoid", f"could not link an entity in {spans[0]!r}"
        )

    source_type = _entity_type(kg, ent_cand.symbol)

    # ANSWER-HEAD TYPE GATE (shared, applied before any rendering). If the
    # question pins a head type incompatible with the linked relation's target
    # type, the direct fact is type-wrong: try a whitelisted type-correcting
    # chain to the asked type, else IDK -- never render the mismatched fact.
    head_mismatch = asked_head is not None and not _head_compatible(
        asked_head, target_type
    )
    if head_mismatch and asked_head is not None:
        head_chain = _try_head_correcting_chain(
            kg, ent_cand.symbol, relation, asked_head
        )
        if head_chain is not None:
            targets, intermediate, path = head_chain
            return Answer(
                question=question,
                answer=_render_hop_to_country(
                    ent_cand.symbol, relation, intermediate, targets
                ),
                question_type="multi_hop",
                entities=[ent_cand.symbol],
                relation=relation,
                path=path,
                confidence=ent_cand.score * rel_cand.score * 0.8,
            )
        return Answer(
            question=question,
            answer=_period(
                f"I don't know the {_head_noun_label(asked_head)} asked for "
                f"about {ent_cand.symbol} -- the graph has no such fact"
            ),
            question_type="factoid",
            entities=[ent_cand.symbol],
            relation=relation,
            path=[],
            confidence=0.0,
        )

    # LOCATIVE-PREDICATE GATE: a "located in / situated in" predicate demands a
    # place answer, so a relation whose target is not a place (e.g. currency,
    # because the head noun "currency" coincided with the cue) is type-wrong.
    if _locative_predicate_violation(question, target_type):
        return Answer(
            question=question,
            answer=_period(
                f"I don't know where {ent_cand.symbol} is located in the sense "
                "asked -- the graph has no such fact"
            ),
            question_type="factoid",
            entities=[ent_cand.symbol],
            relation=relation,
            path=[],
            confidence=0.0,
        )

    # EMBEDDED-ORIGIN GATE: for "the <relation> of the country <person> is from"
    # the answer subject is the DERIVED COUNTRY, not the person. A direct person
    # fact must NOT be returned; only a whitelisted person->country->relation
    # chain may answer, else IDK.
    embedded_origin = (
        source_type == "person" and _has_embedded_country_subject(question)
    )
    if embedded_origin:
        chain = _try_whitelisted_chain(
            kg, question, ent_cand.symbol, source_type, relation
        )
        if chain is not None:
            answers, intermediate, path = chain
            return Answer(
                question=question,
                answer=_render_multi_hop(
                    relation, ent_cand.symbol, intermediate, answers
                ),
                question_type="multi_hop",
                entities=[ent_cand.symbol],
                relation=relation,
                path=path,
                confidence=ent_cand.score * rel_cand.score * 0.8,
            )
        return Answer(
            question=question,
            answer=_period(
                f"I don't know the {_relation_noun(relation)} of the country "
                f"{ent_cand.symbol} is from -- the graph has no such fact"
            ),
            question_type="multi_hop",
            entities=[ent_cand.symbol],
            relation=relation,
            path=[],
            confidence=0.0,
        )

    # 1-hop direct lookup.
    direct = kg.objects(ent_cand.symbol, relation)
    if direct:
        triples = [Triple(ent_cand.symbol, relation, o) for o in direct]
        return Answer(
            question=question,
            answer=_render_factoid(relation, ent_cand.symbol, direct),
            question_type="factoid",
            entities=[ent_cand.symbol],
            relation=relation,
            path=triples,
            confidence=ent_cand.score * rel_cand.score,
        )

    # 2-hop: only a whitelisted, type-gated chain may fire.
    chain = _try_whitelisted_chain(
        kg, question, ent_cand.symbol, source_type, relation
    )
    if chain is not None:
        answers, intermediate, path = chain
        return Answer(
            question=question,
            answer=_render_multi_hop(
                relation, ent_cand.symbol, intermediate, answers
            ),
            question_type="multi_hop",
            entities=[ent_cand.symbol],
            relation=relation,
            path=path,
            confidence=ent_cand.score * rel_cand.score * 0.8,
        )

    return Answer(
        question=question,
        answer=_period(
            f"I don't know the {_relation_noun(relation)} of "
            f"{ent_cand.symbol} -- no such fact in the graph"
        ),
        question_type="factoid",
        entities=[ent_cand.symbol],
        relation=relation,
        path=[],
        confidence=0.0,
    )
