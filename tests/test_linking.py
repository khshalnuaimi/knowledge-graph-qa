"""Tests for entity and relation linking."""

from __future__ import annotations

from kg_qa.embeddings import HashingEmbedder
from kg_qa.linking import EntityLinker, RelationLinker


def _embedder() -> HashingEmbedder:
    """Deterministic offline embedder for reproducible tests."""
    return HashingEmbedder(dim=256, seed=0)


ENTITIES = [
    "France",
    "Germany",
    "United States",
    "United Kingdom",
    "Albert Einstein",
    "Marie Curie",
]
ALIASES = {
    "USA": "United States",
    "UK": "United Kingdom",
    "Einstein": "Albert Einstein",
}


# --- entity linking ---------------------------------------------------------


def test_exact_match():
    linker = EntityLinker(ENTITIES, _embedder(), aliases=ALIASES)
    cand = linker.best("France")
    assert cand is not None
    assert cand.symbol == "France"
    assert cand.method == "exact"
    assert cand.score == 1.0


def test_exact_match_is_case_insensitive():
    linker = EntityLinker(ENTITIES, _embedder(), aliases=ALIASES)
    cand = linker.best("france")
    assert cand is not None
    assert cand.symbol == "France"


def test_alias_match():
    linker = EntityLinker(ENTITIES, _embedder(), aliases=ALIASES)
    cand = linker.best("USA")
    assert cand is not None
    assert cand.symbol == "United States"
    assert cand.method == "alias"
    assert cand.score == 1.0


def test_alias_match_for_person():
    linker = EntityLinker(ENTITIES, _embedder(), aliases=ALIASES)
    cand = linker.best("Einstein")
    assert cand is not None
    assert cand.symbol == "Albert Einstein"
    assert cand.method == "alias"


def test_token_overlap_partial_span():
    linker = EntityLinker(ENTITIES, _embedder(), aliases=ALIASES)
    # "Albert" overlaps "Albert Einstein" tokens.
    cand = linker.best("Albert")
    assert cand is not None
    assert cand.symbol == "Albert Einstein"
    assert cand.method in {"overlap", "embedding"}


def test_full_name_overlap_is_decisive():
    linker = EntityLinker(ENTITIES, _embedder(), aliases=ALIASES)
    # All tokens match exactly via overlap path (Jaccard 1.0).
    cand = linker.best("united states")
    assert cand is not None
    assert cand.symbol == "United States"


def test_embedding_only_reranks_lexical_candidates():
    linker = EntityLinker(ENTITIES, _embedder(), aliases=ALIASES)
    # "Marie" overlaps "Marie Curie"; embeddings may re-rank but must not
    # introduce an overlap-free entity, and scores stay in [0, 1].
    ranked = linker.link("Marie", top_k=3)
    assert ranked
    assert all(0.0 <= c.score <= 1.0 for c in ranked)
    assert all(c.symbol == "Marie Curie" for c in ranked)


# --- adversarial: unlinkable spans must NOT link (blockers 1 & 2) -----------


def test_no_lexical_signal_returns_empty():
    linker = EntityLinker(ENTITIES, _embedder(), aliases=ALIASES)
    # No exact/alias/token overlap with any entity -> no candidate at all,
    # rather than an embedding-invented guess.
    for span in ["Gotham", "Atlantis", "xyzzy", "Wakanda"]:
        assert linker.link(span) == [], span
        assert linker.best(span) is None, span


def test_alias_does_not_fire_inside_unrelated_words():
    # "Duke" must NOT match alias "UK"; "unknown" must NOT match alias "UN"
    # (substring matching would fabricate these). They share no whole token
    # with any entity either, so they link to nothing.
    linker = EntityLinker(
        ["United Kingdom", "United Nations"],
        _embedder(),
        aliases={"UK": "United Kingdom", "UN": "United Nations"},
    )
    assert linker.best("Duke") is None
    assert linker.best("unknown") is None
    assert linker.best("Dunkirk") is None


def test_alias_token_run_matches_on_boundary():
    # The alias as a whole token (possibly amid other words) DOES match.
    linker = EntityLinker(
        ["United Kingdom"], _embedder(), aliases={"UK": "United Kingdom"}
    )
    cand = linker.best("the UK economy")
    assert cand is not None
    assert cand.symbol == "United Kingdom"
    assert cand.method == "alias"


def test_stopword_overlap_does_not_link():
    # "capital of duke" shares only the stopword "of" with "Laws of Motion";
    # stopwords are stripped before overlap, so it must not link.
    linker = EntityLinker(
        ["Laws of Motion", "France"], _embedder(), aliases={}
    )
    assert linker.best("capital of duke") is None


def test_link_ranking_is_sorted_desc():
    linker = EntityLinker(ENTITIES, _embedder(), aliases=ALIASES)
    ranked = linker.link("Marie", top_k=5)
    scores = [c.score for c in ranked]
    assert scores == sorted(scores, reverse=True)


def test_empty_graph_returns_no_candidate():
    linker = EntityLinker([], _embedder(), aliases={})
    assert linker.best("France") is None


def test_link_is_deterministic():
    a = EntityLinker(ENTITIES, _embedder(), aliases=ALIASES).link("Marie Curie")
    b = EntityLinker(ENTITIES, _embedder(), aliases=ALIASES).link("Marie Curie")
    assert a == b


# --- relation linking -------------------------------------------------------

RELATIONS = [
    "capital",
    "currency",
    "country_in_continent",
    "primary_language",
    "field",
    "known_for",
    "nationality",
]


def test_relation_keyword_hit_capital():
    linker = RelationLinker(RELATIONS, _embedder())
    cand = linker.best("What is the capital of France?")
    assert cand is not None
    assert cand.symbol == "capital"
    assert cand.method == "keyword"


def test_relation_keyword_hit_currency():
    linker = RelationLinker(RELATIONS, _embedder())
    cand = linker.best("Which currency does Japan use?")
    assert cand is not None
    assert cand.symbol == "currency"


def test_relation_keyword_hit_continent():
    linker = RelationLinker(RELATIONS, _embedder())
    cand = linker.best("Which continent is Egypt in?")
    assert cand is not None
    assert cand.symbol == "country_in_continent"


def test_relation_keyword_hit_field():
    linker = RelationLinker(RELATIONS, _embedder())
    cand = linker.best("What field did Einstein study?")
    assert cand is not None
    assert cand.symbol == "field"


def test_relation_only_keeps_cues_for_present_relations():
    # Pass only two relations; cues for the rest must be dropped.
    linker = RelationLinker(["capital", "currency"], _embedder())
    assert set(linker.cues) == {"capital", "currency"}


def test_relation_requires_a_cue_hit_no_fabrication():
    # A question about a property the graph has NO relation for must link to
    # NOTHING -- the linker must not return the nearest-by-embedding relation.
    linker = RelationLinker(RELATIONS, _embedder())
    for q in [
        "What is the population of France?",
        "What is the GDP of Japan?",
        "When was Einstein born?",
        "What color is France?",
    ]:
        assert linker.link(q) == [], q
        assert linker.best(q) is None, q


def test_relation_no_cues_returns_none():
    linker = RelationLinker(["unmapped_relation"], _embedder())
    assert linker.best("anything") is None


# --- deny-by-default: ambiguity / precedence (blocker 2 root cause) ----------

_ALL_RELATIONS = [
    "capital",
    "currency",
    "country_in_continent",
    "city_in_country",
    "primary_language",
    "borders",
    "member_of",
    "field",
    "known_for",
    "nationality",
    "headquartered_in",
]


def test_weak_containment_suppressed_by_stronger_predicate():
    # "which country borders X" must resolve to borders, not city_in_country.
    linker = RelationLinker(_ALL_RELATIONS, _embedder())
    cand = linker.best("Which country borders Paris?")
    assert cand is not None
    assert cand.symbol == "borders"
    # "what country is X a member of" -> member_of, not containment.
    cand2 = linker.best("What country is Paris a member of?")
    assert cand2 is not None
    assert cand2.symbol == "member_of"


def test_city_in_country_requires_containment_phrasing():
    linker = RelationLinker(_ALL_RELATIONS, _embedder())
    # Plain containment question resolves to city_in_country.
    cand = linker.best("Which country is Geneva in?")
    assert cand is not None
    assert cand.symbol == "city_in_country"
    # A bare "which country borders" is NOT a city_in_country cue at all.
    cand2 = linker.best("Which country borders Geneva?")
    assert cand2 is not None
    assert cand2.symbol == "borders"


def test_nationality_is_bridge_default_when_answer_predicate_present():
    # In the chain question, "is from" is the bridge; the asked relation is
    # currency. nationality must be suppressed so currency wins.
    linker = RelationLinker(_ALL_RELATIONS, _embedder())
    cand = linker.best("What is the currency of the country Einstein is from?")
    assert cand is not None
    assert cand.symbol == "currency"
    # But a bare nationality question still resolves to nationality.
    cand2 = linker.best("What is the nationality of Newton?")
    assert cand2 is not None
    assert cand2.symbol == "nationality"


def test_ambiguous_two_predicates_refuses():
    # If two distinct strong predicates both match, refuse (deny-by-default).
    linker = RelationLinker(_ALL_RELATIONS, _embedder())
    # "capital" and "currency" both have cues here -> ambiguous -> no link.
    assert linker.link("What is the capital and currency of France?") == []
    assert linker.best("What is the capital and currency of France?") is None


def test_origin_beats_city_containment_for_inverted_phrasing():
    # "What country is <person> from" -> the origin marker "from" makes this a
    # nationality question; nationality outranks the city_in_country default.
    linker = RelationLinker(_ALL_RELATIONS, _embedder())
    cand = linker.best("What country is Einstein from?")
    assert cand is not None
    assert cand.symbol == "nationality"
    # But "which country is Geneva in" (no origin marker) stays containment.
    cand2 = linker.best("Which country is Geneva in?")
    assert cand2 is not None
    assert cand2.symbol == "city_in_country"


# --- entity linker: deny-by-default on ambiguous ties (round-8 BLOCKER 2) ----


def test_entity_linker_denies_ambiguous_prefix_ties():
    # "United" / "International" tie across distinct entities -> no unique winner
    # -> [] / None (deny-by-default), never an arbitrary first.
    entities = [
        "United Kingdom",
        "United Nations",
        "United States",
        "International Olympic Committee",
        "International Telecommunication Union",
    ]
    linker = EntityLinker(entities, _embedder(), aliases={"UK": "United Kingdom"})
    assert linker.link("United") == []
    assert linker.best("United") is None
    assert linker.link("International") == []
    assert linker.best("International") is None
    # A unique full name and an exact alias still resolve.
    best_uk = linker.best("United Kingdom")
    assert best_uk is not None and best_uk.symbol == "United Kingdom"
    best_alias = linker.best("UK")
    assert best_alias is not None and best_alias.symbol == "United Kingdom"
