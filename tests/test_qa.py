"""End-to-end tests for the QA pipeline on the bundled public-domain graph."""

from __future__ import annotations

from data.sample_kg import ALIASES, load_sample_triples

from kg_qa import KnowledgeGraph, Triple, answer_question
from kg_qa.embeddings import HashingEmbedder
from kg_qa.qa import _TYPE_GATE_EXEMPT_KINDS, _asked_head_type


def test_head_type_normalization_singular_and_plural():
    # Singular and plural head nouns normalize to one head type (BLOCKER 1).
    assert _asked_head_type("Which country is X?") == "country"
    assert _asked_head_type("Which countries are X?") == "country"
    assert _asked_head_type("Which city is X?") == "city"
    assert _asked_head_type("Which cities are X?") == "city"
    assert _asked_head_type("Which currencies?") == "currency"
    assert _asked_head_type("Which organizations is X?") == "organization"
    # who / whom / whose all map to the person/organization head.
    assert _asked_head_type("Who is X?") == "who"
    assert _asked_head_type("Whom is X?") == "who"
    assert _asked_head_type("Whose X?") == "who"
    assert _asked_head_type("Where is X?") == "where"
    # The broadened copula parser also extracts the head from "what is the
    # <head> of X" -- "currency" here (harmless: a currency head matches a
    # currency answer). A NON-head noun after the copula stays None.
    assert _asked_head_type("What is the currency of Japan?") == "currency"
    assert _asked_head_type("What is the capital of France?") is None  # not a head
    assert _asked_head_type("What is the nationality of X?") is None  # not a head


def _kg() -> KnowledgeGraph:
    return KnowledgeGraph(load_sample_triples())


def _embedder() -> HashingEmbedder:
    """Deterministic offline embedder so every test is reproducible."""
    return HashingEmbedder(dim=256, seed=0)


def _answer(question: str):
    return answer_question(
        _kg(), question, embedder=_embedder(), aliases=ALIASES
    )


# --- factoid (1-hop) --------------------------------------------------------


def test_factoid_capital():
    ans = _answer("What is the capital of France?")
    assert ans.question_type == "factoid"
    assert ans.entities == ["France"]
    assert ans.relation == "capital"
    assert ans.answer == "The capital of France is Paris."
    # Exact provenance path (not a tautology).
    assert ans.path == [Triple("France", "capital", "Paris")]
    assert 0.0 < ans.confidence <= 1.0


def test_factoid_currency():
    ans = _answer("What is the currency of Japan?")
    assert ans.relation == "currency"
    assert ans.answer == "The currency of Japan is Japanese yen."
    assert ans.entities == ["Japan"]
    assert ans.path == [Triple("Japan", "currency", "Japanese yen")]


def test_factoid_continent_natural_phrasing():
    ans = _answer("Which continent is Egypt located in?")
    assert ans.relation == "country_in_continent"
    # Natural-language template, not the raw relation label.
    assert ans.answer == "Egypt is located in Africa."
    assert "country_in_continent" not in ans.answer
    assert "_" not in ans.answer  # no raw relation labels leak


def test_factoid_multiple_primary_languages():
    # Canada's de jure official languages are English AND French.
    ans = _answer("What language is spoken in Canada?")
    assert ans.relation == "primary_language"
    assert "English" in ans.answer and "French" in ans.answer
    assert ans.answer == "The primary languages of Canada are English and French."


def test_factoid_via_alias():
    ans = _answer("What is the capital of the USA?")
    assert ans.entities == ["United States"]
    assert ans.answer == "The capital of United States is Washington, D.C."
    # No doubled period after the abbreviation.
    assert not ans.answer.endswith("..")


def test_scientist_field_natural_phrasing():
    ans = _answer("What field is Albert Einstein in?")
    assert ans.entities == ["Albert Einstein"]
    assert ans.relation == "field"
    assert ans.answer == "Albert Einstein worked in the field of Physics."


def test_newton_nationality_is_england_not_uk():
    # Newton (1643-1727) predates the 1707 union; the graph says England.
    ans = _answer("What is the nationality of Newton?")
    assert ans.entities == ["Isaac Newton"]
    assert ans.relation == "nationality"
    assert ans.answer == "Isaac Newton was from England."
    assert "United Kingdom" not in ans.answer


# --- multi-hop --------------------------------------------------------------


def test_multi_hop_currency_of_scientist_country():
    # Einstein -> nationality -> Germany -> currency -> Euro (2 hops).
    ans = _answer("What is the currency of the country Einstein is from?")
    assert ans.question_type == "multi_hop"
    assert "Euro" in ans.answer
    # The answer names the bridge entity (transparent two-hop reasoning).
    assert "Germany" in ans.answer
    assert "_" not in ans.answer  # natural phrasing, no raw relation labels
    # Exact two-edge provenance chaining through the intermediate country.
    assert ans.path == [
        Triple("Albert Einstein", "nationality", "Germany"),
        Triple("Germany", "currency", "Euro"),
    ]
    assert 0.0 < ans.confidence <= 1.0


# --- how-related (shortest path) --------------------------------------------


def test_how_related_scientist_to_continent():
    ans = _answer("How is Marie Curie related to Europe?")
    assert ans.question_type == "relation"
    assert ans.entities == ["Marie Curie", "Europe"]
    # Exact shortest path: Marie Curie -> Poland -> Europe.
    assert ans.path == [
        Triple("Marie Curie", "nationality", "Poland"),
        Triple("Poland", "country_in_continent", "Europe"),
    ]
    # Prose answer, not raw -[relation]-> notation.
    assert "->" not in ans.answer
    assert "_" not in ans.answer
    assert ans.answer == (
        "Marie Curie connects to Europe in 2 steps: "
        "Marie Curie was from Poland, and Poland is located in Europe."
    )
    assert 0.0 < ans.confidence <= 1.0


def test_how_related_connection_phrasing():
    ans = _answer("What is the connection between Einstein and France?")
    assert ans.question_type == "relation"
    assert "United States" not in ans.entities  # linked the right two
    assert ans.entities == ["Albert Einstein", "France"]
    assert ans.path


# --- describe / neighborhood ------------------------------------------------


def test_describe_lists_facts():
    ans = _answer("Tell me about Switzerland.")
    assert ans.question_type == "describe"
    assert ans.entities == ["Switzerland"]
    assert ans.path  # neighbor triples
    # Switzerland's capital Bern should be among the facts.
    assert any(t.obj == "Bern" for t in ans.path)
    # Natural phrasing: no raw relation labels leak into the prose.
    assert "_" not in ans.answer
    assert "its capital is Bern" in ans.answer
    # Symmetric borders are not double-listed (no "France borders it" echo).
    assert "borders it" not in ans.answer
    assert 0.0 < ans.confidence <= 1.0


def test_describe_who_is():
    ans = _answer("Who is Marie Curie?")
    assert ans.question_type == "describe"
    assert ans.entities == ["Marie Curie"]
    assert any(t.relation == "field" for t in ans.path)


# --- unanswerable: never fabricate ------------------------------------------


def test_unlinkable_entity_returns_idk_with_no_entities():
    # "Gotham" is not in the graph and shares no token/alias with any entity;
    # the pipeline must link NOTHING (entities == []) and not fabricate.
    for q in [
        "What is the capital of Gotham?",
        "What is the capital of Atlantis?",
        "What is the currency of Wakanda?",
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert ans.entities == [], q
        assert ans.confidence == 0.0, q
        assert ans.answer.lower().startswith("i don't know"), q
        assert ans.path == [], q


def test_alias_substring_does_not_fabricate():
    # "Duke" must not link to United Kingdom (via alias "UK") and "unknown"
    # must not link to United Nations (via alias "UN"). No fabricated answer.
    for q in [
        "What is the capital of Duke?",
        "What is the capital of unknown?",
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert ans.entities == [], q
        assert "United Kingdom" not in ans.answer
        assert "United Nations" not in ans.answer
        assert ans.answer.lower().startswith("i don't know"), q


def test_missing_fact_returns_idk():
    # Egypt is in the graph but has no 'borders' edge in the bundled data.
    ans = _answer("Which country borders Egypt?")
    assert ans.confidence == 0.0
    assert "i don't know" in ans.answer.lower()
    assert ans.path == []


def test_unsupported_relation_returns_idk():
    # The KG has NO relation for population/GDP/birth-date/colour/height. These
    # must return an IDK answer, not the nearest-by-embedding relation's fact.
    for q in [
        "What is the population of France?",
        "What is the GDP of Japan?",
        "When was Einstein born?",
        "What color is France?",
        "How tall is Newton?",
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert ans.confidence == 0.0, q
        assert ans.relation is None, q
        assert ans.path == [], q
        assert "i don't know" in ans.answer.lower(), q
        # No fabricated fact leaked in.
        assert "located in" not in ans.answer.lower(), q
        assert "Europe" not in ans.answer, q


def test_continent_question_resolves_to_a_continent_not_a_country():
    # "Which continent is Paris located in?" must NOT answer "France" (a country).
    # With typed containment it resolves the real chain Paris -> France -> Europe.
    ans = _answer("Which continent is Paris located in?")
    assert "France" not in ans.answer.split("Via France")[-1] or "Europe" in ans.answer
    assert "Europe" in ans.answer
    assert ans.path == [
        Triple("Paris", "city_in_country", "France"),
        Triple("France", "country_in_continent", "Europe"),
    ]
    # The final answer is the continent, not the intermediate country.
    assert ans.path[-1].obj == "Europe"


def test_continent_of_org_does_not_fabricate_city_or_country():
    # "Which continent is UNESCO located in?" must not answer a city/country.
    # The bounded 2-hop does not reach a continent here, so it returns IDK.
    ans = _answer("Which continent is UNESCO located in?")
    assert ans.confidence == 0.0
    assert "i don't know" in ans.answer.lower()
    assert "Paris" not in ans.answer
    assert "France" not in ans.answer


def test_person_is_not_chained_through_nationality_for_location_or_currency():
    # A person is not located in a continent and has no currency. The 2-hop
    # fallback must NOT chain through nationality to fabricate these -- the
    # question did not ask about the person's country.
    for q in [
        "Which continent is Einstein located in?",
        "Where is Marie Curie?",
        "What is the currency of Einstein?",
        "What continent is Newton in?",
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert ans.confidence == 0.0, q
        assert ans.path == [], q
        assert "i don't know" in ans.answer.lower(), q
        # No fabricated chain leaked the country/continent/currency in.
        assert "Europe" not in ans.answer, q
        assert "Euro" not in ans.answer, q
        assert "Germany" not in ans.answer, q
        assert "Poland" not in ans.answer, q


def test_origin_gate_rejects_bare_prepositions():
    # BLOCKER: a bare "famous in" / "worked in" / "is famous" must NOT satisfy
    # the origin gate -- a person can be famous-in / work-in many places, which
    # is not their nationality. These must all return IDK, never Euro/Europe.
    for q in [
        "What is the currency of the country Einstein is famous in?",
        "What is the currency of the country Einstein worked in?",
        "What is the currency of where Einstein worked in?",
        "Which continent is the country Einstein is famous in?",
        "Which continent is where Einstein is famous?",
        "Where Einstein worked",
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert ans.confidence == 0.0, q
        assert ans.path == [], q
        assert "i don't know" in ans.answer.lower(), q
        assert "Euro" not in ans.answer, q
        assert "Europe" not in ans.answer, q
        assert "Germany" not in ans.answer, q


def test_stronger_predicate_not_answered_by_containment():
    # BLOCKER: "which country BORDERS / is a MEMBER of / is HEADQUARTERED in /
    # is KNOWN FOR <city>" must NOT be answered by the containment fact. The
    # chosen predicate has no fact for a city, so the answer is IDK.
    for q in [
        "Which country borders Paris?",
        "What country is Paris a member of?",
        "Which country is Paris headquartered in?",
        "What country is Paris known for?",
        "Which country borders New York City?",
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert ans.confidence == 0.0, q
        assert ans.path == [], q
        assert "i don't know" in ans.answer.lower(), q
        # Must not silently fall back to the containment answer.
        assert "is located in" not in ans.answer.lower(), q


def test_eu_seat_rendered_honestly():
    # The EU has no single HQ; the answer must say "de facto main seat", not
    # claim Brussels is THE headquarters.
    ans = _answer("Where is the European Union headquartered?")
    assert ans.relation == "headquartered_in"
    assert "de facto main seat" in ans.answer
    assert "Brussels" in ans.answer
    assert ans.answer == "European Union has its de facto main seat in Brussels."


def test_answer_head_type_mismatch_returns_idk():
    # BLOCKER (root): a question that pins an answer-head type the matched
    # relation cannot produce must return IDK -- never the type-wrong fact.
    type_wrong = [
        "Which city is the currency of Japan?",  # currency is not a city
        "Which country is the currency of Japan?",  # currency is not a country
        "Which city borders France?",  # borders yields countries, not cities
        "Which country is the capital of France?",  # capital is a city
        "Which city is France a member of?",  # member_of yields organizations
        "Which country is France a member of?",  # member_of yields organizations
        "Which city is Newton from?",  # nationality yields a country
        "Which currency is Egypt located in?",  # located-in demands a place
    ]
    for q in type_wrong:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert ans.confidence == 0.0, q
        assert ans.path == [], q
        assert "i don't know" in ans.answer.lower(), q


def test_legitimate_head_matched_forms_answer():
    # The head-matched forms (and a head-correcting chain) must still answer.
    cases = {
        "What is the capital of France?": "Paris",
        "Which city is the capital of France?": "Paris",  # city head matches
        "Which country is UNESCO headquartered in?": "France",  # chain to country
        "Which continent is Paris located in?": "Europe",  # city->country->continent
        "Which country is Newton from?": "England",
        "What is the currency of Japan?": "Japanese yen",
        "Which language is spoken in Japan?": "Japanese",  # language head
        "Which organization is France a member of?": "United Nations",
    }
    for q, expected in cases.items():
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert ans.confidence > 0.0, q
        assert expected in ans.answer, (q, ans.answer)
        assert "i don't know" not in ans.answer.lower(), q


def test_plural_head_nouns_are_gated_identically():
    # BLOCKER 1: plural head nouns must gate exactly like singular ones.
    for q in [
        "Which cities are the currency of Japan?",
        "Which countries is France a member of?",
        "Which cities border France?",
        "Which currencies is Egypt located in?",
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert ans.confidence == 0.0, q
        assert ans.path == [], q
        assert "i don't know" in ans.answer.lower(), q
    # A plural head that matches the target type still answers.
    ok = _answer("Which organizations is France a member of?")
    assert ok.relation == "member_of"
    assert "United Nations" in ok.answer


def test_who_with_relation_predicate_does_not_dump_describe():
    # BLOCKER 2: "who is X <predicate>" must route through the typed factoid
    # path, never a describe-dump. "who" is compatible with person/organization.
    a1 = _answer("Who is France a member of?")
    assert a1.question_type == "factoid"
    assert a1.relation == "member_of"
    assert "United Nations" in a1.answer
    assert "fact" not in a1.answer  # not a "N facts:" describe dump
    # "who is the currency of Japan?" -> currency isn't a person/org -> IDK.
    a2 = _answer("Who is the currency of Japan?")
    assert a2.confidence == 0.0
    assert "i don't know" in a2.answer.lower()
    assert "Japanese yen" not in a2.answer
    # A bare "who is X" (no predicate) still describes.
    a3 = _answer("Who is Marie Curie?")
    assert a3.question_type == "describe"
    assert any(t.relation == "field" for t in a3.path)


def test_eu_country_head_chain_renders_de_facto_seat():
    # BLOCKER 3: the country-head HQ chain must preserve the honest de-facto seat
    # wording for the EU, not claim Brussels is THE headquarters.
    ans = _answer("Which country is the European Union headquartered in?")
    assert "Belgium" in ans.answer
    assert "de facto main seat" in ans.answer
    assert "split across several cities" in ans.answer


def test_multi_subject_factoid_answers_all_or_idk():
    # BLOCKER 4: a conjunction of subjects must answer EVERY one, or IDK -- never
    # silently drop a conjunct.
    a1 = _answer("What is the currency of France and Japan?")
    assert "Euro" in a1.answer and "Japanese yen" in a1.answer
    assert a1.entities == ["France", "Japan"]
    assert a1.path == [
        Triple("France", "currency", "Euro"),
        Triple("Japan", "currency", "Japanese yen"),
    ]
    a2 = _answer("What is the capital of France, Germany and Italy?")
    for city in ("Paris", "Berlin", "Rome"):
        assert city in a2.answer
    # If any conjunct is unlinkable, the whole answer is IDK (no partial).
    a3 = _answer("What is the currency of France and Atlantis?")
    assert a3.confidence == 0.0
    assert "i don't know" in a3.answer.lower()
    assert "Euro" not in a3.answer
    # If a linked conjunct lacks the fact, IDK too.
    a4 = _answer("What is the capital of France and Einstein?")
    assert a4.confidence == 0.0
    assert "i don't know" in a4.answer.lower()


def test_multi_relation_question_is_ambiguous_idk():
    # "capital and currency of X" matches two predicates -> ambiguous -> IDK.
    ans = _answer("What is the capital and currency of France?")
    assert ans.confidence == 0.0
    assert "i don't know" in ans.answer.lower()


def test_embedded_origin_does_not_answer_person_fact():
    # BLOCKER 2: "the <relation> of the country <person> is from" must answer
    # about the DERIVED COUNTRY (via a whitelisted chain) or IDK -- never a
    # direct person fact.
    # field-of-country is not modeled -> IDK (must not answer Einstein's field).
    a1 = _answer("What field is the country Einstein is from in?")
    assert a1.confidence == 0.0
    assert "Physics" not in a1.answer
    assert "i don't know" in a1.answer.lower()
    # capital-of-country chain is not whitelisted -> IDK (acceptable).
    a2 = _answer("What is the capital of the country Einstein is from?")
    assert a2.confidence == 0.0
    assert "i don't know" in a2.answer.lower()
    # currency-of-country chain IS whitelisted -> Euro (still works).
    a3 = _answer("What is the currency of the country Einstein is from?")
    assert "Euro" in a3.answer
    assert a3.path == [
        Triple("Albert Einstein", "nationality", "Germany"),
        Triple("Germany", "currency", "Euro"),
    ]
    # A direct "nationality of <person>" is NOT an embedded-origin question.
    a4 = _answer("What is the nationality of Newton?")
    assert a4.answer == "Isaac Newton was from England."


def test_country_headed_hq_question_answers_country_not_city():
    # BLOCKER: "which/what COUNTRY is <org> headquartered in?" must resolve to
    # the country (via the city's city_in_country edge), never the raw HQ city.
    a1 = _answer("What country is UNESCO headquartered in?")
    assert a1.question_type == "multi_hop"
    assert "France" in a1.answer  # the country, not just "Paris"
    assert a1.path == [
        Triple("UNESCO", "headquartered_in", "Paris"),
        Triple("Paris", "city_in_country", "France"),
    ]

    a2 = _answer("Which country is the European Union headquartered in?")
    assert a2.question_type == "multi_hop"
    # EU -> Brussels -> Belgium (Brussels is modeled as the de facto seat).
    assert "Belgium" in a2.answer
    assert a2.path == [
        Triple("European Union", "headquartered_in", "Brussels"),
        Triple("Brussels", "city_in_country", "Belgium"),
    ]


def test_city_headed_hq_question_still_answers_city():
    # A plain "where / what city" headquartered question still answers the city.
    a1 = _answer("Where is UNESCO headquartered?")
    assert a1.answer == "UNESCO is headquartered in Paris."
    a2 = _answer("What city is UNESCO headquartered in?")
    assert a2.answer == "UNESCO is headquartered in Paris."


def test_country_headed_hq_with_no_city_country_edge_is_idk():
    # A city asked "which country is <city> headquartered in" has no
    # headquartered_in edge, so this is IDK (not a fabricated containment).
    ans = _answer("Which country is Paris headquartered in?")
    assert ans.confidence == 0.0
    assert "i don't know" in ans.answer.lower()
    assert ans.path == []


def test_inverted_origin_phrasing_links_nationality():
    # SHOULD-FIX: "what/which country is <person> from" must answer nationality,
    # not over-refuse via the city_in_country containment cue.
    a1 = _answer("What country is Einstein from?")
    assert a1.relation == "nationality"
    assert a1.answer == "Albert Einstein was from Germany."
    assert a1.path == [Triple("Albert Einstein", "nationality", "Germany")]

    a2 = _answer("Which country is Newton from?")
    assert a2.relation == "nationality"
    assert "England" in a2.answer

    # "Where is X from?" (with explicit origin "from") also resolves nationality.
    a3 = _answer("Where is Einstein from?")
    assert a3.relation == "nationality"
    assert "Germany" in a3.answer


def test_whitelisted_chains_still_work():
    # The genuine chain questions stay answerable through the whitelist.
    a1 = answer_question(
        _kg(),
        "What is the currency of the country Einstein is from?",
        embedder=_embedder(),
        aliases=ALIASES,
    )
    assert a1.question_type == "multi_hop"
    assert "Euro" in a1.answer
    assert a1.path == [
        Triple("Albert Einstein", "nationality", "Germany"),
        Triple("Germany", "currency", "Euro"),
    ]

    a2 = answer_question(
        _kg(),
        "Which continent is Paris located in?",
        embedder=_embedder(),
        aliases=ALIASES,
    )
    assert a2.question_type == "multi_hop"
    assert "Europe" in a2.answer
    assert a2.path == [
        Triple("Paris", "city_in_country", "France"),
        Triple("France", "country_in_continent", "Europe"),
    ]


# --- determinism ------------------------------------------------------------


def test_deterministic_with_seeded_hasher():
    q = "How is Marie Curie related to Europe?"
    a = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
    b = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
    assert a == b


def test_confidence_always_in_unit_interval():
    questions = [
        "What is the capital of France?",
        "How is Marie Curie related to Europe?",
        "Tell me about Switzerland.",
        "What is the capital of Atlantis?",
    ]
    for q in questions:
        ans = _answer(q)
        assert 0.0 <= ans.confidence <= 1.0


# --- round 8: side-doors that routed AROUND the type gate --------------------


def test_conjunction_is_frame_independent():
    # BLOCKER 1: multi-subject conjunctions must be detected in ANY frame, not
    # just "of A and B" -- and a partial/unresolved conjunct -> IDK.
    # possessive "'s"
    a1 = _answer("What is France and Japan's currency?")
    assert "Euro" in a1.answer and "Japanese yen" in a1.answer
    # "do A and B <verb>"
    a2 = _answer("What currency do France and Japan use?")
    assert "Euro" in a2.answer and "Japanese yen" in a2.answer
    # "A and B <verb>"
    a3 = _answer("Which countries do France and Germany border?")
    assert "France borders" in a3.answer and "Germany borders" in a3.answer
    # possessive plural
    a4 = _answer("What are France and Japan's currencies?")
    assert "Euro" in a4.answer and "Japanese yen" in a4.answer
    # unresolved conjunct in a non-"of" frame -> IDK (never partial)
    for q in [
        "What is France and Atlantis's currency?",
        "Who is France and Atlantis a member of?",
        "What currency do France and Gotham use?",
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert ans.confidence == 0.0, q
        assert "i don't know" in ans.answer.lower(), q
        assert "Euro" not in ans.answer, q


def test_ambiguous_prefix_entity_returns_idk():
    # BLOCKER 2: an ambiguous partial that ties across distinct entities (no
    # unique winner) must return IDK, not pick an arbitrary first.
    for q in [
        "What is United's capital?",  # United -> Kingdom/Nations/States
        "What is the capital of United?",
        "What is the headquarters of International?",  # IOC / ITU
        "What is the field of International?",
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert ans.confidence == 0.0, q
        assert "i don't know" in ans.answer.lower(), q
    # An exact alias is still unique and works.
    assert "Washington, D.C." in _answer("What is the capital of the USA?").answer
    assert "London" in _answer("What is the capital of the United Kingdom?").answer


def test_describe_with_relation_or_conjunction_funnels_to_gate():
    # BLOCKER 3: "describe/tell me about" carrying a relation cue or conjunction
    # must funnel through the factoid gate, not dump a neighborhood description.
    a1 = _answer("Describe the currency of Japan")
    assert a1.question_type == "factoid"
    assert a1.answer == "The currency of Japan is Japanese yen."
    a2 = _answer("Describe who France is a member of")
    assert a2.question_type == "factoid"
    assert "United Nations" in a2.answer
    # Conjunction describe with no relation -> IDK (never just France).
    a3 = _answer("Tell me about France and Japan")
    assert a3.question_type != "describe"
    assert a3.confidence == 0.0
    # A bare single-entity describe still describes.
    a4 = _answer("Tell me about France")
    assert a4.question_type == "describe"


def test_embedded_where_is_not_the_answer_head():
    # SHOULD-FIX A: an embedded "where" must not be parsed as the answer head;
    # "currency of where Einstein is from" resolves via the origin chain.
    ans = _answer("What is the currency of where Einstein is from?")
    assert "Euro" in ans.answer
    assert ans.path == [
        Triple("Albert Einstein", "nationality", "Germany"),
        Triple("Germany", "currency", "Euro"),
    ]


def test_locative_and_member_cue_variants_answer():
    # SHOULD-FIX B: "Where is X located?" and "members of" must answer well-formed
    # questions (type-gated, no fabrication).
    assert _answer("Where is Geneva located?").answer == (
        "Geneva is located in Switzerland."
    )
    assert _answer("Where is France located?").answer == (
        "France is located in Europe."
    )
    m = _answer("Who are France and Japan members of?")
    assert "France is a member of" in m.answer
    assert "Japan is a member of" in m.answer


# --- round 9: pre-dispatch conjunction gate covers EVERY renderer -----------


def _idk(ans) -> bool:
    return ans.confidence == 0.0 and "i don't know" in ans.answer.lower()


def test_bare_locative_conjunction_all_or_idk():
    # BLOCKER 1: "Where are A and B located?" must answer BOTH or IDK -- never
    # France-only, and an unresolved conjunct -> IDK.
    a1 = _answer("Where are France and Japan located?")
    assert "Europe" in a1.answer and "Asia" in a1.answer
    assert a1.entities == ["France", "Japan"]
    a2 = _answer("Where are France and Atlantis located?")
    assert _idk(a2)


def test_relation_path_conjoined_endpoint_is_idk():
    # BLOCKER 2: a relationship-path query with a conjoined endpoint must IDK,
    # never answer one side. The normal two-endpoint "X and Y" still works.
    assert _idk(_answer("How are France and Atlantis related to Europe?"))
    assert _idk(_answer("How is Marie Curie and Poland related to Europe?"))
    # Normal 2-endpoint relation queries stay working.
    a = _answer("What is the connection between Einstein and France?")
    assert a.question_type == "relation"
    assert "connects to France" in a.answer
    b = _answer("How is Marie Curie related to Europe?")
    assert b.question_type == "relation"
    assert "connects to Europe" in b.answer


def test_describe_multi_relation_funnels_to_idk_not_dump():
    # BLOCKER 3: "describe the capital and currency of France" carries relation
    # cues -> funnels to factoid -> multi-relation ambiguity -> IDK (no dump).
    a = _answer("Describe the capital and currency of France")
    assert a.question_type != "describe"
    assert _idk(a)
    assert "13 facts" not in a.answer
    # describe + relation cue + conjunction still answers all subjects.
    b = _answer("Describe the currency of France and Japan")
    assert "Euro" in b.answer and "Japanese yen" in b.answer
    # bare single-entity describe still describes.
    c = _answer("Tell me about France")
    assert c.question_type == "describe"


def test_entry_point_x_conjunction_matrix():
    # No renderer ever returns a partial / first-only / type-wrong / dump for a
    # conjunction -- only all-subjects or IDK.
    all_subjects = {
        "What is the currency of France and Japan?": ["Euro", "Japanese yen"],
        "Where are France and Japan located?": ["Europe", "Asia"],
        "What currency do France and Japan use?": ["Euro", "Japanese yen"],
        "Describe the currency of France and Japan": ["Euro", "Japanese yen"],
        "Who are France and Japan members of?": ["France is a member", "Japan is a"],
    }
    for q, parts in all_subjects.items():
        ans = _answer(q)
        assert not _idk(ans), q
        for p in parts:
            assert p in ans.answer, (q, ans.answer)

    must_idk = [
        "What is the currency of France and Atlantis?",  # conj-unknown
        "What is the currency of France and United?",  # conj-ambiguous-prefix
        "Which city is the currency of France and Japan?",  # conj + incompat head
        "How are France and Japan related to Europe?",  # conj relation endpoint
        "Where are Geneva and United located?",  # conj-ambiguous bare-locative
        "Tell me about France and Japan",  # conj describe, no relation
    ]
    for q in must_idk:
        assert _idk(_answer(q)), q


# --- round 10: case-insensitive conjunction + honest locative metadata -------


def test_conjunction_detection_is_case_insensitive():
    # BLOCKER 1: a lowercase / mixed-case conjunct must NOT slip the gate into a
    # silent partial answer -- detection is case-insensitive, all-or-IDK.
    # lowercase + titlecase
    a1 = _answer("What currency do france and Japan use?")
    assert "Euro" in a1.answer and "Japanese yen" in a1.answer
    # all lowercase
    a2 = _answer("What is the currency of france and japan?")
    assert "Euro" in a2.answer and "Japanese yen" in a2.answer
    # 3-way, mixed case
    a3 = _answer("What is the capital of france, Germany and italy?")
    for city in ("Paris", "Berlin", "Rome"):
        assert city in a3.answer
    # mixed-case conjunct with an UNRESOLVED conjunct -> IDK (never partial)
    assert _idk(_answer("How are France and atlantis related to Europe?"))
    assert _idk(_answer("What is the currency of france and atlantis?"))
    a4 = _answer("What is the capital of france, gotham and italy?")
    assert _idk(a4)


def test_multi_word_entities_are_not_split_as_conjunctions():
    # BLOCKER 1 guard: a multi-word single entity must NOT be split on its
    # internal words -- only "and"/","/"&" between SEPARATE entities is a
    # conjunction. These stay single-subject answers (no "; " join).
    for q, expected in [
        ("What is the capital of the United Kingdom?", "London"),
        ("What is the headquarters of the United Nations?", "New York City"),
        ("What is the capital of the united kingdom?", "London"),  # lowercase
    ]:
        ans = _answer(q)
        assert expected in ans.answer, (q, ans.answer)
        assert ";" not in ans.answer, q  # not a multi-subject join
    # IOC (3-word entity) headquartered-in country chain stays single.
    ioc = _answer(
        "Which country is the International Olympic Committee headquartered in?"
    )
    assert "Switzerland" in ioc.answer
    assert ";" not in ioc.answer


def test_locative_multi_subject_relation_metadata_is_honest():
    # BLOCKER 2: Answer.relation must match the actual per-subject edges, not a
    # hardcoded label. Two countries -> country_in_continent; two cities ->
    # city_in_country; mixed -> None.
    a_countries = _answer("Where are France and Japan located?")
    assert a_countries.relation == "country_in_continent"
    assert {t.relation for t in a_countries.path} == {"country_in_continent"}
    a_cities = _answer("Where are Geneva and Lausanne located?")
    assert a_cities.relation == "city_in_country"
    assert {t.relation for t in a_cities.path} == {"city_in_country"}
    a_mixed = _answer("Where are Geneva and France located?")
    assert a_mixed.relation is None  # subjects mix relations
    assert {t.relation for t in a_mixed.path} == {
        "city_in_country",
        "country_in_continent",
    }


# --- round 11: embedded-origin gate is an entry-point invariant -------------


def test_embedded_origin_country_conjuncts_are_idk():
    # BLOCKER: country-named conjuncts inside an embedded-origin frame must NOT
    # strip the "the country X is from" wrapper and leak a direct country fact.
    for q in [
        "What is the currency of the country France and Germany are from?",
        "Which continent is the country France and Germany are from in?",
        "What is the currency of where France and Germany are from?",
        "What is the currency of the countries France and Germany are from?",
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert _idk(ans), q
        assert ans.path == [], q
        # No direct country fact leaked.
        assert "Euro" not in ans.answer, q
        assert "is located in" not in ans.answer, q
    # Mixed person + country -> IDK (wrapper meaningless for the country).
    mixed = _answer(
        "What is the currency of the country Einstein and France are from?"
    )
    assert _idk(mixed)


def test_embedded_origin_single_person_chain_still_works():
    # The legitimate single-person origin chain stays intact.
    a1 = _answer("What is the currency of the country Einstein is from?")
    assert a1.question_type == "multi_hop"
    assert "Euro" in a1.answer
    assert a1.path == [
        Triple("Albert Einstein", "nationality", "Germany"),
        Triple("Germany", "currency", "Euro"),
    ]
    a2 = _answer("Which continent is the country Marie Curie is from in?")
    assert "Europe" in a2.answer
    assert a2.path == [
        Triple("Marie Curie", "nationality", "Poland"),
        Triple("Poland", "country_in_continent", "Europe"),
    ]


def test_embedded_origin_person_conjunct_chain_answers_all():
    # All-person origin conjunction answers each person's derived-country fact.
    a = _answer("What is the currency of the countries Einstein and Curie are from?")
    assert a.question_type == "multi_hop"
    assert "Euro" in a.answer  # Germany (Einstein)
    assert "Polish zloty" in a.answer  # Poland (Curie)
    assert a.path == [
        Triple("Albert Einstein", "nationality", "Germany"),
        Triple("Germany", "currency", "Euro"),
        Triple("Marie Curie", "nationality", "Poland"),
        Triple("Poland", "currency", "Polish zloty"),
    ]
    # A person conjunct that fails the chain -> IDK (never partial).
    assert _idk(
        _answer("What is the currency of the countries Einstein and Atlantis are from?")
    )


# --- round 12: universal type-gate choke-point (no path can bypass it) -------


def test_embedded_origin_obeys_head_type_gate():
    # BLOCKER: a mismatched typed head on an embedded-origin frame must IDK --
    # the entry-point embedded-origin path must NOT bypass the head/locative gate.
    for q in [
        "Which city is the currency of the country Einstein is from?",  # city!=currency
        "Who is the currency of the country Einstein is from?",  # person/org!=currency
        # locative predicate + currency target
        "Where is the currency of the countries Einstein and Curie are from located?",
        # country head + continent target
        "Which country is the continent of the countries Einstein and Curie are from?",
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert _idk(ans), q
        assert ans.path == [], q
        assert "Euro" not in ans.answer, q
        assert "Europe" not in ans.answer, q

    # Legit embedded-origin forms (compatible/no head) still answer.
    a1 = _answer("What is the currency of the country Einstein is from?")
    assert "Euro" in a1.answer
    a2 = _answer("Which continent is the country Einstein is from in?")
    assert "Europe" in a2.answer
    a3 = _answer("Which currency does the country Einstein is from use?")
    assert "Euro" in a3.answer


def test_universal_choke_point_reads_delivered_type_not_nominal_relation():
    # The head-correcting org -> city -> country chain binds relation
    # "headquartered_in" (nominal target = city) but DELIVERS a country; the
    # universal gate must read the delivered type (country) and accept the
    # "which country" head -- not reject it on the nominal city target.
    a = _answer("Which country is UNESCO headquartered in?")
    assert "France" in a.answer
    assert not _idk(a)
    assert a.path[-1].relation == "city_in_country"  # delivered type = country
    # Pure describe (relation=None) and relationship-path stay exempt.
    d = _answer("Tell me about France")
    assert d.question_type == "describe"
    assert d.path  # not blanked by the gate
    p = _answer("How is Marie Curie related to Europe?")
    assert p.question_type == "relation"
    assert "connects to Europe" in p.answer


# --- round 13: copula head-parser + exhaustive phrasing audit ---------------


def test_copula_head_phrasings_are_type_gated():
    # BLOCKER: "what/which is|are the <head> of X" must extract the real head so
    # the universal gate fires. Type-wrong -> IDK; legit country-head -> France.
    type_wrong = [
        "What is the country of the capital of France?",  # country head, city ans
        "What is the city of the currency of Japan?",  # city head, currency ans
        "What is the country France is a member of?",  # country head, org ans
    ]
    for q in type_wrong:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert _idk(ans), q
        assert ans.path == [], q
    # Legit country-head -> the org->city->country chain answers France.
    for q in [
        "What is the country UNESCO is headquartered in?",
        "What is the country of the headquarters of UNESCO?",
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert "France" in ans.answer, q
        assert not _idk(ans), q


def test_head_parser_phrasing_audit():
    # Exhaustive phrasing-form audit of _asked_head_type (the gate's input).
    cases = {
        # direct "which/what <head>"
        "Which country is X from?": "country",
        "What country is X from?": "country",
        "What organizations is X a member of?": "organization",
        "Which cities are X?": "city",
        # copula "what/which is|are [the] <head>"
        "What is the country of X?": "country",
        "What are the countries of X?": "country",
        "Which is the capital of X?": None,  # 'capital' not a head-type noun
        "What is the city of X?": "city",
        "What is the currency of X?": "currency",  # harmless (matches currency)
        # prepositional "in/of which|what <head>"
        "In which country is X?": "country",
        "Of what continent is X?": "continent",
        # who / where
        "Who is X a member of?": "who",
        "Whose nationality is X?": "who",
        "Where is X located?": "where",
        # genuinely head-less / non-head nouns -> None
        "What is the capital of France?": None,
        "What is the nationality of X?": None,
        "How is X related to Y?": None,
        "Tell me about X": None,
    }
    for q, expected in cases.items():
        assert _asked_head_type(q) == expected, (q, _asked_head_type(q))


def test_type_gate_exemption_is_by_answer_kind_not_relation_none():
    # SHOULD-FIX 1: the exemption is keyed on answer KIND (describe / relation-
    # path), so a fact-bearing answer with relation=None is still gated. A mixed-
    # relation locative multi-subject ("where are Geneva and France located?")
    # has relation=None but is a factoid -> NOT exempt; it correctly answers
    # places for a locative question (and would be IDK'd if it weren't a place).
    a = _answer("Where are Geneva and France located?")
    assert a.question_type == "factoid"
    assert a.relation is None  # mixed city_in_country / country_in_continent
    assert "Switzerland" in a.answer and "Europe" in a.answer
    # The exempt kinds are exactly describe and relationship-path.
    assert _TYPE_GATE_EXEMPT_KINDS == frozenset({"describe", "relation"})


# --- round 14: modifier-adjective heads are NP-scanned, not first-token ------


def test_modified_typed_head_is_gated():
    # BLOCKER 1: an adjective modifier must not hide the head noun. The NP scan
    # finds the head anywhere in the noun phrase, so the gate fires.
    # Type-wrong modified heads -> IDK.
    for q in [
        "Which European country is the currency of Japan?",  # country vs currency
        "Which Asian country is the capital of France?",  # country vs city
        "Which large city is the currency of Japan?",  # city vs currency
        "Which large continent is the capital of France?",  # continent (no rel) / city
    ]:
        ans = answer_question(_kg(), q, embedder=_embedder(), aliases=ALIASES)
        assert _idk(ans), q
        assert ans.path == [], q
    # Compatible modified heads still answer.
    a1 = _answer("Which major organization is France a member of?")
    assert "United Nations" in a1.answer
    assert not _idk(a1)
    a2 = _answer("Which European continent is France in?")
    assert "Europe" in a2.answer


def test_modified_head_parser_extracts_head_across_np():
    # _asked_head_type scans every token in the NP (adjective(s) + head noun).
    assert _asked_head_type("Which European country is X?") == "country"
    assert _asked_head_type("Which major organization is X?") == "organization"
    assert _asked_head_type("Which large city is X?") == "city"
    assert _asked_head_type("What is the large continent of X?") == "continent"
    assert _asked_head_type("Which capital city is X?") == "city"
    # An entity-head where the head IS the asked type stays compatible.
    assert _asked_head_type("Which European country borders France?") == "country"
