"""A small, connected, public-domain knowledge graph for offline demos.

Every triple here is a common, widely-known public-domain fact -- real
capitals, currencies, continents, primary languages, country borders, the
fields and best-known contributions of a handful of famous scientists, and the
headquarters cities of a few well-known international organizations. Nothing is
scraped from any dataset, and none of it carries a license restriction; the
graph is hand-written for this demo so the question-answering pipeline has real
structure to traverse.

The relation vocabulary (chosen for clean, consistent, *type-explicit*
directions -- the subject and object types are fixed per relation, so a query
about a continent can never be answered with a country, and vice versa):

- ``capital``              country  -> capital city
- ``currency``             country  -> currency
- ``country_in_continent`` country  -> continent it sits in
- ``city_in_country``      city     -> country it sits in
- ``primary_language``     country  -> a principal language used there
- ``borders``              country  -> neighboring country (stored symmetrically)
- ``member_of``            country  -> international organization it belongs to
- ``field``                scientist-> field of study
- ``known_for``            scientist-> best-known contribution
- ``nationality``          scientist-> country
- ``headquartered_in``     organization -> city

Containment is split into two *typed* relations on purpose: ``country_in_continent``
(country -> continent) and ``city_in_country`` (city -> country). A "which
continent ..." question therefore resolves only to a continent, and a city like
Paris is never mistaken for a continent. The genuine two-hop "which continent is
<city> in?" chain (city -> country -> continent) is supported explicitly.

``primary_language`` is deliberately *not* called "official language": it names a
principal language used in the country, which is defensible whether that language
is de jure official (France, Egypt, Canada, Belgium, Switzerland, ...) or only de
facto / predominant (Japan, Mexico, the UK, the US). Multi-language countries
list each principal language as a separate triple.

The graph is a single connected component (a test in ``tests/`` asserts this):
every sovereign modern state in the UN-membership block below is a real UN
member, so the United Nations node ties the European, North American, African,
and Asian countries together; scientists attach via ``nationality``,
organizations via ``headquartered_in`` and their cities' ``city_in_country``
links, and continents via ``country_in_continent``. (``England`` is a historical
node for Newton and is intentionally NOT a UN member; it stays connected through
its capital London and ``country_in_continent``.) So a "how is <scientist>
related to <continent>?" or "how is <country A> related to <country B>?" question
always has a real shortest path to find.

Use :data:`SAMPLE_TRIPLES` and :data:`ALIASES` directly, or build a graph with
``KnowledgeGraph(load_sample_triples())``. See the README "Data" section to run
the pipeline on your own triples instead.
"""

from __future__ import annotations

from kg_qa.graph import Triple

__all__ = ["SAMPLE_TRIPLES", "ALIASES", "load_sample_triples"]

# (subject, relation, object). All facts are common public-domain knowledge.
# borders edges are written one-way here and made symmetric programmatically
# (see _with_symmetric_borders), so every borders pair is guaranteed reciprocal.
_BASE_TRIPLES: list[tuple[str, str, str]] = [
    # --- France ---
    ("France", "capital", "Paris"),
    ("France", "currency", "Euro"),
    ("France", "country_in_continent", "Europe"),
    ("France", "primary_language", "French"),
    ("France", "borders", "Germany"),
    ("France", "borders", "Spain"),
    ("France", "borders", "Italy"),
    ("France", "borders", "Belgium"),
    ("France", "borders", "Switzerland"),
    # --- Germany ---
    ("Germany", "capital", "Berlin"),
    ("Germany", "currency", "Euro"),
    ("Germany", "country_in_continent", "Europe"),
    ("Germany", "primary_language", "German"),
    ("Germany", "borders", "Poland"),
    ("Germany", "borders", "Belgium"),
    ("Germany", "borders", "Switzerland"),
    # --- Spain ---
    ("Spain", "capital", "Madrid"),
    ("Spain", "currency", "Euro"),
    ("Spain", "country_in_continent", "Europe"),
    ("Spain", "primary_language", "Spanish"),
    ("Spain", "borders", "Portugal"),
    # --- Italy ---
    ("Italy", "capital", "Rome"),
    ("Italy", "currency", "Euro"),
    ("Italy", "country_in_continent", "Europe"),
    ("Italy", "primary_language", "Italian"),
    ("Italy", "borders", "Switzerland"),
    # --- Portugal ---
    ("Portugal", "capital", "Lisbon"),
    ("Portugal", "currency", "Euro"),
    ("Portugal", "country_in_continent", "Europe"),
    ("Portugal", "primary_language", "Portuguese"),
    # --- Belgium ---
    ("Belgium", "capital", "Brussels"),
    ("Belgium", "currency", "Euro"),
    ("Belgium", "country_in_continent", "Europe"),
    ("Belgium", "primary_language", "Dutch"),
    ("Belgium", "primary_language", "French"),
    ("Belgium", "primary_language", "German"),
    # --- Poland ---
    ("Poland", "capital", "Warsaw"),
    ("Poland", "currency", "Polish zloty"),
    ("Poland", "country_in_continent", "Europe"),
    ("Poland", "primary_language", "Polish"),
    # --- England (Kingdom of England; pre-1707, used for Newton) ---
    ("England", "capital", "London"),
    ("England", "country_in_continent", "Europe"),
    ("England", "primary_language", "English"),
    # --- United Kingdom ---
    ("United Kingdom", "capital", "London"),
    ("United Kingdom", "currency", "Pound sterling"),
    ("United Kingdom", "country_in_continent", "Europe"),
    ("United Kingdom", "primary_language", "English"),
    # --- United States ---
    ("United States", "capital", "Washington, D.C."),
    ("United States", "currency", "US dollar"),
    ("United States", "country_in_continent", "North America"),
    ("United States", "primary_language", "English"),
    ("United States", "borders", "Canada"),
    ("United States", "borders", "Mexico"),
    # --- Canada ---
    ("Canada", "capital", "Ottawa"),
    ("Canada", "currency", "Canadian dollar"),
    ("Canada", "country_in_continent", "North America"),
    ("Canada", "primary_language", "English"),
    ("Canada", "primary_language", "French"),
    # --- Mexico ---
    ("Mexico", "capital", "Mexico City"),
    ("Mexico", "currency", "Mexican peso"),
    ("Mexico", "country_in_continent", "North America"),
    ("Mexico", "primary_language", "Spanish"),
    # --- Egypt ---
    ("Egypt", "capital", "Cairo"),
    ("Egypt", "currency", "Egyptian pound"),
    ("Egypt", "country_in_continent", "Africa"),
    ("Egypt", "primary_language", "Arabic"),
    # --- Japan ---
    ("Japan", "capital", "Tokyo"),
    ("Japan", "currency", "Japanese yen"),
    ("Japan", "country_in_continent", "Asia"),
    ("Japan", "primary_language", "Japanese"),
    # --- Switzerland ---
    ("Switzerland", "capital", "Bern"),
    ("Switzerland", "currency", "Swiss franc"),
    ("Switzerland", "country_in_continent", "Europe"),
    ("Switzerland", "primary_language", "German"),
    ("Switzerland", "primary_language", "French"),
    ("Switzerland", "primary_language", "Italian"),
    # --- scientists -> field / known_for / nationality ---
    ("Albert Einstein", "field", "Physics"),
    ("Albert Einstein", "known_for", "Theory of Relativity"),
    ("Albert Einstein", "nationality", "Germany"),
    ("Marie Curie", "field", "Physics"),
    ("Marie Curie", "known_for", "Radioactivity"),
    ("Marie Curie", "nationality", "Poland"),
    # Newton (1643-1727) predates the 1707 union, so his nationality is England.
    ("Isaac Newton", "field", "Physics"),
    ("Isaac Newton", "known_for", "Laws of Motion"),
    ("Isaac Newton", "nationality", "England"),
    ("Charles Darwin", "field", "Biology"),
    ("Charles Darwin", "known_for", "Theory of Evolution"),
    ("Charles Darwin", "nationality", "United Kingdom"),
    ("Louis Pasteur", "field", "Chemistry"),
    ("Louis Pasteur", "known_for", "Pasteurization"),
    ("Louis Pasteur", "nationality", "France"),
    ("Alan Turing", "field", "Computer Science"),
    ("Alan Turing", "known_for", "Turing Machine"),
    ("Alan Turing", "nationality", "United Kingdom"),
    # --- international organizations -> headquarters city ---
    # All neutral general-purpose public bodies with real, verified HQs.
    ("United Nations", "headquartered_in", "New York City"),
    ("UNESCO", "headquartered_in", "Paris"),
    ("International Olympic Committee", "headquartered_in", "Lausanne"),
    ("International Telecommunication Union", "headquartered_in", "Geneva"),
    # The EU has no single HQ -- its institutions are split across Brussels,
    # Strasbourg, Luxembourg, and Frankfurt. Brussels is the de facto main seat
    # (Commission, Council, most Parliament work); we model that one city for the
    # demo, not a claim that Brussels is THE sole EU headquarters.
    ("European Union", "headquartered_in", "Brussels"),
    # City -> country containment (keeps every org city connected to geography).
    ("New York City", "city_in_country", "United States"),
    ("Paris", "city_in_country", "France"),
    ("Lausanne", "city_in_country", "Switzerland"),
    ("Geneva", "city_in_country", "Switzerland"),
    ("Brussels", "city_in_country", "Belgium"),
    # --- UN membership (all true) bridges the continents into one component ---
    # Every sovereign modern state below is a real UN member state, so the
    # United Nations node links the European, North American, African, and Asian
    # countries together. (England is excluded -- it is a historical node.)
    ("France", "member_of", "United Nations"),
    ("Germany", "member_of", "United Nations"),
    ("Spain", "member_of", "United Nations"),
    ("Italy", "member_of", "United Nations"),
    ("Portugal", "member_of", "United Nations"),
    ("Belgium", "member_of", "United Nations"),
    ("Poland", "member_of", "United Nations"),
    ("United Kingdom", "member_of", "United Nations"),
    ("United States", "member_of", "United Nations"),
    ("Canada", "member_of", "United Nations"),
    ("Mexico", "member_of", "United Nations"),
    ("Egypt", "member_of", "United Nations"),
    ("Japan", "member_of", "United Nations"),
    ("Switzerland", "member_of", "United Nations"),
    # EU membership (true) gives the European Union node real members too.
    ("France", "member_of", "European Union"),
    ("Germany", "member_of", "European Union"),
    ("Spain", "member_of", "European Union"),
    ("Italy", "member_of", "European Union"),
    ("Portugal", "member_of", "European Union"),
    ("Belgium", "member_of", "European Union"),
    ("Poland", "member_of", "European Union"),
]


def _with_symmetric_borders(
    triples: list[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    """Return ``triples`` with every ``borders`` edge made reciprocal.

    Borders are a symmetric relation; the base list writes each pair once, and
    this adds the reverse edge so ``A borders B`` implies ``B borders A``. Order
    is preserved and reverse edges are de-duplicated.
    """
    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for s, r, o in triples:
        if (s, r, o) not in seen:
            seen.add((s, r, o))
            out.append((s, r, o))
        if r == "borders":
            rev = (o, r, s)
            if rev not in seen:
                seen.add(rev)
                out.append(rev)
    return out


SAMPLE_TRIPLES: list[tuple[str, str, str]] = _with_symmetric_borders(_BASE_TRIPLES)


# Surface aliases -> canonical entity names used in the graph.
ALIASES: dict[str, str] = {
    "USA": "United States",
    "U.S.": "United States",
    "U.S.A.": "United States",
    "America": "United States",
    "UK": "United Kingdom",
    "U.K.": "United Kingdom",
    "Britain": "United Kingdom",
    "Great Britain": "United Kingdom",
    "UN": "United Nations",
    "IOC": "International Olympic Committee",
    "ITU": "International Telecommunication Union",
    "EU": "European Union",
    "Einstein": "Albert Einstein",
    "Curie": "Marie Curie",
    "Newton": "Isaac Newton",
    "Darwin": "Charles Darwin",
    "Pasteur": "Louis Pasteur",
    "Turing": "Alan Turing",
}


def load_sample_triples() -> list[Triple]:
    """Return the bundled facts as :class:`~kg_qa.graph.Triple` objects."""
    return [Triple(s, r, o) for s, r, o in SAMPLE_TRIPLES]
