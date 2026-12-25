# Knowledge-graph question answering

Answer natural-language questions over a knowledge graph: entity and relation linking, graph traversal, and breadth-first shortest-path explanations, with an offline embedding fallback.

[![Tests](https://github.com/khshalnuaimi/knowledge-graph-qa/actions/workflows/tests.yml/badge.svg)](https://github.com/khshalnuaimi/knowledge-graph-qa/actions/workflows/tests.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![Build from source](https://img.shields.io/badge/build-from%20source-informational.svg)

## Overview

A knowledge graph stores facts as ``(subject, relation, object)`` triples — ``(France, capital, Paris)``, ``(Albert Einstein, nationality, Germany)``. The structure is exactly what makes some questions easy that are hard for a flat document store: "what is the capital of France?" is a single edge lookup; "how is Einstein related to France?" is a path between two nodes; "what is the currency of the country Einstein is from?" is a two-edge chain. The graph holds the relationships explicitly, so the answer comes with a trail of triples that *justifies* it rather than a bare string.

The hard part is the gap between how a question is phrased and how the graph is keyed. A user writes "the capital of the USA"; the graph knows the entity ``United States`` and the relation ``capital``. **Knowledge-graph question answering (KGQA)** is the task of bridging that gap: link the surface text to graph symbols, run the right query or traversal, and report the answer with its provenance. This toolkit does exactly that over a small, bundled, public-domain graph, and it is deliberately domain-agnostic — point it at any list of triples and it works the same way.

The core depends only on NumPy. Real sentence embeddings (`sentence-transformers`) and the figure (`matplotlib` + `networkx`) are optional extras; without them the library falls back to a deterministic offline embedding (the demo's question answering still runs end to end with zero downloads) and the example simply skips the figure with an install hint.

## Method

The pipeline has four stages.

1. **Entity linking.** A mentioned span ("the USA", "Einstein") is mapped to a graph entity by trying, in priority order: an exact / alias match (casefolded; an alias matches only on **whole-token boundaries**, so `USA → United States` fires but `Duke` never matches the alias `UK` and `unknown` never matches `UN`), then content-token overlap (Jaccard, with function words like "of"/"the" stripped) for partial spans, then an **embedding cosine** step that *re-ranks the lexically-grounded candidates*. The crucial guard: if a span has no lexical signal at all — no exact match, no alias token-run, no shared content token — the linker returns **no candidate** rather than letting embedding similarity invent one. An out-of-vocabulary span like "Gotham" therefore links to nothing, and the pipeline answers "I don't know" instead of fabricating. Candidates are returned ranked with the method that produced each (`exact` / `alias` / `overlap` / `embedding`), and embedding-only matches must clear a stricter acceptance threshold than lexical ones.

2. **Relation linking (deny-by-default).** Question phrasing is mapped to a relation symbol from a small set of natural-language **cue phrases** per relation (``capital ← {"capital", "capital city"}``, ``currency ← {"currency", "money"}``, ``country_in_continent ← {"continent"}``, ``primary_language ← {"language", "spoken", …}``, and so on), purely lexically. A relation is answerable only when the question **unambiguously** picks it out: (a) no cue matches → no relation (a question such as "What is the population of France?" returns "I don't know"); (b) a *weak containment* cue (``city_in_country``) or a *bridge* cue (``nationality`` inside a chain phrasing) is suppressed when a stronger answer predicate also matches, so "which country **borders** Paris?" resolves via ``borders`` (and then returns "I don't know", since a city has no border edge) rather than via containment; and (c) if two distinct predicates still match, the question is treated as ambiguous and refused. Embeddings are deliberately *not* used to pick a relation — a fuzzy nearest-relation guess is exactly the fabrication this stage prevents. The remaining failure mode is answering the wrong predicate. A single matching cue in the question is enough, so "What is the population of the capital of France?" returns the capital of France.

3. **Graph traversal and shortest path.** Three query shapes are served from a from-scratch directed graph: a **1-hop lookup** (`objects(subject, relation)`) for factoids; a bounded **2-hop chain** for genuine multi-hop questions; and a **breadth-first shortest path** over the *undirected* edge view for "how are X and Y related?" questions, which returns the connecting path as an ordered list of triples. The BFS is written by hand (no third-party graph library in the core) with a deterministic tie-break, and is the from-scratch network-algorithm component of the toolkit. Every relation is **type-explicit**, meaning it maps to a fixed object type (`capital → city`, `currency → currency`, `country_in_continent → continent`, `city_in_country → country`, `borders → country`, `member_of → organization`, `nationality → country`, `headquartered_in → city`, `primary_language → language`, …). This lets the pipeline apply a single **answer-head type gate**. It parses the type the question asks for ("which **city** / **country** / **continent** / **currency** / …"). For head nouns it knows (country, city, continent, language, field, organization, currency, contribution), it refuses any answer whose type the matched relation cannot produce. Other nouns are not checked. "Which river is the capital of France?" returns Paris. So "which city is the currency of Japan?" returns "I don't know" rather than a currency, and "which continent is Paris in?" follows the real chain Paris → France → Europe rather than mistaking the country for a continent. `networkx` is used only to lay out the figure in the example script, never in the core.

4. **Answer assembly with provenance.** The pipeline classifies the question from light surface cues, links its entities and relation, runs the matching query, and returns an `Answer` carrying the text answer, the `question_type`, the linked entities and relation, the **provenance path** (the exact triples used), and a `confidence`. Answers are rendered through relation-specific natural-language templates (`capital → "The capital of X is Y"`, `country_in_continent → "X is located in Y"`, `nationality → "X was from Y"`, …), and "how-related" answers are rendered as **prose** ("Marie Curie was from Poland, and Poland is located in Europe"); the raw `-[relation]->` triple notation appears only in `Answer.path` and the demo's provenance section, never in the prose answer. Confidence is a documented heuristic — the entity-link score times the relation-link score for factoid / multi-hop questions, the entity-link score alone for "describe" queries — not a magic number. For two-hop answers the confidence is further multiplied by 0.8 (the country-of-origin chain leaves the entity score out), how-related answers use the lower of the two entity scores, and questions about several entities at once leave the entity scores out. When entity or relation linking fails, the pipeline returns a low-confidence `"I don't know …"` answer with an empty path. Every other answer is built from triples in the graph, but the linker can bind a longer name to a shorter entity ("New Mexico" to Mexico) or ignore part of the question. Check the printed entity and relation.

## Install

```bash
git clone https://github.com/khshalnuaimi/knowledge-graph-qa.git
cd knowledge-graph-qa
uv sync
```

`uv sync` creates the virtual environment and installs the core package (just NumPy). The extras are optional:

```bash
uv sync --extra embed   # sentence-transformers (real semantic embeddings)
uv sync --extra viz     # matplotlib + networkx (the graph figure)
uv sync --extra dev     # test + lint + type tooling (includes embed and viz)
```

Pass all the extras you want in a single `uv sync` command. A later sync removes any extras it does not name.

The default embedding model ([`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache-2.0) is downloaded on first use and is not included here.

## Quickstart

The bundled sample graph lives in the repo-root `data/` package, so the examples and the snippet below assume a **source checkout** (clone the repo and run from its root). The installed wheel ships only the `kg_qa` package — that is intentional, and matches how the sample data is treated as a demo fixture rather than shipped library state. To use the library on your own data after `pip`/`uv` install, build a `KnowledgeGraph` from your own triples (see [Data](#data)); you do not need the `data/` package for that.

```python
from kg_qa import KnowledgeGraph, answer_question, get_embedder
from data.sample_kg import ALIASES, load_sample_triples  # repo-root checkout

kg = KnowledgeGraph(load_sample_triples())

# get_embedder() uses sentence-transformers if installed (may download a model
# on first use) and the offline hashing fallback otherwise. For a guaranteed
# zero-download, fully-offline run, force the hashing backend:
embedder = get_embedder(prefer="hashing")

ans = answer_question(kg, "What is the capital of France?", embedder=embedder, aliases=ALIASES)
print(ans.answer)        # The capital of France is Paris.
print(ans.path)          # [Triple(subject='France', relation='capital', obj='Paris')]
print(ans.confidence)    # heuristic confidence in [0, 1]

ans = answer_question(kg, "How is Marie Curie related to Europe?", embedder=embedder, aliases=ALIASES)
print(ans.answer)
# Marie Curie connects to Europe in 2 steps:
# Marie Curie was from Poland, and Poland is located in Europe.
```

## Data

The repository bundles a small, **public-domain** knowledge graph in [`data/sample_kg.py`](data/sample_kg.py): 137 triples over 76 entities and 11 relations, covering world geography (capitals, currencies, continents, primary languages, country borders, and UN/EU membership), a handful of famous scientists (their field, best-known contribution, and nationality), and a few neutral international organizations (their headquarters city — the UN in New York City, UNESCO in Paris, the IOC in Lausanne, the ITU in Geneva, and the EU in Brussels, its *de facto main seat* — the EU's institutions are actually split across Brussels, Strasbourg, Luxembourg, and Frankfurt, so this models the principal seat, not a sole HQ). Every fact is common, widely-known public knowledge — real capitals, real currencies, real scientist fields, real organization headquarters — hand-written for this demo and spot-checked against public references. A few deliberate modelling choices keep the facts honest:

- **Containment is type-split**: `country_in_continent` (country → continent) and `city_in_country` (city → country), so a "which continent" query can never resolve to a country.
- **`borders` is stored symmetrically** (each pair is reciprocal — `A borders B` implies `B borders A`).
- **`primary_language`** (not "official language") names a principal language used in a country, which is defensible whether it is de jure official (France, Egypt, Canada, Belgium, Switzerland, …) or de facto / predominant (Japan, Mexico, the UK, the US); multi-language countries list each (Canada: English + French; Belgium: Dutch + French + German; Switzerland: German + French + Italian).
- **Newton's nationality is *England*** (he was born in 1643, before the 1707 union that formed Great Britain); `England` is a historical node and is intentionally *not* a UN member.

**Nothing is scraped from any dataset, and none of it carries a license restriction**, so the demo runs with zero external downloads.

The graph is a **single connected component** (a test asserts this): scientists attach to their countries via `nationality`; every *sovereign modern state* in the data is a `member_of` the United Nations (each really is a UN member state — `England` is the lone non-member, kept connected via its capital London and `country_in_continent`); and organizations attach through their headquarters cities' `city_in_country` links. So the United Nations node ties the European, North American, African, and Asian countries into one piece, and a "how is `<scientist>` related to `<continent>`?" or "how is `<country A>` related to `<country B>`?" question always has a real shortest path to find.

To run on your own facts, pass your own triples:

```python
from kg_qa import KnowledgeGraph, Triple, answer_question

triples = [Triple("Earth", "orbits", "Sun"), Triple("Moon", "orbits", "Earth")]
kg = KnowledgeGraph(triples)
ans = answer_question(kg, "How is the Moon related to the Sun?")
```

## Results

Running `uv run python examples/run_qa.py --backend hashing` loads the bundled graph, answers a curated battery of nine questions spanning every question type — factoid (1-hop), multi-hop chain (including a typed organization → headquarters-city → country chain), "how are X and Y related?" (shortest path), and "describe X" (neighborhood) — and for each prints the resolved entities and relation, the answer, the confidence, and the provenance path. It then draws the full graph with the answered shortest path highlighted and saves it to `examples/outputs/kg_subgraph.png` (a committed copy lives at `docs/assets/kg_subgraph.png`).

![The bundled knowledge graph; the shortest path answering "How is Marie Curie related to Europe?" highlighted in red](docs/assets/kg_subgraph.png)

### Example run

The output below is a verbatim run with the **deterministic offline hashing backend** (`--backend hashing`), so it reproduces exactly with zero downloads; only the final saved-figure path is shown repo-relative. The default `--backend auto` uses `sentence-transformers` (`all-MiniLM-L6-v2`) when installed — because relation/entity linking for these questions is lexical (exact / alias / cue-keyword), the **answers, relations, entities, and provenance paths are identical** on either backend; only the entity-link confidence scores (and the figure's node embeddings, if any) can differ when the semantic encoder is used. All nine questions resolve to the correct entities and relations. The answers read as natural English, with no raw relation labels or doubled periods. The multi-hop and "how-related" questions return their full two-edge provenance trails. A question returns an "I don't know" answer if its entity or relation cannot be linked or if it fails the type gate. The numbers are produced by the run, not asserted here — regenerate with the command above.

```text
Loaded knowledge graph: 137 triples, 76 entities, 11 relations.
Embedding backend: hashing.

Q: What is the capital of France?
   type       : factoid
   entities   : ['France']
   relation   : capital
   answer     : The capital of France is Paris.
   confidence : 0.770
   provenance :
       (France) -[capital]-> (Paris)

Q: What is the currency of Japan?
   type       : factoid
   entities   : ['Japan']
   relation   : currency
   answer     : The currency of Japan is Japanese yen.
   confidence : 0.780
   provenance :
       (Japan) -[currency]-> (Japanese yen)

Q: Which continent is Egypt located in?
   type       : factoid
   entities   : ['Egypt']
   relation   : country_in_continent
   answer     : Egypt is located in Africa.
   confidence : 0.790
   provenance :
       (Egypt) -[country_in_continent]-> (Africa)

Q: What is the capital of the USA?
   type       : factoid
   entities   : ['United States']
   relation   : capital
   answer     : The capital of United States is Washington, D.C.
   confidence : 0.770
   provenance :
       (United States) -[capital]-> (Washington, D.C.)

Q: What is the currency of the country Einstein is from?
   type       : multi_hop
   entities   : ['Albert Einstein']
   relation   : currency
   answer     : Via Germany (Albert Einstein's 1-hop link), the currency of Germany is Euro.
   confidence : 0.624
   provenance :
       (Albert Einstein) -[nationality]-> (Germany)
       (Germany) -[currency]-> (Euro)

Q: Which country is UNESCO headquartered in?
   type       : multi_hop
   entities   : ['UNESCO']
   relation   : headquartered_in
   answer     : UNESCO is headquartered in Paris, which is in France.
   confidence : 0.664
   provenance :
       (UNESCO) -[headquartered_in]-> (Paris)
       (Paris) -[city_in_country]-> (France)

Q: How is Marie Curie related to Europe?
   type       : relation
   entities   : ['Marie Curie', 'Europe']
   relation   : (none)
   answer     : Marie Curie connects to Europe in 2 steps: Marie Curie was from Poland, and Poland is located in Europe.
   confidence : 1.000
   provenance :
       (Marie Curie) -[nationality]-> (Poland)
       (Poland) -[country_in_continent]-> (Europe)

Q: What is the connection between Einstein and France?
   type       : relation
   entities   : ['Albert Einstein', 'France']
   relation   : (none)
   answer     : Albert Einstein connects to France in 2 steps: Albert Einstein was from Germany, and Germany borders France.
   confidence : 1.000
   provenance :
       (Albert Einstein) -[nationality]-> (Germany)
       (France) -[borders]-> (Germany)

Q: Tell me about Switzerland.
   type       : describe
   entities   : ['Switzerland']
   relation   : (none)
   answer     : Switzerland -- 12 facts: it borders France; it borders Germany; it borders Italy; its capital is Bern; it is located in Europe; its currency is Swiss franc; it is a member of United Nations; a primary language is French; a primary language is German; a primary language is Italian; Geneva is located in it; Lausanne is located in it.
   confidence : 1.000
   provenance :
       (Switzerland) -[borders]-> (France)
       (Switzerland) -[borders]-> (Germany)
       (Switzerland) -[borders]-> (Italy)
       (Switzerland) -[capital]-> (Bern)
       (Switzerland) -[country_in_continent]-> (Europe)
       (Switzerland) -[currency]-> (Swiss franc)
       (Switzerland) -[member_of]-> (United Nations)
       (Switzerland) -[primary_language]-> (French)
       (Switzerland) -[primary_language]-> (German)
       (Switzerland) -[primary_language]-> (Italian)
       (Geneva) -[city_in_country]-> (Switzerland)
       (Lausanne) -[city_in_country]-> (Switzerland)

Saved graph figure to examples/outputs/kg_subgraph.png
```

The pipeline returns an "I don't know" answer with an empty provenance path in three cases. (1) An out-of-vocabulary *entity* span such as *"What is the capital of Gotham?"* links no entity (`entities == []`). (2) A question about an *unsupported property* such as *"What is the population of France?"* or *"When was Einstein born?"* matches no relation cue. (3) A *type-wrong head* uses a head noun the gate knows to ask for an answer whose type the matched relation cannot produce. For example, *"Which city is the currency of Japan?"* asks for a city, but a currency is not a city. *"Which country is the capital of France?"* asks for a country, but a capital is not a country. In each case, the pipeline refuses to answer rather than returning a fact of the wrong type. The type gate also blocks chaining a *person* fact for an "of the country X is from" question that the graph cannot answer (e.g. *"What field is the country Einstein is from in?"* → "I don't know"). These checks do not catch every unanswerable question: *"What is the capital of New Mexico?"* returns the capital of Mexico, and *"Which nation is the currency of Japan?"* returns the currency. For entity linking the embeddings are only a fuzzy re-ranking backstop over lexically-grounded candidates, and relation linking does not use embeddings at all — which is why the offline hashing backend produces the same entities, relations, answers, and provenance as the semantic encoder.

## References

- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of EMNLP-IJCNLP 2019*, 3982–3992. https://doi.org/10.18653/v1/D19-1410

Breadth-first search and shortest paths are textbook material and need no citation.

## Citation

If you use this code, please cite it via the metadata in [`CITATION.cff`](CITATION.cff).

## License

MIT — see [`LICENSE`](LICENSE).

---

*An implementation of a knowledge-graph question-answering system, built from scratch during my PhD studies. The methods are standard and public — entity and relation linking, graph traversal, breadth-first shortest paths, and sentence embeddings (Reimers & Gurevych) — assembled here into a small, self-contained, fully-offline-capable toolkit.*
