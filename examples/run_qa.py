"""Run the knowledge-graph QA pipeline on the bundled public-domain graph.

By default it loads the bundled graph and answers a curated battery of example
questions spanning every question type (factoid, multi-hop, "how related?", and
"describe"). For each it prints the resolved entities and relation, the answer,
and the provenance path (the triples used). It also draws the graph -- or the
shortest-path subgraph for one answered relational question -- and saves the
figure.

If ``sentence-transformers`` is installed it is used automatically; otherwise the
deterministic hashing embedder keeps the demo fully offline. The demo questions
are phrased so entity/relation linking resolves via exact / alias / keyword
matching regardless of backend, so the answers are correct either way.

Examples
--------
    # Bundled graph, full battery, save the subgraph figure.
    uv run python examples/run_qa.py

    # Ask one ad-hoc question.
    uv run python examples/run_qa.py --question "What is the capital of Japan?"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the repo-root `data` package importable when run from a checkout.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kg_qa import (  # noqa: E402
    Answer,
    KnowledgeGraph,
    answer_question,
    get_embedder,
    sentence_transformers_available,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
ASSET_PATH = REPO_ROOT / "docs" / "assets" / "kg_subgraph.png"

# A curated battery spanning every question type.
BATTERY: list[str] = [
    "What is the capital of France?",  # factoid
    "What is the currency of Japan?",  # factoid
    "Which continent is Egypt located in?",  # factoid (alias-free)
    "What is the capital of the USA?",  # factoid via alias
    "What is the currency of the country Einstein is from?",  # multi-hop chain
    "Which country is UNESCO headquartered in?",  # multi-hop (org -> city -> country)
    "How is Marie Curie related to Europe?",  # relation / shortest path
    "What is the connection between Einstein and France?",  # relation / path
    "Tell me about Switzerland.",  # describe / neighborhood
]


def print_answer(ans: Answer) -> None:
    """Pretty-print one answer with its resolved symbols and provenance."""
    print(f"Q: {ans.question}")
    print(f"   type       : {ans.question_type}")
    print(f"   entities   : {ans.entities if ans.entities else '(none)'}")
    print(f"   relation   : {ans.relation if ans.relation else '(none)'}")
    print(f"   answer     : {ans.answer}")
    print(f"   confidence : {ans.confidence:.3f}")
    if ans.path:
        print("   provenance :")
        for triple in ans.path:
            print(f"       {triple}")
    else:
        print("   provenance : (none)")
    print()


def save_subgraph(kg: KnowledgeGraph, highlight: Answer, out_path: Path) -> bool:
    """Draw the graph and highlight one answered shortest path.

    Returns ``False`` (so the caller prints an install/skip hint) when the
    figure cannot be produced -- the optional ``viz`` extra is missing, OR a
    matplotlib runtime error occurs (e.g. a read-only font/cache dir raises
    ``OSError``). The figure is strictly optional, so it must never crash the
    demo's textual output; any failure degrades to a graceful skip.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import networkx as nx
    except (ImportError, OSError):
        # ImportError: the optional `viz` extra is not installed.
        # OSError: matplotlib import itself can fail on a read-only cache/config
        # dir ("Matplotlib requires access to a writable cache directory"). Both
        # degrade to a graceful figure-skip -- the demo's text must not crash.
        return False

    try:
        graph = nx.DiGraph()
        for triple in kg.triples:
            graph.add_edge(triple.subject, triple.obj, label=triple.relation)

        # Edges on the highlighted shortest path.
        path_edges = {(t.subject, t.obj) for t in highlight.path}
        path_nodes = set(highlight.entities)
        for t in highlight.path:
            path_nodes.add(t.subject)
            path_nodes.add(t.obj)

        pos = nx.spring_layout(graph, seed=0, k=0.9, iterations=200)

        fig, ax = plt.subplots(figsize=(14, 11))
        node_colors = [
            "#ff7f0e" if n in path_nodes else "#9ecae1" for n in graph.nodes()
        ]
        nx.draw_networkx_nodes(
            graph, pos, node_color=node_colors, node_size=900, alpha=0.9, ax=ax
        )
        nx.draw_networkx_edges(
            graph, pos, edge_color="#cccccc", width=1.0, arrows=True,
            arrowsize=10, ax=ax,
        )
        if path_edges:
            nx.draw_networkx_edges(
                graph, pos, edgelist=sorted(path_edges), edge_color="#d62728",
                width=2.8, arrows=True, arrowsize=16, ax=ax,
            )
        nx.draw_networkx_labels(graph, pos, font_size=7, ax=ax)
        edge_labels = nx.get_edge_attributes(graph, "label")
        nx.draw_networkx_edge_labels(
            graph, pos, edge_labels=edge_labels, font_size=5,
            font_color="#555555", ax=ax,
        )
        ax.set_title(
            "Bundled knowledge graph -- highlighted: shortest path for "
            f"{highlight.question!r}"
        )
        ax.axis("off")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    except Exception:  # noqa: BLE001 - optional figure must never crash the demo
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Ask one ad-hoc question instead of the curated battery.",
    )
    parser.add_argument(
        "--figure",
        type=Path,
        default=OUTPUT_DIR / "kg_subgraph.png",
        help="Where to save the graph figure.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "hashing", "sentence-transformers"],
        default="auto",
        help=(
            "Embedding backend. 'auto' (default) uses sentence-transformers if "
            "installed (may download a model), else the offline hashing "
            "fallback. 'hashing' forces the deterministic offline backend for a "
            "fully reproducible run with zero downloads."
        ),
    )
    args = parser.parse_args()

    from data.sample_kg import ALIASES, load_sample_triples

    kg = KnowledgeGraph(load_sample_triples())
    if args.backend == "auto":
        backend = (
            "sentence-transformers"
            if sentence_transformers_available()
            else "hashing"
        )
    else:
        backend = args.backend
    print(
        f"Loaded knowledge graph: {len(kg)} triples, "
        f"{len(kg.entities)} entities, {len(kg.relations)} relations."
    )
    print(f"Embedding backend: {backend}.")
    if backend == "hashing" and args.backend == "auto":
        print(
            "  (sentence-transformers not installed -- using the deterministic "
            "offline fallback. Install with: uv sync --extra embed)"
        )
    print()

    prefer = "auto" if args.backend == "auto" else backend
    embedder = get_embedder(prefer=prefer)

    if args.question is not None:
        ans = answer_question(kg, args.question, embedder=embedder, aliases=ALIASES)
        print_answer(ans)
        return

    answers = [
        answer_question(kg, q, embedder=embedder, aliases=ALIASES) for q in BATTERY
    ]
    for ans in answers:
        print_answer(ans)

    # Highlight the first relational answer that found a real path.
    highlight = next(
        (a for a in answers if a.question_type == "relation" and a.path),
        answers[0],
    )
    if save_subgraph(kg, highlight, args.figure):
        print(f"Saved graph figure to {args.figure}")
    else:
        print(
            "matplotlib/networkx not installed -- skipped the figure "
            "(install with: uv sync --extra viz)"
        )


if __name__ == "__main__":
    main()
