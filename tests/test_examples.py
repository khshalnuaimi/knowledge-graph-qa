"""Tests for the example runner's optional-figure robustness."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from data.sample_kg import ALIASES, load_sample_triples
from examples import run_qa  # repo root on sys.path via conftest

from kg_qa import KnowledgeGraph, answer_question
from kg_qa.embeddings import HashingEmbedder

# The figure step needs matplotlib + networkx (the `viz` extra). Skip if absent.
_HAS_VIZ = (
    importlib.util.find_spec("matplotlib") is not None
    and importlib.util.find_spec("networkx") is not None
)


def _highlight_answer():
    kg = KnowledgeGraph(load_sample_triples())
    emb = HashingEmbedder(dim=256, seed=0)
    ans = answer_question(
        kg, "How is Marie Curie related to Europe?", embedder=emb, aliases=ALIASES
    )
    return kg, ans


@pytest.mark.skipif(not _HAS_VIZ, reason="viz extra (matplotlib/networkx) absent")
def test_save_subgraph_succeeds_when_writable(tmp_path: Path):
    kg, ans = _highlight_answer()
    out = tmp_path / "fig.png"
    assert run_qa.save_subgraph(kg, ans, out) is True
    assert out.exists() and out.stat().st_size > 0


@pytest.mark.skipif(not _HAS_VIZ, reason="viz extra (matplotlib/networkx) absent")
def test_save_subgraph_degrades_gracefully_on_oserror(monkeypatch, tmp_path: Path):
    # SHOULD-FIX 2: a matplotlib runtime OSError (e.g. read-only cache/font dir)
    # during the optional figure step must NOT crash -- save_subgraph returns
    # False so the demo's textual output is preserved.
    import matplotlib.figure

    def _raise(*_args, **_kwargs):
        raise OSError("simulated read-only cache dir")

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _raise)
    kg, ans = _highlight_answer()
    # Must return False, not raise.
    assert run_qa.save_subgraph(kg, ans, tmp_path / "fig.png") is False


def test_save_subgraph_degrades_gracefully_on_import_time_oserror(
    monkeypatch, tmp_path: Path
):
    # BLOCKER 2: matplotlib's IMPORT can raise OSError (read-only cache dir).
    # save_subgraph must catch it at the import block -> False, never raise,
    # so the demo's textual output exits cleanly even when the figure can't load.
    import builtins

    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise OSError("Matplotlib requires access to a writable cache directory")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    kg, ans = _highlight_answer()
    assert run_qa.save_subgraph(kg, ans, tmp_path / "fig.png") is False
