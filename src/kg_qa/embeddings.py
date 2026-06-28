"""Embed short texts into dense vectors and derive cosine distances.

Two backends are provided behind one interface:

- :class:`SentenceTransformerEmbedder` wraps the ``sentence-transformers``
  library (default model ``all-MiniLM-L6-v2``). It is the right choice for real
  semantic quality but pulls in a heavy optional dependency, so it is gated: the
  import happens lazily and raises a clear error if the extra is not installed.
- :class:`HashingEmbedder` is a deterministic, dependency-free fallback. It maps
  token hashes into a fixed number of buckets (a signed hashing trick) and
  L2-normalizes the result. The vectors are not semantically meaningful, but the
  pipeline runs fully offline and reproducibly, which is what the bundled demo
  needs when ``sentence-transformers`` is absent.

Use :func:`get_embedder` to pick a backend automatically: real embeddings when
available, the hashing fallback otherwise.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "Embedder",
    "SentenceTransformerEmbedder",
    "HashingEmbedder",
    "get_embedder",
    "encode_one",
    "sentence_transformers_available",
    "cosine_similarity_matrix",
    "cosine_distance_matrix",
]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns a sequence of texts into a 2-D embedding array."""

    def encode(self, texts: Sequence[str]) -> NDArray[np.float64]:
        """Return an ``(len(texts), dim)`` array of embeddings."""
        ...


def sentence_transformers_available() -> bool:
    """Return ``True`` if the ``sentence-transformers`` extra is importable."""
    import importlib.util

    return importlib.util.find_spec("sentence_transformers") is not None


class SentenceTransformerEmbedder:
    """Embed text with a ``sentence-transformers`` model.

    Parameters
    ----------
    model_name : str, default "all-MiniLM-L6-v2"
        Any model id understood by ``sentence-transformers``. The default is a
        small, fast, general-purpose sentence encoder.
    normalize : bool, default True
        L2-normalize embeddings so dot products equal cosine similarities.

    Raises
    ------
    ImportError
        If ``sentence-transformers`` is not installed. Install it with the
        ``embed`` extra: ``uv sync --extra embed``.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        *,
        normalize: bool = True,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised only without extra
            raise ImportError(
                "SentenceTransformerEmbedder requires the 'embed' extra. "
                "Install it with: uv sync --extra embed"
            ) from exc
        self.model_name = model_name
        self.normalize = normalize
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> NDArray[np.float64]:
        """Embed ``texts`` into an ``(n, dim)`` float array."""
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float64)


class HashingEmbedder:
    """Deterministic, dependency-free embedding via the hashing trick.

    Each text is lowercased and tokenized; every token is hashed to a bucket in
    ``[0, dim)`` with a sign, and counts are accumulated into that bucket. The
    vector is then L2-normalized. The mapping is fixed by ``seed`` and uses a
    stable cryptographic hash, so embeddings are reproducible across runs and
    machines (unlike Python's salted ``hash``).

    This backend exists so the full pipeline runs offline without downloading a
    model. The vectors capture lexical overlap only, not deep semantics.

    Parameters
    ----------
    dim : int, default 256
        Embedding dimension (number of hash buckets).
    seed : int, default 0
        Salt mixed into the token hash, for reproducible but configurable maps.
    """

    def __init__(self, dim: int = 256, *, seed: int = 0) -> None:
        if dim < 1:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.seed = seed

    def _hashes(self, token: str) -> tuple[int, float]:
        """Return ``(bucket, sign)`` for a token using a stable hash."""
        digest = hashlib.blake2b(
            f"{self.seed}:{token}".encode(), digest_size=8
        ).digest()
        value = int.from_bytes(digest, "big")
        bucket = value % self.dim
        sign = 1.0 if (value // self.dim) % 2 == 0 else -1.0
        return bucket, sign

    def encode(self, texts: Sequence[str]) -> NDArray[np.float64]:
        """Embed ``texts`` into an ``(n, dim)`` L2-normalized float array."""
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row, text in enumerate(texts):
            for token in _TOKEN_RE.findall(text.lower()):
                bucket, sign = self._hashes(token)
                out[row, bucket] += sign
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return out / norms


def get_embedder(
    *,
    prefer: str = "auto",
    model_name: str = "all-MiniLM-L6-v2",
    dim: int = 256,
    seed: int = 0,
) -> Embedder:
    """Pick an embedding backend.

    Parameters
    ----------
    prefer : {"auto", "sentence-transformers", "hashing"}, default "auto"
        ``"auto"`` uses ``sentence-transformers`` if installed and falls back to
        the hashing backend otherwise. The explicit names force a backend.
    model_name : str, default "all-MiniLM-L6-v2"
        Model id for the sentence-transformers backend.
    dim : int, default 256
        Dimension for the hashing backend.
    seed : int, default 0
        Seed for the hashing backend.

    Returns
    -------
    Embedder
        A ready-to-use embedder.

    Raises
    ------
    ValueError
        If ``prefer`` is not a recognized option.
    ImportError
        If ``prefer="sentence-transformers"`` but the extra is not installed.
    """
    if prefer == "hashing":
        return HashingEmbedder(dim=dim, seed=seed)
    if prefer == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name=model_name)
    if prefer == "auto":
        if sentence_transformers_available():
            return SentenceTransformerEmbedder(model_name=model_name)
        return HashingEmbedder(dim=dim, seed=seed)
    raise ValueError(
        "prefer must be 'auto', 'sentence-transformers', or 'hashing'; "
        f"got {prefer!r}"
    )


def encode_one(embedder: Embedder, text: str) -> NDArray[np.float64]:
    """Embed a single text and return its 1-D vector.

    A thin convenience wrapper around ``embedder.encode([text])[0]`` for the
    common case of embedding one string (a question or a query).

    Parameters
    ----------
    embedder : Embedder
        Any backend implementing the :class:`Embedder` protocol.
    text : str
        The text to embed.

    Returns
    -------
    numpy.ndarray
        A 1-D ``(dim,)`` embedding vector.
    """
    return embedder.encode([text])[0]


def cosine_similarity_matrix(embeddings: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pairwise cosine similarity between rows of ``embeddings``.

    Parameters
    ----------
    embeddings : numpy.ndarray
        ``(n, dim)`` array of row vectors.

    Returns
    -------
    numpy.ndarray
        ``(n, n)`` symmetric similarity matrix with values in ``[-1, 1]`` and a
        unit diagonal. A zero-vector row is treated as orthogonal to every other
        row (cross-similarity ``0``); its own diagonal entry is forced to ``1``
        so the diagonal is uniformly unit.
    """
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("embeddings must be a 2-D array")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    safe = norms.copy()
    safe[safe == 0.0] = 1.0
    unit = x / safe
    sim = unit @ unit.T
    np.clip(sim, -1.0, 1.0, out=sim)
    np.fill_diagonal(sim, 1.0)
    return sim


def cosine_distance_matrix(embeddings: NDArray[np.float64]) -> NDArray[np.float64]:
    """Cosine *distance* matrix, ``1 - cosine_similarity``.

    Parameters
    ----------
    embeddings : numpy.ndarray
        ``(n, dim)`` array of row vectors.

    Returns
    -------
    numpy.ndarray
        ``(n, n)`` symmetric distance matrix with values in ``[0, 2]`` and an
        exactly-zero diagonal.
    """
    dist = 1.0 - cosine_similarity_matrix(embeddings)
    np.fill_diagonal(dist, 0.0)
    np.clip(dist, 0.0, 2.0, out=dist)
    return dist
