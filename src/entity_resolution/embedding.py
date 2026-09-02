"""Embedding providers.

The workflow depends on a narrow port -- ``embed(texts) -> vectors`` -- so the
choice of model is a deployment decision, not an architectural one.

Two implementations ship here:

``HashingEmbedder``
    The default. Character n-gram hashing into a fixed-width unit vector. No
    network, no key, no dependency, and byte-identical across machines and
    Python versions. It carries real lexical signal, so the bundled demo
    genuinely clusters rather than replaying a canned answer -- but it knows
    nothing about the world, so "IBM" and "International Business Machines"
    stay apart under it.

``OpenAIEmbedder``
    A thin adapter for a real semantic model. Swapping it in changes recall
    quality and cost; it changes nothing else in the workflow.

Making the offline provider the default is what lets a reader clone the repo
and watch the loop close before deciding whether the idea is worth an API key.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Protocol, Sequence

Vector = tuple[float, ...]


class EmbeddingProvider(Protocol):
    """Maps text to unit-length vectors of a fixed dimension."""

    dimensions: int

    def embed(self, texts: Sequence[str]) -> list[Vector]: ...


def cosine(left: Vector, right: Vector) -> float:
    """Cosine similarity for unit vectors, clamped to [-1.0, 1.0].

    Providers return normalized vectors, so this is a plain dot product. The
    clamp guards against float error pushing an identical pair fractionally
    above 1.0, which would otherwise let a similarity slip past a `>= 1.0`
    style assertion in a caller.
    """
    total = sum(a * b for a, b in zip(left, right))
    return max(-1.0, min(1.0, total))


def centroid(vectors: Sequence[Vector]) -> Vector:
    """Unit-length mean of a set of vectors.

    A golden record stores the centroid of every alias that has ever mapped to
    it, so recall improves as a record accumulates spellings rather than being
    pinned to whichever alias happened to be seen first.
    """
    if not vectors:
        raise ValueError("centroid of an empty set is undefined")
    width = len(vectors[0])
    summed = [0.0] * width
    for vector in vectors:
        if len(vector) != width:
            raise ValueError("cannot average vectors of differing dimension")
        for index, value in enumerate(vector):
            summed[index] += value
    return _unit(summed)


def _unit(values: list[float]) -> Vector:
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        return tuple(values)
    return tuple(value / norm for value in values)


def _ngrams(text: str, sizes: Iterable[int]) -> list[str]:
    padded = f" {text} "
    grams: list[str] = []
    for size in sizes:
        if len(padded) < size:
            continue
        grams.extend(padded[i : i + size] for i in range(len(padded) - size + 1))
    return grams


class HashingEmbedder:
    """Deterministic character n-gram embedder. No network, no dependencies.

    Uses SHA-256 rather than :func:`hash` because Python salts string hashing
    per process: with the builtin, two runs of the same input would produce
    different vectors and the golden store would never register a hit.
    """

    def __init__(self, dimensions: int = 256, sizes: Sequence[int] = (2, 3, 4)) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8")
        self.dimensions = dimensions
        self.sizes = tuple(sizes)

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> Vector:
        buckets = [0.0] * self.dimensions
        grams = _ngrams(text.casefold(), self.sizes)
        if not grams:
            return tuple(buckets)
        for gram in grams:
            digest = hashlib.sha256(gram.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            # The sign bit spreads collisions in both directions, so two
            # unrelated n-grams landing in one bucket tend to cancel instead
            # of compounding into false similarity.
            sign = 1.0 if digest[4] & 1 else -1.0
            buckets[index] += sign
        return _unit(buckets)


class OpenAIEmbedder:
    """Adapter for a hosted embedding model.

    Imported lazily so the package keeps zero required dependencies and the
    offline path never pays for an import it will not use.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        client: object | None = None,
        dimensions: int = 1536,
        batch_size: int = 256,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self._client = client

    def _ensure_client(self) -> object:
        if self._client is None:
            from openai import OpenAI  # imported lazily, see class docstring

            self._client = OpenAI()
        return self._client

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        client = self._ensure_client()
        vectors: list[Vector] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            response = client.embeddings.create(model=self.model, input=batch)  # type: ignore[attr-defined]
            vectors.extend(_unit(list(item.embedding)) for item in response.data)
        return vectors


class CountingEmbedder:
    """Wraps a provider and counts how many texts were actually embedded.

    Embedding calls are the second-largest cost in a warm run, so the workflow
    reports them alongside judge calls.
    """

    def __init__(self, inner: EmbeddingProvider) -> None:
        self.inner = inner
        self.dimensions = inner.dimensions
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        self.calls += len(texts)
        return self.inner.embed(texts)
