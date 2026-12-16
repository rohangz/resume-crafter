"""Embedding backends behind a single interface.

The rest of the system only ever sees the `Embedder` protocol, so swapping
local embeddings for Voyage or OpenAI later is a one-line factory change in
`get_embedder` plus an env var -- no other file needs to change.
"""
from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns text into normalized vectors.

    Implementations MUST return L2-normalized vectors so the vector store can
    treat inner product and cosine similarity interchangeably.
    """

    @property
    def dim(self) -> int:
        """Dimensionality of the vectors this embedder produces."""
        ...

    @property
    def name(self) -> str:
        """Stable identifier, e.g. 'local:all-MiniLM-L6-v2'. Used to detect when
        the index was built with a different model and must be rebuilt."""
        ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts. Order of the output matches the input."""
        ...


class LocalEmbedder:
    """On-device embeddings via sentence-transformers. Nothing leaves the machine."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        # Imported lazily so the package imports fast and the heavy ML stack is
        # only loaded when embeddings are actually needed.
        from sentence_transformers import SentenceTransformer

        self._model_name = model_name
        self._model = SentenceTransformer(model_name)
        # Method was renamed get_sentence_embedding_dimension -> get_embedding_dimension;
        # support both so we work across sentence-transformers versions.
        get_dim = getattr(
            self._model, "get_embedding_dimension", None
        ) or self._model.get_sentence_embedding_dimension
        self._dim = int(get_dim())

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return f"local:{self._model_name}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._model.encode(
            list(texts),
            normalize_embeddings=True,  # keep vectors unit-length for cosine
            convert_to_numpy=True,
        )
        return vecs.tolist()


class VoyageEmbedder:
    """Voyage AI embeddings (Anthropic's recommended provider). Sends text to the
    Voyage API; set VOYAGE_API_KEY. Provided as a ready swap-in, not the default."""

    def __init__(self, model_name: str = "voyage-3") -> None:
        import voyageai

        self._model_name = model_name
        self._client = voyageai.Client()
        # Voyage dims are model-specific; voyage-3 is 1024.
        self._dim = {"voyage-3": 1024, "voyage-3-lite": 512}.get(model_name, 1024)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return f"voyage:{self._model_name}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        result = self._client.embed(list(texts), model=self._model_name)
        return result.embeddings


class OpenAIEmbedder:
    """OpenAI embeddings. Sends text to the OpenAI API; set OPENAI_API_KEY.
    Provided as a ready swap-in, not the default."""

    def __init__(self, model_name: str = "text-embedding-3-small") -> None:
        from openai import OpenAI

        self._model_name = model_name
        self._client = OpenAI()
        self._dim = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
        }.get(model_name, 1536)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return f"openai:{self._model_name}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.embeddings.create(input=list(texts), model=self._model_name)
        return [d.embedding for d in resp.data]


def get_embedder(backend: str, model_name: str) -> Embedder:
    """Factory: the one place that maps a backend name to a concrete class."""
    backend = backend.lower().strip()
    if backend == "local":
        return LocalEmbedder(model_name)
    if backend == "voyage":
        return VoyageEmbedder(model_name if model_name.startswith("voyage") else "voyage-3")
    if backend == "openai":
        return OpenAIEmbedder(
            model_name if model_name.startswith("text-embedding") else "text-embedding-3-small"
        )
    raise ValueError(f"Unknown embedder backend: {backend!r} (expected local|voyage|openai)")
