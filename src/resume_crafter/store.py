"""Persistent local vector store (Chroma) wrapping an `Embedder`.

Chroma is the vector database; our own `Embedder` computes the vectors and we
hand Chroma precomputed embeddings. That keeps the embedding interface the
single source of truth (Chroma never silently embeds with a different model).

A sidecar manifest records which embedder built the index, so the server can
warn you if the index was built with a model different from the one now loaded
(dimensions and geometry wouldn't match -> meaningless results).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from .chunking import Chunk
from .embeddings import Embedder


def infer_section(heading: str) -> str:
    """Classify a chunk into a resume section from its heading, so build_resume
    can return Summary / Skills / Experience separately for a JD."""
    h = (heading or "").lower()
    if "skill" in h:
        return "skills"
    if any(w in h for w in ("summary", "profile", "objective", "about")):
        return "summary"
    if "education" in h:
        return "education"
    if "project" in h:
        return "projects"
    if "contact" in h or "header" in h:
        return "contact"
    return "experience"


def _meta(c: Chunk) -> dict:
    return {
        "source": c.source,
        "heading": c.heading,
        "raw": c.raw,
        "section": infer_section(c.heading),
    }


class VectorStore:
    def __init__(self, index_dir: Path, collection: str, embedder: Embedder) -> None:
        import chromadb

        self._index_dir = index_dir
        self._collection_name = collection
        self._embedder = embedder
        index_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(index_dir))
        self._col = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    @property
    def _manifest_path(self) -> Path:
        return self._index_dir / "manifest.json"

    def read_manifest(self) -> dict:
        if self._manifest_path.exists():
            return json.loads(self._manifest_path.read_text(encoding="utf-8"))
        return {}

    def _write_manifest(self, chunk_count: int) -> None:
        self._manifest_path.write_text(
            json.dumps(
                {
                    "embedder": self._embedder.name,
                    "dim": self._embedder.dim,
                    "chunks": chunk_count,
                    "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def embedder_matches(self) -> bool:
        """True if the on-disk index was built with the currently loaded embedder."""
        m = self.read_manifest()
        return m.get("embedder") == self._embedder.name if m else True

    def count(self) -> int:
        return self._col.count()

    def rebuild(self, chunks: list[Chunk]) -> int:
        """Drop the collection and re-index every chunk from scratch.

        Full rebuild (not incremental) because the corpus is tiny and this
        guarantees deleted/edited facts never linger in the index.
        """
        self._client.delete_collection(self._collection_name)
        self._col = self._client.get_or_create_collection(
            name=self._collection_name, metadata={"hnsw:space": "cosine"}
        )
        if chunks:
            # De-duplicate ids (identical bullets under the same heading collapse).
            seen: dict[str, Chunk] = {}
            for c in chunks:
                seen[c.id] = c
            unique = list(seen.values())
            embeddings = self._embedder.embed([c.text for c in unique])
            self._col.add(
                ids=[c.id for c in unique],
                embeddings=embeddings,
                documents=[c.text for c in unique],
                metadatas=[_meta(c) for c in unique],
            )
            count = len(unique)
        else:
            count = 0
        self._write_manifest(count)
        return count

    def add(self, chunks: list[Chunk]) -> int:
        """Incrementally upsert chunks into the collection (the pipeline path).

        Uses upsert so re-feeding the same fact (same id) updates rather than
        duplicates. Unlike rebuild(), this never drops existing data.
        """
        if not chunks:
            return 0
        seen: dict[str, Chunk] = {c.id: c for c in chunks}
        unique = list(seen.values())
        embeddings = self._embedder.embed([c.text for c in unique])
        self._col.upsert(
            ids=[c.id for c in unique],
            embeddings=embeddings,
            documents=[c.text for c in unique],
            metadatas=[_meta(c) for c in unique],
        )
        self._write_manifest(self._col.count())
        return len(unique)

    def search(self, query: str, k: int = 5, where: dict | None = None) -> list[dict]:
        if self._col.count() == 0:
            return []
        vec = self._embedder.embed([query])[0]
        res = self._col.query(
            query_embeddings=[vec],
            n_results=min(k, self._col.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        out: list[dict] = []
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            out.append(
                {
                    "id": cid,
                    "text": doc,
                    "source": meta.get("source", ""),
                    "heading": meta.get("heading", ""),
                    "raw": meta.get("raw", doc),
                    # Chroma returns cosine distance; similarity = 1 - distance.
                    "score": round(1.0 - float(dist), 4),
                }
            )
        return out

    def get_by_section(self, section: str) -> list[dict]:
        """Return every chunk in a section (e.g. all 'skills' or the 'summary').
        Used to hand the calling model whole sections, not just JD-ranked hits."""
        res = self._col.get(where={"section": section}, include=["documents", "metadatas"])
        out = []
        for cid, doc, meta in zip(
            res.get("ids", []), res.get("documents", []), res.get("metadatas", [])
        ):
            out.append(
                {
                    "id": cid,
                    "text": doc,
                    "source": meta.get("source", ""),
                    "heading": meta.get("heading", ""),
                    "raw": meta.get("raw", doc),
                }
            )
        return out

    def get(self, chunk_id: str) -> dict | None:
        res = self._col.get(ids=[chunk_id], include=["documents", "metadatas"])
        ids = res.get("ids", [])
        if not ids:
            return None
        meta = res.get("metadatas", [{}])[0]
        return {
            "id": ids[0],
            "text": res.get("documents", [""])[0],
            "source": meta.get("source", ""),
            "heading": meta.get("heading", ""),
            "raw": meta.get("raw", ""),
        }
