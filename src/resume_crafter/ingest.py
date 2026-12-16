"""Ingest CLI: read your profile files, chunk them, and (re)build the index.

Run this once after editing anything in the profile/ folder:

    resume-crafter-ingest
    # or: python -m resume_crafter.ingest
"""
from __future__ import annotations

import sys

from . import config
from .chunking import load_profile
from .embeddings import get_embedder
from .store import VectorStore


def run() -> int:
    print(f"Profile dir : {config.PROFILE_DIR}")
    print(f"Index dir   : {config.INDEX_DIR}")
    print(f"Embedder    : {config.EMBEDDER} ({config.EMBEDDER_MODEL})")

    chunks, raw_files = load_profile(config.PROFILE_DIR)
    if not raw_files:
        print(
            f"\nNo .md/.txt files found in {config.PROFILE_DIR}.\n"
            "Add your career facts there (see examples/example-profile.md) and re-run.",
            file=sys.stderr,
        )
        return 1

    print(f"\nLoaded {len(raw_files)} file(s), {len(chunks)} chunk(s). Embedding...")
    embedder = get_embedder(config.EMBEDDER, config.EMBEDDER_MODEL)
    store = VectorStore(config.INDEX_DIR, config.COLLECTION_NAME, embedder)
    n = store.rebuild(chunks)
    print(f"Indexed {n} chunk(s) with embedder '{embedder.name}' (dim {embedder.dim}).")
    print("Done. Start the MCP server with: resume-crafter")
    return 0


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
