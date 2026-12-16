"""Ingestion pipeline: feed experience/summary/skills text, it lands in the vector DB.

Two ways in, one pipeline:
  - add_experience(text, source)  -> used by the MCP `add_experience` tool
  - `resume-crafter-add` CLI       -> pipe a file or text from the shell

Each call: chunk the text, embed it, upsert into Chroma, and append the raw input
to an append-only feed log (config.FEED_PATH) so the DB is rebuildable later.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from . import config
from .chunking import chunk_markdown
from .embeddings import get_embedder
from .store import VectorStore


def _append_feed(text: str, source: str) -> None:
    config.FEED_PATH.parent.mkdir(parents=True, exist_ok=True)
    with config.FEED_PATH.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": source, "text": text}
            )
            + "\n"
        )


def add_experience(text: str, source: str = "feed", store: VectorStore | None = None) -> dict:
    """Feed one piece of career data into the vector DB.

    `text` may be plain text or markdown; headings/bullets improve how it chunks
    and which resume section (summary/skills/experience) it is tagged as. Returns
    a small summary dict. Pass an existing `store` to reuse a loaded index (the
    MCP server does this so new data is queryable immediately).
    """
    text = (text or "").strip()
    if not text:
        return {"added": 0, "note": "empty input, nothing ingested"}

    chunks = chunk_markdown(text, source)
    if store is None:
        embedder = get_embedder(config.EMBEDDER, config.EMBEDDER_MODEL)
        store = VectorStore(config.INDEX_DIR, config.COLLECTION_NAME, embedder)
    n = store.add(chunks)
    _append_feed(text, source)
    return {"added": n, "total_chunks": store.count(), "source": source}


def run(argv: list[str]) -> int:
    # Usage: resume-crafter-add [--source LABEL] [FILE]   (no FILE => read stdin)
    source = "feed"
    args = list(argv)
    if "--source" in args:
        i = args.index("--source")
        try:
            source = args[i + 1]
            del args[i : i + 2]
        except IndexError:
            print("error: --source needs a value", file=sys.stderr)
            return 2

    if args:
        text = Path(args[0]).read_text(encoding="utf-8")
        source = source if source != "feed" else args[0]
    else:
        text = sys.stdin.read()

    result = add_experience(text, source)
    print(json.dumps(result))
    return 0


def main() -> None:
    raise SystemExit(run(sys.argv[1:]))


if __name__ == "__main__":
    main()
