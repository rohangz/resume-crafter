"""Central configuration, overridable by environment variables.

Keeping paths and backend choices here (rather than scattered) means the MCP
server and the ingest CLI always agree on where the profile and the index live.
"""
from __future__ import annotations

import os
from pathlib import Path

# Disable ChromaDB's anonymous telemetry. Besides the privacy win for a tool
# holding career data, its background thread otherwise keeps the process alive
# at exit. Set before chromadb is imported anywhere.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# Project root = two levels up from this file (src/resume_crafter/config.py -> project).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_path(var: str, default: Path) -> Path:
    val = os.environ.get(var)
    return Path(val).expanduser().resolve() if val else default


# Where you keep your career facts as plain .md / .txt files. Edit these freely;
# re-run ingest to re-index.
PROFILE_DIR: Path = _env_path("RESUME_CRAFTER_PROFILE_DIR", _PROJECT_ROOT / "profile")

# Where the persistent vector index lives on disk.
INDEX_DIR: Path = _env_path("RESUME_CRAFTER_INDEX_DIR", _PROJECT_ROOT / ".index")

# Append-only log of everything the pipeline ingests, so the vector DB can be
# rebuilt (e.g. after switching embedding models). Pipeline-managed, not hand-edited.
FEED_PATH: Path = _env_path("RESUME_CRAFTER_FEED_PATH", _PROJECT_ROOT / "data" / "feed.jsonl")

# Which embedding backend to use: "local" (default, on-device), "voyage", "openai".
EMBEDDER: str = os.environ.get("RESUME_CRAFTER_EMBEDDER", "local")

# Model name for the chosen backend.
EMBEDDER_MODEL: str = os.environ.get(
    "RESUME_CRAFTER_EMBEDDER_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

COLLECTION_NAME = "career"
