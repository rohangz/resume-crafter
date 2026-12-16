"""The MCP server: the single source of truth any agent must pull from.

Connect this to Claude Desktop or ChatGPT Desktop (stdio). The connected agent
writes the resume; this server only hands back *your real, stored facts*. The
tool descriptions below are the anti-fabrication contract -- they tell the agent,
every time, to rephrase only and never invent.

Run:  resume-crafter   (or: python -m resume_crafter.server)
"""
from __future__ import annotations

from functools import lru_cache

from mcp.server.mcpserver import MCPServer  # mcp 2.x (formerly FastMCP)

from . import config
from .chunking import load_profile
from .embeddings import get_embedder
from .store import VectorStore

mcp = MCPServer("resume-crafter")

# The rule the agent must follow, repeated in each tool result so it stays in
# the model's immediate context at the moment it drafts.
_GROUNDING_RULE = (
    "GROUNDING RULE: Build resume lines ONLY from the facts returned below. "
    "Rephrase freely, but never add a number, employer, title, tool, date, or "
    "claim that is not present here. If the job needs something absent from "
    "these facts, report it as a GAP instead of inventing it."
)


@lru_cache(maxsize=1)
def _store() -> VectorStore:
    embedder = get_embedder(config.EMBEDDER, config.EMBEDDER_MODEL)
    store = VectorStore(config.INDEX_DIR, config.COLLECTION_NAME, embedder)
    return store


def _index_warning() -> str:
    store = _store()
    if store.count() == 0:
        return (
            "\n\n[!] The index is empty. Add files to the profile/ folder and run "
            "`resume-crafter-ingest` before tailoring."
        )
    if not store.embedder_matches():
        m = store.read_manifest()
        return (
            f"\n\n[!] The index was built with embedder '{m.get('embedder')}' but the "
            f"server loaded '{_store()._embedder.name}'. Re-run `resume-crafter-ingest`."
        )
    return ""


def _fmt_hits(hits: list[dict]) -> str:
    if not hits:
        return "(no matching experience found)"
    lines = []
    for h in hits:
        head = f" [{h['heading']}]" if h["heading"] else ""
        lines.append(
            f"- ({h['score']:.2f}) id={h['id']}{head}\n    {h['raw']}"
        )
    return "\n".join(lines)


@mcp.tool()
def get_full_profile() -> str:
    """Return the user's COMPLETE career source material, unchunked.

    Use this first when tailoring a resume: it is the ground truth. Prefer it
    over your own memory of the user. Every resume line you write must trace to
    something in here (or in search_experience results).
    """
    _, raw_files = load_profile(config.PROFILE_DIR)
    if not raw_files:
        return (
            f"No profile files found in {config.PROFILE_DIR}. "
            "Add your career facts there (see profile/example.md)."
        )
    parts = [_GROUNDING_RULE, ""]
    for name, text in raw_files.items():
        parts.append(f"===== FILE: {name} =====\n{text.strip()}\n")
    return "\n".join(parts)


@mcp.tool()
def search_experience(query: str, k: int = 6) -> str:
    """Semantically search the user's real achievements/experience for a topic.

    Returns the k most relevant stored facts (with ids and similarity scores)
    for a skill, technology, or responsibility -- e.g. "led migration to
    Kubernetes" or "mentoring and team leadership". Use this to find the
    strongest real bullets for a given job requirement.
    """
    hits = _store().search(query, k=k)
    return f"{_GROUNDING_RULE}\n\nTop matches for {query!r}:\n{_fmt_hits(hits)}{_index_warning()}"


@mcp.tool()
def match_jd(job_description: str, k: int = 10) -> str:
    """Given a full job description, return the user's most relevant real
    experience to build a tailored resume from.

    Workflow this supports: paste a JD -> get the best-matching stored facts ->
    draft a tailored resume using ONLY those facts -> show the user for approval.
    Requirements in the JD with no matching fact are things you must surface as
    GAPS, not fill in.
    """
    hits = _store().search(job_description, k=k)
    body = _fmt_hits(hits)
    return (
        f"{_GROUNDING_RULE}\n\n"
        f"Most relevant stored experience for this job description:\n{body}\n\n"
        "Now: (1) draft a tailored resume using only the facts above, "
        "(2) list any JD requirement not supported by these facts as a GAP, "
        "(3) present the draft and gaps to the user and WAIT for approval before "
        "finalizing or exporting."
        f"{_index_warning()}"
    )


@mcp.tool()
def get_source(chunk_id: str) -> str:
    """Return the verbatim stored fact behind a given chunk id.

    Use this to cite or double-check exactly what a resume line was derived from.
    """
    hit = _store().get(chunk_id)
    if not hit:
        return f"No stored fact with id {chunk_id!r}."
    head = f" [{hit['heading']}]" if hit["heading"] else ""
    return f"id={hit['id']}{head} (source: {hit['source']})\n{hit['raw']}"


def main() -> None:
    mcp.run()  # stdio transport; what Claude Desktop / ChatGPT Desktop launch


if __name__ == "__main__":
    main()
