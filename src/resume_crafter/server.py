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


def _fmt_grouped(hits: list[dict]) -> str:
    """Group hits by their heading (role/section) so the agent sees each real
    bullet under the role it belongs to."""
    if not hits:
        return "(no matching experience found)"
    groups: dict[str, list[dict]] = {}
    for h in hits:
        groups.setdefault(h["heading"] or "(no section)", []).append(h)
    out = []
    for heading, items in groups.items():
        out.append(f"### {heading}")
        for h in items:
            out.append(f"- (match {h['score']:.2f}, id={h['id']}) {h['raw']}")
        out.append("")
    return "\n".join(out).rstrip()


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
            "Add your career facts there (see examples/example-profile.md)."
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
def build_resume(job_title: str, job_description: str, k: int = 12) -> str:
    """Entry point for tailoring a resume to one job.

    Give the target JOB TITLE and the full JOB DESCRIPTION. This returns the
    user's most relevant REAL experience (grounded facts, grouped by role) plus
    step-by-step instructions for YOU, the desktop agent, to turn it into a
    tailored resume in Enhancv and download the PDF to the system.

    This server only retrieves facts (it is a vector DB of the user's career).
    It does NOT write prose, call Enhancv, or create files -- you do that, using
    your Enhancv connection and the `enhancv-resume-tailoring` skill.
    """
    # Weight the title alongside the JD so a title-relevant bullet ranks well.
    query = f"{job_title}\n\n{job_description}"
    hits = _store().search(query, k=k)
    facts = _fmt_grouped(hits)

    return (
        f"{_GROUNDING_RULE}\n\n"
        f"TARGET ROLE: {job_title}\n\n"
        f"RELEVANT REAL EXPERIENCE (the only facts you may use):\n{facts}\n\n"
        "INSTRUCTIONS FOR YOU (the agent):\n"
        "1. Load and follow the `enhancv-resume-tailoring` skill.\n"
        "2. Header: if name, title, email, phone, location, or LinkedIn are\n"
        "   missing, have the user fill `personal-details-template.md`. Set the\n"
        f"   header title to match the target role: {job_title!r}.\n"
        "3. Write experience bullets ONLY from the facts above -- rephrase for\n"
        "   the JD but keep every number, tool, employer and scope. Never add a\n"
        "   claim that is not in the facts.\n"
        "4. Put real tools/technologies in the Skills section, most relevant first.\n"
        "5. For any JD requirement NOT supported by the facts above, list it as a\n"
        "   GAP and ask the user before adding anything -- do not invent it.\n"
        "6. Build it in Enhancv (duplicate a base resume or create_resume), apply\n"
        "   the skill's rules (ATS >= 91%, <= 5 bullets/company, <= 2 lines/bullet,\n"
        "   experience on page 1), and verify the score.\n"
        "7. Call Enhancv `download_resume` to save the PDF to the system; report\n"
        "   the download path/link so the desktop agent can apply with it.\n"
        "8. Show the draft and any GAPS to the user and WAIT for approval before\n"
        "   finalizing or applying."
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
