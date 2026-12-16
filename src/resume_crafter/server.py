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

from . import config, pipeline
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
def add_experience(text: str, source_label: str = "chat") -> str:
    """Feed career data (experience, a summary, or skills) into the vector DB.

    Paste experience/summary/skills text and it is chunked, embedded and stored,
    so future build_resume calls can draw on it. Use markdown headings to label
    what it is, so it is tagged to the right resume section, e.g.:
      '# Skills' , '# Professional summary' , or
      '# Acme Corp - Senior Engineer (2020-2023)' for a role (then bullets).
    Re-feeding the same line updates it rather than duplicating.
    """
    result = pipeline.add_experience(text, source_label, store=_store())
    return (
        f"Stored {result['added']} chunk(s) from {source_label!r}. "
        f"Vector DB now holds {result.get('total_chunks', '?')} chunks."
    )


@mcp.tool()
def build_resume(job_title: str, job_description: str, k: int = 12) -> str:
    """Given a JOB TITLE + JOB DESCRIPTION, return the user's SUMMARY, SKILLS and
    most relevant EXPERIENCE (all grounded in the vector DB) so the calling model
    can assemble a tailored resume.

    This server only retrieves the user's real, stored facts -- it writes no prose
    and invents nothing. The calling model composes the resume from the three
    sections below, using ONLY these facts, and flags anything the JD needs that
    is missing as a GAP.
    """
    store = _store()
    query = f"{job_title}\n\n{job_description}"
    exp_hits = store.search(query, k=k, where={"section": {"$in": ["experience", "projects"]}})
    summary_chunks = store.get_by_section("summary")
    skills_chunks = store.get_by_section("skills")

    summary_txt = "\n".join(c["raw"] for c in summary_chunks) or "(no summary stored)"
    skills_txt = "\n".join(f"- {c['raw']}" for c in skills_chunks) or "(no skills stored)"
    experience_txt = _fmt_grouped(exp_hits)

    return (
        f"{_GROUNDING_RULE}\n\n"
        f"TARGET ROLE: {job_title}\n\n"
        f"=== SUMMARY (grounded) ===\n{summary_txt}\n\n"
        f"=== SKILLS (grounded) ===\n{skills_txt}\n\n"
        f"=== RELEVANT EXPERIENCE (grounded, JD-ranked, by role) ===\n{experience_txt}\n\n"
        "HOW TO USE THIS:\n"
        "- Compose the resume's Summary, Skills and Experience from the three\n"
        "  sections above, tailoring wording to the JD but using ONLY these facts.\n"
        "- Keep every number, tool, employer, date and scope; never add a claim\n"
        "  that is not present above.\n"
        "- List any JD requirement not supported above as a GAP; ask the user\n"
        "  before adding anything new.\n"
        f"- Set the resume's header title to match the target role: {job_title!r}.\n"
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
