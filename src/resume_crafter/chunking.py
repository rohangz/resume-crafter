"""Turn your career files into small, individually-retrievable chunks.

Why chunk at all for such a small corpus? Not to fit a context window -- your
whole career fits easily. We chunk so `search_experience` can rank *individual
achievements* against a job description. Each bullet is one unit of relevance.

Each chunk keeps the heading path it lived under (e.g. "Acme Corp > Senior
Engineer") so a retrieved bullet carries its context, and a stable id so the
agent can cite exactly which fact a resume line came from.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    id: str
    text: str
    source: str  # file name
    heading: str  # heading path, e.g. "Experience > Acme Corp"
    raw: str = ""  # verbatim original line, for citation / anti-fabrication

    def __post_init__(self) -> None:
        if not self.raw:
            self.raw = self.text


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_BULLET_RE = re.compile(r"^\s*[-*+]\s+(.*\S)\s*$")


def _chunk_id(source: str, heading: str, text: str) -> str:
    h = hashlib.sha256(f"{source}\x00{heading}\x00{text}".encode("utf-8")).hexdigest()
    return h[:16]


def chunk_markdown(text: str, source: str) -> list[Chunk]:
    """Heading-aware chunking.

    - Markdown headings update the current heading path (deeper levels nest).
    - Each bullet becomes its own chunk (one achievement = one retrievable unit).
    - Consecutive non-bullet, non-heading lines group into a paragraph chunk.
    """
    chunks: list[Chunk] = []
    heading_stack: list[tuple[int, str]] = []  # (level, text)
    para: list[str] = []

    def heading_path() -> str:
        return " > ".join(h for _, h in heading_stack)

    def flush_paragraph() -> None:
        if not para:
            return
        body = " ".join(line.strip() for line in para).strip()
        para.clear()
        if body:
            hp = heading_path()
            prefixed = f"{hp}: {body}" if hp else body
            chunks.append(Chunk(_chunk_id(source, hp, body), prefixed, source, hp, raw=body))

    for line in text.splitlines():
        hm = _HEADING_RE.match(line)
        if hm:
            flush_paragraph()
            level = len(hm.group(1))
            title = hm.group(2)
            # Pop any headings at the same or deeper level, then push this one.
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            continue

        bm = _BULLET_RE.match(line)
        if bm:
            flush_paragraph()
            body = bm.group(1).strip()
            hp = heading_path()
            prefixed = f"{hp}: {body}" if hp else body
            chunks.append(Chunk(_chunk_id(source, hp, body), prefixed, source, hp, raw=body))
            continue

        if line.strip() == "":
            flush_paragraph()
        else:
            para.append(line)

    flush_paragraph()
    return chunks


def load_profile(profile_dir: Path) -> tuple[list[Chunk], dict[str, str]]:
    """Read every .md/.txt/.markdown file in the profile dir.

    Returns (chunks, raw_files) where raw_files maps file name -> full text, so
    `get_full_profile` can hand the agent the complete, unchunked source too.
    """
    chunks: list[Chunk] = []
    raw_files: dict[str, str] = {}
    if not profile_dir.exists():
        return chunks, raw_files

    for path in sorted(profile_dir.rglob("*")):
        if path.suffix.lower() not in {".md", ".markdown", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8")
        name = str(path.relative_to(profile_dir))
        raw_files[name] = text
        chunks.extend(chunk_markdown(text, name))
    return chunks, raw_files
