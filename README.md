# resume-crafter

A **local MCP server** that grounds any agent (Claude Desktop, ChatGPT Desktop)
in **your real career facts**, so it can tailor a different resume to each job
description **without inventing anything**.

You keep your entire work history as plain files. The server chunks it into a
local vector index and exposes retrieval tools over MCP. The connected agent
does the writing; the server makes sure every line traces back to a real fact.

## Why RAG here (and what it is *not* for)

Your whole career fits in a model's context, so RAG is **not** used to shrink a
huge corpus. It is used to **rank your individual achievements against a job
description** and to enforce grounding: the agent writes only from facts the
tools return, and surfaces anything the job needs but you lack as a *gap*
instead of fabricating it.

## How it works

```
Claude Desktop / ChatGPT  ──MCP (stdio)──▶  resume-crafter server
   writes the resume,                         • build_resume(job_title, jd)
   runs the Enhancv skill,                    • add_experience(text, source)
   downloads the PDF                          • search_experience(query)
   — using ONLY what                          • match_jd / get_full_profile
     the tools return                         • get_source(chunk_id)
                                                     │
                                       local vector index (Chroma)
                                       local embeddings (on-device)
```

**Division of labor.** The server is a *vector database of your career* — it only
retrieves grounded facts. The **desktop agent** does everything else: it writes
the prose, runs the bundled `enhancv-resume-tailoring` skill against your own
Enhancv connection, and calls Enhancv's `download_resume` to save the PDF to
your system. The server never writes prose, calls Enhancv, or creates files
(an MCP server has no LLM and no access to your Enhancv session).

`build_resume(job_title, job_description)` is the one-call entry point: hand it a
JD + title and it returns three grounded sections — **Summary**, **Skills**, and
JD-ranked **Experience** (grouped by role) — so the calling model can assemble a
tailored resume from real facts and flag anything missing as a GAP. A desktop
agent can loop this over many JDs.

## Feeding data in (the pipeline)

You don't hand-edit storage — you feed data and it lands in the vector DB:

- **`add_experience(text, source)`** (MCP tool) — paste experience / summary /
  skills in chat; it's chunked, embedded, tagged to a section, and upserted into
  the vector DB, queryable immediately.
- **`resume-crafter-add [--source LABEL] [FILE]`** (CLI) — pipe a file or text
  from the shell into the same pipeline (reads stdin if no file).

Use markdown headings so each item is tagged to the right section:
`# Professional summary`, `# Skills`, or `# Acme Corp — Senior Engineer (2020–2023)`
for a role followed by bullets. Re-feeding the same line updates it (upsert), not
duplicates. Every fed item is also appended to `data/feed.jsonl` so the vector DB
can be rebuilt if you switch embedding models.

Nothing about your career leaves your machine: embeddings run on-device by
default (`sentence-transformers`). The embedder sits behind an interface
(`embeddings.py`), so you can switch to Voyage or OpenAI by changing one env var.

## Setup

```bash
cd resume-crafter
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # installs mcp, chromadb, sentence-transformers (pulls torch; first install is large)
```

1. Put your career facts in `profile/` (see `examples/example-profile.md` for the format;
   multiple files are fine). Everything in `profile/` is gitignored (only a `.gitkeep` is
   tracked), so this stays a reusable connector and your personal data never gets committed
   or pushed. The sample lives in `examples/` so it isn't indexed into your real data.
2. Build the index:

   ```bash
   resume-crafter-ingest
   ```

3. Register the server with your agent (below), then ask it to tailor a resume.

## Connecting the agent

**Claude Desktop** — add to `claude_desktop_config.json`
(`~/Library/Application Support/Claude/` on macOS):

```json
{
  "mcpServers": {
    "resume-crafter": {
      "command": "/absolute/path/to/resume-crafter/.venv/bin/resume-crafter"
    }
  }
}
```

**ChatGPT Desktop** — add it as an MCP connector in Settings using the same
command. (Both clients launch the stdio server directly.)

Then prompt, e.g.: *"Here are 3 job descriptions. For each, call `match_jd`,
draft a tailored resume from my real experience, list any gaps, and show me each
draft for approval before finalizing."*

## The approval + multi-JD flow

The tools instruct the agent to **pause for your approval** after each draft.
So the loop is: paste JDs → agent drafts grounded resumes one by one → you
approve/tweak each → (optionally) hand the approved content to your resume
builder for ATS scoring, templating, and PDF export.

For the Enhancv handoff, this repo bundles a project skill at
`.claude/skills/enhancv-resume-tailoring/` that enforces the layout/ATS rules
(≥91% match, ≤5 bullets/company, 2 lines/bullet, experience on page 1). Division
of labor: the MCP server decides *what to say* (grounded facts); the skill
decides *how to present it* (formatting + ATS).

## Configuration (env vars)

| Variable | Default | Meaning |
|---|---|---|
| `RESUME_CRAFTER_PROFILE_DIR` | `./profile` | Where your career files live |
| `RESUME_CRAFTER_INDEX_DIR` | `./.index` | Where the vector index is stored |
| `RESUME_CRAFTER_EMBEDDER` | `local` | `local` \| `voyage` \| `openai` |
| `RESUME_CRAFTER_EMBEDDER_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Model for the chosen backend |

Switching the embedder changes vector geometry — re-run `resume-crafter-ingest`
after changing it (the server warns you if the index and model disagree).

## Project layout

```
profile/                 your career facts (.md/.txt) — you edit these (gitignored)
examples/                example-profile.md — the format sample (not indexed)
src/resume_crafter/
  config.py              paths + backend selection (env-overridable)
  embeddings.py          Embedder interface + Local/Voyage/OpenAI backends
  chunking.py            heading-aware chunking into retrievable facts
  store.py               Chroma vector store: rebuild / add (upsert) / search / by-section
  pipeline.py            feed text -> chunk -> embed -> vector DB (+ feed.jsonl log)
  ingest.py              CLI: (re)build the index from profile/
  server.py              MCP server + tools (build_resume, add_experience, ...)
```

## Status

Working and verified: `pip install -e .` → `resume-crafter-ingest` builds a local
index, semantic queries return the right facts, and all five MCP tools register
on `mcp` 2.x. Default embedder is on-device; no data leaves the machine.
