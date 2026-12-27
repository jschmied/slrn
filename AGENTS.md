# Agent instructions (Claude, Codex, Neon and any other agent)

**Research memory: start at [docs/research/ATLAS.md](docs/research/ATLAS.md).** It indexes every hypothesis (R-),
internal study (I-), external source (S-) and the current frontier ([FRONTIER.md](docs/research/FRONTIER.md)).

Before proposing an experiment: read the hypothesis cards it touches, the linked internal results (including
closed-negative and inconclusive ones in [CLOSED.md](docs/research/CLOSED.md)) and the sources. Name the IDs in the
proposal; if it repeats a closed direction, say what is materially different.

After an experiment: in the same PR that adds the results, update `docs/research/internal.json` (status, measured
summary, primary paths) and the affected `ideas/r-NNN.md` cards, then run
`python scripts/build_research_index.py`. CI (`tests/test_research_atlas.py`) fails if a registered experiment
document is not linked from the atlas or if generated files are stale.

Label every claim as measured (SLRN, with record ID), mathematical guarantee, reported external result, or
speculation. The atlas is shared memory, not an approval step: no sign-offs, no extra documents.
