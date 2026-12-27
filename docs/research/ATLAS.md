# SLRN research atlas

One map of the evidence, failed directions, external research and next experimental decisions. Initial snapshot: **2026-12-27**, based on main at `850f6245` (through PR #132).

- [Dashboard](DASHBOARD.md) — priorities, current blockers and internal studies.
- [Mechanism map](MECHANISMS.md) — linked hypotheses, experiments and sources by research track.
- [Closed and inconclusive directions](CLOSED.md) — avoid re-running failed branches without new evidence.
- [Source catalog](SOURCES.md) — attributed external research and caveats.
- [Complete history index](HISTORY_INDEX.md) — every level-2/3 entry in the existing chronological log, including negative results.
- [Machine-readable index](INDEX.json) — stable IDs and graph edges for Claude, Codex and Neon.
- [Collected cirnosad technical posts](sources/cirnosad-research-2026-12-14-to-27.md) — partial two-week archive, public links and recovered media references.

## Evidence is not a leaderboard

| Level | Meaning |
|---|---|
| E0 | Hypothesis, analogy, or untested proposal |
| E1 | Reported result or screenshot; not independently reproduced |
| E2 | Inspectable paper/code/artifact or public receipts exist; results not independently validated here |
| E3 | Scoped, independent artifact verification; does not imply reproduction of all claims |
| E4 | Controlled SLRN experiment supports a specific, preregistered claim |
| E5 | Replicated end-to-end capability on realistic independent evaluations |

Source levels describe the provenance available here, **not** the truth of every claim in the source. Internal status records distinguish completed, scoped-pass, mixed, inconclusive, closed-negative, open, and protocol-merged. A merged protocol is not an experiment result. No E5 claim is made by this atlas. Raw metrics, budgets, seeds, protocols, and known limitations live in linked primary records, not in duplicated tables.

## Agent workflow (lightweight)

1. Read the dashboard and existing results relevant to the hypothesis. Search stable IDs and synonyms before proposing duplicate work.
2. Add or update a source card (`S-NNN`) for a new lead. Record attribution, URL or unavailable status, date, exact scope, evidence level and limitations. Do not equate an LLM-written summary with data.
3. Link a single hypothesis card (`R-NNN`) to sources and internal study IDs (`I-NNN`); use the existing cards for related variants. Specify a baseline, discriminator and go/no-go criterion. A new experiment is not authorized by an atlas entry.
4. Execute the current approved protocol and retain actual receipts. Update `internal.json` with the result, status, and primary paths; add the normal project history entry. Distinguish oracle/privileged from autonomous results. Report all memory tiers, state/weights, compute and seeds as applicable.
5. Update the hypothesis status/priority only when evidence changes. Regenerate and check the atlas:

   ```sh
   python scripts/build_research_index.py
   python scripts/build_research_index.py --check
   ```

6. Keep old negative evidence and superseded IDs. Reopen a closed direction only with a materially different intervention or a demonstrated confound. Avoid creating a new approval bureaucracy: this is a navigation map, not a second experimental ledger.

## Scope and public-repo hygiene

The source cards preserve research-related paraphrases and public reference links, not private receipts, third-party code/model weights, original screenshot files or unrelated social posts. Recovered image URLs are links, not a permanent local mirror. Missing sources are identified as missing; do not infer withheld architecture details. Check each upstream license and our actual rights before importing code/data. The source archive is a best-effort snapshot, not an assurance of a complete X feed.

Priorities P0–P3 are recommendations, not new compute allocations: P0 inspect/resolve the blocking path, P1 plausible next controlled intervention, P2 conditional or exploratory, P3 defer. The chronological log remains the historical record of execution; this atlas is a cross-index.
