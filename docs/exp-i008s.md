# I-008s • Semantic checkpoint selection for the native LM bridge

Draft for R-018. Reserve one new seed after review. No formal run is enabled.

## Question and scope

Can a different checkpoint of one fixed [tfb2f training trajectory](adapter-stage2-trained-foldback-v2.md)
improve joint copy and category transfer? I-008 reached 181/240 historical quartets at epoch 1.
The observed semantic KL trend motivates the question only. Neither the old panel nor any
old panel score enters fitting, eligibility, the epoch choice or the new comparison. The only saved
historical adapter is not used. Preserve I-006/I-007 controls and the I-008 stop rules.
No changes to receiver, LoRA, placement, loss, optimizer, ridge grid, reconstruction or backbone.

## Order locked before the draw

1. Use pinned Qwen2.5-1.5B, diagnostic P1 and RES-RECON. Replay the original 4,000 words,
   8,000 contexts, optimizer and shuffle seeds and original 80-word ridge validation.
   Save all 13 FP32 bridges including the ridge initializer. Keep the old copy winner for audit.
2. One formal seed supplies separate deterministic streams `/select`, `/arr` and `/eval`.
   Use 80 new tokenizer words from the unused half of the pinned 8,000-word pool,
   with the recipe's exclusions, in two P1 arrangements of 20 banks (H1 860, H2 300).
   Hold out the 120 single-token evaluation nouns in `slrn/i008s_inputs.py`. Disjointness
   is at the word and token level. Related concepts and polysemy remain possible.
3. Reload epochs 1–12. For each, score mean semantic teacher KL at the registered temperature
   on 160 new contexts. Require finite values and exact WRONG-Q reorder identity throughout.
   Eligibility requires copy ≥50% and WRONG-Q original-gold hits <10% on that split.
   Abort if epoch 1 is ineligible. Minimize KL among eligible epochs, earliest on exact ties.
   Seal the choice before evaluation. Keep the original reload and validation gates on the
   selected bridge too. The legacy report's validation metrics and `best_val_copy_ce` refer to
   the chosen epoch on the original validation split. `selection.json` records the selection scores.
4. Evaluate once on the same fresh 30 banks for both epochs. Preserve the historical
   pairing template, positions and rotations, randomly biject new words within category.
   This tests lexical transfer under a fixed template. The selected bridge gets every tfb2f
   control (TEXT-H1, GOLD-H2, TEXT-CHAIN, N, ORACLE-U, NULL-H1, PERM-H1, WRONG-Q).
   Epoch 1 gets the identical folded main readout. HEAD sends the selected folded vector
   directly through final norm and lm_head, without an H2 task cue. Its raw candidate scores
   and separate task rates are descriptive. A single shared top token cannot win both tasks.
5. Primary outcome is exact all-four top-1 success across both members and tasks
   (240 quartets, eight per bank). Require full original PASS including integrity, copy,
   category, noninferiority, reversal, PERM and ≥0.70 joint lower bound. Additionally require
   the paired 95% percentile interval for selected minus epoch 1 to have lower endpoint >0.
   Use the original 200,000 common bank resamples. Selecting epoch 1 is a tie and fails.
   No reroll, conditional rescue or inference over independent training seeds.

## Pre-draw inventory review and replay

Before any evaluation, replace carrier → RV, bomber → UAV, elevator → Ferrari,
tanker → Porsche, turkey → elk, python → yak, cricket → ox, mole → calf and
seal → cougar. A second pre-draw pass replaces fly → doe, balloon → camper,
tank → drones, destroyer → transporter, Corvette → liner, Ferrari → tug and
Porsche → cycle. No makes remain. Bicycle, scooter, tractor, ambulance, motorcycle,
wagon, yacht and canoe are historical nouns. The remaining one-token options are
limited. Retain the conventional vehicle abbreviations SUV, ATV, UAV and RV and
flag polysemy in liner, tug, cycle and transporter. All swaps retain the
single-token, disjoint, category-balanced design. These are intended labels,
not a claim that polysemy is eliminated. Vessel, liner, cycle, tug and transporter
have alternate readings. Drones is plural and four vehicle labels are acronyms.
A plausible alternate reading still counts as a miss, so the unchanged ≥0.70
joint lower-bound gate is conservative for quartets containing vehicle items.
This is a pooled gate, with no separate vehicle threshold. Both epochs see the
same items. Do not edit the inventory after exposure.

Require the historical tfb2f epoch-1 adapter with SHA-256
`6438cd1996fbaef48a86f7ecce53a925f31f141bfb430e5f23904b80cf72130c`.
Before claiming the draw, check the historical digest, local tokenizer and pinned snapshot.
After evaluation, compare the re-run epoch-1 bridge with that archive by state
key, reporting FP32 byte equality and maximum absolute elementwise difference.
Differences are descriptive and never affect selection, evaluation or the gate.

## Dispatcher

One process in the dispatcher `correct` GPU lane on GB10, `mem_gb=24`, offline. Dispatcher enforces
the 3,600 s wall limit. Historical allocation was 16.50 GB. The estimate includes headroom.
No internal device locks. CPU-only smoke uses 891823 and just the tokenizer and manifest.
Use `python -m slrn.i008s --smoke --snapshot DIR --out NEW_FILE`.
For formal execution replace `--smoke` with `--exposure-log LEDGER --recon-weights FILE --diag-report FILE --historical-adapter FILE`
after pinning FORMAL_SEED. Preserve the new report and its sibling `.evidence` directory.
Nonzero on any failed gate. Keep incomplete receipts and review before any further exposure.
