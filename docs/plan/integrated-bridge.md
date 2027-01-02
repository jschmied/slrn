# Option D · Can a frozen receiver compute with a newly acquired rule?

**Proposed, E0 · D5.** [Roadmap](roadmap-ig.md) · [R-018](../research/ideas/r-018.md)
· [IG-1 interface](integrated-reasoning.md) · [IG-5](integrated-mechanisms.md)
· [External controls](../research/sources/s-032.md).
This is a protocol. No training, model download or permission to expose
a test set follows from this page.

**Measured constraints.** On fresh nouns [I-008s](../results/i008s-2026-12-31/README.md)
moved from 152 to 160/240 joint quartets with semantic selection and
an interval crossing zero. [I-040](../results/i040-2027-01-01/README.md)
scored 2/240 for the typed carrier and 188 for receiver LoRA versus
219 for text. Paired site attribution was compromised by reused donors.
Keep both tested recipes closed. [I-034j](../results/i034j-2026-12-31/README.md)
shows why improvements on changed cases must be checked against loss
on protected cases. A module must supply a new intermediate result
from a rule acquired after the receiver was frozen.

## Make the downstream computation indispensable

Use one pinned small decoder-only pretrained checkpoint in evaluation
mode. Record tokenizer, revision, dtype, device and chat template.
Reuse the I-040 receiver if available. Freeze embeddings, native blocks,
normalization and output head. Train only the interface and declared
module on development systems. Freeze those before target supports.
Index systems by opaque random IDs and randomize label/token assignments,
lengths and correct option positions. Separate parents, edit twins,
surface paraphrases, templates and combinations across splits.

1. Supply only observed triples for a new rule to the writer. Compare
   original, edited, restored and unrelated banks under identical text.
   Use [IG-2](integrated-reasoning.md) switched maps with unseen
   compositions. Convert a predicted first-hit state to a region via
   a fixed public partition. Score region accuracy against an independent
   simulator. Evaluate ambiguous support with refusal. A supplied
   analytical program is a separately labeled execution ceiling.
2. **Prefix.** Present the start and routing/goal predicates as public
   numbers or typed tokens, followed by one fixed read marker. Provide
   the same parsed prefix fields to every structured arm or charge an
   identical parser. Query a module at one predetermined middle block.
   Its input excludes the suffix and its output is a bounded continuous
   representation of the intermediate state. Never write logits, answer
   tokens, true route, gold stop or teacher states to this interface.
3. **Suffix.** After caching the prefix, sample a fresh remapping from
   region to temporary labels and a second operation on those labels,
   for example a table lookup followed by comparison to a supplied
   threshold. Ask for the resulting consequence among balanced choices.
   Reuse exactly the same prefix cache for paired suffixes that flip
   the answer, and pair different banks with a common suffix that also
   flips it. Counterbalance distractors. No suffix-dependent second
   module call or update. Hash and compare module outputs across
   suffixes. A correct intermediate alone cannot determine the answer.
4. **Units.** A quartet crosses two compatible counterfactual banks
   with two suffixes. Require all four answers and verify both main
   effects by construction. Include unchanged-answer and unrelated
   questions separately. Use shallow and deep tasks, with 1–4 versus
   5–8 and 9–16 transitions, plus no-hit-by-cap. Hold out compositions
   and entire new systems. Test ordinary prose and unrelated instruction
   following with the bridge enabled and with no matching record.

## Three implementation contracts

Let $H^b$ denote the frozen prefix residual after block
$b=\lfloor L/2\rfloor$ of $L$ blocks, with at least two subsequent
blocks. At the marker only, apply
$H^b_* \leftarrow H^b_*+\alpha W_o z$ with a learned bounded scalar
and a common rank-limited output map. Recompute the remaining native
prefix activations and their K/V cache. Feed the suffix by normal causal
decoding. Keep all other residual positions unchanged at the injection
site. One site and width per primary comparison. Preselect hyperparameters
using development only.

| Mode | How the intermediate $z$ is produced | Essential control |
| --- | --- | --- |
| D1 internal read | A query from $H^b_*$ retrieves a weighted set of latent support summaries in one pass. A small projector returns a feature. | Same bank, one learned dense read or nearest neighbor, no iteration |
| D2 internal recurrence | The marker initializes the IG cell between blocks. It reads the acquired bank repeatedly and returns its latched state or a refusal indicator. | Matched real GRU and repeated native Transformer block at equal work and memory |
| D3 analytical execution | Retrieve a versioned, independently verified extracted rule. Apply it in the module to the parsed prefix, returning the final state with validity and no label. Reject inconsistent or unsupported exports. | Give the identical executable and arguments to an ordinary external tool and insert its textual result before the suffix |

**Proposed implementation order.** First test split-forward identity
with a zero return, including incremental decoding, dropout off, positions
and masks. Compare full and cached logits to a preregistered dtype
tolerance and require identical greedy outputs. Assert frozen hashes and
no receiver gradients. Next inject a known intermediate through the
same width-limited bridge as a privileged interface ceiling. Confirm
that plain text with that intermediate suffices. If both fail, the
suffix is a receiver bottleneck. If only the latent ceiling fails,
diagnose the communication interface before training reasoning.

## Competitors and causal tests

Run no aid, full context with equivalent observations, retrieved text
at matched token cost, exact indexed retrieval, forced correct tool call,
learned tool calling, frozen-base matched adapters, and tied recurrent
Transformer compute. Give the strong tool the same acquisition method
and the native text interface. Report tool-selection errors separately.
Use an adapter-only control at the marker with identical parameter
budget and support visibility. Separate any receiver-unfreezing upper
reference. Match trainable parameters within 5% and useful work within
10% where feasible. Otherwise show resource curves. Count input and
generated tokens, calls, preparation, K/V bytes, rule storage, edits,
search, verifier, latency and all learned parameters.

- **Necessity.** Zero the return, use a norm-matched random vector,
  substitute a same-region donor or swap an irrelevant record. Compare
  to a different-region donor from the paired bank. For every site
  log unique source/target identifiers and hashes. An unrelated donor
  cannot double as the paired causal donor.
- **Sufficiency.** Hold the prefix text, suffix and all other activations
  fixed up to the injection. Exchange only the paired return, rerun
  downstream and require the answer implied by the donor **under the
  recipient's suffix**. Repeat both directions. An unconditional output
  flip or a favorable linear probe earns no credit.
- **Mediation.** In an edited run restore only later-layer marker K/V
  to the original cache, then perform the reciprocal rescue. Replay
  suffix computation from scratch each time. Use disjoint early and late
  receiver windows chosen on development, position-matched distractors
  and an all-downstream restoration positive control. The latter must
  recover the original answer when the marker is the only changed
  prefix position and no other module path exists. Verify this invariant
  with hashes at each boundary. Test the direct marker projection through
  the frozen head as a leakage diagnostic on paired suffixes.
- **Retention.** Preserve previous answers when the edited rule cannot
  affect the query. Verify bitwise restore of the bank and recompute
  caches after edits. Include missing-bank abstention and malformed-rule
  rejection. Report text-only behavior with the module disabled.

## Gate and pricing

**Proposed.** Begin with 32 development systems, four quartets per depth
bin per system, all controls paired. First budget ≤10 accelerator minutes
for cache identity and donor isolation on two small batches. Price
training from measured 50-step throughput only after a working IG module
and a solvable suffix. No receiver training in the initial check. For a
later screen cap trainable interface size at 64k parameters per arm,
three paired training seeds and 1,000 updates per seed, subject to a
separate time allocation. Meter module pretraining separately and also
compare with its amortized cost included.

Require ≥80% deep quartets, ≥90% correct donor-conditioned swaps both
ways among eligible pairs, a ≥10-point fall on necessary-path removal,
≤2 points loss on matched shams and protected tasks and no change after
restore. Publish unconditional swap rates and denominators too. Require
≥5 points over the strongest matched non-tool competitor and compare
separately to the best text and tool pipeline. If tools tie or win,
report mechanism evidence only unless a predeclared resource comparison
wins at equivalent quality. A capability advantage over external tools
requires its own ≥5-point margin. Apply the IG paired system-block
confirmation rule to each claimed split. Failed controls invalidate
attribution. No new noun-copy sweep follows.

**Optional systems control.** [S-010](../research/sources/s-010.md)
points to hybrid-cls-v2 for tiered context. Compare exact and approximate
fetch separately if memory becomes limiting. Record cache traffic and
retrieval accuracy before inferring any reasoning gain. Under the
2027-01-02 owner note, retain the licence notice and add a pinned
[third-party row](../../THIRD_PARTY_NOTICES.md) for any copied material.
This proposal incorporates no third-party code or data.
