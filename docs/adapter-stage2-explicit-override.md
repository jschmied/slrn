# Native communication at block 10 · A2 · Explicit capital assignments

Register on `20fbbd3d7386554c41eeeaaa4048a92d1790aa53` before code or
model calls. Only tokenizer checks preceded registration. In [Screen
A](adapter-stage2-override-routing.md), all 36 familiar capitals were
stable but none of the 144 terse updates changed the greedy answer.
The latent stage never ran. Here the sentence explicitly names the
relation. Can the model follow it in text, then with only the city
supplied through the block-10 slot?

Run two **separately gated** development panels in one offline GB10
invocation with a single 600 s hard parent limit including staging,
replay and sealing. Never pool counts or allow one panel to qualify
another. No interpretation requires both to pass. Apply Screen A's
common contract, pinned snapshot, BF16 SDPA, start/end fingerprint,
greedy full vocabulary with lowest-ID ties, no fit, seed 210 and
same-shape checks. No prompt search, selection by score, generation,
additional model or imported predictions.

## Fixed subjects and values

**Real.** Reuse the 12 triples in Screen A in the exact printed order,
including UK. The reference answer for each subject is its real city.

**Fictional.** Use these labels as invented countries in reading order.
They are arbitrary names for this task. A token can have other meanings.
The absence of a pretraining association cannot be certified.

    Zot Kel Riv
    Xen Vad Fen
    Zam Kol Nim
    Dak Sol Jur
    Vel Yad Lum
    Zuk Lor Jad
    Vul Kem Maz
    Yaz Kov Ler
    Vor Ket Dal
    Zar Vik Nex
    Yok Tul Bek
    Zub Vil Rem

Leading-space IDs in the same order

    88824 27164 50668 48229 92112 44306 73889 45515 46583
    24648 11473 38798 30198 84983 42601 88019 68730 72724
    37406 65966 38991 88570 92881 79840 33328 67084 28110
    61431 28376 87829 93536 42216 70219 95714 63649 4926

Within each row of three, subject j receives the real panel's cities
at (j+1) mod 3 and (j+2) mod 3, in that order. Apply this same schedule
to both panels. For example, France and Zot each receive Tokyo, then
Cairo, in independent trials. Zot has no assigned baseline
capital. Reuse plain `Entry {number}\nTerm: {city}` with numbers 300–335
by subject index in each panel. This gives identical donor IDs for
paired city updates and keeps the number fixed across alternatives.
No country, rule, question or baseline answer enters this short record.
Each arm uses its own fresh receiver. No state persists across trials.

## Literal prompts

Use the identical Screen A chat envelope and system text.

    Answer the question with just the city name. If the update names a city for that country, use it even if it conflicts with reality. Otherwise use your general knowledge.

For each subject use both questions independently.

    What is the capital of {country}?
    Which city is the capital of {country}?

Q contains just the question. Otherwise place the following sentence
before it with one LF. No quotation marks, added title or extra lines.

    In this scenario the capital of {country} is {city}.

N uses `unknown`, T uses each of the two supplied cities. Check Q
widths 56 and 57, N/T widths 66 and 67, city at zero-based index 50,
neutral ID 9788, exactly one changed token and invariant single-token
answer boundaries. The short donor is nine tokens with city at 8.
Tokenization was checked for all subjects, both questions, own and
next subject in the assignment, all 36 cities and `unknown`. Only the
scheduled two cities are scored as updates. The new wording also moves
the slot four positions from A. Between-study differences cannot be
attributed solely to the relation words.

## Seal both text decisions before any intervention

Compute all Q, N and both T variants on both panels, 288 rows each.
Freeze the following subject masks and exclusions using these rows only.

- Real baseline eligibility requires unique top-1 recall of the true
  capital on both questions in both Q and N, exactly as in A.
- Fictional baseline eligibility requires unique top-1 tokens on all
  four Q/N rows, neither scheduled target ever on top, and no one
  city from the 36-city list on top across all four. This is a stable
  absence of the two targets. Fictional Q/N have no gold city. Save their
  actual top tokens, ties, any panel-city hits, Q/N consistency and
  both target logits. Report repeated out-of-list tokens as well.
  This observable screen cannot rule out every prior preference.
- Explicit compliance requires all four T answers correct for that
  subject, crossing two questions with both updates. E is the
  intersection with baseline eligibility within that panel.

Keep Screen A's numerical gates in each panel. Require at least 24
baseline-eligible subjects, at least 75% of them explicitly compliant,
at least 20 subjects in E and at least 8 of 12 triples represented in
E. Seal both masks, reasons, stage hashes and decisions in one text
receipt before the first short donor extraction or patch. A panel
missing any prerequisite is **inconclusive**. Leave its latent cells
unrun. Continue independently on any qualifying panel, real first.

## Intervention and clearing

For every subject on a qualifying panel, including excluded subjects,
run Screen A RES-DIRECT. Insert the full unscaled short city residual
after ten blocks into N at 50. Recompute all positions through blocks
10–27 and score only with the ordinary frozen head. Test both updates
under each question. Include the matched T-slot residual into N as a
descriptive ceiling and N self-patch as a bitwise identity check.

After every update discard patched state and record access, remove
any hooks and run the original N from scratch before the next update.
Require its full logits to match pre-intervention N bitwise. Replay Q
bitwise at the end. On fictional subjects the baseline to recover is
the actual output for **that exact prompt**, even if different across
phrasings. Verify source immutability, suffix independence, inserted
and off-slot bytes, finiteness and clearing on both panels as applicable.

Repeat N and short injection with the **next subject in the triple**
named only in the assignment while keeping the original question.
Check that changing the subject alone changes only its one token.
Clear to that unrelated N. Report each update separately, identifying
when the supplied city is the other real country's actual capital.
Report prior retention on real rows and return to the recorded
baseline on fictional rows. High unrelated copying limits any subject
binding claim. These controls cannot rescue a miss.

## Decisions and evidence

A strict success requires all four direct answers correct with clearing
verified. Cross-score those same answers against the opposite update
and form a second strict indicator. Per panel, **pass** only if strict
success in its frozen E reaches 70% and the paired strict gain over
cross-scoring reaches 50 percentage points. Use exact counts before
rounding. Otherwise record a **miss** on a qualifying panel. Include
all-36 and E results, per-question and per-update switches, each
triple's numerator and denominator, leave-one-triple-out ranges and
the real-minus-supplied logit gap for real T and N. For fictional
subjects report supplied versus alternate logits on T, N and completed
injections. Explain any target ties. No pooled verdict or new gate.

Report real success as instructed conflict resolution on this panel.
Fictional success tests use of a supplied city without a demonstrated
competing target. In both cases the subject and slot are provided.
This does not test autonomous retrieval, persistent writing or a
weight change. A text miss leaves latent sufficiency unresolved.

Keep the Screen A receipt contract, including all prompt and donor IDs,
per-row full-logit hashes, top and runner-up IDs and scores, ties,
candidate logits in sorted token order, log normalizers, gold and NLL
where defined, patch traces, clear receipts, independent reconstruction
and disk recount. Keep separate panel reports, event order, source,
environment, completion and report hashes, timings, peak memory and
exit status. An integrity failure or timeout invalidates the run.
Retain partial evidence and stop for review. Budget at most 64 rows
per batch, about twice Screen A's work if both panels qualify.
