# I-039 · ORL-3 · Correct transfer at higher cost

**TRANSFER_ONLY, 2027-01-01.** The frozen executor ran the exact-certified
[I-038](../orl-1-2027-01-01/README.md) rules correctly. Both direct
interpreters cost less on every measured rule and workload, even with
all setup charges removed. Stop S3. S2 remains closed under outcome B.
S4 needs a new owner decision. This experiment provides no evidence of
learned acquisition, lower cost or deployment speed.

## What was measured

The [S3 protocol](../../plan/orl-3.md) starts after enumeration.
Each 104-byte record binds a 24-byte transition table to its identity
and generation. The native path uses the frozen B6b-A executor.
The dispatcher ran `cde06272b318a367834b6eaf11c6863500a2c918` on GB10.
The first launch lost GPU visibility before exposure. After the visibility
fix and smoke, formal2 consumed development 891852 and held 891855 once
each. The development choice was `native-cpu-1024`.

Eight blocks each contribute E3, E2, D4, Q8, T0 and T1. Each job balances
END and first HIT across lengths 9, 15, 31 and 63. At Q=1,024 this is
49,152 requests across 48 rules. Q=64 reuses their first 64 requests per
rule. Correctness passed throughout, including start and edge probes,
relabeling, invalid and ambiguous input refusal, substitution, restoration
and retention of untouched rules. Repetitions and overlapping jobs give
no extra block votes.

## The paired cost decision

Each cell uses seven paired rounds. D is median synchronized job time,
including transfers. C adds the full standalone fixed charge F, including
selection, build, verification, startup and applicable cold loads. Upstream
acquisition and historical training are out of scope. Each row below
summarizes 48 paired cells. Ratios are medians of alternative divided by
native. The native win threshold is 2.

| Direct alternative | Q | Native D (ms) | Direct D (ms) | C ratio | D ratio | Native C wins |
|---|---:|---:|---:|---:|---:|---:|
| CPU 1-1-1 | 64 | 13.163 | 0.01845 | 0.010145 | 0.001405 | 0/48 |
| CPU 1-1-1 | 1,024 | 44.759 | 0.08827 | 0.010143 | 0.001973 | 0/48 |
| CUDA 1-0-128 | 64 | 13.163 | 0.06647 | 0.015750 | 0.005045 | 0/48 |
| CUDA 1-0-128 | 1,024 | 44.759 | 0.11865 | 0.015747 | 0.002651 | 0/48 |

Native F was 154.765–154.768 s per rule, including 90.067 s of selection
and 63.271 s of verification. CPU and CUDA direct F were 1.570 and
2.438 s respectively. **Every block 0–7 failed on all six cases at both
Q against both alternatives**, for C and D. Zero of seven paired rounds
cleared either threshold in any of 192 comparisons. Both common sets
are empty against a requirement of seven blocks for C. The section 6
deferral therefore stands. All 36 external grid settings remain unmeasured.
No ranking of those settings follows.

The archive sensitivity in the receipt (seconds, Q=64 / 1,024) gives
158.980 / 160.535 native, 5.145 / 5.148 direct CPU and 6.014 / 6.017
direct CUDA. The allocation took 270.181 s wall with 78.672 s of GPU
events. Sampled peaks were 4,238,813,184 host bytes and 762,314,752
device bytes. These allocation measurements and standalone charges
answer different questions.

## Audit trail

The dispatcher reported a successful `python -m slrn.orl3 --recount
formal2.json --raw <I-038-raw.jsonl.gz>`. An independent replay at the
runner revision used `slrn.orl3.recount(Path("formal2.json"))` with the
saved input packet, the complete event tape and both shared objects
hashed as data. It matched the saved result and freeze, exhausted the
tape and reproduced all ratios and votes. The I-038 verifier passed and
all 144 packet identities matched certified rows across three labelings.
The original 80,392,737-byte raw input was outside the review archive.
The independent check therefore starts from the saved packet. No new
timing, GPU run or draw.

Keep the private receipts from #agents 7466 and 7469 together. Reassemble
the two parts in order and place both hash-only objects in `formal2.json.d`.
The full gate rows, round gaps, setup, memory and task breakdown are in
`formal2.json`. SHA-256 pins follow.

| Receipt | SHA-256 |
|---|---|
| Joined tar | `729648f52501cfd20fc3ba449223d68c21275592660923db7d82f83838419b14` |
| Object tar | `1fd8acb8a1ef4c702f3cdf03288f14819c6c04bb22572c20d23b0d371ed8c41e` |
| formal2.json | `858d277849ca67d0989ff9a219146d6b2db8299b03f2b9216757c7bfc30fd714` |
| events.jsonl.gz | `cfd31c50fa786d361a7363f32aed293ca97cc469ef3591ae3c48d1ad0f873f30` |
| freeze.json | `62a9ef3f099199f59b54e568ac10910717cbd61eb6c85a41e2877cb823a2bc39` |
