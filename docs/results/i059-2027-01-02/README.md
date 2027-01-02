# I-059 · Verified finite rules in frozen X2 memory

**Measured · DIAGNOSTIC.** [Protocol C](../../plan/reset-interface.md)
at [d056ff1](../../../slrn/reset_interface.py) passed all three open
layouts with the archived [I-032](../ec4-phaseB-2026-12-28/README.md)
B6b-B executor. No new seed. These are relabelings of the same
fixtures, so the evidence concerns interface correctness only.

| Per layout | Original | B edited | Restored |
| --- | ---: | ---: | ---: |
| Programs matching direct evaluation | 4,080 | 4,080 | 4,080 |
| Verified shortest witnesses | 96 | 96 | 96 |
| Verified unreachable goals | 32 | 32 | 32 |
| Primary answers different from original | 0 | 900 | 0 |
| Unrelated answers different from original | 0 | 0 | 0 |

Seven outputs per permutation force the eighth by elimination.
Each of nine accepted records across three layouts matched the
unrestricted completion and decoded from a 16-byte two-sided
[I-052](../i052-2027-01-02/README.md) generator. The six-output
prefix for the twin has four completions. The outside pair has a
unique permutation completion but no shared signed quaternion chart
in the declared class. Both were refused in each layout before mutation.

The runner expands generators into ordinary float32 operation slots.
The bank uses 2,688 bytes including keys and setup operations. Four
B entries change in each layout. All 2,040 unrelated answers per layout
are preserved and the original bank and answers return after restoration.
The 220-parameter frozen core reads three XOR/identity setup instructions
then a binary word of length 0 through 7. Both branch targets coincide
and stop flags mark the end. Enumeration and shortest-witness selection
are external. This verifies compiled execution. It provides no evidence
of autonomous search or stopping, learned acquisition, continuous SU(2)
execution or a geometry advantage.

**Cost.** Across nine stages the native path took 466.94 ms versus
4.72 ms direct, each including witness selection. Common verification
took 1.58 ms. These are descriptive single-run totals under different
implementations. No speed claim. Full process 2.152 CPU s, 2.156 wall s,
766,726,144 peak bytes. Python 3.12.3, NumPy 2.5.5, torch 2.15.0+cu132,
one CPU thread.

## Audit

[Receipt](interface.json.gz), uncompressed SHA-256
`45726456d6f29d4b63a8c51e3b700d1bc5948887d24de0c32207d6fc228b1fee`.
All twelve source pins matched. The checkpoint matched the protocol
pin and the runner checked frozen state
`9a63bb9df03b6699fa3f8cfb87f6652815fe295b8064ed954f402847e975d113`
after each panel.

Run `python verify.py` here with NumPy. [Independent replay](verify.py)
checks the observations, permutation completions, signed basis products,
every possible shared layout for the outside pair, all nine memory and
answer hashes, breadth-first path tables and edit scope. That covers
36,720 terminal answers and 1,152 goal entries, counting repeated stages.
The receipt stores hashes and witnesses. Native intermediate addresses,
halt flags, refusal-time immutability and parameter checks are in-run
assertions. Rechecking those requires the pinned checkpoint and the
original runner.
