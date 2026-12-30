# Third-party notices

SLRN is licensed under the Apache License 2.0 (see LICENSE). This file lists every file or
substantial fragment copied or adapted from another project.

Rules for adding an entry:

* Copy only from code under an Apache-2.0-compatible licence (MIT, BSD, ISC, Apache-2.0, or
  similar permissive terms). No GPL/AGPL/LGPL code, no code without a licence, and no code whose
  licence adds field-of-use or user restrictions.
* Keep the original copyright and licence header in the copied file, and add a line saying
  that the file was modified and where it came from.
* For Apache-2.0 sources, carry over the relevant parts of their NOTICE file into ours.
* Add one row below per source, with the pinned commit.

| SLRN file(s) | Source project | Upstream path and commit | Licence | Modified |
| --- | --- | --- | --- | --- |
| `slrn/i015b.py`, `slrn/m7_spinor.py` (rotation construction) | AndrewPawlowski, answer to our spinor challenge (gist) | https://gist.github.com/AndrewPawlowski/7f4e0c21f727e66e00394c17efd5977d `solve_s5_spinor.py`, `fuzz_verify.py` @ 72adab3134966b0619b6f805b9ea897e681289f3 | none stated; used with the author's submission to our challenge (owner go 2026-12-30) | i015b: verbatim plus ablation subclasses; m7_spinor: construction re-expressed for M7's tracker interface |
