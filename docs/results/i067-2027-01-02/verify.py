"""Verify the frozen audit receipt and tabulate every arm without refitting."""

import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    root = Path(__file__).resolve().parent
    src = root.parents[2] / "slrn"
    raw = gzip.decompress((root / "scaling.json.gz").read_bytes())
    assert (
        sha256(raw).hexdigest()
        == "3d3d87ccab67fc565957142f2e4f55f48c76b575e90eb94a170ac2e9b8a7139f"
    )
    r = json.loads(raw)
    assert r["complete"] and r["mode"] == "audit" and len(r["rows"]) == 64
    for name, pin in {**r["pins"], "ig_scaling.py": r["source_sha256"]}.items():
        assert sha256((src / name).read_bytes()).hexdigest() == pin
    assert len(r["frozen"]) == 7
    for h in (True, False):
        for n in ("32", "64", "128"):
            for name in sorted(r["rows"][0]["fits"][n]):
                rows = [a["fits"][n][name] for a in r["rows"] if a["hidden"] == h]
                assert len(rows) == 32
                acc = [
                    100 * sum(r[k]["within"] for r in rows) / sum(r[k]["n"] for r in rows)
                    for k in ("train", "inside", "outside")
                ]
                curve = np.sum([r["clipped"] for r in rows], axis=0)
                raw_curve = np.sum([r["raw"] for r in rows], axis=0)
                assert np.array_equal(curve[:, 1], raw_curve[:, 1])
                print(
                    "hidden" if h else "identity",
                    n,
                    name,
                    np.round(acc, 3),
                    curve[:, 1],
                    curve[-1, 4:],
                    np.median([r.get("condition", [0]) for r in rows]),
                    round(sum(r["fit_s"] for r in rows), 4),
                )


if __name__ == "__main__":
    main()
