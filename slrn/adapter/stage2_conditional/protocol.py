"""Bind the one-template screen to the sealed #83 miss and its upstream receipts."""

import json

from ..bench import require
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..stage2_format import protocol as fmt
from ..stage2_fresh.inputs import digest

BASE = "0b5157c891891b0dfbe702853afe7dc3f7e57680"
PLAN = "e04bf91153bc34c25ec66e788a35671ebe4df65c0e2912b5b83ec7090b48f1fa"
FORMAT = "37c0347325e03cd678587f9ed010817799a33b4ebaa8ea6209e27dc80093b481"
DATA = "e4e0f8dd8233e5395fd7c9ba2d3787945a7b8f7c44f9c4bf81e952bf942a8395"


def admit_format(args):
    r, p = receipt(args.format_run, FORMAT)
    pilot, fresh, inter, repl = fmt.admit_pilot(args)
    batches = {f"screen-{i}.npz" for i in range(8)}
    selection = json.loads((args.format_run / "selection.json").read_text())
    require(
        r["decision"] == "stop_for_review"
        and r["interpretation"] == "screen_miss"
        and r["frozen"]
        and not r["passed"]
        and r["updates"] == r["teacher_calls"] == 0
        and r["winner"] is r["validation"] is r["screen"]["winner"] is None
        and set(r["files"]) == batches | {"manifest.json", "selection.json", "preflight.json"}
        and {f.name for f in args.format_run.glob("*.npz")} == batches
        and not any(args.format_run.glob("validation*"))
        and selection
        == {
            "files": {k: r["files"][k] for k in batches},
            "screen": r["screen"],
            "manifest_sha256": r["files"]["manifest.json"],
            "plan_sha256": r["plan_sha256"],
        }
        and p["composition_sha256"] == fmt.COMP
        and p["source"] == sources("stage2_format")
        and p["protocol_sha256"] == fmt.PLAN
        and p["data_sha256"] == fmt.DATA
        and digest(p["model"]) == p["model_sha256"]
        and all(p[k] == pilot[k] for k in ("model", "libraries", "device", "cuda")),
        "format receipt drift",
    )
    return pilot, fresh, inter, repl, r["state_sha256"]
