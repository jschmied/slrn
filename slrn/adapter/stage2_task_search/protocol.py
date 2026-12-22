"""Only admit the frozen text snapshots and the completed historical receipts."""

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import PINS, sha, verify
from ..stage2_3b import protocol as pilot
from ..stage2_3b.snapshot import MODEL
from ..stage2_fresh.inputs import digest
from ..stage2_value_position import protocol as vp
from .inputs import PRIOR

BASE = "9ed58e266f812e80f91aa6435e89e2e4870a5399"
PLAN = "d7682226c1f87d0ce61e8634bfceb18f566d10e5f7c804809951f43233fdf520"
DATA = "c13ab7c5e1ed601479d53eca83c847d9e1b00d2bb1c63868da4da7a69b51252e"
VP = "b8ab13075e70777d39f4529a547d74a394a474d73b3bfbc7391b76f65af93b42"
PILOT = "2030acfbec6a704932ae8dc28ab1774b76a04a66c473c472c7f0bfc2bfe8a68b"
STATES = {
    "1.5": "f148f39a30cf652d3f348b9aa3f3e2b4217fc7add1d357801f38014f5e15faa3",
    "3": "3f578dae9b621efba440124ff7df7d74416ce7695034dfcde942f7483e5c2286",
}
ROOT = Path(__file__).resolve().parents[1]


def admit(args):
    require(
        sha(ROOT.parents[1] / "docs/adapter-stage2-task-search.md") == PLAN, "registration drift"
    )
    v, p = receipt(args.value_position, VP)
    b, q = receipt(args.pilot_3b, PILOT)
    prior, fresh, inter = vp.admit_single(args)
    m = json.loads((args.value_position / "manifest.json").read_text())
    for r, plan in ((v, p), (b, q)):
        require(
            r["decision"] == "stop_for_review"
            and r["frozen"]
            and r["updates"] == r["teacher_calls"] == 0
            and r["total_s"] <= 600
            and all(sha(ROOT / k) == h for k, h in plan["source"].items())
            and all(plan[k] == prior[k] for k in ("libraries", "device", "cuda")),
            "parent drift",
        )
    require(
        v["bypass"]
        and v["parity"]
        and len(v["files"]) == 21
        and len(v["budgets"]) == 16
        and all(x["admitted"] for x in v["budgets"])
        and p["protocol_sha256"] == vp.PLAN
        and p["single_fact_sha256"] == vp.SINGLE
        and p["data_sha256"] == digest(m) == vp.DATA
        and m["union"] == PRIOR
        and m["distinct"] == 13808
        and p["model"] == PINS["1.5"] == prior["model"]
        and q["protocol_sha256"] == pilot.PLAN
        and q["model"] == MODEL
        and b["state_sha256"] == STATES["3"]
        and b["interpretation"] == "screen_miss"
        and all(
            PINS["1.5"]["files"][k] == MODEL["files"][k]
            for k in ("tokenizer.json", "tokenizer_config.json")
        ),
        "lineage drift",
    )
    return p, fresh, inter, prior["data"]


@contextmanager
def small_snapshot(path):
    with TemporaryDirectory(prefix="slrn-small-") as temp:
        view = Path(temp)
        for name in PINS["1.5"]["files"]:
            (view / name).symlink_to((path / name).resolve())
        verify(view, "1.5", False)
        verify(view, "1.5", True)
        yield view
