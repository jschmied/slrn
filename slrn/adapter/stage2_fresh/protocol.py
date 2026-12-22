"""Receipt chain and frozen weight identities. No historical scores enter the evaluation."""

import json

from ..bench import require
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_h2.protocol import SWAP
from ..stage2_swap.protocol import TRACE
from ..stage2_trace.protocol import RUN

H2 = "a0e7e350545eecdcc7d9ce78c8c6977f2fb8cec7fed82975cd2cd538f11a090a"
WEIGHTS = {
    "FC256": "ab11ac5e3f2e15940d1596b287a80d5c1dac93a15dc25defc30a5dccdf3ac3d8",
    "NC256": "cb7dab9ef8ec5f5b1785e7599b4b60b2eedcb77f52fd0f214e2ea91fcfc7e157",
    "KV": "d7c4ceeaef5448666c81591768d7b67bcf0b38faa66636eae1faca7ca8e65beb",
}
CAL = "280529f29a8f15bf83e09f313dbbd0cbcd45888d2fa19859a50287bc4cc7bbd9"
RATIO = 0.5345966219902039
SCALE = 5.803248501732393
READERS = tuple(WEIGHTS)
DRAWS = 100_000
TAIL = 0.05 / 12


def admit_parents(args):
    parents = {}
    for name, pin, package in (
        ("stage2", RUN, "stage2"),
        ("trace", TRACE, "stage2_trace"),
        ("swap", SWAP, "stage2_swap"),
        ("h2", H2, "stage2_h2"),
    ):
        result, plan = receipt(getattr(args, name), pin)
        require(plan["source"] == sources(package) and result["frozen"], "parent code drift")
        for prior, expected in parents.items():
            require(plan[prior + "_sha256"] == expected, "parent chain drift")
        parents[name] = pin
    require(
        result["updates"] == 1024
        and result["replayed"]
        and result["fresh_dev_required"]
        and result["dev_use"] == 4
        and result["primary"] == 256
        and result["decision"] == "stop_for_review"
        and plan["scale"] == SCALE,
        "H2 provenance drift",
    )
    path = args.h2 / "calibration.json"
    require(
        sha(path) == CAL and json.loads(path.read_text())["median"] == result["ratio"] == RATIO,
        "calibration drift",
    )
    for reader, pin in WEIGHTS.items():
        path = (
            args.site_scale / "COMMON-H2.safetensors"
            if reader == "KV"
            else args.h2 / (reader + ".safetensors")
        )
        require(sha(path) == pin, "reader drift " + reader)
    return parents, plan
