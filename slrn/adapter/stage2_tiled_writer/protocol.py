"""Admit the archived failure and reconstruct exactly one fixed bank."""

from pathlib import Path

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_batched_writer import inputs
from ..stage2_fresh.inputs import digest
from ..stage2_task_search.protocol import ROOT

BASE = "61e1b20f0d1f0ebd78990a42d3b16b14ac0faa88"
PLAN = "942ea110a78e8f76f4905916150f87c0df8233885c1748fd6008b941c10fbcc2"
WD = "1953d3881d59ecf6122a55d420f6dde6536420f60b6c44e2899d1c8c4a889eb7"
TRACE = "47f727177a4dfdc46655bbe8c18184faf20758f643ef1c8a33384ffac75026d7"
BW = "fd046054072b37093dccd72179e5730993c438d96d5e1cd0ec7c9a4fdfdb528e"
CASE = "50c723bbf2de0774026c9048001643756ce53728bd20562994357d8260170e17"
STATE = "20da5096e46b85c62ba147edeedba9dfb0ab2e13fddf86e0ab08ed60bf2bab36"


def sources():
    return {f.name: sha(f) for f in sorted(Path(__file__).parent.glob("*.py"))}


def admit_inputs(args):
    docs = ROOT.parents[1] / "docs"
    require(
        sha(docs / "adapter-stage2-tiled-writer.md") == PLAN
        and sha(docs / "adapter-stage2-batched-writer.md") == inputs.PLAN
        and digest(sources()) == args.source_sha256,
        "registration or tiled source drift",
    )
    result, plan = receipt(args.batched_writer, BW)
    require(
        result["status"] == "fail"
        and not result["parity"]
        and result["worker_rc"] == 0
        and result["state_sha256"] == STATE
        and len(result["files"]) == 150
        and result["files"]["iw1-2.npz"] == CASE
        and plan["protocol_sha256"] == inputs.PLAN,
        "bw1 receipt drift",
    )
    original = {
        str(f.relative_to(ROOT)): sha(f)
        for f in ROOT.rglob("*.py")
        if f.parent != Path(__file__).parent
    }
    require(original == plan["source"], "bw1 source drift")
    parent, panels, pins = inputs.admit(args)
    require(
        pins == plan["parents"]
        and all(
            plan[k] == parent[k]
            for k in (
                "model",
                "model_sha256",
                "common_sha256",
                "probes_sha256",
                "libraries",
                "device",
                "cuda",
            )
        ),
        "bw1 parent drift",
    )
    trace, wp = receipt(args.writer_divergence, WD)
    require(
        wp["protocol_sha256"] == TRACE
        and wp["parents"] == {"bw1": BW, "case": CASE, **pins}
        and trace["status"] == "observed"
        and trace["bw1_status"] == "fail"
        and trace["state_sha256"] == STATE
        and trace["worker_rc"] == 0
        and len(trace["files"]) == 11,
        "wd1 receipt drift",
    )
    return plan, panels, {"bw1": BW, "wd1": WD, "case": CASE, **pins}
