"""Pin development histories and the complete P3 receipt."""

import hashlib
import json

from ..bench import require
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..p3_kv.protocol import ANGLES, NOISE_SEED, SENSITIVITY
from ..p3_kv.protocol import specification as parent
from .inputs import COUNT, LOADS, SEED
from .metrics import DRAWS, FAMILY
from .metrics import SEED as BOOTSTRAP

P3 = "941d512c65f9725d19aabc56d5627ab92ce564c32c6a952c112b5dd4e56d5e06"
DATA = "818aa012559bf642c15ed01b0b4d8fc865135901f3583c0e24f2d5835ed354bd"
LIMIT = 2100
STUDY = 1500


def admit(root, common, ridge):
    r, p = receipt(root, P3)
    writers = {k: common["data"]["writers"][k] for k in ("calibration", "dev")}
    require(
        p["source"] == sources("p3_kv")
        and p["common"] == common
        and all(p[k] == v for k, v in parent(ridge, writers).items())
        and r["sensitivity_sha256"] == SENSITIVITY
        and r["decision"] == "stop_for_review"
        and r["dev_passes"] == 157
        and r["updates"] == r["train_passes"] == 0
        and all(r[k] for k in ("frozen", "diagnostic_only", "baseline_verified"))
        and len(r["files"]) == 25
        and r["total_s"] <= p["timeout_s"] == 900,
        "P3 drift",
    )
    return r


def specification(ridge, plans, prior):
    require(
        all(v["scale"] == ridge["checks"][k]["scale"] for k, v in prior["checks"].items()),
        "H2 scale drift",
    )
    data = {str(n): plans[n][2] for n in LOADS}
    require(
        hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() == DATA,
        "load manifest drift",
    )
    return {
        "p3_sha256": P3,
        "p3_revision": "2fcd5d01a76f256beeac9374a6324e077670060a",
        "data": data,
        "data_sha256": DATA,
        "data_seed": SEED,
        "histories_per_load": COUNT,
        "loads": list(LOADS),
        "angles_rad": ANGLES,
        "noise_seed": NOISE_SEED,
        "scales": {k: v["scale"] for k, v in prior["checks"].items()},
        "ridge": 1 / 256,
        "beta": prior["temperature"]["beta"],
        "cap": 65536,
        "exploratory_cap": 32768,
        "primary": "COMMON clean full T minus each capped KV",
        "family": FAMILY,
        "alpha": 0.05,
        "draws": DRAWS,
        "bootstrap_seed": BOOTSTRAP,
        "study_limit_s": STUDY,
        "train_passes": 0,
        "updates": 0,
        "diagnostic_only": True,
    }
