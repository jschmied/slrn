"""Frozen readers under one persistent state cap. No test or confirmation access."""

from ..addressing.polarity import ARMS
from ..bench import require
from ..h2_assignment.protocol import MAX_BYTES, PINS, RIDGE
from ..h2_interference.protocol import ASSIGNMENT, CONDITIONS
from ..h2_sensitivity.protocol import FINE, INTERFERENCE
from ..h2_sensitivity.protocol import specification as previous
from ..interference.inputs import sources
from ..lm_read.inputs import receipt

SENSITIVITY = "97c286ca488e5821acf4cb52d85bb054e68bae89b52ed3cad00140f33ac14926"
PARENTS = PINS | {
    "ridge_sha256": RIDGE,
    "assignment_sha256": ASSIGNMENT,
    "interference_sha256": INTERFERENCE,
}
READERS = ("T", "hard", "soft")
ANGLES = {"clean": 0.0, "isotropic": 0.10, "directed": 0.40}
NOISE_SEED = 83
MASS = 0.99
CAP = 256.0
STATE_BYTES = 65536


def admit_sensitivity(root, common, ridge):
    r, p = receipt(root, SENSITIVITY)
    writers = {k: common["data"]["writers"][k] for k in ("calibration", "dev")}
    require(
        p["common"] == common
        and p["source"] == sources("h2_sensitivity")
        and all(p[k] == v for k, v in previous(ridge, writers).items())
        and all(r[k] == p[k] == v for k, v in PARENTS.items())
        and r["decision"] == "stop_for_review"
        and all(r[k] for k in ("diagnostic_only", "baseline_verified", "frozen"))
        and r["total_s"] <= p["timeout_s"] == 900
        and len(r["files"]) == 13
        and r["artifact_bytes"] < MAX_BYTES
        and r["updates"] == r["train_passes"] == 0
        and r["dev_passes"] == 187
        and sum(map(len, r["replay_sha256"].values())) == 1055,
        "sensitivity receipt drift",
    )
    return r


def specification(ridge, writers):
    return {
        **PARENTS,
        "sensitivity_sha256": SENSITIVITY,
        "sensitivity_revision": "5917f0752917cda2b3fe5ce2cadf3f802c7f8935",
        "heads": list(ARMS),
        "readers": list(READERS),
        "conditions": list(CONDITIONS),
        "writers": writers,
        "site": "after_final_norm",
        "bridge": "direct H2",
        "scales": {a: ridge["checks"][a]["scale"] for a in ARMS},
        "angles_rad": ANGLES,
        "noise_seed": NOISE_SEED,
        "ridge": FINE,
        "state_cap": STATE_BYTES,
        "winning_mass": MASS,
        "inverse_temperature_cap": CAP,
        "logits": "BF16 upper bits as uint16",
        "baseline_passes": 31,
        "dev_passes": 157,
        "updates": 0,
        "train_passes": 0,
        "max_bytes": MAX_BYTES,
        "diagnostic_only": True,
        "draws": 10000,
        "bootstrap_seed": 65,
    }
