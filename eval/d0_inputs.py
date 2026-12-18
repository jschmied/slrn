"""Offline evidence for the 21/22 A-K diagnostic. No replay or data generation."""

import csv
import io
import json
import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch

from slrn import gain
from slrn.checkpoint import ResumeState, _check_read_gains
from slrn.config import resolve_config
from slrn.model import ToyModel
from slrn.train import digest, file_hash
from slrn.training import checkpoint_paths

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results/ak-read-gain-replication-2026-12-18"
ARMS = ("D0", "M0", "M0-d")
REVISION = "94921e926c545d1f8488464e049ea87f10e5e1e0"
_ENV = {
    "device": "cuda",
    "torch": "2.15.0+cu132",
    "python": "3.12.3",
    "cuda": "13.2",
    "numpy": "2.5.5",
    "precision": "fp32",
}
_BITS = ["432a9a3e", "431900b1"]
_RECEIPTS = {
    "runs.csv": "208e558fa228e287d318218c7997109107d01c5f8ca1a6a6a3c55e58f26da211",
    "gain-audit.json": "b0c6f88b1f19edb067d89e8b28bbd0d39d5282d230da3533a0f7e399ad04c11b",
    "gain-summary.json": "19633c1bfa00931a61d06b05e3dc0454ef20f8da96ce1f8369a6aecd5dd9a0f3",
    "first-query.csv": "d2cde4adde5739ef0c52994cb8c50543bec77e36a87a52b999c5440c3fc9684b",
    "training.csv": "e6b2f599d00ea3d6083751b8bff67597a1cc2a96bb64dbbcdf6d1f9150cb39b7",
}

# slrn.train.run hashed every top-level .py in these packages. Freeze the exact
# git show REVISION:path bytes so offline checks need neither Git nor a checkout
# of the old program. New analysis modules never enter the original code map.
_ORIGINAL = {
    "data/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "data/gain_audit.py": "23a291f85ee5f5cb999ddec72b1b8328e16938d686bdd6bad3c2598f1f1c0e7c",
    "data/manifests.py": "d7df9bc6cedd1fd663bc5e3ccc79e9b24a2f12f31c8fb10c8d1b0a83da2bdfcd",
    "data/oracles.py": "9dd593a3f9ded685fc195975347b613b678533bd674a598b1f3f62f6a1761a61",
    "data/synthetic.py": "2ad8c163bae6d92b7d8502f4b615a15d1ab69681ba229e80c322b447ca9a9582",
    "eval/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "eval/contributions.py": "c3995f97f537e048ffe1331ba8ebd379e17b61dde062ddd205aaaf91193cffdc",
    "eval/decision.py": "27952e7adb21c568e417f7d66cce54b7871a2a22dce1149901417f6fedcf12de",
    "eval/filter_fixture.py": "2134f37f59a4fee624517c18d02bba6aebb989f2f1af1313809f7559713c2bde",
    "eval/filters.py": "58c1936c9c9d6f594ef5cecad10f69a92cebe72a636b64ac1ee0d5969edb84fe",
    "eval/frozen.py": "51d23a8dbb38dab17f26c3102b6a4e072b19c7ab3b8f6ac4b58a03d420a3545c",
    "eval/gain_diagnostics.py": "a9d2bb8a459d7ec4142dacdc5c3d5982e5f041f55a327f1bec0b8fbc7ba798c0",
    "eval/gpu_preflight.py": "c51529997c7e5de2c7fad30de1786373829638757221a6a79426e71fb1e41084",
    "eval/screen.py": "d472122ab6d96a85742124389ca730ec02f6fbad4216ad83322edc5672ed4dcb",
    "eval/spacing.py": "567c851988483c8612f735918e825d4edf857e15318bb5a3c3b3bc83dc00655f",
    "eval/stability.py": "192cde63ecf573d570ec40b3fccc2d3015152f6571aac157ab2427455bf45124",
    "eval/state_memory.py": "442d3830d5fa22e919e6919bd2145df4facc9f81f8d1441d6a024bfb41b3646f",
    "slrn/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "slrn/attention.py": "fa1d6ccfde470d1fb94b3e3fa1bae09b2c3a528692bf5f1c66b471cf497ff27f",
    "slrn/budget.py": "dd300236e44ccca2ec40d247bfd86470fcfbb75b33f5b5d3b1484ff722765b9e",
    "slrn/calibrate_gain.py": "fd2feef82d82978b1ce3af7f8642397b87d00fafa17b7dcb80f9c544a618851e",
    "slrn/checkpoint.py": "e7eef00ec0e3fd4afec5f4225e70b1ecd7f449aa24ea6cc5ea8276a4d8d5c664",
    "slrn/config.py": "f1cf78f537ee2104bfd7667543bffbee46036f4581cde4712d234438af0bf84d",
    "slrn/filters.py": "e6fc48ec859ab2989be69c42d22f2b392fa79cda47dea44c535d49a0274a4352",
    "slrn/gain.py": "1fb7fae853185de4254e7a909c5f8b850b823063ae9c6b3e2e471a011fb6cc3b",
    "slrn/gain_preflight.py": "bb42f12537946bfa85ff138655b757720aba9b3b92a4258797308b383cc399ea",
    "slrn/gain_screen.py": "8eef11e8edb99e6b61e98b400eb86ecfdd02536ada9d799848015d31cb6d2e7f",
    "slrn/matrix_state.py": "0bed1257feaa1bb7a5b482475b6c27d358409052fcbe71d0590ec4d9a983413f",
    "slrn/model.py": "0a5ab70a4ecfbb6b010c34ca96c4c92479c7da5b07346568a84639ccb5074105",
    "slrn/preflight.py": "40fcf11ced3f81e234e5cd704b7375e39a55ee64cb9e55e96e77fb1920a2d843",
    "slrn/scan_chunked.py": "92d771d14d69b8c5a4286c3779895b497d98d00026e7656a5231784527e093b6",
    "slrn/scan_ref.py": "3eb1b61f977240e18a758451e0b799332eee993bb738f7917777207a6bd79f1d",
    "slrn/screening.py": "168f051723a1f8b8fb076a10677d69347e254270e6567ce5b69d219ea52f43a6",
    "slrn/spectral_state.py": "815da30fb97f43f72cfe7f94c47c547b38d6625a41bc00a060f1e7ebfd304e32",
    "slrn/train.py": "8501a4d0b61aa8267c7b8916425cd35030d6f5516bc8ea9ca4db9d3fefd79818",
    "slrn/training.py": "16ba9f785e5834b8fb1509debcc1a2dc311d573175c097601d84077cff00c81f",
}

# Reviewed changes through 6627283. The added single-write branches are
# inactive for these variants. Defaults are a separate input to resolve_config.
_REVIEWED = {
    "data/gain_audit.py": "c9be621f0c3c34b9627d58f4e983a921bae5ce5fcd3c186890e704ad79d099eb",
    "eval/decision.py": "4925f50e7019ac338b7eaa15aedbc09c43f71df27f7f7348dad8d7b2ae9fe378",
    "slrn/checkpoint.py": "5641aaf21997618488690ab1b97a2ef323cb39516ebd4d1abee9a4a97b7d5a09",
    "slrn/gain.py": "a419d10874288553b9acefb3b057664470624579a93ef3def0588f2616d65ec0",
    "slrn/gain_preflight.py": "b0988c8f92dfa1eb0e42b3394e5b718909d6478a4412c33557c06801c96c5809",
    "slrn/gain_screen.py": "b0be109fdfba3e1d423dc7e3efc2e7618e6cdfa46a137adc0c5155519c6941c3",
    "slrn/model.py": "2e8cb07d80da77291e8ed1739221de1f4a8daeb8ca37dd9904c34bdcbb77abf6",
    "slrn/spectral_state.py": "dac5da50ba766957e42ffc5812b0f4d51ab1261cb0ad57d37cbf1a28492416ca",
    "slrn/train.py": "172059aacee55173fd2359a2f82b92a7681e485ceb879b588e817a51345b8d5e",
}


@dataclass(frozen=True)
class VerifiedArm:
    report: dict
    weights: Path
    cases: dict[str, dict]


def _check(stage, actual, expected):
    if actual != expected:
        raise ValueError(f"{stage}: got {actual!r}, expected {expected!r}")


def _verified_bytes(path, expected):
    data = path.read_bytes()
    _check(f"{path} SHA-256", sha256(data).hexdigest(), expected)
    return data


def _options(arm, audit):
    options = gain.settings(arm, init_seed=21, data_seed=22)
    _check(f"{arm} gain bits", options["gain_bits"], _BITS if arm == "D0" else None)
    return dict(options, audit_sha256=digest(audit))


def verify_receipts() -> dict:
    """Check repository evidence and reconstruct the three original configuration hashes."""
    code = {}
    for path, original in _ORIGINAL.items():
        code[path] = file_hash(ROOT / path)
        if code[path] != original:
            _check(path, code[path], _REVIEWED.get(path, original))
    _verified_bytes(
        ROOT / "slrn/defaults.yaml",
        "71748e541dfd4d7bafe62ff5de02b46b40612f572b6597897b3a4aa025bfe55a",
    )
    files = {name: _verified_bytes(RESULTS / name, h) for name, h in _RECEIPTS.items()}
    summary = json.loads(files["gain-summary.json"])
    audit = json.loads(files["gain-audit.json"])
    record = gain.load_record()
    _check("calibration", gain.RECORD_SHA256, summary["calibration_sha256"])
    _check("gain bits", record["fp32_bits"], _BITS)
    _check("audit calibration", audit["calibration_input_sha256"], record["input_sha256"])
    _check("data seed", audit["data_seed"], 22)
    _check("screen", summary["status"], "complete")
    _check("controls", summary["chapter6"]["decision"], "screen_pass")
    _check("budget", summary["optimizer_updates"], 977)
    runs = {r["arm"]: r for r in csv.DictReader(files["runs.csv"].decode().splitlines())}
    for arm in ARMS:
        row = runs[arm]
        options = _options(arm, audit)
        _check(f"{arm} receipt gains", row["gain_bits"].split(), options["gain_bits"] or [])
        cfg = resolve_config("A-K", arm, "P1", 21, "screening") | options
        _check(f"{arm} config_hash", digest([cfg, _ENV, _ORIGINAL]), row["config_hash"])
    return {
        "revision": REVISION,
        "environment": dict(_ENV),
        "receipt_sha256": dict(_RECEIPTS),
        "original_code": dict(_ORIGINAL),
        "code": code,
        "runs": runs,
        "audit": audit,
        "summary": summary,
    }


def _run_id(arm):
    return f"{arm}_ak-read-gain-v1_init21_data22"


def _verify_json(path, expected):
    """Compare unpinned sidecars by content, rejecting ambiguous duplicate fields."""

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key")
        return obj

    try:
        actual = digest(json.loads(path.read_bytes(), object_pairs_hook=unique))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    _check(path, actual, digest(expected))


def _verify_root(root, evidence):
    # The published summary omits only these two path maps. Never follow input paths.
    reports = {arm: f"{_run_id(arm)}/0977-screening/report.json" for arm in evidence["runs"]}
    controls = {arm: f"{_run_id(arm)}/0977-validation/report.json" for arm in ("T0", "T1")}
    expected = dict(evidence["summary"], validation=[controls], reports=reports)
    _verify_json(root / "gain-summary.json", expected)
    _verify_json(root / "gain-audit.json", evidence["audit"])


def _verify_report(arm, report, row, audit):
    identity = dict(
        **_options(arm, audit),
        **_ENV,
        run_id=_run_id(arm),
        status="complete",
        revision=REVISION,
        git_commit=REVISION,
        dirty=False,
        task="A-K",
        variant=arm,
        permutation="P1",
        seed=21,
        optimizer_updates=977,
        evaluation_phase="screening",
        eval_count=1000,
        load_policy="full_load",
        train_data_hash=audit["train_sha256"]["977"],
        dataset_manifest=digest(audit["manifests"]),
        config_hash=row["config_hash"],
        checkpoint_sha256=row["checkpoint_sha256"],
        paired_sha256=row["paired_sha256"],
    )
    for key, value in identity.items():
        _check(f"{arm} report {key}", report[key], value)
    env = {key: report[key] for key in _ENV}
    _check(f"{arm} config_hash", digest([report["config"], env, _ORIGINAL]), row["config_hash"])
    batch = report["eval_batch_size"]
    if type(batch) is not int or batch < 1:
        raise ValueError(f"{arm} invalid eval_batch_size {batch!r}")
    training = report["training"]
    for key, value in {
        "task": "A-K",
        "seed": 22,
        "updates": 977,
        "train_sequences": 7816,
        "positions": 4001792,
        "config_hash": row["config_hash"],
        "train_data_hash": identity["train_data_hash"],
    }.items():
        _check(f"{arm} training {key}", training[key], value)
    ev = report["evaluation"]
    _check(f"{arm} manifests", digest(ev["manifests"]), identity["dataset_manifest"])
    _check(f"{arm} paired file", ev["paired_file"], "paired.jsonl")
    diag = ev["gain_diagnostics"]
    if (
        ev["leakage_ok"] is not True
        or not ev["leakage_checks"]
        or not ev["memory_off"]
        or any(c["max_abs"] != 0 for c in ev["leakage_checks"])
        or diag["nonquery_reads_zero"] is not True
    ):
        raise ValueError(f"{arm} failed leakage or off-query controls")
    _check(f"{arm} target-only count", diag["target_only"]["sequences"], 1000)


_QUERY = ("position", "write_position", "lag", "target", "load_at_query", "intervening_writes")


def _validate_case(row):
    case = row["case_id"]
    queries = row["query_metadata"]
    if row["queries"] != 8 or len(queries) != 8 or row["lags"] != [q["lag"] for q in queries]:
        raise ValueError(f"{case} inconsistent A1 queries or lags")
    previous = -1
    writes = set()
    for i, q in enumerate(queries):
        pos, write, lag = q["position"], q["write_position"], q["lag"]
        if not (
            all(type(q[k]) is int for k in (*_QUERY, "prediction", "correct"))
            and previous < pos < 512
            and 0 <= write < queries[0]["position"]
            and write not in writes
            and pos - write == lag
            and 128 <= lag <= 255
            and q["load_at_query"] == 16
            and 0 <= q["intervening_writes"] < 16
            and 0 <= q["prediction"] < 256
            and 0 <= q["target"] < 256
            and q["correct"] == int(q["prediction"] == q["target"])
        ):
            raise ValueError(f"{case} invalid A1 query {i}: {q!r}")
        previous = pos
        writes.add(write)
        for key in ("nll", "target_only_nll") if i == 0 else ("nll",):
            value = q.get(key)
            if type(value) is not float or not math.isfinite(value) or value < 0:
                raise ValueError(f"{case} query {i} invalid {key}: {value!r}")
    first = queries[0]
    _check(
        f"{case} first penalty",
        first["intact_minus_target_only_nll"],
        first["nll"] - first["target_only_nll"],
    )
    _check(f"{case} hits", row["correct"], sum(q["correct"] for q in queries))
    _check(f"{case} leakage", row["leakage_max_abs"], 0)


def _cases(path, expected_hash):
    cases = {}
    checksum = sha256()
    with path.open("rb") as stream:
        for index, line in enumerate(stream, 1):
            checksum.update(line)
            case = None
            try:
                row = json.loads(line)
                if (row["name"], row["split"], row["n"]) != ("A1", "far", 16):
                    continue
                case = row["case_id"]
                if not isinstance(case, str) or not case or case in cases:
                    raise ValueError(f"invalid or duplicate case ID {case!r}")
                _validate_case(row)
                cases[case] = row
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path} line {index} case {case!r}: {exc}") from exc
    _check(f"{path} SHA-256", checksum.hexdigest(), expected_hash)
    _check(f"{path} far A1 N=16 count", len(cases), 1000)
    return cases


def _match(arm, reference, cases):
    for i, (expected, case) in enumerate(zip(reference, cases, strict=True)):
        _check(f"{arm} A1 row {i}", case, expected)
        for j, (left, right) in enumerate(
            zip(reference[case]["query_metadata"], cases[case]["query_metadata"], strict=True)
        ):
            for field in _QUERY:
                _check(f"{arm} {case} query {j} {field}", right[field], left[field])


def verify_inputs(runs: Path) -> dict[str, VerifiedArm]:
    """Bind the original files to the published receipts, preserving paired file order."""
    evidence = verify_receipts()
    _verify_root(runs, evidence)
    result = {}
    for arm in ARMS:
        row = evidence["runs"][arm]
        directory = runs / _run_id(arm)
        output = directory / "0977-screening"
        report = json.loads(_verified_bytes(output / "report.json", row["report_sha256"]))
        _verify_report(arm, report, row, evidence["audit"])
        weights, metadata = checkpoint_paths(directory, 977)
        _check(f"{weights} SHA-256", file_hash(weights), row["checkpoint_sha256"])
        record = dict(report["training"], checkpoint_sha256=row["checkpoint_sha256"])
        _verify_json(metadata, record)
        cases = _cases(output / "paired.jsonl", row["paired_sha256"])
        if arm != "D0":
            ref = result["D0"]
            _check(f"{arm} batch size", report["eval_batch_size"], ref.report["eval_batch_size"])
            _match(arm, ref.cases, cases)
        result[arm] = VerifiedArm(report, weights, cases)
    return result


def load_model(arm: str, verified_arm: VerifiedArm, device) -> ToyModel:
    """Load only the pinned model state, leaving optimizer and RNG states untouched."""
    if arm not in ARMS or arm != verified_arm.report["variant"]:
        raise ValueError(f"unexpected checkpoint arm {arm}")
    # Recheck the exact bytes passed to the restricted loader, even if the file
    # or the caller's mutable report changed since verify_inputs.
    evidence = verify_receipts()
    expected = evidence["runs"][arm]["checkpoint_sha256"]
    _check(f"{arm} checkpoint receipt", verified_arm.report["checkpoint_sha256"], expected)
    raw = _verified_bytes(verified_arm.weights, expected)
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    state = ResumeState("A-K", 22, 977)
    _check(f"{arm} version", saved["version"], "v0.11")
    _check(f"{arm} identity", saved["identity"], ("A-K", arm, "P1"))
    _check(f"{arm} state", ResumeState(**saved["state"]), state)
    _check(f"{arm} cursor", saved["cursor"], state.cursor)
    _check(f"{arm} positions", saved["positions"], state.positions)
    if "derivation_sha256" in saved:
        raise ValueError(f"{arm} unexpected single-write checkpoint")

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(21)
        model = ToyModel(arm, "A-K", "P1").float()
    options = _options(arm, evidence["audit"])
    gain.install(model, options)
    _check_read_gains(saved, model)
    for name, value in saved["model"].items():
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"{arm} invalid FP32 weight {name}")
    model.load_state_dict(saved["model"], strict=True)
    gain.check(model, options)
    return model.eval().to(device)
