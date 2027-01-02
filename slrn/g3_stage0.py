"""G3 proposer engineering screen. CPU only. See docs/plan/g3-stage0-run.md."""

import argparse
import ctypes
import os
import platform
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

START = time.monotonic()
LIMIT = 3600
MEM = 4 << 30
CAPS = {"proof": 600, "fixtures": 600, "paths": 1200, "screen": 600, "recount": 600}
DESIGN = "f1f64379da6a024294f1f0d1ea2c5ce88c3ee56b8c1986b74bb1fd207ad9af37"
BASE = Path(__file__).resolve().parent
THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)
ROOT = 891861
SYNTHETIC = 0


def bootstrap():
    for k in THREADS:
        os.environ[k] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_DYNAMIC"] = "FALSE"
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(LIMIT)


if __name__ == "__main__":
    bootstrap()

import json
from contextlib import contextmanager

import scipy
import torch

from . import frozen_study as fs
from . import g3_checks as checks
from . import g3_meter as meter
from .frozen_study import check


def pins():
    paths = sorted(BASE.glob("g3_*.py")) + [BASE / "g3_batch.c", Path(fs.__file__)]
    check(fs.sha(BASE.parent / "docs/plan/g3-learned-proposer.md") == DESIGN, "design drift")
    return {
        "design": DESIGN,
        "source": {p.name: fs.sha(p) for p in paths},
        "python": sys.version,
        "os": platform.platform(),
        "numpy": fs.np.__version__,
        "torch": str(torch.__version__),
        "scipy": scipy.__version__,
        "schema": 1,
        "wall": LIMIT,
        "bytes": MEM,
        "caps": CAPS,
        "methods": list(meter.ORDER),
        "rounds": meter.ROUNDS,
        "horizon": meter.HORIZON,
    }


def peak():
    return max(
        resource.getrusage(k).ru_maxrss for k in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    ) * (1 if sys.platform == "darwin" else 1024)


def affinity():
    return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []


def limit(smoke):
    check(smoke or (sys.platform == "linux" and len(affinity()) == 1), "Linux CPU pin")
    if sys.platform != "linux":
        return "portable smoke RSS sampling"
    # CUDA-enabled PyTorch can reserve file-backed mappings above 4 GiB
    # at import even without a context. Bound data and monitor actual RSS.
    _, hard = resource.getrlimit(resource.RLIMIT_DATA)
    bound = MEM if hard == resource.RLIM_INFINITY else min(MEM, hard)
    resource.setrlimit(resource.RLIMIT_DATA, (bound, bound))
    return "RLIMIT_DATA and peak RSS"


def read(path):
    return json.loads(path.read_text())


def folder(out):
    return out.with_name(out.name + ".d")


def compile_policy(root):
    path = root / "batch.so"
    args = ["cc", "-O3", "-std=c11", "-fPIC", "-shared", str(BASE / "g3_batch.c"), "-o", str(path)]
    subprocess.run(args, check=True, timeout=60)
    fn = ctypes.CDLL(str(path)).next_batch
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int8),
    ]
    fn.restype = ctypes.c_int
    return fn, {
        "binary": fs.sha(path),
        "compiler": subprocess.check_output(
            ["cc", "--version"], text=True, timeout=10
        ).splitlines()[0],
        "flags": args[1:5],
        "bytes": path.stat().st_size,
    }


def verify_evidence(out, info):
    root = folder(out)
    smoke = info["mode"] == "smoke"
    check(
        info["mode"] in ("smoke", "formal")
        and info["seed"] == (SYNTHETIC if smoke else ROOT)
        and info["source_sha256"] == fs.sha(__file__)
        and info["helper_sha256"] == fs.sha(fs.__file__),
        "exposure",
    )
    bound = read(root / "pins.json")
    local = pins()
    # Pure tape verification can run on a different architecture. Keep
    # producer environment pins bound in the receipt. Never load batch.so.
    runtime = {"python", "os", "numpy", "torch", "scipy"} if info["complete"] else set()
    check(
        bound == info["pins"]
        and set(bound) == set(local)
        and all(bound[k] == v for k, v in local.items() if k not in runtime),
        "pins",
    )
    check(
        set(info["files"])
        == {
            "pins.json",
            "batch.so",
            "worlds.json",
            "paths.gz",
            "screen.gz",
            "dry.json",
            "result.json",
        },
        "file list",
    )
    for name, pin in info["files"].items():
        check(fs.sha(root / name) == pin, "drift " + name)
    check(
        info["build"]["binary"] == info["files"]["batch.so"]
        and info["exhaust"] == checks.exhaust()
        and info["separation"] == checks.separation(),
        "independent fixtures",
    )
    check(
        info["manifest"] == info["files"]["worlds.json"]
        and info["cuda_visible"] == ""
        and all(info["threads"].get(k) == "1" for k in THREADS)
        and (smoke or len(info["cpu"]) == 1),
        "dispatch or manifest",
    )
    dry = read(root / "dry.json")
    check(
        info["taint"] == {"public_only": True, "worlds": 12 if smoke else 48}
        and dry["weights"] == info["weights"]
        and info["peak_bytes"] <= MEM,
        "frozen model or cap",
    )
    result = meter.recount(root, read(root / "worlds.json"), dry, smoke)
    check(result == read(root / "result.json"), "mismatched recount")
    return result


def recount(out):
    info = read(out)
    check(
        info["complete"]
        and info["recounted"]
        and info["wall"] <= LIMIT
        and set(info["durations"]) == set(CAPS)
        and all(0 <= info["durations"][k] <= v for k, v in CAPS.items()),
        "incomplete",
    )
    result = verify_evidence(out, info)
    check(result["decision"] == info["decision"], "decision")
    return result


def run(out, smoke, ledger):
    root = folder(out)
    check(
        not out.is_symlink() and not out.exists() and not root.exists() and not root.is_symlink(),
        "fresh destination",
    )
    check(smoke == (ledger is None), "mode mismatch")
    control = limit(smoke)
    origin = START
    info = {
        "pins": pins(),
        "durations": {},
        "files": {},
        "complete": False,
        "decision": "UNRESOLVED",
        "mode": "smoke" if smoke else "formal",
        "cpu": affinity(),
        "peak_bytes": 0,
        "memory_control": control,
        "threads": {k: os.environ.get(k) for k in THREADS},
        "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    root.mkdir()
    fs.save(root / "pins.json", info["pins"])
    deadline = origin + LIMIT

    def guard():
        info["peak_bytes"] = max(peak(), info["peak_bytes"])
        check(info["peak_bytes"] <= MEM, "4 GiB")
        if time.monotonic() >= deadline:
            raise TimeoutError(info.get("phase", "start"))
        check(
            torch.get_num_threads() == torch.get_num_interop_threads() == 1
            and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and not torch.cuda.is_initialized()
            and affinity() == info["cpu"],
            "dispatch drift",
        )

    @contextmanager
    def phase(name):
        nonlocal deadline
        start = origin if name == "proof" else time.monotonic()
        deadline = min(start + CAPS[name], origin + LIMIT)
        guard()
        signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
        info["phase"] = name
        print("G3", name, round(start - origin, 3), flush=True)
        fs.save(out if "source_sha256" in info else root / "partial.json", info)
        try:
            yield
            guard()
        finally:
            info["durations"][name] = time.monotonic() - start
            deadline = origin + LIMIT
            signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))

    try:
        with phase("proof"):
            fn, info["build"] = compile_policy(root)
            info["exhaust"] = checks.exhaust()
        with phase("fixtures"):
            info["separation"] = checks.separation()
            guard()
            receipt = fs.start(
                out,
                smoke,
                ledger,
                study="G3 stage 0",
                source=__file__,
                smoke_seed=SYNTHETIC,
                formal_seed=ROOT,
            )
            info.update(receipt)
            fs.save(out, info)
            worlds = list(meter.cases(info["seed"], smoke))
            fs.save(root / "worlds.json", worlds)
            worlds = read(root / "worlds.json")
            meter.audit_cases(worlds, smoke)
            info["manifest"] = fs.sha(root / "worlds.json")
            info["files"]["worlds.json"] = info["manifest"]
            info["files"]["pins.json"] = fs.sha(root / "pins.json")
            info["files"]["batch.so"] = info["build"]["binary"]
            check(pins() == info["pins"], "changed source")
        with phase("paths"):
            meter.write_tape(root / "paths.gz", worlds, fn, None, guard, info)
            info["files"]["paths.gz"] = fs.sha(root / "paths.gz")
        with phase("screen"):
            seed = int(
                meter.w.stream((info["seed"], 0, 0, 16, 4), 10).bit_generator.random_raw()
            ) & ((1 << 63) - 1)
            info["model_seed"] = seed
            torch.random.default_generator.manual_seed(seed)
            model = meter.proxy.Proposer().eval()
            info["weights"] = meter.proxy.fingerprint(model)
            info["parameters"] = sum(t.numel() for t in model.parameters())
            info["taint"] = meter.taint(worlds, model)
            check(all(t.device.type == "cpu" for t in model.parameters()), "CPU required")
            meter.write_tape(root / "screen.gz", worlds, fn, model, guard, info)
            info["files"]["screen.gz"] = fs.sha(root / "screen.gz")
            dry = meter.proxy.dry(model, meter.dry_batch(worlds))
            fs.save(root / "dry.json", dry)
            info["files"]["dry.json"] = fs.sha(root / "dry.json")
        with phase("recount"):
            result = meter.recount(root, worlds, dry, smoke)
            fs.save(root / "result.json", result)
            info["files"]["result.json"] = fs.sha(root / "result.json")
            check(result == verify_evidence(out, info), "recount")
            info["recounted"] = True
        guard()
        info.update(complete=True, phase="complete", decision=result["decision"])
        return result
    except BaseException as exc:
        info.update(error=str(exc), decision="UNRESOLVED", complete=False)
        raise
    finally:
        info["wall"] = time.monotonic() - origin
        info["peak_bytes"] = max(peak(), info["peak_bytes"])
        fs.save(out if "source_sha256" in info else root / "partial.json", info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--exposure-log", type=Path)
    mode.add_argument("--recount", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.recount:
        limit(True)
        result = recount(args.recount)
        print("G3 stage 0 recount passed")
    else:
        check(args.out is not None, "--out required")
        result = run(args.out, args.smoke, args.exposure_log)
    print("order/actions/family  proxy misses  training misses  stop")
    for x in result["table"]:
        print(x["cell"], x["proxy_miss"], x["training_miss"], x["stop"])
    print(result["decision"])


if __name__ == "__main__":
    main()
