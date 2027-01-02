"""One isolated service process per pipeline. Timers exclude IPC and grading."""

import multiprocessing as mp
import os
import resource
import subprocess
import sys
import time
import traceback
from hashlib import sha256

import numpy as np
import torch

from . import orl3_engines as eng
from .frozen_study import check
from .orl3_controls import controls


def fits_memory(host, device):
    return host <= 6 << 30 and device <= 4 << 30 and host + device <= 8 << 30


def sample_memory(pids, reserved):
    pss = 0
    for pid in pids:
        with open(f"/proc/{pid}/smaps_rollup") as src:
            pss += next(int(x.split()[1]) * 1024 for x in src if x.startswith("Pss:"))
    info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    used = 0
    for line in info.splitlines():
        pid, mb = line.split(",", 1)
        if int(pid) in pids and mb.strip().isdigit():
            used += int(mb) << 20
    return pss, max(reserved, used), info


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def state_hash(model):
    h = sha256()
    for v in model.state_dict().values():
        h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()


class Service:
    def __init__(self, folder, family, s2, pins):
        self.family = family
        self.gpu = family.endswith("cuda") or family == "native"
        self.s2, self.pins = s2, pins
        self.loaded = {}
        self.load_cost = {}
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        if self.gpu:
            torch.cuda.set_device(0)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            check(torch.cuda.get_device_capability() == (12, 1), "require sm_121")
            torch.cuda.synchronize()
        self.libs = eng.Libraries(folder, self.gpu) if family != "native" else None
        # CPU alternatives with four workers rely on explicit OpenMP places.
        if family != "external-cpu":
            os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})

    def model(self, setting, b):
        if self.family != "native":
            return None
        from .ec5_run import _load_frozen_core

        seed = 891601 + b
        device = setting.split("-")[1]
        k = f"{device}.{seed}"
        if k not in self.loaded:
            t = time.perf_counter()
            model = _load_frozen_core(self.s2, "B6b-A", seed, self.pins[seed], device)
            self.loaded[k] = model, state_hash(model)
            self.load_cost[k] = time.perf_counter() - t
        return self.loaded[k][0]

    def inspect(self):
        for model, digest in self.loaded.values():
            check(state_hash(model) == digest, "core mutation")
        return {
            "rss": peak(),
            "reserved": torch.cuda.max_memory_reserved() if self.gpu else 0,
            "allocated": torch.cuda.max_memory_allocated() if self.gpu else 0,
            "loads": self.load_cost,
            "affinity": sorted(os.sched_getaffinity(0)),
            "pid": os.getpid(),
        }

    def call(self, op, setting, b, *args):
        model = self.model(setting, b)
        if op == "load":
            return self.load_cost.copy()
        if op == "controls":
            return controls(setting, self.libs, model, *args)
        if op == "probe":
            r, a, authorization = args
            obj = eng.install(setting, self.libs, model, r, *authorization)
            if model is not None:
                obj.probe()
            return dict(
                zip(("result", "trace"), (x.tobytes().hex() for x in obj.run(a, True)), strict=True)
            )
        if op == "diagnostic":
            return diagnostic(setting, self.libs, model, *args)
        return measure(setting, self.libs, model, *args)


def measure(setting, libs, core, record, a, count, authorization):
    gpu = "-cuda-" in setting
    key, manifest = authorization
    if gpu:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
    # Host answers are retained until after the interval. Require every copy
    # to be identical before storing one lossless representative and count.
    answers = []
    if gpu:
        start.record()
    cpu = time.process_time_ns()
    wall = time.perf_counter_ns()
    for _ in range(count):
        obj = eng.install(setting, libs, core, record, key, manifest)
        size = obj.bytes
        answer, _ = obj.run(a)
        answers.append(answer)
        del obj
    if gpu:
        end.record()
        torch.cuda.synchronize()
    ns = time.perf_counter_ns() - wall
    cpu = time.process_time_ns() - cpu
    check(all(np.array_equal(answers[0], x) for x in answers[1:]), "repeat mismatch")
    return {
        "ns": ns,
        "cpu_ns": cpu,
        "count": count,
        "event_ms": start.elapsed_time(end) if gpu else None,
        "result": answers[0].tobytes().hex(),
        "runtime_bytes": size,
        "host_io": a.nbytes + answers[0].nbytes,
        "record_bytes": len(record),
        "host_answers": count * answers[0].nbytes,
        "model_bytes": sum(x.nbytes for x in core.state_dict().values()) if core else 0,
        "device_io": (a.nbytes + answers[0].nbytes) if gpu and not core else 0,
        "graph_payload_bytes": len(a) * max(2, int(a[:, 2].max())) * 436 if core else 0,
        "graph_key_bytes": max(2, int(a[:, 2].max())) * 192 if core else 0,
        "query_bytes": len(a) * 192 if core else 0,
        "model_input_device": gpu and core is not None,
    }


@torch.inference_mode()
def diagnostic(setting, libs, model, r, a, authorization):
    from . import ec2
    from .orl3_native import straight

    result = measure(setting, libs, model, r, a, 1, authorization)
    if "-cuda-" in setting:
        obj = eng.install(setting, libs, model, r, *authorization)
        if model is not None:
            data = (
                torch.as_tensor(ec2.node_dictionary()[512:575], device="cuda"),
                torch.as_tensor(straight(a), device="cuda"),
                *torch.tensor(a[:, :3].astype(np.int64), device="cuda").T,
            )
        else:
            data = torch.tensor(a, device="cuda")
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        torch.cuda.synchronize()
        start.record()
        out, _ = obj.resident(data)
        end.record()
        end.synchronize()
        result["resident_ms"] = start.elapsed_time(end)
        check(result["result"] == out.cpu().numpy().tobytes().hex(), "resident")
    return result


def child(conn, folder, family, s2, pins):
    try:
        # A child must not outlive a terminated dispatcher parent.
        if sys.platform == "linux":
            import ctypes

            ctypes.CDLL(None).prctl(1, 9, 0, 0, 0)
        service = Service(folder, family, s2, pins)
        conn.send(service.inspect())
        while True:
            msg = conn.recv()
            if msg is None:
                break
            ans = service.inspect() if msg[0] == "status" else service.call(*msg)
            conn.send(ans)
            del msg, ans
    except EOFError:
        pass
    except BaseException:  # noqa: BLE001 - report remote failure and terminate
        conn.send(RuntimeError(traceback.format_exc()))
    finally:
        conn.close()


def family(setting):
    return "native" if setting.startswith("native") else "-".join(setting.split("-")[:2])


class Workers:
    def __init__(self, folder, s2, pins):
        self.clients = {}
        self.startup = {}
        self.peak_host = self.peak_device = 0
        self.options = folder, s2, pins

    def __enter__(self):
        folder, s2, pins = self.options
        ctx = mp.get_context("spawn")
        try:
            for f in ("direct-cpu", "direct-cuda", "native", "external-cpu", "external-cuda"):
                t = time.perf_counter()
                parent, other = ctx.Pipe()
                proc = ctx.Process(target=child, args=(other, folder, f, s2, pins), daemon=True)
                proc.start()
                other.close()
                self.clients[f] = parent, proc
                self.receive(parent)
                self.startup[f] = time.perf_counter() - t
            self.status()
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        for conn, proc in self.clients.values():
            try:
                conn.send(None)
            except OSError:
                pass
            conn.close()
        for conn, proc in self.clients.values():
            proc.join(0.5)
            if proc.is_alive():
                proc.kill()
                proc.join()

    def __exit__(self, *exc):
        self.close()

    def receive(self, conn):
        obj = conn.recv()
        if isinstance(obj, Exception):
            raise obj
        return obj

    def __call__(self, setting, b, op, *args):
        conn, _ = self.clients[family(setting)]
        conn.send((op, setting, b, *args))
        return self.receive(conn)

    def status(self):
        report = {}
        for f, (conn, _) in self.clients.items():
            conn.send(("status",))
            report[f] = self.receive(conn)
        pids = [os.getpid(), *(x["pid"] for x in report.values())]
        device = sum(x["reserved"] for x in report.values())
        pss, used, info = sample_memory(pids, device)
        self.peak_host = max(self.peak_host, pss)
        self.peak_device = max(self.peak_device, used)
        with open("/proc/meminfo") as src:
            free = next(int(x.split()[1]) * 1024 for x in src if x.startswith("MemAvailable:"))
        clocks = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.current.sm,clocks.current.memory,power.limit,pstate",
                "--format=csv,noheader",
            ],
            text=True,
        )
        report["system"] = {
            "clocks_power_state": clocks,
            "available": free,
            "pss": pss,
            "main_rss": peak(),
            "gpu_mib": info,
            "torch_reserved": device,
            "peak_host": self.peak_host,
            "peak_device": self.peak_device,
        }
        check(fits_memory(self.peak_host, self.peak_device), "allocation cap")
        return report
