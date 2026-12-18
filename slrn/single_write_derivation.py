"""Freeze or check the A-K single-write equations on hand-built CPU tensors."""

import argparse
import json
import math
import platform
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import filters, gain
from .calibrate_gain import fp32_bits
from .spectral_state import make_memory

VERSION = "ak-single-write-v1"
RECORD = Path(__file__).with_name(f"{VERSION}.json")
RECORD_SHA256 = "35957914464b985ce1d12dc541927f2b10f9c38d4f802d6caafe85726e5f75fb"
AGES = (0, 128, 192, 255, 511)
ATOL = RTOL = 2e-5


def _sources():
    # The record pins this module and vice versa. Exclude only the digest literal.
    hashes = {}
    for name in ("model.py", "spectral_state.py", "single_write_derivation.py", "filters.py"):
        raw = Path(__file__).with_name(name).read_bytes()
        if name == "single_write_derivation.py":
            raw = re.sub(rb'(?m)^RECORD_SHA256 = "[0-9a-f]{64}"$', b'RECORD_SHA256 = ""', raw)
        hashes[name] = sha256(raw).hexdigest()
    return hashes


def _contract():
    bits = gain.load_record()["fp32_bits"]
    if bits != ["432a9a3e", "431900b1"]:
        raise ValueError("unexpected A-K read gains")
    return {
        "version": VERSION,
        "base_revision": "7795574",
        "source_sha256": _sources(),
        "calibration_sha256": gain.RECORD_SHA256,
        "gain_bits": bits,
        "epsilon_bits": fp32_bits(1e-6),
        "atol": ATOL,
        "rtol": RTOL,
        "order": "16 modes, 8 channels, (real, imaginary), C order, little-endian",
        "P1": list(filters.PERMUTATIONS["P1"]),
        "ages": list(AGES),
        "A0-abs": "state = decay^age * (a+b)/32, match = state * abs(a)",
        "D1-relative": (
            "z = sum((decay * exp(i theta))^age * write), r = mean_channels(z), "
            "aligned = z * conj(r) / sqrt(real(r)^2 + imag(r)^2 + 1e-6), "
            "match = aligned times a componentwise"
        ),
        "two_writes": "age 128 forward, age 255 reversed channels",
    }


def _inputs():
    pairs = [[(c + 1) / 16, (2 - c) / 16] for c in range(8)]
    return {
        "a_cycle": [-0.5, 0.0, 0.5],
        "b_cycle": [0.25, -0.25],
        "pairs": pairs,
        "zero": [[0.0, 0.0]] * 8,
        "cancel": pairs[:4] + [[-x, -y] for x, y in pairs[:4]],
    }


def _coefficients():
    # Store libm-dependent inputs once. Replay uses their exact binary64 values.
    angles = filters.mode_angles("P1")
    return np.column_stack((filters.decays(), np.cos(angles), np.sin(angles)))


def _digest(array, dtype):
    return sha256(np.asarray(array, dtype=dtype).tobytes()).hexdigest()


def _compare(actual, expected):
    if (
        actual.shape != expected.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
    ):
        raise ValueError("invalid or nonfinite single-write result")
    error = np.abs(actual - expected)
    if np.any(error > ATOL + RTOL * np.abs(expected)):
        raise ValueError("single-write result outside frozen tolerance")
    return float(error.max())


def _product(a, b):
    # Separate binary64 operations avoid platform-dependent complex multiply-add fusion.
    return complex(a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real)


def _reference(factors):
    """Independent scalar complex arithmetic. Never use torch's pair operations."""
    rows = []
    for mode in factors:
        z = [sum(_product(scale, complex(*write[c])) for scale, write in mode) for c in range(8)]
        r = sum(z) / 8
        u = r.conjugate() / math.sqrt(r.real * r.real + r.imag * r.imag + 1e-6)
        aligned = [_product(v, u) for v in z]
        rows.append([[v.real, v.imag] for v in aligned])
    return np.array(rows)


def _fixtures(coefficients):
    inputs = _inputs()
    a = np.resize(inputs["a_cycle"], (16, 8, 2))
    b = np.resize(inputs["b_cycle"], a.shape)
    key = torch.tensor(a.reshape(1, -1), dtype=torch.float32)
    lag = torch.zeros(1, dtype=torch.long)
    additive = make_memory("A0-abs")
    native = make_memory("A0")
    relative = make_memory("D1-relative")
    decay = np.ones(16)
    phase = [1 + 0j] * 16
    steps = [d * complex(x, y) for d, x, y in coefficients.tolist()]
    initial = (a + b) / 32
    state = torch.tensor(initial[None], dtype=torch.float32)
    names = ("pairs", "zero", "cancel")
    writes = [inputs[name] for name in names] + [inputs["pairs"][::-1]]
    rotated = torch.tensor(writes, dtype=torch.float32)[:, None].expand(-1, 16, -1, -1)
    unrotated = rotated

    def checks(label, z, ref):
        aligned = relative.aligned(z, lag)
        yield label, aligned, ref
        x, y = z.unbind(-1)
        quarter = relative.aligned(torch.stack((-y, x), -1), lag)
        yield label + "/quarter", quarter, ref
        _compare(quarter.numpy(), aligned.numpy().astype(np.float64))
        yield label + "/match", relative._matched(z, key, lag), ref * a

    for age in range(max(AGES) + 1):
        if age:
            state = additive.advance(state)
            rotated = relative.advance(rotated)
            unrotated = native.advance(unrotated)
            decay *= coefficients[:, 0]
            phase = [_product(z, step) for z, step in zip(phase, steps, strict=True)]
        if age not in AGES:
            continue
        match = additive._matched(state, key, lag)
        signed = native._matched(state, key, lag) * key.sign().reshape_as(state)
        if not torch.equal(match, signed):
            raise ValueError("A0-abs disagrees with native times sign")
        yield f"A0-abs/{age}", match, decay[:, None, None] * initial * abs(a)

        for i, name in enumerate(names):
            label = f"D1-relative/{name}/{age}"
            ref = _reference([[(p, writes[i])] for p in phase])
            plain_ref = _reference([[(d, writes[i])] for d in decay.tolist()])
            z = rotated[i : i + 1]
            plain = relative.aligned(unrotated[i : i + 1], lag)
            yield label + "/unrotated", plain, plain_ref
            _compare(relative.aligned(z, lag).numpy(), plain.numpy().astype(np.float64))
            yield from checks(label, z, ref)
        if age == 128:
            age128 = rotated[:1]
            first = phase
        if age == 255:
            factors = [[(first[j], writes[0]), (phase[j], writes[3])] for j in range(16)]
            yield from checks("D1-relative/sum", age128 + rotated[3:], _reference(factors))


@torch.inference_mode()
def _replay(coefficients):
    threads = torch.get_num_threads()
    deterministic = torch.get_deterministic_debug_mode()
    results = {}
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with (
            torch.device("cpu"),
            torch.autocast("cpu", enabled=False),
            torch.random.fork_rng(devices=[]),
        ):
            for name, actual, reference in _fixtures(coefficients):
                if actual.dtype != torch.float32 or actual.shape != (1, 16, 8, 2):
                    raise ValueError("expected FP32 spectral output")
                array = actual[0].numpy()
                results[name] = {
                    "max_abs_error": _compare(array.astype(np.float64), reference),
                    "fp64_sha256": _digest(reference, "<f8"),
                    "fp32_sha256": _digest(array, "<f4"),
                }
    finally:
        torch.set_deterministic_debug_mode(deterministic)
        torch.set_num_threads(threads)
    return results


def derive():
    coefficients = _coefficients()
    inputs = _inputs()
    inputs["decay_cos_sin"] = coefficients.tolist()
    return {
        **_contract(),
        "test_sha256": sha256(
            (Path(__file__).parents[1] / "tests/test_single_write_derivation.py").read_bytes()
        ).hexdigest(),
        "environment": {
            "device": "cpu",
            "threads": 1,
            "deterministic": True,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "os": platform.system(),
            "os_release": platform.release(),
            "machine": platform.machine(),
        },
        "inputs": inputs,
        "input_sha256": sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
        "outputs": _replay(coefficients),
    }


def load_record():
    raw = RECORD.read_bytes()
    if sha256(raw).hexdigest() != RECORD_SHA256:
        raise ValueError("A-K single-write record mismatch")
    record = json.loads(raw)
    if any(record.get(k) != v for k, v in _contract().items()):
        raise ValueError("A-K single-write source or contract mismatch")
    return record


def verify():
    """Pin the original outputs by record hash, replay FP32 against exact FP64 references."""
    record = load_record()
    inputs = record["inputs"]
    coefficients = np.array(inputs["decay_cos_sin"])
    expected_inputs = {**_inputs(), "decay_cos_sin": coefficients.tolist()}
    digest = sha256(json.dumps(expected_inputs, sort_keys=True).encode()).hexdigest()
    if digest != record["input_sha256"] or not np.allclose(
        coefficients, _coefficients(), atol=1e-14, rtol=0
    ):
        raise ValueError("single-write input mismatch")
    outputs = _replay(coefficients)
    expected = record["outputs"]
    if outputs.keys() != expected.keys() or any(
        case["fp64_sha256"] != expected[name]["fp64_sha256"] for name, case in outputs.items()
    ):
        raise ValueError("single-write FP64 reference mismatch")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the packaged record (default)")
    mode.add_argument("--derive", type=Path, help="write a new record without overwriting")
    args = parser.parse_args()
    if args.derive:
        raw = (json.dumps(derive(), indent=2, allow_nan=False) + "\n").encode()
        with args.derive.open("xb") as stream:
            stream.write(raw)
        print(sha256(raw).hexdigest())
    else:
        verify()
        print(f"{VERSION} verified {RECORD_SHA256}")


if __name__ == "__main__":
    main()
