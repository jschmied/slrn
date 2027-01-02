"""IG-4S. CPU-only audit of I-066. No training or new exposure draw."""

# isort: off
from . import reset_cpu as cpu
from . import ig_task as task
from . import ig_coordinates as coords
from . import ig_support_data as data
from . import ig_support as run
from . import ig_blind as blind

import argparse
import base64
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch

SOURCE = Path(__file__).resolve().parents[1] / "docs/results/i066-2027-01-02/support.json.gz"
HASH = "ae86fdb9e83468ff152a2e2b96b6b0a78f94ae7fdc3dedf0a26217e9bde6f8d2"


def grid(n, lo, hi, phase):
    k = np.arange(n) + 0.5
    return np.sqrt(lo**2 + (hi**2 - lo**2) * k / n) * np.exp(1j * (phase + k * 2.399963229728653))


def xy(z):
    return np.stack((z.real, z.imag), -1)


def probes(w, hidden):
    # Evaluator only. Fitting functions never receive a world or latent inputs.
    p = w["sensor"] if hidden else (0.0, 0.0, 0.0)

    def render(z):
        return xy(task.render_complex(z, p))

    def advance(z, token):
        return task.independent(w, z, int(w["perm"][token]))

    def pairs(z):
        return np.stack([np.column_stack((render(z), render(advance(z, i)))) for i in (0, 1)])

    z = grid(32, 0, 1.0, 0.51)
    states = [render(z)]
    for k in range(64):
        z = advance(z, (k + k // 3) % 2)
        states.append(render(z))
    return (
        pairs(grid(128, 0.0, 1.5, 0.7)),
        pairs(grid(128, 1.5, 1.8, 0.9)),
        pairs(grid(1024, 0.0, 1.5, 1.3)),
        states,
    )


def basis(x, d):
    u, v = x.T
    return np.stack([u ** (k - j) * v**j for k in range(d + 1) for j in range(k + 1)], 1)


def poly(records, d, packed=False, dense=False):
    coeff = []
    cond = []
    for row in records:
        design = basis(row[:, :2], d)
        cond.append(float(np.linalg.cond(design)))
        if dense:
            c = np.linalg.lstsq(design, row[:, 2:], rcond=1e-12)[0]
        elif packed:
            z = data.fit_record(row).reshape(1, -1)
            c = blind.unpack(torch.tensor(z)).numpy()[0].astype(float)
        else:
            c = data.regress(row, d)
        coeff.append(c)

    def predict(x, i):
        return basis(x, d) @ coeff[i]

    return predict, {
        "condition": cond,
        "coefficient_bytes": 168 if packed else sum(c.nbytes for c in coeff),
    }


def coordinates(records, pooled, smoke):
    groups = [records] if pooled else records[:, None]
    fitted = [coords.fit(group, 4 if smoke else 40, 1 if smoke else 2) for group in groups]

    def predict(x, i):
        p, c, _ = fitted[0 if pooled else i]
        return coords.predict(x, p, c[i if pooled else 0])

    return predict, {
        "optimizer": [a[2] for a in fitted],
        "coefficient_bytes": sum(p.nbytes + c.nbytes for p, c, _ in fitted),
    }


def evaluate_fit(predict, train, inside, outside, states):
    def errors(ex):
        e = np.concatenate(
            [
                np.linalg.norm(predict(row[:, :2], i) - row[:, 2:], axis=1)
                for i, row in enumerate(ex)
            ]
        )
        return cpu.summary(e, 0.02)

    report = {
        k: errors(ex) for k, ex in (("train", train), ("inside", inside), ("outside", outside))
    }
    results = {}
    for clipped in (False, True):
        x = states[0].copy()
        valid = np.ones(len(x), bool)
        kept = valid.copy()
        incoming = outgoing = 0
        curve = []
        for k, ref in enumerate(states[1:]):
            incoming += int((np.abs(x[valid]) > 4).any(1).sum())
            pred = predict(np.clip(x, -4, 4) if clipped else x, (k + k // 3) % 2)
            outgoing += int((np.abs(pred[valid]) > 8).any(1).sum())
            x = np.clip(pred, -8, 8) if clipped else pred
            valid &= np.isfinite(x).all(1) & (np.abs(x) <= 1e4).all(1)
            x[~valid] = 0.0
            error = np.where(valid, np.linalg.norm(x - ref, axis=1), np.inf)
            kept &= error <= 0.02
            if k + 1 in (1, 4, 8, 16, 32, 64):
                curve.append(
                    [
                        k + 1,
                        int(kept.sum()),
                        int((error <= 0.02).sum()),
                        int((~valid).sum()),
                        incoming,
                        outgoing,
                    ]
                )
        results["clipped" if clipped else "raw"] = curve
    return {**report, **results}


def check_case(index, hidden, raw, smoke):
    i = 128 + index
    w = task.system(891901, 2 * i)
    extra = task.points(np.random.default_rng([891901, 113, i, 0]), 288, 1.5).reshape(3, 96, 2)
    w["x"] = np.concatenate((w["x"], extra), axis=1)
    old, _ = task.support(w, hidden)
    np.testing.assert_array_equal(old.astype(np.float32), raw)
    inside, outside, dense, states = probes(w, hidden)
    results = {}
    for n in (32, 64, 128):
        train = raw[:, :n].astype(float)
        jobs = {
            "p6": lambda train=train: poly(train, 6),
            "packed6": lambda train=train: poly(train, 6, packed=True),
            "per_record": lambda train=train: coordinates(train, False, smoke),
            "pooled": lambda train=train: coordinates(train, True, smoke),
        }
        if n == 128:
            jobs.update(
                p10=lambda train=train: poly(train, 10),
                dense6=lambda: poly(dense, 6, dense=True),
                dense10=lambda: poly(dense, 10, dense=True),
            )
        panel = {}
        for name, build in jobs.items():
            begin = time.process_time()
            predict, meta = build()
            fit_s = time.process_time() - begin
            outcome = evaluate_fit(predict, train, inside, outside, states)
            panel[name] = dict(**meta, **outcome, fit_s=fit_s, total_s=time.process_time() - begin)
        results[str(n)] = panel
    return {"index": index, "hidden": hidden, "fits": results}


def decode(blob, shape):
    x = np.frombuffer(base64.b64decode(blob, validate=True), dtype="<f4").reshape(shape).copy()
    cpu.fs.check(np.isfinite(x).all(), "numeric archive")
    return x


def frozen(r, dev):
    results = {}
    for name, row in r["arms"].items():
        model = run.Model(name).eval()
        model.load_state_dict(
            {
                k: torch.from_numpy(decode(row["state"][k], v.shape))
                for k, v in model.state_dict().items()
            }
        )
        cpu.fs.check(run.array_hash(model) == row["weights_sha256"], "weight mismatch")
        results[name] = {}
        for n in ("32", "64", "128"):
            b = r if n == "128" else r["nested"][n]
            expected = row if n == "128" else row["nested"][n]
            banks = decode(b["dev_banks_f32"], (64, 2, 4, 38, 4))
            scores = run.evaluate(model, (torch.from_numpy(banks), None, torch.from_numpy(dev)))
            cpu.fs.check(all(scores[v] == expected["final"][v] for v in run.VIEWS), "frozen replay")
            results[name][n] = [scores[v]["shallow"] for v in run.VIEWS]
    return results


def work(report, save):
    body = gzip.decompress(SOURCE.read_bytes())
    cpu.fs.check(sha256(body).hexdigest() == HASH, "wrong I-066")
    r = json.loads(body)
    raw = decode(r["support_f32"], (64, 2, 4, 128, 4))
    report.update(parent=HASH, frozen=frozen(r, decode(r["dev_f32"], (64, 3, 12, 23))), rows=[])
    smoke = report["mode"] == "smoke"
    for i in range(1 if smoke else 32):
        for v in (0, 1):
            report["rows"].append(check_case(i, bool(v), raw[2 * i + v, 0, :2], smoke))
        if i % 4 == 0:
            save()
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.touch(exist_ok=False)
    report = {
        "study": "ig-4s",
        "complete": False,
        "mode": "smoke" if args.smoke else "audit",
        "source_sha256": cpu.fs.sha(__file__),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
    }
    modules = [
        m.__file__ for m in (task, task.j, coords, data, run, blind, run.sh, run.cells, cpu.fs)
    ]
    return cpu.run(args.out, report, 600, modules, work)


if __name__ == "__main__":
    raise SystemExit(main())
