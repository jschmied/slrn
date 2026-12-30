"""I-034c train-family diagnostics. See docs/exp-i034c.md for the frozen plan."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from slrn import ec6, ec6_diag
from slrn import ec6_x4r as pilot
from slrn import i034c_probe as probe
from slrn.i034c_probe import BINDING, D2, VIEWS, require

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "docs/results/x4r-pilot-2026-12-30/pilot-2623097.json"
SHA = "97ac0197db318574c6d4c005022710696fd61feecda58064c09e315914071c39"
B_SEEDS = (891671, 891672)
CHECK = 891673
ARMS = ("00", "01", "10", "11", "no_position", "auxiliary")
A_STEPS = (4000, 12000, 20000, 40000, 50000, 60000, 90000, 100000)
B_STEPS = (0, 4000, 8000, 12000)
ARM = "transformer-inducer"


def canonical(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False


def protocol(smoke):
    require(
        pilot.PILOT_DEV_SEEDS == (891691, 891692)
        and pilot.PILOT_CHECK_SEED == 891695
        and pilot.SMOKE_TEST_SEEDS == (891681, 891682),
        "unexpected pilot constants",
    )
    require(B_SEEDS == (891671, 891672) and CHECK == 891673, "development seed drift")
    require(sha(RECEIPT) == SHA, "pilot SHA mismatch")
    receipt = json.loads(RECEIPT.read_bytes())
    require(receipt["code_hashes"] == pilot._code_hashes(), "EC6 source drift")
    if smoke:
        return (pilot.SMOKE_TEST_SEEDS, pilot.SMOKE_TEST_SEEDS, 891695, (1, 2), (0, 1, 2), None)
    result = pilot.replay_and_verify_pilot_receipt(RECEIPT, expected_sha256=SHA, smoke=False)
    require(result["replayed_decision"]["H_final"] == 100000, "pilot horizon mismatch")
    return pilot.PILOT_DEV_SEEDS, B_SEEDS, CHECK, pilot.PILOT_CKPTS, B_STEPS, receipt


def create_model(seed, arm, device):
    model = ec6.build_inducer(ARM, seed, device)
    if arm == "no_position":
        # Preserve query embedding and its gradients. Zero observation slots stay
        # zero under AdamW (including decoupled weight decay).
        with torch.no_grad():
            model.pos_emb[:, 1:].zero_()

        def query_only(g):
            z = torch.zeros_like(g)
            z[:, :1] = g[:, :1]
            return z

        model.pos_emb.register_hook(query_only)
    return model


def objective(logits, tgt, arm):
    loss = F.cross_entropy(logits, tgt)
    if arm == "auxiliary":
        det = tgt != 8
        values = F.cross_entropy(logits[:, :8], tgt, ignore_index=8, reduction="sum")
        loss = loss + 0.5 * values / det.sum().clamp(min=1)
    return loss


def batch(pool, idx, rng, arm):
    if arm in ("00", "01", "10"):
        return [probe.augment(pool[k], rng, arm[0] == "1", arm[1] == "1")[0] for k in idx]
    return [ec6.relabel_episode(pool[k], rng) for k in idx]


def tensors(eps, device):
    return tuple(torch.from_numpy(a).to(device) for a in ec6.encode_episodes(eps))


def train_snapshots(directory, model, seed, arm, steps, pool, device, smoke):
    rng = np.random.default_rng(seed * 53 + 17001)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    model.train()
    stream = hashlib.sha256()
    previous = 0
    trace = {}
    for end in steps:
        for step in range(previous + 1, end + 1):
            idx = rng.integers(0, len(pool), size=16 if smoke else 64)
            stream.update(idx.astype("<i8", copy=False).tobytes())
            x, m, q, t = tensors(batch(pool, idx, rng, arm), device)
            loss = objective(model(x, m, q), t, arm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        # Save all pilot stops, including the four additional count checks.
        if end:
            require(math.isfinite(loss.item()), "nonfinite train loss")
        torch.save(model.state_dict(), directory / f"{end}.pt")
        trace[str(end)] = {"index_sha256": stream.hexdigest(), "rng": rng.bit_generator.state}
        previous = end
    (directory / "trace.json").write_bytes(canonical(trace))


def validate_streams(traces):
    require(set(traces) == set(ARMS), "incomplete factorial")
    require(all(v == traces["11"] for v in traces.values()), "unpaired batch streams")


def replay_stream(seed, pool, steps, smoke):
    """Advance the original sampler independently, once per seed, without any model."""
    rng = np.random.default_rng(seed * 53 + 17001)
    stream = hashlib.sha256()
    trace = {}
    previous = 0
    slots = [list(range(len(ep.observations))) for ep in pool]
    for end in steps:
        for _ in range(previous + 1, end + 1):
            idx = rng.integers(0, len(pool), size=16 if smoke else 64)
            stream.update(idx.astype("<i8", copy=False).tobytes())
            for k in idx:
                rng.permutation(8)
                rng.permutation(8)
                rng.shuffle(slots[k])
        trace[str(end)] = {"index_sha256": stream.hexdigest(), "rng": rng.bit_generator.state}
        previous = end
    return trace


def check_trace(path, steps):
    trace = json.loads(path.read_bytes())
    require(
        set(trace) == set(map(str, steps)) and canonical(trace) == path.read_bytes(),
        "invalid trace",
    )
    for row in trace.values():
        require(
            set(row) == {"index_sha256", "rng"} and len(bytes.fromhex(row["index_sha256"])) == 32,
            "invalid index digest",
        )
        np.random.default_rng().bit_generator.state = row["rng"]
    return trace


class Panel:
    """Pre-encode once, retaining exact row order for saved logits and targets."""

    def __init__(self, singles, pairs, seed):
        self.items = {}
        self.fps = set()
        self.digests = {}
        self.singles = singles
        require(
            [e.twin_id for e in singles[D2]] == [e.twin_id for e in singles["d2_ambig"]]
            and len({e.twin_id for e in singles[D2]}) == len(singles[D2]),
            "unpaired d2 twins",
        )
        self.pairs = pairs
        self.binding = probe.binding_panel(pairs[BINDING], seed)
        for (view, sn), (eps, cols) in probe.views(singles, seed).items():
            self.add(f"{view}_{sn}", eps, cols)
        for pn, peps in pairs.items():
            self.add(pn, probe.flatten_pairs(peps))
        # One batched inference stream for all binding variants.
        self.add("untouched", [e for rows in self.binding.values() for e in rows])
        self.keys = list(self.binding)

    def add(self, key, eps, cols=None):
        ec6_diag._assert_train_family_only(eps)
        self.fps.update(map(pilot.input_fp, eps))
        self.digests[key] = ec6.digest_pool(eps)
        self.items[key] = (ec6.encode_episodes(eps), cols)


@torch.no_grad()
def infer(model, encoded, device):
    (x, m, q, t), cols = encoded
    outputs = []
    for start in range(0, len(t), 256):
        args = [torch.from_numpy(a[start : start + 256]).to(device) for a in (x, m, q)]
        outputs.append(model(*args).cpu().numpy())
    z = np.concatenate(outputs)
    require(np.isfinite(z).all(), "nonfinite inference")
    if cols is not None:
        z = np.take_along_axis(z, cols, axis=1)
        t = np.argsort(cols, axis=1)[np.arange(len(t)), t]
    return z, t


def archive(path, raw, verify):
    if verify:
        with np.load(path, allow_pickle=False) as data:
            require(sorted(data.files) == sorted(raw), "incomplete prediction archive")
            for key, arr in raw.items():
                saved = data[key]
                require(
                    saved.dtype == arr.dtype and np.array_equal(saved, arr),
                    f"prediction mismatch {path.name} {key}",
                )
    else:
        np.savez_compressed(path, **raw)


def summarize(panel, raw):
    summary = {}
    for view in VIEWS:
        total = 0
        for sn in ec6.SLICES_TRAIN:
            key = f"{view}_{sn}"
            z = raw[key]
            t = raw[key + "_target"]
            origin = "original_" + sn
            require(np.array_equal(t, raw[origin + "_target"]), "incorrect inverse labels")
            stats = probe.scores(z, t)
            total += stats["exact"]
            ref = torch.from_numpy(raw[origin]).softmax(-1)
            cur = torch.from_numpy(z).softmax(-1)
            stats["mean_tv"] = float((cur - ref).abs().sum(1).mean() / 2)
            stats["argmax_changes"] = int((z.argmax(1) != raw[origin].argmax(1)).sum())
            summary[key] = stats
        d = raw[view + "_" + D2].argmax(1)
        abstain = raw[view + "_d2_ambig"].argmax(1) == 8
        summary[view + "_twin_exact"] = int(
            ((d == raw[view + "_" + D2 + "_target"]) & abstain).sum()
        )
        summary[view + "_accuracy"] = total / sum(map(len, panel.singles.values()))
    for pn in ec6.SLICES_PAIR:
        n = len(panel.pairs[pn])
        pred = raw[pn].argmax(1).reshape(n, 2, -1)
        t = raw[pn + "_target"].reshape(n, 2, -1)
        ok = pred == t
        summary[pn] = {"n": n, "both_exact": int(ok.all((1, 2)).sum())}
        if pn == BINDING:
            summary[pn].update(
                swapped=int(ok[:, :, :2].all((1, 2)).sum()), untouched=int(ok[:, :, 2].all(1).sum())
            )
    parts = np.split(raw["untouched"], len(panel.keys))
    summary["binding"] = probe.reduce_binding(
        panel.binding, dict(zip(panel.keys, parts, strict=True))
    )
    summary["pool"] = probe.scores(raw["pool"], raw["pool_target"])
    summary["pool_gap"] = (
        summary["pool"]["exact"] / summary["pool"]["n"] - summary["original_accuracy"]
    )
    return summary


def evaluate(model, panel, pool_encoded, device, path, verify):
    raw = {}
    for key, encoded in (panel.items | {"pool": pool_encoded}).items():
        raw[key], raw[key + "_target"] = infer(model, encoded, device)
    archive(path, raw, verify)
    return summarize(panel, raw)


def parity(metrics, expected):
    counts = {
        group: {
            name: {k: v for k, v in row.items() if k.startswith("n_") or k == "n"}
            for name, row in data.items()
        }
        for group, data in metrics.items()
    }
    delta = {}
    if expected is not None:
        for group, data in counts.items():
            for name, row in data.items():
                for key, val in row.items():
                    old = expected[group][name][key]
                    if old != val:
                        delta[f"{group}.{name}.{key}"] = [old, val]
    return {"counts": counts, "differences": delta}


def b_contrasts(rows):
    """Integer thresholds on paired equal-size slice counts."""
    cells = {a: rows[a]["joint_" + D2] for a in ARMS}
    n = cells["11"]["n"]
    require(all(v["n"] == n for v in cells.values()), "unequal evaluation sizes")
    interaction = sum(sign * cells[a]["forced"] for sign, a in zip((1, -1, -1, 1), ARMS[:4]))
    changes = {}
    for arm in ARMS[4:]:
        gain = {k: cells[arm][k] - cells["11"][k] for k in ("forced", "exact")}
        excess = {}
        for sn in ec6.SLICES_AMBIG:
            key = "joint_" + sn
            require(rows[arm][key]["n"] == rows["11"][key]["n"] == n, "ambiguous slice size")
            excess[sn] = rows[arm][key]["wrong_commit"] - rows["11"][key]["wrong_commit"]
        changes[arm] = {
            "gain": gain,
            "false_commit_delta": excess,
            "rescue": min(gain.values()) * 10 >= n and max(excess.values()) * 50 <= n,
        }
    return {
        "n": n,
        "forced": {a: c["forced"] for a, c in cells.items()},
        "interaction": interaction,
        "adverse": interaction * 10 <= -n,
        "variants": changes,
    }


def decisions(a, b):
    require(len(a) == len(b) == 2, "incomplete seed grid")
    format_changes = {}
    for seed, row in a.items():
        control = row["original_d1_7of8"]
        net = {n: row["binding"][n]["common"]["net"] for n in ("13", "20")}
        format_changes[seed] = {"net": net, "control_ok": control["exact"] * 10 >= 9 * control["n"]}
    contrasts = {s: b_contrasts(rows) for s, rows in b.items()}
    return {
        "binding": format_changes,
        "early": contrasts,
        "format_flag": all(
            v["control_ok"] and v["net"]["13"] >= 8 and v["net"]["20"] > 0
            for v in format_changes.values()
        ),
        "adverse_interaction": all(v["adverse"] for v in contrasts.values()),
        "rescue": {
            arm: all(v["variants"][arm]["rescue"] for v in contrasts.values()) for arm in ARMS[4:]
        },
    }


def evidence(path, content, verify):
    if verify:
        require(path.read_bytes() == canonical(content), f"replay mismatch in {path.name}")
    else:
        path.write_bytes(canonical(content))


def files(root):
    paths = list(root.rglob("*"))
    require(not any(p.is_symlink() for p in paths), "unexpected symlink")
    return {
        str(p.relative_to(root)): sha(p)
        for p in paths
        if p.is_file() and p != root / "manifest.json"
    }


def expected_files(a_seeds, b_seeds, a_steps, b_steps, smoke):
    expected = {"report.json", "fingerprints.json"}
    for part, seeds, arms, steps in (
        ("A", a_seeds, ("11",), a_steps),
        ("B", b_seeds, ARMS, b_steps),
    ):
        for seed in seeds:
            for arm in arms:
                prefix = f"{part}-{seed}-{arm}/"
                expected.add(prefix + "trace.json")
                for step in steps:
                    expected.add(prefix + f"{step}.pt")
                    if smoke or part == "B" or step in A_STEPS:
                        expected.add(prefix + f"{step}.npz")
    return expected


def run(root, *, device="cpu", smoke=False, verify=False):
    """Fresh runs only. Verification reads the entire frozen experiment without writes."""
    setup(device)
    require(device in ("cpu", "cuda") and type(smoke) is bool, "invalid mode")
    root = Path(root)
    if not verify:
        root.mkdir(parents=True, exist_ok=False)
    a_seeds, b_seeds, check, a_steps, b_steps, receipt = protocol(smoke)
    expected = expected_files(a_seeds, b_seeds, a_steps, b_steps, smoke)
    manifest = root / "manifest.json"
    if verify:
        inventory = files(root)
        require(set(inventory) == expected, "unexpected run inventory")
        evidence(manifest, inventory, True)

    singles, pairs = pilot.build_pilot_check_suite(check, smoke=smoke)
    panel = Panel(singles, pairs, check)
    original = (singles, pairs) if smoke else pilot.build_pilot_check_suite(891695)
    original_eps = [e for group in original[0].values() for e in group]
    for group in original[1].values():
        original_eps.extend(probe.flatten_pairs(group))
    ec6_diag._assert_train_family_only(original_eps)
    historical = set(map(pilot.input_fp, original_eps))
    if not smoke:
        require(not historical & panel.fps, "fresh check overlaps original pilot check")
    fingerprints = {"check": sorted(panel.fps), "pilot": sorted(historical)}
    report = {
        "schema": "slrn.i034c.v1",
        "smoke": smoke,
        "device": device,
        "sources": pilot._code_hashes()
        | {f: sha(Path(__file__).with_name(f)) for f in ("i034c.py", "i034c_probe.py")},
        "registration": sha(ROOT / "docs/exp-i034c.md"),
        "receipt": SHA,
        "check_seed": check,
        "check_digests": panel.digests,
        "pilot_check_digest": ec6.digest_pool(original_eps),
        "binding_keys": panel.keys,
        "pool_digests": {},
        "snapshots": {},
        "parity": {},
    }
    final_a = {}
    final_b = {}
    pools = {}
    seen = historical | panel.fps
    for seed in dict.fromkeys(a_seeds + b_seeds):
        pool, _ = ec6.generate_train_pool(seed, per_slice=24 if smoke else 400, group_only=False)
        ec6_diag._assert_train_family_only(pool)
        digest = ec6.digest_pool(pool)
        if seed in a_seeds and receipt:
            require(receipt["pool_digests"][str(seed)] == digest, "pilot pool mismatch")
        report["pool_digests"][str(seed)] = digest
        fp = set(map(pilot.input_fp, pool))
        require(not fp & seen, "cross-seed training or check overlap")
        seen.update(fp)
        fingerprints[str(seed)] = sorted(fp)
        pools[seed] = pool
    evidence(root / "fingerprints.json", fingerprints, verify)
    for part, seeds, arms, steps in (
        ("A", a_seeds, ("11",), a_steps),
        ("B", b_seeds, ARMS, b_steps),
    ):
        for seed in seeds:
            pool = pools[seed]
            pool_encoded = (ec6.encode_episodes(pool), None)
            traces = {}
            for arm in arms:
                tag = f"{part}-{seed}-{arm}"
                directory = root / tag
                if not verify:
                    directory.mkdir()
                    train_snapshots(
                        directory,
                        create_model(seed, arm, device),
                        seed,
                        arm,
                        steps,
                        pool,
                        device,
                        smoke,
                    )
                traces[arm] = check_trace(directory / "trace.json", steps)
                model = create_model(seed, arm, device)
                report["snapshots"][tag] = {}
                for step in steps:
                    weights = torch.load(
                        directory / f"{step}.pt", map_location="cpu", weights_only=True
                    )
                    if step == 0:
                        require(
                            all(
                                torch.equal(v.cpu(), weights[k])
                                for k, v in model.state_dict().items()
                            ),
                            "init mismatch",
                        )
                    model.load_state_dict(weights, strict=True)
                    model.eval()
                    require(
                        all(torch.isfinite(v).all() for v in weights.values()), "nonfinite state"
                    )
                    if arm == "no_position":
                        require(
                            not weights["pos_emb"][:, 1:].count_nonzero(),
                            "observation positions moved",
                        )
                    if part == "A":
                        metrics = pilot.evaluate_pilot_checkpoint(model, *original, device)
                        old = receipt["per_seed"][str(seed)][str(step)] if receipt else None
                        report["parity"][f"{seed}-{step}"] = parity(metrics, old)
                        if not smoke and step not in A_STEPS:
                            continue
                    result = evaluate(
                        model, panel, pool_encoded, device, directory / f"{step}.npz", verify
                    )
                    report["snapshots"][tag][str(step)] = result
                    if step == steps[-1]:
                        if part == "A":
                            final_a[str(seed)] = result
                        else:
                            final_b.setdefault(str(seed), {})[arm] = result
                print(f"{tag} complete", flush=True)
            if verify:
                require(
                    traces["11"] == replay_stream(seed, pool, steps, smoke),
                    "sampler replay mismatch",
                )
            if part == "B":
                validate_streams(traces)
    if smoke:
        report["baseline"] = "smoke"
        report["signals"] = None
    else:
        divergent = any(v["differences"] for v in report["parity"].values())
        report["baseline"] = "replication" if divergent else "count_match"
        report["signals"] = decisions(final_a, final_b)
    evidence(root / "report.json", report, verify)
    if not verify:
        inventory = files(root)
        require(set(inventory) == expected, "incomplete output")
        evidence(manifest, inventory, False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    report = run(args.root, device=args.device, smoke=args.smoke, verify=args.command == "verify")
    print(
        json.dumps(
            {
                "baseline": report["baseline"],
                "signals": report["signals"],
                "elapsed_s": round(perf_counter() - start, 2),
                "manifest_sha256": sha(args.root / "manifest.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
