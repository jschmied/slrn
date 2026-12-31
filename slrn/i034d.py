"""I-034d: off-query two-operation words in X4-R training (docs/exp-i034d.md).

Two matched arms per development seed (base = unchanged pilot recipe, offq = pool with certified
off-query words), one fresh check panel with the I-034c binding battery. `project` times training
and evaluation on the projection seed only; `run` draws the formal seeds once (exposure ledger,
locked); `verify` re-reads every artifact without writes.
"""

import argparse
import fcntl
import json
import os
import re
import time
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from slrn import ec6, ec6_diag
from slrn import ec6_x4r as pilot
from slrn import i034c as c
from slrn import i034c_probe as probe
from slrn import i034d_pool as dp
from slrn.i034c_probe import require

ROOT = Path(__file__).resolve().parents[1]
DEV_SEEDS = (891815, 891816)
PANEL_SEED = 891817
SMOKE_SEED = 891818
PROJECT_SEED = 891819
HISTORICAL_PANELS = (891695, 891673)  # pilot check, I-034c panel
CONFIRM_SEEDS = tuple(range(891621, 891629))
ARMS = ("base", "offq")
OFFQ_CHECK_TAG = dp.TRANSFORM_TAG + 1
GAIN_MIN = 8.0
W0_SLACK = 2.0
D1_MIN = 116
AMBIG_SLACK = 2
D2_DROP_BLOCK = 13
W0_BASE_MIN = 26.0
W3_BASE_MAX = 24.0
SCHEMA = "slrn.i034d.v1"


def protocol(smoke):
    """Seeds, panel seed and snapshot steps; constants are checked against the registration."""
    require(DEV_SEEDS == (891815, 891816) and PANEL_SEED == 891817, "seed drift")
    require(not set(DEV_SEEDS + (PANEL_SEED, SMOKE_SEED, PROJECT_SEED)) & set(CONFIRM_SEEDS),
            "confirmation seed in use")
    if smoke:
        return (SMOKE_SEED,), SMOKE_SEED, pilot.SMOKE_PILOT_CKPTS
    require(pilot.PILOT_CKPTS[-1] == 100000, "pilot horizon drift")
    return DEV_SEEDS, PANEL_SEED, pilot.PILOT_CKPTS


# ---------------------------------------------------------------- exposure ledger (formal draws)

def _seed_lines(text, seed):
    return [ln for ln in text.splitlines() if re.search(rf"\b{seed}\b", ln)]


def check_exposure(text, seeds, log):
    for s in seeds:
        lines = _seed_lines(text, s)
        if not any(re.search(r"\bRESERVED\b", ln) for ln in lines):
            raise ValueError(f"seed {s} is not reserved in {log}")
        if any(re.search(r"\bDRAWN\b", ln) for ln in lines):
            raise ValueError(f"seed {s} was already drawn per {log}")


def mark_drawn(log, seeds, root):
    """Under an exclusive lock: re-validate, create the run directory, append one DRAWN line per
    seed (flushed). A losing concurrent caller is refused before it creates anything."""
    with open(log, "r+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            check_exposure(fh.read(), seeds, log)
            Path(root).mkdir(exist_ok=False)
            fh.seek(0, 2)
            stamp = time.strftime("%Y-%m-%d %H:%M")
            src = c.sha(Path(__file__))[:16]
            for s in seeds:
                fh.write(f"- {stamp} {s} DRAWN once by slrn/i034d.py "
                         f"(source sha256 {src}) -> {root}\n")
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# ---------------------------------------------------------------- panel and pools

def build_panel(seed, smoke):
    singles, pairs = pilot.build_pilot_check_suite(seed, smoke=smoke)
    panel = c.Panel(singles, pairs, seed)
    offq = dp.offq_singles(singles, seed=seed, tag=OFFQ_CHECK_TAG)
    for sn, eps in offq.items():
        panel.add(f"offq_{sn}", eps)
    return panel, offq


def historical_panel_fps(hs, *, smoke=False):
    """Fingerprints a historical panel showed: the pilot check raw (891695); the I-034c panel as
    `i034c.Panel` built it (all four single views, pairs and every binding rewrite)."""
    singles, pairs = pilot.build_pilot_check_suite(hs, smoke=smoke)
    if hs == 891695:
        eps = [e for group in singles.values() for e in group]
        for group in pairs.values():
            eps.extend(probe.flatten_pairs(group))
        ec6_diag._assert_train_family_only(eps)
        return set(map(pilot.input_fp, eps))
    return set(c.Panel(singles, pairs, hs).fps)


def historical_fps():
    fps = set()
    for hs in HISTORICAL_PANELS:
        fps |= historical_panel_fps(hs)
    return fps


def build_pools(seeds, smoke):
    pools = {}
    for seed in seeds:
        base, _ = ec6.generate_train_pool(seed, per_slice=24 if smoke else 400, group_only=False)
        ec6_diag._assert_train_family_only(base)
        offq = dp.offq_pool(base, seed)
        ec6_diag._assert_train_family_only(offq)
        require(len(offq) == len(base) and all(
            (a.q_s, a.q_op, a.label, a.target, len(a.observations))
            == (b.q_s, b.q_op, b.label, b.target, len(b.observations)) for a, b in zip(base, offq)),
            "offq changed a query, label, target or record count")
        pools[seed] = {"base": base, "offq": offq}
    return pools


def overlap_check(panel_fps, hist, pools):
    """Fresh panel vs historical panels; every pool vs panels and vs the other seed's pools."""
    require(not panel_fps & hist, "fresh panel overlaps a historical panel")
    seen = panel_fps | hist
    per_seed = {}
    for seed, arms in pools.items():
        fp = set().union(*(map(pilot.input_fp, arms[a]) for a in ARMS))
        require(not fp & seen, f"pool {seed} overlaps a panel or another seed's pool")
        per_seed[seed] = fp
        seen |= fp
    return per_seed


# ---------------------------------------------------------------- decisions

def _cells(summary):
    b = summary["binding"]
    return {
        "W0": b["13"]["common"]["by_words"]["0"]["both"],
        "W3": b["13"]["common"]["by_words"]["3"]["both"],
        "W3_20": b["20"]["common"]["by_words"]["3"]["both"],
    }


def seed_decision(base, offq):
    """Registered primary criteria, guards and baseline competence/ceiling for one seed."""
    cb, co = _cells(base), _cells(offq)
    gain = co["W3"] - cb["W3"]
    primary = {
        "gain": gain >= GAIN_MIN,
        "gap": (co["W0"] - co["W3"]) < (cb["W0"] - cb["W3"]),
        "w0_nonregression": co["W0"] >= cb["W0"] - W0_SLACK,
    }
    d1o, d1b = offq["original_d1_7of8"], base["original_d1_7of8"]
    d2o, d2b = offq["original_d2_hop1"], base["original_d2_hop1"]
    drops = {k: d2b[k] - d2o[k] for k in ("forced", "exact")}
    guards = {
        "w3_20": co["W3_20"] >= cb["W3_20"],
        "d1_offq": d1o["exact"] >= D1_MIN,
        "ambig": all(
            offq["original_" + sn]["wrong_commit"] - base["original_" + sn]["wrong_commit"]
            <= AMBIG_SLACK for sn in ec6.SLICES_AMBIG
        ),
        "d2_no_regression": max(drops.values()) < D2_DROP_BLOCK,
    }
    baseline = {
        "d1_base": d1b["exact"] >= D1_MIN,
        "w0_base": cb["W0"] >= W0_BASE_MIN,
        "w3_base_ceiling": cb["W3"] <= W3_BASE_MAX,
    }
    return {"base": cb, "offq": co, "gain": gain, "d2_drop": drops, "primary": primary,
            "guards": guards, "baseline": baseline}


def verdict(per_seed):
    require(len(per_seed) == 2, "incomplete seed grid")
    rows = list(per_seed.values())
    if all(all(r["primary"].values()) and all(r["guards"].values())
           and all(r["baseline"].values()) for r in rows):
        return "SUPPORTED"
    if all(not r["primary"]["gain"] for r in rows) and all(
            all(r["baseline"].values()) for r in rows):
        return "NOT_SUPPORTED"
    return "UNRESOLVED"


def offq_summary(raw_offq):
    return {sn: probe.scores(z, t) for sn, (z, t) in raw_offq.items()}


# ---------------------------------------------------------------- run / verify

def expected_files(seeds, steps):
    exp = {"report.json", "fingerprints.json"}
    for seed in seeds:
        for arm in ARMS:
            p = f"{seed}-{arm}/"
            exp.add(p + "trace.json")
            for st in steps:
                exp.update({p + f"{st}.pt", p + f"{st}.npz"})
    return exp


def run(root, *, device="cpu", smoke=False, verify=False, exposure_log=None):
    c.setup(device)
    require(device in ("cpu", "cuda") and type(smoke) is bool, "invalid mode")
    root = Path(root)
    seeds, panel_seed, steps = protocol(smoke)
    formal_new = not smoke and not verify
    if formal_new:
        require(exposure_log is not None and Path(exposure_log).is_file(), "exposure log required")
        check_exposure(Path(exposure_log).read_text(), seeds + (panel_seed,), exposure_log)
    if not verify:
        require(root.parent.is_dir(), f"output parent {root.parent} missing")
        require(not root.exists(), f"{root} exists; refusing to overwrite")
        if formal_new:
            mark_drawn(Path(exposure_log), seeds + (panel_seed,), root)  # mkdir under the lock
        else:
            root.mkdir(exist_ok=False)
    expected = expected_files(seeds, steps)
    manifest = root / "manifest.json"
    if verify:
        inventory = c.files(root)
        require(set(inventory) == expected, "unexpected run inventory")
        c.evidence(manifest, inventory, True)
    panel, _ = build_panel(panel_seed, smoke)
    hist = set() if smoke else historical_fps()
    pools = build_pools(seeds, smoke)
    pool_fps = overlap_check(panel.fps, hist, pools)
    fingerprints = {"panel": sorted(panel.fps), "historical": sorted(hist)}
    fingerprints.update({str(s): sorted(v) for s, v in pool_fps.items()})
    c.evidence(root / "fingerprints.json", fingerprints, verify)
    report = {
        "schema": SCHEMA, "smoke": smoke, "device": device,
        "sources": pilot._code_hashes() | {
            f: c.sha(Path(__file__).with_name(f))
            for f in ("i034c.py", "i034c_probe.py", "i034d.py", "i034d_pool.py")},
        "registration": c.sha(ROOT / "docs/exp-i034d.md"),
        "panel_seed": panel_seed, "panel_digests": panel.digests,
        "pool_digests": {str(s): {a: ec6.digest_pool(p[a]) for a in ARMS}
                         for s, p in pools.items()},
        "word_census": {str(s): {a: dp.word_census(p[a]) for a in ARMS} for s, p in pools.items()},
        "snapshots": {}, "offq_singles": {},
    }
    final = {}
    for seed in seeds:
        traces = {}
        for arm in ARMS:
            pool = pools[seed][arm]
            tag = f"{seed}-{arm}"
            directory = root / tag
            if not verify:
                directory.mkdir()
                c.train_snapshots(directory, c.create_model(seed, "11", device), seed, "11", steps,
                                  pool, device, smoke)
            traces[arm] = c.check_trace(directory / "trace.json", steps)
            model = c.create_model(seed, "11", device)
            pool_encoded = (ec6.encode_episodes(pool), None)
            report["snapshots"][tag] = {}
            report["offq_singles"][tag] = {}
            for st in steps:
                w = torch.load(directory / f"{st}.pt", map_location="cpu", weights_only=True)
                require(all(torch.isfinite(v).all() for v in w.values()), "nonfinite state")
                model.load_state_dict(w, strict=True)
                model.eval()
                raw = {}
                for key, enc in (panel.items | {"pool": pool_encoded}).items():
                    raw[key], raw[key + "_target"] = c.infer(model, enc, device)
                c.archive(directory / f"{st}.npz", raw, verify)
                report["snapshots"][tag][str(st)] = c.summarize(panel, raw)
                report["offq_singles"][tag][str(st)] = offq_summary(
                    {sn: (raw[f"offq_{sn}"], raw[f"offq_{sn}_target"]) for sn in dp.OFFQ_SLICES})
            final.setdefault(seed, {})[arm] = report["snapshots"][tag][str(steps[-1])]
            print(f"{tag} complete", flush=True)
        require(traces["base"] == traces["offq"], "unpaired batch streams across arms")
        if verify:
            require(traces["base"] == c.replay_stream(seed, pools[seed]["base"], steps, smoke),
                    "sampler replay mismatch")
    if smoke:
        report["decision"] = None
    else:
        per_seed = {str(s): seed_decision(final[s]["base"], final[s]["offq"]) for s in seeds}
        report["decision"] = {"per_seed": per_seed, "verdict": verdict(per_seed)}
    c.evidence(root / "report.json", report, verify)
    if not verify:
        inventory = c.files(root)
        require(set(inventory) == expected, "incomplete output")
        c.evidence(manifest, inventory, False)
    return report


def project(device="cpu", steps=200):
    """Time training and one full evaluation on the projection seed only (no formal draws)."""
    c.setup(device)
    pool = build_pools((PROJECT_SEED,), smoke=False)[PROJECT_SEED]["offq"]
    panel, _ = build_panel(PROJECT_SEED, smoke=False)
    model = c.create_model(PROJECT_SEED, "11", device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    rng = np.random.default_rng(PROJECT_SEED)
    model.train()
    t0 = perf_counter()
    for _ in range(steps):
        idx = rng.integers(0, len(pool), size=64)
        x, m, q, t = c.tensors(c.batch(pool, idx, rng, "11"), device)
        loss = c.objective(model(x, m, q), t, "11")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    ms_step = (perf_counter() - t0) * 1000 / steps
    model.eval()
    t1 = perf_counter()
    for enc in (panel.items | {"pool": (ec6.encode_episodes(pool), None)}).values():
        c.infer(model, enc, device)
    eval_s = perf_counter() - t1
    n_ck = len(pilot.PILOT_CKPTS)
    total_min = (4 * 100000 * ms_step / 1000 + 4 * n_ck * eval_s) / 60
    return {"seed": PROJECT_SEED, "device": device, "ms_per_step": ms_step, "eval_s": eval_s,
            "projected_train_eval_min": total_min, "runs": 4, "snapshots_per_run": n_ck}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("run", "verify", "project"))
    ap.add_argument("--root", type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--exposure-log", type=Path)
    a = ap.parse_args()
    start = perf_counter()
    if a.command == "project":
        print(json.dumps(project(a.device)))
        return
    rep = run(a.root, device=a.device, smoke=a.smoke, verify=a.command == "verify",
              exposure_log=a.exposure_log)
    print(json.dumps({"decision": rep["decision"] and rep["decision"]["verdict"],
                      "elapsed_s": round(perf_counter() - start, 2),
                      "manifest_sha256": c.sha(a.root / "manifest.json")}))


if __name__ == "__main__":
    main()
