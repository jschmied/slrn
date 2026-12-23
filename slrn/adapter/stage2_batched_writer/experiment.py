"""One fixed traversal of each historical panel with a saved-array recount."""

import json
from time import monotonic

import numpy as np
import torch

from ..bench import require
from ..stage0 import save, sha
from ..stage2_composition.experiment import fingerprint
from ..stage2_intermediate.experiment import store as archive
from ..stage2_joint_readout.seals import verify
from ..stage2_single_fact.inference import bits, store
from .audit import audit, combine, describe
from .inputs import PANELS, read_batch
from .measure import costs, pair, reference_keys, sizes
from .writer import Bank


def single_bank(w, records, start):
    pairs = [w.write(r, start) for r in records]
    return Bank(start, *(torch.stack(x) for x in zip(*pairs, strict=True)))


def bank_rows(rows, name, bank):
    rows[name + "/key"] = bits(bank.keys)
    rows[name + "/value"] = bits(bank.values)


def entry_rows(rows, name, entry):
    for field, tensor in zip(("key", "value"), entry, strict=True):
        rows[name + "/" + field] = bits(tensor[None])


def lookup_rows(w, rows, name, banks):
    for b in banks:
        w.check_bank(b)
    keys = torch.stack([b.keys for b in banks])
    values = torch.stack([b.values for b in banks])
    query = torch.as_tensor(rows["query"], device=w.device)
    dots = query @ keys.float().mT
    chosen = dots.argmax(2)
    signal = values[torch.arange(len(banks), device=w.device)[:, None], chosen]
    for k, x in (
        ("key", bits(keys)),
        ("value", bits(values)),
        ("dots", store(dots)),
        ("selected", store(chosen)),
        ("signal", bits(signal)),
    ):
        rows[name + "/" + k] = x


def controls(w, rows, groups, base):
    singles = [single_bank(w, *g) for g in groups]
    lookup_rows(w, rows, "single", singles)
    backwards = w.write_batch([(list(reversed(records)), s) for records, s in groups])
    lookup_rows(
        w, rows, "reverse", [Bank(b.start, b.keys.flip(0), b.values.flip(0)) for b in backwards]
    )
    ragged = w.write_batch([(groups[i][0][:n], groups[i][1]) for i, n in enumerate((1, 3, 7, 16))])
    for b, n in zip(ragged, (1, 3, 7, 16), strict=True):
        w.check_bank(b)
        require(len(b.keys) == n, "ragged offsets")
    rows["ragged/key"] = bits(torch.cat([b.keys for b in ragged]))
    rows["ragged/value"] = bits(torch.cat([b.values for b in ragged]))
    records, start = groups[0]
    wide = [*records, groups[1][0][0]]
    bank = w.write_many(wide, start)
    w.check_bank(bank)
    bank_rows(rows, "wide", bank)
    bank_rows(rows, "wide_single", single_bank(w, wide, start))
    for index in (0, 8, 15):
        name = f"edit{index}"
        change = w.layout.changed(records[index])
        entry_rows(rows, name + "_fresh", w.write(change, start))
        b = base.copy()
        identity = (b.start, b.keys.data_ptr(), b.values.data_ptr())
        shapes = []

        def record_shape(module, args, shapes=shapes):
            shapes.append(list(args[0].shape))

        handle = w.model.model.embed_tokens.register_forward_pre_hook(record_shape)
        try:
            require(w.replace(b, index, change) is b, "replacement object")
        finally:
            handle.remove()
        w.check_bank(b)
        require(
            identity == (b.start, b.keys.data_ptr(), b.values.data_ptr())
            and shapes == sizes(w, [([change], start)])[0],
            "replacement locality",
        )
        rows[name + "/calls"] = np.array(shapes)
        bank_rows(rows, name, b)


@torch.no_grad()
def capture(w, batch, banks, outputs, first):
    a = batch.archive
    groups = batch.groups
    rows = {k: a[k] for k in ("query", "target", "index")}
    rows.update(
        starts=np.array([s for _, s in groups]),
        width=np.array([batch.width]),
        lengths=np.array([[len(w.layout.value(r)) for r in rs] for rs, _ in groups]),
    )
    for name in ("reference", "candidate"):
        lookup_rows(w, rows, name, banks[name])
    records, start = groups[0]
    for name in ("bank", "replace"):
        w.check_bank(outputs[name])
        bank_rows(rows, name, outputs[name])
    entry_rows(rows, "write", outputs["write"])
    entry_rows(rows, "fresh", w.write(w.layout.changed(records[8]), start))
    if first:
        rev = reference_keys(w, groups[::-1]).reshape(len(groups), 16, -1).flip(0)
        require(np.array_equal(bits(rev), rows["reference/key"]), "reference order drift")
        controls(w, rows, groups, banks["candidate"][0])
    return rows


def recount(out, panels, layout):
    reports = {}
    pooled = []
    all_streams = []
    for panel in PANELS:
        streams = []
        diagnostics = []
        measurements = []
        for j in range(16):
            path = out / f"{panel}-{j}"
            batch = read_batch(panels[panel], j, layout)
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
                row = dict(data)
            require(
                ("single/key" in row) == (j == 0)
                and ("reverse/key" in row) == (j == 0)
                and np.array_equal(row["starts"], [s for _, s in batch.groups])
                and np.array_equal(row["lengths"], batch.archive["I/slots"] + 2)
                and row["width"].item() == batch.width,
                "receipt layout",
            )
            if j == 0:
                for i in (0, 8, 15):
                    r = layout.changed(batch.groups[0][0][i])
                    require(
                        f"edit{i}/key" in row
                        and np.array_equal(
                            row[f"edit{i}/calls"],
                            [[1, len(layout.key(r))], [1, len(layout.value(r))]],
                        ),
                        "missing or invalid edit control",
                    )
            stat, checks = audit(row, batch.archive)
            logs = json.loads(path.with_suffix(".json").read_text())
            require(
                logs["checks"] == checks
                and logs["metrics"] == {k: describe(v) for k, v in stat.items()},
                "recount drift",
            )
            record = logs["timing"]
            require(
                record == json.loads((out / f"{panel}-{j}-time.json").read_text()),
                "timing receipt drift",
            )
            for arm in ("candidate", "reference", "bank", "write", "replace"):
                phases = (
                    ("key", "value", "full") if arm in ("candidate", "reference") else ("full",)
                )
                for phase in phases:
                    t = record[arm][phase]
                    gpu = t["cuda_s"]
                    require(
                        0 < t["wall_s"] < float("inf")
                        and (
                            (gpu is None and "allocated" not in record[arm])
                            or (gpu is not None and 0 <= gpu < float("inf"))
                        ),
                        "invalid timing",
                    )
            require(
                record["order"]
                == (["candidate", "reference"] if j % 2 else ["reference", "candidate"]),
                "timing order",
            )
            for name in ("candidate", "reference"):
                calls, counts = sizes_from_layout(layout, batch, name)
                require(
                    record[name]["calls"] == calls
                    and all(record[name][k] == v for k, v in counts.items()),
                    "token accounting",
                )
            measurements.append(record)
            streams.append(stat)
            diagnostics.append(checks)
        pooled.extend(measurements)
        all_streams.extend(streams)
        reports[panel] = {
            "metrics": combine(streams),
            "cost": costs(measurements),
            "lookups": lookup_summary(diagnostics),
            "reference_ok": all(x["reference_ok"] for x in diagnostics),
            "candidate_ok": all(x["candidate_ok"] for x in diagnostics),
        }
    valid = all(r["reference_ok"] for r in reports.values())
    passed = all(r["candidate_ok"] for r in reports.values())
    summary = combine(all_streams)
    require(
        summary["key"]["rows"] == summary["value"]["rows"] == 12288
        and summary["signal"]["rows"] == 6144,
        "coverage",
    )
    return {
        "panels": reports,
        "metrics": summary,
        "cost": costs(pooled),
        "status": "inconclusive" if not valid else "pass" if passed else "fail",
        "parity": valid and passed,
        "entries": 12288,
        "queries": 6144,
    }


def sizes_from_layout(layout, batch, name):
    lengths = batch.archive["I/slots"] + 2
    ks = lengths - len(layout.header) - 2 + len(layout.wrapper)
    width = batch.width if name == "reference" else int(lengths.max())
    calls = [[256, int(ks.max())]] + ([[16, width]] * 16 if name == "reference" else [[256, width]])
    return calls, {
        "entries": 256,
        "key_tokens": int(ks.sum()),
        "value_tokens": int(lengths.sum()),
        "key_padding": int(ks.max() * 256 - ks.sum()),
        "value_padding": int(width * 256 - lengths.sum()),
    }


def lookup_summary(checks):
    rows = [c["retrieval"] for c in checks]
    result = {
        k: sum(r[k] for r in rows)
        for k in ("disagreements", "tie_set_changes", "correctness_changes")
    }
    result["max_dot_drift"] = max(r["max_dot_drift"] for r in rows)
    for name in ("reference", "candidate"):
        result[name] = {k: sum(r[name][k] for r in rows) for k in ("queries", "ties", "misses")}
        result[name]["min_margin"] = min(r[name]["min_margin"] for r in rows)
    return result


def run(w, panels, probes, out, log, deadline, staging):
    initial = fingerprint(w.model, {"head": w.head}, probes)
    save(out / "initial.json", {"state_sha256": initial[1], "staging": staging})
    files = {name: sha(out / name) for name in ("plan.json", "initial.json")}
    for panel in PANELS:
        slowest = 0
        for j in range(16):
            batch = read_batch(panels[panel], j, w.layout)
            if j == 0:
                require(deadline - monotonic() > 30, "warm-up budget")
                (_, _, warm), elapsed = log.measure("warmup", pair, w, batch, 0, panel=panel)
                slowest = elapsed
                warmfile = panel + "-warmup.json"
                save(out / warmfile, warm)
                files[warmfile] = sha(out / warmfile)
            remaining = deadline - monotonic()
            log.event(
                "budget",
                "check",
                panel=panel,
                batch=j,
                reserve_s=30 + slowest,
                remaining_s=remaining,
            )
            require(remaining > 30 + slowest, "pair budget")
            (banks, outputs, timing), elapsed = log.measure(
                "pair", pair, w, batch, j, panel=panel, batch=j
            )
            slowest = max(slowest, elapsed)
            stem = f"{panel}-{j}"
            save(out / (stem + "-time.json"), timing)
            files[stem + "-time.json"] = sha(out / (stem + "-time.json"))
            rows = capture(w, batch, banks, outputs, j == 0)
            stored = archive(out, stem + ".npz", rows)
            files[stem + ".npz"] = sha(out / (stem + ".npz"))
            stat, checks = audit(stored, batch.archive)
            save(
                out / (stem + ".json"),
                {
                    "timing": timing,
                    "checks": checks,
                    "metrics": {k: describe(v) for k, v in stat.items()},
                },
            )
            files[stem + ".json"] = sha(out / (stem + ".json"))
            log.event(
                "audit",
                "done",
                panel=panel,
                batch=j,
                remaining_s=deadline - monotonic(),
                reference_ok=checks["reference_ok"],
                candidate_ok=checks["candidate_ok"],
            )
            del banks, outputs, stored, rows
    require(initial == fingerprint(w.model, {"head": w.head}, probes), "frozen state drift")
    verify(out, files)
    results, _ = log.measure("recount", recount, out, panels, w.layout)
    verify(out, files)
    return dict(
        **results,
        files=files,
        state_sha256=initial[1],
        updates=0,
        teacher_calls=0,
        predictions=0,
        decision="stop_for_review",
    )
