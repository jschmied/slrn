"""CG-K attention controls. Keep the pilot's A-K scoring and paired decision rules."""

import json
from hashlib import file_digest, sha256
from pathlib import Path

import torch

from data import manifests
from eval import decision, frozen, screen
from eval.state_memory import cache_bytes

_ARMS = ("T0", "T1")
_EDITS = {("A1", "far", 16), ("A2-H2-K", "far", 4), ("A2-H2-K", "far", 16)}


def _write(path, record):
    data = (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as out:
        out.write(data)
    return sha256(data).hexdigest()


def _verify(path, expected):
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"changed control receipt {path.name}")


class _Attention:
    """Expose the short variant to screen._batches without changing the trained model."""

    task = "A-K"

    def __init__(self, model, check):
        self.model = model
        self.variant = model.name
        self.check = check
        self.cost = None

    def parameters(self):
        return self.model.parameters()

    def __call__(self, *, kind, key, value, lag, memory_off):
        self.check()
        if memory_off or kind.shape[1] != 512 or lag.any():
            raise ValueError("expected intact A-K attention inputs")
        inputs = {"kind": kind, "key": key, "value": value, "lag": lag}
        logits, cache = self.model(**inputs)
        if logits.dtype != torch.float32 or logits.shape != (*kind.shape, 256):
            raise ValueError("expected FP32 byte logits")
        width = 512 if self.variant == "T0" else 32
        positions = torch.arange(512 - width, 512, device=kind.device).expand(len(kind), -1)
        if len(cache) != 2:
            raise ValueError("expected two attention blocks")
        for block in cache:
            kv = block.kv
            if (
                block.memory_off
                or block.state is not None
                or not torch.equal(kv.positions, positions)
            ):
                raise ValueError("unexpected attention cache")
            for tensor in (kv.keys, kv.values):
                if tensor.dtype != torch.float32 or tensor.shape != (len(kind), 2, width, 64):
                    raise ValueError("unexpected KV layout")
                if not tensor.isfinite().all():
                    raise FloatingPointError("nonfinite KV cache")
        if self.cost is None:
            self._padding(inputs, cache)
            state, kv = cache_bytes(cache, len(kind))
            self.cost = {
                "state_bytes_per_block": state,
                "kv_and_position_bytes_per_block": kv,
                "padding_ok": True,
            }
        return logits, cache

    def _padding(self, inputs, cache):
        # A masked continuation must consume no positions or change either live cache.
        self.check()
        pad = {k: v[:, :1] for k, v in inputs.items()}
        logits, after = self.model(
            **pad, valid=torch.zeros_like(pad["kind"], dtype=torch.bool), cache=cache
        )
        if logits.count_nonzero():
            raise ValueError("nonzero padded logits")
        for old, new in zip(cache, after, strict=True):
            if (
                new.state is not None
                or new.memory_off
                or any(
                    not torch.equal(getattr(old.kv, field), getattr(new.kv, field))
                    for field in ("positions", "keys", "values")
                )
            ):
                raise ValueError("padding changed attention cache")


class _Run:
    def __init__(self, directory, model, check):
        self.directory = directory
        directory.mkdir()
        self.arm = _Attention(model, check)
        self.summary = screen._Summary()
        self.manifests = {}
        self.ids = set()
        self.ordered_ids = {}

    def _manifest(self, cases, recipe, out, digest):
        name = "validation" if recipe["phase"] == "validation" else recipe["name"]
        fingerprint = sha256()
        ordered = sha256()
        histories = 0

        def stream():
            for case in cases(name):
                self.arm.check()
                if case.source != recipe["name"] or case.phase != recipe["phase"]:
                    raise ValueError(f"wrong stream for {name}")
                if not case.case_id or case.case_id in self.ids or case.intervention is not None:
                    raise ValueError(f"invalid or duplicate history in {name}")
                self.ids.add(case.case_id)
                ordered.update(case.case_id.encode())
                fingerprint.update(manifests.fingerprint(case))
                yield case

        for case, *outputs in screen._batches(self.arm, name, stream(), 32, None):
            histories += 1
            row = self.summary.record(name, case, *outputs)
            edit = self.arm.variant == "T1" and decision._key(row) in _EDITS
            if edit != ("leakage_max_abs" in row):
                raise ValueError("incorrect leakage replay coverage")
            line = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
            digest.update(line)
            out.write(line)
        expected = sum(key[0] == name for key in decision._grid("A-K")) * recipe["count"]
        if histories != expected:
            raise ValueError(f"incomplete {name} manifest")
        self.ordered_ids[name] = ordered.hexdigest()
        self.manifests[name] = {
            "recipe": recipe,
            "histories": histories,
            "sha256": fingerprint.hexdigest(),
        }

    def score(self, cases, recipes, validation=None):
        """Lock validation separately and include those exact rows in the full paired file."""
        filename = "validation.jsonl" if validation is None else "paired.jsonl"
        digest = sha256()
        model = self.arm.model
        training = model.training
        model.eval()
        try:
            with (self.directory / filename).open("xb") as out:
                if validation is not None:
                    with (self.directory / "validation.jsonl").open("rb") as source:
                        while chunk := source.read(1 << 20):
                            self.arm.check()
                            digest.update(chunk)
                            out.write(chunk)
                    if digest.hexdigest() != validation["paired_sha256"]:
                        raise ValueError("validation receipt changed")
                for recipe in recipes:
                    self.arm.check()
                    self._manifest(cases, recipe, out, digest)
        finally:
            model.train(training)
        evaluation = dict(
            self.summary.report("A-K"), manifests=dict(self.manifests), paired_file=filename
        )
        return dict(
            variant=model.variant,
            task=model.task,
            permutation=model.permutation,
            evaluation=evaluation,
            ordered_ids_sha256=dict(self.ordered_ids),
            paired_sha256=digest.hexdigest(),
            **self.arm.cost,
        )


def _validation(runs, reports, count, check):
    reference = None
    validation = {}
    expected = {key for key in decision._grid("A-K") if key[0] == "validation"}
    for name, run in runs.items():
        report = reports[name]
        ev = report["evaluation"]
        cells = {decision._key(c): c for c in ev["cells"]}
        if cells.keys() != expected or any(c["sequences"] != count for c in cells.values()):
            raise ValueError("incomplete validation cells")
        reference, _, _ = decision._paired(
            "A-K",
            run.directory,
            ev,
            cells,
            reference,
            report["paired_sha256"],
            on_row=lambda row: check(),
        )
        split, n = decision._target("A-K", name)
        validation[name] = {
            "split": split,
            "n": n,
            "accuracy": decision._validation("A-K", name, ev),
            "passed": decision.validation_passes("A-K", name, ev),
        }
    frozen.verify(
        reports["T0"]["evaluation"]["manifests"], reports["T1"]["evaluation"]["manifests"]
    )
    return validation


def _screen(runs, reports, count, check):
    inputs = {}
    for name, run in runs.items():
        report = reports[name]
        ev = report["evaluation"]
        edits = _EDITS if name == "T1" else set()
        if (
            ev["memory_off"]
            or ev["replay_sequences"] != len(edits) * count
            or {decision._key(c) for c in ev["leakage_checks"]} != edits
        ):
            raise ValueError("unexpected attention replay totals")
        inputs[name] = run.directory, ev, report["paired_sha256"]
    means, hist, leakage = decision._read_pairs(
        "A-K", inputs, count, collector=lambda name: lambda row: check()
    )
    check()
    return _judge(means, hist, leakage, count)


def _judge(means, hist, leakage, count):
    # The pilot's _finish also requires D0/D1 and computes descriptive contrasts.
    result = decision._controls("A-K", means, hist)
    result["leakage_failures"] = leakage
    if leakage:
        result["issues"].append("leakage check failed or missing")
    if count < decision.MIN_QUERIES:
        result["issues"].append("fewer than 1000 paired queries per screening bin")
    return result


@torch.inference_mode()
def _run(models, root, check, cases, count, *, namespace="cg-k-v1", seed=52):
    check()
    if set(models) != set(_ARMS):
        raise ValueError("expected exactly T0 and T1")
    for name, model in models.items():
        if (model.name, model.variant, model.task, model.permutation) != (
            name,
            f"{namespace}/{name}",
            "A-K",
            "P1",
        ):
            raise ValueError(f"wrong CG-K control for {name}")
    directory = Path(root) / "controls"
    directory.mkdir(mode=0o700)
    runs = {name: _Run(directory / name, models[name], check) for name in _ARMS}
    recipes = frozen.recipes("A-K", seed, count)
    locked = {name: run.score(cases, recipes[:1]) for name, run in runs.items()}
    validation = _validation(runs, locked, count, check)
    passed = all(cell["passed"] for cell in validation.values())
    lock = _write(
        directory / "validation.json",
        {"validation": validation, "reports": locked, "passed": passed},
    )
    result = {"passed": passed, "validation": validation, "validation_sha256": lock}
    if passed:
        reports = {}
        hashes = {}
        for name, run in runs.items():
            reports[name] = run.score(cases, recipes[1:], locked[name])
            hashes[name] = _write(run.directory / "report.json", reports[name])
        for name, run in runs.items():
            _verify(run.directory / "report.json", hashes[name])
            _verify(run.directory / "validation.jsonl", locked[name]["paired_sha256"])
        screen_result = _screen(runs, reports, count, check)
        result.update(
            controls=screen_result, passed=not screen_result["issues"], report_sha256=hashes
        )
    _verify(directory / "validation.json", lock)
    result["manifests"] = runs["T0"].manifests
    result["ordered_ids_sha256"] = runs["T0"].ordered_ids
    check()
    _write(directory / "decision.json", result)
    return result


def controls(models, root, check):
    """Run on the caller's final checkpoints and audited data in a fresh root/controls.

    Compare the returned manifests and ordered_ids_sha256 with the corresponding
    streams in the pre-fit audit before proceeding. No checkpoint or audit path
    is inferred from the output directory.

    Validation or screening misses return passed=False. Integrity, numerical,
    deadline and I/O errors propagate and must also stop the run.
    """
    from data.cg_k import cases

    return _run(models, root, check, cases, 1000)
