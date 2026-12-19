"""Private 21/22 A-K follow-up with two fits and four frozen references."""

from functools import partial

from . import c2_run as base
from . import cg_k_run as guard
from . import functional_run as shared
from .c2_run import LIMITS, STAGES, prior

reserved = base.reserved

NAMESPACE = "ak-aspect-21-22-v1"
FITS = ("Delta-lowbeta", "M0-32x8")
ARMS = (*FITS, "Delta", "M0", "C2-0", "D0")
PREVIOUS = "0adadf5ade247a9655f04a9f20cfb8dfb4293fccf5c46f724f3413c92d45455f"


def previous(root, sha, *, full=False, cpu=None):
    """Authenticate the completed C2 chain. Check its raw inventory when consumed."""

    def verify(folder, r, attempt):
        if (folder / "report.json").is_symlink() or r["cpu_sha256"] != sha:
            raise ValueError("unmatched C2 evidence")
        if full:
            base.validate(folder, r, attempt, cpu=cpu, sha=sha)

    return guard._prior(root, "done", PREVIOUS, (*STAGES, "done"), verify)


def forecast(stage, probe):
    # Two full screens + intermediate loads + reversal. Historical arms
    # only need 6000-6512 forwards each, rounded up from the C2 allocation.
    costs = base.forecast(stage, probe, fits=FITS, sequences=63000)
    if stage == "screen":
        costs.update({"Delta": 25.0, "M0": 30.0, "C2-0": 20.0, "D0": 40.0})
    return costs


def binding(r, audit):
    return dict(base._binding(r, audit, NAMESPACE), previous_screen_sha256=PREVIOUS)


def _screen(
    folder,
    r,
    audit,
    *,
    arms=ARMS,
    written=FITS,
    namespace=NAMESPACE,
    reverse=("Delta", "Delta-lowbeta", "M0"),
):
    grid, diag = r["grid"], r["diagnostics"]
    rev = diag["reversal"]
    path = "grid/paired.jsonl"
    cells = grid["cells"]
    if (
        grid["namespace"] != namespace
        or grid["data_seed"] != 92
        or grid["audit_sha256"] != shared.AUDIT
        or grid["standard_sha256"] != r["screen"]["decision_sha256"]
        or grid["files_sha256"] != {path: r["files"][path]}
        or len(cells) != 10
        or {(c["name"], c["split"], c["n"]) for c in cells}
        != {
            (name, split, n)
            for name, split in (("A1", "far"), ("A-Near", "near"))
            for n in (16, 20, 24, 28, 32)
        }
        or any(
            c["queries"] != 8000 or c["sequences"] != 1000 or set(c["models"]) != set(arms)
            for c in cells
        )
        or set(diag["rank"]) != set(arms)
        or any(len(row["blocks"]) != 2 for row in diag["rank"].values())
        or rev["loads"] != [16, 32]
        or rev["histories_per_load"] != 128
        or set(rev["arms"]) != set(reverse)
        or rev["m0_control"]["passed"] is not (not rev["m0_control"]["failures"])
    ):
        raise ValueError("aspect grid or diagnostic evidence mismatch")
    valid = base._screen(
        folder, r, audit, arms=arms, written=written, namespace=namespace, extra=(path,)
    )
    return valid and rev["m0_control"]["passed"]


def validate(folder, r, attempt, *, cpu, sha):
    audit = base._common(folder, r, attempt, cpu, sha, NAMESPACE)
    if r["previous_screen_sha256"] != PREVIOUS:
        raise ValueError("wrong C2 source")
    stage = attempt["stage"]
    if stage == "preflight":
        valid = base._probe(r["probe"], fits=FITS, namespace=NAMESPACE, ratio_arms=FITS)
    elif stage == "fit":
        valid = base._fit(folder, r, audit, fits=FITS, namespace=NAMESPACE, bind=binding)
    else:
        valid = _screen(folder, r, audit)
    if r["passed"] is not valid:
        raise ValueError("inconsistent aspect integrity status")


def _worker(*args, **kwargs):
    from .aspect_stage import run

    run(*args, **kwargs)


def dispatch(args):
    shared.separate(args.archive, args.cpu_root, args.root, args.c2_root)
    root = args.c2_root.resolve(strict=True)
    # Refuse to spend a fit allocation on an incomplete historical archive.
    previous(root, args.cpu_sha256, full=args.stage == "preflight", cpu=args.cpu_root)
    return shared._dispatch(args, LIMITS, prior, forecast, partial(_worker, c2_root=root), validate)


def main(argv=None):
    return shared._cli(argv, __doc__, STAGES, dispatch, c2_root=True)


if __name__ == "__main__":
    main()
