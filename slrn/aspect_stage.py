"""One private aspect allocation, sharing the C2 custody and device guard."""

from eval import aspect_diagnostics, aspect_grid, c2_screen

from . import aspect_preflight, c2_run, c2_stage
from .aspect_run import FITS, NAMESPACE, PREVIOUS, binding, previous


def _screen(folder, report, fit, models, audit, check, c2_root, old):
    arms = c2_stage._restore(folder.parent, fit, audit, check, FITS, binding)
    standard = c2_screen.aspect(arms, folder, audit, check, c2_root / "screen/screen")
    report["screen"] = standard
    baseline = old["screen"]["screen"]
    if any(standard["models"][a] != baseline["models"][a] for a in c2_run.ARMS):
        raise ValueError("historical summaries changed")
    arms.update(c2_stage._restore(c2_root, old["fit"], audit, check, c2_run.FITS, c2_run.binding))
    arms.update({k: m.to("cuda") for k, m in models.items()})
    report["grid"] = aspect_grid.evaluate(arms, folder, audit, check, standard)
    report["diagnostics"] = aspect_diagnostics.evaluate(arms, folder, audit, check)
    c2_stage._check_states(arms, fit, FITS)
    c2_stage._check_states(arms, old["fit"], c2_run.FITS)
    return standard["valid"] and report["diagnostics"]["reversal"]["m0_control"]["passed"]


def run(folder, deadline, attempt, records, *, archive, cpu, sha, c2_root):
    stage = attempt["stage"]
    report, models, audit, check = c2_stage._setup(
        deadline, attempt, records, archive, cpu, sha, NAMESPACE
    )
    old = previous(c2_root, sha, full=stage == "screen", cpu=cpu)
    if old["screen"]["archive"] != report["archive"]:
        raise ValueError("C2 archive changed")
    report["previous_screen_sha256"] = PREVIOUS
    check(sum(attempt["device_forecast"].values()))
    if stage == "preflight":
        report["probe"] = aspect_preflight.preflight(folder, check)
        passed = report["probe"]["passed"]
    elif stage == "fit":
        passed = c2_stage._fit(folder, report, records, audit, check, FITS, binding)
    elif stage == "screen":
        passed = _screen(folder, report, records["fit"], models, audit, check, c2_root, old)
    else:
        raise ValueError("unexpected aspect stage")
    c2_stage._finish(folder, report, records, check, deadline, passed, archive, models)
