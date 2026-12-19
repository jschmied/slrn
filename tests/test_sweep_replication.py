"""Join the two frozen sweep plans on tiny CPU fixtures only."""

from dataclasses import replace

import test_aspect_diagnostics as diag_fixture
import test_functional_final
import test_sweep_screen as fixture
from test_shared_final import _cases, _check

from eval import aspect_diagnostics as diag
from eval import aspect_grid as grid
from eval import c2_screen, cg_k_controls, sweep_bootstrap
from slrn import sweep_config as cfg
from slrn import sweep_reuse as reuse
from slrn import sweep_stage as stage

fits, models = fixture.fits, fixture.models


def _samples(name, check):
    for i, row in enumerate(_cases(name, check)):
        if name == "A1" and row.sample.n_writes in (16, 32):
            yield replace(row, sample=diag_fixture._sample(row.sample.n_writes, i % 2))
        else:
            yield row


def test_replication_join(tmp_path, monkeypatch, models, fits):
    monkeypatch.setattr(test_functional_final, "_cases", _samples)
    audit = test_functional_final.audit.__wrapped__()
    old = cfg.score_specs(reuse.original())
    specs = cfg.load(reuse.CONFIGS / "replication.json", prior_specs=old)
    c2, asp, prior, now = (tmp_path / name for name in ("c2", "aspect", "sweep", "replication"))
    for root in (c2, asp, prior, now):
        (root / "screen").mkdir(parents=True)

    def standard(root, arms, **kwargs):
        return c2_screen._run(arms, root / "screen", audit, _check, _samples, 2, **kwargs)

    def screen(root, arms, scores, **kwargs):
        result = grid._run(arms, root / "screen", audit, _check, scores, 2, **kwargs)
        r = {"passed": True, "screen": scores, "grid": result, "files": result["files_sha256"]}
        cg_k_controls._write(root / "screen/report.json", r)
        return r

    # Use non-study seed 7 for the six middle cells. Endpoints are handcrafted above.
    generate, validate = grid.aspect.cases, grid.aspect.validate
    monkeypatch.setattr(
        grid.aspect, "cases", lambda name, n, seed, count: generate(name, n, seed=7, count=count)
    )
    monkeypatch.setattr(
        grid.aspect, "validate", lambda case, name, n, seed, i: validate(case, name, n, 7, i)
    )
    groups = {n: [diag_fixture._sample(n, i) for i in range(2)] for n in (16, 32)}
    monkeypatch.setattr(
        diag, "_subset", lambda *_: (groups, {"loads": [16, 32], "histories_per_load": 2})
    )
    monkeypatch.setattr(sweep_bootstrap, "_COUNT", 2)
    monkeypatch.setattr(sweep_bootstrap, "_DRAWS", 100)
    standard(c2, models)
    options = {"prior_screen": c2 / "screen/screen"}
    six = standard(asp, fits, **options)
    base = {**models, **fits}
    screen(asp, base, six)
    options["aspect_screen"] = asp / "screen/screen"
    original = {s.name: fixture._model(s) for s in old}
    eighteen = standard(prior, original, specs=old, **options)
    history = screen(prior, {**base, **original}, eighteen, specs=old, prior_grid=asp / "screen")
    history["diagnostics"] = diag.sweep({**base, **original}, None, audit, _check, old)
    latest = {s.name: fixture._model(s) for s in cfg.score_specs(specs)}
    states = {a: stage._state_hash(m) for a, m in latest.items()}
    monkeypatch.setattr(stage, "_restore", lambda *_: (latest, states))
    monkeypatch.setattr(models["M0"], "to", lambda *_: models["M0"])

    def current(arms, folder, audit, check, scored, c2_path, asp_path, **kwargs):
        assert c2_path == options["prior_screen"] and asp_path == options["aspect_screen"]
        return standard(now, arms, specs=scored, **options, **kwargs)

    monkeypatch.setattr(c2_screen, "sweep", current)
    monkeypatch.setattr(
        grid,
        "sweep",
        lambda arms, folder, audit, check, result, scored, root, **kw: grid._run(
            arms, folder, audit, check, result, 2, specs=scored, prior_grid=root, **kw
        ),
    )
    report = {}
    assert stage._screen(
        now / "screen",
        report,
        {},
        models,
        audit,
        _check,
        specs,
        c2,
        asp,
        {},
        {},
        prior={"screen": history},
        sweep_root=prior,
    )
    assert len(report["screen"]["models"]) == 25
    assert len(report["diagnostics"]["rank"]) == 25
    assert len(report["grid"]["cells"]) == 10
    assert report["bootstrap"]["contrasts"].keys() == reuse.PAIRS.keys()
    for contrast in reuse.PRIMARY:
        assert contrast in report["screen"]["paired_changes"]
    for a in original:
        assert report["diagnostics"]["rank"][a] == history["diagnostics"]["rank"][a]
    assert set(report["diagnostics"]["reversal"]["arms"]) == {
        "Delta",
        "Delta-lowbeta",
        "M0",
        *(s.name for s in (*old, *cfg.score_specs(specs)) if s.family == "delta"),
    }
