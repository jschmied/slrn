"""Public-query template scores and separate, post hoc interference attribution."""

import hashlib
from itertools import batched

import torch

from data.synthetic import QUERY, WRITE
from slrn.matrix_state import MatrixState, rmsnorm_fixed
from slrn.train import file_hash

from . import cg_width_templates as templates
from .cg_k_signal import _addresses, _close, _impulses, _scores
from .cg_path_replay import _native, _replay

CG = ("pre", "x", "V32", "A", "BA", "U32", "V64_0", "V64_1", "V64_2", "V64_3")
MATRIX = ("pre", "W_out")


def _match(memory, state, query):
    lag = torch.zeros(len(query), dtype=torch.long)
    if isinstance(memory, MatrixState):
        return memory.unprojected(state, query, query.new_zeros(len(query), 3), lag)
    unit = memory._key_factor(rmsnorm_fixed(query))
    return memory._matched(state, unit, lag).flatten(1)


def _stack(scores, stages, n):
    if set(scores) != set(stages):
        raise ValueError("unexpected template stages")
    x = torch.stack([scores[k] for k in stages], dim=1)
    if (
        x.shape != (n, len(stages), 256)
        or x.dtype != torch.float64
        or not torch.isfinite(x).all()
        or x.abs().max() > 1 + 1e-10
    ):
        raise ValueError("invalid cosine scores")
    return x


def _public(model, plans, inputs, scales, stages):
    """No Sample, target, private position, load or split is available here."""
    if set(inputs) != {"kind", "key", "value", "lag"} or inputs["lag"].count_nonzero():
        raise ValueError("expected public A-K events only")
    queries = inputs["kind"] == QUERY
    if not queries.any(dim=1).all():
        raise ValueError("missing query")
    n = len(queries)
    index = torch.arange(n), queries.long().argmax(dim=1)
    logits, traces, past = _native(model, inputs, index, scales is not None)
    heads = {"native": logits}
    if scales is not None:
        reads = [tr.reads[index] for tr in traces]
        local = traces[0].local[index]
        _close(_replay(model, local, past, reads), logits, "identity")
        heads["S"] = _replay(
            model, local, past, [r * s for r, s in zip(reads, scales, strict=True)]
        )
    scores = []
    matches = []
    for block, plan, tr in zip(model.blocks, plans, traces, strict=True):
        f = tr.features
        if f.ell[index].count_nonzero() or f.lag[index].count_nonzero():
            raise ValueError("unexpected lag feature")
        query = f.queries[index]
        matched = _match(block.memory, tr.states[index], query)
        evaluate = templates.prepare_query(plan, query)
        row, projected = evaluate(matched)
        _close(projected, tr.reads[index], "native read")
        scores.append(_stack(row, stages, n))
        matches.append((matched, evaluate))
    return torch.stack(scores, dim=1), heads, (index, traces, matches)


def _isolated(model, cases, context, stages):
    """Use private addresses only after the intact scores are fixed."""
    index, traces, matches = context
    rows, times = index
    positions = torch.tensor([_addresses(case.sample) for case in cases])
    if times.tolist() != [c.sample.queries[0].position for c in cases]:
        raise ValueError("first query mismatch")
    scores = []
    for block, tr, (matched, evaluate) in zip(model.blocks, traces, matches, strict=True):
        m = block.memory
        writes = tr.writes[rows[:, None], positions]
        aged, _, _ = _impulses(m, writes, times[:, None] - positions, isinstance(m, MatrixState))
        _close(aged.sum(1), tr.states[index], "causal writes")
        q = tr.features.queries[index]
        target, other = _match(
            m, torch.cat((aged[:, 0], aged[:, 1:].sum(1))), q.repeat(2, 1)
        ).chunk(2)
        _close(target + other, matched, "matched sum")
        row, projected = evaluate(matched, target, other)
        _close(projected, tr.reads[index], "intact reconstruction")
        scores.append(_stack(row, stages, len(cases)))
    return torch.stack(scores, dim=1)


def _ranks(scores, targets):
    """Append the equal-weight view and compare the target to all 255 alternatives."""
    views = torch.cat((scores, scores.mean(1, keepdim=True)), dim=1)
    ids = targets[:, None, None, None].expand(*views.shape[:-1], 1)
    correct = views.gather(-1, ids)
    views.scatter_(-1, ids, -torch.inf)
    rank = 1 + (views >= correct).sum(-1)
    gap = correct.squeeze(-1) - views.amax(-1)
    return rank.tolist(), gap.tolist()


def _views(intact, isolated, stages, targets):
    measures = {"intact": _ranks(intact, targets), "target_only": _ranks(isolated, targets)}
    path = stages[:5] if stages == CG else stages
    for i in range(len(targets)):
        result = {}
        for j, name in enumerate(("b0", "b1", "combined")):
            view = {}
            for mode, (ranks, gaps) in measures.items():
                view[mode] = {
                    stage: {"rank": rank, "gap": gap, "hit": rank == 1}
                    for stage, rank, gap in zip(stages, ranks[i][j], gaps[i][j], strict=True)
                }
            view["first_loss"] = next(
                (s for s in path if view["target_only"][s]["hit"] and not view["intact"][s]["hit"]),
                None,
            )
            result[name] = view
        yield result


def _join(batch, cell, heads, intact, isolated, stages, reference):
    labels = torch.tensor([int(c.sample.targets[c.sample.queries[0].position]) for c in batch])
    scored = {k: _scores(v, labels) for k, v in heads.items()}
    for i, (case, views) in enumerate(
        zip(batch, _views(intact, isolated, stages, labels), strict=True)
    ):
        s = case.sample
        q = s.queries[0]
        old = next(reference)
        ident = (case.case_id, cell, int(labels[i]), q.position, q.write_position, q.lag)
        if ident != tuple(
            old[k] for k in ("case_id", "cell", "target", "query", "target_write", "lag")
        ) or any(old["scores"][k] != v[i] for k, v in scored.items()):
            raise ValueError("unmatched prior history or head score")
        mask = s.kind[: q.position] == WRITE
        count = int(mask.sum())
        if count != q.load_at_query:
            raise ValueError("causal load mismatch")
        if s.n_writes == 1:
            for view in views.values():
                view["first_loss"] = None
        yield {
            "case_id": case.case_id,
            "cell": cell,
            "target": int(labels[i]),
            "lag": q.lag,
            "load": count,
            "duplicates": int((s.value[: q.position][mask] == labels[i]).sum()) > 1,
            "head": {k: v[i]["correct"] for k, v in scored.items()},
            "views": views,
        }


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def measure(model, groups, scales, reference, path):
    if (model.name == "M0") != (scales is None):
        raise ValueError("unexpected scale mode")
    plans = templates.prepare(model)
    stages = MATRIX if model.name == "M0" else CG
    sha = hashlib.sha256()
    rows = []
    previous = iter(reference)
    with path.open("xb") as f:
        for cell, cases in groups.items():
            for batch in batched(cases, 16):
                public = [c.sample.public() for c in batch]
                inputs = {k: torch.stack([x[k] for x in public]) for k in public[0]}
                intact, heads, context = _public(model, plans, inputs, scales, stages)
                isolated = _isolated(model, batch, context, stages)
                del context
                # Save the two blocks before indexing any score by its answer.
                raw = (
                    torch.stack((intact, isolated), dim=1)
                    .numpy()
                    .astype("<f8", copy=False)
                    .tobytes()
                )
                f.write(raw)
                sha.update(raw)
                rows.extend(_join(batch, cell, heads, intact, isolated, stages, previous))
    shape = [len(rows), 2, 2, len(stages), 256]
    if (
        next(previous, None) is not None
        or file_hash(path) != sha.hexdigest()
        or path.stat().st_size != len(rows) * 32 * len(stages) * 256
    ):
        raise ValueError("extra reference or corrupt score file")
    return rows, {
        "file": path.name,
        "sha256": sha.hexdigest(),
        "shape": shape,
        "dtype": "<f8",
        "modes": ["intact", "target_only"],
        "stages": list(stages),
        "checks": [p.checks for p in plans],
    }
