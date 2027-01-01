"""Paired interventions and no-record prose checks. No fitting."""

from hashlib import sha256

import torch
import torch.nn.functional as F

from . import r018_data as d
from . import r018_fit as f
from . import r018_model as m
from .frozen_study import check


def record(target, name, y):
    pred = f.top(y)
    item = target.setdefault(name, {"pred": [], "digest": []})
    item["pred"].extend(pred.tolist())
    item["digest"].extend(sha256(row).hexdigest() for row in y.contiguous().cpu().numpy())
    return pred


def plain(lm, rows):
    return m.project(lm, m.raw(lm, m.inf.encode_h2_prefix_h10(lm, rows))[:, -1])[1]


@torch.no_grad()
def text(lm, r, ev, micro):
    send = ev["send"]
    q = ev["query"]
    data = {}
    for j in range(0, len(send), micro):
        record(data, "H1", plain(lm, [x["literal"] for x in send[j : j + micro]]))
    pred = data["H1"]["pred"]
    chain = []
    invalid = []
    for row in q:
        idx = row["id"]
        invalid.append(pred[idx] != send[idx]["gold"])
        s = r.tok.decode([pred[idx]]).lstrip(" ")
        ids = d.i.render_literal_h2_prompt(r, 700 + row["bank"], s, row["options"], row["task"])[1]
        if not invalid[-1]:
            check(ids == row["literal"], "chain decode")
        chain.append(ids)
    for start in range(0, len(q), micro):
        part = q[start : start + micro]
        x = m.inf.encode_h2_prefix_h10(lm, [row["neutral"] for row in part])
        lit = m.inf.encode_h2_prefix_h10(lm, [row["literal"] for row in part])
        record(data, "N", m.receive(lm, None, x, None)[1])
        record(data, "GOLD", m.project(lm, m.raw(lm, lit)[:, -1])[1])
        record(data, "ORACLE", m.receive(lm, None, x, lit[:, 44])[1])
        rows = chain[start : start + micro]
        logits = [None] * len(rows)
        for width in sorted(set(map(len, rows))):
            ids = [j for j, s in enumerate(rows) if len(s) == width]
            for j, y in zip(ids, plain(lm, [rows[j] for j in ids]), strict=True):
                logits[j] = y
        record(data, "CHAIN", torch.stack(logits))
    return {"data": data, "invalid": invalid, "chain": chain}


def retention(lm, arm, ev, guard):
    result = []
    for book in ev["books"]:
        rows = []
        for start in range(0, len(book), 2):
            guard()
            ids = torch.tensor(book[start : start + 2], device=lm.device)
            base = lm.model
            emb = base.embed_tokens(ids)
            h = m.blocks(base, base.layers[:10], emb, m.pos(emb))

            def evaluate(active, h=h):
                with m.adapters(lm, active):
                    return m.project(lm, m.raw(lm, h)[:, :-1])[1]

            y = evaluate(None)
            z = evaluate(arm)
            if arm.name != "L":
                check(torch.equal(y, z), "bypass")
            else:
                check(torch.equal(y, evaluate(None)), "disabled LoRA")
            a, b = f.top(y), f.top(z)
            truth = ids[:, 1:]
            ya, za = F.log_softmax(y, -1), F.log_softmax(z, -1)
            nll = (ya - za).gather(2, truth.unsqueeze(-1)).squeeze(-1)
            loss = (a == truth).float() - (b == truth).float()
            kl = (ya.exp() * (ya - za)).sum(-1)
            stats = torch.stack([nll, loss, kl, (a != b).float()], 2).mean(1)
            check(torch.isfinite(stats).all(), "retention finite")
            rows.extend(stats.tolist())
            del y, z, ya, za
        result.append(rows)
    return result


def relation(lm, arm, ev, word, z, micro, common):
    rows = ev["send"]
    out = {}
    for j in range(0, len(rows), micro):
        part = rows[j : j + micro]
        ids = [x["relation"] for x in part]
        h, k, ix = m.cache(lm, ids, word, micro)
        x, refs = h[ix], k[ix]
        opp = torch.arange(len(x), device=lm.device) ^ 1
        g = z[j : j + len(x)]
        check(torch.equal(x, x[opp]), "code pairing")
        y = m.receive(lm, arm, x, g, refs)[1]
        wrong = m.receive(lm, arm, x, g[opp], refs)[1]
        check(torch.equal(y[opp], wrong), "code swap")
        record(out, "main", y)
        record(out, "wrong", wrong)
        if arm.name == "B":
            literal = [s[:44] + [row["gold"]] + s[45:] for row, s in zip(part, ids, strict=True)]
            chained = [
                s[:44] + [common["data"]["H1"]["pred"][j + t]] + s[45:] for t, s in enumerate(ids)
            ]
            lit = m.inf.encode_h2_prefix_h10(lm, literal)
            record(out, "GOLD", m.project(lm, m.raw(lm, lit)[:, -1])[1])
            record(out, "N", m.receive(lm, None, x, None)[1])
            record(out, "ORACLE", m.receive(lm, None, x, lit[:, 44])[1])
            record(out, "CHAIN", plain(lm, chained))
    return out


@torch.no_grad()
def evaluate(lm, recon, arm, ev, word, micro, common, guard):
    with f.Clock(lm) as single:
        first = ev["send"][:1]
        z1 = arm.bridge(*f.sender(lm, recon, first))
        x, k, _ = m.cache(lm, [ev["query"][0]["neutral"]], word)
        m.receive(lm, arm, x, z1, k)
    with f.Clock(lm) as batch:
        z = arm.bridge(*f.sender(lm, recon, ev["send"]))
        x, k, i = m.cache(lm, [q["neutral"] for q in ev["query"]], word, micro)
        for j in range(0, len(i), micro):
            ix = i[j : j + micro]
            m.receive(lm, arm, x[ix], z[[q["id"] for q in ev["query"][j : j + micro]]], k[ix])
    null = arm.bridge(*f.sender(lm, recon, ev["send"], h1="null"))
    perm = arm.bridge(*f.sender(lm, recon, ev["send"], donors="permuted"))
    data = {}
    traces = []
    times = []
    checks = []
    for start in range(0, len(i), micro):
        guard()
        with f.Clock(lm) as timer:
            ix = i[start : start + micro]
            ids = torch.tensor(
                [q["id"] for q in ev["query"][start : start + micro]], device=lm.device
            )
            h, refs = x[ix], k[ix]
            opp = torch.arange(len(h), device=lm.device) ^ 2
            check(torch.equal(h, h[opp]) and torch.equal(ids[opp], ids ^ 1), "opponents")
            donor = z[ids]
            checks.extend(sha256(u).hexdigest() for u in donor.contiguous().cpu().numpy())

            def run(name, t, h=h, refs=refs, **kw):
                logits = m.receive(lm, arm, h, t, refs, **kw)[1]
                record(data, name, logits)
                return logits

            trace = []
            y = run("main", donor, **({"trace": trace} if arm.name == "C" else {}))
            if trace:
                traces.extend(torch.stack(trace, 1).tolist())
            check(torch.equal(run("wrong", donor[opp]), y[opp]), "wrong query")
            n = run("null", null[ids])
            check(torch.equal(n, n[opp]), "NULL")
            run("perm", perm[ids])
            record(data, "absent", m.receive(lm, arm if arm.name == "L" else None, h, None)[1])
            record(data, "head", m.project(lm, donor.bfloat16())[1])
            with m.adapters(lm, arm):
                cue = m.raw(lm, h)[:, -1].float()
            v = cue + donor * (cue.norm(dim=-1, keepdim=True) / donor.norm(dim=-1, keepdim=True))
            record(data, "cue", m.project(lm, v.bfloat16())[1])
            if arm.name == "C":
                for site in (11, 19, 28):
                    run(str(site), donor, sites=(site,))
                run("untyped", donor, typed=False)
                run("all", donor, sites=m.ALL, typed=False)
                closed = run("closed", donor, sites=())
                check(torch.equal(closed, m.receive(lm, None, h, None)[1]), "closed identity")
                run("type", h[:, 44])
                for site in m.OPEN:
                    run("swap" + str(site), donor, swap=site)
        times.append(timer.cost)
    with f.Clock(lm) as novel:
        code = relation(lm, arm, ev, word, z, micro, common)
    with f.Clock(lm) as language:
        books = retention(lm, arm, ev, guard)
    return {
        "data": data,
        "checks": checks,
        "trace": traces,
        "code": code,
        "retention": books,
        "times": times,
        "single": single.cost,
        "batch": batch.cost,
        "novel": novel.cost,
        "language": language.cost,
        "cache_bytes": sum(t.numel() * t.element_size() for t in (x, k, i, z)),
        "record_bytes": z[0].numel() * z.element_size(),
    }
