"""Passive controls. No hypothesis-class lookup."""

from collections import deque

import numpy as np

from .orl_data import A, X, compatible, direct

METHODS = ("partial", "completion", "forced", "rpni")


def blank():
    return np.empty((0, 8, 3), np.int8)


def resolved(rule, packet):
    # Check every fully specified observation. A count is testable once
    # every member of that block has a determined return bit.
    kept = []
    missing = set()
    for r in packet.rows:
        x = r.x
        for a in r.word:
            x = rule[x, a]
            if x < 0:
                break
        else:
            kept.append(r)
            continue
        if r.kind == "item":
            missing.add(r.block)
    rows = tuple(r for r in kept if r.kind not in ("item", "total") or r.block not in missing)
    return packet._replace(rows=rows)


def tables(packet, method):
    edges = direct(packet)
    if edges is None:
        return blank()
    if method == "rpni":
        return merge(packet)
    rule = np.full((8, 3), -1, np.int8)
    for (x, a), y in edges.items():
        rule[x, a] = y
    if method != "partial":
        for a in A:
            slots = rule[:, a] < 0
            if method == "completion" or slots.sum() == 1:
                rule[slots, a] = sorted(set(X) - set(rule[:, a]))
    if method != "partial" and not compatible(rule, resolved(rule, packet)):
        return blank()
    return rule[None]


def merge(packet):
    # Prefix forest rooted at the eight named states. A node carries the
    # allowed final labels of all strings merged into this prefix.
    edges = [{} for _ in X]
    allowed = [1 << x for x in X]
    order = {}
    for r in sorted(packet.rows):
        if not r.word:
            continue
        node = r.x
        for j, a in enumerate(r.word, 1):
            if a not in edges[node]:
                edges[node][a] = len(edges)
                order[len(edges)] = (j, r.x, r.word[:j])
                edges.append({})
                allowed.append(255)
            node = edges[node][a]
            if r.kind == "first" and j <= r.y:
                allowed[node] &= (1 << r.x) if j == r.y else 255 ^ (1 << r.x)
        if r.kind == "state":
            allowed[node] &= 1 << r.y
        if r.kind in ("bit", "copy"):
            allowed[node] &= 1 << r.x if r.y else 255 ^ (1 << r.x)
    if not all(allowed):
        return blank()
    parent = list(range(len(edges)))

    def join(src, dst):
        # Tentative deterministic closure, rolled back on conflict.
        groups = parent.copy()
        links = edges.copy()
        masks = allowed.copy()
        work = deque([(src, dst)])
        while work:
            u, v = work.popleft()
            while groups[u] != u:
                u = groups[u]
            while groups[v] != v:
                v = groups[v]
            if u == v:
                continue
            if u < v:
                u, v = v, u
            mask = masks[u] & masks[v]
            if not mask:
                return False
            groups[u] = v
            masks[v] = mask
            work.extend((links[u][a], links[v][a]) for a in links[u].keys() & links[v].keys())
            links[v] = {**links[u], **links[v]}
        parent[:] = groups
        edges[:] = links
        allowed[:] = masks
        return True

    # Force positive examples before speculative breadth-first merging.
    for node in sorted(order, key=order.get):
        if allowed[node].bit_count() == 1 and not join(node, allowed[node].bit_length() - 1):
            return blank()
    red = list(X)
    for node in sorted(order, key=order.get):
        if parent[node] != node:
            continue
        if not any(join(node, v) for v in red if parent[v] == v):
            red.append(node)
    rule = np.full((8, 3), -1, np.int8)
    for x in X:
        for a, y in edges[x].items():
            while y != parent[y]:
                y = parent[y]
            if y < 8:
                rule[x, a] = y
    if (rule >= 0).all() and not compatible(rule, packet):
        return blank()
    return rule[None]
