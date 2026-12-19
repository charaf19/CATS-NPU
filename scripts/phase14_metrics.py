"""Deterministic case and row comparisons."""

import numpy as np
from scripts.phase14_common import reference, require


def fingerprint(a):
    return a.dtype.str, a.shape, a.tobytes()


def status(calls, field, unsupported=False):
    if unsupported:
        return "unsupported"
    if sorted((r["session"], r["repeat"]) for r in calls) != [
        (s, j) for s in range(1, 4) for j in range(2)
    ]:
        return "missing"
    states = {r[field] for r in calls}
    return ("P" if states.pop() else "F") if len(states) == 1 else "inconsistent"


def transitions(a, b):
    paired = {i for i in a.keys() & b.keys() if a[i] in ("P", "F") and b[i] in ("P", "F")}
    groups = {x: sorted(i for i in paired if a[i] + b[i] == x) for x in ("PP", "PF", "FP", "FF")}
    union = sorted(groups["PF"] + groups["FP"] + groups["FF"])
    missing = {i: [a.get(i), b.get(i)] for i in sorted((a.keys() | b.keys()) - paired)}
    return dict(
        **groups,
        unpaired=missing,
        union=union,
        both_empty=not union,
        jaccard=len(groups["FF"]) / len(union) if union else None,
    )


def cross(a, k, ids):
    order = reference(a, len(a))
    rank = np.argsort(order) + 1
    truth = order[:k]
    winners = set(truth)
    common = len(set(ids) & winners)
    return dict(
        hits=common,
        omitted=k - common,
        overlap=common / k,
        loss=1 - common / k,
        ranks=rank[ids].tolist(),
        wrong_ranks=[int(rank[i]) for i in ids if i not in winners],
    )


def adjacent_masks(a, v, i):
    require(v.shape == i.shape == (len(a), 1), "malformed adjacent output")
    j = i[:, 0]
    valid = (j >= 0) & (j < 2) & np.issubdtype(i.dtype, np.integer)
    selected = a[np.arange(len(a)), np.where(valid, j, 0).astype(int)]
    target = (a[:, 1] > a[:, 0]).astype(int)
    m = valid & (selected == a.max(axis=1))
    assoc = valid & (selected == v[:, 0])
    stable = valid & (j == target)
    return dict(membership=~m, values=~assoc, stable=~stable, complete=~(m & assoc & stable))


def regions(a):
    lo, hi = a.astype(np.float64).T
    t = 2**-14
    masks = dict(
        negative=(lo > -t) & (lo < 0),
        positive=(hi > 0) & (hi < t),
        neg_transition=(lo == -t) & (hi > -t),
        pos_transition=(hi == t) & (lo < t),
        signed_zero=(lo == 0) & (hi == 0),
        normal=(hi <= -t) | (lo >= t),
    )
    require(np.all(sum(masks.values()) == 1), "regions must partition")
    return masks
