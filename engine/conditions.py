"""Row filter for reduction conditions (colour groups, 1X2 counts, points, total odds).

cond_mask(grids, n, cond, played, groups, points, odds, zero_as_unused) -> boolean mask over rows.
The same semantics as the condition fields in reducering.se (min/max per group).
"""
import numpy as np

SIGNS = "1X2"


def cond_mask(grids, n, cond, played, groups, points, odds, zero_as_unused):
    typ, g, mn, mx, _ = cond
    if zero_as_unused:
        mn = None if mn == 0 else mn
        mx = None if mx == 0 else mx
    if mn is None and mx is None:
        return None
    if typ == "färg":
        member = np.array([[g in groups[(m, t)] for t in SIGNS] for m in range(1, n + 1)])
        val = member[np.arange(n), grids].sum(1)
    elif typ == "1X2":
        val = (grids == SIGNS.index(g)).sum(1)
    elif typ == "poäng":
        P = np.array([[points.get(f"{m}-{t}", 0) for t in SIGNS] for m in range(1, n + 1)])
        val = P[np.arange(n), grids].sum(1)
    elif typ == "totalodds":
        O = np.array(odds, dtype=float)
        val = np.prod(O[np.arange(n), grids], axis=1)
    else:
        return "ej_simulerbar"
    ok = np.ones(len(grids), bool)
    if mn is not None:
        ok &= val >= mn
    if mx is not None:
        ok &= val <= mx
    return ok
