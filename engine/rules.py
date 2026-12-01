#!/usr/bin/env python3
"""The blueprint rules (R1–R8, docs/METHOD.md) as code, plus scoring of any ticket.

    generera(odds, streck)        -> lapp enligt de låsta reglerna i docs/METHOD.md
    betygsatt(lapp, odds, streck) -> antal rader, kostnad, värde, träffeffektivitet, P(13), P(>=10)

odds:   13x3 (1, X, 2) decimalodds
streck: 13x3 i procent eller andel (normaliseras per match)

En *lapp* är en dict med antingen
    {"ram": ["1", "1X2", "X2", ...],                      # 13 strängar
     "grupper": {"röd": [(1, "1"), (4, "2")], ...},        # (matchnr 1-13, tecken)
     "villkor": [{"typ": "färg", "grupp": "röd", "min": 1, "max": 1},
                 {"typ": "1X2", "grupp": "X", "min": None, "max": 4},
                 {"typ": "poäng", "grupp": "P", "min": 1, "max": 2}],
     "poang": {(2, "1"): 1}}                               # valfritt
eller bara explicita rader:
    {"rader": array (n x 13) av 0/1/2}, eller sökvägen till en radfil i formatet "E,1,X,2,..."
    (som agentens out/rader_*.txt). Ramen blir då unionen av tecken per match.

Uses devig_shin, product_tensor, exact_distance_sum, expand_sets, rows_to_idx from stryk.py
and cond_mask from conditions.py.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from stryk import (devig_shin, product_tensor, exact_distance_sum,  # noqa: E402
                   expand_sets, rows_to_idx, SHAPE, NM)
from conditions import cond_mask  # noqa: E402

SIGNS = "1X2"
KOSTNAD_PER_RAD = 1.0  # kr, Stryktipset/Europatipset


# ============================================================ grunddata
def sannolikheter(odds):
    """13x3 marginalfria sannolikheter enligt Shin (stryk.devig_shin)."""
    return np.array([devig_shin(o) for o in np.asarray(odds, float)])


def norm_streck(streck):
    s = np.asarray(streck, float)
    return s / s.sum(1, keepdims=True)


# ============================================================ lappens rader
def _ram_sets(ram):
    return [[SIGNS.index(c) for c in r] for r in ram]


def ram_rader(ram):
    return expand_sets(_ram_sets(ram))


def _villkor_till_cond(v):
    return (v["typ"], v.get("grupp", ""), v.get("min"), v.get("max"), None)


def behallna_mask(lapp, rader):
    """Bool-mask över ramens rader: vilka klarar alla villkor."""
    n = NM
    played = {(m, t): t in lapp["ram"][m - 1] for m in range(1, n + 1) for t in SIGNS}
    groups = {(m, t): [] for m in range(1, n + 1) for t in SIGNS}
    for g, members in lapp.get("grupper", {}).items():
        for (m, t) in members:
            groups[(m, t)].append(g)
    points = {f"{m}-{t}": p for (m, t), p in lapp.get("poang", {}).items()}
    ok = np.ones(len(rader), bool)
    for v in lapp.get("villkor", []):
        msk = cond_mask(rader, n, _villkor_till_cond(v), played, groups, points, None, False)
        if msk is None:
            continue
        if isinstance(msk, str):
            raise ValueError(f"villkor kan inte räknas: {v}")
        ok &= msk
    return ok


def las_radfil(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("E,"):
            rows.append([SIGNS.index(c) for c in line[2:].split(",")])
    return np.array(rows, np.int8)


def lapp_rader(lapp):
    """-> (ramens rader, mask för behållna)."""
    if isinstance(lapp, (str, Path)):
        lapp = {"rader": las_radfil(lapp)}
    if "rader" in lapp and "ram" not in lapp:
        kept = np.unique(np.asarray(lapp["rader"], np.int8), axis=0)
        ram = ["".join(SIGNS[i] for i in sorted(set(kept[:, m]))) for m in range(NM)]
        rader = ram_rader(ram)
        mask = np.isin(rows_to_idx(rader), rows_to_idx(kept))
        return rader, mask
    rader = ram_rader(lapp["ram"])
    return rader, behallna_mask(lapp, rader)


# ============================================================ betygsättning
def _rad_storheter(rader, p, s):
    idx = np.arange(NM)
    lp = np.log(p[idx, rader]).sum(1)
    ls = np.log(s[idx, rader]).sum(1)
    return lp, ls


def betygsatt(lapp, odds, streck, utfall=None):
    """Betygsätter en lapp. utfall (valfritt) = sträng som '1X2...' för efterhandsfält.

    vardekvot för en rad = produkten av tecknens sannolikhet/streck.
    varde_*_medel   : aritmetiskt medel av radernas värdekvot (som uppdraget anger)
    varde_*_geo     : geometriskt medel (robust mot enstaka extrema rader)
    trafeffektivitet: P(utfall bland behållna | utfall i ram) / (behållna / ram). >1 = bättre än
                      en slumpmässig reducering av ramen med samma storlek.
    """
    p = sannolikheter(odds)
    s = norm_streck(streck)
    rader, mask = lapp_rader(lapp)
    lp, ls = _rad_storheter(rader, p, s)
    lv = lp - ls
    P = np.exp(lp)
    n_ram, n_beh = len(rader), int(mask.sum())
    p_ram, p_beh = P.sum(), P[mask].sum()

    def medel(x):
        return float(np.exp(x).mean()) if len(x) else float("nan")

    def geo(x):
        return float(np.exp(x.mean())) if len(x) else float("nan")

    out = dict(
        rader=n_beh, kostnad=n_beh * KOSTNAD_PER_RAD, ram_rader=n_ram,
        reduceringsgrad=1 - n_beh / n_ram,
        varde_behallna_medel=medel(lv[mask]), varde_bort_medel=medel(lv[~mask]),
        varde_behallna_geo=geo(lv[mask]), varde_bort_geo=geo(lv[~mask]),
        P_ram=float(p_ram), P13=float(p_beh),
        trafeffektivitet=float((p_beh / p_ram) / (n_beh / n_ram)) if p_ram > 0 else float("nan"),
    )
    out["varde_kvot_medel"] = out["varde_behallna_medel"] / out["varde_bort_medel"] if n_beh < n_ram else float("nan")
    out["varde_kvot_geo"] = out["varde_behallna_geo"] / out["varde_bort_geo"] if n_beh < n_ram else float("nan")
    out.update(_p_minst(rader[mask], p))
    if utfall is not None:
        u = np.array([SIGNS.index(c) for c in utfall], np.int8)
        corr = (rader[mask] == u).sum(1)
        out["ratt"] = int(corr.max()) if len(corr) else 0
        out["ratt_fordelning"] = {g: int((corr == g).sum()) for g in (13, 12, 11, 10)}
    return out


def _p_minst(kept, p):
    """P(bästa rad >= g) för g = 13..10, exakt över alla 3^13 utfall (oberoende matcher)."""
    I = np.zeros(SHAPE)
    I.ravel()[rows_to_idx(kept)] = 1.0
    Pt = product_tensor(p)
    covered = I > 0
    res = {}
    for d, name in ((1, "P_minst12"), (2, "P_minst11"), (3, "P_minst10")):
        covered = covered | (exact_distance_sum(I, d) > 0)
        res[name] = float(Pt[covered].sum())
    return res


# ============================================================ generering enligt reglerna
# Parametrarna är LÅSTA i docs/METHOD.md (2026-11-08). Ändra dem inte här utan att ändra docs/METHOD.md.
PARAM = dict(
    spik_p_min=0.65,          # R2: oddsfavorit med p >= 0,65 spikas
    spik_antal=2,             # R2: fyll på till 2 spikar ...
    spik_fyll_p_min=0.45,     # R2: ... bland oddsfavoriter med p >= 0,45, högst värdekvot först
    spik_max=3,               # R2: aldrig fler än 3 spikar
    halv_vq_max=0.80,         # R3: halvgardera om ett tecken har värdekvot < 0,80 (tecknet stryks)
    halv_max=1,               # R3: högst 1 halvgardering
    underdog_vq_min=1.20,     # R4: understreckad underdog (1 eller 2, ej X) med vq >= 1,20 färgas
    underdog_max=3,           # R4: högst 3 sådana, i en egen grupp
    grupp_storlek=(2, 4),     # R5: 2–4 tecken per grupp
    favorit_grupper=3,        # R5: favoriterna delas i 3 grupper (+ ev. underdoggrupp = 4)
    tackning_start=0.80,      # R6: villkor = minsta intervall runt mest sannolika antal med P >= τ
    tackning_steg=0.05,       # R7: sänk τ i steg om 0,05 tills raderna ryms
    tackning_min=0.30,
    max_rader=20000,          # R7: tak
)
FARGER = ["blå", "gul", "röd", "grön", "rosa", "lila"]


def _poibin(ps):
    d = np.zeros(len(ps) + 1); d[0] = 1.0
    for p in ps:
        d[1:] = d[1:] * (1 - p) + d[:-1] * p
        d[0] *= (1 - p)
    return d


def _intervall(ps, tau):
    """Minsta intervall [lo, hi] som innehåller det mest sannolika antalet träffar och har P >= tau."""
    d = _poibin(ps)
    lo = hi = int(np.argmax(d))
    while d[lo:hi + 1].sum() < tau - 1e-12:
        left = d[lo - 1] if lo > 0 else -1
        right = d[hi + 1] if hi < len(ps) else -1
        if right >= left:
            hi += 1
        else:
            lo -= 1
    return lo, hi


def _dela_i_grupper(items, k, smin, smax):
    """items sorterade efter p. Dela i k sammanhängande chunks (likvärdiga tecken) med storlek smin..smax."""
    n = len(items)
    if n < smin:
        return []
    k = max(1, min(k, n // smin))
    while k * smax < n:  # för många tecken: ta bort de minst sannolika i mittengruppen? nej, öka k
        k += 1
    base, extra = divmod(n, k)
    sizes = [base + (1 if i < extra else 0) for i in range(k)]
    out, i = [], 0
    for s in sizes:
        out.append(items[i:i + s]); i += s
    return out


def generera(odds, streck, param=None):
    """Bygger en lapp enligt reglerna R1–R7 i docs/METHOD.md. Returnerar lapp-dict + rader + motivering."""
    P_ = dict(PARAM, **(param or {}))
    p = sannolikheter(odds)
    s = norm_streck(streck)
    vq = p / s
    fav = p.argmax(1)
    why = []

    # R2 spikar
    spik = [m for m in np.argsort(-p[np.arange(NM), fav]) if p[m, fav[m]] >= P_["spik_p_min"]][:P_["spik_max"]]
    if len(spik) < P_["spik_antal"]:
        kand = [m for m in range(NM) if m not in spik and p[m, fav[m]] >= P_["spik_fyll_p_min"]]
        kand.sort(key=lambda m: -vq[m, fav[m]])
        spik += kand[:P_["spik_antal"] - len(spik)]
    why.append("spikar: " + ", ".join(f"{m+1}{SIGNS[fav[m]]} (p={p[m,fav[m]]:.2f}, vq={vq[m,fav[m]]:.2f})" for m in spik))

    # R1/R3 ram: helgardera övriga, högst en halvgardering där ett tecken är klart överstreckat
    ram = ["1X2"] * NM
    for m in spik:
        ram[m] = SIGNS[fav[m]]
    gard = [m for m in range(NM) if m not in spik]
    halv = sorted(gard, key=lambda m: vq[m].min())
    halv = [m for m in halv if vq[m].min() < P_["halv_vq_max"]][:P_["halv_max"]]
    for m in halv:
        j = int(vq[m].argmin())
        ram[m] = "".join(SIGNS[i] for i in range(3) if i != j)
        why.append(f"halvgardering match {m+1}: stryker {SIGNS[j]} (vq={vq[m,j]:.2f})")

    # R4 färgkandidater: oddsfavoriten i varje garderad match (om den spelas) + understreckade underdogs
    favs = [(m, SIGNS[fav[m]]) for m in gard if SIGNS[fav[m]] in ram[m]]
    favs.sort(key=lambda x: -p[x[0], SIGNS.index(x[1])])
    und = [(m, SIGNS[j]) for m in gard for j in (0, 2)
           if j != fav[m] and SIGNS[j] in ram[m] and vq[m, j] >= P_["underdog_vq_min"]]
    und.sort(key=lambda x: -vq[x[0], SIGNS.index(x[1])])
    und = und[:P_["underdog_max"]]
    if len(und) < P_["grupp_storlek"][0]:
        und = []

    # R5 grupper av likvärdiga tecken (sammanhängande i p-ordning)
    smin, smax = P_["grupp_storlek"]
    chunks = _dela_i_grupper(favs, P_["favorit_grupper"], smin, smax)
    if und:
        und.sort(key=lambda x: -p[x[0], SIGNS.index(x[1])])
        chunks.append(und)
    grupper = {FARGER[i]: [(m + 1, t) for m, t in b] for i, b in enumerate(chunks[:len(FARGER)])}

    # R6/R7 villkor: intervall runt mest sannolika antal träffar; sänk täckningen tills <= max_rader
    rader = ram_rader(ram)
    tau = P_["tackning_start"]
    while True:
        villkor = []
        for g, ms in grupper.items():
            ps = [p[m - 1, SIGNS.index(t)] for m, t in ms]
            lo, hi = _intervall(ps, tau)
            villkor.append(dict(typ="färg", grupp=g, min=lo if lo > 0 else None,
                                max=hi if hi < len(ms) else None))
        lapp = dict(ram=ram, grupper=grupper, villkor=villkor)
        mask = behallna_mask(lapp, rader)
        if mask.sum() <= P_["max_rader"] or tau <= P_["tackning_min"] + 1e-9:
            break
        tau -= P_["tackning_steg"]
    why.append(f"täckning per grupp τ={tau:.2f}, {int(mask.sum())} av {len(rader)} rader")
    lapp["rader"] = rader[mask]
    lapp["motivering"] = why
    return lapp


# ============================================================ kommandorad
if __name__ == "__main__":
    import json
    print(json.dumps(PARAM, ensure_ascii=False, indent=1))
