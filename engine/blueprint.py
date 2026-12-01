#!/usr/bin/env python3
"""Blueprint reduction: builds a Stryktipset/Europatipset ticket from odds and public picks (streck)
following the blueprint rules (docs/METHOD.md, rules.PARAM) and reduces it to a given stake.
Used by the Claude Code skill .claude/skills/stryktips-blueprint.

    python engine/blueprint.py new                          -> creates tickets/<today>_<id>/ and prints the path
    python engine/blueprint.py check <dir>                  -> validates lapp.csv (exit 2 if anything is flagged)
    python engine/blueprint.py build <dir> --stake 250 [--people 3] [--profile mal_underdog|standard|hybrid]
                              [--target KR|ensam] [--pot-source TEXT] [--lock 13:1 --lock 5:X]
                              [--tolerance 10] [--pot KR --turnover KR] [--simulate] [--command "..."]
    python engine/blueprint.py result <id|senaste> --outcome 1X21X1... [--payout 13=..,12=..,11=..,10=..]
    python engine/blueprint.py summary

The original Swedish subcommands and flags (ny, kontroll, lagg, resultat, sammanstallning, --insats, ...)
still work. Ticket output is in Swedish because it is typed into the Swedish site reducering.se.
Data lives in $STRYKTIPS_HOME (default: the repository root): tickets/, plus the logs in tickets/*.csv.
"""
from __future__ import annotations

import argparse
import os
import csv
import json
import math
import re
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np

import rules as bm
from rules import PARAM, SIGNS, _dela_i_grupper, _poibin, behallna_mask, betygsatt, las_radfil, ram_rader
from stryk import NM, Model, rows_to_idx, share_payout_factor, write_rows

CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("STRYKTIPS_HOME", CODE.parent))
LAPPAR = ROOT / "tickets"
FRAMTEST = LAPPAR / "forward_test.csv"     # played tickets with the forward-test profile
OVRIGA = LAPPAR / "other_tickets.csv"       # played tickets with another profile
SIMULERADE = LAPPAR / "simulated.csv"       # tickets that are built and scored but not played
FRAMTEST_PROFIL = "mål+underdog"

FARGER4 = ["blå", "gul", "röd", "grön"]          # samma ordning som i reducering.se
BOKSTAV = {"blå": "B", "gul": "Y", "röd": "R", "grön": "G"}
FARGNAMN = {"blå": "Blå", "gul": "Gul", "röd": "Röd", "grön": "Grön"}
R_MIN, R_MED, R_MAX = 0.85, 0.92, 0.95           # reduceringsgrad för ramstorlek (typical 0,92)
MAX_REDUCERING = 0.98
MAX_FORSOK = 3
LUTNING = 0.8                                    # utdelning ~ Πstreck^-0,8 (docs/METHOD.md, payout regression)
SPIKORDNING = "varde"     # beslut 2026-11-25 (docs/METHOD.md): spikar för ramstorlek väljs i värdeordning
VQ_NIVAER = (1.0, 0.90)   # nivå 1: vq ≥ 1,0; nivå 2: 0,90 ≤ vq < 1,0; nivå 3: övriga (och halvgarderingar)
SPIKNAMN = {"varde": "värdeordning", "sannolikhet": "sannolikhetsordning (före 2026-11-25)"}
CSV_KOL = ["matchnr", "hemmalag", "bortalag", "datum_tid", "odds_1", "odds_x", "odds_2",
           "streck_1", "streck_x", "streck_2", "ram_egen", "spelform"]


# ============================================================ format
def kr(x):
    return f"{int(round(x)):,}".replace(",", " ")


def dec(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def pct(x):
    """Andel -> procent med ungefär två värdesiffror."""
    v = 100 * x
    d = 2 if v < 1 else 1 if v < 10 else 0
    return f"{v:.{d}f}".replace(".", ",") + " %"


def tal(x):
    if x >= 100:
        return kr(x)
    return dec(x, 1)


# ============================================================ lapp.csv
def las_lapp(mapp):
    rows = list(csv.DictReader(open(Path(mapp) / "lapp.csv", encoding="utf-8")))
    n = len(rows)
    odds = np.array([[float(r[k]) if r[k] else np.nan for k in ("odds_1", "odds_x", "odds_2")] for r in rows])
    streck = np.array([[float(r[k]) if r[k] else np.nan for k in ("streck_1", "streck_x", "streck_2")] for r in rows])
    egen = [(r.get("ram_egen") or "").strip().upper() for r in rows]
    spelform = next((r.get("spelform") for r in rows if r.get("spelform")), "") or ""
    return dict(n=n, rows=rows, odds=odds, streck=streck,
                ram_egen=egen if any(egen) else None, spelform=spelform,
                lag=[f'{r["hemmalag"]} – {r["bortalag"]}' for r in rows])


def kontroll(mapp):
    L = las_lapp(mapp)
    fl = []
    topp = "topp" in L["spelform"].lower()
    vantat = 8 if topp else 13
    if L["n"] != vantat:
        fl.append(f"{L['n']} matcher, väntat {vantat} ({L['spelform'] or 'spelform okänd'})")
    for i, r in enumerate(L["rows"]):
        m = i + 1
        if str(m) != r["matchnr"].strip():
            fl.append(f"rad {m}: matchnr {r['matchnr']}")
        if np.isnan(L["odds"][i]).any() or np.isnan(L["streck"][i]).any():
            fl.append(f"match {m}: värde saknas")
            continue
        ss = L["streck"][i].sum()
        if abs(ss - 100) > 1:
            fl.append(f"match {m}: streck summerar till {ss:g}")
        ab = (1 / L["odds"][i]).sum()
        if not 1.00 <= ab <= 1.15:
            fl.append(f"match {m}: Σ1/odds = {ab:.3f} (utanför 1,00–1,15)")
    if L["ram_egen"] is not None:
        for i, e in enumerate(L["ram_egen"]):
            if not e or any(c not in SIGNS for c in e) or len(set(e)) != len(e):
                fl.append(f"match {i+1}: ram_egen '{e}' ogiltig eller saknas (ram_egen måste finnas för alla matcher)")
    # tabell
    print(f"| # | Match | Tid | Odds 1/X/2 | Streck 1/X/2 | Σstreck | Σ1/odds | ram_egen |")
    print("|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(L["rows"]):
        o, s = L["odds"][i], L["streck"][i]
        ab = (1 / o).sum() if not np.isnan(o).any() else float("nan")
        print(f"| {i+1} | {L['lag'][i]} | {r['datum_tid']} | {' / '.join(f'{x:g}' for x in o)} | "
              f"{' / '.join(f'{x:g}' for x in s)} | {s.sum():g} | {ab:.3f} | {r.get('ram_egen') or ''} |")
    print()
    if fl:
        print("FLAGGOR:")
        for f in fl:
            print(" -", f)
        return 2
    print("Validering: ok (streck 100 ±1, Σ1/odds 1,00–1,15, "
          f"{L['n']} matcher{', ram_egen läst' if L['ram_egen'] else ', ingen ram_egen'}).")
    return 0


# ============================================================ 2a ram
def _storlek(ram):
    return math.prod(len(r) for r in ram)


def _ramstr(ram):
    return ["".join(SIGNS[j] for j in sorted(r)) for r in ram]


def blueprint_ram(p, s, las):
    """R2/R3 ur docs/METHOD.md med samma parametrar som rules.generera; låsta tecken stryks aldrig."""
    vq = p / s
    fav = p.argmax(1)
    ram = [set(range(3)) for _ in range(NM)]
    why = {}

    def ok(m):
        return m not in las or las[m] == fav[m]

    spik = [m for m in np.argsort(-p[np.arange(NM), fav])
            if p[m, fav[m]] >= PARAM["spik_p_min"] and ok(m)][:PARAM["spik_max"]]
    for m in spik:
        why[m] = "R2: oddsfavorit, p ≥ 0,65"
    if len(spik) < PARAM["spik_antal"]:
        kand = [m for m in range(NM) if m not in spik and p[m, fav[m]] >= PARAM["spik_fyll_p_min"] and ok(m)]
        kand.sort(key=lambda m: -vq[m, fav[m]])
        for m in kand[:PARAM["spik_antal"] - len(spik)]:
            spik.append(m)
            why[m] = "R2: fyllnad till 2 spikar, högst vq bland favoriter med p ≥ 0,45"
    for m in spik:
        ram[m] = {int(fav[m])}
    gard = [m for m in range(NM) if m not in spik]

    def strykbar(m):
        js = [j for j in range(3) if las.get(m) != j]
        return min(js, key=lambda j: vq[m, j])

    halv = sorted(gard, key=lambda m: vq[m, strykbar(m)])
    halv = [m for m in halv if vq[m, strykbar(m)] < PARAM["halv_vq_max"]][:PARAM["halv_max"]]
    for m in halv:
        j = strykbar(m)
        ram[m] = set(range(3)) - {j}
        why[m] = f"R3: stryker mest överstreckade tecknet (vq < 0,80)"
    return ram, why


def _spikniva(v, ordning):
    if ordning != "varde":
        return 0
    return 0 if v >= VQ_NIVAER[0] else (1 if v >= VQ_NIVAER[1] else 2)


def _krymp_kandidater(ram, p, vq, las, ordning="sannolikhet"):
    """Spik bara på oddsfavoriten. Med ordning 'varde' sorteras kandidaterna först på nivå efter favoritens vq
    (≥ 1,0, sedan 0,90–1,0, sist övriga och halvgarderingar), sedan på minst sannolikhetsförlust per bortskuren rad."""
    fav = p.argmax(1)
    out = []
    for m in range(NM):
        if len(ram[m]) > 1 and fav[m] in ram[m] and las.get(m, fav[m]) == fav[m]:
            beh = p[m, fav[m]] / sum(p[m, j] for j in ram[m])
            out.append(dict(typ="spik", m=m, ny={int(fav[m])}, faktor=1 / len(ram[m]),
                            score=-math.log(beh) / math.log(len(ram[m])),
                            niva=_spikniva(vq[m, fav[m]], ordning), ordning=ordning))
        if len(ram[m]) == 3:
            js = [j for j in range(3) if las.get(m) != j]
            j = min(js, key=lambda j: vq[m, j])
            out.append(dict(typ="halv", m=m, ny=set(range(3)) - {j}, faktor=2 / 3, j=j,
                            score=-math.log(1 - p[m, j]) / math.log(1.5),
                            niva=2 if ordning == "varde" else 0, ordning=ordning))
    return out


def _vax_kandidater(ram, p):
    out = []
    for m in range(NM):
        if len(ram[m]) < 3:
            pin = sum(p[m, j] for j in ram[m])
            out.append(dict(typ="hel", m=m, ny=set(range(3)), faktor=3 / len(ram[m]),
                            score=-math.log(pin) / math.log(3 / len(ram[m]))))
    return out


def _steg_text(c, p, s, vq):
    m = c["m"]
    if c["typ"] == "spik":
        j = next(iter(c["ny"]))
        if c.get("ordning") == "varde":
            niv = ["vq ≥ 1,0", "vq 0,90–1,0", "vq < 0,90, sista hand"][c["niva"]]
            return (f"storlek: spikar {m+1}:{SIGNS[j]} (värdeordning nivå {c['niva'] + 1}: {niv}; "
                    f"p {dec(p[m,j])}, vq {dec(vq[m,j])})")
        return f"storlek: spikar {m+1}:{SIGNS[j]} (minst sannolikhetsförlust per bortskuren rad, p {dec(p[m,j])})"
    if c["typ"] == "halv":
        return f"storlek: halvgarderar {m+1}, stryker {SIGNS[c['j']]} (vq {dec(vq[m,c['j']])})"
    return f"storlek: helgarderar {m+1} igen"


def ett_steg(ram, riktning, p, s, las, lo=None, hi=None, ordning="sannolikhet"):
    """Ändrar ramen ett steg. riktning 'krymp' eller 'vax'. Föredrar steg som hamnar i [lo, hi]."""
    vq = p / s
    n = _storlek(ram)
    kand = _krymp_kandidater(ram, p, vq, las, ordning) if riktning == "krymp" else _vax_kandidater(ram, p)
    if not kand:
        return None
    if riktning == "krymp":
        bra = [c for c in kand if lo is None or n * c["faktor"] >= lo]
        c = min(bra or kand, key=lambda c: (c["niva"], c["score"]))
    else:
        bra = [c for c in kand if hi is None or n * c["faktor"] <= hi]
        c = max(bra or kand, key=lambda c: c["score"])
    ram = [set(r) for r in ram]
    ram[c["m"]] = set(c["ny"])
    return ram, c, _steg_text(c, p, s, vq)


def anpassa_ram(ram, insats, p, s, las, ordning="sannolikhet"):
    lo, hi = insats / (1 - R_MIN), insats / (1 - R_MAX)
    steg = []
    for _ in range(40):
        n = _storlek(ram)
        if lo <= n <= hi:
            break
        r = ett_steg(ram, "krymp" if n > hi else "vax", p, s, las, lo, hi, ordning)
        if r is None:
            break
        ram, c, txt = r
        steg.append((c, txt))
    return ram, steg


def motivering(ram, p, s, why, steg, las, egen):
    vq = p / s
    fav = p.argmax(1)
    stegtxt = {c["m"]: txt for c, txt in steg}
    rader = []
    for m in range(NM):
        k = len(ram[m])
        typ = {1: "spik", 2: "halv", 3: "hel"}[k]
        if k == 1:
            j = next(iter(ram[m]))
            t = f"p {dec(p[m,j])}, streck {s[m,j]*100:.0f} %, vq {dec(vq[m,j])}"
            if j != fav[m]:
                t += ", ej oddsfavorit"
        elif k == 2:
            j = ({0, 1, 2} - ram[m]).pop()
            t = f"stryker {SIGNS[j]}: vq {dec(vq[m,j])} (p {dec(p[m,j])}, streck {s[m,j]*100:.0f} %)"
        else:
            t = ""
        kalla = "egen ram" if egen else (stegtxt.get(m) or why.get(m, ""))
        if kalla and k < 3:
            t += f"; {kalla}"
        elif kalla and k == 3 and m in stegtxt:
            t = kalla
        if m in las:
            t = (t + "; " if t else "") + f"låst {SIGNS[las[m]]}"
        rader.append(dict(m=m, ram=_ramstr(ram)[m], typ=typ, motivering=t))
    return rader


# ============================================================ 2b reducering
def farggrupper(ram, p, s, las):
    """R4/R5, högst 4 grupper. Favoriter (ej X) i garderade matcher, 2–4 likvärdiga per grupp,
    understreckade underdogs (1/2, vq ≥ 1,20) i en egen grupp. Låsta tecken färgas inte."""
    vq = p / s
    fav = p.argmax(1)
    gard = [m for m in range(NM) if len(ram[m]) > 1]
    favs = [(m, SIGNS[fav[m]]) for m in gard if fav[m] in ram[m] and fav[m] != 1 and las.get(m) != fav[m]]
    favs.sort(key=lambda x: -p[x[0], SIGNS.index(x[1])])
    und = [(m, SIGNS[j]) for m in gard for j in (0, 2)
           if j != fav[m] and j in ram[m] and vq[m, j] >= PARAM["underdog_vq_min"] and las.get(m) != j]
    und.sort(key=lambda x: -vq[x[0], SIGNS.index(x[1])])
    und = und[:PARAM["underdog_max"]]
    if len(und) < PARAM["grupp_storlek"][0]:
        und = []
    smin, smax = PARAM["grupp_storlek"]
    chunks = _dela_i_grupper(favs, PARAM["favorit_grupper"], smin, smax)
    if und:
        und.sort(key=lambda x: -p[x[0], SIGNS.index(x[1])])
        chunks.append(und)
    chunks = chunks[:len(FARGER4)]
    return {FARGER4[i]: [(m + 1, t) for m, t in b] for i, b in enumerate(chunks)}


UND_VQ_VARIANT = 1.10   # mål+underdog (vald inför framtest 2026-11-08, se docs/METHOD.md)

# profilnamn -> (målfunktion, gruppering, visningsnamn)
PROFILER = {"mal_underdog": ("pmal", "mal_underdog", "mål+underdog"),
            "standard": ("pmal", "standard", "standard med mål"),
            "hybrid": ("hybrid", "standard", "hybrid")}
PAPPER = {"mal_underdog": "standard", "standard": "mal_underdog", "hybrid": "standard"}


def farggrupper_mal_underdog(ram, p, s, las):
    """Profilen mål+underdog (bara i målläge): favoritgrupper som R4/R5 plus högst 2 grupper av understreckade
    underdogs (1/2, vq > 1,10, 2–4 tecken med liknande p). Högst 4 grupper. Sökningen väljer intervall
    fritt för underdoggrupperna (inte bara runt mest sannolika antal).
    -> (grupper, mängd av underdoggrupper)"""
    vq = p / s
    fav = p.argmax(1)
    gard = [m for m in range(NM) if len(ram[m]) > 1]
    favs = [(m, SIGNS[fav[m]]) for m in gard if fav[m] in ram[m] and fav[m] != 1 and las.get(m) != fav[m]]
    favs.sort(key=lambda x: -p[x[0], SIGNS.index(x[1])])
    und = [(m, SIGNS[j]) for m in gard for j in (0, 2)
           if j != fav[m] and j in ram[m] and vq[m, j] > UND_VQ_VARIANT and las.get(m) != j]
    und.sort(key=lambda x: -p[x[0], SIGNS.index(x[1])])
    und = und[:8]
    smin, smax = PARAM["grupp_storlek"]
    uchunks = _dela_i_grupper(und, math.ceil(len(und) / smax), smin, smax)[:2] if len(und) >= smin else []
    nf = len(FARGER4) - len(uchunks)
    fchunks = _dela_i_grupper(favs[:smax * nf], min(PARAM["favorit_grupper"], nf), smin, smax)[:nf]
    chunks = fchunks + uchunks
    grupper = {FARGER4[i]: [(m + 1, t) for m, t in b] for i, b in enumerate(chunks)}
    fria = {FARGER4[len(fchunks) + i] for i in range(len(uchunks))}
    return grupper, fria


REG_A, REG_B = 1.45, -0.80   # docs/METHOD.md, payout regression: ln(utd 13) = 1,45 − 0,80·ln(Πstreck), 5 omgångar, sd 0,46
KVOT_K = 1.38                # utdelning / (1,38 × oddsprodukt) ≈ förväntad avkastning per krona


def folkodds(rader, s):
    return np.exp(-np.log(s[np.arange(NM), rader]).sum(1))


def utd13_modell(rader, medv):
    lam = medv.lam[13].ravel()[rows_to_idx(rader)]
    return medv.pots[13] * share_payout_factor(lam, medv.pots[13], medv.minpay)


def skattad_utd(rader, s, medv):
    """-> (13-rättsutdelning per rad, källa)."""
    if medv is not None:
        return utd13_modell(rader, medv), "medvinnarmodellen (pott och omsättning)"
    return (np.exp(REG_A) * folkodds(rader, s) ** (-REG_B),
            "regressionen i docs/METHOD.md (payout regression), ln utd = 1,45 − 0,80·ln Πstreck (5 omgångar, osäkerhet ungefär faktor 1,6)")


def bygg_mal(arg, pott, oms):
    if arg is None:
        return None
    if arg.strip().lower() == "ensam":
        if oms is None:
            raise SystemExit("mål ensam kräver omsättning (antal sålda rader). Ange omsättning <kr>.")
        return dict(typ="ensam", varde=float(oms),
                    text=f"ensam, folkodds (1/Πstreck) > omsättningen {kr(oms)} rader (förväntat antal medvinnare < 1)")
    v = float(arg.replace(" ", "").replace(",", ".").lower().removesuffix("kr"))
    if pott is not None:
        return dict(typ="kr", varde=v, text=f"skattad 13-rättsutdelning ≥ {kr(v)} kr (medvinnarmodellen)")
    return dict(typ="folkodds", varde=v,
                text=f"folkodds (1/Πstreck) ≥ {kr(v)}. Pott och omsättning saknas, så folkodds är måttet för målet")


def standardmal(rader, s, medv):
    """Standardmål: medianen av folkodds över ramens rader, med motsvarande kr om medvinnarmodellen finns."""
    f = folkodds(rader, s)
    x = float(np.median(f))
    text = f"folkodds (1/Πstreck) ≥ {kr(x)} (standardmål: medianen av folkodds över ramens rader)"
    if medv is not None:
        i = int(np.argmin(np.abs(np.log(f) - np.log(x))))
        u = float(utd13_modell(rader[i:i + 1], medv)[0])
        text += f", motsvarar ungefär {kr(u)} kr i 13-rättsutdelning (medvinnarmodellen)"
    else:
        text += ". Pott och omsättning saknas, så ingen motsvarighet i kronor"
    return dict(typ="folkodds", varde=x, text=text, standard=True)


def mal_mask(mal, rader, s, medv):
    if mal["typ"] == "kr":
        return utd13_modell(rader, medv) >= mal["varde"]
    f = folkodds(rader, s)
    return f > mal["varde"] if mal["typ"] == "ensam" else f >= mal["varde"]


def vikter(profil, rader, p, s, medv=None, mal=None):
    idx = np.arange(NM)
    lp = np.log(p[idx, rader]).sum(1)
    if profil == "pmal":
        w = np.exp(lp)
        if mal is not None:
            w = w * mal_mask(mal, rader, s, medv)   # rader under målet räknas som noll
        return w
    if medv is not None:
        return medv.EV.ravel()[rows_to_idx(rader)]
    ls = np.log(s[idx, rader]).sum(1)
    return np.exp(lp - LUTNING * ls)


def sok_villkor(ram, grupper, p, w, rader, lo_kr, hi_kr, insats, fria=()):
    """Sökning över alla kombinationer av intervall "minst a max b" (inkl. oanvänt) per färggrupp.

    Histogram en gång per ram: varje rad -> vektorn (antal träffar per grupp); per cell antal rader och
    summa av målfunktionen w. Varje kombination utvärderas som summor över cellerna.
    Tillåtna intervall: de som innehåller gruppens mest sannolika antal träffar (R6); grupper i `fria`
    (underdoggrupperna i mål+underdog) får alla intervall.
    Val: bäst målfunktion inom [lo_kr, hi_kr]; lika -> närmast insatsen, sedan färre rader.
    -> dict(villkor | None, rader, mal, n_komb, under, over)"""
    G = list(grupper)
    idx = np.arange(NM)
    info, opts, cols = {}, [], []
    for g in G:
        ms = grupper[g]
        member = np.zeros((NM, 3), bool)
        for m, tkn in ms:
            member[m - 1, SIGNS.index(tkn)] = True
        cols.append(member[idx, rader].sum(1))
        n = len(ms)
        mode = int(np.argmax(_poibin([p[m - 1, SIGNS.index(tkn)] for m, tkn in ms])))
        info[g] = dict(n=n, mode=mode)
        opts.append([(a, b) for a in range(n + 1) for b in range(a, n + 1)
                     if g in fria or a <= mode <= b])
    if G:
        C = np.stack(cols, 1)
        celler, inv = np.unique(C, axis=0, return_inverse=True)
        inv = inv.ravel()
    else:
        celler, inv = np.zeros((1, 0), int), np.zeros(len(rader), int)
    R = np.bincount(inv, minlength=len(celler)).astype(np.int64)
    O = np.bincount(inv, weights=w, minlength=len(celler))
    A = np.ones((1, len(celler)), bool)
    for gi, g in enumerate(G):
        M = np.array([(celler[:, gi] >= a) & (celler[:, gi] <= b) for a, b in opts[gi]])
        A = (A[:, None, :] & M[None, :, :]).reshape(-1, len(celler))
    rad = A @ R
    mal = A.astype(float) @ O
    shape = [len(o) for o in opts]

    def villkor_for(i):
        val = np.unravel_index(i, shape) if G else ()
        out = []
        for gi, g in enumerate(G):
            a, b = opts[gi][val[gi]]
            if (a, b) != (0, info[g]["n"]):
                out.append(dict(typ="färg", grupp=g, min=a if a > 0 else None,
                                max=b if b < info[g]["n"] else None))
        return out

    inom = np.flatnonzero((rad >= lo_kr) & (rad <= hi_kr))
    res = dict(n_komb=int(len(rad)), villkor=None)
    if len(inom):
        order = np.lexsort((rad[inom], np.abs(rad[inom] - insats), -mal[inom]))
        i = int(inom[order[0]])
        res.update(villkor=villkor_for(i), rader=int(rad[i]), mal=float(mal[i]))
        return res
    under = np.flatnonzero(rad < lo_kr)
    over = np.flatnonzero(rad > hi_kr)
    if len(under):
        u = under[np.lexsort((-mal[under], -rad[under]))[0]]
        res["under"] = dict(rader=int(rad[u]), mal=float(mal[u]), villkor=villkor_for(int(u)))
    if len(over):
        o = over[np.lexsort((-mal[over], rad[over]))[0]]
        res["over"] = dict(rader=int(rad[o]), mal=float(mal[o]), villkor=villkor_for(int(o)))
    return res


def narmast_text(sok):
    def en(x):
        v = "; ".join(f"{d['grupp']} " + " ".join(([f"minst {d['min']}"] if d['min'] is not None else [])
                                                   + ([f"högst {d['max']}"] if d['max'] is not None else []))
                      for d in x["villkor"]) or "inga villkor"
        return f"{kr(x['rader'])} kr (målfunktion {x['mal']:.4g}; {v})"
    delar = []
    if "under" in sok:
        delar.append("närmast under: " + en(sok["under"]))
    if "over" in sok:
        delar.append("närmast över: " + en(sok["over"]))
    return f"{sok['n_komb']} kombinationer prövade; " + ", ".join(delar)


def medvinnarmodell(p, s, pott, omsattning):
    """pott = hela 13-rättspotten i kr. Saknas den: payout_share × group_shares['13'] × omsättning (config.json)."""
    cfg = json.load(open(CODE / "config.json", encoding="utf-8"))
    if pott is None:
        cfg = dict(cfg, jackpot=0.0, jackpot_mode="extra")
    else:
        cfg = dict(cfg, jackpot=float(pott), jackpot_mode="total")
    return Model(p, s, cfg, float(omsattning), cfg["corr_kappa"])


def lagg_profil(ram, profil, p, s, odds, streck, insats, tol, las, medv, mal=None, variant="standard",
                tillat_under=False):
    """tillat_under (bara papper): finns ingen kombination i fönstret används närmaste under (aldrig över insatsen)."""
    lo_kr, hi_kr = insats * (1 - tol), insats      # aldrig över insatsen
    rader = ram_rader(_ramstr(ram))
    variant = variant if (profil == "pmal" and mal is not None) else "standard"
    if variant == "mal_underdog":
        grupper, fria = farggrupper_mal_underdog(ram, p, s, las)
    else:
        grupper, fria = farggrupper(ram, p, s, las), set()
    w = vikter(profil, rader, p, s, medv, mal)
    sok = sok_villkor(ram, grupper, p, w, rader, lo_kr, hi_kr, insats, fria)
    utanfor = False
    if sok["villkor"] is None:
        if not (tillat_under and "under" in sok):
            return dict(misslyckad=True, profil=profil, variant=variant, sok=sok)
        utanfor = narmast_text(sok)
        sok = dict(sok, villkor=sok["under"]["villkor"], rader=sok["under"]["rader"], mal=sok["under"]["mal"])
    villkor = sok["villkor"]
    anv = {v["grupp"] for v in villkor}
    grupper = {g: ms for g, ms in grupper.items() if g in anv}
    lapp = dict(ram=_ramstr(ram), grupper=grupper, villkor=villkor)
    mask = behallna_mask(lapp, rader)       # validate.cond_mask
    kept = rader[mask]
    if len(kept) != sok["rader"]:
        raise SystemExit(f"KONTROLLFEL: sökningens histogram ger {sok['rader']} rader, cond_mask ger {len(kept)}.")
    b = betygsatt(lapp, odds, streck)       # P(13), P(>=12), P(>=10) via exact_distance_sum
    assert b["rader"] == len(kept)
    idx = np.arange(NM)
    folk = 1 / np.exp(np.log(s[idx, kept]).sum(1))
    res = dict(profil=profil, variant=variant, lapp=lapp, kept=kept, ram_rader=len(rader), betyg=b, folkodds=folk,
               mal=float(w[mask].sum()), sok=dict(n_komb=sok["n_komb"], rader=sok["rader"], mal=sok["mal"]),
               utanfor=utanfor)
    if medv is not None:
        res["utd13"] = utd13_modell(kept, medv)
    # kvot = utdelning / (1,38 × oddsprodukt) per behållen rad
    u, kalla = skattad_utd(kept, s, medv)
    oprod = np.exp(np.log(np.asarray(odds, float)[idx, kept]).sum(1))
    kv = u / (KVOT_K * oprod)
    res["kvot"] = dict(kalla=kalla, lt05=float((kv < 0.5).mean()), b05_1=float(((kv >= 0.5) & (kv < 1)).mean()),
                       b1_2=float(((kv >= 1) & (kv <= 2)).mean()), gt2=float((kv > 2).mean()),
                       over1=float((kv > 1).mean()), median=float(np.median(kv)))
    if mal is not None:
        if profil == "pmal":
            mm = mal_mask(mal, kept, s, medv)
            Pk = np.exp(np.log(p[idx, kept]).sum(1))
            res["malinfo"] = dict(text=mal["text"], n=int(mm.sum()), andel=float(mm.mean()),
                                  P=float(Pk[mm].sum()), anvant=True,
                                  ram_n=int(mal_mask(mal, rader, s, medv).sum()))
        else:
            res["malinfo"] = dict(text=mal["text"], anvant=False)
    return res


def _andelar(kept):
    return np.stack([(kept == j).mean(0) for j in range(3)], 1)


def markdown(res, L, opt, motiv, rubrik=None):
    b = res["betyg"]
    lapp, kept = res["lapp"], res["kept"]
    kost = b["kostnad"]
    pers = opt["personer"]
    ut = []
    if opt.get("simulering"):
        ut.append("**SIMULERING: lappen spelas inte. Rättas i efterhand och loggas i lappar/simulerade.csv.**\n")
    if rubrik:
        ut.append(f"**{rubrik}**\n")
    ut.append(f"Insats {kr(opt['insats'])} kr | Kostnad {kr(kost)} kr | {pers} person{'er' if pers != 1 else ''} | "
              f"{kr(math.ceil(kost / pers))} kr/person | profil {res.get('namn', res['profil'])}")
    ut.append(f"Rader {kr(b['rader'])} av {kr(res['ram_rader'])} (reducering {dec(100 * b['reduceringsgrad'], 1)} %)")
    ut.append(f"P(13) {pct(b['P13'])} | P(≥12) {pct(b['P_minst12'])} | P(≥10) {pct(b['P_minst10'])} | "
              f"träffeffektivitet {dec(b['trafeffektivitet'], 1)}")
    if opt.get("spikordning"):
        ut.append(f"Spikordning för ramstorlek: {SPIKNAMN[opt['spikordning']]}")
    ut.append("")
    ut.append("Grundrad:")
    ut.append("| #  | Match | Ram | Typ | Motivering |")
    ut.append("|----|-------|-----|-----|------------|")
    for r in motiv:
        ut.append(f"| {r['m']+1} | {L['lag'][r['m']]} | {r['ram']} | {r['typ']} | {r['motivering']} |")
    ut.append("")
    ut.append("Reducerad lapp:")
    ut.append("| #  | Match | 1 | X | 2 |")
    ut.append("|----|-------|---|---|---|")
    A = _andelar(kept)
    farg = {}
    for g, ms in lapp["grupper"].items():
        for m, t in ms:
            farg.setdefault((m - 1, SIGNS.index(t)), []).append(BOKSTAV[g])
    las = opt["las"]
    for m in range(NM):
        cell = []
        for j in range(3):
            if SIGNS[j] not in lapp["ram"][m]:
                cell.append("")
                continue
            x = f"{100 * A[m, j]:.0f}"
            tag = "".join(farg.get((m, j), []))
            if las.get(m) == j:
                tag += "L"
            cell.append(f"{x} {tag}".strip())
        ut.append(f"| {m+1} | {L['lag'][m]} | {cell[0]} | {cell[1]} | {cell[2]} |")
    ut.append("")
    ut.append("Färger (samma ordning som i reducering.se; – = lämna fältet tomt):")
    ut.append("| Färg | Tecken | Min | Max |")
    ut.append("|------|--------|-----|-----|")
    vk = {v["grupp"]: v for v in lapp["villkor"]}
    for g in FARGER4:
        if g in lapp["grupper"]:
            v = vk[g]
            tk = ", ".join(f"{m}:{t}" for m, t in sorted(lapp["grupper"][g]))
            ut.append(f"| {FARGNAMN[g]} | {tk} | {v['min'] if v['min'] is not None else '–'} | "
                      f"{v['max'] if v['max'] is not None else '–'} |")
    ut.append("")
    f = res["folkodds"]
    ut.append(f"Folkodds för 13 rätt (1/Πstreck), behållna rader: {tal(f.min())} / {tal(np.median(f))} / {tal(f.max())}")
    if "utd13" in res:
        u = res["utd13"]
        ut.append(f"Skattad 13-rättsutdelning (medvinnarmodellen, pott {kr(opt['pott']) + ' kr' if opt['pott'] is not None else '26 % av omsättningen'}, omsättning "
                  f"{kr(opt['omsattning'])} kr): {kr(u.min())} / {kr(np.median(u))} / {kr(u.max())} kr")
    if opt.get("pottkalla"):
        ut.append(f"Pott och omsättning: {opt['pottkalla']}")
    k = res["kvot"]
    ut.append(f"Utdelning/(1,38 × oddsprodukt), behållna rader: < 0,5: {pct(k['lt05'])} | 0,5–1: {pct(k['b05_1'])} | "
              f"1–2: {pct(k['b1_2'])} | > 2: {pct(k['gt2'])} | över 1: {pct(k['over1'])} "
              f"(utdelning skattad med {k['kalla']})")
    mi = res.get("malinfo")
    if mi and mi["anvant"]:
        ut.append(f"Mål: {mi['text']}. Behållna rader som når målet: {kr(mi['n'])} av {kr(b['rader'])} "
                  f"({pct(mi['andel'])}). P(utfallet finns bland dem) {pct(mi['P'])}. Målet styr bara valet av "
                  f"villkor; alla rader ovan spelas.")
        if mi["ram_n"] == 0:
            ut.append("VARNING: ingen rad i ramen når målet. Målfunktionen är noll överallt, så villkoren har valts "
                      "bara efter radantal. Sänk målet eller ändra ramen.")
    elif mi:
        ut.append(f"Mål: {mi['text']}. Används inte i profil {res.get('namn', res['profil'])}.")
    ut.append("")
    ut.append(f"Kontroll: efter inmatning i reducering.se ska antalet rader vara {kr(b['rader'])} "
              f"och procentsatserna ovan stämma.")
    return "\n".join(ut) + "\n"


def parse_las(lst):
    las = {}
    for x in lst or []:
        mm = re.fullmatch(r"\s*(\d+)\s*:\s*([1xX2])\s*", x)
        if not mm:
            raise SystemExit(f"Ogiltigt lås: {x} (format 13:1)")
        m = int(mm.group(1)) - 1
        if not 0 <= m < NM:
            raise SystemExit(f"Lås utanför 1–13: {x}")
        if m in las:
            raise SystemExit(f"Två lås på match {m+1}")
        las[m] = SIGNS.index(mm.group(2).upper())
    return las


def bygg_lapp(L, p, s, odds, streck, las, insats, tol, medv, malf, variant, namn, mal, ordning):
    """Ram (egen eller blueprint + storleksanpassning i given spikordning) och steg 4-loopen.
    Returnerar dict med res, ram, why, steg, logg, forsok, mal, eller stopp=<text>."""
    egen = L["ram_egen"] is not None
    logg = []
    if egen:
        ram = [{SIGNS.index(c) for c in e} for e in L["ram_egen"]]
        why, steg = {}, []
        for m, j in las.items():
            if j not in ram[m]:
                ram[m].add(j)
                logg.append(f"låst {m+1}:{SIGNS[j]} lades till i ram_egen")
    else:
        ram, why = blueprint_ram(p, s, las)
        logg.append(f"blueprint-ram (R2/R3): {' '.join(_ramstr(ram))}, {kr(_storlek(ram))} rader")
        ram, steg = anpassa_ram(ram, insats, p, s, las, ordning)
        logg.append(f"spikordning för ramstorlek: {SPIKNAMN[ordning]}")
        for _, t in steg:
            logg.append(t)
    lo_kr, hi_kr = insats * (1 - tol), insats
    eget_mal = mal is not None
    res = None
    forsok = 0
    while True:
        n = _storlek(ram)
        orsak = None
        if n <= insats:
            orsak, rikt = f"ramen ({kr(n)} rader) ryms redan oreducerad", "vax"
        elif 1 - insats / n > MAX_REDUCERING:
            orsak, rikt = f"ramen ({kr(n)} rader) kräver mer än 98 % reducering", "krymp"
        else:
            if not eget_mal:
                mal = standardmal(ram_rader(_ramstr(ram)), s, medv)
            res = lagg_profil(ram, malf, p, s, odds, streck, insats, tol, las, medv, mal, variant)
            res["namn"] = namn
            if res.get("misslyckad"):
                orsak = (f"ingen kombination av villkor landar inom {kr(lo_kr)}–{kr(hi_kr)} kr med ramen {kr(n)} rader; "
                         + narmast_text(res["sok"]))
                rikt = "krymp" if n > insats / (1 - R_MED) else "vax"
                res = None
        if res is not None:
            break
        logg.append(f"försök {forsok + 1}: {orsak}")
        if egen:
            return dict(stopp="STOPP: " + orsak + ". ram_egen ändras inte automatiskt; ändra ramen eller insatsen.\n"
                        + "\n".join(logg))
        if forsok >= MAX_FORSOK:
            return dict(stopp="STOPP efter 3 ramändringar: " + orsak + ".\n" + "\n".join(logg))
        r = ett_steg(ram, rikt, p, s, las, ordning=ordning)
        if r is None:
            return dict(stopp="STOPP: ramen kan inte ändras fler steg. " + orsak + "\n" + "\n".join(logg))
        ram, c, t = r
        steg.append((c, t))
        logg.append("ramändring: " + t)
        forsok += 1
    return dict(res=res, ram=ram, why=why, steg=steg, logg=logg, forsok=forsok, mal=mal)


def cmd_lagg(a):
    mapp = Path(a.mapp)
    L = las_lapp(mapp)
    if L["n"] != NM:
        raise SystemExit(f"{L['n']} matcher: blueprinten gäller bara 13-matchers kuponger (docs/METHOD.md, Spelform).")
    if kontroll_tyst(mapp):
        raise SystemExit("lapp.csv har valideringsflaggor; kör kontroll först.")
    for gammal in list(mapp.glob("papper_*")) + [mapp / "reducering.md", mapp / "rader.txt", mapp / "meta.json"]:
        gammal.unlink(missing_ok=True)
    odds, streck = L["odds"], L["streck"]
    p = bm.sannolikheter(odds)
    s = bm.norm_streck(streck)
    las = parse_las(a.las)
    if a.pott is not None and a.omsattning is None:
        raise SystemExit("Pott kräver omsättning.")
    mal = bygg_mal(a.mal, a.pott if a.pott is not None else a.omsattning, a.omsattning) if a.mal else None
    if a.omsattning is None:
        pottkalla = ("saknas (" + (a.pott_kalla or "inte angivna") + "). Utdelning skattas med regressionen "
                     "i docs/METHOD.md (payout regression) och målet mäts i folkodds.")
    else:
        pottkalla = (f"omsättning {kr(a.omsattning)} kr, " + (f"pott {kr(a.pott)} kr" if a.pott is not None else
                     "pott = 26 % av omsättningen (config.json)") + f" ({a.pott_kalla or 'angivet'}). Medvinnarmodellen.")
    tol = a.tolerans / 100
    malf, variant, namn = PROFILER[a.profil]
    opt = dict(insats=a.insats, personer=a.personer, profil=namn, las=las, tolerans=a.tolerans,
               pott=a.pott, omsattning=a.omsattning, mal=mal, pottkalla=pottkalla, simulering=a.simulering)
    egen = L["ram_egen"] is not None
    medv = medvinnarmodell(p, s, a.pott, a.omsattning) if a.omsattning is not None else None
    lo_kr, hi_kr = a.insats * (1 - tol), a.insats
    bygg = bygg_lapp(L, p, s, odds, streck, las, a.insats, tol, medv, malf, variant, namn,
                     None if a.mal is None else mal, SPIKORDNING)
    if bygg.get("stopp"):
        raise SystemExit(bygg["stopp"])
    res, ram, why, steg, logg, forsok, mal = (bygg[k] for k in ("res", "ram", "why", "steg", "logg", "forsok", "mal"))
    opt["spikordning"] = None if egen else SPIKORDNING

    # steg 5: oberoende omräkning med validate.cond_mask mot filen
    write_rows(mapp / "rader.txt", res["kept"], f"Blueprint-reducering {mapp.name}, profil {namn}, "
               f"{len(res['kept'])} rader")
    fil = las_radfil(mapp / "rader.txt")
    rader = ram_rader(res["lapp"]["ram"])
    om = rader[behallna_mask(res["lapp"], rader)]
    if len(fil) != len(om) or set(rows_to_idx(fil)) != set(rows_to_idx(om)):
        raise SystemExit(f"KONTROLLFEL: rader.txt ({len(fil)}) ≠ omräkning från ram och villkor ({len(om)}).")
    logg.append(f"kontroll: {len(fil)} rader i rader.txt = omräkning med validate.cond_mask")

    motiv = motivering(ram, p, s, why, steg, las, egen)
    md = markdown(res, L, opt, motiv)
    (mapp / "reducering.md").write_text(md, encoding="utf-8")

    andra = PAPPER[a.profil]
    pmalf, pvariant, pnamn = PROFILER[andra]
    pap = lagg_profil(ram, pmalf, p, s, odds, streck, a.insats, tol, las, medv, mal, pvariant, tillat_under=True)
    pap["namn"] = pnamn
    if pap.get("misslyckad"):
        pap_fel = narmast_text(pap["sok"])
        pap = None
    if pap is not None:
        rub = f"Papper: profil {pnamn}, spelas inte. Samma ram och samma mål."
        if pap["utanfor"]:
            rub += (f" Ingen kombination inom {kr(lo_kr)}–{kr(hi_kr)} kr, så närmaste under används "
                    f"({pap['utanfor']}).")
        pmd = markdown(pap, L, opt, motiv, rubrik=rub)
        write_rows(mapp / f"papper_{andra}_rader.txt", pap["kept"], f"Papper {andra} {mapp.name}")
    else:
        pmd = f"**Papper: profil {pnamn}**\n\nIngen lapp inom {kr(lo_kr)}–{kr(hi_kr)} kr på samma ram. {pap_fel}\n"
    (mapp / f"papper_{andra}.md").write_text(pmd, encoding="utf-8")

    # Papper 2 (beslut 2026-11-25): samma profil på ramen med den gamla spikordningen (sannolikhet)
    gres, gram = None, None
    if not egen and SPIKORDNING != "sannolikhet":
        g = bygg_lapp(L, p, s, odds, streck, las, a.insats, tol, medv, malf, variant, namn,
                      None if a.mal is None else bygg_mal(a.mal, a.pott if a.pott is not None else a.omsattning,
                                                          a.omsattning), "sannolikhet")
        if g.get("stopp"):
            gmd = f"**Papper: {namn} med gammal spikordning (sannolikhet)**\n\nIngen lapp: {g['stopp']}\n"
        else:
            gres, gram = g["res"], g["ram"]
            gres["namn"] = namn + ", gammal ram"
            gopt = dict(opt, spikordning="sannolikhet")
            gmotiv = motivering(gram, p, s, g["why"], g["steg"], las, False)
            lika = _ramstr(gram) == _ramstr(ram)
            gmd = markdown(gres, L, gopt, gmotiv, rubrik=f"Papper: profil {namn} med gammal spikordning "
                           f"(sannolikhet), spelas inte. {'Samma ram som spelad lapp.' if lika else 'Annan ram än spelad lapp.'}")
            write_rows(mapp / "papper_gammal_ram_rader.txt", gres["kept"], f"Papper gammal ram {mapp.name}")
        (mapp / "papper_gammal_ram.md").write_text(gmd, encoding="utf-8")

    def sammandrag(r):
        if r is None:
            return None
        b = r["betyg"]
        return dict(profil=r["namn"], malfunktion_typ=r["profil"], variant=r["variant"], grupper={g: [list(x) for x in ms] for g, ms in r["lapp"]["grupper"].items()},
                    villkor=r["lapp"]["villkor"], kostnad=b["kostnad"], rader=b["rader"], ram_rader=r["ram_rader"],
                    reduceringsgrad=b["reduceringsgrad"], P13=b["P13"], P_minst12=b["P_minst12"],
                    P_minst11=b["P_minst11"], P_minst10=b["P_minst10"], trafeffektivitet=b["trafeffektivitet"],
                    varde_kvot_geo=b["varde_kvot_geo"], malfunktion=r["mal"], sok=r["sok"],
                    kvot=r["kvot"], malinfo=r.get("malinfo"), utanfor_fonster=bool(r.get("utanfor")))

    meta = dict(id=mapp.name, kommando=a.kommando, tidpunkt=datetime.now().isoformat(timespec="seconds"),
                profil=namn, simulerad=a.simulering, insats=a.insats, personer=a.personer, tolerans_pct=a.tolerans,
                las={str(m + 1): SIGNS[j] for m, j in las.items()}, pott=a.pott, omsattning=a.omsattning, pott_kalla=a.pott_kalla, mal=mal,
                ram=_ramstr(ram), ram_kalla="egen" if egen else "blueprint", ram_forsok=forsok, logg=logg,
                lag=L["lag"], odds=odds.tolist(), streck=streck.tolist(), p_shin=p.round(5).tolist(),
                vq=(p / s).round(4).tolist(), spelad=sammandrag(res), papper=sammandrag(pap),
                papper_fil=f"papper_{andra}_rader.txt" if pap is not None else None,
                spikordning=None if egen else SPIKORDNING,
                papper_ram=(dict(sammandrag(gres), ram=_ramstr(gram), fil="papper_gammal_ram_rader.txt")
                            if gres is not None else None),
                parametrar=dict(PARAM, r_intervall=[R_MIN, R_MAX], lutning=-LUTNING))
    (mapp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(md)
    print("---\nLogg:\n" + "\n".join(" - " + x for x in logg))
    return 0


def kontroll_tyst(mapp):
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        return kontroll(mapp)


# ============================================================ mappar
def cmd_ny(_a):
    LAPPAR.mkdir(exist_ok=True)
    nums = [int(m.group(1)) for d in LAPPAR.iterdir() if d.is_dir() and (m := re.search(r"_(\d{3,})$", d.name))]
    mapp = LAPPAR / f"{date.today().isoformat()}_{max(nums, default=0) + 1:03d}"
    mapp.mkdir()
    print(mapp)
    return 0


def hitta_mapp(ident):
    dirs = sorted([d for d in LAPPAR.iterdir() if d.is_dir() and re.search(r"_\d{3,}$", d.name)],
                  key=lambda d: int(d.name.rsplit("_", 1)[1]))
    if not dirs:
        raise SystemExit("Inga lappar i lappar/.")
    if ident in ("senaste", "latest"):
        return dirs[-1]
    hit = [d for d in dirs if d.name == ident or d.name.rsplit("_", 1)[1] == ident.zfill(3)]
    if not hit:
        raise SystemExit(f"Hittar ingen lapp med id {ident}.")
    return hit[0]


# ============================================================ resultat
FT_KOL = ["datum", "id", "profil", "spikordning", "insats", "rader", "P13_fore", "P10_fore", "utfall_i_ram",
          "utfall_behallet", "ratt", "vinst", "papper_profil", "papper_rader", "papper_P13_fore", "papper_P10_fore",
          "papper_utfall_behallet", "papper_ratt", "papper_vinst",
          "gammalram_rader", "gammalram_P13_fore", "gammalram_P10_fore", "gammalram_utfall_i_ram",
          "gammalram_utfall_behallet", "gammalram_ratt", "gammalram_vinst", "utfall", "utdelning"]


def _skriv_logg(fil, befintliga, rad):
    """Lägger till en rad. Har filen ett äldre kolumnhuvud skrivs den om med FT_KOL (tomma nya fält)."""
    gammalt = []
    if fil.exists() and fil.stat().st_size:
        with open(fil, encoding="utf-8") as f:
            gammalt = next(csv.reader(f), [])
    if gammalt and gammalt != FT_KOL:
        with open(fil, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FT_KOL)
            w.writeheader()
            for r in befintliga:
                w.writerow({k: r.get(k, "") for k in FT_KOL})
            w.writerow(rad)
        return
    with open(fil, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FT_KOL)
        if not gammalt:
            w.writeheader()
        w.writerow(rad)


def _ratt(kept, u):
    corr = (kept == u).sum(1)
    return int(corr.max()), {g: int((corr == g).sum()) for g in (13, 12, 11, 10)}


def _vinst(ford, utd):
    if not any(ford.values()):
        return 0.0            # inga rader med 10+ rätt: vinsten är 0 oavsett utdelning
    if not utd:
        return ""
    tot = 0.0
    for g, n in ford.items():
        if n:
            if g not in utd:
                return ""
            tot += n * utd[g]
    return round(tot, 2)


def cmd_resultat(a):
    mapp = hitta_mapp(a.id)
    meta = json.load(open(mapp / "meta.json", encoding="utf-8"))
    ut = a.utfall.upper().replace(" ", "").replace(",", "")
    if len(ut) != NM or any(c not in SIGNS for c in ut):
        raise SystemExit(f"Utfallet måste vara 13 tecken 1/X/2, fick '{a.utfall}'.")
    u = np.array([SIGNS.index(c) for c in ut], np.int8)
    utd = {}
    if a.utd:
        for part in a.utd.split(","):
            g, v = part.split("=")
            utd[int(g)] = float(v.replace(" ", ""))
    if meta.get("simulerad"):
        mal_fil = SIMULERADE
    else:
        mal_fil = FRAMTEST if meta["profil"] == FRAMTEST_PROFIL else OVRIGA
    befintliga = list(csv.DictReader(open(mal_fil, encoding="utf-8"))) if mal_fil.exists() else []
    if any(r["id"] == mapp.name for r in befintliga):
        raise SystemExit(f"{mapp.name} finns redan i {mal_fil.name}.")
    i_ram = all(ut[m] in meta["ram"][m] for m in range(NM))
    kept = las_radfil(mapp / "rader.txt")
    r, ford = _ratt(kept, u)
    beh = bool((kept == u).all(1).any())
    rad = dict(datum=mapp.name[:10], id=mapp.name, profil=meta["profil"],
               spikordning=meta.get("spikordning") or ("egen ram" if meta.get("ram_kalla") == "egen" else "sannolikhet"),
               insats=meta["insats"],
               rader=len(kept), P13_fore=round(meta["spelad"]["P13"], 6), P10_fore=round(meta["spelad"]["P_minst10"], 4),
               utfall_i_ram="ja" if i_ram else "nej", utfall_behallet="ja" if beh else "nej",
               ratt=r, vinst=_vinst(ford, utd), utfall=ut,
               utdelning=";".join(f"{g}={v:g}" for g, v in sorted(utd.items(), reverse=True)))
    pap = meta.get("papper")
    pf = ([mapp / meta["papper_fil"]] if meta.get("papper_fil") else
          [f for f in mapp.glob("papper_*_rader.txt") if "gammal_ram" not in f.name])
    if pap and pf:
        pk = las_radfil(pf[0])
        pr, pford = _ratt(pk, u)
        rad.update(papper_profil=pap["profil"], papper_rader=len(pk), papper_P13_fore=round(pap["P13"], 6),
                   papper_P10_fore=round(pap["P_minst10"], 4),
                   papper_utfall_behallet="ja" if (pk == u).all(1).any() else "nej",
                   papper_ratt=pr, papper_vinst=_vinst(pford, utd))
    gr = meta.get("papper_ram")
    if gr:
        gk = las_radfil(mapp / gr["fil"])
        grr, gford = _ratt(gk, u)
        rad.update(gammalram_rader=len(gk), gammalram_P13_fore=round(gr["P13"], 6),
                   gammalram_P10_fore=round(gr["P_minst10"], 4),
                   gammalram_utfall_i_ram="ja" if all(ut[m] in gr["ram"][m] for m in range(NM)) else "nej",
                   gammalram_utfall_behallet="ja" if (gk == u).all(1).any() else "nej",
                   gammalram_ratt=grr, gammalram_vinst=_vinst(gford, utd))
    LAPPAR.mkdir(exist_ok=True)
    _skriv_logg(mal_fil, befintliga, rad)
    (mapp / "resultat.json").write_text(json.dumps(dict(rad, fordelning=ford), ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    v = f"{kr(rad['vinst'])} kr" if rad["vinst"] != "" else "okänd (utdelning saknas)"
    print(f"{mapp.name}: {r} rätt, vinst {v}. Utfallet låg {'i' if i_ram else 'utanför'} ramen"
          f"{' och bland de behållna raderna' if beh else (', men inte bland de behållna raderna' if i_ram else '')}.")
    print(f"Fördelning 13/12/11/10: {ford[13]}/{ford[12]}/{ford[11]}/{ford[10]}")
    if pap and pf:
        pv = f"{kr(rad['papper_vinst'])} kr" if rad["papper_vinst"] != "" else "okänd"
        print(f"Papper ({pap['profil']}): {rad['papper_ratt']} rätt, vinst {pv}.")
    if gr:
        gv = f"{kr(rad['gammalram_vinst'])} kr" if rad["gammalram_vinst"] != "" else "okänd"
        print(f"Papper (samma profil, gammal spikordning): {rad['gammalram_ratt']} rätt, vinst {gv}, "
              f"utfallet {'i' if rad['gammalram_utfall_i_ram'] == 'ja' else 'utanför'} ramen.")
    if mal_fil == FRAMTEST:
        print(f"Loggade omgångar i framtestet: {len(befintliga) + 1}. Inga slutsatser om metoden före 20.")
    elif mal_fil == SIMULERADE:
        print(f"Simulerad lapp (spelades inte): loggad i {mal_fil.name}, {len(befintliga) + 1} simulerade omgångar.")
    else:
        print(f"Profil {meta['profil']} ≠ framtestets {FRAMTEST_PROFIL}: loggad separat i {mal_fil.name}.")
    return 0


def cmd_sammanstallning(_a):
    def las(p):
        return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []
    F, S = las(FRAMTEST), las(SIMULERADE)
    if not F and not S:
        raise SystemExit("Inga loggade omgångar än.")
    for namn, R in (("FRAMTEST (spelade, jackpottomgångar)", F), ("SIMULERADE (spelades inte)", S),
                    ("ALLA (spelade + simulerade, samma profil)", F + S if F and S else [])):
        if R:
            _sammanstall(namn, R)
    return 0


def _sammanstall(rubrik, R):
    n = len(R)
    print(f"\n## {rubrik}: {n} omgångar." + (" FÄRRE ÄN 20: inga slutsatser." if n < 20 else ""))
    so = {}
    for r in R:
        so[r.get("spikordning") or "sannolikhet"] = so.get(r.get("spikordning") or "sannolikhet", 0) + 1
    print("Spikordning för ramstorlek: " + ", ".join(f"{SPIKNAMN.get(k, k)}: {v}" for k, v in so.items()))

    def rad(pref, namn):
        rr = [r for r in R if r.get(pref + "ratt")]
        if not rr:
            return
        ins = sum(float(r["insats"]) for r in rr) if pref == "" else None
        kost = sum(float(r[pref + "rader"]) for r in rr)
        kv = [r for r in rr if r[pref + "vinst"] != ""]
        vin = sum(float(r[pref + "vinst"]) for r in kv)
        e13 = sum(float(r[pref + "P13_fore"]) for r in rr)
        e10 = sum(float(r[pref + "P10_fore"]) for r in rr)
        o13 = sum(int(r[pref + "ratt"]) == 13 for r in rr)
        o10 = sum(int(r[pref + "ratt"]) >= 10 for r in rr)
        fo = {g: sum(int(r[pref + "ratt"]) == g for r in rr) for g in range(13, 8, -1)}
        print(f"\n{namn}: {len(rr)} omgångar, kostnad {kr(kost)} kr, vinst {kr(vin)} kr "
              f"({len(kv)} med känd utdelning), avkastning {dec(vin / kost, 2) if kost else '–'}")
        print(f"  13 rätt: {o13} (förväntat {dec(e13, 2)}) | ≥10 rätt: {o10} (förväntat {dec(e10, 1)})")
        print("  bästa rad: " + ", ".join(f"{g}: {c}" for g, c in fo.items()) + f", <9: {len(rr) - sum(fo.values())}")

    rad("", "Profil (mål+underdog)")
    rad("papper_", "Papper (standard med mål)")
    rad("gammalram_", "Papper (samma profil, gammal spikordning)")


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ny", aliases=["new"])
    k = sub.add_parser("kontroll", aliases=["check"]); k.add_argument("mapp")
    g = sub.add_parser("lagg", aliases=["build"])
    g.add_argument("mapp")
    g.add_argument("--insats", "--stake", type=float, required=True)
    g.add_argument("--personer", "--people", type=int, default=1)
    g.add_argument("--profil", "--profile", choices=["mal_underdog", "standard", "hybrid"], default="mal_underdog",
                   help="mal_underdog (default, forward-test profile), standard, hybrid")
    g.add_argument("--las", "--lock", action="append")
    g.add_argument("--tolerans", "--tolerance", type=float, default=10)
    g.add_argument("--pott", "--pot", type=float)
    g.add_argument("--omsattning", "--turnover", type=float)
    g.add_argument("--mal", "--target", help="belopp (kr) eller 'ensam'")
    g.add_argument("--simulering", "--simulate", action="store_true", help="lappen spelas inte; resultat loggas i simulerade.csv")
    g.add_argument("--pott-kalla", "--pot-source", dest="pott_kalla", help="varifrån pott/omsättning kommer, eller varför de saknas")
    g.add_argument("--kommando", "--command", default="")
    r = sub.add_parser("resultat", aliases=["result"])
    r.add_argument("id")
    r.add_argument("--utfall", "--outcome", required=True)
    r.add_argument("--utd", "--payout")
    sub.add_parser("sammanstallning", aliases=["summary"])
    a = ap.parse_args()
    a.cmd = dict(new="ny", check="kontroll", build="lagg", result="resultat", summary="sammanstallning").get(a.cmd, a.cmd)
    return dict(ny=cmd_ny, kontroll=lambda a: kontroll(a.mapp), lagg=cmd_lagg, resultat=cmd_resultat,
                sammanstallning=cmd_sammanstallning)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
