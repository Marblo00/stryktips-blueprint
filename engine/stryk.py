#!/usr/bin/env python3
"""Stryktipset EV-modell.

Kör:  ./run.sh            (läser input.csv + config.json, skriver out/)
      ./run.sh annan.csv  (annan indatafil)

Modell i korthet
  * Sannolikheter: odds -> marginalfria sannolikheter (Shin eller power), ev. viktat över bokmakare,
    plus valfri justeringskolumn adj_1/adj_x/adj_2 (procentenheter).
  * Folkets rader: streck som oberoende marginaler x korrelationsfaktor (1+kappa)^(F(o)-F_mean),
    där F(o) = antal folkfavoriter i utfallet o.
  * Medvinnare i grupp g givet utfall o ~ Poisson(lambda_g(o)), lambda = N * andel av folkets rader
    med g rätt. Andelen beräknas exakt via elementärsymmetriska polynom.
  * EV per rad r = sum_g sum_{o: d(r,o)=13-g} P(o) * Pot_g * E[1{Pot_g/(1+W)>=15} / (1+W)].
    Summan över grannar räknas för alla 3^13 rader på en gång med en tensortransform.
"""
from __future__ import annotations

import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import pdtr

ROOT = Path(__file__).resolve().parent
SIGNS = np.array(["1", "X", "2"])
NM = 13
SHAPE = (3,) * NM
POW3 = 3 ** np.arange(NM - 1, -1, -1)
GROUPS = (13, 12, 11, 10)


# ----------------------------------------------------------------------------- indata
def devig_shin(odds):
    q = 1.0 / np.asarray(odds, float)
    B = q.sum()
    if B <= 1.0:
        return q / B

    def p_of(z):
        return (np.sqrt(z * z + 4 * (1 - z) * q * q / B) - z) / (2 * (1 - z))

    z = brentq(lambda z: p_of(z).sum() - 1.0, 0.0, 0.5)
    p = p_of(z)
    return p / p.sum()


def devig_power(odds):
    q = 1.0 / np.asarray(odds, float)
    k = brentq(lambda k: (q ** k).sum() - 1.0, 0.5, 5.0)
    p = q ** k
    return p / p.sum()


def load_input(path: Path, method: str):
    df = pd.read_csv(path, comment="#")
    df.columns = [c.strip().lower() for c in df.columns]
    need = ["match", "odds_1", "odds_x", "odds_2"]
    for c in need:
        if c not in df.columns:
            sys.exit(f"input.csv saknar kolumnen '{c}'")
    if df[["odds_1", "odds_x", "odds_2"]].isna().any().any():
        sys.exit("input.csv: odds saknas för minst en match – fyll i odds_1/odds_x/odds_2.")
    if "weight" not in df.columns:
        df["weight"] = 1.0
    df["weight"] = df["weight"].fillna(1.0)
    dev = devig_shin if method == "shin" else devig_power

    rows = []
    for m, g in df.groupby("match", sort=True):
        ps, ws, margins = [], [], []
        for _, r in g.iterrows():
            o = r[["odds_1", "odds_x", "odds_2"]].to_numpy(float)
            ps.append(dev(o))
            ws.append(float(r["weight"]))
            margins.append((1 / o).sum() - 1)
        p = np.average(np.array(ps), axis=0, weights=ws)
        first = g.iloc[0]
        st = g[["streck_1", "streck_x", "streck_2"]].dropna()
        if st.empty:
            sys.exit(f"Match {m}: streck saknas.")
        s = st.iloc[0].to_numpy(float)
        adj = np.zeros(3)
        if {"adj_1", "adj_x", "adj_2"} <= set(df.columns):
            a = g[["adj_1", "adj_x", "adj_2"]].dropna()
            if not a.empty:
                adj = a.iloc[0].to_numpy(float) / 100.0
        rows.append(dict(match=int(m), home=first.get("home", ""), away=first.get("away", ""),
                         p_raw=p, streck=s / s.sum(), adj=adj, margin=float(np.mean(margins)),
                         n_books=len(g)))
    if len(rows) != NM:
        sys.exit(f"Förväntade 13 matcher, fick {len(rows)}.")
    return rows


def apply_adj(p_raw, adj):
    p = np.clip(p_raw + adj, 1e-4, None)
    return p / p.sum()


# ----------------------------------------------------------------------------- pott / omsättning
def estimate_final_turnover(cfg):
    if cfg.get("turnover_final_override"):
        return float(cfg["turnover_final_override"]), None
    curve = np.array(cfg["turnover_curve"], float)
    share = float(np.interp(cfg["turnover_now_clock"], curve[:, 0], curve[:, 1]))
    return cfg["turnover_now"] / share, share


def pots(cfg, N):
    base = cfg["payout_share"] * N
    P = {g: base * cfg["group_shares"][str(g)] for g in GROUPS}
    if cfg["jackpot_mode"] == "total":
        P[13] = float(cfg["jackpot"])
    else:
        P[13] = P[13] + float(cfg["jackpot"])
    return P


# ----------------------------------------------------------------------------- tensorer
def axis_vec(v, i):
    sh = [1] * NM
    sh[i] = 3
    return np.asarray(v, float).reshape(sh)


def product_tensor(mat):
    t = np.ones(SHAPE)
    for i in range(NM):
        t = t * axis_vec(mat[i], i)
    return t


def esym_tensor(tmat, kmax=3):
    """e_k(t_1(o_1),...,t_13(o_13)) för k=0..kmax över alla utfall."""
    e = [np.ones(SHAPE)] + [np.zeros(SHAPE) for _ in range(kmax)]
    for i in range(NM):
        tv = axis_vec(tmat[i], i)
        for k in range(kmax, 0, -1):
            e[k] = e[k] + tv * e[k - 1]
    return e


def exact_distance_sum(f, d):
    """S(r) = sum_{o: hamming(r,o)=d} f(o), för alla r."""
    D = [f] + [np.zeros(SHAPE) for _ in range(d)]
    for i in range(NM):
        new = list(D)
        for k in range(1, d + 1):
            prev = D[k - 1]
            new[k] = D[k] + (prev.sum(axis=i, keepdims=True) - prev)
        D = new
    return D[d]


def share_payout_factor(lam, pot, minpay):
    """E[ 1{pot/(1+W) >= minpay} / (1+W) ],  W ~ Poisson(lam)."""
    m = math.floor(pot / minpay) - 1  # max antal andra vinnare för att nå minsta utdelning
    if m < 0:
        return np.zeros_like(lam)
    lam = np.asarray(lam, float)
    out = np.empty_like(lam)
    small = lam < 1e-7
    out[small] = 1.0 - lam[small] / 2
    L = lam[~small]
    out[~small] = (pdtr(m + 1, L) - np.exp(-L)) / L
    return out


class Model:
    def __init__(self, probs, streck, cfg, N, kappa):
        self.probs = np.asarray(probs)
        self.streck = np.asarray(streck)
        self.N = N
        self.kappa = kappa
        self.pots = pots(cfg, N)
        self.minpay = cfg["min_payout"]
        self.P = product_tensor(self.probs)
        # Korrelation via blandning: andel w "favoritspelare" med streck vinklade (1+kappa) mot
        # favoriten, resten kompenserar så att marginalerna fortfarande = streck exakt.
        w = cfg.get("corr_mix_w", 0.5)
        s = self.streck
        fav = s.argmax(1)
        a = s * np.where(np.arange(3)[None, :] == fav[:, None], 1 + kappa, 1.0)
        a = a / a.sum(1, keepdims=True)
        a = np.minimum(a, s / w * 0.999)
        a = a / a.sum(1, keepdims=True)
        b = (s - w * a) / (1 - w)
        comps = [(w, a), (1 - w, b)] if kappa > 0 else [(1.0, s)]
        q = np.zeros(SHAPE)
        e_mix = [np.zeros(SHAPE) for _ in range(4)]
        for wc, sc in comps:
            qc = product_tensor(sc)
            ec = esym_tensor((1 - sc) / sc, 3)
            q += wc * qc
            for k in range(4):
                e_mix[k] += wc * qc * ec[k]
        q_ind = product_tensor(s)
        favrow = tuple(fav)
        self.fav_mult = q[favrow] / q_ind[favrow]  # medvinnarmultiplikator, ren favoritrad
        self.mult_by_F = {}
        F = np.zeros(SHAPE, np.int8)
        for i in range(NM):
            F = F + axis_vec(np.arange(3) == fav[i], i).astype(np.int8)
        ratio = q / q_ind
        for k in range(NM + 1):
            msk = F == k
            if msk.any():
                self.mult_by_F[k] = float(np.average(ratio[msk], weights=q_ind[msk]))
        self.lam = {}
        self.EV = np.zeros(SHAPE)
        self.EVg = {}
        for g in GROUPS:
            d = NM - g
            lam = N * e_mix[d]
            self.lam[g] = lam
            v = self.pots[g] * share_payout_factor(lam.ravel(), self.pots[g], self.minpay).reshape(SHAPE)
            evg = exact_distance_sum(self.P * v, d)
            self.EVg[g] = evg
            self.EV += evg
        self.q = q


# ----------------------------------------------------------------------------- system
def rows_to_idx(rows):
    return (np.asarray(rows, np.int64) * POW3).sum(1)


def idx_to_rows(idx):
    idx = np.asarray(idx, np.int64)
    return (idx[:, None] // POW3[None, :]) % 3


def expand_sets(sets):
    grids = np.meshgrid(*[np.array(s) for s in sets], indexing="ij")
    return np.stack([g.ravel() for g in grids], 1).astype(np.int8)


SUBSETS = [tuple(s) for k in (1, 2, 3) for s in combinations(range(3), k)]


def msys_value(EV, sets):
    return EV[np.ix_(*sets)].sum()


def optimize_msys(EV, bmin, bmax, fixed=None, restarts=4, rng=None):
    """Lokalsökning: max (EV - kostnad) för M-system med bmin <= kostnad <= bmax."""
    rng = rng or np.random.default_rng(0)
    fixed = fixed or {}
    opts = [[fixed[i]] if i in fixed else SUBSETS for i in range(NM)]

    def cost(s):
        return int(np.prod([len(x) for x in s]))

    def score(s):
        c = cost(s)
        if c > bmax:
            return -1e18
        pen = 0 if c >= bmin else (bmin - c) * 1e3
        return msys_value(EV, s) - c - pen

    best_overall, best_s = -1e18, None
    for rs in range(restarts):
        # start: bästa enkelrad (med fixeringar), greedy-gardera på ΔEV/Δkostnad
        sub = EV
        r0 = list(np.unravel_index(np.argmax(EV), SHAPE))
        for i, v in fixed.items():
            r0[i] = v[0] if isinstance(v, tuple) else v
        s = [(int(r0[i]),) for i in range(NM)]
        if rs > 0:  # slumpstart
            for i in range(NM):
                if i not in fixed:
                    s[i] = SUBSETS[rng.integers(0, 3)]
        while cost(s) < bmin:
            cand = []
            for i in range(NM):
                if i in fixed or len(s[i]) == 3:
                    continue
                for j in range(3):
                    if j in s[i]:
                        continue
                    t = list(s)
                    t[i] = tuple(sorted(s[i] + (j,)))
                    if cost(t) > bmax:
                        continue
                    dv = msys_value(EV, t) - msys_value(EV, s)
                    cand.append((dv / (cost(t) - cost(s)), t))
            if not cand:
                break
            cand.sort(key=lambda x: -x[0])
            s = cand[0][1]
        cur = score(s)
        improved = True
        while improved:
            improved = False
            for i in range(NM):  # enkeldrag
                for o in opts[i]:
                    t = list(s)
                    t[i] = o
                    sc = score(t)
                    if sc > cur + 1e-9:
                        s, cur, improved = t, sc, True
            if improved:
                continue
            for i in range(NM):  # pardrag
                for j in range(i + 1, NM):
                    for oi in opts[i]:
                        for oj in opts[j]:
                            t = list(s)
                            t[i], t[j] = oi, oj
                            c = cost(t)
                            if c > bmax or c < bmin:
                                continue
                            sc = score(t)
                            if sc > cur + 1e-9:
                                s, cur, improved = t, sc, True
        if cur > best_overall:
            best_overall, best_s = cur, s
    return best_s


def greedy_cover(frame_rows, weights, ev_rows, bmax):
    """Viktad girig täckning: varje ramrad inom avstånd 1 från någon vald rad (12-rätts-garanti)."""
    n = len(frame_rows)
    dist = (frame_rows[:, None, :] != frame_rows[None, :, :]).sum(-1)
    ball = (dist <= 1).astype(np.float64)
    uncovered = np.ones(n, bool)
    chosen = []
    tie = ev_rows / (ev_rows.max() + 1e-12) * 1e-9
    while uncovered.any():
        gain = ball @ (weights * uncovered) + tie
        gain[chosen] = -1
        k = int(np.argmax(gain))
        chosen.append(k)
        uncovered &= ball[k] == 0
        if len(chosen) > bmax:
            return None
    return np.array(chosen)


# ----------------------------------------------------------------------------- Monte Carlo
def simulate(model: Model, systems: dict, n_sims, seed, chunk=4000):
    rng = np.random.default_rng(seed)
    cum = np.cumsum(model.probs, 1)
    u = rng.random((n_sims, NM))
    out = (u[:, :, None] > cum[None, :, :-1]).sum(-1).astype(np.int8)  # utfall per match
    oidx = rows_to_idx(out)
    lam = {g: model.lam[g].ravel()[oidx] for g in GROUPS}
    W = {g: rng.poisson(lam[g]) for g in GROUPS}
    res = {}
    for name, rows in systems.items():
        rows = np.asarray(rows, np.int8)
        best = np.zeros(n_sims, np.int8)
        pay = np.zeros(n_sims)
        for a in range(0, n_sims, chunk):
            b = min(a + chunk, n_sims)
            corr = (out[a:b, None, :] == rows[None, :, :]).sum(-1)
            best[a:b] = corr.max(1)
            for g in GROUPS:
                ng = (corr == g).sum(1)
                tot = W[g][a:b] + ng
                per = np.where(tot > 0, model.pots[g] / np.maximum(tot, 1), 0.0)
                per = np.where(per >= model.minpay, per, 0.0)
                pay[a:b] += ng * per
        res[name] = dict(best=best, pay=pay, cost=len(rows))
    return res


def summarize_mc(r):
    pay, cost, best = r["pay"], r["cost"], r["best"]
    ret = pay / cost
    n = len(pay)
    q = np.quantile(ret, [0.5, 0.9, 0.99, 0.999])
    return {
        "P(13)": (best == 13).mean(),
        "P(>=12)": (best >= 12).mean(),
        "P(>=11)": (best >= 11).mean(),
        "P(>=10)": (best >= 10).mean(),
        "MC återb/kr": ret.mean(),
        "MC SE": ret.std(ddof=1) / math.sqrt(n),
        "std återb/kr": ret.std(ddof=1),
        "P(vinst>insats)": (pay > cost).mean(),
        "P(0 kr)": (pay == 0).mean(),
        "P(0<x<1)": ((ret > 0) & (ret < 1)).mean(),
        "P(1-10x)": ((ret >= 1) & (ret < 10)).mean(),
        "P(10-100x)": ((ret >= 10) & (ret < 100)).mean(),
        "P(>=100x)": (ret >= 100).mean(),
        "median": q[0], "p90": q[1], "p99": q[2], "p99.9": q[3],
    }


# ----------------------------------------------------------------------------- rapport-hjälp
def fmt_sets(sets):
    return ["".join(SIGNS[list(s)]) for s in sets]


def sets_cost(sets):
    return int(np.prod([len(s) for s in sets]))


def write_rows(path: Path, rows, header):
    with open(path, "w") as f:
        f.write(f"# {header}\n# En rad per spelad rad. Format för Svenska Spels filinlämning (kontrollera mot deras mall):\n")
        f.write("Stryktipset\n")
        for r in rows:
            f.write("E," + ",".join(SIGNS[np.asarray(r)]) + "\n")


def build_all(model, cfg, rng, verbose=True):
    B = cfg["budget"]
    bmax = int(round(B * (1 + cfg["budget_slack"])))
    bmin = int(B * cfg["budget_min_share"])
    EV = model.EV
    systems, info = {}, {}

    # (a) direkt urval av högst-EV-rader
    flat = EV.ravel()
    top = np.argpartition(-flat, B)[:B]
    top = top[np.argsort(-flat[top])]
    systems["a_topp_EV"] = idx_to_rows(top)
    info["a_topp_EV"] = dict(desc=f"{B} enkelrader med högst EV (filinlämning)", ev=flat[top].sum(), cost=B)

    # (b) M-system
    t0 = time.time()
    s = optimize_msys(EV, bmin, bmax, rng=rng)
    systems["b_M_system"] = expand_sets(s)
    info["b_M_system"] = dict(desc="M-system " + " ".join(fmt_sets(s)), sets=s, ev=msys_value(EV, s), cost=sets_cost(s))
    if verbose:
        print(f"  (b) M-system klart ({time.time()-t0:.1f}s)")

    # (c) två lappar med olika spikar i en match -> disjunkta rader
    t0 = time.time()
    best = None
    half_min, half_max = bmin // 2, bmax // 2
    cache = {}
    for k in range(NM):
        for sgn in range(3):
            sk = optimize_msys(EV, half_min, half_max, fixed={k: (sgn,)}, restarts=2, rng=rng)
            cache[(k, sgn)] = (sk, msys_value(EV, sk) - sets_cost(sk))
    for k in range(NM):
        for a_, b_ in combinations(range(3), 2):
            sa, va = cache[(k, a_)]
            sb, vb = cache[(k, b_)]
            if best is None or va + vb > best[0]:
                best = (va + vb, k, sa, sb)
    _, k, sa, sb = best
    rows_c = np.vstack([expand_sets(sa), expand_sets(sb)])
    systems["c_två_lappar"] = rows_c
    info["c_två_lappar"] = dict(desc=f"Två M-lappar, olika spik i match {k+1}", sets=(sa, sb), split_match=k,
                                ev=msys_value(EV, sa) + msys_value(EV, sb), cost=sets_cost(sa) + sets_cost(sb))
    if verbose:
        print(f"  (c) två lappar klart ({time.time()-t0:.1f}s)")

    # (d) egen reducering (R) av större M-ram: 12-rätts-garanti om alla 13 inom ramen
    t0 = time.time()
    bestR = None
    for F in cfg["r_frame_budgets"]:
        fs = optimize_msys(EV, int(F * 0.7), F, restarts=2, rng=rng)
        fr = expand_sets(fs)
        fidx = rows_to_idx(fr)
        w = model.P.ravel()[fidx]
        evr = flat[fidx]
        ch = greedy_cover(fr, w, evr, bmax)
        if ch is None:
            continue
        chosen = list(ch)
        if len(chosen) < B:  # fyll på med högst-EV-rader inom ramen
            rest = np.setdiff1d(np.arange(len(fr)), chosen)
            rest = rest[np.argsort(-evr[rest])][: B - len(chosen)]
            chosen += list(rest)
        rr = fr[chosen]
        ev = flat[rows_to_idx(rr)].sum()
        cand = dict(desc=f"Reducerad ram M{len(fr)} -> {len(rr)} rader (12-garanti inom ram, {len(ch)} täckrader + påfyllning)",
                    frame_sets=fs, frame_cost=len(fr), cover_rows=len(ch), ev=ev, cost=len(rr),
                    frame_ev=msys_value(EV, fs), p_in_frame=w.sum())
        if bestR is None or ev - len(rr) > bestR[1]["ev"] - bestR[1]["cost"]:
            bestR = (rr, cand)
    if bestR:
        systems["d_R_system"] = bestR[0]
        info["d_R_system"] = bestR[1]
    if verbose:
        print(f"  (d) R-system klart ({time.time()-t0:.1f}s)")
    return systems, info


# ----------------------------------------------------------------------------- huvudprogram
def main():
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "input.csv"
    cfg = json.loads((ROOT / "config.json").read_text())
    outdir = ROOT / "out"
    outdir.mkdir(exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    rep = []

    def say(s=""):
        print(s)
        rep.append(s)

    matches = load_input(in_path, cfg["devig"])
    N, share = estimate_final_turnover(cfg)
    P = pots(cfg, N)
    probs = np.array([apply_adj(m["p_raw"], m["adj"]) for m in matches])
    probs_noadj = np.array([m["p_raw"] for m in matches])
    streck = np.array([m["streck"] for m in matches])
    has_adj = any(np.abs(m["adj"]).sum() > 0 for m in matches)

    say(f"# Stryktipset – EV-analys ({time.strftime('%Y-%m-%d %H:%M')})")
    say(f"Indata: {in_path.name}, marginalborttagning: {cfg['devig']}")
    say("")
    say("## Antaganden")
    if share:
        say(f"- Omsättning nu: {cfg['turnover_now']/1e6:.1f} Mkr kl {cfg['turnover_now_clock']:.2f}; antagen andel av slutomsättning då: {share:.0%}")
    say(f"- **Skattad slutomsättning N = {N/1e6:.1f} Mkr** (= antal sålda rader)")
    say(f"- Pottar: 13 rätt {P[13]/1e6:.1f} Mkr ({'jackpot = hela potten' if cfg['jackpot_mode']=='total' else 'jackpot + ordinarie'}), "
        f"12 rätt {P[12]/1e6:.2f} Mkr, 11 rätt {P[11]/1e6:.2f} Mkr, 10 rätt {P[10]/1e6:.2f} Mkr; minsta utdelning {cfg['min_payout']} kr")
    say(f"- Korrelationsfaktor kappa = {cfg['corr_kappa']}, blandningsandel w = {cfg.get('corr_mix_w', 0.5)}: "
        f"{cfg.get('corr_mix_w', 0.5):.0%} av folkets rader vinklas mot favoriter (favoritens odds x{1+cfg['corr_kappa']:.2f}), "
        "resten kompenserar så att strecken bevaras exakt")
    say("")

    # ---------------- värdetabell FÖRST
    say("## Värdetabell")
    vt = []
    for i, m in enumerate(matches):
        p = probs[i]
        s = streck[i]
        vt.append({"nr": m["match"], "match": f"{m['home']} – {m['away']}",
                   "p1": p[0], "pX": p[1], "p2": p[2],
                   "s1": s[0], "sX": s[1], "s2": s[2],
                   "v1": p[0] / s[0], "vX": p[1] / s[1], "v2": p[2] / s[2],
                   "marginal": m["margin"]})
    vtd = pd.DataFrame(vt)
    vtd.to_csv(outdir / "vardetabell.csv", index=False, float_format="%.4f")
    say("| # | Match | P 1/X/2 (%) | Streck 1/X/2 (%) | Värde 1/X/2 |")
    say("|---|---|---|---|---|")
    for r in vt:
        def vv(x):
            return f"**{x:.2f}**" if x >= 1.15 else f"{x:.2f}"
        say(f"| {r['nr']} | {r['match']} | {r['p1']*100:.0f} / {r['pX']*100:.0f} / {r['p2']*100:.0f} | "
            f"{r['s1']*100:.0f} / {r['sX']*100:.0f} / {r['s2']*100:.0f} | {vv(r['v1'])} / {vv(r['vX'])} / {vv(r['v2'])} |")
    say("")
    if has_adj:
        say("### Effekt av justeringskolumnen")
        for i, m in enumerate(matches):
            if np.abs(m["adj"]).sum() > 0:
                a, b = probs_noadj[i], probs[i]
                say(f"- Match {m['match']}: {a[0]:.1%}/{a[1]:.1%}/{a[2]:.1%} -> {b[0]:.1%}/{b[1]:.1%}/{b[2]:.1%}")
        say("")
    print("\n(värdetabell skriven till out/vardetabell.csv – startar optimering)\n")

    # ---------------- modell
    t0 = time.time()
    model = Model(probs, streck, cfg, N, cfg["corr_kappa"])
    print(f"EV-tensor för 3^13 rader klar ({time.time()-t0:.1f}s)")
    EVf = model.EV.ravel()
    say("Effektiv medvinnarmultiplikator jämfört med oberoende streck, efter antal folkfavoriter i raden: "
        + ", ".join(f"{k}: x{v:.2f}" for k, v in model.mult_by_F.items() if k % 2 == 1 or k == NM)
        + f" (ren favoritrad x{model.fav_mult:.2f})")
    say("")
    say("## Radnivå")
    say(f"- Förväntad återbetalning, slumpmässig rad enligt folket: {(model.q.ravel()*EVf).sum():.3f} kr/kr "
        f"(bör ligga nära {cfg['payout_share']:.2f} + jackpotens tillskott – rimlighetskontroll)")
    say(f"- Bästa enskilda rad: EV {EVf.max():.2f} kr/kr; antal rader med EV>1: {(EVf>1).sum():,}")
    say(f"- EV-bidrag (bästa raden): " + ", ".join(f"{g} rätt {model.EVg[g].ravel()[EVf.argmax()]:.2f}" for g in GROUPS))
    say("")

    systems, info = build_all(model, cfg, rng)
    if has_adj:
        m0 = Model(probs_noadj, streck, cfg, N, cfg["corr_kappa"])
    # ---------------- Monte Carlo
    t0 = time.time()
    mc = simulate(model, systems, cfg["n_sims"], cfg["seed"])
    print(f"Monte Carlo {cfg['n_sims']:,} omgångar klar ({time.time()-t0:.1f}s)")
    say(f"## Jämförelse av systemval (analytisk EV + Monte Carlo, {cfg['n_sims']:,} omgångar)")
    say("| System | Kostnad | Analytisk EV/kr | MC EV/kr (±SE) | P(13) | P(≥12) | P(≥11) | P(≥10) | P(vinst>insats) | std/kr |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    summ = {}
    for name, rows in systems.items():
        sm = summarize_mc(mc[name])
        summ[name] = sm
        inf = info[name]
        p13 = model.P.ravel()[rows_to_idx(rows)].sum()
        sm["P(13) exakt"] = p13
        say(f"| {name} | {inf['cost']} | {inf['ev']/inf['cost']:.3f} | {sm['MC återb/kr']:.3f} ± {sm['MC SE']:.3f} | "
            f"{p13:.2e} | {sm['P(>=12)']:.4f} | {sm['P(>=11)']:.4f} | {sm['P(>=10)']:.3f} | {sm['P(vinst>insats)']:.3f} | {sm['std återb/kr']:.1f} |")
    say("")
    say("P(13) är exakt (summa av radsannolikheter); övriga P från simuleringen. MC-EV är brusig eftersom EV domineras av sällsynta 13-rättsutfall – den analytiska siffran är huvudmåttet.")
    say("")
    say("### Utfallsfördelning (återbetalning / insats)")
    say("| System | P(0 kr) | P(0–1x) | P(1–10x) | P(10–100x) | P(≥100x) | median | p90 | p99 | p99.9 |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for name, sm in summ.items():
        say(f"| {name} | {sm['P(0 kr)']:.3f} | {sm['P(0<x<1)']:.3f} | {sm['P(1-10x)']:.4f} | {sm['P(10-100x)']:.4f} | {sm['P(>=100x)']:.5f} | "
            f"{sm['median']:.2f} | {sm['p90']:.2f} | {sm['p99']:.1f} | {sm['p99.9']:.0f} |")
    say("")
    if "d_R_system" in info:
        d = info["d_R_system"]
        say("### Vad reduceringen köper och kostar")
        say(f"- Ram: M-system {' '.join(fmt_sets(d['frame_sets']))} = {d['frame_cost']} kr, EV/kr {d['frame_ev']/d['frame_cost']:.3f}, "
            f"P(alla 13 inom ramen) = {d['p_in_frame']:.4f}")
        say(f"- Reducerat: {d['cost']} kr ({d['cost']/d['frame_cost']:.0%} av kostnaden), EV/kr {d['ev']/d['cost']:.3f}. "
            f"Garanti: minst 12 rätt om utfallet ligger inom ramen ({d['cover_rows']} täckrader räcker för det).")
        a = info["a_topp_EV"]
        say(f"- Jämfört med att lägga samma pengar på de bästa raderna (a): {d['ev']/d['cost'] - a['ev']/a['cost']:+.3f} kr/kr. "
            "Reduceringen köper en jämnare träffbild inom ramen (lägre varians, högre P(≥12) givet ramträff) men betalar med EV, "
            "eftersom täckningsraderna väljs efter geometri och inte efter värde.")
        say("")

    # ---------------- rekommendation
    manual = ["b_M_system", "c_två_lappar"]
    best_any = max(info, key=lambda k: info[k]["ev"] / info[k]["cost"])
    best_man = max(manual, key=lambda k: info[k]["ev"] / info[k]["cost"])
    r_any = info[best_any]["ev"] / info[best_any]["cost"]
    r_man = info[best_man]["ev"] / info[best_man]["cost"]
    best_rec = best_man if r_man >= r_any * (1 - cfg.get("manual_tolerance", 0.05)) else best_any
    say("## Rekommendation")
    say(f"- Högst EV/kr totalt: **{best_any}** ({r_any:.3f}).")
    say(f"- Högst EV/kr bland system som kan fyllas i för hand: **{best_man}** ({r_man:.3f}).")
    say(f"- **Rekommenderat: {best_rec}** – {info[best_rec]['desc']}, {info[best_rec]['cost']} kr"
        + (" (filinlämning av enkelrader: out/rader_rekommenderat.txt)" if best_rec not in manual else ""))
    say("")

    def show_sets(sets, title):
        say(f"**{title}** – {sets_cost(sets)} rader = {sets_cost(sets)} kr")
        say("")
        say("| # | Match | Tecken |")
        say("|---|---|---|")
        for i, s in enumerate(sets):
            say(f"| {matches[i]['match']} | {matches[i]['home']} – {matches[i]['away']} | {''.join(SIGNS[list(s)])} |")
        say("")

    show_sets(info["b_M_system"]["sets"], "(b) M-system")
    sa, sb = info["c_två_lappar"]["sets"]
    show_sets(sa, "(c) Lapp A")
    show_sets(sb, "(c) Lapp B")

    for name, rows in systems.items():
        write_rows(outdir / f"rader_{name}.txt", rows, f"{info[name]['desc']}; {len(rows)} rader")
    write_rows(outdir / "rader_rekommenderat.txt", systems[best_rec], f"Rekommenderat: {info[best_rec]['desc']}")
    say(f"Alla rader sparade i `out/rader_*.txt`; rekommenderat i `out/rader_rekommenderat.txt`.")
    say("")

    rec_rows = systems[best_rec]
    man_rows = systems[best_man]
    rec_idx, man_idx = rows_to_idx(rec_rows), rows_to_idx(man_rows)

    if has_adj:
        say(f"Effekt av justeringar på rekommenderat system: EV/kr {m0.EV.ravel()[rec_idx].mean():.3f} (utan) -> {EVf[rec_idx].mean():.3f} (med)")
        say("")

    # ---------------- känslighet: kappa
    say("## Känslighet: korrelationsfaktor kappa")
    say("| kappa | favoritrad-mult. | EV/kr rek. (fast) | EV/kr handsystem (fast) | EV/kr om omoptimerat (a) | omoptimerat M |")
    say("|---|---|---|---|---|---|")
    B = cfg["budget"]
    bmax = int(round(B * (1 + cfg["budget_slack"])))
    bmin = int(B * cfg["budget_min_share"])
    for kp in cfg["corr_kappa_grid"]:
        mk = Model(probs, streck, cfg, N, kp)
        f = mk.EV.ravel()
        topk = np.sort(np.partition(f, -B)[-B:]).sum() / B
        sk = optimize_msys(mk.EV, bmin, bmax, restarts=1, rng=rng)
        say(f"| {kp:.2f} | x{mk.fav_mult:.2f} | {f[rec_idx].mean():.3f} | {f[man_idx].mean():.3f} | {topk:.3f} | {msys_value(mk.EV, sk)/sets_cost(sk):.3f} ({' '.join(fmt_sets(sk))}) |")
    say("")

    # ---------------- känslighet: omsättning & pottmodell
    say("## Känslighet: slutomsättning och jackpottolkning")
    say("| Scenario | N (Mkr) | 13-pott (Mkr) | EV/kr rek. | EV/kr handsystem |")
    say("|---|---|---|---|---|")
    for lab, fac, mode in [("låg omsättning", 0.7, cfg["jackpot_mode"]), ("bas", 1.0, cfg["jackpot_mode"]),
                           ("hög omsättning", 1.35, cfg["jackpot_mode"]),
                           ("bas, jackpot som tillägg", 1.0, "extra" if cfg["jackpot_mode"] == "total" else "total")]:
        c2 = dict(cfg)
        c2["jackpot_mode"] = mode
        mm = Model(probs, streck, c2, N * fac, cfg["corr_kappa"])
        f = mm.EV.ravel()
        say(f"| {lab} | {N*fac/1e6:.0f} | {mm.pots[13]/1e6:.1f} | {f[rec_idx].mean():.3f} | {f[man_idx].mean():.3f} |")
    say("")

    # ---------------- känslighet: streck ±5 pp
    sh = cfg["streck_shift_pp"] / 100
    say(f"## Robusthet: streck ±{cfg['streck_shift_pp']} procentenheter")
    say("Värdekvot om strecket för tecknet flyttas -5 / +5 pp (övriga tecken skalas om). Fet = värde (>1) i hela intervallet, kursiv = värde bara om strecket sjunker.")
    say("")
    say("| # | 1 | X | 2 |")
    say("|---|---|---|---|")
    for i in range(NM):
        cells = []
        for j in range(3):
            lo = probs[i, j] / min(0.99, streck[i, j] + sh)
            hi = probs[i, j] / max(0.005, streck[i, j] - sh)
            txt = f"{lo:.2f}–{hi:.2f}"
            if lo > 1:
                txt = f"**{txt}**"
            elif hi > 1:
                txt = f"*{txt}*"
            cells.append(txt)
        say(f"| {matches[i]['match']} | " + " | ".join(cells) + " |")
    say("")

    def shift(st, i, j, d):
        s = st.copy()
        new = np.clip(s[i, j] + d, 0.005, 0.99)
        others = [k for k in range(3) if k != j]
        rest = s[i, others]
        s[i, others] = rest / rest.sum() * (1 - new)
        s[i, j] = new
        return s

    scen = []
    st = streck.copy()
    for i in range(NM):
        st = shift(st, i, int(streck[i].argmax()), +sh)
    scen.append(("alla favoriter +5 pp", st))
    st = streck.copy()
    for i in range(NM):
        st = shift(st, i, int(streck[i].argmax()), -sh)
    scen.append(("alla favoriter -5 pp", st))
    for k in range(cfg["streck_random_scenarios"]):
        st = streck + rng.uniform(-sh, sh, streck.shape)
        st = np.clip(st, 0.005, None)
        st = st / st.sum(1, keepdims=True)
        scen.append((f"slump {k+1}", st))
    say("| Scenario | EV/kr rek. (fast) | EV/kr handsystem (fast) | omoptimerat M: EV/kr | omoptimerat M: tecken |")
    say("|---|---|---|---|---|")
    keep = np.zeros((NM, 3))
    man_sets = info[best_man]["sets"] if best_man == "b_M_system" else None
    for lab, st in scen:
        ms = Model(probs, st, cfg, N, cfg["corr_kappa"])
        f = ms.EV.ravel()
        sk = optimize_msys(ms.EV, bmin, bmax, restarts=1, rng=rng)
        for i in range(NM):
            for j in sk[i]:
                keep[i, j] += 1
        say(f"| {lab} | {f[rec_idx].mean():.3f} | {f[man_idx].mean():.3f} | {msys_value(ms.EV, sk)/sets_cost(sk):.3f} | {' '.join(fmt_sets(sk))} |")
    say("")
    say("Andel scenarier där tecknet ingår i omoptimerat M-system (stabila val = nära 0 % eller 100 %):")
    say("")
    say("| # | 1 | X | 2 | basvalet (b) |")
    say("|---|---|---|---|---|")
    bsets = info["b_M_system"]["sets"]
    for i in range(NM):
        say(f"| {matches[i]['match']} | " + " | ".join(f"{keep[i,j]/len(scen):.0%}" for j in range(3)) + f" | {''.join(SIGNS[list(bsets[i])])} |")
    say("")

    say("## Var modellen är svagast")
    say("- Sannolikheterna: marknadsodds utan egna justeringar. Mest träffsäkra för toppligor, svagare för Championship där marginalen är högre.")
    say("- Medvinnarmodellen: streck + en blandning med två folkgrupper styrd av kappa. Den ger fler medvinnare på favorittunga rader, men också på extrema skrällrader (U-form). "
        "Det går inte att undvika: en multiplikator som bara ökar med antalet favoriter skulle ge favoriterna högre streck än de faktiskt har. "
        "Kappa är vald, inte skattad på historiska vinnarantal. Det är modellens största enskilda osäkerhet för nivån på 13-rättsutdelningen.")
    say("- Slutomsättning och jackpottolkning är antaganden. Se känslighetstabellerna: de flyttar nivån på EV mer än de flyttar *vilka* tecken som är bäst.")
    say("- Omfördelningsreglerna A (tom vinstgrupp) och B (lägre grupp får inte ge mer än högre) ingår inte. 15-kronorsregeln ingår.")
    say("- M-systemsoptimeringen är lokalsökning, inte en bevisat global optimering. (a) är exakt optimal för den givna EV-tensorn.")
    say("- Streckningen ändras fram till spelstopp, och de sena spelarna är oftare system- och andelsspelare.")
    (outdir / "rapport.md").write_text("\n".join(rep) + "\n")
    print(f"\nRapport: {outdir/'rapport.md'}")


if __name__ == "__main__":
    main()
