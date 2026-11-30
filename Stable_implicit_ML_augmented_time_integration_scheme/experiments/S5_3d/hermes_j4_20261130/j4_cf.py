"""j4_cf.py -- J4a closed-form tasks (TO_LANE_012 A4 steps 1 and 3, A5).  CPU only, numpy only.  Nothing is trained.

Every fit is the recipe of LIN (lin_fit.py / t1_geom Q8) except for the change of its task: c = s_k (W x), least squares
on 20,000 seeded points per record (default_rng([20261124, i]), i = lin_fit's record index: j4_data.seed_index), fit
records = the fit steps (n % 5 != 0) of the FIT cases, record weight 1/|e|_S^2.  Data: the prepared memmaps (x19
float32: d_k / max|d_k|, d_(k-1) / max|d_k|, (u - u_n) / max, conductivity, wave speeds; t = e / max|d_k| float64).

ONE pass over the fit records builds, per record, the Gram matrix of a superset of feature columns (d_k, d_(k-1) at
offsets 0, +-1, +-2, +-3, +-4, +-8 per axis; u^(k) - u_s and d_(k-2) at 0, +-1, +-4, +-8) at the sampled points; every
task's normal equations are a sub-block of it with per-record factors (input scale, output scale, weight).  I-L4 (950
product features) has its own Gram.  L-L3 / L-L4 (reweighted least squares) keep the 190 x 190 Gram of each record.
Scoring (sets V and H): the same Gram on the FULL field gives |e - s W x|_S^2 for any W exactly (quadratic form), and
with every channel high-pass filtered (|m| > N/4) the high-wavenumber part of e - c (the filter commutes with the
shifts).  A-F, A-AA and I-L4 are applied directly.
sigma (the rule that gave 0.0747... for LIN = rms of e / (output scale) per field over the fit records and cells) is
refitted per task; a linear fit absorbs it (W = W_1 / sigma), so r does not depend on it; it is stored with W.
Condition number of every normal matrix reported; above 1e10 the system is solved by SVD (lstsq) and flagged.

    python j4_cf.py identity --src RUN=first ... --data D --lin LINDIR --out O [--workers n]
    python j4_cf.py fit      --src ... --data D --out O [--workers n] [--max-records n]
    python j4_cf.py score    --src ... --out O [--workers n] [--max-records n]
Writes only under --out: W/<task>.npz, fit_info.json, rec_extras.csv, rec/<task>.csv, score_parts/, tasks.json."""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_data as JD  # noqa: E402

TG = JC.TG
N_PTS, SEED = 20000, 20261124
DELTA = 0.02
COND_MAX = 1e10
IDENT = {"TGVk0p252_64": 0.0632, "KHk0p0336_64": 0.0939}      # FROM_LANE_002_J1_lin_summary: LIN_b, band 0.6-1, first
IDENT_TOL = 5e-5                                               # equal to 3 digits
NE_TOL = 1e-8


def say(m):
    JC.say("j4_cf", m)


# ------------------------------------------------------------------------------------------------ feature columns
def offs_of(vals):
    return [(None, 0)] + [(ax, s * v) for ax in TG.AXES for v in vals for s in (1, -1)]


OFF19 = offs_of((1, 4, 8))
assert OFF19 == TG.offsets()
ALL31 = OFF19 + [(ax, s * v) for ax in TG.AXES for v in (2, 3) for s in (1, -1)]
COLS = [(g, o) for g in range(10) for o in ALL31] + [(g, o) for g in range(10, 20) for o in OFF19]
CIDX = {c: i for i, c in enumerate(COLS)}
NCOL = len(COLS)                                              # 500
N_BASE = 10 * len(ALL31) + 5 * len(OFF19)                     # 405: the columns that need no d_(k-2)
D_CH, DP_CH, DU_CH, DM2_CH = range(0, 5), range(5, 10), range(10, 15), range(15, 20)


def cols(chs, offs):
    return np.array([CIDX[(g, o)] for g in chs for o in offs], np.int64)


L5COLS = cols(range(10), OFF19)                               # LIN's 190 features in t1_geom's order (g * 19 + offset)


def feats(F, P, ncol=NCOL):
    """(len(P), ncol): F[g](i + o e_ax) (periodic) at the flat points P for the superset columns (t1_geom.feats_at)"""
    n = F.shape[1:]
    ii = np.unravel_index(P, n)
    X = np.empty((len(P), ncol))
    for off in ALL31:
        ax, o = off
        jj = ii if ax is None else tuple(((ii[a] + o) % n[a]) if a == ax else ii[a] for a in range(3))
        v = F[(slice(None),) + jj]
        for g in range(F.shape[0]):
            c = CIDX.get((g, off))
            if c is not None and c < ncol:
                X[:, c] = v[g]
    return X


_GRP = {}


def _groups(ncol):
    """per channel: (its column indices, their offsets as integer 3-vectors)"""
    if ncol not in _GRP:
        out = {}
        for i, (g, (ax, o)) in enumerate(COLS[:ncol]):
            v = [0, 0, 0]
            if ax is not None:
                v[ax] = o
            out.setdefault(g, ([], []))
            out[g][0].append(i)
            out[g][1].append(v)
        _GRP[ncol] = {g: (np.array(a), np.array(b)) for g, (a, b) in out.items()}
    return _GRP[ncol]


def gram_full(F, e, ncol):
    """the FULL-field Gram of the superset columns, exactly, by the correlation theorem (no 262,144 x ncol matrix):
    sum_i F_g(i + o1) F_h(i + o2) = C_gh(o2 - o1), C_gh = irfftn(conj(F^_g) F^_h); the same with every field high-pass
    filtered (|m| > N/4 and |m| > N/8: the mask multiplies the product).  -> S, Xe (5, ncol), [(S_hw, Xe_hw) per cut]"""
    n = F.shape[1:]
    grp = _groups(ncol)
    Fh, Eh = np.fft.rfftn(F, axes=(1, 2, 3)), np.fft.rfftn(e, axes=(1, 2, 3))
    mks = [JC.hw_mask(n, c)[..., :n[2] // 2 + 1] for c in JC.HW_CUTS]
    S, Xe = np.zeros((ncol, ncol)), np.zeros((e.shape[0], ncol))
    H = [(np.zeros((ncol, ncol)), np.zeros((e.shape[0], ncol))) for _ in mks]
    gs = sorted(grp)
    for i, g in enumerate(gs):
        ia, oa = grp[g]
        for h in gs[i:]:
            ib, ob = grp[h]
            pr = np.conj(Fh[g]) * Fh[h]
            lag = ob[None, :, :] - oa[:, None, :]
            ix = tuple(lag[..., d] % n[d] for d in range(3))
            for dst, q in [(S, pr)] + [(H[j][0], pr * mk) for j, mk in enumerate(mks)]:
                blk = np.fft.irfftn(q, s=n, axes=(0, 1, 2))[ix]
                dst[np.ix_(ia, ib)] = blk
                dst[np.ix_(ib, ia)] = blk.T
        ix = tuple(oa[:, d] % n[d] for d in range(3))
        for f in range(e.shape[0]):
            pr = np.conj(Eh[f]) * Fh[g]
            Xe[f, ia] = np.fft.irfftn(pr, s=n, axes=(0, 1, 2))[ix]
            for j, mk in enumerate(mks):
                H[j][1][f, ia] = np.fft.irfftn(pr * mk, s=n, axes=(0, 1, 2))[ix]
    return S, Xe, H


def shifted(F, g, off):
    ax, o = off
    return F[g] if ax is None else np.roll(F[g], -o, axis=ax)


# ------------------------------------------------------------------------------------------------ tasks
def _fit(cases=JC.FIT5, its=("first", "later")):
    return lambda r: r["set"] == "fit" and r["case"] in cases and r["iteration"] in its


def _tercile(edges, j):
    return lambda r: int(np.searchsorted(edges, r["c4"][j], side="right"))


def _g1(r):
    q = JC.qtilde(r)
    for i, (lo, hi) in enumerate(((0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, math.inf))):
        if lo <= q < hi:
            return i
    return None


def tasks(recs, part):
    """the closed-form tasks: name, block, ref, cols | cols_f, a_in, s_out, wt, fit, nb / binf, feats, report"""
    L5 = cols(range(10), OFF19)
    T = []

    def add(name, block, ref, c, **kw):
        t = dict(name=name, block=block, ref=ref, cols=c, a_in="max", s_out="max", wt="e", fit=_fit(), nb=1, binf=None,
                 report=None, alias_of=None, note="")
        t.update(kw)
        t["feats"] = int(kw.get("feats", len(c) if c is not None else 0))
        T.append(t)
        return t
    add("LIN4b", "-", "LIN5", L5, fit=_fit(JC.FIT4), note="the recipe of lin_fit fit b on the four old FIT cases")
    add("LIN5", "-", None, L5)
    for nm, bl in (("I-L2", "I"), ("A-L3", "A"), ("S-L1", "S"), ("L-L1", "L")):
        add(nm, bl, None, L5, alias_of="LIN5", note="= LIN5 (reference of its block)")
    add("I-L1", "I", "I-L2", cols(D_CH, OFF19))
    add("I-L3", "I", "I-L2", cols(range(15), OFF19))
    add("I-L4", "I", "I-L2", L5, prod=True, feats=950)
    has = lambda r: r["rid"] in part and r["iteration"] == "later"                       # noqa: E731
    add("I-L5", "I", "I-L2", cols(list(range(10)) + list(DM2_CH), OFF19),
        fit=lambda r: _fit()(r) and has(r), only=has,
        note="later records whose step also holds the record of iteration k - 1 (d_(k-2) = its d_(k-1))")
    fitr = [r for r in recs if _fit()(r)]
    add("I-G1", "I", "I-L2", L5, nb=4, binf=_g1, feats=190, bins="q~_k: 0.4-0.6, 0.6-0.8, 0.8-0.95, >= 0.95")
    add("I-G2", "I", "I-L2", L5, nb=2, binf=lambda r: 0 if r["iteration"] == "first" else 1, bins="first / later")
    for nm, j, what in (("I-G3", 1, "log10 CFL_chi"), ("I-G4", 2, "log10 CFL_a"), ("I-G5", 0, "log10 dt_s")):
        ed = np.percentile([r["c4"][j] for r in fitr], [100.0 / 3, 200.0 / 3]) if fitr else np.zeros(2)
        add(nm, "I", "I-L2", L5, nb=3, binf=_tercile(ed, j), bins="%s terciles of the fit records, edges %s" % (what, ed.tolist()))
    for nm, vals in (("A-L0", ()), ("A-L1", (1,)), ("A-L2", (1, 4)), ("A-L4", (1, 2, 4, 8)), ("A-L5", (1, 2, 3, 4))):
        add(nm, "A", "A-L3", cols(range(10), offs_of(vals)), offs=offs_of(vals))
    add("A-L6", "A", "A-L3", None, cols_f=[cols([f, 5 + f], OFF19) for f in range(5)], feats=38,
        note="38 features per field (own field only)")
    add("S-L2", "S", "S-L1", L5, a_in="rms", s_out="rms")
    add("S-L3", "S", "S-L1", L5, a_in="S", s_out="S")
    add("S-L4", "S", "S-L1", L5, s_out="max_g")
    add("L-L2", "L", "L-L1", L5, wt="E")
    add("L-L3", "L", "L-L1", L5, irls="log")
    add("L-L4", "L", "L-L1", L5, irls="sav")
    for c in JC.FIT5:
        add("D-L1-%s" % c, "D", "LIN5", L5, fit=_fit([x for x in JC.FIT5 if x != c]), report=dict(cases=[c], sets=["V"]),
            note="LIN5 leaving %s out, scored on it (its V steps)" % c)
    add("D-L2tgv", "D", "LIN5", L5, fit=_fit(JC.TGV_FIT), report=dict(cases=["KHr_64", "KHk0p0336_64"]),
        note="fit on the Taylor-Green FIT cases, scored on the Kelvin-Helmholtz cases")
    add("D-L2kh", "D", "LIN5", L5, fit=_fit(JC.KH_FIT), report=dict(cases=list(JC.TGV_FIT) + ["TGVk0p252_64"]),
        note="fit on the Kelvin-Helmholtz FIT case, scored on the Taylor-Green cases")
    rids = [r["rid"] for r in fitr]
    for pct in (10, 25, 50):
        for j in range(3):
            rng = np.random.default_rng([SEED, pct, j])
            sub = set(rng.choice(len(rids), size=max(1, int(round(pct / 100.0 * len(rids)))), replace=False).tolist())
            keep = {rids[i] for i in sub}
            add("D-L3-%d-%d" % (pct, j), "D", "LIN5", L5, fit=lambda r, keep=keep: r["rid"] in keep,
                report=dict(sets=["H"]), note="LIN5 on %d %% of the fit records, random subset %d" % (pct, j))
    add("D-L3-100", "D", "LIN5", L5, alias_of="LIN5", report=dict(sets=["H"]), note="= LIN5 (100 %: one fit)")
    add("D-L4first", "D", "LIN5", L5, fit=_fit(its=("first",)), note="fit on first gate-open records only")
    add("D-L4later", "D", "LIN5", L5, fit=_fit(its=("later",)), note="fit on later records only")
    add("A-F", "A", "A-L3", None, direct="F", note="no fit: c = -q_k / (1 + q_k) d_k")
    add("A-AA", "A", "A-L3", None, direct="AA", note="no fit: Anderson depth 1 (t1_geom Q7)")
    return T


def keys_of(t, r):
    """the accumulation keys of record r for task t ([] = not a fit record of t)"""
    if t.get("alias_of") or t.get("direct") or t.get("irls") or not t["fit"](r):
        return []
    if t["binf"] is None:
        return [t["name"]]
    b = t["binf"](r)
    return [] if b is None else ["%s#%d" % (t["name"], b)]


def scales(r, rms):
    """per-record factors: input (the stored channels are d / max|d_k|) and output scale per field, per mode"""
    sd, w, nd = r["sd"], r["w"], r["nd"]
    return dict(a=dict(max=np.ones(5), rms=sd / rms, S=w * sd / nd),
                s=dict(max=sd, rms=rms, S=nd / w, max_g=sd * JC.g_of(r["q_k"])))


def a_cols(c, a5):
    """the input factor of each column: channels d_k / d_(k-1) / d_(k-2) carry the factor of their field"""
    g = np.array([COLS[i][0] for i in c])
    return np.where((g < 10) | (g >= 15), a5[g % 5], 1.0)


# ------------------------------------------------------------------------------------------------ workers
G = {}


def _init(specs, shm, part, seeds, tlist, wts, keep=False):
    G.update(store=JD.open_store(JD.parse_sources(specs), shm), part=part, seeds=seeds, T=tlist, W=wts, keep=keep)


def _fields(r):
    """F (20, ...) float64 channels (d, d_prev, u - u_s, d_(k-2), all as stored: over max|d_k| resp. their own max), e, x19"""
    x19, t = G["store"].fetch([r])
    x = np.asarray(x19[0], np.float64)
    sd = r["sd"]
    e = np.asarray(t[0], np.float64) * sd[:, None, None, None]
    F = np.zeros((20,) + x.shape[1:])
    F[:15] = x[:15]
    p = G["part"].get(r["rid"])
    if p is not None:
        xp, _ = G["store"].fetch([p])
        F[15:] = np.asarray(xp[0][5:10], np.float64) * (p["sd"] / sd)[:, None, None, None]
    rms = sd * np.sqrt(np.mean(x[:5].reshape(5, -1) ** 2, axis=1))
    return F, e, x, rms, p is not None


def _ne_check(r, E2):
    if not abs(math.sqrt(E2) / r["ne"] - 1.0) <= NE_TOL:
        raise RuntimeError("j4_cf: |e|_S of %s from the memmap %.12g vs the prep csv %.12g (consistency STOP)" % (
            r["rid"], math.sqrt(E2), r["ne"]))


def fit_chunk(chunk):
    acc, irls, extras, t0 = {}, [], [], time.time()
    for r in chunk:
        F, e, x, rms, hasp = _fields(r)
        w2 = r["w"] ** 2
        ef = e.reshape(5, -1)
        e2f = np.einsum("fi,fi->f", ef, ef)
        E2 = float(np.sum(w2 * e2f))
        _ne_check(r, E2)
        rng = np.random.default_rng([SEED, G["seeds"][r["rid"]]])
        P = rng.choice(ef.shape[1], size=min(N_PTS, ef.shape[1]), replace=False)
        X = feats(F, P)
        S = X.T @ X
        eP = ef[:, P]
        Xe = eP @ X
        sc = scales(r, rms)
        extras.append(dict(rid=r["rid"], **{"rms%d" % i: float(rms[i]) for i in range(5)}))
        for t in G["T"]:
            for key in keys_of(t, r):
                a5, s = sc["a"][t["a_in"]], sc["s"][t["s_out"]]
                wt = (1.0 / E2) if t["wt"] == "e" else (min(1.0, max(r["q_k"], 1e-2)) / r["nd"] ** 2)
                if key not in acc:
                    nf = t["feats"]
                    acc[key] = [np.zeros((5, nf, nf)), np.zeros((5, nf)), 0, np.zeros(5), 0.0]
                A = acc[key]
                if t.get("prod"):
                    m = np.concatenate([np.ones((len(P), 1)), x[15:19].reshape(4, -1)[:, P].T], axis=1)     # 1, kappa, v
                    Xp = (X[:, t["cols"]][:, None, :] * m[:, :, None]).reshape(len(P), -1)
                    Sp, Xep = Xp.T @ Xp, eP @ Xp
                    A[0] += (wt * w2 * s * s)[:, None, None] * Sp[None]
                    A[1] += (wt * w2 * s)[:, None] * Xep
                else:
                    for f in range(5):
                        c = t["cols"] if t.get("cols_f") is None else t["cols_f"][f]
                        ac = a_cols(c, a5)
                        A[0][f] += (wt * w2[f] * s[f] ** 2) * (ac[:, None] * S[np.ix_(c, c)] * ac[None, :])
                        A[1][f] += (wt * w2[f] * s[f]) * (ac * Xe[f, c])
                A[2] += 1
                A[3] += e2f / (s * s)
                A[4] += float(ef.shape[1])
        if G["keep"] and _fit()(r):                      # the LIN5 fit set: kept per record for L-L3 / L-L4
            c = L5COLS
            irls.append(dict(rid=r["rid"], G=S[np.ix_(c, c)], Xe=Xe[:, c], e2P=np.einsum("fi,fi->f", eP, eP), w2=w2,
                             s=r["sd"], qhat=r["qhat"]))
    return acc, irls, extras, time.time() - t0


def quad_res(t, W, sc, S, Xe, e2f):
    """per field sum_i (e_f - s_f (W_f x))^2 from the full-field Gram (5,)"""
    a5, s = sc["a"][t["a_in"]], sc["s"][t["s_out"]]
    out = np.empty(5)
    for f in range(5):
        c = t["cols"] if t.get("cols_f") is None else t["cols_f"][f]
        v = W[f] * a_cols(c, a5)
        out[f] = e2f[f] - 2.0 * s[f] * float(v @ Xe[f, c]) + s[f] ** 2 * float(v @ S[np.ix_(c, c)] @ v)
    return np.maximum(out, 0.0)


def apply_direct(t, W, sc, F, x=None):
    """c = s (W x) on the full field (the direct path: I-L4, the tests' cross-check of quad_res)"""
    a5, s = sc["a"][t["a_in"]], sc["s"][t["s_out"]]
    c = np.zeros((5,) + F.shape[1:])
    mult = [None] if not t.get("prod") else [None] + [x[15 + i] for i in range(4)]
    if t.get("cols_f") is None:                          # one sweep of the shifted fields for the five outputs
        cc = t["cols"]
        ac = a_cols(cc, a5)
        for j, ci in enumerate(cc):
            xs = shifted(F, *COLS[ci])
            for mi, m in enumerate(mult):
                xm = xs if m is None else xs * m
                c += (W[:, mi * len(cc) + j] * ac[j])[:, None, None, None] * xm[None]
        return s[:, None, None, None] * c
    for f in range(5):
        cc = t["cols_f"][f]
        ac = a_cols(cc, a5)
        for j, ci in enumerate(cc):
            c[f] += (W[f, j] * ac[j]) * shifted(F, *COLS[ci])
    return s[:, None, None, None] * c


def _out(res, reshs, e2f, w2):
    """[r, share above N/4 (total, 5 fields), share above N/8 (total, 5 fields)]"""
    with np.errstate(invalid="ignore", divide="ignore"):
        out = [math.sqrt(float(np.sum(w2 * res)) / float(np.sum(w2 * e2f)))]
        for resh in reshs:
            out += [float(np.sum(w2 * resh) / np.sum(w2 * res))] + (resh / res).tolist()
        return out


def score_chunk(chunk):
    out = []
    for r in chunk:
        F, e, x, rms, hasp = _fields(r)
        w2 = r["w"] ** 2
        ncol = NCOL if hasp else N_BASE
        nch = 20 if hasp else 15
        ef = e.reshape(5, -1)
        e2f = np.einsum("fi,fi->f", ef, ef)
        _ne_check(r, float(np.sum(w2 * e2f)))
        S, Xe, H = gram_full(F[:nch], e, ncol)
        e2hs = []
        for cut in JC.HW_CUTS:
            ehf = JC.hw_filter(e, cut).reshape(5, -1)
            e2hs.append(np.einsum("fi,fi->f", ehf, ehf))
        sc = scales(r, rms)
        o = dict(rid=r["rid"], hwe=sum(([float(np.sum(w2 * e2h) / np.sum(w2 * e2f))] + (e2h / e2f).tolist() for e2h in e2hs),
                                       []), tasks={})
        d, dp = F[0:5] * r["sd"][:, None, None, None], F[5:10] * r["sd"][:, None, None, None]
        for t in G["T"]:
            if t.get("alias_of"):
                continue
            nm = t["name"]
            if t.get("direct"):
                if t["direct"] == "F":
                    q = r["q_k"]
                    c = (-q / (1.0 + q)) * d if math.isfinite(q) else None
                else:
                    Dd = d - dp
                    c = -(TG.ip(d, Dd, r["w"]) / TG.ip(Dd, Dd, r["w"])) * d
            elif t.get("prod"):
                c = apply_direct(t, G["W"][nm][0], sc, F, x)
            else:
                if t.get("only") is not None and not t["only"](r):
                    continue
                b = 0 if t["binf"] is None else t["binf"](r)
                W = None if b is None else G["W"][nm][b]
                if W is None:
                    continue
                o["tasks"][nm] = _out(quad_res(t, W, sc, S, Xe, e2f),
                                      [quad_res(t, W, sc, H[j][0], H[j][1], e2hs[j]) for j in range(len(H))], e2f, w2)
                continue
            if c is None:
                continue
            res = (e - c).reshape(5, -1)
            rh = [JC.hw_filter(e - c, cut).reshape(5, -1) for cut in JC.HW_CUTS]
            o["tasks"][nm] = _out(np.einsum("fi,fi->f", res, res), [np.einsum("fi,fi->f", x_, x_) for x_ in rh], e2f, w2)
        out.append(o)
    return out


# ------------------------------------------------------------------------------------------------ solves
def solve(A, b):
    """(W, cond per field, svd used): np.linalg.solve; cond > 1e10 (or singular) -> SVD least squares"""
    W, cd, svd = np.zeros(b.shape), [], False
    for f in range(b.shape[0]):
        c = float(np.linalg.cond(A[f]))
        cd.append(c)
        if math.isfinite(c) and c <= COND_MAX:
            try:
                W[f] = np.linalg.solve(A[f], b[f])
                continue
            except np.linalg.LinAlgError:
                pass
        W[f] = np.linalg.lstsq(A[f], b[f], rcond=None)[0]
        svd = True
    return W, cd, svd


def irls(st, W0, mode, delta=DELTA, iters=15, tol=1e-4):
    """L-L3 / L-L4: reweighted least squares from W0 (sigma 1 convention, c = max|d_k| (W x)).  r of a record = the
    ratio on its 20,000 sampled points.  weight = 1 / ((r^2 + delta^2) |e|^2) [/ ln(1/qhat_c) for 'sav'], r of the
    previous iterate; L after every iteration; if L rises the step between iterates is halved (logged)."""
    Gs = np.stack([x["G"] for x in st])
    Xe = np.stack([x["Xe"] for x in st])
    e2P = np.stack([x["e2P"] for x in st])
    w2 = np.stack([x["w2"] for x in st])
    s = np.stack([x["s"] for x in st])
    E2 = np.sum(w2 * e2P, axis=1)
    lq = np.log(1.0 / np.clip(np.array([x["qhat"] for x in st]), JC.QCLIP[0], JC.QCLIP[1])) if mode == "sav" else 1.0

    def r2_of(W):
        quad = np.einsum("fi,rij,fj->rf", W, Gs, W)
        lin = np.einsum("fi,rfi->rf", W, Xe)
        return np.maximum(np.sum(w2 * (e2P - 2.0 * s * lin + s * s * quad), axis=1), 0.0) / E2

    def L_of(W):
        return float(np.mean(0.5 * np.log(r2_of(W) + delta ** 2) / lq))
    W, L, log = W0, L_of(W0), []
    log.append(dict(it=0, L=L, halvings=0))
    for it in range(1, iters + 1):
        om = 1.0 / ((r2_of(W) + delta ** 2) * E2 * lq)
        A = np.einsum("rf,rij->fij", om[:, None] * w2 * s * s, Gs)
        b = np.einsum("rf,rfi->fi", om[:, None] * w2 * s, Xe)
        Wls, cd, svd = solve(A, b)
        step, hv = 1.0, 0
        cand = Wls
        Lc = L_of(cand)
        while Lc > L and hv < 12:
            step, hv = step / 2.0, hv + 1
            cand = W + step * (Wls - W)
            Lc = L_of(cand)
        log.append(dict(it=it, L=Lc, halvings=hv, step=step, cond_max=max(cd), svd=svd))
        dL, W, L = abs(Lc - L), cand, Lc
        if dL < tol:
            break
    return W, log


# ------------------------------------------------------------------------------------------------ driver pieces
def _pool(a, specs, part, seeds, T, W, keep=False):
    args = (specs, a.shm, part, seeds, T, W, keep)
    if a.workers > 0:
        import multiprocessing as mp
        return mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=args)
    _init(*args)
    return None


def _imap(pool, fn, chunks):
    return pool.imap_unordered(fn, chunks) if pool is not None else map(fn, chunks)


def _chunks(v, n):
    return [v[i:i + n] for i in range(0, len(v), n)]


def _thin(v, n):
    if not n or len(v) <= n:
        return v
    return [v[i] for i in np.linspace(0, len(v) - 1, n).astype(int).tolist()]


def _strip(T):
    """the task list as sent to the workers / compared between fit and score"""
    return T


def fit_all(a, recs, part, T, sigma_fix=None, only=None):
    """one pass over the fit records -> {task: dict(W (nb, 5, nf), sigma, info)}"""
    seeds = JD.seed_index(a.data)
    Tw = [t for t in T if only is None or t["name"] in only]
    fitr = [r for r in recs if any(keys_of(t, r) for t in Tw) or (only is None and _fit()(r))]
    fitr = _thin(fitr, a.max_records)
    miss = [r["rid"] for r in fitr if r["rid"] not in seeds]
    if miss:
        raise SystemExit("j4_cf: %d fit records not in %s/record_index.csv (e.g. %s): STOP" % (len(miss), a.data, miss[:3]))
    say("fit pass: %d records, %d tasks, %d workers" % (len(fitr), len(Tw), a.workers))
    pool = _pool(a, a.src, part, seeds, Tw, None, keep=only is None)
    acc, st, extras, t0, cpu = {}, [], [], time.time(), 0.0
    try:
        for i, (ac, ir, ex, dt) in enumerate(_imap(pool, fit_chunk, _chunks(fitr, 24))):
            for k, v in ac.items():
                if k not in acc:
                    acc[k] = v
                else:
                    for j in range(5):
                        acc[k][j] += v[j]
            st += ir
            extras += ex
            cpu += dt
            if i % 10 == 0:
                say("fit pass: chunk %d (%.0f s)" % (i, time.time() - t0))
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    out = {}
    for t in Tw:
        if t.get("alias_of") or t.get("direct") or t.get("irls"):
            continue
        Ws, info = [], dict(bins=[])
        for b in range(t["nb"]):
            key = t["name"] if t["binf"] is None else "%s#%d" % (t["name"], b)
            if key not in acc:
                Ws.append(None)
                info["bins"].append(dict(bin=b, n_records=0))
                continue
            A, bb, n, ss, nc = acc[key]
            W1, cd, svd = solve(A, bb)
            sig = np.sqrt(ss / nc) if (sigma_fix is None or t["name"] != "LIN4b") else np.asarray(sigma_fix, np.float64)
            Ws.append((W1 / sig[:, None], sig))
            info["bins"].append(dict(bin=b, n_records=n, cond=cd, cond_max=max(cd), svd=svd, sigma=sig.tolist()))
        out[t["name"]] = dict(W=Ws, info=info)
    if only is None:
        st.sort(key=lambda x: x["rid"])
        W5, s5 = out["LIN5"]["W"][0]
        for t in Tw:
            if t.get("irls") and st:
                W1, log = irls(st, W5 * s5[:, None], t["irls"])
                out[t["name"]] = dict(W=[(W1 / s5[:, None], s5)], info=dict(bins=[dict(bin=0, n_records=len(st),
                                      sigma=s5.tolist())], irls=log, irls_r="r on the 20,000 sampled points per record"))
                say("%s: L per iteration %s; halvings %s" % (t["name"], ["%.5f" % x["L"] for x in log],
                                                           [x["halvings"] for x in log]))
    say("fit pass done: %.0f s wall, %.0f s CPU, %d records kept for L-L3 / L-L4" % (time.time() - t0, cpu, len(st)))
    return out, extras, fitr


def save_fits(out_dir, T, fits, extras, recs, fitr):
    os.makedirs(os.path.join(out_dir, "W"), exist_ok=True)
    info = {}
    for t in T:
        f = fits.get(t["name"])
        if f is None:
            continue
        nb = t["nb"]
        nf = t["feats"]
        W = np.full((nb, 5, nf), np.nan)
        sig = np.full((nb, 5), np.nan)
        for b, x in enumerate(f["W"]):
            if x is not None:
                W[b], sig[b] = x
        offs = t.get("offs") or (OFF19 if (t["cols"] is not None and len(t["cols"]) == 190 and not t.get("prod")) else None)
        np.savez(os.path.join(out_dir, "W", "%s.npz" % t["name"]), W=W, sigma=sig,
                 offs=np.array([[-1 if ax is None else ax, o] for ax, o in (offs or [])], np.int64),
                 a_in=t["a_in"], s_out=t["s_out"])
        info[t["name"]] = dict(f["info"], features=nf, block=t["block"], note=t["note"], bins_def=t.get("bins"),
                               a_in=t["a_in"], s_out=t["s_out"], weight=t["wt"])
    allr = recs
    info["_records"] = dict(n_fit_pass=len(fitr), piece_flag_nonzero=sum(1 for r in allr if r["e3"][1] != 0.0),
                            log2_dt_over_dts_nonzero=sum(1 for r in allr if r["e3"][2] != 0.0), n_all=len(allr),
                            qtilde_below_0p4=sum(1 for r in allr if JC.qtilde(r) < 0.4),
                            qtilde_below_0p4_fit=sum(1 for r in fitr if JC.qtilde(r) < 0.4))
    JC.wjson(os.path.join(out_dir, "fit_info.json"), info)
    if extras:
        JC.write_csv(os.path.join(out_dir, "rec_extras.csv"), sorted(extras, key=lambda x: x["rid"]))


def load_fits(out_dir, T):
    """{task: [W_1 (5, nf) per bin or None]} in the sigma-1 convention the workers apply (W sigma)"""
    out = {}
    for t in T:
        p = os.path.join(out_dir, "W", "%s.npz" % t["name"])
        if t.get("alias_of") or t.get("direct"):
            continue
        if not os.path.exists(p):
            raise SystemExit("j4_cf score: %s missing (run fit first)" % p)
        z = np.load(p)
        out[t["name"]] = [None if not np.all(np.isfinite(z["W"][b])) else z["W"][b] * z["sigma"][b][:, None]
                          for b in range(z["W"].shape[0])]
    return out


def score_all(a, recs, part, T, Wd, tag, want=None):
    """every task on the V and H records (optionally a subset `want(rec)`), resumable by chunk; -> {rid: result}"""
    sr = [r for r in recs if r["set"] in ("V", "H") and (want is None or want(r))]
    sr = _thin(sr, a.max_records)
    h = hashlib.sha256()
    for k in sorted(Wd):
        for W in Wd[k]:
            h.update(k.encode())
            h.update(b"-" if W is None else np.ascontiguousarray(W).tobytes())
    pd_ = os.path.join(a.out, "score_parts", "%s_%s" % (tag, h.hexdigest()[:10]))
    os.makedirs(pd_, exist_ok=True)
    chunks = _chunks(sr, 8)
    todo = [(i, c) for i, c in enumerate(chunks) if not os.path.exists(os.path.join(pd_, "%05d.json" % i))]
    say("score pass: %d records (%d chunks, %d to do), %d workers" % (len(sr), len(chunks), len(todo), a.workers))
    if todo:
        pool = _pool(a, a.src, part, None, T, Wd)
        t0 = time.time()
        try:
            for j, (i, res) in enumerate(_imap(pool, _score_i, todo)):
                JC.wjson(os.path.join(pd_, "%05d.json" % i), res)
                if j % 20 == 0:
                    say("score pass: %d / %d chunks (%.0f s)" % (j + 1, len(todo), time.time() - t0))
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    res = {}
    for i in range(len(chunks)):
        for o in json.load(open(os.path.join(pd_, "%05d.json" % i))):
            res[o["rid"]] = o
    return sr, res


def _score_i(x):
    return x[0], score_chunk(x[1])


def rec_rows(sr, res, name):
    rows = []
    for r in sr:
        o = res[r["rid"]]
        v = o["tasks"].get(name)
        if v is None:
            continue
        row = dict(rid=r["rid"], case=r["case"], set=r["set"], iteration=r["iteration"], step=r["step"], k=r["k"],
                   q_k=r["q_k"], qhat=r["qhat"], r=v[0], hwl=v[1], hwe=o["hwe"][0], hwl8=v[7], hwe8=o["hwe"][6])
        for i in range(5):
            row["hwl_f%d" % i], row["hwe_f%d" % i] = v[2 + i], o["hwe"][1 + i]
            row["hwl8_f%d" % i], row["hwe8_f%d" % i] = v[8 + i], o["hwe"][7 + i]
        rows.append(row)
    return rows


def _universe(a, cases=None):
    src = JD.parse_sources(a.src)
    recs = JD.load(src, cases)
    return recs, JD.partners(recs)


def identity(a):
    """step 1 of J4a: fit b's recipe on the four old FIT cases must give 0.0632 / 0.0939 (H, band 0.6-1, first)"""
    recs, part = _universe(a, list(JC.FIT4) + list(JC.HSET))
    T = tasks(recs, part)
    z = np.load(os.path.join(a.lin, "lin_W.npz"))
    fits, _, fitr = fit_all(a, recs, part, T, sigma_fix=z["sigma"], only=("LIN4b",))
    W4, s4 = fits["LIN4b"]["W"][0]
    dW = float(np.max(np.abs(W4 - z["W_b"])))
    Wd = {"LIN4b": [W4 * s4[:, None]]}
    Ts = [t for t in T if t["name"] == "LIN4b"]
    want = lambda r: r["set"] == "H" and r["iteration"] == "first" and JC.band8(r["q_k"]) == "0.6-1"    # noqa: E731
    sr, res = score_all(a, recs, part, Ts, Wd, "identity", want)
    rows, ok = [], True
    lr = {}
    p = os.path.join(a.lin, "lin_records.csv")
    if os.path.exists(p):
        lr = {r["rid"]: JC.fnum(r["r_lin_b"]) for r in JC.read_csv(p)}
    for c, ref in IDENT.items():
        g = [r for r in sr if r["case"] == c]
        v = [res[r["rid"]]["tasks"]["LIN4b"][0] for r in g]
        md = float(np.median(v)) if v else math.nan
        dv = [abs(res[r["rid"]]["tasks"]["LIN4b"][0] - lr[r["rid"]]) for r in g if r["rid"] in lr]
        good = bool(v) and abs(md - ref) <= IDENT_TOL + 5e-5        # ref is given to 3 digits: |x - ref| < 1e-4
        ok = ok and good
        rows.append(dict(case=c, n=len(v), r_median=md, reference=ref, ok=good,
                         max_abs_dev_per_record_vs_lin_fit=(max(dv) if dv else None)))
        say("identity %s: n %d median r %.5f (reference %.4f) %s; max per-record dev vs lin_fit %s" % (
            c, len(v), md, ref, "OK" if good else "FAIL", ("%.2e" % max(dv)) if dv else "n/a"))
    JC.wjson(os.path.join(a.out, "identity.json"), dict(
        ok=ok, rows=rows, n_fit_records=len(fitr), max_abs_W_minus_lin_fit_W_b=dW, fit=fits["LIN4b"]["info"],
        rule="median r of the four-case fit (lin_fit fit b's recipe, memmap data) on H, first gate-open, band 0.6-1 equal "
             "to FROM_LANE_002's 0.0632 / 0.0939 to 3 digits (|x - ref| <= 1e-4)"))
    say("identity: %s (max |W - lin_fit W_b| = %.3e)" % ("OK" if ok else "FAILED: STOP", dW))
    return 0 if ok else 6


def fit(a):
    recs, part = _universe(a)
    T = tasks(recs, part)
    fits, extras, fitr = fit_all(a, recs, part, T)
    save_fits(a.out, T, fits, extras, recs, fitr)
    n5 = len({r["key"][:3] for r in recs if r["rid"] in part})
    JC.wjson(os.path.join(a.out, "tasks.json"), dict(
        tasks=[dict(name=t["name"], block=t["block"], ref=t["ref"], features=t["feats"], alias_of=t.get("alias_of"),
                    report=t.get("report"), note=t["note"], kind="closed form") for t in T],
        il5=dict(records_with_km1=len(part), steps_with_km1=n5,
                 fit_records=sum(1 for r in fitr if r["rid"] in part and r["iteration"] == "later"))))
    open(os.path.join(a.out, "FIT_DONE"), "w").write(time.strftime("%c") + "\n")
    return 0


def score(a):
    recs, part = _universe(a)
    T = tasks(recs, part)
    Wd = load_fits(a.out, T)
    sr, res = score_all(a, recs, part, T, Wd, "all")
    os.makedirs(os.path.join(a.out, "rec"), exist_ok=True)
    for t in T:
        rows = rec_rows(sr, res, t.get("alias_of") or t["name"])
        if rows:
            JC.write_csv(os.path.join(a.out, "rec", "%s.csv" % t["name"]), rows, JC.REC_COLS)
    nb = {}
    for t in T:
        if t["binf"] is not None:
            nb[t["name"]] = dict(scored_in_no_bin=sum(1 for r in sr if t["binf"](r) is None),
                                 scored_per_bin=[sum(1 for r in sr if t["binf"](r) == b) for b in range(t["nb"])])
    JC.wjson(os.path.join(a.out, "score_info.json"), dict(n_scored=len(sr), bins=nb))
    open(os.path.join(a.out, "SCORE_DONE"), "w").write(time.strftime("%c") + "\n")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("identity", "fit", "score"))
    p.add_argument("--src", action="append", required=True)
    p.add_argument("--data")
    p.add_argument("--lin")
    p.add_argument("--out", required=True)
    p.add_argument("--shm")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-records", type=int, default=0)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    return dict(identity=identity, fit=fit, score=score)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
