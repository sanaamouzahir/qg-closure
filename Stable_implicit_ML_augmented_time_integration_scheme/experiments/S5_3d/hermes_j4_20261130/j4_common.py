"""j4_common.py -- J4 (TO_LANE_012_FULL_LIST, 30 Nov 2026): roles, sets, bands, the A8 scoring and the A10 table.
Pure numpy, no jax at import.  New code beside hermes_night_20261129 (imported, never edited).

Roles (TO_LANE_012 A4; hn_common's table is NOT used: it seals TGVk0p8_64):
  FIT5    TGVL_64, TGVk0p1_64, TGVk0p2_64, KHr_64, TGVk0p8_64    steps n % 5 != 0 -> set 'fit', n % 5 == 0 -> set 'V'
  FIT4    the four old FIT cases (L-T4 and its pair, the identity of step 1)
  H       TGVk0p252_64, KHk0p0336_64                             every step -> set 'H' (whole cases held out)
  sealed  TGVk0p317_64, HIT*                                      never read
Bands of the record's plain rate q_k (A8): 0.2-0.4, 0.4-0.6, 0.6-1, >=1.
High-wavenumber share (FROM_LANE_011 item 6): |m| = Euclidean length of the integer wavevector, largest wavenumber
N/2; 'above half' = |m| > N/4, 'above a quarter' = |m| > N/8.
q~_k (FROM_LANE_011 item 7) = the stored gate rate = 10 ** c4[3]."""
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
HN = os.path.join(S5, "hermes_night_20261129")
for _d in (HN, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import hn_common as H  # noqa: E402  (say / read_csv / write_csv / fnum; its role table is not used)

TG = H.TG
FIT5 = ("TGVL_64", "TGVk0p1_64", "TGVk0p2_64", "KHr_64", "TGVk0p8_64")
FIT4 = FIT5[:4]
HSET = ("TGVk0p252_64", "KHk0p0336_64")
SEALED_EXACT = ("TGVk0p317_64",)
TGV_FIT = ("TGVL_64", "TGVk0p1_64", "TGVk0p2_64", "TGVk0p8_64")
KH_FIT = ("KHr_64",)
BANDS8 = (("0.2-0.4", 0.2, 0.4), ("0.4-0.6", 0.4, 0.6), ("0.6-1", 0.6, 1.0), (">=1", 1.0, math.inf))
VERDICT_BANDS = ("0.4-0.6", "0.6-1")     # TO_LANE_015: the verdict is given in 0.4-0.6 FIRST (primary), 0.6-1 second
QCLIP = (0.3, 0.95)
BOOT_N, BOOT_SEED = 1000, 20261130
say, read_csv, write_csv, fnum = H.say, H.read_csv, H.write_csv, H.fnum


def is_sealed(case):
    return case in SEALED_EXACT or case.startswith("HIT")


def role_of(case):
    if is_sealed(case):
        return "sealed"
    if case in FIT5:
        return "FIT"
    if case in HSET:
        return "H"
    raise SystemExit("j4: case %s is neither FIT, H nor sealed: STOP" % case)


def set_of(case, step):
    r = role_of(case)
    if r == "FIT":
        return "V" if int(step) % 5 == 0 else "fit"
    return r


def band8(q):
    if q is None or not math.isfinite(q):
        return None
    for name, lo, hi in BANDS8:
        if lo <= q < hi:
            return name
    return None


def qtilde(rec):
    return 10.0 ** float(rec["c4"][3])


def g_of(q):
    """S-L4 / S-T1: g_k = q_k / (1 + q_k), q_k clipped to [0.2, 2.5]"""
    q = min(2.5, max(0.2, float(q)))
    return q / (1.0 + q)


def sav_of(r, qhat):
    """A8: sav = ln(1/r) / ln(1/qhat_c), qhat_c = qhat clipped to [0.3, 0.95]"""
    if not (math.isfinite(r) and math.isfinite(qhat)) or r <= 0:
        return math.nan
    return math.log(1.0 / r) / math.log(1.0 / min(QCLIP[1], max(QCLIP[0], qhat)))


# ------------------------------------------------------------------------------------------------ high wavenumbers
_MASKS = {}


def hw_mask(shape, frac=0.5):
    """bool (nx, ny, nz): |m| > frac * (N / 2), m the integer wavevector (fftfreq * n), N = the largest grid size"""
    key = (tuple(shape), float(frac))
    if key not in _MASKS:
        ms = [np.fft.fftfreq(n) * n for n in shape]
        m2 = ms[0][:, None, None] ** 2 + ms[1][None, :, None] ** 2 + ms[2][None, None, :] ** 2
        _MASKS[key] = m2 > (frac * max(shape) / 2.0) ** 2
    return _MASKS[key]


def hw_filter(a, frac=0.5):
    """the part of a (C, nx, ny, nz) in the modes |m| > frac N/2 (real field back)"""
    return np.real(np.fft.ifftn(np.fft.fftn(a, axes=(1, 2, 3)) * hw_mask(a.shape[1:], frac)[None], axes=(1, 2, 3)))


def hw_shares(a, w, frac=0.5):
    """(per field (C,), total): share of sum_i a_f^2 (per field) and of |a|_S^2 (total) in the modes |m| > frac N/2"""
    A = np.fft.fftn(a, axes=(1, 2, 3))
    p = np.abs(A) ** 2
    tot = np.sum(p.reshape(p.shape[0], -1), axis=1)
    hi = np.sum((p * hw_mask(a.shape[1:], frac)[None]).reshape(p.shape[0], -1), axis=1)
    w2 = np.asarray(w, np.float64).reshape(-1) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return hi / tot, float(np.sum(w2 * hi) / np.sum(w2 * tot))


# ------------------------------------------------------------------------------------------------ A8 / A10
def boot_median(v, n=BOOT_N, seed=BOOT_SEED):
    """median and the 95 % interval of the median from n bootstrap resamples of the records (fixed seed)"""
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], np.float64)
    if v.size == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    md = np.median(v[rng.integers(0, v.size, size=(n, v.size))], axis=1)
    lo, hi = np.percentile(md, [2.5, 97.5])
    return float(np.median(v)), float(lo), float(hi)


def task_verdict(v_primary, v_second):
    """TO_LANE_015 change 2: a task is 'better' only if it is better in 0.4-0.6 AND not worse in 0.6-1"""
    if not v_primary:
        return ""
    if v_primary == "better":
        return "better" if v_second != "worse" else "same (better in 0.4-0.6 but worse in 0.6-1)"
    return v_primary


def verdict(lo, hi):
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return ""
    if hi < 0.9:
        return "better"
    if lo > 1.1:
        return "worse"
    return "same"


A10_COLS = ["block", "task", "kind", "tier", "features_or_parameters", "price_per_fire", "set", "case", "iteration", "band",
            "n", "r_median", "r_q25", "r_q75", "r_p90", "share_r_ge1", "sav_mean", "hw_share_left", "hw_share_e",
            "rho_median", "rho_lo", "rho_hi", "verdict", "step", "wall_s"]
K_BINS = ("all", "k=2", "k=3", "k>=4")       # TO_LANE_014 change 1: every row also split by the pass index of the record
EXTRA_COLS = ["k_bin", "verdict_task", "c_over_e_median", "hw_quarter_share_left", "hw_quarter_share_e", "reference", "n_rho", "verdict_note", "note",
              "val_mean_ln_r"] + \
             ["hw_share_left_f%d" % i for i in range(5)] + ["hw_share_e_f%d" % i for i in range(5)] + \
             ["hw_quarter_share_left_f%d" % i for i in range(5)] + ["hw_quarter_share_e_f%d" % i for i in range(5)]
HW_CUTS = (0.5, 0.25)          # TO_LANE_013 ruling 6: both cuts everywhere: |m| > N/4 (hw_share_*), |m| > N/8 (hw_quarter_*)
RESULT_COLS = A10_COLS + EXTRA_COLS
REC_COLS = ["rid", "case", "set", "iteration", "step", "k", "q_k", "qhat", "r", "hwl"] + ["hwl_f%d" % i for i in range(5)] + \
           ["hwe"] + ["hwe_f%d" % i for i in range(5)] + ["hwl8"] + ["hwl8_f%d" % i for i in range(5)] + \
           ["hwe8"] + ["hwe8_f%d" % i for i in range(5)] + ["c_over_e"]


def k_bin_of(k):
    k = int(k)
    return "k=2" if k == 2 else "k=3" if k == 3 else "k>=4" if k >= 4 else "k<2"


def _fin(v):
    return [x for x in v if x is not None and math.isfinite(x)]


def _med(v):
    v = _fin(v)
    return float(np.median(v)) if v else math.nan


def cell_rows(meta, recs, ref=None, cases=None, sets=("V", "H")):
    """the A10 rows of one task.  recs: per-record dicts (REC_COLS, floats); ref: {rid: r of the reference} or None;
    meta: block, task, kind, tier, features_or_parameters, price_per_fire, reference, step, wall_s.
    Per set (V, H) x case (each case, then 'pooled') x iteration (first, later) x k_bin (all, k=2, k=3, k>=4) x band:
    n, median / quartiles / p90 of r,
    share r >= 1, mean sav (not band >= 1), median hw shares (records' shares), rho = r / r_ref per record: median and
    95 % bootstrap interval; verdict only on H pooled first, bands 0.6-1 and 0.4-0.6 (A8)."""
    out = []
    for st in sets:
        g_s = [r for r in recs if r["set"] == st and math.isfinite(r["r"])]
        cs = sorted({r["case"] for r in g_s}) if cases is None else [c for c in cases if any(r["case"] == c for r in g_s)]
        for c in cs + ["pooled"]:
            g_c = g_s if c == "pooled" else [r for r in g_s if r["case"] == c]
            if c == "pooled" and cases is not None:
                g_c = [r for r in g_s if r["case"] in cases]
            for it in ("first", "later"):
                g_i = [r for r in g_c if r["iteration"] == it]
                for kb, b in [(kb_, b_) for kb_ in K_BINS for b_, _, _ in BANDS8]:
                    g = [r for r in g_i if band8(r["q_k"]) == b and (kb == "all" or k_bin_of(r["k"]) == kb)]
                    row = dict(meta, set=st, case=c, iteration=it, band=b, n=len(g), k_bin=kb)
                    if g:
                        rr = np.array([r["r"] for r in g])
                        q25, md, q75, p90 = np.percentile(rr, [25, 50, 75, 90])
                        row.update(r_median=float(md), r_q25=float(q25), r_q75=float(q75), r_p90=float(p90),
                                   share_r_ge1=float(np.mean(rr >= 1.0)), hw_share_left=_med([r.get("hwl") for r in g]),
                                   hw_share_e=_med([r.get("hwe") for r in g]))
                        ce = _fin([r.get("c_over_e") for r in g])
                        if ce:
                            row["c_over_e_median"] = float(np.median(ce))
                        row.update(hw_quarter_share_left=_med([r.get("hwl8") for r in g]),
                                   hw_quarter_share_e=_med([r.get("hwe8") for r in g]))
                        for i in range(5):
                            row["hw_share_left_f%d" % i] = _med([r.get("hwl_f%d" % i) for r in g])
                            row["hw_share_e_f%d" % i] = _med([r.get("hwe_f%d" % i) for r in g])
                            row["hw_quarter_share_left_f%d" % i] = _med([r.get("hwl8_f%d" % i) for r in g])
                            row["hw_quarter_share_e_f%d" % i] = _med([r.get("hwe8_f%d" % i) for r in g])
                        if b != ">=1":
                            sv = _fin([sav_of(r["r"], r["qhat"]) for r in g])
                            row["sav_mean"] = float(np.mean(sv)) if sv else math.nan
                        if ref is not None:
                            rho = [r["r"] / ref[r["rid"]] for r in g if ref.get(r["rid"]) and math.isfinite(ref[r["rid"]])]
                            md_, lo, hi = boot_median(rho)
                            row.update(rho_median=md_, rho_lo=lo, rho_hi=hi, n_rho=len(rho))
                            if st == "H" and c == "pooled" and it == "first" and b in VERDICT_BANDS:
                                row["verdict"] = verdict(lo, hi)
                                row["verdict_note"] = ("primary band (0.4-0.6)" if b == "0.4-0.6" else "second band (0.6-1)"
                                                       ) + ("" if kb == "all" else "; records of %s only" % kb)
                    out.append(row)
    for kb in K_BINS:                                    # the task's verdict, written on its primary-band row
        v = {r["band"]: r for r in out if r["set"] == "H" and r["case"] == "pooled" and r["iteration"] == "first"
             and r["k_bin"] == kb and r.get("verdict")}
        if "0.4-0.6" in v:
            v["0.4-0.6"]["verdict_task"] = task_verdict(v["0.4-0.6"]["verdict"], (v.get("0.6-1") or {}).get("verdict"))
    return out


def read_recs(p):
    """a per-record csv (REC_COLS) -> list of dicts with floats"""
    out = []
    for r in read_csv(p):
        o = dict(rid=r["rid"], case=r["case"], set=r["set"], iteration=r["iteration"])
        for k in REC_COLS[4:]:
            o[k] = fnum(r.get(k))
        out.append(o)
    return out


def wjson(p, o):
    import json
    t = p + ".tmp%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=_jd)
    os.replace(t, p)


def rjson(p, default=None):
    import json
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _jd(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
