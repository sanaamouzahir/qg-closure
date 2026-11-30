"""hn_common.py -- HERMES night 29 Nov 2026 (spec HERMES_training_spec_v4p1_20261129, config ens_config_v4p1.json).
Shared pure-numpy pieces: split, roles, bands, quartile tables.  No jax at import.

Roles (spec v4.1 section 3; config 'split'):
  FIT     TGVL_64, TGVk0p1_64, TGVk0p2_64, KHr_64      steps n % 5 != 0 -> 'train', n % 5 == 0 -> 'val'
  SELECT  TGVk0p252_64, KHk0p0336_64                   every step -> 'select' (whole case held out)
  sealed  TGVk0p317_64, TGVk0p8_64, HIT*              excluded from every fit, training, selection and table tonight
          (the lane brief seals TGVk0p8_64 as well; it is trained on by Test 2 only)
Iteration: 'first' = first gate-open (sel pick 'first'), 'later' = sel pick 'random' (Test 1's later iterations).
Bands on the record's plain rate q_k (record_index q_phi = Test 1's q_k): t1_geom.BANDS + '0.4-1', '0.6-1', 'all'."""
import csv
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
ROOT = os.path.dirname(os.path.dirname(S5))       # the repo tree root (holds ml3d/)
T1 = os.path.join(S5, "test1_geometry_20261124")
for _d in (ROOT, T1):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import t1_geom as TG  # noqa: E402

FIT = ("TGVL_64", "TGVk0p1_64", "TGVk0p2_64", "KHr_64")
SELECT = ("TGVk0p252_64", "KHk0p0336_64")
SEALED_EXACT = ("TGVk0p317_64", "TGVk0p8_64")
BANDS = [b[0] for b in TG.BANDS] + ["0.4-1", "0.6-1", "all"]
DELTA = 0.02
QCLIP = (0.3, 0.95)


def is_sealed(case):
    return case in SEALED_EXACT or case.startswith("HIT")


def role_of(case):
    if is_sealed(case):
        return "sealed"
    if case in FIT:
        return "FIT"
    if case in SELECT:
        return "SELECT"
    return "other"


def split_of(case, n):
    r = role_of(case)
    if r == "FIT":
        return "val" if int(n) % 5 == 0 else "train"
    if r == "SELECT":
        return "select"
    return r


def in_band(q, b):
    if b == "all":
        return True
    if not (q is not None and math.isfinite(q)):
        return False
    if b == "0.6-1":
        return 0.6 <= q < 1.0
    if b == "0.4-1":
        return 0.4 <= q < 1.0
    return TG.band_of(q) == b


def say(tag, m):
    import time
    print("[%s %s] %s" % (tag, time.strftime("%H:%M:%S"), m), flush=True)


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(p, rows, cols=None):
    cols = cols or list(rows[0].keys())
    tmp = p + ".tmp%d" % os.getpid()
    with open(tmp, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("%.10g" % v if isinstance(v, float) else v) for k, v in r.items() if k in cols})
    os.replace(tmp, p)


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def quart(v):
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], np.float64)
    if v.size == 0:
        return 0, math.nan, math.nan, math.nan
    q1, md, q3 = np.percentile(v, [25, 50, 75])
    return int(v.size), float(q1), float(md), float(q3)


def rho_sav(r, qhat):
    """t1_geom.derived's formulas: rho = r qhat, sav = ln(1/r) / ln(1/qhat)"""
    if not (math.isfinite(r) and math.isfinite(qhat)):
        return math.nan, math.nan
    lq = math.log(1.0 / qhat) if qhat > 0 else math.nan
    sav = (math.log(1.0 / r) / lq) if (r > 0 and lq != 0.0 and math.isfinite(lq)) else math.nan
    return r * qhat, sav


def r_by_band_rows(recs, rcol, training, seed):
    """rows of t2_r_by_band.csv for one correction (column rcol of recs): per case x split x band x iteration.
    recs: dicts with case, split, iteration, q_k, qhat and rcol.  No pooled rows (per-case reporting)."""
    out = []
    cases = sorted({r["case"] for r in recs})
    for c in cases:
        for sp in ("train", "val", "select"):
            for it in ("first", "later"):
                g0 = [r for r in recs if r["case"] == c and r["split"] == sp and r["iteration"] == it]
                if not g0:
                    continue
                for b in BANDS:
                    g = [r for r in g0 if in_band(r["q_k"], b)]
                    if not g:
                        continue
                    rr = [r[rcol] for r in g]
                    rs = [rho_sav(r[rcol], r["qhat"]) for r in g]
                    n, q1, md, q3 = quart(rr)
                    _, p1, pm, p3 = quart([x[0] for x in rs])
                    _, s1, sm, s3 = quart([x[1] for x in rs])
                    _, h1, hm, h3 = quart([r["qhat"] for r in g])
                    out.append(dict(training=training, seed=seed, case=c, role=role_of(c), split=sp, iteration=it,
                                    band=b, n=n, r_q1=q1, r_median=md, r_q3=q3, rho_q1=p1, rho_median=pm, rho_q3=p3,
                                    sav_q1=s1, sav_median=sm, sav_q3=s3, qhat_median=hm))
    return out


BY_BAND_COLS = ["training", "seed", "case", "role", "split", "iteration", "band", "n", "r_q1", "r_median", "r_q3",
                "rho_q1", "rho_median", "rho_q3", "sav_q1", "sav_median", "sav_q3", "qhat_median"]
