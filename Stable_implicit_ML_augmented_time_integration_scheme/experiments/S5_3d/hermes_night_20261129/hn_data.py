"""hn_data.py -- HERMES night J1: the record universe of the trainings and the scoring, read in place.

Sources (Test 2's memmap layout, t2_prep): FIRST = Test 2's run_2 (first gate-open records; never written), LATER = this
night's later-iteration prep (hn_prep + t2_prep case).  Per source: prep/<case>.csv (one row per record: split fit/held
by step, memmap row, q_k, qhat, |e|_S = ne, |d_k|_S = nd, sd = max|d_k| per field, w = stop-norm weights, ss = sum of
t^2 per field, c4 / e3 = raw scalars), x19_<split>.npy, t_<split>.npy (t = e / max|d_k|).
Sealed cases are never read.  A case whose prep csv is absent is absent (Test 2 may still be prepping TGVk0p8_64: sealed).
"""
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hn_common as H  # noqa: E402

SCAL = (("sd", 5), ("w", 5), ("ss", 5), ("c4", 4), ("e3", 3))


class Source(object):
    def __init__(self, run, iteration):
        self.run, self.it = run, iteration
        self.mm = {}

    def arrays(self, sp):
        if sp not in self.mm:
            self.mm[sp] = (np.load(os.path.join(self.run, "x19_%s.npy" % sp), mmap_mode="r"),
                           np.load(os.path.join(self.run, "t_%s.npy" % sp), mmap_mode="r"))
        return self.mm[sp]


def load(sources):
    """records: list of dicts (case, role, split train/val/select, iteration, q_k, qhat, ne, nd, ncell, sd (5,), w (5,),
    ss (5,), c4 (4,), e3 (3,), src index, sp, row) over every non-sealed prepped case of every source"""
    recs = []
    for si, S in enumerate(sources):
        d = os.path.join(S.run, "prep")
        for f in sorted(os.listdir(d)):
            if not f.endswith(".csv"):
                continue
            for r in H.read_csv(os.path.join(d, f)):
                if H.is_sealed(r["case"]):
                    continue
                o = dict(rid=r["rid"], case=r["case"], N=int(r["N"]), step=int(r["step"]), k=int(r["k"]),
                         role=H.role_of(r["case"]), split=H.split_of(r["case"], r["step"]), iteration=S.it,
                         q_k=H.fnum(r["q_k"]), qhat=H.fnum(r["qhat"]), ne=H.fnum(r["ne"]), nd=H.fnum(r["nd"]),
                         ncell=H.fnum(r["ncell"]), src=si, sp=r["split"], row=int(r["row"]))
                if (o["sp"] == "held") != (o["step"] % 5 == 0):
                    raise SystemExit("hn_data: %s split %s vs step %d" % (o["rid"], o["sp"], o["step"]))
                for n, k in SCAL:
                    o[n] = np.array([H.fnum(r["%s%d" % (n, i)]) for i in range(k)], np.float64)
                recs.append(o)
    return recs


def fetch(sources, recs):
    """(x19 float32 (B, 19, ...), t float64 (B, 5, ...)) of the records, read from the memmaps"""
    xs, ts = [], []
    for r in recs:
        X, T = sources[r["src"]].arrays(r["sp"])
        xs.append(np.asarray(X[r["row"]], np.float32))
        ts.append(np.asarray(T[r["row"]], np.float64))
    return np.stack(xs), np.stack(ts)


def fit_meta(train_recs):
    """v2_net.norm_meta on the training records (Test 2's t2_core.fit_meta rule): consts / extra mu, sd + 1e-12 of the
    raw scalars, sigma = rms of t per field over records and cells"""
    sys.path.insert(0, os.path.join(H.S5, "v2_trainer_20261122"))
    import v2_net as VN
    c4 = np.stack([r["c4"] for r in train_recs])
    e3 = np.stack([r["e3"] for r in train_recs])
    ss = np.sum(np.stack([r["ss"] for r in train_recs]), axis=0)
    n = float(np.sum([r["ncell"] for r in train_recs]))
    return VN.norm_meta(c4, np.sqrt(ss / n), e3)


def standardise(recs, meta):
    """(B, 7) float32: (c4 - mu) / sd and (e3 - mu) / sd (t2_core.standardise)"""
    mu, sd = np.asarray(meta["consts"][0], np.float64), np.asarray(meta["consts"][1], np.float64)
    ex = meta["extra_inputs"]
    me, se = np.asarray(ex["mu"], np.float64), np.asarray(ex["sd"], np.float64)
    c4 = np.stack([r["c4"] for r in recs])
    e3 = np.stack([r["e3"] for r in recs])
    return np.concatenate([(c4 - mu) / sd, (e3 - me) / se], axis=1).astype(np.float32)
