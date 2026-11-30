"""j4_data.py -- J4 record universe, read in place (Test 2's memmap layout, as hn_data; hn_data.Source / fetch reused).

Sources: a list of 'RUN=first' / 'RUN=later' (several runs may carry the same iteration: j1/later holds six cases,
j4a/later8 holds TGVk0p8_64).  Per run: prep/<case>.csv, x19_<fit|held>.npy, t_<fit|held>.npy (t = e / max|d_k|).
Sealed cases (TGVk0p317_64, HIT*) are never opened.  A (case, iteration) found in two runs: STOP.
Records carry set 'fit' / 'V' / 'H' (j4_common), q_k (plain rate), qhat, ne, nd, sd, w, ss, c4, e3, q_in.

Store        fetch(recs) -> (x19 float32 (B, 19, ...), t float64 (B, 5, ...)) from the memmaps (hn_data.fetch)
ShmStore     F2 / F3 of TO_LANE_012 A2: the same rows copied once into node RAM (/dev/shm): x19.npy float32 (exact copy),
             t32.npy float32, wx_<key>.npy = W x of a frozen stencil per record (float32); a record not in the copy falls
             back to the memmaps.  Built by j4_shm.py.
"""
import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import hn_data as D  # noqa: E402

H = JC.H


def parse_sources(specs):
    """['RUN=first', 'RUN=later', ...] -> [hn_data.Source]"""
    out = []
    for s in specs:
        run, _, it = s.rpartition("=")
        if it not in ("first", "later") or not run:
            raise SystemExit("j4_data: source %r is not RUN=first|later" % s)
        out.append(D.Source(run, it))
    return out


def load(sources, cases=None):
    """every record of the non-sealed prepped cases (optionally only `cases`) of every source"""
    recs, seen = [], {}
    for si, S in enumerate(sources):
        d = os.path.join(S.run, "prep")
        for f in sorted(os.listdir(d)):
            if not f.endswith(".csv"):
                continue
            case = f[:-4]
            if JC.is_sealed(case) or (cases is not None and case not in cases):
                continue
            JC.role_of(case)                                   # unknown case: STOP
            if (case, S.it) in seen:
                raise SystemExit("j4_data: %s %s records in two runs (%s, %s): STOP" % (case, S.it, seen[(case, S.it)],
                                                                                        S.run))
            seen[(case, S.it)] = S.run
            for r in H.read_csv(os.path.join(d, f)):
                if r["case"] != case:
                    raise SystemExit("j4_data: %s holds a record of %s" % (f, r["case"]))
                o = dict(rid=r["rid"], case=case, N=int(r["N"]), step=int(r["step"]), k=int(r["k"]),
                         role=JC.role_of(case), set=JC.set_of(case, r["step"]), iteration=S.it,
                         q_k=H.fnum(r["q_k"]), qhat=H.fnum(r["qhat"]), ne=H.fnum(r["ne"]), nd=H.fnum(r["nd"]),
                         ncell=H.fnum(r["ncell"]), q_in=H.fnum(r.get("q_in")), src=si, sp=r["split"], row=int(r["row"]))
                if (o["sp"] == "held") != (o["step"] % 5 == 0):
                    raise SystemExit("j4_data: %s split %s vs step %d" % (o["rid"], o["sp"], o["step"]))
                for n, k in D.SCAL:
                    o[n] = np.array([H.fnum(r["%s%d" % (n, i)]) for i in range(k)], np.float64)
                o["key"] = (case, o["N"], o["step"], o["k"])
                recs.append(o)
    return recs


def have(sources):
    """{(case, iteration)} present"""
    out = set()
    for S in sources:
        d = os.path.join(S.run, "prep")
        if os.path.isdir(d):
            out |= {(f[:-4], S.it) for f in os.listdir(d) if f.endswith(".csv")}
    return out


def partners(recs):
    """I-L5: {rid: the record of the same step at iteration k - 1} (its d_prev is d_(k-2))"""
    by = {r["key"]: r for r in recs}
    out = {}
    for r in recs:
        p = by.get((r["case"], r["N"], r["step"], r["k"] - 1))
        if p is not None:
            out[r["rid"]] = p
    return out


def seed_index(data):
    """{rid: i} for the point draw default_rng([seed, i]) of the closed-form fits.  For every record lin_fit.py saw
    (hn_common's non-sealed cases, record_index.csv order) i = lin_fit's own index, so the four-case fit draws lin_fit's
    points; TGVk0p8_64 (sealed there) gets 10**6 + its row number in record_index.csv."""
    out, j = {}, 0
    for i, r in enumerate(H.read_csv(os.path.join(data, "record_index.csv"))):
        if H.is_sealed(r["case"]):
            if not JC.is_sealed(r["case"]):
                out[r["rid"]] = 10 ** 6 + i
            continue
        out[r["rid"]] = j
        j += 1
    return out


fit_meta = D.fit_meta
standardise = D.standardise


class Store(object):
    def __init__(self, sources):
        self.sources = sources
        self.kind = "memmap"

    def fetch(self, recs):
        return D.fetch(self.sources, recs)

    def wx(self, key, recs):
        return None


class ShmStore(Store):
    def __init__(self, sources, shm):
        Store.__init__(self, sources)
        self.shm = shm
        self.map = json.load(open(os.path.join(shm, "map.json")))["rows"]
        self.x = np.load(os.path.join(shm, "x19.npy"), mmap_mode="r")
        self.t = np.load(os.path.join(shm, "t32.npy"), mmap_mode="r")
        self._wx = {}
        self.kind = "shm"
        self.miss = 0

    def fetch(self, recs):
        xs, ts = [], []
        for r in recs:
            i = self.map.get(r["rid"])
            if i is None:
                self.miss += 1
                x, t = D.fetch(self.sources, [r])
                xs.append(x[0])
                ts.append(t[0])
            else:
                xs.append(np.asarray(self.x[i], np.float32))
                ts.append(np.asarray(self.t[i], np.float64))
        return np.stack(xs), np.stack(ts)

    def wx(self, key, recs):
        if key not in self._wx:
            p = os.path.join(self.shm, "wx_%s.npy" % key)
            self._wx[key] = np.load(p, mmap_mode="r") if os.path.exists(p + ".ok") else None
        A = self._wx[key]
        if A is None or any(r["rid"] not in self.map for r in recs):
            return None
        return np.stack([np.asarray(A[self.map[r["rid"]]], np.float32) for r in recs])


def open_store(sources, shm=None):
    if shm and os.path.exists(os.path.join(shm, "DONE")):
        return ShmStore(sources, shm)
    return Store(sources)
