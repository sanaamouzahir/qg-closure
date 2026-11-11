"""n2v2_inloop_check.py -- in-loop round under loss E (11 Nov; ../INLOOP_PLAN_lossE_20261111.md).  Two commands.

  <jax py> -B n2v2_inloop_check.py toyweights --records R --out W
      TEST ONLY (dry runs): the solver's norm weights of the toy case TGV16 (N 12), in hq_scheme.py's norm_check_<case>.json
      format, so the toy chain can run with N2V2_LOSS=E.  w = sch.p.w of the scheme n2d3.py toy16 runs
      (g10p.make_scheme(H, NJ, nnj.case_of('TGV16', 12), 'g10p'), g10p.wire(toy=True)); w_lsq = an independent least-squares
      fit of w_f^2 to the stored scalar nd^2 of the OUT-OF-LOOP toy records (nd^2 = sum_f w_f^2 |d_f|^2, d_f from x19 * sd).
      Prints the pin line N2V2_SOLVER_WEIGHTS_SHA256=TGV16=<sha256>.  Never a production weights file.

  python -B n2v2_inloop_check.py records --records R --weights W --pins P [--out J]
      READ ONLY check of in-loop records (phase 'in') before an in-loop training (no jax):
      (1) |d_k|_S from the record's OWN d (x19 channels 0-4 x sd, the trainer's loss-E path) vs the solver's |d_k| that rhem3
          recorded on the pass (scalar nd_d = p.norm(d)) and vs the record's d_k array: must agree to 1e-5 (else rc 3).
          The stored scalar nd is what the stop read (|D_k| = |d_k + c_k| under stop-reads D): reported, never used.
      (2) the q the net input is built from (rate = q_stop, raw4_clean / q_in_clean) vs the q the net was FED in the loop
          (q_in_net = rhem3.g7_q_in) and the selection rate q_gate: counts and max |log10 ratio| per case (record only).
      (3) records per case x split x net_on, and how many have q_gate in [0.2, 0.4) (record only; the window is [0.4, 1]).
      rc 0 ok, 3 own-d check failed, 2 inputs refused."""
import argparse
import glob
import hashlib
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
RTOL = 1e-5


def _paths():
    while SI in sys.path:
        sys.path.remove(SI)
    sys.path.insert(0, SI)
    for d_ in (os.path.join(S5, "g10p_test", "code"), os.path.join(S5, "code"), os.path.join(S5, "nn2_data_v3", "code"), CODE):
        if d_ not in sys.path:
            sys.path.insert(1, d_)


def _records(root, phase):
    import numpy as np
    for mp in sorted(glob.glob(os.path.join(root, phase, "*", "*", "*", "meta.json"))):
        n = int(json.load(open(mp))["n_records"])
        for j in range(n):
            f = os.path.join(os.path.dirname(mp), "r_%d.npz" % j)
            with np.load(f, allow_pickle=False) as z:
                sc = json.loads(str(z["_scalars"]))
                arr = dict(x19=np.asarray(z["x19"][0:5], dtype=np.float64), sd=np.asarray(z["sd"], dtype=np.float64),
                           d_k=(np.asarray(z["d_k"], dtype=np.float64) if "d_k" in z.files else None))
            yield f, sc, arr


def toyweights(a):
    _paths()
    import numpy as np
    import g10p as G1
    _L, H = G1.wire(toy=True)
    import nnj as NJ
    case = NJ.case_of("TGV16", 12)
    sch = G1.make_scheme(H, NJ, case, "g10p")
    P = sch.p
    w = np.asarray(P.w, dtype=np.float64)
    wf = np.array([float(np.max(w[i])) for i in range(5)])
    spread = [float(np.max(w[i]) - np.min(w[i])) for i in range(5)]
    A, b = [], []
    for _f, sc, ar in _records(a.records, "out"):
        if sc.get("case") != "TGV16":
            continue
        dd = ar["x19"] * ar["sd"][:, None, None, None]
        A.append(np.sum(dd.reshape(5, -1) ** 2, axis=1))
        b.append(float(sc["nd"]) ** 2)
    if len(A) < 5:
        raise SystemExit("toyweights: %d out-of-loop TGV16 records (< 5): no least-squares fit" % len(A))
    A, b = np.asarray(A), np.asarray(b)
    s = np.max(A, axis=0)
    w2 = np.linalg.lstsq(A / s, b, rcond=None)[0] / s
    ls = np.sqrt(np.maximum(w2, 0.0))
    rel = (np.abs(wf - ls) / wf).tolist()
    info = {"TGV16": dict(w_shape=list(w.shape), w_per_field=wf.tolist(), w_spread_within_field=spread, w_lsq=ls.tolist(),
                          rel_diff=rel, norm_fn="%s.%s" % (type(P).__module__, type(P).__qualname__), n_lsq=len(b),
                          test_only="TOY weights for dry runs (n2v2_inloop_check.py toyweights); never production")}
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "norm_check_TGV16.json")
    with open(p, "w") as fh:
        json.dump(info, fh, indent=1)
    sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print("[toyweights] TGV16 w %s lsq %s rel %s (%d records) norm_fn %s" % (wf.tolist(), ls.tolist(), rel, len(b),
                                                                              info["TGV16"]["norm_fn"]), flush=True)
    print("N2V2_SOLVER_WEIGHTS_SHA256=TGV16=%s" % sha, flush=True)
    return 0 if max(rel) <= 1e-6 and max(spread) == 0.0 else 3


def _weights(d, pins):
    import numpy as np
    out = {}
    for item in [x for x in pins.split(",") if x.strip()]:
        c, s = item.split("=", 1)
        p = os.path.join(d, "norm_check_%s.json" % c.strip())
        raw = open(p, "rb").read()
        if hashlib.sha256(raw).hexdigest() != s.strip().lower():
            raise SystemExit(2)
        out[c.strip()] = np.asarray(json.loads(raw.decode())[c.strip()]["w_per_field"], dtype=np.float64)
    return out


def records(a):
    import numpy as np
    W = _weights(a.weights, a.pins)
    rows, bad = [], []
    for f, sc, ar in _records(a.records, "in"):
        c = sc.get("case")
        if c not in W:
            print("[records] REFUSED: no weights for case %r" % c, flush=True)
            return 2
        w = W[c]
        dd = ar["x19"] * ar["sd"][:, None, None, None]
        nd_x = float(np.sqrt(np.sum(w * w * np.sum(dd.reshape(5, -1) ** 2, axis=1))))
        nd_arr = (float(np.sqrt(np.sum(w * w * np.sum(ar["d_k"].reshape(5, -1) ** 2, axis=1)))) if ar["d_k"] is not None
                  else None)
        nd_d, nd = sc.get("nd_d"), sc.get("nd")
        r_dd = nd_x / float(nd_d) if nd_d else None
        r_arr = nd_x / nd_arr if nd_arr else None
        qs, qin, qg = sc.get("q_stop", sc.get("rate")), sc.get("q_in_net"), sc.get("q_gate")
        lq = (abs(math.log10(max(float(qin), 1e-3)) - math.log10(max(float(sc["q_in_clean"]), 1e-3)))
              if (qin is not None and sc.get("q_in_clean") is not None) else None)
        row = dict(case=c, split=sc.get("split"), net_on=sc.get("net_on"), nd_x=nd_x, nd_d=nd_d, nd=nd,
                   own_vs_nd_d=r_dd, own_vs_array=r_arr, own_vs_stored_nd=(nd_x / float(nd) if nd else None),
                   q_stop=qs, q_gate=qg, q_in_net=qin, q_in_clean=sc.get("q_in_clean"), dlog10_q_input_vs_fed=lq)
        rows.append(row)
        if r_dd is None or abs(r_dd - 1) > RTOL or (r_arr is not None and abs(r_arr - 1) > RTOL):
            bad.append((f, r_dd, r_arr))
    groups = {}
    for r in rows:
        g = groups.setdefault("%s|%s|net_on=%s" % (r["case"], r["split"], r["net_on"]), dict(n=0, max_dev_own_vs_nd_d=0.0,
                                                                                            max_dev_own_vs_stored_nd=0.0,
                                                                                            n_q_fed_differs=0,
                                                                                            max_dlog10_q=0.0, n_qgate_02_04=0))
        g["n"] += 1
        if r["own_vs_nd_d"] is not None:
            g["max_dev_own_vs_nd_d"] = max(g["max_dev_own_vs_nd_d"], abs(r["own_vs_nd_d"] - 1))
        if r["own_vs_stored_nd"] is not None:
            g["max_dev_own_vs_stored_nd"] = max(g["max_dev_own_vs_stored_nd"], abs(r["own_vs_stored_nd"] - 1))
        if r["dlog10_q_input_vs_fed"] is not None:
            g["max_dlog10_q"] = max(g["max_dlog10_q"], r["dlog10_q_input_vs_fed"])
            g["n_q_fed_differs"] += int(r["dlog10_q_input_vs_fed"] > 1e-6)
        if r["q_gate"] is not None and 0.2 <= float(r["q_gate"]) < 0.4:
            g["n_qgate_02_04"] += 1
    for k in sorted(groups):
        print("[records] %s %s" % (k, json.dumps(groups[k])), flush=True)
    print("[records] %d in-loop records; own-d |d_k|_S vs nd_d / d_k array beyond %g: %d" % (len(rows), RTOL, len(bad)),
          flush=True)
    for b in bad[:10]:
        print("[records] OWN-D CHECK FAILED %s nd_x/nd_d %s nd_x/|d_k array| %s" % b, flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(rtol=RTOL, groups=groups, n=len(rows), n_bad=len(bad), rows=rows), fh, indent=1)
    if not rows:
        print("[records] REFUSED: no in-loop records under %s/in" % a.records, flush=True)
        return 2
    return 3 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("toyweights")
    t.add_argument("--records", required=True)
    t.add_argument("--out", required=True)
    r = sp.add_parser("records")
    r.add_argument("--records", required=True)
    r.add_argument("--weights", required=True)
    r.add_argument("--pins", required=True)
    r.add_argument("--out", default=None)
    a = ap.parse_args()
    return toyweights(a) if a.cmd == "toyweights" else records(a)


if __name__ == "__main__":
    sys.exit(main())
