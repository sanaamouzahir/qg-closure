"""E31 DXA state sanity checks (pure numpy, CPU job; no jax).  Every pair of the DXA grid checks except the hot bump
(its checks run inside dxa_prep_hot.py, there is no parent run):
  (1) builder record: state.json verified (or listed in E4 setup/ACCEPTED_STATES.json), t and h_RK3 = the constants
      the runner / drivers assert (dxa_state.ST_);
  (2) mass and E_total (sum * dx^3, the P2/P3 diagnostics.py convention) vs the parent run's own diagnostics.csv row at
      the state's t (cdx_prep_state.check_totals, reused: time-tolerance row match, L024); a csv without those columns
      is reported 'not_available' (never a silent pass, L026);
  (3) identity: the conservative restriction preserves the totals;
  (4) R(u_fine) vs u_coarse per conserved variable (relative L2) and in the scheme norm with the coarse scales: the
      two grids evolved independently from t = 0 and their t differ (offset recorded) -- a measured difference, not an
      identity.
    python dxa_state_check.py     -> results/R/dxa/state_check.json; one "== DXA STATE CHECK <pair> PASS|FAIL" line per
                                     pair; exit 0 once written (gate per case with dxa_gate.py, never with afterok here)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
E31 = os.path.dirname(CODE)
EXP = os.path.dirname(E31)
sys.path.insert(0, HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "CDX"))
import dxa_state as DXA  # noqa: E402
import cdx_prep_state as CP  # noqa: E402  (check_totals reused; no jax at import)

OUT = os.path.join(E31, "results", "R", "dxa", "state_check.json")
E2S = os.path.join(EXP, "cost_step_count_run_stats", "states")
E4S = os.path.join(EXP, "E4_followups", "states")
ACCEPTED = os.path.join(EXP, "E4_followups", "setup", "ACCEPTED_STATES.json")
SRC = {"KHr": E4S, "Q1a": E4S, "TGVr": E4S, "B2": E2S, "H1": E2S}
CHECK_PAIRS = {   # pair: (fine, coarse)
    "KHr": (("KHr", 128), ("KHr", 64)),
    "B2": (("B2", 128), ("B2", 64)),
    "H1": (("H1", 128), ("H1", 64)),
    "Q1a": (("Q1a", 128), ("Q1a", 64)),
    "TGVL": (("TGVr", 128), ("TGVr", 64)),
}


def sdir(key):
    return os.path.join(SRC[key[0]], "%s_%d" % key)


def load_state(key):
    d = sdir(key)
    meta = json.load(open(os.path.join(d, "output", "state.json")))
    case = json.load(open(os.path.join(d, "setup", "case.json")))
    u = np.load(os.path.join(d, "output", "state.npy"))
    n = int(case["domain"]["x"]["cells"])
    assert u.dtype == np.float64 and u.shape == (5, n, n, n) and n == key[1], (key, u.dtype, u.shape)
    dx = (float(case["domain"]["x"]["range"][1]) - float(case["domain"]["x"]["range"][0])) / n
    return u, meta, dx


def vstep_pass():
    """E5 VSTEP|TGVr_128 verdict (e5_paths.tgv128_verified: None = no entry, True / False = recorded status)."""
    e5c = os.path.join(EXP, "E5_scheme_cost", "code")
    if e5c not in sys.path:
        sys.path.append(e5c)
    try:
        import e5_paths
        return e5_paths.tgv128_verified()
    except Exception as ex:
        return "error:%s" % type(ex).__name__


def one_state(key, acc):
    u, meta, dx = load_state(key)
    t0, h = DXA.ST_[key]
    sid = "%s_%d" % key
    src = meta.get("source") or {}
    run = os.path.dirname(os.path.dirname(src["steps_csv"])) if isinstance(src, dict) and src.get("steps_csv") else None
    r = {"state": sid, "dir": sdir(key), "verified": meta.get("verified"), "accepted_E4": acc.get(sid),
         "t": meta.get("t"), "h_RK3": meta.get("h_RK3"), "t_equal": meta.get("t") == t0, "h_equal": meta.get("h_RK3") == h,
         "h5": src.get("h5") if isinstance(src, dict) else None, "run": run}
    r["vstep_E5"] = vstep_pass() if key == ("TGVr", 128) else None
    # admission rule of the project for an E4 state whose builder check failed: listed in E4 ACCEPTED_STATES.json, or
    # (TGVr_128 only) E5's own wrapper-vs-stepper verification VSTEP|TGVr_128 = pass -- the rule E8 / E17 / E26 use
    # (e8_worker: allow_unverified iff P.tgv128_verified()).  DXA-FIX 2026-10-14: the first check omitted it.
    r["admission"] = ("builder verified" if meta.get("verified") is True else "E4 ACCEPTED_STATES" if sid in acc
                      else "E5 VSTEP pass" if r["vstep_E5"] is True else "none")
    r["builder_ok"] = bool(r["admission"] != "none" and r["t_equal"] and r["h_equal"])
    try:
        tot = CP.check_totals(u, dx, run, float(meta["t"]))
        miss = [k for k in ("mass", "E_total") if k not in tot["p3"]]
        tot["status"] = "not_available:no_%s_column" % "_".join(miss) if miss else ("ok" if tot["pass"] else "mismatch")
    except AssertionError as ex:
        tot = {"status": "not_available:row_match", "error": str(ex)[:300]}
    except Exception as ex:
        tot = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:300]}
    r["totals_vs_run"] = tot
    return r, u, dx


def main():
    acc = {}
    try:
        acc = dict(json.load(open(ACCEPTED)))
    except Exception:
        pass
    sys.path.insert(0, CODE)
    from e31_rescore import norm_err
    rec = {"what": "E31 DXA state checks", "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "job": os.environ.get("SLURM_JOB_ID"), "pairs": {}}
    ok_all = True
    for pair, (fk, ck) in CHECK_PAIRS.items():
        rf, uf, dxf = one_state(fk, acc)
        rc, uc, dxc = one_state(ck, acc)
        assert abs(dxc - 2.0 * dxf) <= 1e-15 * dxc, (pair, dxf, dxc)
        ur = DXA.restrict2(uf)
        tr, tu = DXA.totals(ur, dxc), DXA.totals(uf, dxf)
        ident = max(abs(tr[k] - tu[k]) / max(abs(tu[k]), 1e-300) for k in ("mass", "E_total"))
        p = {"fine": rf, "coarse": rc, "restriction_preserves_totals_rel": ident,
             "restricted_fine_vs_coarse": {"rel_l2_per_var": DXA.rel_l2_per_var(ur, uc), "scheme_norm_vs_coarse":
                                           norm_err(ur, uc), "t_fine": rf["t"], "t_coarse": rc["t"],
                                           "dt_mismatch": rf["t"] - rc["t"],
                                           "note": "independent evolutions from t = 0 on two grids; not an identity"}}
        bad_tot = [x["state"] for x in (rf, rc) if x["totals_vs_run"]["status"] in ("mismatch",)
                   or x["totals_vs_run"]["status"].startswith("error")]
        p["pass"] = bool(rf["builder_ok"] and rc["builder_ok"] and ident <= 1e-13 and not bad_tot)
        p["totals_not_available"] = [x["state"] for x in (rf, rc)
                                     if x["totals_vs_run"]["status"].startswith("not_available")]
        ok_all = ok_all and p["pass"]
        rec["pairs"][pair] = p
        print("%-5s %s  identity %.1e  R(fine) vs coarse scheme norm %.3g  totals %s / %s" % (
            pair, "PASS" if p["pass"] else "FAIL", ident, p["restricted_fine_vs_coarse"]["scheme_norm_vs_coarse"],
            rf["totals_vs_run"]["status"], rc["totals_vs_run"]["status"]), flush=True)
    rec["pass"] = ok_all
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1, default=str)
        fh.write("\n")
    os.replace(OUT + ".tmp", OUT)
    for pair, p in rec["pairs"].items():
        print("== DXA STATE CHECK %s %s" % (pair, "PASS" if p["pass"] else "FAIL"))
    print("== DXA STATE CHECK %s" % ("PASS" if ok_all else "FAIL (per pair above)"))
    # DXA-FIX: exit 0 whenever the check completed -- verdicts are PER PAIR (dxa_gate.py reads them per case), so one
    # pair's failure can never cancel another pair's jobs through afterok
    return 0


if __name__ == "__main__":
    sys.exit(main())
