"""ref_pieces.py -- task R of the piece-stop / floor / net diagnostic job (team spec 11 Nov 2026, scratchpad diagjob/SPEC.txt).
RECORD ONLY: nothing here feeds the scheme; the piece e_ref of the solver stays EMPTY.  No solver run, no scheme step.

What it measures, per fallback piece (the one-step member, Pade (2,3) denominator, order 4):
  (1) reduced  the 903 stored piece solves of the NN2 data run (nn2_data_v3/run_reduced/steps/<sid>/solve_NNN.npz holds
               un = the piece start u0 and ustar = the tight root u*; t0, h, nu, depth, status in the step's DONE.json).
               Reference: RK3 at <= h_RK3/4 from u0 over h = the EXISTING reference integrator (n2d3.RefSweep's step:
               integrators.baseline.rk3.make_rk3(case.prob._f), jitted; the same smooth-flux f).  n = ceil(4 h/h_RK3)
               equal substeps (exactly h_RK3/4 when h is a whole number of quarter h_RK3, as RefSweep marches).
               e_piece = ||u* - u_ref|| in the PRODUCTION solver norm (case.prob.norm: the field-weighted norm with the
               case's fixed weights; the weights are recorded and compared with the fitted ones of the earlier
               investigation, record only).  Pure truncation error of the piece (u* has no iteration error).
               Check A: RK3 h_RK3/4 against h_RK3/8 on 10 pieces (5 per case, sizes spread): |u_ref4 - u_ref8| vs e_piece.
               Check B (record only): on up to 2 pieces per case that start at a stored-grid level (depth 0, first half,
               whole c), u0 vs RefSweep.at(c) and u_ref vs RefSweep.at(c + size): bit-exact expected.
  (2) saved    arm A's saved WHOLE steps (the recorder's format, see saved_layout): every piece (accepted or rejected),
               the same reference from its start state; e_prod = ||u1 - u_ref||, u1 = the accepted state (accepted) or
               the last iterate (rejected).  Production error of the piece (truncation + leftover at the stop).
  (3) hermite  on the saved steps only, labelled "reconstructed" (pstop_coderead_1to4_20261111/REPORT.txt section 2(b);
               NOT a written spec): s = (t - t0)/h, nodes s = -r, 0, 0, 1, 1;
                 gamma = N[-r,0,0,1,1] in s  (= h^4 x the 4th divided difference in t = h^4 N''''/24),
                 N = f - L u,  dN/ds = h Ndot,  Ndot = J.f - L f  (f_t = 0 for these cases),
                 e_herm_noE = (h/30) |gamma|,  e_herm_E = (h/30) |E(hL)^-1 gamma|,  E = 1 - 3/5 x + 3/20 x^2 - 1/60 x^3.
               r = (t0 - t_prev)/h, t_prev = the latest accepted level before t0 (the macro u_(n-1) for a piece at t_n,
               else the start of the accepted piece that ends at t0).  L = the heat Jacobian formed at u1 (case.prob.Lmake,
               the operator the scheme uses); J.f exact (case.prob.jvp); E^-1 by the scheme's own partial fractions
               (rhem3 G1, C1, G2, C2) on L.solve.  Ratio estimate / e_prod per piece.  It drives NOTHING.
  (4) report   (no jax) per piece: e_piece against the fitted law C(case, time) h^5 (the 147 halving triples of
               piece_pass_validity_20261111/richardson_pairs.csv, embedded below: median C of the triples within
               +-300 h_RK3 of the step's start, at least 3, else the case median) and against the lagged rule
               e_lag = e(previous piece) (h / h_prev)^5 (previous piece solved, same case and rung).
               Tables per case x rung x depth (no pooled number), csv per piece.

Commands
  python -B ref_pieces.py plan   --steps <run_reduced/steps> --out O          the piece list (no jax)
  <jax py> -B ref_pieces.py run    --case C --out O [--shard i --nshard n] [--max k]   (1) + checks A/B (resumable:
                                                                              per-piece marker; --max = smoke only)
  <jax py> -B ref_pieces.py saved  --case C --out O --saved <root> [--arm A] [--shard i --nshard n]   (2) + (3)
  python -B ref_pieces.py report --out O                                      (4) csv + md (no jax)
Environment (jax commands): G10P_SRC_OUT / G10P_SRC_WORK (run_ltj2 OUT / WORK, READ ONLY: the smooth-flux record the
case wiring and check B read), as for the generator.  Outputs: O/ref/... only.
Exit: 0 ok; 1 a piece raised (its .err.json kept, a rerun retries it); 2 refused (missing inputs); 3 non-finite result;
      5 a reference check FAILED (check A: |u_ref4 - u_ref8| > 0.1 e_piece; check B: start or end not bit-exact on the
        stored grid) -- every result is still written, the report opens with a WARNING line per failed check."""
import argparse
import glob
import json
import math
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))

PRESET = "g10p"
CASES = ("KHr_64", "TGVL_64")
N_REDUCED_EXPECTED = 903                 # pstop_check5b_reference_cost_20261111 section 3 (601 KH + 302 TGV)
H8_PER_CASE = 5                          # check A: 5 + 5 = 10 pieces
REFCHECK_PER_CASE = 2                    # check B
LAW_WIN = 300.0                          # h_RK3, the window of the fitted law (piece_pass_validity valid.py WIN)
LAW_MIN = 3
HERM_CONST = 1.0 / 30.0                  # local error of the one-step member = (h/30) E^-1 gamma (coderead 2(b))
H8_OK = 0.1                              # check A verdict: |u_ref4 - u_ref8| <= 0.1 e_piece
RC_CHECK = 5                             # rc of run / report when a reference check failed (check A or B)

# fitted production norm weights (nn2_highq_failure_investigation_20261111/tables/scheme_norm_weights.json; record-only
# cross-check of case.prob.w)
W_FIT = {"KHr_64": [0.0009534787691470303, 0.0019077879779789279, 0.00778970288784434, 0.04487608525143343,
                    0.0007658064704950788],
         "TGVL_64": [0.0007764919845762284, 0.00233770988195379, 0.003112073403218111, 0.0030019012716553124,
                     0.0008934343254757368]}

# the 147 halving triples (c_start in h_RK3, C = e(H) / (H/h_RK3)^5, absolute scheme norm), richardson_pairs.csv
_C_KH = ("500,3.692e-15 500,3.527e-15 700,2.802e-15 900,2.352e-15 1100,1.902e-15 1300,2.17e-15 1300,2.159e-15 "
         "1300,2.308e-15 1500,2.268e-15 1500,1.742e-15 1500,2.356e-15 1700,2.156e-15 1900,2.388e-15 240,9.18e-15 "
         "400,5.578e-15 400,6.011e-15 560,5.086e-15 560,4.803e-15 720,2.964e-15 720,2.848e-15 720,2.946e-15 880,2.329e-15 "
         "880,2.175e-15 1040,1.995e-15 1040,1.942e-15 1200,1.788e-15 1200,1.794e-15 1360,2.361e-15 1360,1.901e-15 "
         "1520,2.468e-15 1520,2.115e-15 1520,2.459e-15 1680,2.171e-15 1840,2.387e-15 1840,2.418e-15 181.818,1.057e-14 "
         "181.818,1.236e-14 303.03,7.016e-15 303.03,7.297e-15 424.242,5.32e-15 424.242,5.76e-15 545.455,4.802e-15 "
         "666.667,2.479e-15 787.879,3.039e-15 787.879,2.865e-15 909.091,2.185e-15 1030.3,2.046e-15 1030.3,2.002e-15 "
         "1151.52,1.889e-15 1151.52,1.845e-15 1272.73,1.889e-15 1272.73,2.088e-15 1515.15,2.259e-15 250,8.677e-15 "
         "250,8.999e-15 350,6.003e-15 550,4.657e-15 650,2.634e-15 750,2.981e-15 850,2.67e-15 950,2.183e-15 950,2.139e-15 "
         "1050,2.03e-15 1150,1.845e-15 1250,1.754e-15 1350,2.308e-15 1350,2.316e-15 1400,2.1e-15 1400,1.657e-15 "
         "1500,1.742e-15 1500,2.356e-15 1600,2.318e-15 1700,2.156e-15 1750,2.24e-15 1750,2.337e-15 1850,2.351e-15 "
         "1950,2.396e-15 200,1.068e-14 280,7.419e-15 360,5.995e-15 440,5.085e-15 440,4.544e-15 520,3.602e-15 "
         "600,4.641e-15 680,2.501e-15 680,2.688e-15 760,2.994e-15 760,3.097e-15 1000,2.046e-15 153.846,1.512e-14 "
         "215.385,1.001e-14 276.923,7.843e-15 338.462,6.785e-15 400,6.087e-15 461.538,4.673e-15 523.077,3.678e-15 "
         "584.615,5.095e-15 584.615,4.865e-15 707.692,2.799e-15 225,1.016e-14")
_C_TGV = ("300,4.124e-16 700,1.091e-16 700,1.318e-16 900,6.938e-17 900,8.079e-17 1100,4.76e-17 1300,3.708e-17 "
          "1500,2.711e-17 1700,2.393e-17 240,5.776e-16 400,2.949e-16 560,1.723e-16 560,1.82e-16 720,1.074e-16 "
          "720,1.183e-16 880,7.48e-17 880,8.106e-17 1040,5.315e-17 1040,5.123e-17 1200,4.15e-17 1200,4.326e-17 "
          "1200,4.231e-17 1360,3.379e-17 1360,3.282e-17 1520,2.627e-17 1680,2.337e-17 1840,2.449e-17 787.879,1.009e-16 "
          "550,2.086e-16 650,1.566e-16 650,1.413e-16 750,1.161e-16 750,1.053e-16 850,8.68e-17 1150,4.809e-17 "
          "1250,4.181e-17 360,3.851e-16 520,2.081e-16 600,1.606e-16 680,1.341e-16 760,1.117e-16 840,8.488e-17 "
          "920,7.212e-17 1160,4.586e-17 1240,4.132e-17 1320,7.274e-17 1400,3.157e-17")
C_TRIPLES = {k: [tuple(float(x) for x in p.split(",")) for p in v.split()] for k, v in (("KHr_64", _C_KH),
                                                                                      ("TGVL_64", _C_TGV))}
assert len(C_TRIPLES["KHr_64"]) == 100 and len(C_TRIPLES["TGVL_64"]) == 47


def say(msg):
    print("[ref %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ------------------------------------------------------------------------------------------------ io (stdlib)
def wjson(p, obj):
    """atomic: a half-written marker never exists under its final name"""
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = "%s.tmp.%d" % (p, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=_jd)
    os.replace(tmp, p)


def _jd(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return str(x)


def rjson(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def refdir(out, *a):
    return os.path.join(out, "ref", *a)


def piece_key(sid, solve):
    return "%s__s%03d" % (sid, int(solve))


def marker_path(out, stage, case, key):
    return refdir(out, stage, case, key + ".json")


def is_done(out, stage, case, key):
    """a marker is a finished piece only when it parses and says ok (a truncated file is never one: atomic writes)"""
    p = marker_path(out, stage, case, key)
    if not os.path.exists(p):
        return False
    try:
        return bool(rjson(p).get("ok"))
    except (ValueError, OSError):
        return False


# ------------------------------------------------------------------------------------------------ plan (stdlib)
def build_plan(steps_dir, exists=os.path.exists):
    """every piece solve with a stored root: DONE.json solves of kind 'piece' whose solve_NNN.npz exists"""
    pieces, n_steps, missing = [], 0, []
    for p in sorted(glob.glob(os.path.join(steps_dir, "*", "DONE.json"))):
        d = rjson(p)
        n_steps += 1
        sd = os.path.dirname(p)
        pl = d["plan"]
        for s in d["solves"]:
            if s["kind"] != "piece":
                continue
            f = os.path.join(sd, "solve_%03d.npz" % int(s["id"]))
            if not exists(f):
                if int(s.get("kept") or 0) > 0:
                    missing.append(piece_key(d["sample"], s["id"]))
                continue
            pieces.append(dict(key=piece_key(d["sample"], s["id"]), case=pl["case"], N=int(pl["N"]), step=int(pl["step"]),
                               sid=d["sample"], solve=int(s["id"]), depth=s.get("depth"), h=float(s["h"]),
                               t0=float(s["t0"]), nu=float(s["nu"]), status=s.get("status"), reason=s.get("reason"),
                               npass=s.get("npass"), kept=s.get("kept"), c_start=float(pl["c_start"]), M=float(pl["M"]),
                               t_n=float(pl.get("t_map")) if pl.get("t_map") not in (None, "") else None, file=f))
    return dict(steps_dir=steps_dir, n_steps=n_steps, n_pieces=len(pieces), expected=N_REDUCED_EXPECTED,
                kept_without_file=missing, pieces=pieces,
                h8=pick_h8(pieces), refcheck=pick_refcheck(pieces))


def pick_h8(pieces, per_case=H8_PER_CASE):
    """check A: per case, the pieces at the size quantiles 0, 1/4, 1/2, 3/4, 1 (deterministic: sorted by h, key)"""
    out = []
    for c in CASES:
        ps = sorted((p for p in pieces if p["case"] == c), key=lambda p: (p["h"], p["key"]))
        if not ps:
            continue
        idx = sorted(set(int(round(q * (len(ps) - 1))) for q in [i / max(per_case - 1, 1) for i in range(per_case)]))
        out += [ps[i]["key"] for i in idx]
    return out


def pick_refcheck(pieces, per_case=REFCHECK_PER_CASE):
    """check B: depth-0 pieces starting at the step's own t_n, whole c_start, whole size in quarter h_RK3 (RefSweep's grid)"""
    out = []
    for c in CASES:
        cand = [p for p in pieces if p["case"] == c and p.get("depth") == 0 and p["t_n"] is not None
                and abs(p["t0"] - p["t_n"]) <= 1e-12 * max(1.0, abs(p["t_n"]))
                and abs(p["c_start"] - round(p["c_start"])) < 1e-9]
        out += [p["key"] for p in sorted(cand, key=lambda p: (p["c_start"], p["key"]))[:per_case]]
    return out


def shard_of(items, shard, nshard, cost=lambda x: 1.0):
    """balanced: sorted by cost (largest first), dealt round-robin"""
    its = sorted(items, key=lambda x: (-cost(x), x["key"]))
    return [x for i, x in enumerate(its) if i % int(nshard) == int(shard)]


# ------------------------------------------------------------------------------------------------ numerics (backend generic)
def n_substeps(h, h_rk3, frac=4):
    """substeps of the reference over a piece of size h: ceil(frac h / h_RK3); the substep is exactly h_RK3/frac when h is
    a whole number of them (the RefSweep grid), else h / n (<= h_RK3/frac)"""
    x = float(frac) * float(h) / float(h_rk3)
    n = max(1, int(math.ceil(x - 1e-9)))
    sub = float(h_rk3) / frac if abs(n * (float(h_rk3) / frac) - float(h)) <= 1e-12 * float(h) else float(h) / n
    return n, sub


def rk3_reference(step, u0, h, h_rk3, frac=4):
    """u_ref(t0 + h) from u0: n equal RK3 substeps (step = the jitted reference step(u, dt))"""
    n, sub = n_substeps(h, h_rk3, frac)
    u = u0
    for _ in range(n):
        u = step(u, sub)
    return u, n, sub


def hermite_weights(r):
    """gamma = N[-r,0,0,1,1] (confluent 4th divided difference in s) as weights on (N(-r), N(0), dN/ds(0), N(1),
    dN/ds(1)); closed form of pstop_coderead_1to4 2(b)"""
    r = float(r)
    den = r * r * (r + 1.0) ** 2
    return dict(Nm=1.0 / den, N0=(2 * r ** 3 + 3 * r ** 2 - 1.0) / den, D0=(r ** 3 + 2 * r ** 2 + r) / den,
                N1=-(2 * r ** 3 + 3 * r ** 2) / den, D1=(r ** 3 + r ** 2) / den)


def hermite_weights_generic(r):
    """the same weights from the definition (independent check): the functionals applied to s^k, k = 0..4, must give the
    leading coefficient of the interpolant, i.e. (0, 0, 0, 0, 1)"""
    import numpy as np
    r = float(r)
    A = np.zeros((5, 5))
    for k in range(5):
        A[k] = [(-r) ** k, 1.0 if k == 0 else 0.0, 1.0 if k == 1 else 0.0, 1.0, float(k)]
    w = np.linalg.solve(A, np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
    return dict(zip(("Nm", "N0", "D0", "N1", "D1"), (float(x) for x in w)))


def hermite_parts(w, h, um, u0, u1, fm, f0, f1, Jf0, Jf1):
    """gamma = a_f - L a_u (ONE L apply, as rhem3's alpha_parts):
         N_i = f_i - L u_i;  dN/ds_i = h (J.f_i - L f_i)
         a_f = w_m fm + w_0 f0 + w_1 f1 + h (w_D0 J.f0 + w_D1 J.f1)
         a_u = w_m um + w_0 u0 + w_1 u1 + h (w_D0 f0 + w_D1 f1)"""
    a_f = w["Nm"] * fm + w["N0"] * f0 + w["N1"] * f1 + h * (w["D0"] * Jf0 + w["D1"] * Jf1)
    a_u = w["Nm"] * um + w["N0"] * u0 + w["N1"] * u1 + h * (w["D0"] * f0 + w["D1"] * f1)
    return a_f, a_u


def hermite_estimate(h, gamma, norm, einv=None):
    """(e_noE, e_E): (h/30)|gamma| and (h/30)|E^-1 gamma| (None without einv)"""
    e0 = HERM_CONST * float(h) * float(norm(gamma))
    e1 = HERM_CONST * float(h) * float(norm(einv(gamma))) if einv is not None else None
    return e0, e1


def prev_level(t0, h, macro, accepted, rtol=1e-6):
    """(u_prev, t_prev, source): the latest accepted level before t0 (times matched to rtol x h).  macro = dict(t_n, dt,
    u_m); accepted = [(t0_i, h_i, u0_i, name)] of the step's accepted pieces.  A piece starting at t_n -> u_(n-1); else
    the start of the accepted piece that ends at t0"""
    tol = rtol * float(h)
    best = None
    for (ta, ha, ua, name) in accepted:
        if abs(ta + ha - t0) <= tol and ta < t0 - tol:
            if best is None or ta > best[1]:
                best = (ua, ta, "accepted piece %s" % name)
    if best is not None:
        return best
    if macro is not None and abs(t0 - macro["t_n"]) <= tol and macro.get("u_m") is not None:
        return macro["u_m"], macro["t_n"] - macro["dt"], "macro u_(n-1)"
    return None, None, "none (no accepted level ends at t0)"


# ------------------------------------------------------------------------------------------------ law / lag (stdlib)
def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return None
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def c_law(case, c, win=LAW_WIN, nmin=LAW_MIN):
    """C(case, c): median of the triples within +-win h_RK3 of c (at least nmin), else the case median"""
    tr = C_TRIPLES[case]
    near = [C for (cc, C) in tr if abs(cc - c) <= win]
    if len(near) >= nmin:
        return _median(near), "median of %d triples within +-%g h_RK3" % (len(near), win)
    return _median([C for _c, C in tr]), "case median (%d triples)" % len(tr)


def add_law_lag(rows, e_key):
    """rows of one (case, N) sequence IN SOLVE ORDER: adds e_law, ratio_law, e_lag (previous piece with a value,
    rescaled by (h/h_prev)^5), ratio_lag, lag_src, lag_same_step"""
    prev = None
    for r in rows:
        size = r["h"] / r["h_rk3"] if r.get("h_rk3") else None
        e = r.get(e_key)
        if size is not None:
            C, src = c_law(r["case"], r["c_law_at"])
            r["C_law"], r["law_src"] = C, src
            r["e_law"] = C * size ** 5
            r["ratio_law"] = (e / r["e_law"]) if (e is not None and r["e_law"] > 0) else None
            r["C_meas"] = (e / size ** 5) if e is not None else None
        if prev is not None and e is not None:
            r["e_lag"] = prev[e_key] * (r["h"] / prev["h"]) ** 5
            r["ratio_lag"] = e / r["e_lag"] if r["e_lag"] > 0 else None
            r["lag_src"] = prev["key"]
            r["lag_same_step"] = prev.get("sid") == r.get("sid")
        else:
            r["e_lag"], r["ratio_lag"], r["lag_src"], r["lag_same_step"] = None, None, None, None
        if e is not None:
            prev = r
    return rows


# ------------------------------------------------------------------------------------------------ the piece loop (generic)
def run_loop(items, out, stage, case, work, log=say):
    """resumable: an item whose marker is done is skipped; work(item) -> dict (marker body); an exception writes
    <key>.err.json (kept for the record) and the loop goes on; returns (rc, counts)"""
    cnt = dict(done_before=0, done=0, failed=0, nonfinite=0)
    rc = 0
    for it in items:
        if is_done(out, stage, case, it["key"]):
            cnt["done_before"] += 1
            continue
        t1 = time.perf_counter()
        try:
            body = work(it)
        except Exception as ex:                                # noqa: BLE001
            cnt["failed"] += 1
            rc = max(rc, 1)
            wjson(marker_path(out, stage, case, it["key"]).replace(".json", ".err.json"),
                  dict(key=it["key"], error="%s: %s" % (type(ex).__name__, ex), tb=traceback.format_exc()))
            log("%s %s FAILED %s" % (stage, it["key"], ex))
            continue
        body = dict(body, key=it["key"], ok=True, wall_s=time.perf_counter() - t1)
        if not body.get("finite", True):
            cnt["nonfinite"] += 1
            rc = max(rc, 3)
        wjson(marker_path(out, stage, case, it["key"]), body)
        ep = marker_path(out, stage, case, it["key"]).replace(".json", ".err.json")
        if os.path.exists(ep):
            os.remove(ep)
        cnt["done"] += 1
    return rc, cnt


# ------------------------------------------------------------------------------------------------ saved steps (format)
# The recorder's REAL layout, read from its code (nof_core.StepSaver.end, diag-recorder-20261111 e7623a7f / a81acfca, the
# code of the job tree 5e7cde3e; nof.py arm_dir + run): <out>/<case>/N<NNNN>/<arm>/saved_states/ holds one step_XXXX.npz
# per saved whole step and ONE index.csv (one row per saved array, appended step by step).  Arrays: S_<k> = the step's
# macro history (S_u = u_n, S_um = u_(n-1), S_uq = u_(n-2), S_f, S_fm, S_fq, S_Jf; rhem3's S dict), out_u = the accepted
# output, and per solve j of the step: sJJ_u0 (piece: its start state; full attempt: the PREDICTOR, its start is S_u),
# sJJ_uP (pieces only: the initial iterate), sJJ_last (ok: the returned state; failed: the last pass's u_k + D_k).
# 'solve' = the recorder's run-global solve id (= solves.csv / passes.csv 'solve'); 'step' = its step index.
SAVED_INDEX_COLS = ("step", "t", "file", "name", "role", "solve", "j", "kind", "attempt", "depth", "h", "t0", "parent",
                    "ok", "accepted", "npass", "reason", "shape", "dtype")          # StepSaver.end 'cols', verbatim
_IDX_INT = ("step", "solve", "j", "depth", "parent", "ok", "accepted", "npass")
_IDX_FLOAT = ("t", "h", "t0")
_IDX_TEXT = ("file", "name", "role", "kind", "attempt", "reason", "shape", "dtype")
assert sorted(_IDX_INT + _IDX_FLOAT + _IDX_TEXT) == sorted(SAVED_INDEX_COLS)


def _idx_val(col, s):
    """one index.csv cell by its declared type (the recorder writes None as '', floats by repr, ints / bools as text)"""
    s = "" if s is None else str(s).strip()
    if s in ("", "None"):
        return None
    if col in _IDX_TEXT:
        return s
    if s in ("True", "False"):
        return int(s == "True")
    if col in _IDX_INT:
        v = float(s)
        if v != int(v):
            raise ValueError("index.csv %s = %r is not an integer" % (col, s))
        return int(v)
    return float(s)


def read_saved_index(path):
    """index.csv -> typed rows; the header must be exactly the recorder's column list (refused otherwise)"""
    import csv
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        hdr = tuple(rd.fieldnames or ())
        if hdr != SAVED_INDEX_COLS:
            raise ValueError("%s: header %s != the recorder's StepSaver columns %s" % (path, hdr, SAVED_INDEX_COLS))
        return [{c: _idx_val(c, r.get(c)) for c in SAVED_INDEX_COLS} for r in rd]


def saved_layout(sdir):
    """ONE saved_states folder -> {step: dict(step, t, file, path, macro {k: array name}, out, solves {solve id: dict(
    solve, j, kind, attempt, depth, h, t0, parent, ok, accepted, npass, reason, arrays {u0 | uP | last: array name})})}"""
    steps = {}
    for r in read_saved_index(os.path.join(sdir, "index.csv")):
        st = steps.setdefault(r["step"], dict(step=r["step"], t=r["t"], file=r["file"], path=os.path.join(sdir, r["file"]),
                                              macro={}, out=None, solves={}))
        if (st["t"], st["file"]) != (r["t"], r["file"]):
            raise ValueError("%s step %s: t / file differ between index rows" % (sdir, r["step"]))
        nm = r["name"]
        if r["solve"] is None:                               # macro history / output rows
            if nm and nm.startswith("S_"):
                st["macro"][nm[2:]] = nm
            elif nm == "out_u":
                st["out"] = nm
            continue
        sv = st["solves"].setdefault(r["solve"], {c: r[c] for c in ("solve", "j", "kind", "attempt", "depth", "h", "t0",
                                                                    "parent", "ok", "accepted", "npass", "reason")})
        sv.setdefault("arrays", {})
        if nm:
            pre, _, role = nm.partition("_")
            if pre != "s%02d" % r["j"] or role not in ("u0", "uP", "last"):
                raise ValueError("%s step %s: array %r does not belong to solve %s (j %s)" % (sdir, r["step"], nm,
                                                                                               r["solve"], r["j"]))
            sv["arrays"][role] = nm
    return steps


def saved_case_dirs(root, case, arm):
    """the saved_states folders of (case, arm) under root: <..>/<case>/N<NNNN>/<arm>/saved_states (nof.py arm_dir; the
    smoke folder '<arm>_smoke' and every other arm never match) -> [(sdir, N folder name)]"""
    out = []
    for p in sorted(glob.glob(os.path.join(root, "**", "saved_states", "index.csv"), recursive=True)):
        sdir = os.path.dirname(p)
        adir = os.path.dirname(sdir)
        ndir = os.path.dirname(adir)
        if os.path.basename(adir) != arm or os.path.basename(os.path.dirname(ndir)) != case:
            continue
        out.append((sdir, os.path.basename(ndir)))
    return out


def saved_items(root, case, arm="A"):
    """every fallback PIECE (accepted and rejected) of every saved whole step of (case, arm): items {key, sdir, nfold,
    step, solve, h}; key = <N folder>__step_XXXX__sNNNNN (solve = the recorder's solve id)"""
    items = []
    for sdir, nfold in saved_case_dirs(root, case, arm):
        lay = saved_layout(sdir)
        for i in sorted(lay):
            for sid in sorted(lay[i]["solves"]):
                sv = lay[i]["solves"][sid]
                if sv["kind"] != "piece":
                    continue
                items.append(dict(key="%s__step_%04d__s%05d" % (nfold, i, sid), sdir=sdir, nfold=nfold, step=i, solve=sid,
                                  h=float(sv["h"])))
    return items


def step_dt(st):
    """the step's dt = the h of its full attempts (every saved step begins with one; all carry the step's dt)"""
    hs = sorted({float(sv["h"]) for sv in st["solves"].values() if sv["kind"] == "full"})
    if len(hs) > 1:
        raise ValueError("step %s: full attempts with different h %s" % (st["step"], hs))
    return hs[0] if hs else None


def saved_piece_row(cx, it, st, z, arm, case):
    """parts (2) + (3) on ONE saved piece (st = saved_layout()[step], z = its npz).  cx: norm(a) (the solver's own norm),
    finite(a), ref(u0, h), prob (f, jvp, Lmake), einv_at(uL, h), h_rk3, t0, np, jnp.
    nu_state = 1 + |u^P| in the solver norm, recomputed from the SAVED initial iterate (rhem3 _onestep_1d_solve:
    nu = 1 + p.norm(u_P), the nu its _piece_v3 floor reads).  The log's nu (floor_thr / floor) is the independent source
    postrun_diag checks it against."""
    np, jnp = cx.np, cx.jnp
    sv = st["solves"][it["solve"]]
    ar = sv["arrays"]
    h, t0 = float(sv["h"]), float(sv["t0"])
    row = dict(stage="saved", arm=arm, case=case, N=it.get("nfold"), step=st["step"], solve=sv["solve"], piece=sv["solve"],
               j=sv["j"], kind=sv["kind"], depth=sv["depth"], parent=sv["parent"], ok=sv["ok"],
               accepted=bool(sv["accepted"]), reason=sv["reason"], npass=sv["npass"], h=h, t0=t0, h_rk3=cx.h_rk3,
               size=h / cx.h_rk3, c_piece=(t0 - cx.t0) / cx.h_rk3, c_step=(float(st["t"]) - cx.t0) / cx.h_rk3,
               step_file=st["file"])
    if "uP" not in ar or "u0" not in ar:
        raise KeyError("step %s solve %s: piece without u0 / uP arrays (%s)" % (st["step"], sv["solve"], sorted(ar)))
    nu = 1.0 + cx.norm(jnp.asarray(np.asarray(z[ar["uP"]], dtype=np.float64)))
    row.update(nu_state=nu, nu_state_src="1 + norm(saved u^P) (rhem3 piece nu)")
    if "last" not in ar:
        row.update(e_prod=None, u1_key=None, finite=math.isfinite(nu), herm_label="reconstructed",
                   herm_skip="no iterate saved (failed before its first pass)")
        return row
    u0 = jnp.asarray(np.asarray(z[ar["u0"]], dtype=np.float64))
    u1 = jnp.asarray(np.asarray(z[ar["last"]], dtype=np.float64))
    ur, n, sub = cx.ref(u0, h)
    e = cx.norm(u1 - ur)
    row.update(n_sub=n, u1_key=ar["last"], e_prod=e, e_over_nu_state=e / nu, du_piece=cx.norm(ur - u0),
               finite=cx.finite(ur) and cx.finite(u1) and math.isfinite(e) and math.isfinite(nu))
    # (3) the Hermite estimate, reconstructed (drives nothing)
    dt = step_dt(st)
    um = st["macro"].get("um")
    macro = dict(t_n=float(st["t"]), dt=dt, u_m=um) if (dt is not None and um is not None) else None
    acc = [(float(q["t0"]), float(q["h"]), q["arrays"]["u0"], str(q["solve"])) for q in st["solves"].values()
           if q["kind"] == "piece" and q["accepted"] and q["solve"] != sv["solve"] and "u0" in q["arrays"]]
    up, tp, src = prev_level(t0, h, macro, acc)
    row.update(herm_label="reconstructed", herm_prev=src)
    if up is None:
        row.update(herm_r=None, e_herm_noE=None, e_herm_E=None, herm_skip=src)
        return row
    r = (t0 - tp) / h
    w = hermite_weights(r)
    um_ = jnp.asarray(np.asarray(z[up], dtype=np.float64))
    fm, f0, f1 = cx.prob.f(um_, tp), cx.prob.f(u0, t0), cx.prob.f(u1, t0 + h)
    Jf0, Jf1 = cx.prob.jvp(u0, f0), cx.prob.jvp(u1, f1)
    a_f, a_u = hermite_parts(w, h, um_, u0, u1, fm, f0, f1, Jf0, Jf1)
    L, einv = cx.einv_at(u1, h)
    gamma = a_f - L.apply(a_u)
    e0, e1 = hermite_estimate(h, gamma, cx.norm, einv)
    row.update(herm_r=r, herm_weights=w, herm_L_at="u1 (the piece result)", herm_Jf="exact (prob.jvp)",
               e_herm_noE=e0, e_herm_E=e1, ratio_herm_noE=(e0 / e if e > 0 else None),
               ratio_herm_E=(e1 / e if e > 0 else None), gamma_norm=cx.norm(gamma))
    return row


# ------------------------------------------------------------------------------------------------ jax side
class Ctx:
    """one process = one case: the generator's wiring (n2d3.jax_side: g10p.wire -> ltj.wire('2') + the smooth flux),
    the case (nnj.case_of, window 2000), the jitted reference step (= RefSweep's), the production norm"""

    def __init__(self, case_name, refsweep=False):
        for _d in (os.path.join(S5, "nn2_data_v3", "code"),):
            if _d not in sys.path:
                sys.path.insert(0, _d)
        import n2d3 as N3                                       # sets the tree's path order (stamped tree first)
        self.N3 = N3
        self.G1, self.H, self.NJ, self.np, self.jax, self.jnp, self.R3 = N3.jax_side()
        from integrators.baseline import rk3 as RK
        self.case = self.NJ.case_of(case_name, N3.NM.WINDOW)
        if getattr(self.case, "sfc", None) is None:
            raise SystemExit("ref_pieces: the case is not on the smooth flux")
        self.prob = self.case.prob
        self.step = RK.make_rk3(self.prob._f, jit=self.jax.jit)
        self.h_rk3, self.t0 = float(self.case.h), float(self.case.t0)
        self.sweep = None
        if refsweep:
            ns = argparse.Namespace(out=N3.env("G10P_SRC_OUT"), work=N3.env("G10P_SRC_WORK"))
            rf, _ = self.H.load_ref(ns, self.case)
            self.sweep = N3.RefSweep(self.case, rf.state, self.jax, self.jnp, self.np)

    def norm(self, a):
        return float(self.prob.norm(a))

    def finite(self, a):
        return bool(self.jnp.all(self.jnp.isfinite(a)))

    def weights(self):
        np = self.np
        w = np.asarray(self.prob.w)
        if w.size == 5:
            return [float(x) for x in w.ravel()]
        return [float(np.asarray(w[i]).ravel()[0]) for i in range(w.shape[0])]

    def meta(self):
        w = self.weights()
        wf = W_FIT.get(self.case.name)
        rel = (max(abs(a - b) / abs(b) for a, b in zip(w, wf)) if wf and len(w) == len(wf) else None)
        return dict(case=self.case.name, h_rk3=self.h_rk3, t0_case=self.t0, norm_weights=w, norm_weights_fit=wf,
                    norm_weights_fit_max_rel_diff=rel, device=str(self.jax.devices()[0]),
                    reference="integrators.baseline.rk3.make_rk3(case.prob._f, jit=jax.jit) = n2d3.RefSweep's step",
                    job=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename if hasattr(os, "uname") else None)

    def ref(self, u0, h, frac=4):
        u, n, sub = rk3_reference(self.step, u0, h, self.h_rk3, frac)
        self.jax.block_until_ready(u)
        return u, n, sub

    # ---- (3): E^-1 by rhem3's partial fractions on the problem's own shifted solve
    def einv_at(self, uL, h):
        L = self.prob.Lmake(uL)
        R3, jnp = self.R3, self.jnp

        def einv(v):
            w1, _ = L.solve(R3.G1, v, h)
            w2, _ = L.solve(R3.G2, v, h)
            return R3.C1 * w1 + 2.0 * jnp.real(R3.C2 * w2)
        return L, einv


def check_failures(out, case=None):
    """the failed reference checks among the check markers (of one case, or all): check A verdict != OK (reference not
    converged enough, or e_piece = 0 so the test cannot pass); check B start or end not bit-exact (a skipped piece, off
    the quarter-h_RK3 grid, is not a failure).  -> list of WARNING texts"""
    bad = []
    for r in _markers(out, "checks"):
        if case is not None and r.get("case") != case:
            continue
        if r.get("stage") == "h8" and r.get("verdict") != "OK":
            bad.append("check A (h_RK3/4 vs h_RK3/8) FAILED on %s %s: |u4 - u8| = %s, e(h/4) = %s, ratio %s > %g (%s)" % (
                r.get("case"), r.get("key"), _fmt(r.get("d48")), _fmt(r.get("e4")), _fmt(r.get("d48_over_e4")), H8_OK,
                r.get("verdict")))
        elif r.get("stage") == "refcheck" and not r.get("skipped") and not (r.get("u0_bit_exact") and
                                                                              r.get("uref_bit_exact")):
            bad.append("check B (stored grid) FAILED on %s %s: u0 bit-exact %s (max %s), u_ref bit-exact %s (max %s)" % (
                r.get("case"), r.get("key"), r.get("u0_bit_exact"), _fmt(r.get("u0_vs_sweep_maxabs")),
                r.get("uref_bit_exact"), _fmt(r.get("uref_vs_sweep_maxabs"))))
    return bad


def _cap(items, a, stage):
    """--max k (smoke only): at most k pieces still to do"""
    if not a.max:
        return items
    return [it for it in items if not is_done(a.out, stage, a.case, it["key"])][:a.max]


def cmd_run(a):
    out = a.out
    plan = rjson(refdir(out, "plan_reduced.json"))
    mine = [p for p in plan["pieces"] if p["case"] == a.case]
    items = _cap(shard_of(mine, a.shard, a.nshard, cost=lambda p: p["h"]), a, "reduced")
    say("reduced %s shard %d/%d: %d of %d pieces (plan total %d, expected %d)" % (
        a.case, a.shard, a.nshard, len(items), len(mine), plan["n_pieces"], plan["expected"]))
    cx = Ctx(a.case, refsweep=(a.shard == 0 and not a.no_refcheck))
    np, jnp = cx.np, cx.jnp
    wjson(refdir(out, "meta", "%s_reduced_%d.json" % (a.case, a.shard)), cx.meta())

    def work(p):
        z = np.load(p["file"])
        u0, us = jnp.asarray(np.asarray(z["un"], dtype=np.float64)), jnp.asarray(np.asarray(z["ustar"], dtype=np.float64))
        ur, n, sub = cx.ref(u0, p["h"])
        e = cx.norm(us - ur)
        return dict(p, stage="reduced", h_rk3=cx.h_rk3, size=p["h"] / cx.h_rk3, n_sub=n, sub_over_hrk3=sub / cx.h_rk3,
                    c_piece=(p["t0"] - cx.t0) / cx.h_rk3, e_piece=e, e_over_nu=e / p["nu"],
                    du_piece=cx.norm(ur - u0), ustar_minus_u0=cx.norm(us - u0),
                    finite=cx.finite(ur) and cx.finite(us) and math.isfinite(e), norm="case.prob.norm (production)")
    rc, cnt = run_loop(items, out, "reduced", a.case, work)
    say("reduced %s shard %d: %s rc %d" % (a.case, a.shard, cnt, rc))
    if a.shard == 0:                                            # checks A and B (own markers, resumable)
        byk = {p["key"]: p for p in mine}
        h8 = [byk[k] for k in plan["h8"] if k in byk][:a.max or None]

        def work8(p):
            z = np.load(p["file"])
            u0, us = jnp.asarray(np.asarray(z["un"], dtype=np.float64)), jnp.asarray(np.asarray(z["ustar"], dtype=np.float64))
            u4, n4, s4 = cx.ref(u0, p["h"], 4)
            u8, n8, s8 = cx.ref(u0, p["h"], 8)
            e4, e8, d48 = cx.norm(us - u4), cx.norm(us - u8), cx.norm(u4 - u8)
            return dict(p, stage="h8", size=p["h"] / cx.h_rk3, n4=n4, n8=n8, e4=e4, e8=e8, d48=d48,
                        d48_over_e4=d48 / e4 if e4 > 0 else None, verdict=("OK" if e4 > 0 and d48 <= H8_OK * e4 else
                                                                            "REFERENCE NOT CONVERGED ENOUGH"),
                        finite=math.isfinite(d48))
        r8, c8 = run_loop([dict(p, key="h8_" + p["key"]) for p in h8], out, "checks", a.case, work8)
        say("check A (h/4 vs h/8) %s: %s rc %d" % (a.case, c8, r8))
        rc = max(rc, r8)
        if cx.sweep is not None:
            rcp = [byk[k] for k in plan["refcheck"] if k in byk][:a.max or None]

            def workB(p):
                size = p["h"] / cx.h_rk3
                if abs(4 * size - round(4 * size)) > 1e-9:
                    return dict(p, stage="refcheck", skipped="size %.6g not on the quarter-h_RK3 grid" % size)
                z = np.load(p["file"])
                u0 = jnp.asarray(np.asarray(z["un"], dtype=np.float64))
                ur, n, sub = cx.ref(u0, p["h"])
                ua, src_a = cx.sweep.at(p["c_start"])
                ub, src_b = cx.sweep.at(p["c_start"] + size)
                d0 = float(jnp.max(jnp.abs(u0 - ua)))
                d1 = float(jnp.max(jnp.abs(ur - ub)))
                return dict(p, stage="refcheck", size=size, u0_vs_sweep_maxabs=d0, uref_vs_sweep_maxabs=d1,
                            u0_bit_exact=d0 == 0.0, uref_bit_exact=d1 == 0.0, src_start=src_a, src_end=src_b,
                            rel_uref_vs_sweep=cx.norm(ur - ub) / max(cx.norm(ub), 1e-300), rule="record only")
            rB, cB = run_loop([dict(p, key="refcheck_" + p["key"]) for p in rcp], out, "checks", a.case, workB)
            say("check B (stored grid) %s: %s rc %d" % (a.case, cB, rB))
            rc = max(rc, rB)
        fails = check_failures(out, a.case)
        for f in fails:
            say("WARNING " + f)
        if fails:
            rc = max(rc, RC_CHECK)
    wjson(refdir(out, "done", "reduced_%s_%d_of_%d.json" % (a.case, a.shard, a.nshard)),
          dict(rc=rc, counts=cnt, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    return rc


def cmd_saved(a):
    out = a.out
    items = _cap(shard_of(saved_items(a.saved, a.case, a.arm), a.shard, a.nshard, cost=lambda p: p["h"]), a,
                 "saved_" + a.arm)
    say("saved %s arm %s shard %d/%d: %d pieces under %s" % (a.case, a.arm, a.shard, a.nshard, len(items), a.saved))
    if not items:
        say("saved: no saved piece of case %s arm %s under %s (<case>/N*/<arm>/saved_states/index.csv)" % (
            a.case, a.arm, a.saved))
        return 2
    cx = Ctx(a.case)
    wjson(refdir(out, "meta", "%s_saved_%s_%d.json" % (a.case, a.arm, a.shard)), cx.meta())
    rc, cnt = run_loop(items, out, "saved_" + a.arm, a.case, saved_worker(cx, a.arm, a.case))
    say("saved %s arm %s shard %d: %s rc %d" % (a.case, a.arm, a.shard, cnt, rc))
    wjson(refdir(out, "done", "saved_%s_%s_%d_of_%d.json" % (a.arm, a.case, a.shard, a.nshard)),
          dict(rc=rc, counts=cnt, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    return rc


def saved_worker(cx, arm, case):
    """work(item) for run_loop: the layout of each saved_states folder and the current step's npz are cached"""
    lays, npz = {}, {}

    def work(it):
        if it["sdir"] not in lays:
            lays[it["sdir"]] = saved_layout(it["sdir"])
        st = lays[it["sdir"]][it["step"]]
        if npz.get("path") != st["path"]:
            npz.clear()
            npz.update(path=st["path"], z=cx.np.load(st["path"]))
        return saved_piece_row(cx, it, st, npz["z"], arm, case)
    return work


# ------------------------------------------------------------------------------------------------ report (stdlib)
def _fmt(x, f="%.3g"):
    return (f % x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else "-"


def _csv(path, rows, cols):
    import csv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([("" if r.get(c) is None else r.get(c)) for c in cols])


def _markers(out, stage):
    rows = []
    for p in sorted(glob.glob(refdir(out, stage, "*", "*.json"))):
        if p.endswith(".err.json"):
            continue
        d = rjson(p)
        if d.get("ok"):
            rows.append(d)
    return rows


def _cells(rows, keyf, val):
    tab = {}
    for r in rows:
        v = r.get(val)
        if v is None:
            continue
        tab.setdefault(keyf(r), []).append(v)
    return tab


# saved_<arm>_pieces.csv (postrun_diag --hermite reads it): 'solve' = the recorder's solve id (join key with step and
# case), nu_state = 1 + |u^P| recomputed from the saved state (absolute e values; postrun divides by the LOG's nu)
SAVED_REPORT_COLS = ["key", "arm", "case", "N", "step", "solve", "piece", "j", "kind", "depth", "parent", "ok", "accepted",
                     "reason", "npass", "h", "size", "t0", "c_piece", "c_step", "nu_state", "nu_state_src", "n_sub",
                     "u1_key", "e_prod", "e_over_nu_state", "herm_label", "herm_prev", "herm_skip", "herm_r",
                     "e_herm_noE", "e_herm_E", "ratio_herm_noE", "ratio_herm_E", "C_law", "e_law", "ratio_law", "e_lag",
                     "ratio_lag", "lag_src", "finite", "wall_s"]


def cmd_report(a):
    out = a.out
    md = ["# Task R: piece reference errors (record only; drives nothing)", ""]
    fails = check_failures(out)
    md += ["WARNING: " + f for f in fails] + ([""] if fails else [])
    plan = rjson(refdir(out, "plan_reduced.json")) if os.path.exists(refdir(out, "plan_reduced.json")) else None
    red = _markers(out, "reduced")
    errs = len(glob.glob(refdir(out, "reduced", "*", "*.err.json")))
    seqs = {}
    for r in red:
        r["c_law_at"] = r["c_start"]
        seqs.setdefault((r["case"], r["N"]), []).append(r)
    for k in seqs:
        seqs[k].sort(key=lambda r: (r["step"], r["solve"]))
        add_law_lag(seqs[k], "e_piece")
    cols = ["key", "case", "N", "step", "solve", "depth", "status", "reason", "h", "size", "t0", "c_start", "c_piece",
            "nu", "n_sub", "e_piece", "e_over_nu", "C_meas", "C_law", "law_src", "e_law", "ratio_law", "e_lag", "ratio_lag",
            "lag_src", "lag_same_step", "du_piece", "ustar_minus_u0", "finite", "wall_s"]
    allr = [r for k in sorted(seqs) for r in seqs[k]]
    _csv(refdir(out, "report", "reduced_pieces.csv"), allr, cols)
    md += ["## (1) the stored piece solves of the data run (u* = tight root; e = |u* - u_ref|, production norm)", "",
           "pieces with a marker: %d (plan %s, expected %d); failed (err.json): %d; non-finite: %d" % (
               len(red), plan["n_pieces"] if plan else "-", N_REDUCED_EXPECTED, errs,
               sum(1 for r in red if not r.get("finite", True))), ""]
    md += ["Per case x rung x depth x status: n, e_piece min / median / max, e / C h^5 (fitted law) min / median / max, "
           "e / lagged-rule min / median / max.  The full per-piece table is reduced_pieces.csv.", "",
           "| case | N | depth | status | n | e min | e med | e max | e/law min | e/law med | e/law max | e/lag min | "
           "e/lag med | e/lag max |", "|" + "---|" * 14]
    kf = lambda r: (r["case"], r["N"], r["depth"], r["status"])                    # noqa: E731
    E, RL, RG = _cells(allr, kf, "e_piece"), _cells(allr, kf, "ratio_law"), _cells(allr, kf, "ratio_lag")
    for k in sorted(E, key=lambda k: (k[0], -k[1], k[2] if k[2] is not None else -1, str(k[3]))):
        e, rl, rg = sorted(E[k]), sorted(RL.get(k, [])), sorted(RG.get(k, []))
        md.append("| %s | %d | %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            k[0], k[1], k[2], k[3], len(e), _fmt(e[0]), _fmt(_median(e)), _fmt(e[-1]),
            _fmt(rl[0] if rl else None), _fmt(_median(rl)), _fmt(rl[-1] if rl else None),
            _fmt(rg[0] if rg else None), _fmt(_median(rg)), _fmt(rg[-1] if rg else None)))
    chk = _markers(out, "checks")
    h8 = [r for r in chk if r.get("stage") == "h8"]
    rb = [r for r in chk if r.get("stage") == "refcheck"]
    _csv(refdir(out, "report", "check_h4_vs_h8.csv"), h8, ["key", "case", "N", "depth", "size", "n4", "n8", "e4", "e8",
                                                            "d48", "d48_over_e4", "verdict"])
    _csv(refdir(out, "report", "check_stored_grid.csv"), rb, ["key", "case", "N", "c_start", "size", "u0_vs_sweep_maxabs",
                                                               "uref_vs_sweep_maxabs", "u0_bit_exact", "uref_bit_exact",
                                                               "rel_uref_vs_sweep", "skipped"])
    md += ["", "## Check A: RK3 h_RK3/4 against h_RK3/8 (%d pieces; OK when |u_ref4 - u_ref8| <= %g e_piece)" % (
        len(h8), H8_OK), "", "| piece | case | size (h_RK3) | e (h/4) | e (h/8) | |u4 - u8| | ratio | verdict |",
        "|---|---|---|---|---|---|---|---|"]
    for r in h8:
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (r["key"], r["case"], _fmt(r["size"]), _fmt(r["e4"]),
                                                              _fmt(r["e8"]), _fmt(r["d48"]), _fmt(r["d48_over_e4"]),
                                                              r["verdict"]))
    md += ["", "## Check B: start / end on the stored reference grid (record only; bit-exact expected)", "",
           "| piece | case | c | size | u0 bit-exact | u_ref bit-exact | max |u_ref - sweep| |", "|---|---|---|---|---|---|---|"]
    for r in rb:
        md.append("| %s | %s | %s | %s | %s | %s | %s |" % (r["key"], r["case"], _fmt(r.get("c_start")),
                                                            _fmt(r.get("size")), r.get("u0_bit_exact"),
                                                            r.get("uref_bit_exact"), _fmt(r.get("uref_vs_sweep_maxabs"))))
    metas = [rjson(p) for p in sorted(glob.glob(refdir(out, "meta", "*.json")))]
    md += ["", "## Norm weights (production case.prob.w vs the fitted weights, record only)", ""]
    for m in metas:
        md.append("- %s: max rel diff %s (%s)" % (m["case"], _fmt(m.get("norm_weights_fit_max_rel_diff")),
                                                 m.get("device")))
    # (2) + (3)
    for arm_dir in sorted(glob.glob(refdir(out, "saved_*"))):
        arm = os.path.basename(arm_dir)[len("saved_"):]
        sv = _markers(out, "saved_" + arm)
        sq = {}
        for r in sv:                                         # key = the marker's (N folder, step, recorder solve id)
            r["c_law_at"] = r["c_step"]
            r["sid"] = r["step"]
            sq.setdefault((r["case"], str(r.get("N"))), []).append(r)
        for k in sq:
            sq[k].sort(key=lambda r: (int(r["step"]), int(r["solve"])))   # solve order: step, then the recorder's id
            add_law_lag(sq[k], "e_prod")
        rows = [r for k in sorted(sq) for r in sq[k]]
        _csv(refdir(out, "report", "saved_%s_pieces.csv" % arm), rows, SAVED_REPORT_COLS)
        md += ["", "## (2)+(3) arm %s saved steps: e_prod = |u1 - u_ref| (u1 = accepted state / last iterate); Hermite "
                   "estimate RECONSTRUCTED (drives nothing)" % arm, "",
               "| case | depth | accepted | n | e_prod med | herm noE / e med (min-max) | herm E / e med (min-max) | "
               "e / law med | e / lag med |", "|---|---|---|---|---|---|---|---|---|"]
        kf2 = lambda r: (r["case"], r["depth"], r["accepted"])                     # noqa: E731
        Ep, H0, H1 = _cells(rows, kf2, "e_prod"), _cells(rows, kf2, "ratio_herm_noE"), _cells(rows, kf2, "ratio_herm_E")
        L2, G2 = _cells(rows, kf2, "ratio_law"), _cells(rows, kf2, "ratio_lag")
        for k in sorted(Ep, key=lambda k: (k[0], k[1] if k[1] is not None else -1, str(k[2]))):
            h0, h1 = sorted(H0.get(k, [])), sorted(H1.get(k, []))
            md.append("| %s | %s | %s | %d | %s | %s (%s-%s) | %s (%s-%s) | %s | %s |" % (
                k[0], k[1], k[2], len(Ep[k]), _fmt(_median(Ep[k])), _fmt(_median(h0)), _fmt(h0[0] if h0 else None),
                _fmt(h0[-1] if h0 else None), _fmt(_median(h1)), _fmt(h1[0] if h1 else None), _fmt(h1[-1] if h1 else None),
                _fmt(_median(L2.get(k, []))), _fmt(_median(G2.get(k, [])))))
    md += ["", "Medians in these tables are cell summaries for diagnosis; the per-piece csv files are the result."]
    with open(refdir(out, "report", "REF_PIECES.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    say("report: %d reduced pieces (%d failed), %d checks (%d FAILED) -> %s" % (len(red), errs, len(chk), len(fails),
                                                                           refdir(out, "report")))
    for f in fails:
        say("WARNING " + f)
    return RC_CHECK if fails else 0


def cmd_plan(a):
    pl = build_plan(a.steps)
    wjson(refdir(a.out, "plan_reduced.json"), pl)
    by = {c: sum(1 for p in pl["pieces"] if p["case"] == c) for c in CASES}
    say("plan: %d steps, %d piece solves with a stored root %s (expected %d)%s; kept without a file %d; check A %d pieces, "
        "check B %d" % (pl["n_steps"], pl["n_pieces"], by, N_REDUCED_EXPECTED,
                       "" if pl["n_pieces"] == N_REDUCED_EXPECTED else "  WARNING: count differs",
                       len(pl["kept_without_file"]), len(pl["h8"]), len(pl["refcheck"])))
    return 0 if pl["n_pieces"] > 0 else 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "run", "saved", "report"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default=None)
    ap.add_argument("--case", default=None, choices=CASES)
    ap.add_argument("--saved", default=None)
    ap.add_argument("--arm", default="A")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--no-refcheck", action="store_true")
    ap.add_argument("--max", type=int, default=0, help="smoke only: at most this many pending pieces (and checks)")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        if not a.steps or not os.path.isdir(a.steps):
            say("plan: --steps %s is not a folder" % a.steps)
            return 2
        return cmd_plan(a)
    if a.cmd == "report":
        return cmd_report(a)
    if a.case is None:
        raise SystemExit("ref_pieces %s: --case %s" % (a.cmd, "|".join(CASES)))
    if a.cmd == "run":
        if not os.path.exists(refdir(a.out, "plan_reduced.json")):
            say("run: no plan (run 'plan' first)")
            return 2
        return cmd_run(a)
    if not a.saved or not os.path.isdir(a.saved):
        say("saved: --saved %s is not a folder" % a.saved)
        return 2
    return cmd_saved(a)


if __name__ == "__main__":
    sys.exit(main())
