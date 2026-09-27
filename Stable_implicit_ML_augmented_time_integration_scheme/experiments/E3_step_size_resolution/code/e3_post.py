"""E3 post-processing of one case (CPU, numpy only):  python e3_post.py --case K1 [--tag _smoke32]

Reads the ladder outputs (runs/<case>/N<N>_m*/output) and the archived 64^3/128^3 snapshots (read-only) and
writes runs/<case>/analysis/{post.csv, populations.json}:

post.csv (long format: case,k,t,pop,field,quantity,variant,value), every value on the stated population:
  ref_rms            rms_P(u_ref(t_k))
  err_rms/err_linf   variant m: u_{dt0/m}(t_k) - u_ref(t_k)                              (m = 1, 2, 4; raw)
  succ_rms           variant "1-2", "2-4": u_{dt0}-u_{dt0/2}, u_{dt0/2}-u_{dt0/4} (reference-free order)
  deriv_rms          variant k<k>_s<S>: rms_P of the 7-node central FD d^k u/dt^k (k = 1..5) of the reference
                     trajectory with spacing S reference steps (S = 8: dt0, S = 4: dt0/2)
  fd1_vs_f           rms_P(FD_1(s=8) - f(u_ref)) / rms_P(f(u_ref)), f through the E2 wrapper (L008)
  local_err_rms      variant m: one step of size dt0/m from u_ref(t_k) minus u_ref(t_k + dt0/m)
  space_err_rms      u_64ref(t128) - R(u_128(t128)), R = 2x2x2 cell average, u_64ref shifted from t_k to the
                     128^3 snapshot time t128 by the Taylor series with the AD derivatives d1u..d5u (FD s = dt0
                     if e3_ad.py has not run); space_taylor_last = rms of the last (k = 5) Taylor term;
                     space_delta = t128 - t_k
  deriv_rms k<k>_ad  AD derivative norms (e3_ad.py);  pe_rms = rms of the RK3 principal error vector PE
  fd_vs_ad           variant k<k>_s<S>: rms(FD_k(S) - AD_k)/rms(AD_k)  (FD spacings S in FD_SPACINGS)
  local_vs_pe        variant m: rms(local_err - h^4 PE)/rms(local_err)  (vector check of PE)
  local_err_rms is divided by (1 - (m/8)^3) (the target's own reference error)
  adapt64_err_rms    the archived ADAPTIVE 64^3 snapshot minus u_64ref shifted to its time (independent
                     diagnostic: the adaptive RK3 run's own time error); adapt64_delta, adapt64_taylor_last
Populations are built from u_ref(t_k) (e3_common.populations) and used for every rung and quantity at t_k;
the 128^3 comparison uses the same 64^3 masks.  T of a state = p/(rho R) of that state (T(R(u_128)) for 128).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

import e3_common as C


def load_snapshots(run_dir):
    """[(t, path)] of an archived run's snapshots/cons_t*.npy, t from each sidecar json (exact)."""
    out = []
    for p in sorted(glob.glob(os.path.join(run_dir, "snapshots", "cons_t*.npy"))):
        js = p[:-4] + ".json"
        t = float(json.load(open(js))["t"]) if os.path.exists(js) else float(os.path.basename(p)[6:-4])
        out.append((t, p))
    return out


def fronts_rs(run_dir, t):
    """Median over rays of the archived run's shock_neggrad radius at the fronts.csv time nearest t (None if absent)."""
    p = os.path.join(run_dir, "tables", "fronts.csv")
    if not os.path.exists(p):
        return None, None
    rd = csv.DictReader(open(p))
    assert rd.fieldnames == ["t", "source", "ray", "quantity", "radius", "flag"], rd.fieldnames   # L022
    allr = list(rd)
    srcs = {r["source"] for r in allr}
    src = "axis_line" if "axis_line" in srcs else sorted(srcs)[0]          # one source only (no mixing)
    rows = [r for r in allr if r["source"] == src and r["quantity"] == "shock_neggrad" and r["flag"] == "ok"]
    assert rows, "fronts.csv without ok shock_neggrad rows: %s" % p
    ts = np.array(sorted({float(r["t"]) for r in rows}))
    tn = float(ts[np.argmin(np.abs(ts - t))])
    rad = [float(r["radius"]) for r in rows if float(r["t"]) == tn]
    return float(np.median(rad)), tn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-archive", action="store_true", help="skip the 64/128 archived-snapshot comparisons")
    ap.add_argument("--start-k", type=int, default=0, help="rungs m=1,2,4 restarted from u_ref(t_K) (folders _sKK)")
    a = ap.parse_args()
    cid, tag = a.case, a.tag
    K = a.start_k
    sfx = ("_s%02d" % K) if K else ""
    plan = json.load(open(C.plan_path(cid, tag)))
    sdir = os.path.dirname(C.plan_path(cid, tag))
    case = json.load(open(os.path.join(sdir, "case.json")))
    gamma, Rg = C.eos_of_case(case)
    N, n_out, out_dt, dt0 = plan["N"], plan["n_out"], plan["out_dt"], plan["dt0"]
    dt_ref = dt0 / C.M_REF
    pops_kind = plan["pops"]
    rd = {m: C.ladder_run_dir(cid, N, m, tag) + (sfx if m != C.M_REF else "") for m in C.LADDER_M}
    for m in C.LADDER_M:
        st = json.load(open(os.path.join(rd[m], "tables", "rung.json")))
        assert st["status"] == "ok", (m, st["status"])          # L018: no post-processing of a poisoned rung
    ref = rd[C.M_REF]
    # UP rungs (restart ladders): dt = M dt0 up to their pre-registered k_last; an instability (abort) is a result:
    # outputs before the abort are used, the abort itself is recorded in populations.json
    ups = {}
    for (M, k_end, hs, _spo, _dtM) in (C.up_rungs(plan, K) if K else []):
        dM = C.ladder_run_dir(cid, N, -M, tag) + sfx
        pj = os.path.join(dM, "tables", "rung.json")
        if os.path.exists(pj):
            ups[M] = {"dir": dM, "k_end": k_end, "h_stab_min": hs, "status": json.load(open(pj))["status"]}
    adir = os.path.join(C.E3, "runs", cid + tag, "analysis" + sfx)
    os.makedirs(adir, exist_ok=True)
    arch64 = arch128 = []
    run64 = run128 = None
    if not a.no_archive and N == 64 and not C.CASES.get(cid, {}).get("own_adaptive"):
        run64 = C.case_run_dir(cid, "run64")
        arch64 = load_snapshots(run64)
        run128 = C.case_run_dir(cid, "run128")
        arch128 = load_snapshots(run128) if run128 else []
        assert arch64, "no archived 64^3 snapshots under %s" % run64                        # review H2
        assert (not run128) or arch128, "no archived 128^3 snapshots under %s" % run128
    rows, popinfo = [], {}

    def put(k, pop, field, q, var, val):
        rows.append((cid, k, k * out_dt, pop, field, q, var, val))

    def put_fields(k, masks, arrs, q, var):
        for pop, mk in masks.items():
            for fld in C.FIELDS:
                if fld in arrs:
                    put(k, pop, fld, q, var, C.rms(arrs[fld], mk))

    for k in range(K + 1, n_out + 1):
        tk = k * out_dt
        u = np.load(C.state_path(ref, k, 0))
        T = C.temperature(u, gamma, Rg)
        masks, info = C.populations(u, gamma, Rg, pops_kind)
        if pops_kind == "blast" and run64:
            rsf, tf = fronts_rs(run64, tk)
            info.update(R_s_fronts_csv=rsf, t_fronts_csv=tf)
        popinfo[k] = info
        F_ref = C.field_arrays(u, gamma, Rg, T)
        put_fields(k, masks, F_ref, "ref_rms", "")
        lam = C.lambda_diff_field(u, case)                 # conduction rate 12 alpha_cv/dx^2 per cell
        for pop, mk in masks.items():
            if mk.any():
                put(k, pop, "-", "lambda_diff_max", "", float(lam[mk].max()))
                put(k, pop, "-", "lambda_diff_median", "", float(np.median(lam[mk])))
        # ladder errors
        Frung = {}
        for m in (1, 2, 4):
            um = np.load(C.state_path(rd[m], k))
            Fm = C.field_arrays(um, gamma, Rg)
            Frung[m] = Fm
            D = {f: Fm[f] - F_ref[f] for f in C.FIELDS}
            put_fields(k, masks, D, "err_rms", str(m))
            for pop, mk in masks.items():
                for fld in C.FIELDS:
                    put(k, pop, fld, "err_linf", str(m), C.linf(D[fld], mk))
        for (ma, mb) in ((1, 2), (2, 4)):                 # successive-rung differences (reference-free order)
            put_fields(k, masks, {f_: Frung[ma][f_] - Frung[mb][f_] for f_ in C.FIELDS}, "succ_rms", "%d-%d" % (ma, mb))
        for M, info_u in ups.items():                      # up rungs: error vs reference, variant "x<M>"
            pM = C.state_path(info_u["dir"], k)
            if k <= info_u["k_end"] and os.path.exists(pM):
                FM = C.field_arrays(np.load(pM), gamma, Rg)
                put_fields(k, masks, {f_: FM[f_] - F_ref[f_] for f_ in C.FIELDS}, "err_rms", "x%d" % M)
                put_fields(k, masks, {f_: FM[f_] - Frung[1][f_] for f_ in C.FIELDS}, "succ_rms", "x%d-1" % M)
        # FD derivatives (conservatives and T) at every stored spacing S (reference steps)
        derivs = {}
        for S in C.FD_SPACINGS:
            ps = [C.state_path(ref, k, S * j) for j in C.FD_OFFS]
            if not all(os.path.exists(p_) for p_ in ps):
                continue
            sts = [np.load(p_) for p_ in ps]
            dc = C.fd_derivatives(sts, S * dt_ref)
            dT = C.fd_derivatives([C.temperature(s_, gamma, Rg)[None] for s_ in sts], S * dt_ref)
            derivs[S] = (dc, dT)
            for kk in range(1, 6):
                Fd = {"rho": dc[kk][0:1], "mom": dc[kk][1:4], "E": dc[kk][4:5], "T": dT[kk]}
                put_fields(k, masks, Fd, "deriv_rms", "k%d_s%d" % (kk, S))
        dc8, dT8 = derivs[C.S1]
        # AD derivatives (e3_ad.py) and the RK3 principal local-error vector PE
        adp = C.ad_path(ref, k)
        ad = np.load(adp) if os.path.exists(adp) else None
        if ad is not None:
            for kk in range(1, 6):
                Fa_ = {"rho": ad[kk - 1][0:1], "mom": ad[kk - 1][1:4], "E": ad[kk - 1][4:5]}
                put_fields(k, masks, Fa_, "deriv_rms", "k%d_ad" % kk)
                for S, (dc, _) in derivs.items():
                    Dd = {f_: C.field_arrays(dc[kk] - ad[kk - 1] + 0.0, gamma, Rg, T=np.zeros_like(T))[f_]
                          for f_ in ("rho", "mom", "E")}
                    for pop, mk in masks.items():
                        for f_ in ("rho", "mom", "E"):
                            den = C.rms(Fa_[f_], mk)
                            put(k, pop, f_, "fd_vs_ad", "k%d_s%d" % (kk, S),
                                C.rms(Dd[f_], mk) / den if den > 0 else float("nan"))
            put_fields(k, masks, {"rho": ad[5][0:1], "mom": ad[5][1:4], "E": ad[5][4:5]}, "pe_rms", "")
        # L008: FD_1 vs f(u) of the E2 wrapper
        f = np.load(C.f_path(ref, k))
        for pop, mk in masks.items():
            for fld, sl in (("rho", slice(0, 1)), ("mom", slice(1, 4)), ("E", slice(4, 5))):
                den = C.rms(f[sl], mk)
                put(k, pop, fld, "fd1_vs_f", "", C.rms(dc8[1][sl] - f[sl], mk) / den if den > 0 else float("nan"))
        # one-step local errors (and, with AD, the vector check against h^4 PE)
        for ml in C.LOCAL_M:
            u1 = np.load(C.local_path(ref, k, ml))
            ut = np.load(C.state_path(ref, k, C.M_REF // ml))
            F1, Ft = C.field_arrays(u1, gamma, Rg), C.field_arrays(ut, gamma, Rg)
            # the target u_ref(t+h) carries the reference's own local error h^4 PE (m/8)^3 (8/m reference steps):
            # divide by (1 - (m/8)^3), the local analogue of the global Richardson factor (review LOW)
            cf = 1.0 - (ml / 8.0) ** 3
            put_fields(k, masks, {f_: (F1[f_] - Ft[f_]) / cf for f_ in C.FIELDS}, "local_err_rms", str(ml))
            if ad is not None:
                hl = dt0 / ml
                le = (u1 - ut) / cf
                res = le - hl ** 4 * ad[5]
                for pop, mk in masks.items():
                    for fld, sl in (("rho", slice(0, 1)), ("mom", slice(1, 4)), ("E", slice(4, 5))):
                        den = C.rms(le[sl], mk)
                        put(k, pop, fld, "local_vs_pe", str(ml), C.rms(res[sl], mk) / den if den > 0 else float("nan"))
        # spatial error vs the archived 128^3 run, and the archived adaptive 64^3 run's time error;
        # the 64^3 reference is Taylor-shifted with the AD derivatives (FD s = dt0 if AD is absent)
        dshift = ([u] + [ad[i] for i in range(5)]) if ad is not None else dc8
        for label, arch, restrict in (("space", arch128, True), ("adapt64", arch64, False)):
            if not arch:
                continue
            j = int(np.argmin([abs(t_ - tk) for t_, _ in arch]))
            ta, pa = arch[j]
            if abs(ta - tk) > 0.5 * out_dt:
                put(k, "full", "-", label + "_missing", "", abs(ta - tk))
                continue
            delta = ta - tk
            ush, last = C.taylor_shift(dshift, delta)
            ua = np.load(pa)
            if restrict:
                assert ua.shape[-1] == 2 * N, ua.shape
                ua = C.restrict2(ua)
            assert ua.shape == u.shape, (ua.shape, u.shape)
            Fa = C.field_arrays(ua, gamma, Rg)
            Fs = C.field_arrays(ush, gamma, Rg)
            put_fields(k, masks, {f_: Fs[f_] - Fa[f_] for f_ in C.FIELDS}, label + "_err_rms", "")
            Fl = {"rho": last[0:1], "mom": last[1:4], "E": last[4:5]}
            put_fields(k, masks, Fl, label + "_taylor_last", "")
            put(k, "full", "-", label + "_delta", "", delta)
            put(k, "full", "-", label + "_t_archived", "", ta)
        print("== E3 post %s k=%d t=%.3f %s" % (cid, k, tk, json.dumps({kk: (round(v, 5) if isinstance(v, float) else v)
                                                                       for kk, v in info.items()})), flush=True)
    with open(os.path.join(adir, "post.csv"), "w", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("case", "k", "t", "pop", "field", "quantity", "variant", "value"))
        for r in rows:
            w.writerow(r[:7] + ("%.17g" % r[7],))
    C.json_atomic(os.path.join(adir, "populations.json"),
                  {"definition": C.__doc__, "W_SHELL_cells": C.W_SHELL, "CORE_FRAC": C.CORE_FRAC,
                   "per_output": popinfo, "up_rungs": ups, "start_k": K,
                   "archived_64": run64 and os.path.relpath(run64, C.ROOT),
                   "archived_128": run128 and os.path.relpath(run128, C.ROOT)})
    print("== E3 post %s done: %d rows" % (cid, len(rows)), flush=True)


if __name__ == "__main__":
    main()
