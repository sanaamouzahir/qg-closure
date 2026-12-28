"""ts_job.py -- the 3-D spectral diagnostic job (Part I theory checks spec, 28 Dec 2026, Part B): the seven TGV
conduction cases at 64^3 (kappa0 0.1 0.2 0.252 0.317 0.4 0.8 + the conduction-dominated TGC_64), each in its own child
process (ts_case.py run: the production stack allows one case per process), all children at once on the one card (the
lab's parallel-runs-on-one-GPU standard; each child capped by XLA_PYTHON_CLIENT_MEM_FRACTION), then the table.
    <jax py> -B ts_job.py all --out OUT [--parallel 7] [--cases C ...]
    python   -B ts_job.py collect --out OUT          tgv3d_spectra.csv + checks.json from OUT/cases/*.json (no jax)
OUT is NEW (refused if OUT/cases exists at 'all').  Exit 0 all 7 cases written; 4 some case missing/failed (the table
holds what exists, the missing ones are listed in checks.json); 2 refused."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ts_case as TC  # noqa: E402  (no jax at import)

COLS = ("case", "kappa0", "state", "t", "state_sha256", "state_source",
        "herm_finest_run", "herm_N", "herm_set", "herm_end_state_stored", "herm_err_T_rel_l2",
        "rho_L", "rho_L_iters", "rho_L_relres", "rho_L_converged", "rho_L_theta_re", "rho_L_theta_im",
        "arnL_maxAbs", "arnL_maxAbs_relres", "rho_L_power_over_arnoldi_maxabs",
        "rho_JmL", "rho_JmL_iters", "rho_JmL_relres", "rho_JmL_converged", "rho_JmL_theta_re", "rho_JmL_theta_im",
        "arn_m", "arn_m_eff", "arn_breakdown",
        "arn_maxIm_re", "arn_maxIm_im", "arn_maxIm_relres", "arn_maxRe_re", "arn_maxRe_im", "arn_maxRe_relres",
        "arn_maxAbs", "arn_maxAbs_relres",
        "rq4_re", "rq4_abs", "rq4w_re", "rq4w_abs")
COLS5 = tuple("rq5_%d_%s" % (k, f) for k in range(1, 6) for f in ("ritz_re", "ritz_im", "ritz_relres", "rq_re", "rq_abs",
                                                                 "rqw_re", "rqw_abs"))
COLS_TAIL = ("smax", "min_dx", "smax_over_dx", "h_rk3", "h_rk3_source", "h_rk3_x_smax_over_dx",
             "heat_rate", "rho_L_over_heat_rate", "rho_JmL_over_smax_dx", "rho_JmL_power_over_arnoldi_maxabs",
             "jvp_fd_rel_diff", "jvp_vs_code_tangent_rel_diff", "f_norm",
             "n_f", "n_Jv", "n_L", "wall_state_s", "fingerprint_label", "fingerprint_rel_diff",
             "reference_record_sha256", "tol", "maxit_L", "maxit_JmL", "seeds", "tree", "job", "node", "device")
ALL_COLS = COLS + COLS5 + COLS_TAIL


def say(m):
    print("[ts_job %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def rows_of(rec):
    out = []
    for s in rec["states"]:
        if "rho_L" not in s:
            continue
        pL, pR, ar = s["rho_L"], s["rho_R"], s["arnoldi"]
        h = rec["rk3_step"]["h_rk3"]
        r = dict(case=rec["case"], kappa0=rec["kappa0"], state=s["state"], t=s["t"], state_sha256=s["state_sha256"],
                 state_source=s["state_source"], herm_finest_run=rec["herm"]["folder"], herm_N=rec["herm"]["N"],
                 herm_set=rec["herm"]["herm_set"], herm_end_state_stored=rec["herm"]["end_state_stored"],
                 herm_err_T_rel_l2=rec["herm"]["err_T_rel_l2"],
                 rho_L=pL["rho"], rho_L_iters=pL["iters"], rho_L_relres=pL["relres"], rho_L_converged=pL["converged"],
                 rho_L_theta_re=pL["theta_re"], rho_L_theta_im=pL["theta_im"],
                 arnL_maxAbs=s["arnoldi_L"]["max_abs"]["abs"], arnL_maxAbs_relres=s["arnoldi_L"]["max_abs"]["relres"],
                 rho_L_power_over_arnoldi_maxabs=s["consistency"]["rhoL_power_over_arnoldi_maxabs"],
                 rho_JmL=pR["rho"], rho_JmL_iters=pR["iters"], rho_JmL_relres=pR["relres"],
                 rho_JmL_converged=pR["converged"], rho_JmL_theta_re=pR["theta_re"], rho_JmL_theta_im=pR["theta_im"],
                 arn_m=ar["m"], arn_m_eff=ar["m_eff"], arn_breakdown=ar["breakdown"],
                 arn_maxIm_re=ar["max_im"]["re"], arn_maxIm_im=ar["max_im"]["im"], arn_maxIm_relres=ar["max_im"]["relres"],
                 arn_maxRe_re=ar["max_re"]["re"], arn_maxRe_im=ar["max_re"]["im"], arn_maxRe_relres=ar["max_re"]["relres"],
                 arn_maxAbs=ar["max_abs"]["abs"], arn_maxAbs_relres=ar["max_abs"]["relres"],
                 rq4_re=s["rq4"]["re"], rq4_abs=s["rq4"]["abs"], rq4w_re=s["rq4w"]["re"], rq4w_abs=s["rq4w"]["abs"],
                 smax=s["smax"], min_dx=s["min_dx"], smax_over_dx=s["smax_over_dx"], h_rk3=h,
                 h_rk3_source=rec["rk3_step"]["source"], h_rk3_x_smax_over_dx=h * s["smax_over_dx"],
                 heat_rate=s["heat_rate"], rho_L_over_heat_rate=s["consistency"]["rhoL_over_heat_rate"],
                 rho_JmL_over_smax_dx=s["consistency"]["rhoR_over_smax_dx"],
                 rho_JmL_power_over_arnoldi_maxabs=s["consistency"]["rhoR_power_over_arnoldi_maxabs"],
                 jvp_fd_rel_diff=s["jvp_check"]["fd_rel_diff_min"],
                 jvp_vs_code_tangent_rel_diff=s["jvp_check"]["vs_code_tangent_rel_diff"], f_norm=s["f_norm"],
                 n_f=s["counts"]["f"], n_Jv=s["counts"]["Jv"], n_L=s["counts"]["L"], wall_state_s=s["wall_s"],
                 fingerprint_label=rec["gates"]["fingerprint_label"],
                 fingerprint_rel_diff=rec["gates"]["fingerprint_rel_diff"],
                 reference_record_sha256=rec["gates"]["reference_record_sha256"], tol=rec["settings"]["tol"],
                 maxit_L=rec["settings"]["maxit_L"], maxit_JmL=rec["settings"]["maxit_R"],
                 seeds=json.dumps(rec["settings"]["seeds"], sort_keys=True), tree=rec.get("tree"), job=rec.get("job"),
                 node=rec.get("node"), device=rec.get("device"))
        for k, q in enumerate(s["rq5"], start=1):
            for f in ("ritz_re", "ritz_im", "rq_re", "rq_abs", "rqw_re", "rqw_abs"):
                r["rq5_%d_%s" % (k, f)] = q[f]
            r["rq5_%d_ritz_relres" % k] = q["relres"]
        out.append(r)
    return out


def collect(out):
    rows, missing, flags = [], [], []
    for c in TC.ORDER:
        p = os.path.join(out, "cases", c + ".json")
        if not os.path.exists(p):
            missing.append(c)
            continue
        rec = json.load(open(p))
        rs = rows_of(rec)
        if len(rs) != 2:
            flags.append("%s: %d state rows (2 expected)" % (c, len(rs)))
        for r in rs:
            for k in ("rho_L", "rho_JmL"):
                if not r[k + "_converged"]:
                    flags.append("%s %s: %s power iteration NOT converged (rel residual %.3g after %d iterations)" % (
                        c, r["state"], k, r[k + "_relres"], r[k + "_iters"]))
            q = r["rho_L_power_over_arnoldi_maxabs"]
            if q is not None and abs(q - 1.0) > 0.01:
                flags.append("%s %s: rho(L) power %.6g vs Arnoldi-on-L max |theta| %.6g differ by %.2g %%" % (
                    c, r["state"], r["rho_L"], r["arnL_maxAbs"], 100 * (q - 1.0)))
            q = r["rho_JmL_power_over_arnoldi_maxabs"]
            if q is not None and abs(q - 1.0) > 0.01:
                flags.append("%s %s: rho(J-L) power %.6g vs Arnoldi max |theta| %.6g differ by %.2g %%" % (
                    c, r["state"], r["rho_JmL"], r["arn_maxAbs"], 100 * (q - 1.0)))
            if r["jvp_fd_rel_diff"] > 1e-5:
                flags.append("%s %s: jax.jvp(f) vs FD rel diff %.3g > 1e-5" % (c, r["state"], r["jvp_fd_rel_diff"]))
            if r["jvp_vs_code_tangent_rel_diff"] > 1e-12:
                flags.append("%s %s: jax.jvp(f) vs the code's tangent rel diff %.3g > 1e-12" % (
                    c, r["state"], r["jvp_vs_code_tangent_rel_diff"]))
        rows += rs
    p = os.path.join(out, "tgv3d_spectra.csv")
    t = p + ".tmp"
    with open(t, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ALL_COLS, extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in ALL_COLS})
    os.replace(t, p)
    chk = dict(ok=not missing and len(rows) == 2 * len(TC.ORDER), rows=len(rows), missing_cases=missing,
               flags_record_only=flags, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(os.path.join(out, "checks.json"), "w") as fh:
        json.dump(chk, fh, indent=1)
    say("table %s: %d rows, missing %s, %d flags" % (p, len(rows), missing or "none", len(flags)))
    for f in flags:
        say("FLAG %s" % f)
    return 0 if chk["ok"] else 4


def run_all(a):
    if os.path.exists(os.path.join(a.out, "cases")):
        say("REFUSED: %s/cases exists (a NEW output folder is required)" % a.out)
        return 2
    os.makedirs(os.path.join(a.out, "log"), exist_ok=True)
    cases = list(a.cases or TC.ORDER)
    py = sys.executable
    procs, queue = {}, list(cases)
    t0 = time.perf_counter()
    rcs = {}
    while queue or procs:
        while queue and len(procs) < a.parallel:
            c = queue.pop(0)
            lg = open(os.path.join(a.out, "log", "%s.log" % c), "a")
            cmd = [py, "-B", os.path.join(HERE, "ts_case.py"), "run", "--case", c, "--out", a.out] + (
                ["--maxit-L", str(a.maxit_L)] if a.maxit_L else []) + (
                ["--maxit-R", str(a.maxit_R)] if a.maxit_R else []) + (["--m", str(a.m)] if a.m else []) + (
                ["--fd-only"] if a.fd_only else [])
            say("start %s: %s" % (c, " ".join(cmd)))
            procs[c] = (subprocess.Popen(cmd, stdout=lg, stderr=subprocess.STDOUT, env=dict(os.environ)), lg)
        time.sleep(2.0)
        for c in list(procs):
            pr, lg = procs[c]
            rc = pr.poll()
            if rc is not None:
                lg.close()
                rcs[c] = rc
                del procs[c]
                say("end %s rc %d (%.0f s since start)" % (c, rc, time.perf_counter() - t0))
    with open(os.path.join(a.out, "log", "children_rc.json"), "w") as fh:
        json.dump(dict(rc=rcs, wall_s=time.perf_counter() - t0), fh, indent=1)
    rc = collect(a.out)
    bad = {c: r for c, r in rcs.items() if r != 0}
    if bad:
        say("children with rc != 0: %s (logs OUT/log/<case>.log)" % bad)
        return 4
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("all")
    r.add_argument("--out", required=True)
    r.add_argument("--parallel", type=int, default=7)
    r.add_argument("--cases", nargs="*")
    r.add_argument("--maxit-L", dest="maxit_L", type=int, default=None)
    r.add_argument("--maxit-R", dest="maxit_R", type=int, default=None)
    r.add_argument("--m", type=int, default=None)
    r.add_argument("--fd-only", dest="fd_only", action="store_true")
    c = sp.add_parser("collect")
    c.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "all":
        return run_all(a)
    return collect(a.out)


if __name__ == "__main__":
    sys.exit(main())
