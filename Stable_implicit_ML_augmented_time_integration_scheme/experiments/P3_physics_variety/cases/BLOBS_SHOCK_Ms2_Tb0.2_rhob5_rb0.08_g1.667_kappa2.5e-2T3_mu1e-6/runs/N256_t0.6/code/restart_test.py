"""P3 restart-mechanics test (CPU, 32^3) of run_chain.py, BEFORE any 256^3 use of the chaining.
Copy of P2 Q10_128 restart_test.py (blast_..._Qgauss_P1.646e-2/runs/N128_t1.1/code, job 23706208 32/32 pass); changes:
run_chain.py instead of run_pilot.py; no source -> the energy check is conservation |E - E0|/E0 (Q10: source budget);
the source checks are dropped.  Everything else (layout, thresholds, fresh ~/scratch base dir) is unchanged.

Runs the production run_chain.py three times (subprocesses, same code path as the GPU chain):
  straight : <base>/rt_straight_N32, one segment, 40 steps (--stop-after-steps 40)
  chain    : <base>/rt_chain_N32, segment 1 = 20 steps, segment 2 = restart from the LAST h5 (step 20) + 20 steps
<base> = --base-dir (REQUIRED, must lie under $HOME/scratch/).  Both with --save-step 20 (test only).
Thresholds (fixed before the run):
  seam  : restarted primitives == restart h5 (bitwise), restored t == h5 t == seam row t, forced output at the
          restart == restart h5 (bitwise), E_total(restart) == seam row E_total, dt(restart) == seam row dt_next
  steps : rows 1..20 of chain == straight bitwise; rows 21..40: t, dt_used, dt_next, E_total, max_T, min_rho,
          max_alpha_cv, max_sum_uc rel diff <= 1e-12
  fields: h5 at global step 40: max|d prim| / max|prim| per variable <= 1e-12; E_total(40) rel diff <= 1e-13;
          |E - E0|/E0 <= 1e-12 at every row of both runs and continuous across the seam
Writes <base>/restart_test_N32/tables/restart_test.json; exit 0 only if every check passes.
Usage (cwd = <run>/code of the scratch copy): python restart_test.py --base-dir <fresh dir under ~/scratch>
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
TOL_ROW, TOL_FIELD, TOL_E, TOL_CONS = 1e-12, 1e-12, 1e-13, 1e-12


def run(args):
    cmd = [PY, os.path.join(HERE, "run_chain.py"), "--N", "32", "--save-step", "20", "--no-post",
           "--wall-budget-s", "1e9"] + args
    print("== RT run", " ".join(args), flush=True)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        print(f"== RT FATAL run_chain exit {r.returncode} for {args}"); sys.exit(2)


def steps(rdir):
    with open(os.path.join(rdir, "tables", "steps.csv")) as fh:
        hdr = fh.readline().strip().split(",")
        rows = [l.strip().split(",") for l in fh]
    return hdr, rows


def h5_at_step(rdir, t):
    for f in glob.glob(os.path.join(rdir, "output", "*", "domain", "data_*.h5")):
        with h5py.File(f, "r") as h:
            if float(h["time"][()]) == t:
                return f
    return None


def prim(f):
    with h5py.File(f, "r") as h:
        return {q: np.asarray(h[f"primitives/{q}"][()]) for q in ("density", "velocity", "pressure", "temperature")}


def base_dir():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=os.environ.get("RT_BASE_DIR"))
    b = ap.parse_args().base_dir
    if not b:
        sys.exit("== RT FATAL no --base-dir / RT_BASE_DIR: refusing to run (no default; never into experiments/)")
    b = os.path.realpath(os.path.expanduser(b))
    scratch = os.path.realpath(os.path.join(os.path.expanduser("~"), "scratch"))
    if os.path.commonpath([b, scratch]) != scratch or b == scratch:
        sys.exit(f"== RT FATAL base dir {b} is not inside {scratch}/: refusing to run")
    return b


def main():
    base = base_dir()
    print(f"== RT base dir {base}", flush=True)
    rs, rc = (os.path.join(base, s) for s in ("rt_straight_N32", "rt_chain_N32"))
    for d in (rs, rc):
        if os.path.exists(d):
            sys.exit(f"== RT FATAL {d} exists: the test needs fresh directories")
    run(["--run-root", rs, "--stop-after-steps", "40"])
    run(["--run-root", rc, "--stop-after-steps", "20"])
    run(["--run-root", rc, "--stop-after-steps", "20"])
    checks, out = [], {}

    def chk(name, val, tol, ok=None):
        ok = (val is not None and val <= tol) if ok is None else ok
        checks.append({"check": name, "value": val, "tol": tol, "pass": bool(ok)})
        print(f"== RT {'PASS' if ok else 'FAIL'} {name}: {val!r} (tol {tol!r})", flush=True)

    st = json.load(open(os.path.join(rc, "setup", "chain_state.json")))
    out["chain_state"] = st
    assert len(st["segments"]) == 2, st
    sc = st["segments"][1]["seam_checks"]
    chk("seam: restarted primitives == restart h5 (bitwise)", 0.0 if sc["prim_bitwise_equal"] else 1.0, 0.0)
    chk("seam: restored t == h5 t", 0.0 if sc["t_restart_equals_h5"] else 1.0, 0.0)
    chk("seam: seam row t == h5 t", abs(sc["t_seam_row"] - sc["t_h5"]), 0.0)
    chk("seam: forced output at restart == restart h5 (bitwise)",
        0.0 if sc.get("forced_output_h5_bitwise_equal_restart_h5") else 1.0, 0.0)
    chk("seam: E_total(restart) - seam row E_total", abs(sc["E_total_diff"]), 0.0)
    chk("seam: dt(restart) vs seam row dt_next, rel", sc["dt_rel_diff"], 1e-14)
    chk("seam: first continuation dt_used vs seam dt_next, rel", sc["first_dt_rel_vs_seam_dt_next"], TOL_ROW)
    chk("seam: step offset == 20", abs(sc["step_offset"] - 20), 0)

    hs, rows_s = steps(rs); hc, rows_c = steps(rc)
    assert hs == hc
    chk("rows: straight 40", abs(len(rows_s) - 40), 0); chk("rows: chain 40 (stitched)", abs(len(rows_c) - 40), 0)
    chk("rows: chain step numbers 1..40", 0 if [int(r[0]) for r in rows_c] == list(range(1, 41)) else 1, 0)
    chk("rows 1..20 bitwise equal (all columns)", 0 if rows_s[:20] == rows_c[:20] else 1, 0)
    cols = ["t", "dt_used", "dt_next", "E_total", "max_T", "min_rho", "max_alpha_cv", "max_sum_uc"]
    diffs = {}
    for c in cols:
        i = hs.index(c)
        a = np.array([float(r[i]) for r in rows_s[20:]]); b = np.array([float(r[i]) for r in rows_c[20:]])
        diffs[c] = float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-300)))
        chk(f"rows 21..40 {c} max rel diff", diffs[c], TOL_ROW)
    out["row_rel_diffs_21_40"] = diffs
    meta = json.load(open(os.path.join(rc, "setup", "run_meta.json")))
    E0 = meta["E_total_t0"]
    for lab, hh, rr in (("straight", hs, rows_s), ("chain", hc, rows_c)):
        ie = hh.index("E_total")
        res = [abs(float(r[ie]) - E0) / abs(E0) for r in rr]
        out[f"cons_max_{lab}"] = max(res)
        chk(f"energy conservation |E-E0|/E0 max over rows, {lab}", max(res), TOL_CONS)
        if lab == "chain":
            chk("conservation continuity: |res(21) - res(20)|", abs(res[20] - res[19]), TOL_CONS)
    t40 = float(rows_s[-1][1])
    chk("t(40) chain vs straight rel", abs(float(rows_c[-1][1]) / t40 - 1.0), TOL_ROW)
    fs = h5_at_step(rs, t40); fc = h5_at_step(rc, float(rows_c[-1][1]))
    chk("h5 at step 40 present in both", 0 if (fs and fc) else 1, 0)
    if fs and fc:
        a, b = prim(fs), prim(fc)
        fd = {}
        for q in a:
            fd[q] = float(np.max(np.abs(a[q] - b[q])) / np.max(np.abs(a[q])))
            chk(f"step-40 h5 {q}: max|diff|/max|field|", fd[q], TOL_FIELD)
        out["field_rel_diffs_step40"] = fd
    ie = hs.index("E_total")
    chk("E_total(40) rel diff", abs(float(rows_c[-1][ie]) / float(rows_s[-1][ie]) - 1.0), TOL_E)
    out["checks"] = checks
    out["all_pass"] = all(c["pass"] for c in checks)
    od = os.path.join(base, "restart_test_N32", "tables")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "restart_test.json"), "w"), indent=1, default=str)
    print(f"== RT all_pass={out['all_pass']}  ({sum(c['pass'] for c in checks)}/{len(checks)})", flush=True)
    sys.exit(0 if out["all_pass"] else 1)


if __name__ == "__main__":
    main()
