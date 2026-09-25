"""Q10_128 restart-mechanics test (CPU, 32^3), BEFORE any 128^3 use of the chaining.

Runs the production run_pilot.py three times (subprocesses, same code path as the GPU chain):
  straight : ../preflight/rt_straight_N32, one segment, 40 steps (--stop-after-steps 40)
  chain    : ../preflight/rt_chain_N32, segment 1 = 20 steps, segment 2 = restart from the LAST h5 (step 20) + 20 steps
Both with --save-step 20 (case general.save_step, in memory, test only) so an h5 exists at step 20 and 40.
Compares (numpy/h5py only; thresholds fixed here before the run):
  seam  : restarted primitives == restart h5 (bitwise), restored t == h5 t == seam row t, forced output at the
          restart == restart h5 (bitwise), E_total(restart) == seam row E_total, dt(restart) == seam row dt_next
  steps : rows 1..20 of chain == straight bitwise (same code, same state); rows 21..40: t, dt_used, dt_next,
          E_total, max_T, min_rho, max_alpha_cv rel diff <= 1e-12 (round-off: the restart recomputes the
          conservatives from the h5 primitives, cons -> prim -> cons is not a bitwise identity)
  fields: h5 at global step 40 (chain seg-2 local step 20 vs straight step 40): max|d prim| / max|prim| per
          variable <= 1e-12; E_total(40) rel diff <= 1e-13; budget residual E(t)-E(0)-P t continuous across the
          seam (|res|/(P t) <= 1e-12 at every row of both runs)
Writes ../preflight/restart_test_N32/tables/restart_test.json (layout v2); exit 0 only if every check passes.
"""
import glob, json, os, subprocess, sys
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
# Layout v2 (restructure 2026-09-25): this file lives in <run>/code/; RUN_ROOT = <run> holds setup/ (case +
# numerical JSONs, run_meta/conversion), tables/, snapshots/, output/ (JAX-Fluids h5), plots/, logs/.
RUN_ROOT = os.path.dirname(HERE)
PY = sys.executable
TOL_ROW, TOL_FIELD, TOL_E, TOL_BUDGET = 1e-12, 1e-12, 1e-13, 1e-12


def run(args):
    cmd = [PY, os.path.join(HERE, "run_pilot.py"), "--N", "32", "--save-step", "20", "--no-post",
           "--wall-budget-s", "1e9"] + args
    print("== RT run", " ".join(args), flush=True)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        print(f"== RT FATAL run_pilot exit {r.returncode} for {args}"); sys.exit(2)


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


def main():
    rs, rc = (os.path.join(RUN_ROOT, "preflight", s) for s in ("rt_straight_N32", "rt_chain_N32"))   # layout v2
    for d in (rs, rc):
        assert not os.path.exists(d), f"{d} exists: the test needs fresh directories"
    run(["--run-root", "../preflight/rt_straight_N32", "--stop-after-steps", "40"])
    run(["--run-root", "../preflight/rt_chain_N32", "--stop-after-steps", "20"])
    run(["--run-root", "../preflight/rt_chain_N32", "--stop-after-steps", "20"])
    checks, out = [], {}

    def chk(name, val, tol, ok=None):
        ok = (val <= tol) if ok is None else ok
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
    chk("seam: source P at restored t vs seg-1 P, rel", sc["source_P_rel_vs_seg1"], 1e-14)
    chk("seam: first continuation step dE - P dt, rel to P dt", abs(sc["first_step_dE_minus_P_dt_rel"]), 1e-9)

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
    E0, P = meta["E_total_t0"], meta["source"]["P_discrete_jaxfluids"]
    for lab, hh, rr in (("straight", hs, rows_s), ("chain", hc, rows_c)):
        it, ie = hh.index("t"), hh.index("E_total")
        res = [abs(float(r[ie]) - E0 - P * float(r[it])) / (P * float(r[it])) for r in rr]
        out[f"budget_max_{lab}"] = max(res)
        chk(f"budget |E-E0-Pt|/(Pt) max over rows, {lab}", max(res), TOL_BUDGET)
        if lab == "chain":
            chk("budget continuity: |res(21) - res(20)|/(P t)", abs(res[20] - res[19]), TOL_BUDGET)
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
    od = os.path.join(RUN_ROOT, "preflight", "restart_test_N32", "tables")   # layout v2
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "restart_test.json"), "w"), indent=1, default=str)
    print(f"== RT all_pass={out['all_pass']}  ({sum(c['pass'] for c in checks)}/{len(checks)})", flush=True)
    sys.exit(0 if out["all_pass"] else 1)


if __name__ == "__main__":
    main()
