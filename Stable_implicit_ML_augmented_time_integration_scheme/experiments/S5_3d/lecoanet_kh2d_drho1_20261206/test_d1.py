"""test_d1.py -- laptop tests of the density-contrast HERM run on the REAL modules (JAX-Fluids of the ORCD env, e2 / e6 /
x3 / integrators, lk_ctx / lk_valid / lk_dye unchanged), CPU, float64.  The production locked-HERM options record is the
REAL one (row.json of lk_valid.HERM_OPTS_SRC fetched from ORCD, sha256 542cfd20...), passed as D1_HERM_OPTS_SRC, so
the options check and the live lock check run exactly as in the job.
  case      the committed case file == d1_case.case_json(); in-memory install gives lk_phys.case_json == it; drho 1
  dye       the dye stepper beside a flow advanced by SSP-RK3 (lk_valid.make_step on [u, rho c, rho c1]): our dye
            converges to the augmented RK3 dye at third order (ratio ~8 per halving) -- the interpolation + stage rule
  smoke     d1_run smoke at N 16 (rc 0, options diff empty, live ok, records written)
  run       d1_run stage + run at N 16 to t 0.6 with DT_OUT 0.1 (snaps t 0 / 0.3 / 0.6, states 0.3 / 0.6, 6 checkpoints, dye mass
            conserved, c1 consistency small), a SIGTERM mid-run -> rc 75 -> rerun resumes from the last checkpoint and ends;
            the resumed run's state at t 2 vs an uninterrupted run (difference = the restart rule's, recorded); report
    <jax py> -B test_d1.py --out DIR"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-14s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def env(**kw):
    e = dict(os.environ, D1_TEST_N="16", D1_TEST_TEND="0.6", D1_TEST_DTOUT="0.1", D1_TEST_TSNAP="0,0.3,0.6",
             D1_TEST_TSTATE="0.3,0.6")
    e.update(kw)
    return e


def run(out, phase, e, timeout=3600):
    p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "d1_run.py"), phase, "--out", out], env=e,
                       timeout=timeout, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)[-3000:]


def t_case():
    sys.path.insert(0, HERE)
    import d1_case as C
    import lk_phys as PH
    committed = json.load(open(C.CASE_FILE))
    mine = json.loads(json.dumps(C.case_json(512), default=str))
    PH.PAPER["drho"] = 0.0
    C.install()
    via = json.loads(json.dumps(PH.strip_lk(PH.case_json(512, C.CHI, 8.0)), default=str))
    PH.PAPER["drho"] = 0.0
    sc = C.strip(committed)
    sc["general"].pop("case_name")
    via["general"].pop("case_name")
    check("case_file", committed == mine and committed["lk"]["drho"] == 1.0 and
          via["initial_condition"] == committed["initial_condition"] and sc == via,
          rho_ic=committed["initial_condition"]["rho"])


def t_dye():
    """dye beside RK3 flow vs the augmented RK3 dye, N 16, T 0.4, h and h/2"""
    import numpy as np
    import d1_case as C
    import lk_ctx as LC
    LC.enable_x64()
    import jax
    import jax.numpy as jnp
    import lk_dye as D
    import lk_valid as LV
    import d1_run as R
    import lk_phys as PH
    C.install()
    cx = LC.make_ctx(16, C.CHI, flux="smooth")
    dx = cx.ops.sc.dx
    u = cx.S.u
    c0 = PH.dye_ic(np, (np.arange(32) + 0.5) / 16)[None, :, None] * np.ones(u.shape[1:])
    U0 = jnp.concatenate([u, (u[0] * jnp.asarray(c0))[None], u[0][None]], axis=0)
    dye = R.Dye(jax, jnp, D, dx, PH.NU_DYE)
    f = cx.ops._f
    errs = []
    T = 0.4
    for n in (40, 80, 160):
        h = T / n
        step = LV.make_step(jax, jnp, f, D, dx, h)
        U, q = U0, U0[5:]
        for _ in range(n):
            U1 = step(U)
            q = dye.step(q, U[:5], f(U[:5]), U1[:5], f(U1[:5]), h)
            U = U1
        errs.append(float(jnp.max(jnp.abs(q[0] - U[5]))))
        mass = float(jnp.sum(q[0]) - jnp.sum(U0[5]))
    ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
    check("dye_order", all(6.0 < r < 10.5 for r in ratios) and errs[-1] < 1e-6, errs=errs, ratios=ratios,
          dye_mass_change=mass)
    PH.PAPER["drho"] = 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--opts-src", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_case()
    t_dye()
    e = env(D1_HERM_OPTS_SRC=a.opts_src)
    A, B = os.path.join(a.out, "A"), os.path.join(a.out, "B")
    for r_ in (A, B):
        rc, log = run(r_, "stage", e)
        check("stage_" + os.path.basename(r_), rc == 0, rc=rc, tail=log[-300:] if rc else "")
    rc, log = run(A, "smoke", e)
    lad = json.load(open(os.path.join(A, "smoke", "ladder.json"))) if os.path.isfile(
        os.path.join(A, "smoke", "ladder.json")) else {}
    ch = json.load(open(os.path.join(A, "smoke", "chosen.json"))) if os.path.isfile(
        os.path.join(A, "smoke", "chosen.json")) else {}
    sm = ch.get("smoke") or {}
    check("smoke", rc == 0 and sm.get("ok") and (sm.get("guard") or {}).get("ok"), rc=rc, chosen=ch.get("cfl"),
          rungs=[(r["cfl"], r["ok"], (r.get("guard") or {}).get("fired"), (r.get("guard") or {}).get("median_rate"))
                 for r in lad.get("rungs", [])], options_diff=sm.get("options_diff"),
          live=(sm.get("live") or {}).get("ok"), records=sm.get("records_written"), tail=log[-600:] if rc else "")
    import shutil
    shutil.copytree(os.path.join(A, "smoke"), os.path.join(B, "smoke"))     # B runs at A's chosen rung
    json.dump(dict(ok=True), open(os.path.join(B, "done", "phase_smoke.json"), "w"))
    # A: uninterrupted
    t0 = time.time()
    rc, log = run(A, "run", e)
    check("run_A", rc == 0, rc=rc, wall=time.time() - t0, tail=log[-800:] if rc else "")
    # B: TERM mid-run, then resume
    p = subprocess.Popen([sys.executable, "-B", os.path.join(HERE, "d1_run.py"), "run", "--out", B], env=e,
                         stdout=open(os.path.join(a.out, "B_seg0.log"), "w"), stderr=subprocess.STDOUT)
    ck = os.path.join(B, "herm", "ckpt.json")
    while p.poll() is None:
        time.sleep(2)
        try:
            if json.load(open(ck))["t"] >= 0.25:
                break
        except (OSError, ValueError, KeyError):
            pass
    p.send_signal(signal.SIGTERM)
    rc0 = p.wait(timeout=600)
    t_stop = json.load(open(ck))["t"]
    rc1, log1 = run(B, "run", e)
    check("term_resume", rc0 == 75 and rc1 == 0, rc0=rc0, rc1=rc1, t_ckpt_at_stop=t_stop, tail=log1[-600:] if rc1 else "")
    import numpy as np
    sa = np.load(os.path.join(A, "herm", "state_t0p600.npy"))
    sb = np.load(os.path.join(B, "herm", "state_t0p600.npy"))
    rel = float(np.linalg.norm(sa[:5] - sb[:5]) / np.linalg.norm(sa[:5]))
    reld = float(np.linalg.norm(sa[5] - sb[5]) / np.linalg.norm(sa[5]))
    check("resume_diff", rel < 1e-6 and reld < 1e-6, flow_rel_l2=rel, dye_rel_l2=reld)
    for r_ in (A, B):
        rc, log = run(r_, "report", e)
        rp = json.load(open(os.path.join(r_, "report", "report.json")))
        ser = [json.loads(x) for x in open(os.path.join(r_, "herm", "series.jsonl"))]
        snaps = rp["snaps"]
        dm = max(abs(s["dye_mass"] - ser[0]["dye_mass"]) for s in ser)
        cons = max(s["consistency"] for s in ser)
        check("report_" + os.path.basename(r_), rc == 0 and snaps == ["snap_t0.npz", "snap_t0p300.npz", "snap_t0p600.npz"]
              and rp["states"] == ["state_t0p300.npy", "state_t0p600.npy"] and dm < 1e-12 and len(rp["segments"]) == (1 if r_ == A else 2),
              n_steps=rp["n_steps"], full_acc=rp["n_full_accepted"], fallback=rp["n_fallback"],
              passes_per_step=rp["passes_per_step"], dye_mass_drift=dm, c1_consistency_max=cons,
              rows=len(ser), segments=[(s["seg"], s["t0"], s["t_cut"], s["n_rows"]) for s in rp["segments"]])
    ok = all(v["ok"] for v in RES.values())
    json.dump(RES, open(os.path.join(a.out, "test_d1.json"), "w"), indent=1, default=str)
    print("test_d1: %d/%d ok" % (sum(v["ok"] for v in RES.values()), len(RES)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
