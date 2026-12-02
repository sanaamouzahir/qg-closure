"""test_rc_expected.py -- laptop test of the expected-values phase over SEVERAL lambdas (FROM_LANE_2D_014: job 31120412
crashed in rc_expected because one process checked 5 lambdas while make_ctx installs the law process-wide and rc_patch's
guard refuses a second lambda; test_rc only ever used one lambda, and grid 16 has no table row, so make_ctx never ran).
CPU, jax float64, the ORCD JAX-Fluids copy (the laptop wrapper's PYTHONPATH); a fake 64^2 RUN with a uniform start state
(rho 1, u 0, T 10), table h_RK3 and smax 5.485 (no build).  Checks:
  merge_rules      rc_expected.merge: ok / stop / crash (child rc 1, missing part, stale token, part of another case)
  refuse_two       rc_expected.main with two lambdas in one process -> exit 3 before any context is built
  one_process      NEGATIVE CONTROL: check_case for lambda 0.01 then 0.02 in ONE process -> rc_patch's RuntimeError
                   'transport already installed' (the 31120412 crash; proves this test sees the bug class)
  phase_two_lams   rc_job.py expected on the fake RUN, lambda 0.01 and 0.02: rc 0, verdict not crash, both cases checked
                   by their own process (distinct pids, the same token), K_T0 = lambda T0^3 / rho0 per lambda, marker
  phase_stop       lambda 0.03 with T = 20 at t0: rc 2, verdict 'stop' (T_at_t0), no marker
  phase_crash      lambda 0.04 with an unreadable setup.json: rc 6, verdict 'crash', no marker, no stop
  guard_intact     rc_patch.install_transport: same lambda twice -> returns; a second lambda -> RuntimeError
  slurm_map        rc_job.slurm's expected block with stubbed step / stop: rc 0 -> continue; rc 2 + 'stop' verdict ->
                   exit 2 'a T^3 check stopped'; rc 2 without it, rc 1, rc 6 -> exit 6 'CRASHED' / 'no T^3 stop verdict'
    <wsl python> -B test_rc_expected.py        (env: PYTHONPATH with jaxfluids, JAX_PLATFORMS=cpu, S5_CODE_ROOT)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
LKD = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
for _d in (LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
RES = {}
N = 64


def check(name, ok, **info):
    RES[name] = bool(ok)
    print("  %-15s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def env():
    e = dict(os.environ)
    for k in ("SLURM_JOB_ID", "SLURM_RESTART_COUNT", "RC_LAM_SUBSET", "LK_TEST_CASES", "LK_CHAIN_TEST_GRIDS"):
        e.pop(k, None)
    e.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1", PYTHONDONTWRITEBYTECODE="1")
    return e


def table_row(lam):
    import csv
    for r in csv.DictReader(open(os.path.join(HERE, "ref_2d_T3_expected_values.csv"))):
        if abs(float(r["lam"]) - lam) < 1e-12 and int(r["grid"]) == N:
            return r
    raise KeyError(lam)


def fake_run(cases, run=None):
    """cases = {lam: 'ok' | 'hot' (T 20 at t0) | 'corrupt' (unreadable setup.json)} -> a RUN with stage + build done"""
    import numpy as np
    import rc_phys as RP
    run = run or tempfile.mkdtemp(prefix="rcexp_")
    built = {}
    for lam, kind in cases.items():
        lab = RP.label(N, lam)
        d = os.path.join(run, "cases", lab)
        os.makedirs(d, exist_ok=True)
        if kind == "corrupt":
            open(os.path.join(d, "setup.json"), "w").write("{not json")
            built[lab] = dict(built=True)
            continue
        T = 20.0 if kind == "hot" else RP.T0
        u = np.zeros((5,) + tuple(RP.PH.shape_of(N)))
        u[0] = RP.RHO0
        u[4] = RP.RHO0 * RP.R * T / (RP.GAMMA - 1.0)
        sp = os.path.join(d, "start.npy")
        np.save(sp, u)
        r = table_row(lam)
        su = dict(label=lab, start=dict(path=sp), smax_start=5.485, h_rk3=float(r["h_rk3_4th_order_stencil"]),
                  window_rule=dict(T_window=1.0), acfl_per_dt=5.485 * N)
        json.dump(su, open(os.path.join(d, "setup.json"), "w"))
        built[lab] = dict(built=True)
    os.makedirs(os.path.join(run, "done"), exist_ok=True)
    for p in ("stage", "build"):
        json.dump(dict(ok=True, test=True), open(os.path.join(run, "done", "phase_%s.json" % p), "w"))
    json.dump(dict(cases=built, ok=True, all_built=True), open(os.path.join(run, "done", "build.json"), "w"))
    return run


def rc_job(run):
    p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "rc_job.py"), "expected", "--grid", str(N), "--out", run],
                       env=env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    lines = [x for x in p.stdout.splitlines() if x.startswith("[rc_job")]
    rec = json.load(open(os.path.join(run, "checks", "expected_check.json")))
    marker = os.path.isfile(os.path.join(run, "done", "phase_expected.json"))
    return p.returncode, rec, marker, lines


def t_merge():
    import rc_expected as RE
    d = tempfile.mkdtemp(prefix="rcmerge_")

    def part(lab, stop=False, tok="T"):
        p = os.path.join(d, lab + ".json")
        json.dump(dict(token=tok, cases={lab: dict(ok=not stop, stop=(["T_at_t0"] if stop else []))}), open(p, "w"))
        return p
    try:
        a, b = part("A"), part("B")
        out = {}
        out["ok"] = RE.merge(d, [("A", 0, a), ("B", 0, b)], "T")[1] == "ok"
        s = part("S", stop=True)
        out["stop"] = RE.merge(d, [("A", 0, a), ("S", 2, s)], "T")[1] == "stop"
        out["crash_rc1"] = RE.merge(d, [("A", 0, a), ("B", 1, b)], "T")[1] == "crash"
        out["crash_missing"] = RE.merge(d, [("A", 0, a), ("C", 0, os.path.join(d, "none.json"))], "T")[1] == "crash"
        st = part("D", tok="OLD")
        out["crash_stale"] = RE.merge(d, [("A", 0, a), ("D", 0, st)], "T")[1] == "crash"
        out["crash_wrong_case"] = RE.merge(d, [("A", 0, a), ("E", 0, b)], "T")[1] == "crash"
        r, v = RE.merge(d, [("S", 2, s), ("B", 1, b)], "T")
        out["crash_beats_stop"] = v == "crash" and r["stop"] and "B" in r["crashed"]
        out["file"] = json.load(open(os.path.join(d, "checks", "expected_check.json")))["verdict"] == "crash"
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check("merge_rules", all(out.values()), cases=out)


def t_refuse():
    import rc_expected as RE
    import rc_phys as RP
    d = tempfile.mkdtemp(prefix="rcref_")
    try:
        rc = RE.main(["--run", d, "--cases", "%s,%s" % (RP.label(N, 0.01), RP.label(N, 0.02))])
        wrote = os.path.exists(os.path.join(d, "checks"))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check("refuse_two", rc == RE.EXIT_TWO_LAMBDAS and not wrote, rc=rc, wrote=wrote)


NEG = r"""
import os, sys
sys.path.insert(1, %(here)r); sys.path.insert(1, %(lkd)r)
import rc_chain; rc_chain.apply()
import numpy as np, lk_ctx as LC, lk_chain as LKC, lk_phys as PH, rc_phys as RP, rc_expected as RE
LC.enable_x64()
import jax.numpy as jnp
T = RE.table()
for lam in (0.01, 0.02):
    r = RE.check_case(RP.label(%(N)d, lam), %(run)r, T, np, jnp, LC, LKC, PH, RP)
    print("NEG checked", lam, r["checks"]["K_T0"], flush=True)
"""


def t_one_process():
    run = fake_run({0.01: "ok", 0.02: "ok"})
    try:
        p = subprocess.run([sys.executable, "-B", "-c", NEG % dict(here=HERE, lkd=LKD, N=N, run=run)], env=env(),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    finally:
        shutil.rmtree(run, ignore_errors=True)
    hit = "rc_patch: transport already installed" in p.stdout
    first = "NEG checked 0.01" in p.stdout
    check("one_process", p.returncode != 0 and hit and first and "NEG checked 0.02" not in p.stdout, rc=p.returncode,
          first_lambda_checked=first, guard_error=hit)


def t_phase_two():
    run = fake_run({0.01: "ok", 0.02: "ok"})
    try:
        rc, rec, marker, lines = rc_job(run)
        cs = rec.get("cases", {})
        parts = {c: json.load(open(v["part"])) for c, v in rec.get("children", {}).items()}
        pids = {c: p.get("pid") for c, p in parts.items()}
        toks = set(p.get("token") for p in parts.values())
        kt = {c: (v["checks"]["K_T0"]["code"], v["checks"]["K_T0"]["ok"]) for c, v in cs.items()}
        want = {c: v["lam"] * 1000.0 for c, v in cs.items()}
        k_ok = len(kt) == 2 and all(kt[c][1] and abs(kt[c][0] - want[c]) < 1e-12 * want[c] for c in kt)
        ok = (rc == 0 and rec.get("verdict") == "ok" and not rec.get("crashed") and len(cs) == 2 and
              len(set(pids.values())) == 2 and len(toks) == 1 and None not in toks and k_ok and marker and
              all(v["checks"]["law_scaling"]["ok"] and v["checks"]["T_at_t0"]["ok"] for v in cs.values()))
        check("phase_two_lams", ok, rc=rc, verdict=rec.get("verdict"), K_T0=kt, pids=pids, marker=marker,
              all_checks_ok=rec.get("ok"), not_ok={c: [k for k, x in v["checks"].items() if not x["ok"]]
                                                   for c, v in cs.items()}, log=lines[-1:] if lines else None)
    finally:
        shutil.rmtree(run, ignore_errors=True)


def t_phase_stop():
    run = fake_run({0.03: "hot"})
    try:
        rc, rec, marker, lines = rc_job(run)
        ok = rc == 2 and rec.get("verdict") == "stop" and not marker and not rec.get("crashed") and \
            any("T_at_t0" in v for v in rec.get("stops", {}).values())
        check("phase_stop", ok, rc=rc, verdict=rec.get("verdict"), stops=rec.get("stops"), marker=marker)
    finally:
        shutil.rmtree(run, ignore_errors=True)


def t_phase_crash():
    run = fake_run({0.04: "corrupt"})
    try:
        rc, rec, marker, lines = rc_job(run)
        ok = rc == 6 and rec.get("verdict") == "crash" and not marker and not rec.get("stop") and rec.get("crashed")
        check("phase_crash", ok, rc=rc, verdict=rec.get("verdict"), crashed=rec.get("crashed"), marker=marker,
              log=[x for x in lines if "CRASH" in x][:1])
    finally:
        shutil.rmtree(run, ignore_errors=True)


def t_guard():
    import rc_chain
    rc_chain.apply()
    import lk_phys as PH
    import rc_patch as RPP
    RPP.install_transport(PH.NU, 0.01)
    RPP.install_transport(PH.NU, 0.01)
    try:
        RPP.install_transport(PH.NU, 0.02)
        refused = False
    except RuntimeError as ex:
        refused = "already installed" in str(ex)
    check("guard_intact", refused, second_lambda_refused=refused)


def t_slurm():
    src = open(os.path.join(HERE, "rc_job.slurm")).read().splitlines()
    i = next(k for k, x in enumerate(src) if x.startswith("if ! ok expected"))
    j = next(k for k in range(i, len(src)) if src[k] == "fi")
    block = "\n".join(src[i:j + 1])
    d = tempfile.mkdtemp(prefix="rcslurm_")
    out = {}
    try:
        fake = os.path.join(d, "fakepy.sh")
        open(fake, "w").write("#!/bin/bash\nexit $FAKE_RC\n")
        for name, frc, verdict, want_rc, want_msg in (("rc0", 0, None, 0, "PASSED"),
                                                      ("rc2_stop", 2, "stop", 2, "a T^3 check stopped"),
                                                      ("rc2_no_verdict", 2, None, 6, "no T^3 stop verdict"),
                                                      ("rc2_crash_rec", 2, "crash", 6, "no T^3 stop verdict"),
                                                      ("rc1", 1, None, 6, "CRASHED"), ("rc6", 6, "crash", 6, "CRASHED")):
            run = os.path.join(d, name)
            os.makedirs(os.path.join(run, "checks"))
            if verdict:
                with open(os.path.join(run, "checks", "expected_check.json"), "w") as fh:
                    json.dump(dict(verdict=verdict), fh, indent=1)
            script = ("RUN=%s; PY='bash %s'; J=x; A=''\nok() { return 1; }\nstep() { shift; \"$@\"; }\n"
                      "stop() { echo \"== STOP: $1\"; exit $2; }\n%s\necho PASSED\n" % (run, fake, block))
            p = subprocess.run(["bash", "-c", script], env=dict(os.environ, FAKE_RC=str(frc)), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, universal_newlines=True)
            out[name] = (p.returncode, p.returncode == want_rc and want_msg in p.stdout)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check("slurm_map", all(v[1] for v in out.values()), cases=out)


def main():
    t_merge()
    t_refuse()
    t_slurm()
    t_one_process()
    t_phase_two()
    t_phase_stop()
    t_phase_crash()
    t_guard()
    bad = [k for k, v in RES.items() if not v]
    print("test_rc_expected: %d checks, %d failed %s" % (len(RES), len(bad), bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
