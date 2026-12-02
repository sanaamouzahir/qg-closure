"""test_rc_selftest.py -- laptop test of rc_selftest's reference-record lookup (FROM_LANE_2D_017: smoke 31262213 on 9b61757d
ended exit 3 because rc_selftest walked RUN/ref_out for any file named <case>.json, kept the last one, got ltj's positivity
monitor ltj_ref_monitor/<case>.json (no 'start') and crashed with KeyError 'start').  A fake RUN per check; LKHr1em2_64;
lk_ctx.make_ctx is replaced by a stub that stops the self-test right after the lookup and returns what it was given (start
state, t0, h_RK3, flux d), so no march runs.  Each check runs in its own process (rc_chain.apply()).  Checks:
  both_dirs        ref_out holds reference/<case>.json AND ltj_ref_monitor/<case>.json (the ORCD layout): the self-test
                   uses the reference record (start state, t0, h_RK3, flux d all from it)
  both_dirs_order  the same plus a monitor-type decoy reference/ltj_ref_monitor/<case>.json, which a top-down walk always
                   visits LAST: the old walk-and-keep-last code is certain to pick a monitor here (it must FAIL on 9b61757d)
  missing          only ltj_ref_monitor/<case>.json: exit EXIT_NO_REF, a STOP message naming the exact reference path, out
                   JSON {ok: false, error}, and the monitor file is NOT used (no fallback: the stub is never reached)
  incomplete       reference/<case>.json without 'start' (monitor present too): exit EXIT_NO_REF, message names 'start.path'
    <wsl python> -B test_rc_selftest.py        (env: PYTHONPATH with jaxfluids, JAX_PLATFORMS=cpu, S5_CODE_ROOT)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
LKD = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
TREE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
CASE = "LKHr1em2_64"
CAMP = "halves_fullT_vs_ark3_3d"
RES = {}
REF = dict(t0=0.375, h_rk3=1.25e-4, d=0.0625, fill=7.0)
MONITOR = dict(case=CASE, n_observed=12, rho_min=0.99, p_min=9.9, note="positivity monitor (no start)")


def check(name, ok, **info):
    RES[name] = bool(ok)
    print("  %-16s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def env():
    e = dict(os.environ)
    for k in ("SLURM_JOB_ID", "SLURM_RESTART_COUNT", "RC_LAM_SUBSET", "LK_TEST_CASES", "LK_CHAIN_TEST_GRIDS"):
        e.pop(k, None)
    e.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1", PYTHONDONTWRITEBYTECODE="1")
    return e


def wj(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


def fake_run(reference="full", monitor=True, nested_decoy=False):
    import numpy as np
    run = tempfile.mkdtemp(prefix="rcself_")
    wj(os.path.join(run, "cases", CASE, "setup.json"), dict(label=CASE, window_rule=dict(T_window=1.0)))
    js = os.path.join(run, "ref_out", "json", CAMP)
    sp = os.path.join(run, "ref_start.npy")
    np.save(sp, np.full((5, 4, 8), REF["fill"]))
    if reference == "full":
        wj(os.path.join(js, "reference", CASE + ".json"),
           dict(case=CASE, start=dict(path=sp, t0=REF["t0"]), h_rk3=REF["h_rk3"], smooth_flux=dict(d=REF["d"])))
    elif reference == "no_start":
        wj(os.path.join(js, "reference", CASE + ".json"),
           dict(case=CASE, h_rk3=REF["h_rk3"], smooth_flux=dict(d=REF["d"])))
    if monitor:
        wj(os.path.join(js, "ltj_ref_monitor", CASE + ".json"), MONITOR)
    if nested_decoy:
        wj(os.path.join(js, "reference", "ltj_ref_monitor", CASE + ".json"), MONITOR)
    return run


PROBE = r"""
import json, os, sys
sys.path.insert(1, %(here)r); sys.path.insert(1, %(lkd)r)
import rc_chain; rc_chain.apply()
import numpy as np
import lk_ctx as LC


class Picked(Exception):
    pass


def stub(N, lam, u=None, t=None, h=None, flux=None, flux_d=None, **kw):
    a = np.asarray(u)
    raise Picked(dict(N=N, lam=lam, t0=t, h=h, flux=flux, flux_d=flux_d, u_shape=list(a.shape),
                      u_min=float(a.min()), u_max=float(a.max())))


LC.make_ctx = stub
import rc_selftest as ST
try:
    rc = ST.main(["--run", %(run)r, "--case", %(case)r, "--out", %(out)r])
    print("RESULT " + json.dumps(dict(rc=rc)), flush=True)
except Picked as ex:
    print("RESULT " + json.dumps(dict(picked=ex.args[0])), flush=True)
"""


def probe(run):
    out = os.path.join(run, "checks", "leg_identity.json")
    p = subprocess.run([sys.executable, "-B", "-c", PROBE % dict(here=HERE, lkd=LKD, run=run, case=CASE, out=out)],
                       env=env(), cwd=TREE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    res = None
    for x in p.stdout.splitlines():
        if x.startswith("RESULT "):
            res = json.loads(x[len("RESULT "):])
    rec = None
    if os.path.isfile(out):
        with open(out) as fh:
            rec = json.load(fh)
    tail = [x for x in p.stdout.splitlines() if x.strip()][-2:]
    return p.returncode, res, rec, p.stdout, tail


def picked_reference(res):
    pk = (res or {}).get("picked")
    return bool(pk and pk["t0"] == REF["t0"] and pk["h"] == REF["h_rk3"] and pk["flux_d"] == REF["d"] and
                pk["u_min"] == REF["fill"] and pk["u_max"] == REF["fill"] and pk["u_shape"] == [5, 4, 8])


def t_both(name, nested):
    run = fake_run(nested_decoy=nested)
    try:
        prc, res, rec, txt, tail = probe(run)
        ok = prc == 0 and picked_reference(res)
        check(name, ok, proc_rc=prc, picked=(res or {}).get("picked"), result=res if not ok else None,
              tail=tail if not ok else None)
    finally:
        shutil.rmtree(run, ignore_errors=True)


def no_ref_rc():
    import rc_selftest as ST
    return getattr(ST, "EXIT_NO_REF", None)      # None on the old code (it had no such exit): the check fails cleanly


def t_missing():
    run = fake_run(reference=None)
    want = os.path.join(run, "ref_out", "json", CAMP, "reference", CASE + ".json")
    try:
        prc, res, rec, txt, tail = probe(run)
        ok = (prc == 0 and res == dict(rc=no_ref_rc()) and "STOP" in txt and want in txt and "missing" in txt and
              rec is not None and rec.get("ok") is False and want in rec.get("error", ""))
        check("missing", ok, proc_rc=prc, result=res, out_json=rec, tail=tail)
    finally:
        shutil.rmtree(run, ignore_errors=True)


def t_incomplete():
    run = fake_run(reference="no_start")
    try:
        prc, res, rec, txt, tail = probe(run)
        ok = (prc == 0 and res == dict(rc=no_ref_rc()) and "start.path" in txt and "start.t0" in txt and
              rec is not None and rec.get("ok") is False and "start.path" in rec.get("error", ""))
        check("incomplete", ok, proc_rc=prc, result=res, out_json=rec, tail=tail)
    finally:
        shutil.rmtree(run, ignore_errors=True)


def main():
    for d in (LKD, HERE):
        if d not in sys.path:
            sys.path.insert(1, d)
    t_both("both_dirs", False)
    t_both("both_dirs_order", True)
    t_missing()
    t_incomplete()
    bad = [k for k, v in RES.items() if not v]
    print("test_rc_selftest: %d checks, %d failed %s" % (len(RES), len(bad), bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
