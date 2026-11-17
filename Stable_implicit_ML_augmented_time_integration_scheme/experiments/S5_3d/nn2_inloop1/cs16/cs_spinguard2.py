"""cs_spinguard2.py -- the KH spin-up guard as RULED 17 Nov (coordinator): an ABSOLUTE threshold.  cs_spinguard.py's
relative rule (> 10x growth between 1000-step checks) tripped on the physical roll-up of the KH layers from a low base
(rho w 1.6e-4 -> 6.6e-3; INCIDENT_LOG 17 Nov) and is superseded here (cs_spinguard.py unchanged, its resume-point
override reused as is):
  stop a KH spin-up only if ANY field's high-wavenumber energy fraction (|k| > 24, cs_case.hf_fraction) exceeds
  ABS_THR = 5e-2 (above every known-clean KH state: max 1.9e-2); the finiteness check every 100 steps and the v2 step
  0.9 sqrt(3) / |lambda_max| (cs_case) stay.  Every check is recorded in <spinup dir>/hf_guard2.json.
--wait-rc P: before starting, wait (poll 60 s, at most WAIT_MAX_S) until the other scheduler's task record P shows the
task finished for good (a 0 line, or MAX_TRIES failed lines) or the case's setup record is complete -- so two jobs
never spin the same case at once.
    <jax py> -B cs_spinguard2.py setup --case C --root R [--wait-rc RCFILE]"""
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(1, CODE)
import cs_case as CC  # noqa: E402
import cs_spinguard as G1  # noqa: E402
ljc = CC.ljc

ABS_THR = 5e-2
WAIT_MAX_S, WAIT_POLL_S, MAX_TRIES = 4 * 3600, 60, 2
STATE = {"on": False, "label": None, "dir": None, "series": []}


def abs_guard(hf, thr=ABS_THR):
    """pure: (ok, [indices of fields above thr])"""
    bad = [i for i, x in enumerate(hf) if x > thr]
    return (not bad), bad


def _record():
    if STATE["dir"]:
        ljc.wjson(os.path.join(STATE["dir"], "hf_guard2.json"), dict(label=STATE["label"], abs_thr=ABS_THR,
                                                                   rule="absolute (coordinator 17 Nov)",
                                                                   series=STATE["series"]))


def install():
    import numpy as np
    p0 = ljc._power

    def power(jv, u, n=ljc.NPOWER):
        if STATE["on"] and getattr(u, "shape", None) is not None and len(u.shape) == 4:
            f = CC.hf_fraction(np.asarray(u), np)
            ok, bad = abs_guard(f)
            STATE["series"].append(dict(utc=time.strftime("%FT%TZ", time.gmtime()), hf=f, ok=ok, above=bad))
            _record()
            if not ok:
                raise ljc.Refused("%s: HF GUARD (absolute): high-k energy fraction %s above %g in field(s) %s (stopped, "
                                  "recorded in hf_guard2.json)" % (STATE["label"], ["%.3g" % x for x in f], ABS_THR,
                                                                    bad))
        return p0(jv, u, n)
    ljc._power = power
    s0 = CC.spinup_adaptive

    def spinup_adaptive(root, label, cx, kappa, T0, max_steps=None):
        guard = CC.CASES.get(label, {}).get("flow") == "KH"
        STATE.update(on=guard, label=label, dir=G1.spin_dir(root, label), series=[])
        try:
            return s0(root, label, cx, kappa, T0, max_steps=max_steps)
        finally:
            STATE["on"] = False
    CC.spinup_adaptive = spinup_adaptive


def finished_elsewhere(rc_path, setup_json):
    """pure-ish: True when the other scheduler's task is over for good (0 line or MAX_TRIES failures) or the case's
    setup record is complete; False while it may still run"""
    try:
        if json.load(open(setup_json)).get("complete"):
            return True
    except (OSError, ValueError):
        pass
    try:
        ls = [x.split() for x in open(rc_path) if x.strip()]
    except OSError:
        return True                                       # never started there (or its markers were moved)
    return any(x[0] == "0" for x in ls) or sum(1 for x in ls if int(x[0]) > 0) >= MAX_TRIES


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("setup",))
    ap.add_argument("--case", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--wait-rc", default=None)
    a = ap.parse_args(argv)
    if a.wait_rc:
        sj = ljc.record_path(a.root, a.case)
        t0 = time.time()
        while not finished_elsewhere(a.wait_rc, sj):
            if time.time() - t0 > WAIT_MAX_S:
                CC.say("REFUSED: %s: the other job's setup task is still running after %d s" % (a.case, WAIT_MAX_S))
                return 2
            CC.say("%s: waiting for the other job's setup task (%s)" % (a.case, a.wait_rc))
            time.sleep(WAIT_POLL_S)
    CC._peak_at_exit("setup:" + a.case)
    try:
        CC.extend([a.case])
        G1.apply_override(a.root, a.case)
        install()
        return CC.setup(a.case, a.root)
    except ljc.Refused as ex:
        CC.say("REFUSED: %s" % ex)
        return 2


if __name__ == "__main__":
    sys.exit(main())
