"""cs_spinguard.py -- the coordinator's decisions of 17 Nov on the KH spin-ups, ADDITIVE (cs_case.py unchanged):
 (1) RESUME-POINT OVERRIDE: CS_SPIN_OVERRIDE = a json {label: {"action": "restart" | "resume", "why": ...}} staged in
     the run folder.  'restart': the case's existing spin-up checkpoint (ckpt.json / ckpt.npy, the v1 one) is MOVED (never
     deleted) to <spinup dir>/superseded_ckpt_v1/ once (marker override_applied.json), so the v2 spin-up starts from
     u(0); a later requeue then resumes the NEW v2 checkpoints.  Only the latest checkpoint is kept by the spin-up, so
     "an earlier checkpoint" never exists: the rule (>= 3000 steps before the blowup, else restart) gives restart for
     KH 0.0502 (k 15000 vs blowup 17900) and KH 0.075 (k 20000 vs 20900).
 (2) HARD GUARD on every KH spin-up: at each 1000-step h re-measurement the state's high-wavenumber energy fraction
     (|k| > 24, per field, cs_case.hf_fraction) is computed; if any field's fraction grows by more than GUARD_X (10x)
     between consecutive checks (both values floored at FLOOR = 1e-4), the task stops (ljc.Refused), flagged and recorded in
     <spinup dir>/hf_guard.json (the whole series is recorded either way).
Hook: ljc._power (the |lambda_max| power iteration the spin-up calls once per chunk on the current state) is wrapped
ONLY while cs_case.spinup_adaptive runs.
    <jax py> -B cs_spinguard.py setup --case C --root R        (= cs_case.py setup with (1) + (2))"""
import json
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(1, CODE)
import cs_case as CC  # noqa: E402
ljc = CC.ljc

GUARD_X, FLOOR = 10.0, 1e-4          # fractions below 1e-4 are floored (a field starting at 0, e.g. rho w at u(0), would trip)
STATE = {"on": False, "label": None, "dir": None, "prev": None, "series": []}


def spin_dir(root, label):
    return os.path.join(ljc.case_dir(root, label), "spinup", "adaptive_k%r" % float(CC.CASES[label]["kappa0"]))


def apply_override(root, label, path=None):
    path = path or os.environ.get("CS_SPIN_OVERRIDE")
    if not path or not os.path.exists(path):
        return None
    ov = (json.load(open(path)) or {}).get(label)
    if not ov:
        return None
    d = spin_dir(root, label)
    mk = os.path.join(d, "override_applied.json")
    if os.path.exists(mk):
        return dict(json.load(open(mk)), already=True)
    rec = dict(label=label, override=ov, utc=time.strftime("%FT%TZ", time.gmtime()), moved=[])
    if ov.get("action") == "restart":
        sd = os.path.join(d, "superseded_ckpt_v1")
        os.makedirs(sd, exist_ok=True)
        for f in ("ckpt.json", "ckpt.npy"):
            p = os.path.join(d, f)
            if os.path.exists(p):
                shutil.move(p, os.path.join(sd, f))
                rec["moved"].append(f)
        with open(os.path.join(sd, "README.txt"), "a") as fh:
            fh.write("%s: moved here by the resume-point override (%s): %s\n" % (rec["utc"], path, ov.get("why")))
    os.makedirs(d, exist_ok=True)
    ljc.wjson(mk, rec)
    CC.say("%s: spin-up override %s applied (moved %s)" % (label, ov.get("action"), rec["moved"]))
    return rec


def _record():
    if STATE["dir"]:
        ljc.wjson(os.path.join(STATE["dir"], "hf_guard.json"), dict(label=STATE["label"], guard_x=GUARD_X, floor=FLOOR,
                                                                  series=STATE["series"]))


def install():
    import numpy as np
    p0 = ljc._power

    def power(jv, u, n=ljc.NPOWER):
        if STATE["on"] and getattr(u, "shape", None) is not None and len(u.shape) == 4:
            f = CC.hf_fraction(np.asarray(u), np)
            prev = STATE["prev"]
            ratio = max(max(a, FLOOR) / max(b, FLOOR) for a, b in zip(f, prev)) if prev else None
            STATE["series"].append(dict(utc=time.strftime("%FT%TZ", time.gmtime()), hf=f, max_ratio=ratio))
            _record()
            if ratio is not None and ratio > GUARD_X:
                STATE["series"][-1]["FLAG"] = "high-k fraction grew %.3g x (> %g) between consecutive checks" % (
                    ratio, GUARD_X)
                _record()
                raise ljc.Refused("%s: HF GUARD: the high-k energy fraction grew %.3g x (> %g x) between consecutive "
                                  "1000-step checks: %s -> %s (stopped, recorded in hf_guard.json)" % (
                                      STATE["label"], ratio, GUARD_X, prev, f))
            STATE["prev"] = f
        return p0(jv, u, n)
    ljc._power = power
    s0 = CC.spinup_adaptive

    def spinup_adaptive(root, label, cx, kappa, T0, max_steps=None):
        guard = CC.CASES.get(label, {}).get("flow") == "KH"
        STATE.update(on=guard, label=label, dir=spin_dir(root, label), prev=None, series=[])
        try:
            return s0(root, label, cx, kappa, T0, max_steps=max_steps)
        finally:
            STATE["on"] = False
    CC.spinup_adaptive = spinup_adaptive


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("setup",))
    ap.add_argument("--case", required=True)
    ap.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    CC._peak_at_exit("setup:" + a.case)
    try:
        CC.extend([a.case])
        apply_override(a.root, a.case)
        install()
        return CC.setup(a.case, a.root)
    except ljc.Refused as ex:
        CC.say("REFUSED: %s" % ex)
        return 2


if __name__ == "__main__":
    sys.exit(main())
