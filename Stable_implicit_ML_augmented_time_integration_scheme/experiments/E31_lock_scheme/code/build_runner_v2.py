"""Build e31_run_v2.py = e31_run.py as DEPLOYED on ORCD (sha256 dfcedb81..., git 83b33905) + the +fwr_fix
skipped-pass record fix.  The deployed e31_run.py is never edited in place (L017): running chains read it.

Bug (WRESX job 25961017, 6 of 10 cells status error:AttributeError, e31_run.py:1862 fwr_law):
  FWRStep.run() seeded self._fwr_rec["fix"] with FWR["fix"] (the BOOLEAN arm switch, True on +fwr_fix) as a
  placeholder.  _fwr_fix() replaces it with the pass-record dict only when the correction pass runs, i.e. when the
  frozen pass ends finite and with a stop not in FAIL_KINDS.  On a step whose frozen pass FAILS (cap_hit /
  nonfinite / ...) the pass is skipped by design, "fix" stays True, and post_step -> fwr_law does True.get("n_K")
  -> AttributeError.  The crash replaces the step's failed_step / failed_start record.  It hits every +fwr_fix cell
  that reaches a failing step; the 1-10x cells of job 25890346 never had one, so it was never seen.

Changes (nothing else; f, tangents, wall and every completed step are unchanged):
  1. _fwr_rec seeds "fix": None, "fix_enabled": bool(FWR["fix"]), "fix_skipped": None (pure helper fwr_rec_init).
  2. When +fwr_fix is on and the pass is skipped, "fix_skipped" records why (helper fwr_fix_gate).
  3. fwr_law raises TypeError on anything other than dict / None in "fix" (fail loud, never mis-charge).
  4. run() asserts the record invariant before returning.
  5. selftest 4g: regression cases (skipped pass -> law (n_wcap, 0, n_wcap); bool rejected; gate reasons).
  6. lane "RV2" admitted (results/RV2/...): the rerun ids equal the lane-R ids that hold the error entries, which
     skip-if-done must not see and which are never overwritten (deletion rule).
Run:  python build_runner_v2.py <path to e31_run.py at sha dfcedb81 (LF)>  -> writes code/e31_run_v2.py
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_SHA = "dfcedb819ab38ef4d8fff9d9e7a01f09dce8960e88a1ea7e5fc6b8769d8dd991"

HEADER = '''"""VERSIONED COPY e31_run_v2.py (E31 lane R, WRES fix-record repair, built by code/build_runner_v2.py):
e31_run.py as deployed on ORCD (sha256 dfcedb81..., git 83b33905) + the +fwr_fix skipped-pass record fix (a step
whose frozen pass fails no longer crashes fwr_law with 'bool' object has no attribute 'get'; it is recorded as the
failed step it is) + lane RV2.  Deployed under its own name so live chains reading e31_run.py never see a swapped
runner; run through e31_job_v2.slurm.  Differs from e31_run.py@dfcedb81 ONLY in the places marked "[v2]".
"""
'''

EDITS = [
    # lane
    ('assert LANE in ("R", "S", "K", "DH", "DS", "P"), LANE',
     'assert LANE in ("R", "S", "K", "DH", "DS", "P", "RV2"), LANE      # [v2] RV2 = reruns under e31_run_v2.py'),
    # record seed
    ('            self._fwr_rec = {"src": FWR["src"], "fix": FWR["fix"], "n_wcap": 0, "weights_from": None}\n',
     '            self._fwr_rec = fwr_rec_init(FWR)            # [v2] "fix" seeded None, never the bool switch\n'),
    # gate
    ('            if FWR["fix"] and fin and info.get("stop_fired") not in Z.X.FAIL_KINDS:\n'
     '                u, fu, q, info = self._fwr_fix(u, fu, q, info, mem)\n',
     '            run_fix, why = fwr_fix_gate(FWR["fix"], fin, info.get("stop_fired"), Z.X.FAIL_KINDS)   # [v2]\n'
     '            if run_fix:\n'
     '                u, fu, q, info = self._fwr_fix(u, fu, q, info, mem)\n'
     '            elif FWR["fix"]:\n'
     '                rec["fix_skipped"] = why                 # [v2] the step failed in its frozen pass\n'),
    # invariant before return
    ('            info["fwr"] = rec\n            return u, fu, q, info, mo\n',
     '            assert rec.get("fix") is None or isinstance(rec["fix"], dict), rec.get("fix")   # [v2]\n'
     '            info["fwr"] = rec\n            return u, fu, q, info, mo\n'),
    # law + helpers
    ('    fr = rec.get("fwr") or {}\n    fx = fr.get("fix") or None\n',
     '    fr = rec.get("fwr") or {}\n    fx = fr.get("fix")\n'
     '    if fx is not None and not isinstance(fx, dict):   # [v2] fail loud: a bool here was the 25961017 crash\n'
     '        raise TypeError("fwr_law: rec[\'fwr\'][\'fix\'] must be a pass-record dict or None, got %r" % (fx,))\n'),
    ('def fwr_law(rec, lw):\n',
     'def fwr_rec_init(fwr):\n'
     '    """[v2] Per-step +fwr record seed.  "fix" holds the correction-pass record dict once the pass ran, else None;\n'
     '    the arm switch lives in "fix_enabled" and a skipped pass says why in "fix_skipped"."""\n'
     '    return {"src": fwr["src"], "fix": None, "fix_enabled": bool(fwr["fix"]), "fix_skipped": None, "n_wcap": 0,\n'
     '            "weights_from": None}\n\n\n'
     'def fwr_fix_gate(fix_on, fin, stop, fail_kinds):\n'
     '    """[v2] (run the +fwr_fix correction pass?, reason when not).  Same condition as dfcedb81: the pass runs only\n'
     '    on a finite frozen solution whose stop is not a failure."""\n'
     '    if not fix_on:\n'
     '        return False, None\n'
     '    if not fin:\n'
     '        return False, "frozen pass non-finite"\n'
     '    if stop in fail_kinds:\n'
     '        return False, "frozen pass failed: %s" % stop\n'
     '    return True, None\n\n\n'
     'def fwr_law(rec, lw):\n'),
    # selftest regression
    ('    assert fwr_law({"fwr": {"n_wcap": 1, "fix": {"n_K": 3}}}, lw_) == (3, 8, 11)\n',
     '    assert fwr_law({"fwr": {"n_wcap": 1, "fix": {"n_K": 3}}}, lw_) == (3, 8, 11)\n'
     '    # [v2] regression (WRESX 25961017): a step whose frozen pass fails keeps the seeded record; the law must\n'
     '    # charge the weight evaluation only, and a bool in "fix" must be refused loudly, never .get()-ed\n'
     '    seed_ = fwr_rec_init({"src": "p", "fix": True})\n'
     '    assert seed_["fix"] is None and seed_["fix_enabled"] is True and seed_["fix_skipped"] is None\n'
     '    assert fwr_rec_init({"src": "p", "fix": False})["fix_enabled"] is False\n'
     '    fk_ = ("cap_hit", "nonfinite")\n'
     '    assert fwr_fix_gate(True, True, "E1", fk_) == (True, None)\n'
     '    assert fwr_fix_gate(True, True, "cap_hit", fk_) == (False, "frozen pass failed: cap_hit")\n'
     '    assert fwr_fix_gate(True, False, "E1", fk_) == (False, "frozen pass non-finite")\n'
     '    assert fwr_fix_gate(False, True, "cap_hit", fk_) == (False, None)\n'
     '    seed_["n_wcap"], seed_["fix_skipped"] = 1, "frozen pass failed: cap_hit"\n'
     '    assert fwr_law({"fwr": seed_}, lw_) == (1, 0, 1)\n'
     '    for bad_ in (True, False, 1, "x"):\n'
     '        try:\n'
     '            fwr_law({"fwr": {"n_wcap": 1, "fix": bad_}}, lw_)\n'
     '            raise RuntimeError("fwr_law accepted fix=%r" % (bad_,))\n'
     '        except TypeError:\n'
     '            pass\n'
     '    out["wres_fix_record_v2"] = "ok"\n'),
]


def main():
    src = sys.argv[1]
    txt = open(src, encoding="utf-8").read().replace("\r\n", "\n")
    sha = hashlib.sha256(txt.encode()).hexdigest()
    assert sha == SRC_SHA, "source is not the deployed e31_run.py: %s" % sha
    for old, new in EDITS:
        n = txt.count(old)
        assert n == 1, (n, old[:80])
        txt = txt.replace(old, new)
    out = os.path.join(HERE, "e31_run_v2.py")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(HEADER + txt)
    print(out, hashlib.sha256((HEADER + txt).encode()).hexdigest())


if __name__ == "__main__":
    main()
