"""test_lk_accept.py -- the sweep gate's acceptance path (Sanaa's ruling 24 Nov on V_4): pass with V_PASS true; pass with
V_PASS false + the exact acceptance file; refuse on a sha256 mismatch, an extra failed criterion, a missing file, a
wrong key set, or no acceptance at all.  Pure python.
    python -B test_lk_accept.py"""
import hashlib
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lk_job as J  # noqa: E402

RULING = "accept, no need to diagnose. Sweep goes next."


def verdict(d, p1_rows_ok=(False, True, True), p2_ok=True):
    v = dict(P1=dict(rows=[dict(t=t, ok=o) for t, o in zip((2.0, 4.0, 6.0), p1_rows_ok)], ok=all(p1_rows_ok)),
             P2=dict(rows=[dict(t=2.0, ok=p2_ok), dict(t=4.0, ok=True)], ok=p2_ok),
             P3=dict(rows=[dict(t=2.0, ok=True)], ok=True), P4=dict(rows=[]), V_PASS=bool(all(p1_rows_ok) and p2_ok))
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "V_VERDICT.json")
    json.dump(v, open(p, "w"))
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def accept(path, sha, crit=("P1@t=2",), extra=None):
    a = dict(accepted_by="Sanaa", date="2026-11-24", ruling=RULING, v_verdict_sha256=sha,
             failed_criteria_accepted=list(crit))
    a.update(extra or {})
    json.dump(a, open(path, "w"))
    return path


def main():
    d = tempfile.mkdtemp()
    res = {}
    v1 = os.path.join(d, "Vpass")
    verdict(v1, (True, True, True))
    res["v_pass"] = J.gate_v(v1, None)["ok"] is True
    v2 = os.path.join(d, "V4")
    s2 = verdict(v2)
    g = J.gate_v(v2, accept(os.path.join(d, "acc.json"), s2))
    res["exact_acceptance"] = g["ok"] is True and g["accepted"]["label"] == "validation accepted by ruling with P1@t=2 failed"
    res["no_acceptance_refused"] = J.gate_v(v2, None)["ok"] is False
    res["missing_file_refused"] = J.gate_v(v2, os.path.join(d, "nope.json"))["ok"] is False
    res["sha_mismatch_refused"] = J.gate_v(v2, accept(os.path.join(d, "a2.json"), "0" * 64))["ok"] is False
    v3 = os.path.join(d, "V4b")
    s3 = verdict(v3, (False, True, True), p2_ok=False)
    res["extra_failure_refused"] = J.gate_v(v3, accept(os.path.join(d, "a3.json"), s3))["ok"] is False
    res["wrong_keys_refused"] = J.gate_v(v2, accept(os.path.join(d, "a4.json"), s2, extra=dict(note="x")))["ok"] is False
    ok = all(res.values())
    print("  acceptance  %s  %s" % ("ok  " if ok else "FAIL", res))
    print("test_lk_accept: 1 check, failed %s" % ([] if ok else [k for k, v in res.items() if not v]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
