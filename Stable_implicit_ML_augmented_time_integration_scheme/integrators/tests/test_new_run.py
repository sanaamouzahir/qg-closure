"""tools/new_run.py: snapshot + stamp, the boot imports the SNAPSHOT (never the live package), tamper detection.

    python -B -I integrators/tests/test_new_run.py

Works in a fresh temporary folder (removed at the end; nothing in the project is written).
  test_snapshot_and_boot   snapshot -> --check clean; a separate python process imports <run>/code/integrators_boot.py
                           with the project root FIRST on its sys.path: the imported package must be the snapshot, the
                           stamp re-verified, and its scheme's 1-D heater march bit-equal to x4_rhem2_v2's
  test_refuse_overwrite    a second snapshot into the same run is refused
  test_tamper_detected     one changed byte in the snapshot -> --check reports it and the boot refuses to import
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _refs  # noqa: E402

_refs.path_setup()
sys.path.insert(0, os.path.join(_refs.PKG, "tools"))
import new_run as NR  # noqa: E402

PROBE = r'''
import hashlib, os, sys
sys.path.insert(0, {root!r})                      # the LIVE package's parent first: the boot must still win
sys.path.insert(0, {code!r})
import integrators_boot as B
import integrators
assert os.path.dirname(os.path.dirname(os.path.abspath(integrators.__file__))) == {code!r}, integrators.__file__
from integrators.scheme import rhem2 as P
assert os.path.abspath(P.__file__).startswith({code!r}), P.__file__
sys.path.append({x4c!r})
import x4_rbench1d as B1
p = B1.Cond1D(M=16, kind="heater")
S, recs, info = P.march(P.RHEM2(p), p.u0(), 0.0, 0.3, 8, start="half2")
print("SHA", hashlib.sha256(S["u"].tobytes()).hexdigest(), B.N_VERIFIED, B.VERSION, P.__file__)
'''


def _ref_sha():
    R2, R3, A2, A3, B1, BV = _refs.refs()
    p = B1.Cond1D(M=16, kind="heater")
    S, recs, info = R2.march(R2.RHEM2(p), p.u0(), 0.0, 0.3, 8, start="half2")
    return hashlib.sha256(np.asarray(S["u"]).tobytes()).hexdigest()


def _probe(code):
    src = PROBE.format(root=_refs.ROOT, code=code, x4c=_refs.X4C)
    return subprocess.run([sys.executable, "-B", "-I", "-c", src], capture_output=True, text=True, timeout=600)


def test_snapshot_and_boot(report=None):
    d = tempfile.mkdtemp(prefix="integrators_run_test_")
    try:
        code, n, version, head, dirty = NR.snapshot(d)
        assert n >= 15, n
        nchk, bad = NR.check(d)
        assert nchk == n and not bad
        stamp = open(os.path.join(code, NR.STAMP), encoding="utf-8").read()
        assert ("version %s" % version) in stamp and "git_commit " in stamp
        r = _probe(code)
        assert r.returncode == 0, r.stderr[-3000:]
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("SHA ")][0].split()
        assert line[1] == _ref_sha(), "the snapshot's scheme differs from x4_rhem2_v2"
        assert int(line[2]) == n and line[3] == version
        if report is not None:
            report.append({"files": n, "version": version, "git": head, "uncommitted": dirty[:80],
                           "boot_imports": line[4], "march_sha_equals_reference": True})
    finally:
        shutil.rmtree(d)


def test_refuse_overwrite(report=None):
    d = tempfile.mkdtemp(prefix="integrators_run_test_")
    try:
        NR.snapshot(d)
        try:
            NR.snapshot(d)
        except SystemExit:
            if report is not None:
                report.append({"second_snapshot": "refused"})
            return
        raise AssertionError("a second snapshot overwrote the first")
    finally:
        shutil.rmtree(d)


def test_tamper_detected(report=None):
    d = tempfile.mkdtemp(prefix="integrators_run_test_")
    try:
        code, n, _, _, _ = NR.snapshot(d)
        p = os.path.join(code, "integrators", "scheme", "rhem2.py")
        with open(p, "ab") as fh:
            fh.write(b"\n")
        nchk, bad = NR.check(d)
        assert bad == ["scheme/rhem2.py"], bad
        r = _probe(code)
        assert r.returncode != 0 and "snapshot file differs from its stamp" in r.stderr, r.stderr[-2000:]
        if report is not None:
            report.append({"tamper": "detected by --check and by the boot"})
    finally:
        shutil.rmtree(d)


if __name__ == "__main__":
    import json
    rep = {}
    for n_, fn in sorted(globals().items()):
        if n_.startswith("test_") and callable(fn):
            r_ = []
            fn(r_)
            rep[n_] = r_
            print("PASS", n_)
    print(json.dumps(rep, indent=1))
