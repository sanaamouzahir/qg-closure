"""The stability probe (s5_probe.py): ladder logic (pure python) and a 16^3 laptop run (JAX venv).

    python -B experiments/S5_3d/code/test_probe.py [OUTROOT]

  * failure rule: status not ok / non-finite / sub-step fallback on more than 25 % of the steps -> a reason; else None;
  * ladder: the given rungs in order, then x1.25 from the last (at most `extend`), finished rungs skipped, nothing after
    a recorded failure;
  * TGV16 and SLAB16 (small ladders, few steps): every rung recorded (rules '1d', start 'ramp1d', Newton switches 0),
    summary json + md written, a rerun skips every finished rung and leaves no .tmp file;
  * a rung forced to fail (the sub-step threshold at its limit is simulated on a recorded row) stops the ladder.
"""
import glob
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PROBE = os.path.join(HERE, "s5_probe.py")


def test_ladder_logic():
    import s5_probe as P
    ok = {"status": "ok", "finite": True, "nsubfb": 5}
    assert P.failure_reason(ok, 20) is None                              # 5 of 20 = 25 %: not more than 25 %
    assert "sub-step" in P.failure_reason(dict(ok, nsubfb=6), 20)
    assert "status" in P.failure_reason(dict(ok, status="failed_step"), 20)
    assert "non-finite" in P.failure_reason(dict(ok, finite=False), 20)
    assert P.next_rungs([10, 20], {}, 2) == [10, 20, 25.0, 31.25]
    assert P.next_rungs([10, 20], {10.0: {"failure": None}}, 1) == [20, 25.0]
    assert P.next_rungs([10, 20, 30], {10.0: {"failure": None}, 20.0: {"failure": "x"}}, 3) == []
    assert P.next_rungs([10, 30], {10.0: {"failure": None}, 20.0: {"failure": "x"}}, 3) == []   # failure off the ladder
    print("ladder logic ok")


def _run(root, case, ladder, steps, extend):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", PROBE, "--case", case, "--ladder", ladder, "--steps", str(steps),
                        "--extend", str(extend), "--root", root, "--campaign", "test_probe"], capture_output=True,
                       text=True, env=env)
    return r.returncode, [ln for ln in r.stdout.splitlines() if ln.startswith(("==", "Largest"))], r.stderr[-2000:]


def test_probe_16(root=None):
    try:
        import jax  # noqa: F401
    except ImportError:
        print("SKIP: jax not installed")
        return
    root = root or tempfile.mkdtemp(prefix="s5probe_")
    for case, ladder in (("TGV16", "2,4"), ("SLAB16", "2,4")):
        code, lines, err = _run(root, case, ladder, 4, 1)
        print("\n".join(lines))
        assert code == 0, (case, err)
        d = os.path.join(root, "probes", "test_probe", case)
        s = json.load(open(os.path.join(d, "json", "summary.json")))
        assert os.path.exists(os.path.join(d, "md", "summary.md"))
        for r in s["rungs"]:
            assert r["rules"] == "1d" and r["start"] == "ramp1d" and r["nswitch"] == 0, r
            for k in ("status", "steps_done", "nsubfb", "nLrefresh", "passes_mean", "acoustic_cfl_t0", "failure"):
                assert k in r, (case, k)
            if not r["failure"]:
                assert r["steps_done"] == 4 and r["status"] == "ok", r
        n_rungs = len(s["rungs"])
        assert n_rungs >= 1
        failed = [r for r in s["rungs"] if r["failure"]]
        assert len(failed) <= 1 and (not failed or failed[0] is s["rungs"][-1]), "a rung ran after a failure"
        print("== %s: largest completed M %s, first failing M %s (%s)" % (
            case, s["largest_completed_M"], s["first_failing_M"], s["first_failure_reason"]))
        code, lines, err = _run(root, case, ladder, 4, 1)                 # resume: nothing re-run
        assert code == 0, err
        assert sum("SKIP" in ln for ln in lines) == n_rungs, lines
        assert not any(ln.startswith("== %s M" % case) for ln in lines), lines
        if not failed:                                                    # a recorded failure stops the ladder
            last = s["rungs"][-1]
            p = glob.glob(os.path.join(d, "json", "rung_M%s.json" % ("%g" % last["M"]).replace(".", "p")))[0]
            last["failure"] = "simulated"
            json.dump(last, open(p, "w"))
            code, lines, err = _run(root, case, ladder + ",8", 4, 1)
            assert code == 0 and not any(ln.startswith("== %s M" % case) for ln in lines), lines
    left = glob.glob(os.path.join(root, "**", "*.tmp.*"), recursive=True)
    assert not left, left
    print("probe ok: rungs recorded, summaries written, reruns resume, a failure stops the ladder")


if __name__ == "__main__":
    test_ladder_logic()
    test_probe_16(sys.argv[1] if len(sys.argv) > 1 else None)
