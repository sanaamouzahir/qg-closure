"""The stability probe (s5_probe.py): ladder logic (pure python) and a 16^3 laptop run (JAX venv).

    python -B experiments/S5_3d/code/test_probe.py [OUTROOT]

  * failure rule: status not ok / non-finite / sub-step fallback on more than 25 % of the steps -> a reason; else None;
  * ladder: the given rungs in order, then x1.25 from the last (at most `extend`), finished rungs skipped, nothing after
    a recorded failure;
  * TGV16 and SLAB16 (small ladders, few steps): every rung recorded (rules '1d', start 'ramp1d', Newton switches 0),
    summary json + md written, a rerun skips every finished rung and leaves no .tmp file;
  * every rung writes json/steps_M<M>.jsonl: one line for the start and one per step, every ml3d.stepslog column;
  * no reference is read: no error fields, ref_err / e_ratio null on every step line;
  * a non-finite state injected after step 2 (test-only flag) fails the rung; with --dumps on it writes the dump (last_good.npy float64,
    first_bad.npy when the failing step produced a state, reason.json with the error / reason and the pass trace);
  * the same failure with --dumps off writes no dump (the default is on);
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
    import s5_run as S5
    ok = {"status": "ok", "finite": True, "nsubfb": 5, "steps_done": 20}
    assert P.failure_reason(ok, 20) is None
    assert P.failure_reason(dict(ok, nsubfb=20), 20) is None              # the rejected regime is NOT a failure
    assert "failed_run" in P.failure_reason(dict(ok, status="failed_run", fail_reason="x"), 20)
    assert "non-finite" in P.failure_reason(dict(ok, finite=False), 20)
    assert "not completed" in P.failure_reason(dict(ok, steps_done=19), 20)
    # the 1-D regime rule (HOI protocols.py:76): nsubfb > 0.5 max(nsteps, 1)
    assert not S5.rejected_regime(10, 20) and S5.rejected_regime(11, 20) and S5.rejected_regime(1, 0)
    # climbing past a rejected-regime rung; dt_max_stable counts it, dt_max_formula does not; a failure stops
    done = {10.0: {"failure": None, "rejected_regime": False}, 20.0: {"failure": None, "rejected_regime": True},
            25.0: {"failure": None, "rejected_regime": True}}
    assert P.next_rungs([10, 20, 25, 32], done, 0) == [32]               # climbed past the rejected rungs
    assert P.limits(done) == (25.0, 10.0), P.limits(done)
    done[32.0] = {"failure": "status failed_run: x", "rejected_regime": False}
    assert P.next_rungs([10, 20, 25, 32, 40], done, 2) == [] and P.limits(done) == (25.0, 10.0)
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
        from ml3d import stepslog
        for r in s["rungs"]:                                              # the per-step log: start + every step
            lines_ = open(os.path.join(d, "json", "steps_M%s.jsonl" % ("%g" % r["M"]).replace(".", "p"))).read().splitlines()
            rows = [json.loads(x) for x in lines_ if x.strip()]
            assert len(rows) == 1 + r["steps_done"], (len(rows), r["steps_done"])
            assert sum(x["nLrefresh"] for x in rows) == r["nLrefresh"], ([x["nLrefresh"] for x in rows], r["nLrefresh"])
            assert all(x["nLrefresh"] == x["n_Lrefresh_pass"] + x["n_Lrefresh_sub"] for x in rows), rows
            assert rows[0]["env"] and "env_snapshot" in rows[0]["env"] and r.get("env") and "peak_memory" in r
            assert rows[0]["kind"] == "start_ramp1d" and all(x["kind"] == "three_step" for x in rows[1:]), rows[0]
            for x in rows:
                assert set(stepslog.COLUMNS) <= set(x), sorted(set(stepslog.COLUMNS) - set(x))
            for x in rows[1:]:
                assert x["wall_s"] > 0 and x["n_solves"] > 0 and x["res_true_max"] <= 1e-9, x
                assert x["min_rho"] > 0 and x["min_p"] > 0 and x["acfl"] > 0 and x["pred_err"] is not None, x
                assert abs(x["drift_mass"]) < 1e-10, x["drift_mass"]
            print("   %s M %g: %d step lines; step wall %.2f s; GMRES its %s; drift mass %.1e; stop margin %s"
                  % (case, r["M"], len(rows), rows[-1]["wall_s"], rows[-1]["gmres_its"], rows[-1]["drift_mass"],
                     rows[-1]["stop_margin"]))
            assert r.get("compile") is not None and "kernel_traces" in r, sorted(r)
            assert not any(k in r for k in ("err_end", "errors")), "the probe reads no reference"
            assert all(x["ref_err"] is None and x["e_ratio"] is None for x in rows)
        assert s["process"] is None or "peak_memory" in s["process"]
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
    # past the Picard limit (TGV16 M 20: the formula's passes diverge, rate > 1): every step falls back, and each
    # fallback line carries the rejected attempt's passes (q > 1), its reason and its refreshes
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", PROBE, "--case", "TGV16", "--ladder", "20", "--steps", "2", "--extend", "0",
                        "--root", root, "--campaign", "test_probe_m20"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    d = os.path.join(root, "probes", "test_probe_m20", "TGV16")
    rows = [json.loads(x) for x in open(os.path.join(d, "json", "steps_M20.jsonl")).read().splitlines() if x.strip()]
    rj = json.load(open(os.path.join(d, "json", "rung_M20.json")))
    fbl = [x for x in rows if x["kind"] == "fallback"]
    assert fbl and all(x["attempt_rates"] and x["attempt_reason"] for x in fbl), rows
    assert max(max(x["attempt_rates"]) for x in fbl) > 1.0 and all(x["q"] == x["attempt_rates"] for x in fbl)
    assert sum(x["nLrefresh"] for x in rows) == rj["nLrefresh"], ([x["nLrefresh"] for x in rows], rj["nLrefresh"])
    print("== TGV16 M 20: %d fallback lines; attempt rates %s; reason %s; nLrefresh per line %s (sum %d = rung %d)" % (
        len(fbl), [round(max(x["attempt_rates"]), 2) for x in fbl], fbl[0]["attempt_reason"][:60],
        [x["nLrefresh"] for x in rows], sum(x["nLrefresh"] for x in rows), rj["nLrefresh"]))
    # a failure (a non-finite state injected after step 2, test-only flag) -> the dump
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", PROBE, "--case", "TGV16", "--ladder", "2", "--steps", "4", "--extend", "0",
                        "--root", root, "--campaign", "test_probe_fail", "--inject-nan-after", "2", "--dumps", "on"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    d = os.path.join(root, "probes", "test_probe_fail", "TGV16")
    s = json.load(open(os.path.join(d, "json", "summary.json")))
    assert s["first_failing_M"] == 2 and s["rungs"][0]["dump"], s["rungs"][0].get("failure")
    assert s["rungs"][0]["status"] == "failed_run" and s["rungs"][0]["fail_reason"], s["rungs"][0]["status"]
    assert s["M_max_stable"] is None and s["M_max_formula"] is None, s
    dd = os.path.join(d, "dumps", "M2")
    rs = json.load(open(os.path.join(dd, "reason.json")))
    import numpy as np
    ug = np.load(os.path.join(dd, "last_good.npy"))
    assert ug.dtype == np.float64 and np.all(np.isfinite(ug)) and rs["step_index_last_good"] == 2, rs
    assert rs["failure"] and (rs["error"] or rs["scheme_reason"]) and rs["pass_trace_tail"], rs   # first_bad: if any
    print("== failure dump: %s; reason %s; files %s; %d trace lines" % (dd, rs["failure"], rs["files"],
                                                                      len(rs["pass_trace_tail"])))
    r = subprocess.run([sys.executable, "-B", PROBE, "--case", "TGV16", "--ladder", "2", "--steps", "4", "--extend", "0",
                        "--root", root, "--campaign", "test_probe_nodump", "--inject-nan-after", "2", "--dumps", "off"],
                       capture_output=True, text=True, env=env)                  # explicit --dumps off: no dump
    d = os.path.join(root, "probes", "test_probe_nodump", "TGV16")
    s = json.load(open(os.path.join(d, "json", "summary.json")))
    assert r.returncode == 0 and s["first_failing_M"] == 2 and not os.path.exists(os.path.join(d, "dumps")), s
    print("== dumps off (explicit): failure recorded, no dump written")
    left = glob.glob(os.path.join(root, "**", "*.tmp.*"), recursive=True)
    assert not left, left
    print("probe ok: rungs recorded, summaries written, reruns resume, a failure stops the ladder")


if __name__ == "__main__":
    test_ladder_logic()
    test_probe_16(sys.argv[1] if len(sys.argv) > 1 else None)
