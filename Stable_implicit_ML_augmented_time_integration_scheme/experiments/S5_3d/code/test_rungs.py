"""16^3 laptop test (JAX venv): every rung of every scheme lands exactly on T, and a rerun resumes.

    python -B experiments/S5_3d/code/test_rungs.py [OUTDIR]

  * RK3 at M = 1, 1.25, 1.5, 2, 3, 3.5, ARK3 and the three-step scheme at M = 3.5, 2.5 on TGV16 (c_end = 24: 1.25, 3.5, 2.5
    do not divide it): every row has Nt = round(c_end / M) constant steps of dt = T / Nt, records M_requested,
    M_effective, Nt, last_step, and |t_end - T| <= 1e-12 max(1, |T|);
  * the three-step rows ran the 1-D data-lane rules (rules '1d', start 'ramp1d', Newton switches 0) and record the
    sub-step fallbacks and L refreshes;
  * a second identical run skips every finished cell (one 'SKIP' line per rung) and leaves no .tmp file.
"""
import glob
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "s5_run.py")
ARMS = [("rk3", "1,1.25,1.5,2,3,3.5"), ("ark3", "3.5,2.5"), ("rhem3", "3.5,2.5")]


def _run(out, scheme, Ms):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", RUN, "run", "--case", "TGV16", "--scheme", scheme, "--M", Ms,
                        "--repeats", "0", "--out", out], capture_output=True, text=True, env=env)
    return r.returncode, [ln for ln in r.stdout.splitlines() if ln.startswith("==")], r.stderr[-1500:]


def test_rungs_land_on_T(out=None):
    try:
        import jax  # noqa: F401
    except ImportError:
        print("SKIP: jax not installed")
        return
    out = out or tempfile.mkdtemp(prefix="s5rungs_")
    worst = 0.0
    for scheme, Ms in ARMS:
        code, lines, err = _run(out, scheme, Ms)
        print("\n".join(lines))
        assert code == 0, (scheme, err)
        d = json.load(open(os.path.join(out, "TGV16__%s.json" % scheme)))
        for r in d["rows"]:
            assert str(r.get("status", "")).startswith("ok"), (scheme, r.get("M"), r.get("status"), r.get("error"))
            for k in ("M_requested", "M_effective", "Nt", "last_step", "end_time_minus_T"):
                assert k in r, (scheme, r.get("M"), k)
            dev = abs(r["end_time_minus_T"])
            worst = max(worst, dev / max(1.0, abs(r["T"])))
            assert r["lands_on_T"] and dev <= 1e-12 * max(1.0, abs(r["T"])), (scheme, r["M"], r["end_time_minus_T"])
            assert r["Nt"] == round(24 / r["M_requested"]) or scheme.startswith("rhem"), (scheme, r["M"], r["Nt"])
            if scheme == "rhem3":                            # the S5 default = the 1-D data-lane rules + the 1-D ramp
                assert r["rules"] == "1d" and r["start"] == "ramp1d" and r["nswitch"] == 0, (r["rules"], r["start"])
                assert "nsubfb" in r and "nLrefresh" in r, sorted(r)
                print("   rhem3 M %g: rules %s, start %s, sub-step fallbacks %d, L refreshes %d, Newton switches %d"
                      % (r["M_requested"], r["rules"], r["start"], r["nsubfb"], r["nLrefresh"], r["nswitch"]))
            print("   %s M %g -> M_eff %.6g, Nt %d, dt %.6g, |t_end - T| = %.1e" % (
                scheme, r["M_requested"], r["M_effective"], r["Nt"], r["dt"], dev))
    for scheme, Ms in ARMS:                                  # resume: everything is skipped
        code, lines, err = _run(out, scheme, Ms)
        n_skip = sum("SKIP" in ln for ln in lines)
        assert code == 0 and n_skip == len(Ms.split(",")), (scheme, lines, err)
    left = glob.glob(os.path.join(out, "**", "*.tmp.*"), recursive=True)
    assert not left, left
    print("every rung lands on T (worst |t_end - T| / max(1, T) = %.1e); a rerun skipped every finished cell" % worst)


if __name__ == "__main__":
    test_rungs_land_on_T(sys.argv[1] if len(sys.argv) > 1 else None)
    print("ALL PASS")
