"""Every number on a vorticity frame / still shows its significant digits (10 Nov).

    python -B test_canvas_numbers.py

1. vorticity_samples.num: 0 -> "0"; 1e-3 <= |x| < 1e4 plain; otherwise m x 10^e.  For a grid of values over 1e-12 .. 1e6
   the printed number parses back to x within half a unit of its last significant digit, and it never contains python's
   raw e-notation ("2.423e-06") or a fixed-decimal zero ("0.0000") for a nonzero x.
2. render_slices end to end (Agg, temp dir) for every RUNS_LATE run and for the extreme frames the movies draw (hot bump
   t = 2.423e-6 with CFL 6.45e-7, t = 0, a pre-run frame with t0 = 0): every canvas string (fig.text) and every axis
   offset text (the colorbar's 1e-5 scale) is captured; none holds raw e-notation; the t, t0, dt/h_RK3 and CFL values
   parse back to the run's numbers.
"""
import os
import re
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vorticity_samples as vs  # noqa: E402
import matplotlib.figure  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FAILS = []
RAW_E = re.compile(r"\d[eE][-+−]?\d")          # 2.423e-06, 1e-5, 1e−5
NUMTOK = re.compile(r"(-?\d+(?:\.\d+)?)(?:\\times10\^\{(-?\d+)\})?")


def check(cond, msg):
    print((("ok   " if cond else "FAIL ") + msg).encode("ascii", "backslashreplace").decode(), flush=True)
    if not cond:
        FAILS.append(msg)


def parse(s):
    """value of a num()/sci() string: '0.00934', '6.45\\times10^{-7}', '0'"""
    m = NUMTOK.fullmatch(s)
    assert m, s
    return float(m.group(1)) * (10.0 ** int(m.group(2)) if m.group(2) else 1.0)


def sig_ok(s, x, nd):
    if x == 0:
        return s == "0"
    return abs(parse(s) - x) <= 0.5 * 10 ** (np.floor(np.log10(abs(x))) - nd + 1) * (1 + 1e-9)


def t_num():
    bad = []
    for nd in (3, 4):
        for e in np.arange(-12, 6.01, 0.25):
            for m in (1.0, 2.423, 6.451690661544461, 9.574994576523819, 9.9996):
                x = m * 10 ** e
                for v in (x, -x):
                    s = vs.num(v, nd)
                    if RAW_E.search(s) or not sig_ok(s, v, nd) or (re.fullmatch(r"-?0\.0*", s) and v != 0):
                        bad.append((nd, v, s))
    check(not bad, "num(): significant digits kept, no raw e-notation, no all-zero decimals (%s)" % (bad[:3],))
    check(vs.num(0) == "0" and vs.num(0.0, 3) == "0", "num(0) == '0'")
    check(vs.num(2.4229e-06) == r"2.423\times10^{-6}", "num(2.4229e-6) = 2.423 x 10^-6 (was '2.423e-06')")
    check(vs.num(6.451690661544461e-07, 3) == r"6.45\times10^{-7}", "hot-bump CFL unchanged: 6.45 x 10^-7")
    check(vs.num(0.00933641756945815, 3) == "0.00934", "Taylor-Green CFL unchanged: 0.00934")
    check(vs.num(0.0009574994576523819, 3) == r"9.57\times10^{-4}", "weak-heater CFL unchanged: 9.57 x 10^-4")
    check(vs.num(5102.636363636364) == "5103", "dt/h_RK3 5102.6 -> 5103 (unchanged)")


def capture(run, tmp, tag):
    texts, offsets = [], []
    orig_text, orig_close = matplotlib.figure.Figure.text, plt.close

    def text(self, x, y, s, *a, **k):
        texts.append(s)
        return orig_text(self, x, y, s, *a, **k)

    def close(fig=None):
        if isinstance(fig, matplotlib.figure.Figure):
            for ax in fig.axes:
                for axis in (ax.xaxis, ax.yaxis):
                    offsets.append(axis.get_offset_text().get_text())
        return orig_close(fig)

    matplotlib.figure.Figure.text, plt.close = text, close
    try:
        rng = np.random.default_rng(0)
        amp = 1.16e-5 if "bump" in run["name"] else 5.0      # the hot bump's omega_z scale
        sl = [amp * rng.standard_normal((vs.N_GRID, vs.N_GRID)) for _ in range(3)]
        vs.render_slices(run, *sl, os.path.join(tmp, "%s.png" % tag), vmax=amp * 4)
    finally:
        matplotlib.figure.Figure.text, plt.close = orig_text, orig_close
    return texts, [o for o in offsets if o]


def t_render():
    tmp = tempfile.mkdtemp(prefix="canvasnum_")
    try:
        hot = [r for r in vs.RUNS_LATE if "bump" in r["name"]][0]
        cases = [(r["name"], r) for r in vs.RUNS_LATE]
        cases += [("hot bump frame N=300", dict(hot, N=300, t=300 * hot["dt"])),
                  ("hot bump frame t=0", dict(hot, N=0, t=0.0)),
                  ("weak-heater pre-run frame", dict(vs.RUNS_LATE[3], N=12, t=12 * vs.RUNS_LATE[3]["dt"], t0=0.0))]
        for i, (lab, run) in enumerate(cases):
            texts, offs = capture(run, tmp, "r%d" % i)
            allt = texts + offs
            check(not [s for s in allt if RAW_E.search(s)], "%s: no raw e-notation on the canvas (%s)"
                  % (lab, [s for s in allt if RAW_E.search(s)][:2]))
            bottom = [s for s in texts if "shown at" in s][0]
            cfl = [s for s in texts if "acoustic CFL" in s][0]
            top = [s for s in texts if s.startswith("$t=")][0]
            t_bot = re.search(r"shown at \$t=([^$]+)\$", bottom).group(1)
            t0 = re.search(r"\$t_0=([^$]+)\$", bottom).group(1)
            M = re.search(r"h_\{RK3\}=([^$]+)\$  \(", bottom).group(1)
            c = re.search(r"CFL \$=\\ ([^$]+)\$", cfl).group(1)
            check(sig_ok(top[3:-1], run["t"], 4) and sig_ok(t_bot, run["t"], 4) and sig_ok(t0, run["t0"], 4)
                  and sig_ok(M, run["M"], 4) and sig_ok(c, run["acfl"], 3),
                  "%s: t=%s / %s, t0=%s, dt/h=%s, CFL=%s parse back" % (lab, top[3:-1], t_bot, t0, M, c))
            if "bump" in lab or "bump" in run["name"]:
                check(any("times" in o or "10^" in o for o in offs), "%s: colorbar offset in x10^e form (%s)" % (lab, offs))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    t_num()
    t_render()
    print("== %s (%d failures)" % ("ALL OK" if not FAILS else "FAILED", len(FAILS)))
    sys.exit(1 if FAILS else 0)
