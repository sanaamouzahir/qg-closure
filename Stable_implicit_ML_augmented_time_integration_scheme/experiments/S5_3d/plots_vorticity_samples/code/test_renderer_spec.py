"""The 10 Nov renderer spec (Sanaa): interpolation, per-frame CFL, plain box.  Laptop, Agg, no jax.

    python -B test_renderer_spec.py

1. render_slices (vorticity and temperature): every imshow image uses interpolation 'gaussian'; the 3-D panel holds only
   surfaces ON the cube faces (every polygon vertex has one coordinate constant at 0 or 1 and the three faces x = 1, y = 0,
   z = 1 are all present: no interior / cut-away plane); its face colours equal cmap(norm(boundary cells)); the CFL box
   prints the label and value it is given.
2. acoustic_cfl(U, dt) = max(|u| + c) dt / dx on a synthetic state, against an independent loop over cells; temperature
   = (gamma - 1)(E - ke)/(rho R).
3. vortsamples end to end on synthetic pre-run + long-run folders (temp dir, no clip): each frame's CFL is computed from
   ITS state with ITS dt (they differ frame to frame), equals the stored scalars' acfl_wave, and each still prints its own
   frame's CFL (not a max); heater cases get vorticity AND temperature stills; the colour range is the all-frames rule.
"""
import json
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
from matplotlib import colors  # noqa: E402

FAILS = []


def check(cond, msg):
    print((("ok   " if cond else "FAIL ") + msg).encode("ascii", "backslashreplace").decode(), flush=True)
    if not cond:
        FAILS.append(msg)


def state(seed, amp=0.3):
    rng = np.random.default_rng(seed)
    N = vs.N_GRID
    x = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    rho = 1.0 + 0.2 * np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Z)
    u = amp * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y) + 0.01 * rng.standard_normal((N, N, N))
    v = -amp * np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    w = 0.05 * np.sin(2 * np.pi * Z)
    p = 0.6 * (1 + 0.3 * np.cos(2 * np.pi * Y))
    E = p / (vs.GAMMA - 1) + 0.5 * rho * (u * u + v * v + w * w)
    return np.stack([rho, rho * u, rho * v, rho * w, E])


def capture(fn):
    figs, orig = [], plt.close

    def close(fig=None):
        if isinstance(fig, matplotlib.figure.Figure):
            figs.append(fig)
        return orig(fig)
    plt.close = close
    try:
        fn()
    finally:
        plt.close = orig
    return figs[-1]


def verts3d(c):
    """all 3-D vertices of a Poly3DCollection, (n, 3) (matplotlib >= 3.9 keeps them in _faces, older in _vec)"""
    if getattr(c, "_faces", None) is not None:
        return np.asarray(c._faces).reshape(-1, 3)
    return np.asarray(c._vec[:3]).T


def t_render(tmp):
    U = state(1)
    run = dict(vs.RUNS_LATE[1], N=7, t=0.123, t0=0.0, dt=1.0e-4, M=0.25, acfl=0.0123456, cfl_label="acoustic CFL")
    for field in ("wz", "T"):
        mids, faces = vs.views(U, field)
        lim = vs.scale_of(list(mids) + list(faces), field)
        fig = capture(lambda: vs.render_slices(run, *mids, os.path.join(tmp, "r_%s.png" % field), faces=faces,
                                               field=field, lim=lim))
        ims = [im for ax in fig.axes for im in ax.get_images()]
        check(len(ims) == 3 and all(im.get_interpolation() == "gaussian" for im in ims),
              "%s: 3 slice images, all interpolation 'gaussian' (%s)" % (field, [im.get_interpolation() for im in ims]))
        ax3 = [ax for ax in fig.axes if ax.name == "3d"][0]
        polys = [c for c in ax3.collections if type(c).__name__ == "Poly3DCollection"]
        seen, interior = set(), 0
        for c in polys:
            V = verts3d(c)
            const = [a for a in range(3) if np.ptp(V[:, a]) < 1e-12]
            if not const or not np.isclose(V[0, const[0]], 0.0) and not np.isclose(V[0, const[0]], 1.0):
                interior += 1
            else:
                seen.add((const[0], round(float(V[0, const[0]]))))
        check(interior == 0 and seen == {(0, 1), (1, 0), (2, 1)},
              "%s: box panel = the three faces x=1, y=0, z=1 only (faces %s, interior planes %d)" % (field, sorted(seen),
                                                                                                   interior))
        norm = colors.Normalize(*lim)
        cmap = plt.get_cmap("seismic")
        fc = np.concatenate([c.get_facecolor() for c in polys])
        want = np.concatenate([cmap(norm(f)).reshape(-1, 4) for f in faces])
        check(fc.shape == want.shape and np.allclose(np.sort(fc, axis=0), np.sort(want, axis=0)),
              "%s: face colours = cmap(norm(boundary cells))" % field)
        txt = [t.get_text() for t in fig.texts if "CFL" in t.get_text()][0]
        check(txt.startswith("acoustic CFL") and "0.0123" in txt and "max" not in txt,
              "%s: CFL box prints the frame's label and value (%s)" % (field, txt))
        title3 = ax3.get_title()
        check(title3 == "", "%s: no 'planes ... in the box' title on the box panel (%r)" % (field, title3))


def t_formula():
    U = state(2, amp=0.5)
    rho = U[0]
    best = 0.0
    for i in range(0, vs.N_GRID, 7):
        for j in range(vs.N_GRID):
            for k in range(vs.N_GRID):
                r = rho[i, j, k]
                vel = U[1:4, i, j, k] / r
                p = (vs.GAMMA - 1) * (U[4, i, j, k] - 0.5 * r * vel @ vel)
                best = max(best, np.sqrt(vs.GAMMA * p / r) + np.linalg.norm(vel))
    full = vs.wave_speed_max(U)
    check(full >= best - 1e-14 and abs(full - best) / best < 2e-2, "wave_speed_max vs a cell loop (%.6g vs %.6g)" %
          (full, best))
    check(abs(vs.acoustic_cfl(U, 2e-4) - full * 2e-4 * 64) < 1e-15, "acoustic_cfl = max(|u|+c) dt / dx")
    T = vs.temperature(U)
    pT = (vs.GAMMA - 1) * (U[4] - 0.5 * (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) / U[0])
    check(np.allclose(T, pT / (U[0] * vs.R_GAS)), "temperature = (gamma-1)(E-ke)/(rho R)")


def t_samples(tmp):
    import vortsamples as S
    lrf, pre, out = (os.path.join(tmp, d) for d in ("lrf", "pre", "out"))
    case = "Q1a_64"                                  # a heater: both fields
    base = vs.RUNS_LATE[3]
    # pre-run: 4 frames every 2 steps, dt_pre, the last state AT t0 excluded by the driver
    pd = os.path.join(pre, case)
    os.makedirs(os.path.join(pd, "frames"))
    dtp, t0 = base["dt"], 8 * base["dt"] + 0.5 * base["dt"]
    fx, rows = [], []
    for i, s in enumerate((0, 2, 4, 6, 8, 9)):
        U = state(10 + i, amp=0.1 + 0.1 * i)
        np.save(os.path.join(pd, "frames", "u_%07d.npy" % s), U)
        fx.append(dict(step=s, dt=dtp))
        rows.append(dict(step=s, t=s * dtp, acfl_wave=vs.wave_speed_max(U) * dtp * 64))
    json.dump(dict(dt=dtp, frame_every=2, frame_extras=fx), open(os.path.join(pd, "meta.json"), "w"))
    json.dump(dict(nsteps=9), open(os.path.join(pd, "DONE.json"), "w"))
    with open(os.path.join(pd, "scalars.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    # long run: 3 frames every 4 steps at dt_long
    ld = os.path.join(lrf, case)
    os.makedirs(os.path.join(ld, "frames"))
    dtl = base["dt"] * 1.5
    rows = []
    for i, s in enumerate((0, 4, 8)):
        U = state(30 + i, amp=0.3 + 0.2 * i)
        np.save(os.path.join(ld, "frames", "u_%07d.npy" % s), U)
        rows.append(dict(step=s, t=t0 + s * dtl, acfl_wave=vs.wave_speed_max(U) * dtl * 64))
    json.dump(dict(t0=t0, dt=dtl, frame_every=4, gas=dict(gamma=vs.GAMMA, R=vs.R_GAS)),
              open(os.path.join(ld, "meta.json"), "w"))
    with open(os.path.join(ld, "scalars.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    argv = sys.argv
    sys.argv = ["vortsamples.py", lrf, pre, out, "--workers", "2", "--cases", case, "--no-clip"]
    try:
        rc = S.main()
    finally:
        sys.argv = argv
    sm = json.load(open(os.path.join(out, "summary_samples.json")))[case]
    check(rc == 0 and sm["frames"] == 8 and sm["frames_pre"] == 5, "samples: 5 pre + 3 long frames (%s)" % sm["frames"])
    check(sm["cfl_vs_stored_n"] == 8 and sm["cfl_vs_stored_max_rel_diff"] < 1e-12,
          "per-frame CFL from each state = stored acfl_wave (max rel diff %.3g)" % sm["cfl_vs_stored_max_rel_diff"])
    check(sm["cfl_max"] > 1.5 * sm["cfl_min"], "per-frame CFL varies over the movie (%.4g .. %.4g)" % (sm["cfl_min"],
                                                                                                    sm["cfl_max"]))
    check(set(sm["fields"]) == {"vorticity", "temperature"}, "heater: vorticity and temperature stills")
    for tag, ent in sm["fields"].items():
        check([s["tag"] for s in ent["stills"]] == ["t0", "window_start", "middle", "end"],
              "%s: stills t0 / window start / middle / end" % tag)
        Uf = [np.load(os.path.join(pd, "frames", "u_%07d.npy" % k)) for k in (0, 2, 4, 6, 8)] +              [np.load(os.path.join(ld, "frames", "u_%07d.npy" % k)) for k in (0, 4, 8)]
        own = [vs.wave_speed_max(Uf[s["frame"]]) * (dtp if s["frame"] < 5 else dtl) * 64 for s in ent["stills"]]
        acfls = [s["acfl"] for s in ent["stills"]]
        check(np.allclose(acfls, own, rtol=1e-13, atol=0) and len(set(round(a, 12) for a in acfls)) >= 3,
              "%s: each still carries its own frame's CFL (from its state and dt) %s" % (tag, acfls))
        for s in ent["stills"]:
            check(os.path.exists(os.path.join(out, "Weak-heater", s["file"])), "%s: %s written" % (tag, s["file"]))
    # independent recomputation of the scale rule
    frames = sorted(os.listdir(os.path.join(pd, "frames")))[:-1]   # the last pre state is AT t0: not a movie frame
    Us = [np.load(os.path.join(pd, "frames", f)) for f in frames] + \
         [np.load(os.path.join(ld, "frames", f)) for f in sorted(os.listdir(os.path.join(ld, "frames")))]
    wz = max(max(np.abs(a).max() for a in m + fc) for m, fc in (vs.views(U, "wz") for U in Us))
    T = [a for U in Us for m, fc in [vs.views(U, "T")] for a in m + fc]
    check(np.allclose(sm["fields"]["vorticity"]["lim"], [-wz, wz]) and
          np.allclose(sm["fields"]["temperature"]["lim"], [min(a.min() for a in T), max(a.max() for a in T)]),
          "colour ranges = the all-frames rule (vorticity symmetric max|wz|, T [min, max]; mid-planes + faces)")


def t_cfl_modes(tmp):
    """the three CFL modes on the high-q Taylor-Green numbers: smax 1.4205 (t = 0), run dt = h/4, N 50 rung dt = 40 h"""
    h = vs.RUNS_LATE[1]["h"]
    base = dict(vs.RUNS_LATE[1], N=0, t=0.0, t0=0.0, dt=h / 4, M=0.25, smax=1.4205190244142716, ref_dt=2000 * h / 50,
                ref_name="N=50")
    a_run, a_ref = 1.4205190244142716 * h / 4 * 64, 1.4205190244142716 * 40 * h * 64
    t, v = vs.cfl_line(dict(base, cfl_mode="run"))
    check(v == a_run and "0.00927" in t and "ref" not in t, "mode run: %s" % t)
    t, v = vs.cfl_line(dict(base, cfl_mode="ref"))
    check(np.isclose(v, a_ref, rtol=1e-13, atol=0) and "1.48" in t and "N=50" in t and "1.632" in t, "mode ref: %s" % t)
    t, v = vs.cfl_line(dict(base, cfl_mode="both"))
    check(np.isclose(v, a_ref, rtol=1e-13, atol=0) and "0.00927" in t and "1.48" in t, "mode both: %s" % t)
    t, v = vs.cfl_line(dict(base, acfl=0.5))
    check(t.startswith("max acoustic CFL") and v == 0.5, "no mode: the old label and number")
    U = state(3)
    mids, faces = vs.views(U, "wz")
    fig = capture(lambda: vs.render_slices(dict(base, cfl_mode="both"), *mids, os.path.join(tmp, "m.png"),
                                           faces=faces))
    txt = [x.get_text() for x in fig.texts if "CFL" in x.get_text()][0]
    check("0.00927" in txt and "1.48" in txt, "rendered canvas carries both numbers")


if __name__ == "__main__":
    tmp = tempfile.mkdtemp(prefix="rspec_")
    try:
        t_cfl_modes(tmp)
        t_formula()
        t_render(tmp)
        t_samples(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("== %s (%d failures)" % ("ALL OK" if not FAILS else "FAILED", len(FAILS)))
    sys.exit(1 if FAILS else 0)
