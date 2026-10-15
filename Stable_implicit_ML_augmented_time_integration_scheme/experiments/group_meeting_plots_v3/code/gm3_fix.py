"""Two video fixes for group_meeting_plots_v3 (new outputs, the v3 originals are untouched).

    python gm3_fix.py tg   -> taylor_green/taylor_green_Q_vorticity_pct.mp4
    python gm3_fix.py kh   -> kelvin_helmholtz/kelvin_helmholtz_slices_tracking.mp4
    python gm3_fix.py selftest   (synthetic data, no run needed)

tg: same Q = Q0 surface as v3, coloured by |omega|; the colour limit is the 2nd..98th percentile of |omega| over the
    surface vertices of ALL frames pooled (pass 1 over every frame first), then held fixed for the whole video.
kh: the XZ panel follows the lower shear layer. y*(n) = argmax over y in (0.05, 0.5) of the plane-averaged
    <|du/dy|>_xz (parabolic sub-grid refinement); the series is median-3 filtered then Gaussian-smoothed (sigma 1.5
    outputs) so the slice does not jitter; the slice is linearly interpolated between the two neighbouring planes.
    The tracked y(t) goes into the caption file, not onto the canvas. XY and YZ panels, colour limit and frame
    timing are the v3 ones (read from data/kh_record.json).
Frame timing and the KH limit are READ from the v3 records; nothing in them is rewritten.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
GM = os.path.dirname(HERE)
PCT = (2.0, 98.0)


def pooled_limits(arrays, pct=PCT):
    """one (lo, hi) over all frames: percentiles of the pooled values"""
    v = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrays if len(a)])
    lo, hi = np.percentile(v, pct)
    return float(lo), float(hi)


def layer_y(profile, y, lo=0.05, hi=0.5):
    """position of the max of profile(y) inside (lo, hi), parabolic refinement (periodic spacing dy)"""
    m = np.where((y > lo) & (y < hi))[0]
    k = m[np.argmax(profile[m])]
    if 0 < k < len(y) - 1:
        a, b, c = profile[k - 1], profile[k], profile[k + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den != 0 else 0.0
        off = float(np.clip(off, -1, 1))
    else:
        off = 0.0
    return float(y[k] + off * (y[1] - y[0]))


def smooth_series(v, sigma=1.5):
    v = np.asarray(v, dtype=float)
    p = np.pad(v, 1, mode="edge")
    med = np.array([np.median(p[i:i + 3]) for i in range(len(v))])
    r = int(np.ceil(4 * sigma))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    w /= w.sum()
    q = np.pad(med, r, mode="edge")
    return np.convolve(q, w, mode="valid")


def interp_slice_y(f, y, ys):
    """XZ slice (rows z, cols x) of f[x, y, z] at continuous y = ys, linear between the two planes"""
    dy = y[1] - y[0]
    s = (ys - y[0]) / dy
    j = int(np.clip(np.floor(s), 0, len(y) - 2))
    a = float(np.clip(s - j, 0.0, 1.0))
    return np.ascontiguousarray(((1 - a) * f[:, j, :] + a * f[:, j + 1, :]).T)


def run_tg(run_dir, out):
    from gmv3 import style as st, tg
    from gmv3.data import Case, fields
    C = Case(run_dir, out)
    rec = json.load(open(os.path.join(C.datadir, "tg_record.json")))
    durs = rec["durations_s"]
    outs = list(range(len(C.outputs)))
    assert len(durs) == len(outs), (len(durs), len(outs))
    T = C.times[outs]
    Q0 = None
    Ws = []
    for n, i in enumerate(outs):
        F = C.F0 if i == 0 else C.load(i)
        if Q0 is None:
            Q0 = 0.1 * float(fields.q_criterion(F).max())
            assert abs(Q0 - rec["Q0"]) < 1e-6 * max(abs(Q0), 1), (Q0, rec["Q0"])
        S = tg.surfaces(C, F, Q0, 1.0, need=("s0",))
        s = S["s0"]
        Ws.append(np.asarray(s.point_data["W"]) if s.n_points else np.zeros(0))
        print("tgfix pass1 %d/%d t=%.3f verts %d" % (n + 1, len(outs), T[n], len(Ws[-1])), flush=True)
    lo, hi = pooled_limits(Ws)
    per = [[float(x) for x in np.percentile(w, PCT)] if len(w) else None for w in Ws]
    print("tgfix limit %.4f .. %.4f (v3: %.4f .. %.4f)" % (lo, hi, *rec["limits"]["W"]), flush=True)
    cmW, nW = st.CMAP["wmag"], st.norm_of("wmag", lo, hi)
    enc = ["Surface shape: Q = Q₀ = %.3g" % Q0, "   (Q₀ fixed in time: 10% of the initial maximum of Q)",
           "Surface colour: vorticity magnitude"]
    d = os.path.join(out, "frames_taylor_green_Q_vorticity_pct")
    fr = []
    for n, i in enumerate(outs):
        F = C.F0 if i == 0 else C.load(i)
        S = tg.surfaces(C, F, Q0, 1.0, need=("s0",))
        img = tg.render_surface(C, S["s0"], "W", cmW, (lo, hi))
        fig = tg.compose_surface(T[n], img, cmW, nW, enc, st.CBLABEL["wmag"], portrait=False,
                                 title="Vortex structures, coloured by vorticity")
        fr.append(st.save(fig, os.path.join(d, "frame_%04d.png" % n)))
        print("tgfix pass2 %d/%d" % (n + 1, len(outs)), flush=True)
    mp4 = os.path.join(out, "taylor_green_Q_vorticity_pct.mp4")
    st.assemble(fr, durs, mp4, os.path.join(C.datadir, "taylor_green_Q_vorticity_pct_concat.txt"))
    info = dict(limit=[lo, hi], rule="pooled 2nd..98th percentile of |omega| over the Q=Q0 surface vertices of all %d frames, "
                "fixed for the video" % len(outs), v3_limit=rec["limits"]["W"], per_frame_p2_p98=per, times=T.tolist(),
                Q0=Q0, mp4=mp4)
    json.dump(info, open(os.path.join(C.datadir, "taylor_green_Q_vorticity_pct.json"), "w"), indent=1)
    with open(os.path.join(out, "taylor_green_Q_vorticity_pct_caption.txt"), "w", encoding="utf-8") as fh:
        fh.write("Taylor–Green vortex, Q = Q0 = %.4g surface (10%% of the initial maximum of Q), coloured by vorticity "
                 "magnitude.\nColour limit %.3f .. %.3f (nondimensional): the 2nd..98th percentile of |omega| over the "
                 "surface vertices of all frames, fixed for the whole video (the first version used the full range "
                 "%.3f .. %.3f). Values outside the limits are clipped to the end colours.\n"
                 % (Q0, lo, hi, *rec["limits"]["W"]))
    return mp4


def run_kh(run_dir, out):
    from gmv3 import style as st, panels, cube
    from gmv3.data import Case, plane_slice, omega_z, fields
    C = Case(run_dir, out)
    rec = json.load(open(os.path.join(C.datadir, "kh_record.json")))
    durs, lim = rec["durations_s"], rec["limits"]["wz"]
    outs = list(range(len(C.outputs)))
    assert len(durs) == len(outs), (len(durs), len(outs))
    T = C.times[outs]
    jxy, cxy = C.index_of(2, 0.5)
    jyz, cyz = C.index_of(0, 0.5)
    y = np.asarray(C.y, dtype=float)
    raw, prof_max = [], []
    wz_keep = []
    for n, i in enumerate(outs):
        F = C.F0 if i == 0 else C.load(i)
        dudy = fields.d4(F["u"], 1, F["dx"])
        prof = np.abs(dudy).mean(axis=(0, 2))
        raw.append(layer_y(prof, y)); prof_max.append(float(prof.max()))
        wz_keep.append(omega_z(F).astype(np.float32))
        print("khfix pass1 %d/%d t=%.3f y*=%.4f" % (n + 1, len(outs), T[n], raw[-1]), flush=True)
    ys = smooth_series(raw)
    print("khfix y*(0) raw %.4f smoothed %.4f (v3 fixed 0.246)" % (raw[0], ys[0]), flush=True)
    d = os.path.join(out, "frames_kelvin_helmholtz_slices_tracking")
    fr = []

    def title_fix(ax, k):
        if k == 1:
            ax.set_title("XZ slice · follows the shear layer", fontsize=12, color=cube.PLANE_COLORS[1], loc="left",
                         fontweight="bold")
    for n in range(len(outs)):
        wz = wz_keep[n]
        sl = np.stack([plane_slice(wz, "XY", jxy), interp_slice_y(wz, y, ys[n]), plane_slice(wz, "YZ", jyz)])
        planes = [("XY", cxy, ""), ("XZ", float(ys[n]), ""), ("YZ", cyz, "")]
        fig = panels.compose(C, "Kelvin–Helmholtz shear layers", "wz", T[n], sl, lim, planes, extra=title_fix)
        fr.append(st.save(fig, os.path.join(d, "frame_%04d.png" % n)))
        print("khfix pass2 %d/%d" % (n + 1, len(outs)), flush=True)
    mp4 = os.path.join(out, "kelvin_helmholtz_slices_tracking.mp4")
    st.assemble(fr, durs, mp4, os.path.join(C.datadir, "kelvin_helmholtz_slices_tracking_concat.txt"))
    info = dict(times=T.tolist(), y_raw=raw, y_tracked=[float(v) for v in ys], rule=(
        "y* = argmax over y in (0.05, 0.5) of <|du/dy|>_xz (parabolic refinement), median-3 then Gaussian sigma 1.5 outputs; "
        "XZ slice linearly interpolated between planes"), wz_limit=lim, mp4=mp4)
    json.dump(info, open(os.path.join(C.datadir, "kelvin_helmholtz_slices_tracking.json"), "w"), indent=1)
    with open(os.path.join(out, "kelvin_helmholtz_slices_tracking_caption.txt"), "w", encoding="utf-8") as fh:
        fh.write("Kelvin–Helmholtz shear layers, vorticity omega_z on three flat slices. The XZ slice follows the lower "
                 "shear layer: at each output the height y/L of the maximum of the plane-averaged |du/dy| (smoothed in time).\n"
                 "Tracked y/L(t):\n")
        for t, v in zip(T, ys):
            fh.write("  t = %.3f   y/L = %.4f\n" % (t, v))
        fh.write("XY slice z/L = %.3f, YZ slice x/L = %.3f (fixed). Colour limit +-%.3f as in the first version.\n"
                 % (cxy, cyz, lim[1]))
    return mp4


def selftest():
    rng = np.random.default_rng(0)
    N = 64
    y = (np.arange(N) + 0.5) / N
    # layer drifting 0.25 -> 0.36 with spikes (jitter test)
    true = np.linspace(0.25, 0.36, 21)
    raw = []
    for t in true:
        prof = np.exp(-0.5 * ((y - t) / 0.03) ** 2) + 0.4 * np.exp(-0.5 * ((y - 0.75) / 0.03) ** 2) + 0.01 * rng.standard_normal(N)
        raw.append(layer_y(prof, y))
    raw = np.array(raw); raw[7] += 0.05
    sm = smooth_series(raw)
    print("raw err max %.4f, smoothed err max %.4f" % (np.abs(raw - true).max(), np.abs(sm - true).max()))
    assert np.abs(raw - true)[np.arange(21) != 7].max() < 0.005
    assert np.abs(sm - true).max() < 0.025
    f = rng.standard_normal((N, N, N))
    s = interp_slice_y(f, y, y[10] + 0.25 * (y[1] - y[0]))
    assert s.shape == (N, N) and np.allclose(s, (0.75 * f[:, 10, :] + 0.25 * f[:, 11, :]).T)
    lo, hi = pooled_limits([rng.random(1000) * 54, np.zeros(0), rng.random(500) * 10])
    assert 0 < lo < hi < 54, (lo, hi)
    print("selftest ok", lo, hi)


def main():
    case = sys.argv[1]
    if case == "selftest":
        return selftest()
    from gmv3 import data
    run_dir = os.path.join(data.HOME, data.RUNS[case])
    out = os.path.join(GM, data.OUTNAME[case])
    t0 = time.time()
    rc = 0
    try:
        mp4 = {"tg": run_tg, "kh": run_kh}[case](run_dir, out)
        print("wrote", mp4, "wall %.0fs" % (time.time() - t0), flush=True)
    except Exception:
        rc = 1
        print(traceback.format_exc(), flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
