"""vortfinal.py -- the final movies of the 7 cases (Sanaa's final spec, 10 Nov), CPU only, from saved states:
interpolation 'gaussian', NO CFL on the canvas, the plain 3-D box (three visible faces) beside the x/y/z mid-plane panels;
vorticity movies for every case, temperature movies for the four heat cases (both strong heaters, weak heater, hot bump).

    python -B vortfinal.py OUT --lrf RUN_LRF --pre PRE_ROOT --ark3 ARK3_OUT --shc-ref DIR --shc-start DIR --shc-stock F
           --shv-ref DIR --shv-start DIR --shv-stock F [--workers N] [--only SLUG,...]

Joins (10-11 Nov fix): Kelvin-Helmholtz = ARK3 from t = 0 to the end, one solver, no stored frames.  Continuity GATE at
every join between two segments of a movie (seam_gate.gate, factor 10): the earlier run's own state at the join time vs
the later segment's first frame, against the later segment's one-frame change; a refused join -> that movie is NOT
rendered, OUT/FAILED_<slug>_<part>.json, exit 3.  OUT/continuity/<slug>_<part>.json always.  ONE waiver, by Sanaa's
order (10 Nov): the weak heater keeps its existing join (pre-run -> the stored window, which started from the archived
run's state with a different flux); its gate is computed and recorded (refused, ratio ~250) but the movie is rendered,
and its caption states the jump at the join (GATE_WAIVED).  The window re-run (vwin.py) is not used (same order).

Movies (one folder per case, OUT/<Folder>/): per field <slug>_<field>[_<part>].mp4 + stills/ (start, window start when
there are two segments, middle, end) + caption.txt (solver, step and time span of every segment, frames, fps, colour
rule).  Colour range per movie and field over ALL its frames (mid-planes and box faces): vorticity symmetric max |omega_z|,
temperature [min T, max T].  Per frame: t, N (steps of that segment's run from its own start), dt (the step that frame's
run used), dt / h_RK3 and t0 of the segment, all read from the run records.  Done markers per movie (resume).
"""
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vorticity_samples as vs  # noqa: E402
import vortsamples as smp  # noqa: E402

RK3 = "SSP-RK3 (explicit)"
ARK3 = "ARK3 (linearly implicit heat)"
REF = "SSP-RK3, smooth-flux reference"
REF_WORDS = ("SSP-RK3 at h_RK3/4, the lean-jobs reference: smooth Rusanov flux (local wave speed sqrt(u^2+d^2)+c, d "
             "frozen) and smooth positivity (sigma 0.5), after a 48 h_RK3 warm-up under the same flux; NOT the long "
             "runs' HLLC flux")
H1_H, SHV_H = 1.1148977326439335e-05, 6.739527085098602e-07
WARM = 48
BOX_SLUGS = ("Kelvin-Helmholtz", "Taylor-Green_high-q", "Taylor-Green_low-q")   # the rest (heat cases): no 3-D box
# Sanaa's order (10 Nov): the weak heater keeps the existing joined output; gate recorded, not enforced; caption says why
GATE_WAIVED = {"Weak-heater": ("the window frames come from the stored long run, which started from the archived "
                               "JAX-Fluids run's state (WENO5-Z flux, not this pre-run's UPWIND5 linear-weight flux), so "
                               "there is a jump at the join")}


def seg_pre_long(case, lrf, pre, label_pre, label_long):
    """the pre-run frames (when the pre-run exists) then the window frames of lrf/<case>; the window's first frame
    carries the join: landing = the pre-run's own state AT the window start (its last file, step nsteps), t_landing"""
    base, fr = smp.frames_of(case, lrf, pre)
    pd = os.path.join(pre, case, "DONE.json")
    land = None
    if os.path.exists(pd):
        d = json.load(open(pd))
        land = (os.path.join(pre, case, "frames", "u_%07d.npy" % int(d["nsteps"])), float(d["t_end"]))
    out = []
    for p, o in fr:
        f = dict(path=p, t=o["t"], N=o["N"], dt=o["dt"], M=o["M"], t0=o["t0"], h=base["h"], method=RK3,
                 seg=label_pre if o["seg"] == "pre" else label_long)
        if out and f["seg"] != out[-1]["seg"] and land:
            f["landing"], f["t_landing"] = land
        out.append(f)
    return base, out


def joins(fr):
    """[k]: the frame indices where a new segment starts"""
    return [k for k in range(1, len(fr)) if fr[k]["seg"] != fr[k - 1]["seg"]]


def gate_movie(fr):
    """the continuity gate of every join of one movie -> (ok, [records])"""
    import seam_gate as SG
    recs, ok = [], True
    for k in joins(fr):
        if "landing" not in fr[k] or k + 1 >= len(fr):
            recs.append(dict(ok=False, at_frame=k, t=fr[k]["t"], reason="join without the earlier run's own state at "
                             "the join time (or no next frame): cannot be checked -> refused"))
            ok = False
            continue
        g_ok, rec = SG.gate(np.load(fr[k]["landing"]), np.load(fr[k]["path"]), np.load(fr[k + 1]["path"]),
                            t_landing=fr[k]["t_landing"], t_first=fr[k]["t"])
        rec.update(at_frame=k, t=fr[k]["t"], landing=fr[k]["landing"], first=fr[k]["path"], next=fr[k + 1]["path"],
                   seg_before=fr[k - 1]["seg"], seg_after=fr[k]["seg"])
        recs.append(rec)
        ok = ok and g_ok
    return ok, recs


def seg_ark3(case, ark3, h_case, label):
    rows = [json.loads(x) for x in open(os.path.join(ark3, case, "records.jsonl"))]
    done = json.load(open(os.path.join(ark3, case, "DONE.json")))
    assert done["targets"] == len(rows), (case, done["targets"], len(rows))
    out = []
    for k, r in enumerate(rows):
        if not r["movie"]:
            continue
        dt = r["dt"] if r["dt"] else rows[k + 1]["dt"]          # t = 0: the step the run takes from it
        out.append(dict(path=os.path.join(ark3, case, "frames", "u_%05d.npy" % r["i"]), t=r["t"], N=r["steps_total"],
                        dt=dt, M=dt / h_case, t0=0.0, h=h_case, method=ARK3, seg=label))
    return out


def seg_ref(stock, start, refdir, h, label):
    """the lean-jobs reference states: u(0) (t = 0), the warm-up end (t = 48 h, reference c = 0), then c = 100, 200, ...
    (t = 48 h + c h); N = RK3 steps of h/4 from t = 0"""
    out = [dict(path=stock, t=0.0, N=0, dt=h / 4, M=0.25, t0=0.0, h=h, method=REF, seg=label),
           dict(path=os.path.join(start, "h4_000000.npy"), t=WARM * h, N=4 * WARM, dt=h / 4, M=0.25, t0=0.0, h=h,
                method=REF, seg=label)]
    cs = sorted(int(f[3:9]) for f in os.listdir(refdir) if f.startswith("h4_") and f.endswith(".npy"))
    for c in cs:
        if c == 0:
            continue
        out.append(dict(path=os.path.join(refdir, "h4_%06d.npy" % c), t=WARM * h + c * h, N=4 * (WARM + c), dt=h / 4,
                        M=0.25, t0=0.0, h=h, method=REF, seg=label))
    return out


def movies(a):
    """[(folder, slug, part, base-run, name, frames, fields, fps)]"""
    R, L = vs.RUNS, vs.RUNS_LATE
    out = []
    # 1 Kelvin-Helmholtz: ARK3 from t = 0 to the end (16.94), one solver, no stored frames
    tg = os.path.join(a.ark3, "KHr_64", "meta.json")
    fr = (seg_ark3("KHr_64", a.ark3, json.load(open(tg))["h_rk3_case"], "ARK3 from t = 0")
          if os.path.exists(os.path.join(a.ark3, "KHr_64", "DONE.json")) else [])
    out.append(("Kelvin-Helmholtz", "Kelvin-Helmholtz", "from_t0", L[0], "Kelvin-Helmholtz", fr, ["wz"],
                21.0))                                           # no ARK3 run -> not rendered (never stored frames)
    # 2 Taylor-Green high q: the existing RK3 runs (pre + long), re-rendered
    b, fr = seg_pre_long("TGVL_64", a.lrf, a.pre, "pre-window RK3 from t = 0", "long window (stored)")
    out.append(("Taylor-Green high q", "Taylor-Green_high-q", "from_t0", L[1], "Taylor-Green, high q", fr, ["wz"], 21.0))
    # 3 Taylor-Green low q: ARK3 0 -> 11.4 at the high-q movie's frame times
    tg = os.path.join(a.ark3, "TGC_64", "meta.json")
    if os.path.exists(os.path.join(a.ark3, "TGC_64", "DONE.json")):
        hc = json.load(open(tg))["h_rk3_case"]
        out.append(("Taylor-Green low q, with conduction", "Taylor-Green_low-q", "from_t0", R[2],
                    "Taylor-Green, low q (with conduction)", seg_ark3("TGC_64", a.ark3, hc, "ARK3 from t = 0"), ["wz"],
                    21.0))
    # 4 strong heater, constant density (H1 = SHC): reference 0 -> 0.0384 and the stored long window 1.1 -> 1.138
    nm = "Strong heater, constant density"
    fr = seg_ref(a.shc_stock, a.shc_start, a.shc_ref, H1_H, "smooth-flux reference")
    out.append((nm, "Strong-heater_constant-density", "t0_to_%.4g_reference" % fr[-1]["t"], L[2], nm, fr, ["wz", "T"],
                None))
    b, fr = seg_pre_long("H1_64", a.lrf, a.pre, "pre", "long window (stored)")
    out.append((nm, "Strong-heater_constant-density", "window_%.4g_to_%.4g_RK3" % (fr[0]["t"], fr[-1]["t"]), L[2], nm, fr,
                ["wz", "T"], 31.5))
    # 5 strong heater, variable density (SHV): reference 0 -> 0.0379
    nm = "Strong heater, variable density"
    fr = seg_ref(a.shv_stock, a.shv_start, a.shv_ref, SHV_H, "smooth-flux reference")
    out.append((nm, "Strong-heater_variable-density", "t0_to_%.4g_reference" % fr[-1]["t"], R[3], nm, fr, ["wz", "T"],
                31.5))
    # 6 weak heater: the existing RK3 runs (pre + stored long window), re-rendered; join gate waived (GATE_WAIVED)
    b, fr = seg_pre_long("Q1a_64", a.lrf, a.pre, "pre-window RK3 from t = 0", "long window (stored)")
    out.append(("Weak heater", "Weak-heater", "from_t0", L[3], "Weak heater", fr, ["wz", "T"], 31.5))
    # 7 hot bump: the stored long run (it starts at t = 0)
    b, fr = seg_pre_long("HOT_64", a.lrf, a.pre, "pre", "long run from t = 0 (stored)")
    out.append(("Hot bump", "Hot-bump", "from_t0", L[4], "Hot conduction bump", fr, ["wz", "T"], 21.0))
    return out


def run_dicts(base, name, slug, fr):
    """the canvas dict of every frame (the test renders these): no CFL (cfl_mode 'none'), the box only for BOX_SLUGS"""
    return [dict(base, name=name, N=f["N"], t=f["t"], t0=f["t0"], dt=f["dt"], M=f["M"], h=f["h"], method=f["method"],
                 cfl_mode="none", acfl=0.0, box=slug in BOX_SLUGS) for f in fr]


def _load(args):
    path, fields = args
    U = np.asarray(np.load(path), dtype=np.float64)
    assert U.shape == (5, vs.N_GRID, vs.N_GRID, vs.N_GRID) and np.isfinite(U).all(), path
    return {f: vs.views(U, f) for f in fields}


def _render(args):
    run, mids, faces, out, field, lim = args
    vs.render_slices(run, *mids, out, faces=faces, field=field, lim=lim)
    return out


def caption(name, part, fr, field, fps, lim, box=True, gates=(), waiver=None):
    segs = []
    for f in fr:
        if not segs or segs[-1]["seg"] != f["seg"]:
            segs.append(dict(seg=f["seg"], method=f["method"], t_first=f["t"], t_last=f["t"], n=0, dts=set(), h=f["h"]))
        s = segs[-1]
        s["t_last"], s["n"] = f["t"], s["n"] + 1
        s["dts"].add(round(float(f["dt"]), 15))
    lines = ["%s -- %s movie (%s). %d frames at %g fps (%.1f s). Colour scale fixed over all frames: %s." % (
        name, vs.FIELDS[field]["tag"], part.replace("_", " "), len(fr), fps, len(fr) / fps,
        "symmetric, max |omega_z| over the three mid-planes and the three box faces = %.4g" % lim[1]
        if field == "wz" else "[min T, max T] over the three mid-planes and the three box faces = [%.4g, %.4g]" % lim)]
    for s in segs:
        d = sorted(s["dts"])
        dtw = ("dt = %.4g" % d[0]) if len(d) == 1 else ("dt %.4g .. %.4g (the step of each frame's interval)" % (d[0],
                                                                                                                d[-1]))
        meth = (REF_WORDS + "; frames: u(0) at t = 0, the warm-up end at t = 48 h_RK3 = %.6g, then every 100 h_RK3 = "
                "%.4g" % (WARM * s["h"], 100 * s["h"])) if s["method"] == REF else s["method"]
        lines.append("- %s: t = %.6g -> %.6g, %d frames; %s; %s (= %.4g .. %.4g h_RK3, h_RK3 = %.4g)." % (
            s["seg"], s["t_first"], s["t_last"], s["n"], meth, dtw, d[0] / s["h"], d[-1] / s["h"], s["h"]))
    for g in gates:
        if waiver and not g["ok"]:
            lines.append("Segment join at t = %.6g: %s (largest field change across the join = %.3g times one frame's "
                         "change)." % (g["t"], waiver, g["max_ratio"]))
            continue
        lines.append("Segment join at t = %.6g: continuity gate passed; %s (largest field change across the join = %.3g "
                     "of one frame's change; limit %g)." % (
                         g["t"], "the window continues from the earlier run's own state" if g["bit_equal"] else
                         "the window starts from a stored state", g["max_ratio"], g["factor"]))
    lines.append("Panels: %s on the mid-planes x = 1/2, y = 1/2, z = 1/2 (imshow, gaussian interpolation)%s. No CFL "
                 "number on the canvas." % ("omega_z" if field == "wz" else "T", " and the plain 3-D box (its three "
                                            "visible faces x = 1, y = 0, z = 1, boundary cells)" if box else
                                            "; no 3-D box panel"))
    return "\n".join(lines)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("out")
    for k in ("lrf", "pre", "ark3", "shc_ref", "shc_start", "shc_stock", "shv_ref", "shv_start", "shv_stock"):
        p.add_argument("--" + k.replace("_", "-"), required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--only", default=None)
    a = p.parse_args()
    ff = shutil.which("ffmpeg")
    assert ff, "ffmpeg not on PATH"
    mk = os.path.join(a.out, "markers")
    os.makedirs(mk, exist_ok=True)
    only = a.only.split(",") if a.only else None
    summ = {}
    rc = 0
    with mp.Pool(a.workers) as pool:
        for folder, slug, part, base, name, fr, fields, fps in movies(a):
            if only and slug not in only:
                continue
            if not fr:
                print("== %s %s: NO FRAMES (run missing): not rendered" % (slug, part), flush=True)
                rc = 1
                continue
            tt = np.array([f["t"] for f in fr])
            assert np.all(np.diff(tt) > 0), (slug, part, "frame times not increasing")
            g_ok, gates = gate_movie(fr)
            os.makedirs(os.path.join(a.out, "continuity"), exist_ok=True)
            waiver = GATE_WAIVED.get(slug)
            with open(os.path.join(a.out, "continuity", "%s_%s.json" % (slug, part)), "w") as fh:
                json.dump(dict(slug=slug, part=part, ok=g_ok, joins=gates, waived_by_order=bool(waiver and not g_ok),
                               waiver=waiver), fh, indent=1)
            if not g_ok and waiver:
                print("== %s %s: continuity gate refused (%s) but WAIVED by order: rendered, caption states the jump" % (
                    slug, part, ", ".join("t %.6g ratio %s" % (g["t"], g.get("max_ratio")) for g in gates)), flush=True)
            elif not g_ok:
                with open(os.path.join(a.out, "FAILED_%s_%s.json" % (slug, part)), "w") as fh:
                    json.dump(dict(slug=slug, part=part, reason="continuity gate refused", joins=gates), fh, indent=1)
                print("== %s %s: CONTINUITY GATE REFUSED (%s): not rendered" % (
                    slug, part, ", ".join("t %.6g ratio %s" % (g["t"], g.get("max_ratio")) for g in gates)), flush=True)
                rc = 3
                continue
            fps = fps or max(1.0, min(21.0, len(fr) / 6.0))       # a short movie still lasts >= 6 s
            cdir = os.path.join(a.out, folder)
            sdir = os.path.join(cdir, "stills")
            os.makedirs(sdir, exist_ok=True)
            todo = [f for f in fields if not os.path.exists(os.path.join(mk, "%s_%s_%s.done" % (slug, part, f)))]
            if not todo:
                print("== %s %s: done markers present" % (slug, part), flush=True)
                continue
            res = pool.map(_load, [(f["path"], todo) for f in fr], chunksize=4)
            runs = run_dicts(base, name, slug, fr)
            segs = [f["seg"] for f in fr]
            k_ws = next((k for k in range(1, len(fr)) if segs[k] != segs[k - 1]), None)
            k_mid = int(np.argmin(np.abs(tt - 0.5 * (tt[0] + tt[-1]))))
            picks = [(0, "start")] + ([(k_ws, "window_start")] if k_ws else []) + [(k_mid, "middle"),
                                                                                   (len(fr) - 1, "end")]
            for f in todo:
                tag = vs.FIELDS[f]["tag"]
                lim = vs.scale_of([x for r in res for x in (r[f][0] + r[f][1])], f)
                fdir = os.path.join(a.out, "_frames", slug, part, tag)
                if os.path.isdir(fdir):
                    shutil.rmtree(fdir)
                os.makedirs(fdir)
                pool.map(_render, [(runs[k], res[k][f][0], res[k][f][1], os.path.join(fdir, "frame_%05d.png" % k), f,
                                    lim) for k in range(len(fr))], chunksize=2)
                mp4 = os.path.join(cdir, "%s_%s_%s.mp4" % (slug, tag, part))
                subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "%g" % fps, "-i",
                                os.path.join(fdir, "frame_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf",
                                "18", "-preset", "medium", "-r", "%g" % fps, "-movflags", "+faststart", mp4], check=True)
                st = []
                for k, lab in picks:
                    sp = os.path.join(sdir, "%s_%s_%s_%s_t%s.png" % (slug, tag, part, lab, "%.4g" % tt[k]))
                    shutil.copyfile(os.path.join(fdir, "frame_%05d.png" % k), sp)
                    st.append(dict(tag=lab, frame=k, t=float(tt[k]), file=os.path.basename(sp)))
                cap = caption(name, part, fr, f, fps, lim, box=slug in BOX_SLUGS, gates=gates, waiver=waiver)
                with open(os.path.join(cdir, "caption_%s_%s.txt" % (tag, part)), "w") as fh:
                    fh.write(cap + "\n")
                shutil.rmtree(fdir)
                summ["%s|%s|%s" % (slug, part, tag)] = dict(folder=folder, mp4=os.path.basename(mp4), frames=len(fr),
                                                           fps=fps, lim=lim, t_first=float(tt[0]), t_last=float(tt[-1]),
                                                           stills=st)
                with open(os.path.join(mk, "%s_%s_%s.done" % (slug, part, f)), "w") as fh:
                    json.dump(summ["%s|%s|%s" % (slug, part, tag)], fh)
                print("== %s %s %s: %d frames, %g fps, lim %s" % (slug, part, tag, len(fr), fps, lim), flush=True)
    shutil.rmtree(os.path.join(a.out, "_frames"), ignore_errors=True)
    with open(os.path.join(a.out, "summary_final.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
