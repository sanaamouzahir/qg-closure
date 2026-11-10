"""Vorticity movies from t = 0: the frames of the pre-window RK3 run (vortpre.py, t = 0 -> window start t0) followed by
every saved frame of the long SSP-RK3 run (run_lrf, t0 -> T_end), in the approved layout of vorticity_movies.py.

    python vortfull_movies.py RUN_LRF PRE_ROOT OUT_ROOT [--workers N] [--cases KHr_64,TGVL_64,Q1a_64]

Same as vorticity_movies.py: layout (vorticity_samples.render_slices), colour rule (FIXED per movie, symmetric,
vmax = max |omega_z| over the three mid-plane slices of ALL frames of the movie), ffmpeg command, fps (21; 31.5 for the
heater).  No frame subsampling.  Frames in order: the pre-run states at steps 0, K, 2K, ... (< t0; its last state, AT t0,
is used only for the continuity record), then the long run's states from its window start.  Canvas numbers per segment
(each segment is its own run): pre-run frames show t0 = 0, N = steps from t = 0, max acoustic CFL over the pre-run's
scalar rows; long-run frames are exactly the existing movie's (window start t0, N from t0, the long run's max CFL).
Stills (4): t = 0, the window start, the frame nearest the time mid-point, the end.
Resume: a case with markers/<case>.done is skipped; frame PNGs already drawn at the same vmax are kept.
OUT_ROOT gets frames/<Name>/frame_#####.png and final/<Name>/{<Name>..._from_t0_RK3.mp4, stills/*.png},
final/summary_<case>.json, markers/.  The existing movies are never touched (different OUT_ROOT and file names).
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
import vorticity_movies as vm  # noqa: E402

CASES = ("KHr_64", "TGVL_64", "Q1a_64")


def pre_frames(pdir):
    """[(step, t)] of the pre-run frames strictly before its end (the last state, step nsteps, is AT t0: excluded)"""
    meta = json.load(open(os.path.join(pdir, "meta.json")))
    done = json.load(open(os.path.join(pdir, "DONE.json")))
    nsteps, dt = int(done["nsteps"]), float(meta["dt"])
    steps = sorted(int(f[2:-4]) for f in os.listdir(os.path.join(pdir, "frames")) if f.startswith("u_") and f.endswith(".npy"))
    assert steps[0] == 0 and steps[-1] == nsteps, (steps[:2], steps[-1], nsteps)
    fe = int(meta["frame_every"])
    want = list(range(0, nsteps, fe))
    assert steps[:-1] == want, ("pre-run frames are not every %d steps" % fe, len(steps), len(want))
    rows = {}
    with open(os.path.join(pdir, "scalars.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            rows[int(d["step"])] = d
    out = []
    for s in want:
        t = s * dt
        if s in rows:
            assert abs(rows[s]["t"] - t) <= 1e-12 * max(1.0, t), (s, rows[s]["t"], t)
        out.append((s, t))
    acfl = max(float(r["acfl_wave"]) for r in rows.values())
    return out, meta, done, acfl


def _render(args):
    run, sl, out, vmax = args
    vs.render_slices(run, sl[0], sl[1], sl[2], out, vmax=vmax)
    return out


def main():
    root, proot, oroot = sys.argv[1], sys.argv[2], sys.argv[3]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
    only = sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv else list(CASES)
    ff = shutil.which("ffmpeg")
    assert ff, "ffmpeg not on PATH"
    rc = 0
    with mp.Pool(workers) as pool:
        for case in only:
            ri, fps = vm.CASES[case]
            base = vs.RUNS_LATE[ri]
            name = base["name"].replace(" ", "-")
            fdir = os.path.join(oroot, "frames", name)
            cfin = os.path.join(oroot, "final", name)
            sdir = os.path.join(cfin, "stills")
            mk = os.path.join(oroot, "markers")
            os.makedirs(mk, exist_ok=True)
            if os.path.exists(os.path.join(mk, "%s.done" % case)):
                print("== %s: render marker present, skipped" % name, flush=True)
                continue
            pdir = os.path.join(proot, case)
            if not os.path.exists(os.path.join(pdir, "DONE.json")):
                print("== %s: the pre-window run has no DONE.json: NOT rendered" % name, flush=True)
                rc = 1
                continue
            pre, pmeta, pdone, pre_acfl = pre_frames(pdir)
            cdir = os.path.join(root, case)
            meta = json.load(open(os.path.join(cdir, "meta.json")))
            assert abs(meta["dt"] - base["dt"]) < 1e-15 * max(1, base["dt"]) + 1e-20 and abs(meta["t0"] - base["t0"]) < 1e-12
            assert float(pmeta["dt"]) == float(meta["dt"]) and abs(float(pdone["t_end"]) - meta["t0"]) < 1e-12
            steps, n_saved = vm.frame_list(cdir, 10 ** 9)                       # every saved frame
            ts = vm.times(cdir, meta, steps)
            assert steps[0] == 0 and steps[-1] == base["N"] and abs(ts[-1] - base["t"]) < 1e-9
            assert pre[-1][1] < ts[0], (pre[-1], ts[0])
            for d in (fdir, sdir):
                os.makedirs(d, exist_ok=True)
            paths = ([(os.path.join(pdir, "frames", "u_%07d.npy" % s),) for s, _ in pre]
                     + [(os.path.join(cdir, "frames", "u_%07d.npy" % s),) for s in steps])
            runs = ([dict(base, N=s, t=t, t0=0.0, acfl=pre_acfl) for s, t in pre]
                    + [dict(base, N=s, t=t) for s, t in zip(steps, ts)])
            tt = [r["t"] for r in runs]
            assert all(b > a for a, b in zip(tt, tt[1:])), "frame times not increasing"
            sl = pool.map(vm._slices, paths, chunksize=4)
            fmax = np.array([max(np.abs(a).max() for a in x) for x in sl])
            vmax = float(fmax.max())
            vfile = os.path.join(mk, "%s.vmax.json" % case)
            same = os.path.exists(vfile) and json.load(open(vfile)).get("vmax") == vmax and \
                json.load(open(vfile)).get("n") == len(runs)
            if not same:
                for f in os.listdir(fdir):
                    if f.endswith(".png"):
                        os.remove(os.path.join(fdir, f))
                with open(vfile, "w") as fh:
                    json.dump(dict(vmax=vmax, n=len(runs)), fh)
            jobs = [(r, x, os.path.join(fdir, "frame_%05d.png" % i), vmax) for i, (r, x) in enumerate(zip(runs, sl))]
            todo = [j for j in jobs if not os.path.exists(j[2])]
            pool.map(_render, todo, chunksize=2)
            mp4 = os.path.join(cfin, "%s_vorticity_slices_and_box_movie_from_t0_RK3.mp4" % name)
            cmd = [ff, "-y", "-loglevel", "error", "-framerate", "%g" % fps, "-i", os.path.join(fdir, "frame_%05d.png"),
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", "-r", "%g" % fps,
                   "-movflags", "+faststart", mp4]
            subprocess.run(cmd, check=True)
            npre = len(pre)
            t_mid = 0.5 * (tt[0] + tt[-1])
            k_mid = int(np.argmin(np.abs(np.array(tt) - t_mid)))
            stills = []
            for k, tag in ((0, "t0"), (npre, "window_start"), (k_mid, "middle"), (len(tt) - 1, "end")):
                sp = os.path.join(sdir, "%s_vorticity_slices_and_box_from_t0_%s_t%s_RK3.png" % (name, tag, "%.4g" % tt[k]))
                shutil.copyfile(jobs[k][2], sp)
                stills.append(dict(tag=tag, frame=k, segment="pre" if k < npre else "long", step=runs[k]["N"],
                                   t=tt[k], file=os.path.basename(sp)))
            summ = dict(case=case, name=name, frames=len(runs), frames_pre=npre, frames_long=len(steps), fps=fps,
                        duration_s=len(runs) / fps, pre_frame_dt=float(pmeta["frame_dt"]), long_frame_dt=meta["frame_dt"],
                        pre_max_acfl_wave=pre_acfl, long_max_acfl_on_canvas=base["acfl"], vmax=vmax,
                        vmax_rule="max |omega_z| over 3 mid-plane slices, all frames (pre + long)",
                        per_frame_max_quantiles={q: float(np.quantile(fmax, q)) for q in (0.0, 0.5, 0.9, 0.99, 1.0)},
                        argmax_frame=int(fmax.argmax()), argmax_t=tt[int(fmax.argmax())],
                        t_last_pre_frame=pre[-1][1], t_window_start=ts[0], stills=stills, mp4=os.path.basename(mp4),
                        continuity=json.load(open(os.path.join(pdir, "continuity.json")))["new_vs_stored"])
            os.makedirs(os.path.join(oroot, "final"), exist_ok=True)
            with open(os.path.join(oroot, "final", "summary_%s.json" % case), "w") as f:
                json.dump(summ, f, indent=1)
            with open(os.path.join(mk, "%s.done" % case), "w") as f:
                json.dump(dict(mp4=os.path.basename(mp4), frames=len(runs)), f)
            print(json.dumps({k: summ[k] for k in summ if k != "continuity"}), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
