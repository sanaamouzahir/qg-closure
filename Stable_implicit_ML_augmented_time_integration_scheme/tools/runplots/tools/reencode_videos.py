"""Re-encode every run's animation2d.mp4 / animation3d.mp4 from its EXISTING frames at C.VIDEO_FPS (no re-plotting),
then optionally refresh experiments/videos_group_meeting/ (existing <case>__<run> subfolders only).

Usage (inside a CPU Slurm job, never on the login node; see reencode_videos.slurm):
    python tools/runplots/tools/reencode_videos.py <experiments_dir> [--group-meeting] [--skip <run_dir> ...]

Encoding = runplots.frames.assemble (the same ffmpeg command make_plots uses: libx264, yuv420p, even-pad).
Only plots/animation/video/*.mp4 are overwritten; frames are untouched.
Verification with the same ffmpeg (ffprobe is absent from env_plots): full decode `-f null` -> last 'frame=' count,
and the container 'Duration:' line.  Exact checks: decoded frames == number of frame PNGs, and Duration (centiseconds)
== n_frames * 100 / VIDEO_FPS.  Any missing value or mismatch is a FAIL; exit code 1 if any FAIL.
Runs without plots/animation/frames2d are listed as SKIP (not yet plotted).
"""
import argparse, glob, hashlib, os, re, shutil, subprocess, sys
from runplots import conventions as C
from runplots import frames as FR

FAMILIES = ("P1_hotspots_thermal_wave", "P2_point_explosion")


def probe(mp4):
    """(decoded frame count, duration in centiseconds) from ffmpeg; None for a value ffmpeg did not report"""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", mp4, "-map", "0:v:0", "-f", "null", "-"],
                       capture_output=True, text=True)
    err = r.stderr
    d = re.search(r"Duration:\s*(\d+):(\d\d):(\d\d)\.(\d\d)", err)
    cs = (int(d.group(1)) * 360000 + int(d.group(2)) * 6000 + int(d.group(3)) * 100 + int(d.group(4))) if d else None
    fr = re.findall(r"frame=\s*(\d+)", err)
    return (int(fr[-1]) if fr else None), cs, r.returncode


def contiguous(frames_dir, prefix):
    """number of PNGs prefix_000.. with no gap, and total PNGs with that prefix (ffmpeg's image2 stops at the first gap)"""
    tot = len(glob.glob(os.path.join(frames_dir, prefix + "_[0-9][0-9][0-9].png")))
    n = 0
    while os.path.exists(os.path.join(frames_dir, f"{prefix}_{n:03d}.png")): n += 1
    return n, tot


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments_dir")
    ap.add_argument("--group-meeting", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args()
    E = os.path.abspath(a.experiments_dir); skip = {os.path.abspath(s) for s in a.skip}
    fps = C.VIDEO_FPS; fails = 0; done = {}
    print(f"VIDEO_FPS {fps}  ffmpeg {shutil.which('ffmpeg')}")
    print(f"{'run':100s} {'kind':4s} {'n':>3s} {'dec':>3s} {'dur_s':>6s} {'exp_s':>6s} status")
    for fam in FAMILIES:
        for rd in sorted(glob.glob(os.path.join(E, fam, "cases", "*", "runs", "*"))):
            rel = os.path.relpath(rd, E); A = os.path.join(rd, "plots", "animation")
            if rd in skip or not os.path.isdir(os.path.join(A, "frames2d")):
                print(f"{rel:100s} SKIP ({'--skip' if rd in skip else 'no frames2d'})"); continue
            f3 = os.path.join(A, "frames3d")
            p3 = "frame3d" if os.path.exists(os.path.join(f3, "frame3d_000.png")) else "frame3d_mplplaceholder"
            for kind, fdir, prefix in (("2d", os.path.join(A, "frames2d"), "frame2d"), ("3d", f3, p3)):
                n, tot = contiguous(fdir, prefix)
                out = os.path.join(A, "video", f"animation{kind}.mp4")
                if n == 0 or n != tot:
                    fails += 1; print(f"{rel:100s} {kind:4s} FAIL frames contiguous {n} vs total {tot}"); continue
                if os.path.exists(out): os.remove(out)          # so a failed encode cannot leave the old 6 fps file looking new
                FR.assemble(fdir, prefix + "_%03d.png", out, fps=fps)
                dec, cs, rc = (probe(out) if os.path.exists(out) else (None, None, -1))
                exp_cs = n * 100 // fps if (n * 100) % fps == 0 else None
                ok = rc == 0 and dec is not None and cs is not None and exp_cs is not None and dec == n and cs == exp_cs
                fails += 0 if ok else 1
                print(f"{rel:100s} {kind:4s} {n:3d} {str(dec):>3s} {(cs/100 if cs is not None else float('nan')):6.2f} "
                      f"{n/fps:6.2f} {'OK' if ok else 'FAIL'}")
                if ok: done[(rel, kind)] = out
    if a.group_meeting:
        G = os.path.join(E, "videos_group_meeting"); print(f"--- group meeting {G}")
        for sub in sorted(os.listdir(G)):
            case, _, run = sub.rpartition("__")
            src = [os.path.join(E, fam, "cases", case, "runs", run) for fam in FAMILIES]
            src = [s for s in src if os.path.isdir(s)]
            if len(src) != 1: fails += 1; print(f"{sub}: FAIL source run dirs {src}"); continue
            rel = os.path.relpath(src[0], E)
            for kind in ("2d", "3d"):
                s = done.get((rel, kind)); d = os.path.join(G, sub, f"animation{kind}.mp4")
                if s is None: fails += 1; print(f"{sub} {kind}: FAIL source not freshly verified"); continue
                shutil.copyfile(s, d); hs, hd = sha(s), sha(d)
                ok = hs == hd; fails += 0 if ok else 1
                print(f"{sub} {kind}: {'OK' if ok else 'FAIL'} {hd}")
        inv = {sub: sorted(os.listdir(os.path.join(G, sub))) for sub in os.listdir(G) if os.path.isdir(os.path.join(G, sub))}
        loose = [f for f in os.listdir(G) if not os.path.isdir(os.path.join(G, f))]
        bad = {k: v for k, v in inv.items() if v != ["animation2d.mp4", "animation3d.mp4"]}
        print(f"group meeting inventory: {len(inv)} subfolders, loose files {loose}, non-conforming {bad}")
        if loose or bad: fails += 1
    print(f"FAILS {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
