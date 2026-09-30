"""Re-encode existing animations from their kept PNG frames at plotstyle.FPS (4.5 fps; Sanaa 2026-09-30: 3 fps too slow).

    python gm_reencode.py --src <folder holding frames*/> --out <folder for the new mp4> --kinds 2d 3d surface_T ...

kind -> frames dir / pattern / mp4:  2d -> frames2d/frame2d_%04d.png -> animation2d.mp4;  3d -> frames3d/frame3d_%04d.png ->
animation3d.mp4;  surface_<tag> -> frames3d_surface_<tag>/frame3ds_%04d.png -> animation3d_surface_<tag>.mp4;
collapse -> frames_collapse/frame_collapse_%04d.png -> animation_collapse.mp4.  Frames are NOT re-rendered; the sha256 of
every frame used is written to <out>/json/reencode_frames.json so the laptop can verify the frames it holds are the ones
encoded.  Fails loud on a missing frame sequence (gap) or ffmpeg error.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from animplots import plotstyle as ps  # noqa: E402


def spec(kind):
    if kind == "2d":
        return "frames2d", "frame2d_%04d.png", "animation2d.mp4"
    if kind == "3d":
        return "frames3d", "frame3d_%04d.png", "animation3d.mp4"
    if kind == "collapse":
        return "frames_collapse", "frame_collapse_%04d.png", "animation_collapse.mp4"
    if kind.startswith("surface_"):
        return "frames3d_" + kind, "frame3ds_%04d.png", "animation3d_%s.mp4" % kind
    raise SystemExit("unknown kind %s" % kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", nargs="+", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "json"), exist_ok=True)
    rec = dict(fps=ps.FPS, src=os.path.abspath(a.src), videos={})
    for k in a.kinds:
        d, pat, mp4 = spec(k)
        fd = os.path.join(a.src, d)
        files = sorted(glob.glob(os.path.join(fd, pat.replace("%04d", "[0-9][0-9][0-9][0-9]"))))
        idx = [int(re.findall(r"(\d{4})\.png$", f)[0]) for f in files]
        if not files or idx != list(range(len(files))):
            raise SystemExit("frame sequence of %s missing or with gaps (%d files)" % (fd, len(files)))
        others = [f for f in os.listdir(fd) if not f.endswith(".png")]
        if others:
            raise SystemExit("non-PNG files in %s: %s" % (fd, others))
        out = ps.assemble_mp4(fd, pat, os.path.join(a.out, mp4), fps=ps.FPS)
        rec["videos"][mp4] = dict(frames_dir=d, n_frames=len(files),
                                  frames_sha256={os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files},
                                  mp4_sha256=hashlib.sha256(open(out, "rb").read()).hexdigest())
        print("%s: %d frames at %g fps -> %s" % (k, len(files), ps.FPS, out), flush=True)
    json.dump(rec, open(os.path.join(a.out, "json", "reencode_frames.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
