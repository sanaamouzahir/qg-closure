"""Group-meeting animations v3: all videos and stills of one case.

    python gm3_run.py clouds|kh|tg [--run-dir <dir>] [--out <dir>] [--every k] [--only main slices ...]

Defaults: run dir = gmv3.data.RUNS[case] under the project root, output = experiments/group_meeting_plots_v3/<case name>/
(mp4s at the top; stills/ PNG only; frames_<video>/ PNG only; data/ json + npz + ffmpeg timing lists).
"""
import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["clouds", "kh", "tg"])
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    from gmv3 import data
    run_dir = a.run_dir or os.path.join(data.HOME, data.RUNS[a.case])
    out = a.out or os.path.join(os.path.dirname(HERE), data.OUTNAME[a.case])
    os.makedirs(out, exist_ok=True)
    mod = {"clouds": "gmv3.clouds", "kh": "gmv3.kh", "tg": "gmv3.tg"}[a.case]
    import importlib
    m = importlib.import_module(mod)
    t0 = time.time()
    rec = dict(case=a.case, run_dir=os.path.abspath(run_dir), out=os.path.abspath(out), every=a.every, only=a.only,
               started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    rc = 0
    try:
        vids = m.main(run_dir, out, every=a.every, only=a.only)
        rec["videos"] = vids
    except Exception:
        rc = 1
        rec["error"] = traceback.format_exc()
        print(rec["error"], flush=True)
    rec.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S"), wall_s=time.time() - t0, rc=rc)
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    with open(os.path.join(out, "data", "gm3_run_%s.json" % a.case), "w") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "error"}), flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
