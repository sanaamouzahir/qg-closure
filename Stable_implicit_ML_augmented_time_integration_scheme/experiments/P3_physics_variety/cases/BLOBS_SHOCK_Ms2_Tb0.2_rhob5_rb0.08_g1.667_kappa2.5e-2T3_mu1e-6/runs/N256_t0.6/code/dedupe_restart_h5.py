"""Q10_128: move the forced restart outputs out of the h5 set (numpy/h5py only, no jax).

Every continuation segment starts with a forced JAX-Fluids output of the restarted state. It has the same time as
the restart h5 of the previous segment and sits in a different case folder. runplots (frames, frame count = number
of h5 files) and any reader globbing <run>/output/*/domain/data_*.h5 would count it twice.
For every group of h5 files with the same stored time, this script keeps the one in the earliest segment folder. It
moves the others to <run>/output/restart_forced_h5/ ONLY IF all datasets under primitives/ are bitwise equal
to the kept file. Otherwise it stops with exit 1 and moves nothing. The list is written to
output/restart_forced_h5/dedupe.json.  Layout v2 (2026-09-25): the argument is the run root, relative to this
script's folder (<run>/code) or absolute:
    python dedupe_restart_h5.py ..
2026-09-25 fix (no silent overwrite): a destination that already exists in restart_forced_h5/ stops the script
(exit 1, nothing moved); an existing dedupe.json is never overwritten (a re-run writes dedupe_<UTC stamp>.json).
"""
import glob, json, os, shutil, sys, time
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    rdir = os.path.normpath(os.path.join(HERE, sys.argv[1]))   # run root (layout v2)
    dirs = sorted(glob.glob(os.path.join(rdir, "output", "*", "domain")), key=lambda d: (len(d), d))   # name, name-1, ...
    groups = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "data_*.h5"))):
            with h5py.File(f, "r") as h:
                groups.setdefault(float(h["time"][()]), []).append(f)
    moves, bad = [], []
    for t, fs in sorted(groups.items()):
        if len(fs) < 2:
            continue
        with h5py.File(fs[0], "r") as h:
            ref = {q: np.asarray(h[f"primitives/{q}"][()]) for q in h["primitives"]}
        for f in fs[1:]:
            with h5py.File(f, "r") as h:
                eq = set(h["primitives"]) == set(ref) and all(np.array_equal(np.asarray(h[f"primitives/{q}"][()]), ref[q])
                                                              for q in ref)
            (moves if eq else bad).append({"t": t, "kept": os.path.relpath(fs[0], rdir), "dup": os.path.relpath(f, rdir),
                                           "bitwise_equal": bool(eq)})
    if bad:
        print("== DEDUPE FAIL (not bitwise equal, nothing moved):", json.dumps(bad)); sys.exit(1)
    od = os.path.join(rdir, "output", "restart_forced_h5")
    clash = [m["dup"] for m in moves if os.path.exists(os.path.join(od, m["dup"].replace(os.sep, "__")))]
    if clash:   # shutil.move onto an existing file would silently replace it (os.rename)
        print("== DEDUPE FAIL (destination exists, nothing moved):", json.dumps(clash)); sys.exit(1)
    os.makedirs(od, exist_ok=True)
    for m in moves:
        dst = os.path.join(od, m["dup"].replace(os.sep, "__"))
        shutil.move(os.path.join(rdir, m["dup"]), dst)
        m["moved_to"] = os.path.relpath(dst, rdir)
    jp = os.path.join(od, "dedupe.json")
    if os.path.exists(jp):   # never overwrite the record of an earlier run
        jp = os.path.join(od, time.strftime("dedupe_%Y%m%dT%H%M%SZ.json", time.gmtime()))
    with open(jp, "x") as fh:
        json.dump({"moves": moves, "n_unique_h5": len(groups)}, fh, indent=1)
    print(f"== DEDUPE moved {len(moves)} bitwise-equal duplicate(s); unique h5 times {len(groups)}: {json.dumps(moves)}")


if __name__ == "__main__":
    main()
