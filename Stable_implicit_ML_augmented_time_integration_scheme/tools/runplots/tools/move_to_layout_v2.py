"""Move existing plot files into layout v2 (runplots/paths.py): no regeneration, only os.rename, never a delete.

    cd <project root>; python tools/runplots/tools/move_to_layout_v2.py <experiments_dir> [--apply] [--max-depth 6]         [--skip GLOB ...] [--only GLOB ...]
--skip / --only: fnmatch patterns on a target's absolute path (e.g. --skip '*/family_plots' '*/N128_t1.1/*'), so a folder
another job is still writing can be done later.

Dry run (default) prints the planned moves per folder and their counts; --apply performs them.
Targets, found by a walk of <experiments_dir> bounded to --max-depth levels:
  * plots roots: every folder named `plots`, `family_plots` (restructure 2026-09-25) or `plots_family` (its old name).  Files directly in the root and in root/animation/ go to
    png/ pdf/ json/ animation/{frames2d,frames3d,json,video} by paths.destination().  Manifest: json/moves.tsv.
  * every other folder that holds a .png next to non-.png files: its *.png go to <folder>/png/; everything else stays.
    Manifest: <folder>/png_move_manifest.tsv.  (Before the 2026-09-25 restructure these were lane diagnostics/ and
    results_*_preflight/ folders; the restructure put their PNGs in plots/lane_diagnostics_png/ and the manifests in
    <run>/tables/, so on the new tree this rule should find nothing.)
  Never entered (SKIP_DIRS): simulation outputs and the run folders that hold no plots (output/, snapshots/, setup/,
  tables/, logs/, ...).  A plots root of the new tree whose json/moves.tsv was moved to <run>/tables/plots_moves.tsv
  gets a fresh json/moves.tsv only if a rerun actually moves something (check_plots tolerates it there).
A destination that already exists (e.g. re-written by runplots after layout v2) is never overwritten: the old file goes to
<root>/superseded_pre_v2/<same subfolder>/ and is listed as such.  Files matching no rule stay and are reported.
Before/after, per target: count and total bytes per file extension (recursive); they must be identical, else exit 1.
Every move records sha256 before, re-hashed after at the destination.  Rerunning is a no-op.
"""
import argparse, fnmatch, hashlib, os, sys
from collections import defaultdict
# this file is tools/runplots/tools/move_to_layout_v2.py; the package is tools/runplots/, so its parent tools/ goes on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from runplots.paths import plot_paths, destination, MOVES_MANIFEST                 # the one layout definition

PLOT_ROOT_NAMES = ("plots", "family_plots", "plots_family")          # family_plots = plots_family since the restructure
SKIP_DIRS = {"domain", "snapshots_npy", "segments", "logs", "__pycache__", ".git",   # simulation outputs: never entered
             "output", "snapshots", "setup", "tables"}                                # restructure 2026-09-25 run folders


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def census(d, exclude=()):
    c = defaultdict(lambda: [0, 0])
    for r, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(r, f)
            if p in exclude: continue
            e = os.path.splitext(f)[1].lower() or "(none)"
            c[e][0] += 1; c[e][1] += os.path.getsize(p)
    return {k: tuple(v) for k, v in sorted(c.items())}


def walk_targets(top, max_depth):
    roots, mixed = [], []
    top = os.path.abspath(top); d0 = top.rstrip(os.sep).count(os.sep)
    for r, ds, fs in os.walk(top):
        depth = r.rstrip(os.sep).count(os.sep) - d0
        ds[:] = sorted(x for x in ds if x not in SKIP_DIRS and not x.startswith("point_explosion") and not x.startswith("thermal_wave"))
        if depth >= max_depth: ds[:] = []
        if os.path.basename(r) in PLOT_ROOT_NAMES:
            roots.append(r); ds[:] = []; continue                   # everything below a plots root is handled by its plan
        if any(f.endswith(".png") for f in fs) and any(not f.endswith(".png") for f in fs):
            mixed.append(r)
    return roots, mixed


def plan_plots_root(root):
    P = plot_paths(root); moves, unmatched = [], []
    for src_dir in (P.root, P.anim):
        if not os.path.isdir(src_dir): continue
        for f in sorted(os.listdir(src_dir)):
            s = os.path.join(src_dir, f)
            if not os.path.isfile(s): continue
            if f == MOVES_MANIFEST: continue
            dest_dir = destination(P, f)
            if dest_dir is None: unmatched.append(s); continue
            moves.append((s, os.path.join(dest_dir, f)))
    return moves, unmatched, os.path.join(P.json, MOVES_MANIFEST)


def plan_mixed(d):
    moves = [(os.path.join(d, f), os.path.join(d, "png", f)) for f in sorted(os.listdir(d))
             if f.endswith(".png") and os.path.isfile(os.path.join(d, f))]
    return moves, [], os.path.join(d, "png_move_manifest.tsv")


def superseded(root, dst):
    rel = os.path.relpath(dst, root)
    return os.path.join(root, "superseded_pre_v2", rel)


def run_target(root, moves, unmatched, manifest, apply):
    before = census(root, exclude={manifest})
    kinds = defaultdict(int)
    for s, t in moves: kinds[os.path.relpath(os.path.dirname(t), root)] += 1
    print(f"== {root}\n   planned {len(moves)} moves: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) +
          (f"   UNMATCHED (left in place): {[os.path.relpath(u, root) for u in unmatched]}" if unmatched else ""))
    if not apply: return True, kinds, 0
    rows = []; ok = True; nsup = 0
    new_manifest = not os.path.exists(manifest)
    for s, t in moves:
        h = sha256(s); note = ""
        if os.path.exists(t):
            note = "identical" if sha256(t) == h else "differs"
            t = superseded(root, t); note = f"superseded_pre_v2 (layout-v2 file already present, {note})"; nsup += 1
            if os.path.exists(t): print(f"   ! cannot move {s}: {t} exists too"); ok = False; continue
        os.makedirs(os.path.dirname(t), exist_ok=True)
        os.rename(s, t)
        h2 = sha256(t)
        if h2 != h: print(f"   ! sha mismatch after move {t}"); ok = False
        rows.append((s, t, h, note))
    if rows:
        os.makedirs(os.path.dirname(manifest), exist_ok=True)
        with open(manifest, "a") as fh:
            if new_manifest: fh.write("old_path\tnew_path\tsha256\tnote\n")
            for r in rows: fh.write("\t".join(r) + "\n")
    after = census(root, exclude={manifest})
    same = before == after
    if not same: ok = False; print(f"   ! census changed: before {before}\n                     after  {after}")
    print(f"   moved {len(rows)} (superseded {nsup}); census before==after: {same}; " +
          "; ".join(f"{e} {n} files {b} B" for e, (n, b) in before.items()))
    return ok, kinds, nsup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments_dir"); ap.add_argument("--apply", action="store_true"); ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--skip", nargs="*", default=[]); ap.add_argument("--only", nargs="*", default=[])
    a = ap.parse_args()
    roots, mixed = walk_targets(a.experiments_dir, a.max_depth)
    keep = lambda p: (not a.only or any(fnmatch.fnmatch(p, g) for g in a.only)) and not any(fnmatch.fnmatch(p, g) for g in a.skip)
    skipped = [p for p in roots + mixed if not keep(p)]
    roots, mixed = [p for p in roots if keep(p)], [p for p in mixed if keep(p)]
    for p in skipped: print(f"skipped (--skip/--only): {p}")
    print(f"{'APPLY' if a.apply else 'DRY RUN'}: {len(roots)} plots roots, {len(mixed)} mixed png folders under {a.experiments_dir}")
    allok = True; total = defaultdict(int)
    for r in roots:
        ok, k, _ = run_target(r, *plan_plots_root(r), a.apply); allok &= ok
        for kk, v in k.items(): total[kk] += v
    for d in mixed:
        ok, k, _ = run_target(d, *plan_mixed(d), a.apply); allok &= ok
        total["<mixed>/png"] += sum(k.values())
    print("TOTAL planned/moved by destination: " + ", ".join(f"{k} {v}" for k, v in sorted(total.items())))
    print("RESULT", "OK" if allok else "FAIL")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
