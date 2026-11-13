"""post_merged.py -- postprocess.py (UNCHANGED) over the 64^3 + 128^3 (split small) AND 256^3 (split big) runs together.

Sanaa 13 Nov 2026 (approved): each split was post-processed alone, so the 256^3 runs have no cross-grid tables (no
fields_diff, Richardson only within one grid) and no dt-vs-dt/2 table (the 256^3 dt/2 run lives under _gs_<task>/ with a
.where.json pointer, which postprocess.py's <CASE>_N<N>_dtx0p5 lookup does not follow).
How (nothing on disk is edited; every run folder is read where it is):
  1. MERGED ROOT: a folder of symbolic links named as postprocess.py expects (<CASE>_N<N>_dtx<x>):
       small root: every <CASE>_N<N>_dtx<x> folder (exact name, no suffix);  big root: <CASE>_N256_dtx1, and
       <CASE>_N256_dtx0p5 -> the folder named by <CASE>_N256_dtx0p5_f0p1.where.json (the PARTIAL dt/2 run).
     A name present in both roots, or a link that already exists with another target, stops the script.
  2. postprocess.py --root MERGED --case C --out OUT --no-png, one process per flow (flows never pooled).
  3. LABELS (added to the new tables only): every time-error table (time_error.csv, time_error_scalars.csv,
     time_error_spectra.csv) gets the columns dt2_run and window (full window, or the partial window: fraction, steps,
     t range of the dt/2 run), inserted before 'population'; OUT/<C>/WINDOWS.csv and OUT/ROOTS.csv record the links.
    python -B post_merged.py --small S --big B --root MERGED --out OUT --cases KH,TGV [--stored-start-root DIR]
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TE_FILES = ("time_error.csv", "time_error_scalars.csv", "time_error_spectra.csv")


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def link(root, name, target, rows, src, note):
    p = os.path.join(root, name)
    target = os.path.realpath(target)
    if os.path.lexists(p):
        if os.path.realpath(p) != target:
            raise SystemExit("STOP: %s exists -> %s, wanted %s" % (p, os.path.realpath(p), target))
    else:
        os.symlink(target, p)
    rows.append(dict(link=name, target=target, split=src, note=note))


def build_root(small, big, root, cases):
    os.makedirs(root, exist_ok=True)
    rows = []
    pat = {c: re.compile(r"^%s_N\d+_dtx[0-9p]+$" % re.escape(c)) for c in cases}
    seen = {}
    for src, base in (("small", small), ("big", big)):
        for d in sorted(glob.glob(os.path.join(base, "*_N*_dtx*"))):
            b = os.path.basename(d)
            if not os.path.isdir(d) or not any(pat[c].match(b) for c in cases):
                continue
            if b in seen:
                raise SystemExit("STOP: %s in both roots (%s, %s)" % (b, seen[b], src))
            seen[b] = src
            link(root, b, d, rows, src, "full window (as run)" if "_f0p" not in b else "")
    for c in cases:                                            # the big root's partial dt/2 runs (.where.json pointers)
        for w in sorted(glob.glob(os.path.join(big, "%s_N*_dtx0p5_f*.where.json" % c))):
            tag = os.path.basename(w)[:-len(".where.json")]
            m = re.match(r"^(%s_N\d+_dtx0p5)_f(\d+p\d+)$" % re.escape(c), tag)
            j = load(w)
            if not m or not j or not os.path.isdir(j.get("dir", "")):
                print("skip pointer %s (%s)" % (w, j))
                continue
            name = m.group(1)
            if name in seen:
                raise SystemExit("STOP: %s exists as a full run in %s and as the partial %s" % (name, seen[name], tag))
            seen[name] = "big"
            link(root, name, j["dir"], rows, "big", "PARTIAL dt/2 run %s (frac %s)" % (tag, m.group(2).replace("p", ".")))
    return rows


def window_of(root, case, N):
    """the dt/2 run's window: frac, steps done / total, t range of its samples, and the dt run's spin-up end"""
    d2 = os.path.join(root, "%s_N%d_dtx0p5" % (case, N))
    d1 = os.path.join(root, "%s_N%d_dtx1" % (case, N))
    ti = load(os.path.join(d2, "truth_info.json")) or {}
    res = load(os.path.join(d2, "result.json")) or {}
    s2 = load(os.path.join(d2, "scalars.json")) or []
    s1 = load(os.path.join(d1, "scalars.json")) or []
    frac = ti.get("frac", 1.0)
    t = [r.get("t") for r in s2 if isinstance(r, dict) and r.get("t") is not None]
    ph = [(r.get("phase"), r.get("t")) for r in s1 if isinstance(r, dict)]
    t0 = next((tt for (p, tt), (p0, _) in zip(ph[1:], ph[:-1]) if p != p0), None) if ph and ph[0][0] is not None else None
    T1 = s1[-1].get("t") if s1 else None
    if frac is not None and float(frac) != 1.0:
        lab = ("PARTIAL dt/2 window: first %g of the run's steps (%s of %s dt/2 steps), t %.6g .. %.6g (dt run: t 0 .. "
               "%s, spin-up ends at t %s); compared only at the common sample times inside it" % (
                   float(frac), res.get("steps_done"), res.get("n_total"), min(t) if t else float("nan"),
                   max(t) if t else float("nan"), T1, t0 if t0 is not None else "not recorded"))
    else:
        lab = "full window (dt/2 run %s of %s steps, t 0 .. %s)" % (res.get("steps_done"), res.get("n_total"),
                                                                     max(t) if t else "?")
    return dict(case=case, grid=N, dt2_run=os.path.basename(os.path.realpath(d2)), dt2_dir=os.path.realpath(d2),
                frac=frac, steps_done=res.get("steps_done"), n_total=res.get("n_total"),
                t_min=min(t) if t else "", t_max=max(t) if t else "", dt_run_T=T1, spinup_end_t0=t0, window=lab)


def label(out_case, wins):
    by = {w["grid"]: w for w in wins}
    for fn in TE_FILES:
        p = os.path.join(out_case, fn)
        if not os.path.exists(p):
            continue
        rows = list(csv.DictReader(open(p, newline="")))
        if not rows:
            continue
        keys = [k for k in rows[0].keys() if k not in ("population", "dt2_run", "window")] + ["dt2_run", "window"] + (  # idempotent on a rerun
            ["population"] if "population" in rows[0] else [])
        for r in rows:
            w = by.get(int(float(r["grid"])))
            r["dt2_run"] = w["dt2_run"] if w else ""
            r["window"] = w["window"] if w else "not recorded"
        with open(p, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)


def wcsv(p, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", required=True)
    ap.add_argument("--big", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="KH,TGV")
    ap.add_argument("--stored-start-root", default=None)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--dry", action="store_true", help="build the merged root and print links + windows only")
    a = ap.parse_args(argv)
    cases = a.cases.split(",")
    rows = build_root(a.small, a.big, a.root, cases)
    if a.dry:
        for r in rows:
            print("link %-22s -> %s [%s] %s" % (r["link"], r["target"], r["split"], r["note"]))
        for c in cases:
            for p in sorted(glob.glob(os.path.join(a.root, "%s_N*_dtx0p5" % c))):
                w = window_of(a.root, c, int(re.search(r"_N(\d+)_", os.path.basename(p)).group(1)))
                print("window %s N%d: %s" % (c, w["grid"], w["window"]))
        print("DRY OK %d links" % len(rows))
        return 0
    os.makedirs(a.out, exist_ok=True)
    old = []
    rp = os.path.join(a.out, "ROOTS.csv")
    if os.path.exists(rp):                                     # a later call (TGC) adds its rows to the same record
        old = [r for r in csv.DictReader(open(rp, newline="")) if r["link"] not in {x["link"] for x in rows}]
    wcsv(rp, old + rows)
    rc_all = 0
    for c in cases:
        cmd = [a.python, "-B", os.path.join(HERE, "postprocess.py"), "--root", a.root, "--case", c, "--out", a.out,
               "--no-png"]
        if a.stored_start_root:
            cmd += ["--stored-start-root", a.stored_start_root]
        print("== %s" % " ".join(cmd), flush=True)
        rc = subprocess.call(cmd)
        print("== postprocess %s rc %d" % (c, rc), flush=True)
        rc_all = rc_all or rc
        oc = os.path.join(a.out, c)
        wins = [window_of(a.root, c, int(re.search(r"_N(\d+)_", os.path.basename(p)).group(1)))
                for p in sorted(glob.glob(os.path.join(a.root, "%s_N*_dtx0p5" % c)))]
        if os.path.isdir(oc):
            wcsv(os.path.join(oc, "WINDOWS.csv"), wins)
            label(oc, wins)
            for w in wins:
                print("   window N%d: %s" % (w["grid"], w["window"]), flush=True)
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
