"""compact_spectra.py -- per run, every array of spectra.npz EXCEPT the 2-D slice planes (slice_*), into a small
spectra_compact.npz (+ t per sample from scalars.json), and the shell spectra in long form as spectra_shell.csv.
Sanaa 13 Nov 2026: spectra.npz is ~98 % slice planes (4 planes x 10 fields x every sample, float32); the spectra, 1-D
spectra, profiles, PDFs and histograms are small.  Reads only; writes into OUT/<path of the run below --base>/.
Check: every kept array is compared element-wise (np.array_equal) with the source after writing; with --recompute N,
one shell spectrum of N runs is recomputed from the run's own t = 0 field (grid_study.shell_spectra) and compared with
the stored row at step 0.
    python -B compact_spectra.py --base SCRATCH --out OUT --recompute 3 RUN_DIR [RUN_DIR ...]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def times(run, steps):
    s = json.load(open(os.path.join(run, "scalars.json")))
    by = {int(r["step"]): float(r["t"]) for r in s if isinstance(r, dict) and r.get("step") is not None}
    return np.array([by.get(int(k), np.nan) for k in steps])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--recompute", type=int, default=0)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    rows, nrec = [], 0
    for run in a.runs:
        src = os.path.join(run, "spectra.npz")
        if not os.path.exists(src):
            print("skip (no spectra.npz) %s" % run)
            continue
        Z = np.load(src)
        keep = [k for k in Z.files if not k.startswith("slice_")]
        dropped = [k for k in Z.files if k.startswith("slice_")]
        A = {k: Z[k] for k in keep}
        steps = A.get("steps")
        t = times(run, steps) if steps is not None else None
        od = os.path.join(a.out, os.path.relpath(run, a.base))
        os.makedirs(od, exist_ok=True)
        extra = {"compact_t": t} if t is not None else {}
        np.savez(os.path.join(od, "spectra_compact.npz"), **A, **extra)
        B = np.load(os.path.join(od, "spectra_compact.npz"))
        bad = [k for k in keep if not np.array_equal(B[k], A[k], equal_nan=A[k].dtype.kind == "f")]
        shell = [k for k in keep if k.startswith("E_") or k == "enstrophy_spectrum"]
        shell = [k for k in shell if A[k].ndim == 2]
        if shell and steps is not None:
            nk = A[shell[0]].shape[1]
            with open(os.path.join(od, "spectra_shell.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["step", "t", "k", "k_phys"] + shell)
                for i in range(len(steps)):
                    for kk in range(nk):
                        w.writerow([int(steps[i]), repr(float(t[i])), kk, repr(2 * np.pi * kk)] +
                                   [repr(float(A[n][i, kk])) for n in shell])
        rec = ""
        if nrec < a.recompute and steps is not None and 0 in list(steps):
            import grid_study as GS
            info = json.load(open(os.path.join(run, "run_info.json")))
            N = int(info["N"])
            fp = os.path.join(run, "field_t0_initial_N%d.npy" % N)
            if os.path.exists(fp) and "E_u" in A:
                g = GS.shell_grid(np, N)
                Sp = GS.shell_spectra(np, np.load(fp), info["gas"][0], info["gas"][1], g)
                ref = A["E_u"][list(steps).index(0)]
                mine = np.asarray(Sp["E_u"], dtype=np.float64)
                r = float(np.linalg.norm(mine - ref) / max(np.linalg.norm(ref), 1e-300))
                rec = "E_u recompute at step 0: rel l2 %.3g" % r
                nrec += 1
        sz = os.path.getsize(os.path.join(od, "spectra_compact.npz"))
        rows.append(dict(run=os.path.relpath(run, a.base), kept=len(keep), dropped_slices=";".join(dropped),
                         src_bytes=os.path.getsize(src), compact_bytes=sz,
                         csv_bytes=os.path.getsize(os.path.join(od, "spectra_shell.csv")) if shell else 0,
                         n_samples=len(steps) if steps is not None else "", equal_check="PASS" if not bad else
                         "FAIL %s" % bad, recompute=rec))
        print("%s: kept %d arrays, %.1f MB (from %.1f MB), equal %s %s" % (
            rows[-1]["run"], len(keep), sz / 1e6, rows[-1]["src_bytes"] / 1e6, rows[-1]["equal_check"], rec), flush=True)
    with open(os.path.join(a.out, "COMPACT_SPECTRA_INDEX.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    nb = sum(r["equal_check"] != "PASS" for r in rows)
    print("COMPACT %s: %d runs, %.1f MB npz + %.1f MB csv" % ("PASS" if not nb else "FAIL", len(rows),
          sum(r["compact_bytes"] for r in rows) / 1e6, sum(r["csv_bytes"] for r in rows) / 1e6))
    return 0 if not nb else 1


if __name__ == "__main__":
    sys.exit(main())
