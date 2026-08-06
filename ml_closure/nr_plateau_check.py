"""
Plateau test for a v4-NR run (the autonomous-ladder "run to plateau" rule).

CRITERION (stated so it is auditable, not eyeballed):
  a run has PLATEAUED when, having completed at least --min-epochs, the best
  val loss over the trailing --window epochs improves the best val loss of
  everything before that window by less than --tol (relative).

      improvement = (best_before - best_recent) / best_before  <  tol

  val loss = the trainer's own selection scalar (standardized masked MSE),
  read from metrics.npz -- the same series model selection uses, never a
  different number (L009 single source).

Prints VERDICT PLATEAU / STILL-IMPROVING plus the numbers behind it, and exits
0 / 1 respectively so a launcher can branch on it.

Usage: python nr_plateau_check.py --run runs_piff/nr_fpc_v4
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--window', type=int, default=300)
    ap.add_argument('--min-epochs', type=int, default=600)
    ap.add_argument('--tol', type=float, default=0.01)
    args = ap.parse_args()

    p = Path(args.run) / 'metrics.npz'
    if not p.exists():
        print(f"[plateau] {p} missing"); sys.exit(2)
    z = np.load(p)
    v = np.asarray(z['val_loss'], dtype=np.float64)
    n = len(v)
    fin = np.isfinite(v)
    if not fin.any():
        print("[plateau] no finite val loss recorded"); sys.exit(2)
    best_all = float(np.nanmin(v[fin]))
    print(f"[plateau] run {args.run}: {n} epochs, best val {best_all:.6e} "
          f"at epoch {int(np.nanargmin(np.where(fin, v, np.inf)))}")
    if n < args.min_epochs:
        print(f"[plateau] VERDICT STILL-IMPROVING (only {n} epochs, "
              f"min {args.min_epochs})")
        sys.exit(1)
    w = min(args.window, n // 2)
    before, recent = v[:-w], v[-w:]
    b_before = float(np.nanmin(before))
    b_recent = float(np.nanmin(recent))
    imp = (b_before - b_recent) / max(abs(b_before), 1e-300)
    print(f"[plateau] best before last {w} epochs : {b_before:.6e}")
    print(f"[plateau] best within last {w} epochs : {b_recent:.6e}")
    print(f"[plateau] relative improvement        : {imp:.4%}  "
          f"(tol {args.tol:.2%})")
    if imp < args.tol:
        print("[plateau] VERDICT PLATEAU")
        sys.exit(0)
    print("[plateau] VERDICT STILL-IMPROVING")
    sys.exit(1)


if __name__ == '__main__':
    main()
