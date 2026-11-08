"""n2sf_dry_pieces.py -- test only: n2sf.py's real entry points on the dry toy at a large dt, so that fallbacks occur and the piece
path runs end to end (piece records, per-piece keys and ledgers, net calls).  The ordinary dry toy (dt = 1 h_RK3) never falls back.
It only overrides the two dry-toy constants of n2sf.py; every command is n2sf.main unchanged.
    N2SF_DRY=1 python -B n2sf_dry_pieces.py <n2sf command ...>      (N2SF_DRY_WINDOW, N2SF_DRY_STEPS; default 60, 6: dt = 10 h_RK3)"""
import os
import sys

import n2sf as N

N.DRY_W = int(os.environ.get("N2SF_DRY_WINDOW", "60"))
N.DRY_N = int(os.environ.get("N2SF_DRY_STEPS", "6"))

if __name__ == "__main__":
    sys.exit(N.main())
