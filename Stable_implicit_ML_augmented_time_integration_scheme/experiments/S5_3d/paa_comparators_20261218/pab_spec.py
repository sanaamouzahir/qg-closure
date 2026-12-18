"""pab_spec.py -- Sanaa's cut of family B (3-D KH, San & Maulik 2018) for the comparator job of 14 Dec, applied IN MEMORY
to pa_spec (the file is not edited; same pattern as lk_patch).  Active only when env PAB_CUT=1.

The four cuts (Sanaa, 14 Dec):
  grid      64^3 instead of 128^3 (dx 1/64).  The CFL ladder of family B is the cs16/sweep10 3-D KH ladder, which is defined
            at dx 1/64 (pa_spec.CFL_WHY['B']: parent window 0.767, s0 2.5): at 64^3 its rungs are the native N 320 / 640
            per window of the six-KH comparator runs (kh_six_comparators_20261124).
  end time  t = 5, the paper's statistics time (San & Maulik Fig. 9).  Saves: IC, 1, 2, 4, 5 (the paper's 1 and 5 kept).
  rungs     2 CFL rungs: the largest (0.3834) and the next (0.1917) -- the ratio is exactly 2, so the two rungs give one
            observed-order estimate per method.
  cases     B1 = the paper's setup + D 0.01 (the HERM base case; indistinguishable from the anchor, spec 1.7),
            B2 = R law, D 2 (low stiffness), B4 = R law, D 50 (high stiffness): one law, so D is the only change between
            them.  B0 (the anchor, no conduction) keeps its two SSP-RK3 legs only (the paper check).
Every other pa_spec value is unchanged.  Pure python."""
import os

ACTIVE = os.environ.get("PAB_CUT") == "1"
CASES = ("B0", "B1", "B2", "B4")
T_END = 5.0
T_SAVE_B = (0.0, 1.0, 2.0, 4.0, 5.0)
CFL_B = (0.3834, 0.1917)
N_B = 64
WHY = ("Sanaa 14 Dec: family B at 64^3, to t = 5, CFL rungs 0.3834 and 0.1917 (largest + next, ratio 2), cases B0 (RK3 "
       "only), B1 (paper + D 0.01), B2 (R, D 2), B4 (R, D 50)")


def apply(P):
    """patch the pa_spec module object P in place (idempotent); returns the record of what changed"""
    if getattr(P, "_pab_applied", False):
        return P._pab_applied
    before = dict(N=P.FAM["B"]["N"], shape=P.FAM["B"]["shape"], T_END=P.T_END, T_SAVE_B=P.T_SAVE["B"], CFL_B=P.CFL["B"])
    P.FAM["B"] = dict(P.FAM["B"], N=N_B, shape=(N_B, N_B, N_B))
    P.T_END = T_END
    P.T_SAVE = dict(P.T_SAVE, B=T_SAVE_B)
    P.CFL = dict(P.CFL, B=CFL_B)
    P.CFL_WHY = dict(P.CFL_WHY, B=P.CFL_WHY["B"] + "; cut 14 Dec: the 2 coarsest (N 320, 640 per window)")
    P.ORDER_3D = tuple(c for c in P.ORDER_3D if c in CASES)
    rec = dict(before=before, after=dict(N=N_B, shape=(N_B,) * 3, T_END=T_END, T_SAVE_B=T_SAVE_B, CFL_B=CFL_B,
                                         ORDER_3D=P.ORDER_3D), why=WHY)
    P._pab_applied = rec
    return rec


def n_rungs(P, fam):
    return len(P.CFL[fam])
