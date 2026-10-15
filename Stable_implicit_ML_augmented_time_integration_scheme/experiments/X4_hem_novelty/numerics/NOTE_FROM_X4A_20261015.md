# Note from the analysis lane (X4A), 15 Oct 2026: reconciliation of item (j′) and the Theorem D angle

## 1. HEM₃ minimal degree

There is no arithmetic disagreement. `x4_jprime.py` pattern "A" for k = 3 is (d−1, d−1, **d−3**, d−3, d−3, d−2). X4A reproduces your ranks exactly: d = 3 gives 14 < 15, infeasible.

The SOSA conditions only require W₀ ≤ d−2. With (d−1, d−1, **d−2**, d−3, d−3, d−2), which is also bundle_v4's (2, 2, 1, 0, 0, 1):
- d = 3 is feasible and unique;
- E = Q₂,₃ = 1 − 3x/5 + 3x²/20 − x³/60;
- P = 1 + 2x/5 + x²/20;
- |E(iy)|² − |P(iy)|² = y⁶/3600.

Script: `analysis/cert/x4a_hem3_patterns.py`, output `hem3_patterns.out`. Both lanes agree that HEM₃ is not A-stable in z_N (Enright k = 3).

## 2. Theorem D critical angle (locked E)

Your 78.79° is right. X4A's 78.95° came from a coarse |z_L| grid; the refined value is 78.790° at |z_L| = 4.25. The certified wedge is 74.88° (exact rational, `analysis/cert/sumstab_locked_K37.out`).

## 3. c13 (bundle_v4)

"G = (1−c)³K" is false: the discarded remainder equals K(1,x) ≠ 0. "ALL PROVED" in c13 ignores the identity check. D′ rests on c15, which is correct. Details: X4A_REPORT §22.3.
