"""sp_v2_cases.py -- the case table of TRAINING_DATA_SPEC_v2 (8 Dec evening): the D-coverage cases of sections 3a, 3b, 3e,
their first-guess coefficients (3d), reference steps (2) and jobs (6).  Pure python.

D = dt_ref x rho(L_cond) at the start state, dt_ref = 0.816 / N_ref (N_ref 123 / 246 / 492 at 64 / 128 / 256 cells).
Labels (one per DEVELOPMENT: a new coefficient is a new case folder, the first development is kept):
  2-D  TG2k<coef tag><law letter>_<N>   (tg2_chain's 'TG2k' prefix, trailing _<N>; letter '' = kappa0 T^3 on the case
                                        JSON's own law, 'r' = kappa0 rho, 'c' = constant, both through sp_tg_law)
  3-D  TGVk<coef tag><law letter>_64    (cs_case's 'TGVk' twins of TGVL_64)
  coef tag = '%.4e' with '.' -> 'p', '-' -> 'm', '+' -> 'p' (lk_chain.chi_tag's style); the coefficient USED is the
  4-decimal mantissa value itself (float('%.4e' % c)), so label and coefficient agree exactly.
Second legs (/8): one per dimension -- 2-D kappa0 T^3 D 0.1 (64^2), 3-D constant D 1."""
SPAN = 2000 * 4.0801502738578e-04
N_REF = {64: 123, 128: 246, 256: 492}
SCAN_FACTORS = (0.5, 0.7, 1.0, 1.4, 2.0)
# job B cut (Sanaa via the coordinator, 9 Dec evening: "the same for the 128 and 256"): the 256^2 scan keeps 3 points (the
# ladder still comes from drive_new_case + the x1.1 fill, unchanged); the reference HERM at 4 x the largest N (probe rows'
# error columns only, never a record) is skipped on 128^2 / 256^2.  64^2 / 64^3 unchanged.
SCAN_FACTORS_BY_GRID = {128: SCAN_FACTORS, 256: (0.7, 1.0, 1.4)}
REF_FACTOR = {64: 4, 128: 0, 256: 0}
LAW_LETTER = {"t3": "", "rho": "r", "const": "c"}
D_TOL = 0.10
MAX_DEV = 2

# (id, dim, N, law, D target, first guess, job, split)
_T = (
    ("TG2_rho_D0p01_64", 2, 64, "rho", 0.01, 3.5e-5, "A", "train"),
    ("TG2_t3_D0p1_64", 2, 64, "t3", 0.1, 4.3e-4, "A", "train"),
    ("TG2_rho_D3_64", 2, 64, "rho", 3.0, 1.04e-2, "A", "train"),
    ("TGV_rho_D0p01_64", 3, 64, "rho", 0.01, 2.4e-5, "A", "train"),
    ("TGV_t3_D0p1_64", 3, 64, "t3", 0.1, 2.5e-4, "A", "train"),
    ("TGV_const_D1_64", 3, 64, "const", 1.0, 2.3e-3, "A", "train"),
    ("TGV_rho_D3_64", 3, 64, "rho", 3.0, 7.1e-3, "A", "train"),
    ("TGV_t3_D10_64", 3, 64, "t3", 10.0, 2.5e-2, "A", "train"),
    ("TG2_const_D1_128", 2, 128, "const", 1.0, 1.7e-3, "B", "train"),
    ("TG2_t3_D10_128", 2, 128, "t3", 10.0, 2.1e-2, "B", "train"),
    ("TG2_rho_D0p01_256", 2, 256, "rho", 0.01, 8.6e-6, "B", "train"),
    ("TG2_rho_D3_256", 2, 256, "rho", 3.0, 2.6e-3, "B", "train"),
    # selection (3e): first guesses scaled from the same row of 3d (D is linear in the coefficient)
    ("TG2_rho_D0p3_64", 2, 64, "rho", 0.3, 1.04e-2 * 0.3 / 3.0, "C", "selection"),
    ("TG2_const_D5_64", 2, 64, "const", 5.0, None, "C", "selection"),
    ("TGV_rho_D0p3_64", 3, 64, "rho", 0.3, 7.1e-3 * 0.3 / 3.0, "C", "selection"),
    ("TGV_const_D5_64", 3, 64, "const", 5.0, 2.3e-3 * 5.0, "C", "selection"),
    # job D (coordinator's decision, 10 Dec): the 2-D D 1 gap (TG2 const D 1 @128^2 failed the keep rule): kappa0 rho D 1 @64^2
    # first (the 64^2 rho cases behaved at D 0.01 / D 3), constant D 1 @64^2 the fallback; both probed in one job (64^2 is
    # cheap), stage 2 for the first that passes the keep rule.  Guesses: rho D 3 row x 1/3; constant = GUESS_2D_CONST_64_D1.
    ("TG2_rho_D1_64", 2, 64, "rho", 1.0, 1.04e-2 / 3.0, "D", "train"),
    ("TG2_const_D1_64", 2, 64, "const", 1.0, None, "D", "train"),
    # third D 1 candidate (coordinator, 10 Dec): kappa0 T^3; guess = the accepted TG2 T^3 D 0.1 level (c 1.0651e-4) x 10
    ("TG2_t3_D1_64", 2, 64, "t3", 1.0, 1.0651e-4 * 10.0, "D", "train"),
)
# 2-D 64^2 constant has no 3d entry: first guess = the 128^2 constant D 1 guess scaled to 64^2 (D ~ c / dx^2 at fixed
# dt / dx: dt_ref doubles and 1/dx^2 quarters -> c x 2) and to D 5 (x 5)
GUESS_2D_CONST_64_D1 = 1.7e-3 * 2.0
SECOND_LEG = ("TG2_t3_D0p1_64", "TGV_const_D1_64")


def tag(c):
    return ("%.4e" % float(c)).replace(".", "p").replace("-", "m").replace("+", "p")


def coef_of(c):
    return float("%.4e" % float(c))


def label(dim, N, law, c):
    return "%sk%s%s_%d" % ("TG2" if dim == 2 else "TGV", tag(c), LAW_LETTER[law], int(N))


def dt_ref(N):
    return SPAN / N_REF[int(N)]


def cases(jobs=None):
    out = []
    for cid, dim, N, law, D, g, job, split in _T:
        if g is None:
            g = GUESS_2D_CONST_64_D1 * D / 1.0
        if jobs and job not in jobs:
            continue
        out.append(dict(id=cid, kind="v2", dim=dim, N_grid=N, law=law, D_target=D, guess=coef_of(g), job=job,
                        split=split, N_ref=N_REF[N], dt_ref=dt_ref(N), second_leg=cid in SECOND_LEG,
                        scan=(tuple(int(round(f * N_REF[N])) for f in SCAN_FACTORS_BY_GRID[N]) if N > 64 else (N_REF[N],)),
                        ref_factor=REF_FACTOR[N],
                        prio={"A": 2, "B": 2, "C": 3, "D": 2}[job] + (2 if N == 256 else 0)))   # 256^2 last (spec v2 order)
    return out


def grid_str(dim, N):
    return "%dx%d (x5 slab)" % (N, N) if dim == 2 else "64^3"
