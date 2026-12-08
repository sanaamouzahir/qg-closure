"""sp_tg256_chain.py -- the 2-D TGV slab at 256 x 256 x 5 (TRAINING_DATA_SPEC 2b: kappa0 T^3 at 0.2 and 0.8) wired into the
SAME production chain as the 64^2 tg2 cases, by an in-memory wrapper (tg2_chain, lk_chain, tg2_job: unchanged on disk).
apply() = tg2_chain.apply() + the 256 labels:
  tg2_chain.cases / lk_chain.cases   the 64 cases + TG2k0p2_256, TG2k0p8_256 (tg2_chain.all_cases((256,), (0.2, 0.8)):
                                     the same physics, IC, law, t0 = 1.2 and T_phys as the 64 cases; only N differs)
  lk_phys.GRIDS_SWEEP                (64, 256): lk_job.cases_of accepts grid 256
Everything else is the 64 chain's: case JSON = tg2_phys.case_json(256, kappa0) (dx = 1/256, dz = 4 dx), u(0) -> RK3
spin-up to t0 1.2 (cs_case.spinup_adaptive, resumable) -> h_RK3 = 0.9 x 2.51 / |lambda_max| at t0, W = round(T_phys /
h_RK3) -> cs_ltj reference (sfc smooth flux + 48 h_RK3 warm-up + RK3 reference: the HERM start).  The labels end in
_<N> (cost3d.grid_of's parse); tg2_chain's KAPPAS split (FIT / SELECT) is unchanged (0.2 and 0.8 are FIT).
Every child of the 256 job is launched as `sp_tg256_chain.py entry SCRIPT ARGS` or `... setup|spinsmoke ...`."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
TGD = os.path.join(S5, "big1_tgv2d_20261203")
LKD = os.path.join(S5, "lecoanet_kh2d")
for _d in (LKD, TGD):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import tg2_chain as TCH  # noqa: E402
import tg2_phys as TP  # noqa: E402
import lk_phys as PH  # noqa: E402
import lk_chain as LKC  # noqa: E402

GRID = 256
KAPPAS = (0.2, 0.8)
STATE = {"applied": False}


def labels():
    return [TP.label(GRID, k) for k in KAPPAS]


def apply():
    for _d in (LKD, TGD):                     # not at index 0 (lk_chain.entry overwrites sys.path[0])
        if _d not in sys.path[1:]:
            sys.path.insert(1, _d)
    TCH.apply()
    if STATE["applied"]:
        return STATE
    c0 = TCH.cases

    def cases():
        c = c0()
        c.update(TCH.all_cases((GRID,), KAPPAS))
        return c
    TCH.cases = cases                         # tg2_chain.is_lk reads its module global 'cases'
    LKC.cases = cases                         # lk_chain.case_of_label / cells_of / reg_cs_case read lk_chain's
    PH.GRIDS_SWEEP = tuple(sorted(set(PH.GRIDS_SWEEP) | {GRID}))
    STATE.update(applied=True, grid=GRID, kappas=list(KAPPAS), labels=labels())
    return STATE


def main(argv=None):
    apply()
    return LKC.main(argv)


if __name__ == "__main__":
    sys.exit(main())
