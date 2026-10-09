"""E10: select the heat preconditioner of the reuse step (e10_reuse.StepR resolves MHeat through its module global).
    install("cg1e-3")   production (no change)
    install(<e10_ab arm>)  Block A arms: cg1e-2, cg1e-1, it1, it2, it3
    install("l6c")      Lever 6 arm 6c: production L_kappa factor + one exact-L Richardson correction per factor
    install("l6a")      Lever 6 arm 6a: exact-L factor by FGMRES(10) to 1e-2, preconditioned by the L_kappa factor
The production step (e8_step.Step8) is never touched here, so baselines and shadow steps keep the production M.
Call after e10_gpu._jax_imports()."""
import e10_gpu as G


def install(prec):
    S6, R, jnp, C = G.S6, G.R, G.jnp, G.C
    if prec in (None, "cg1e-3"):
        return "production"
    if prec.startswith("l6"):
        import e10_lev6 as L6
        MH = L6.make_mheat(S6, jnp, C, C.K4)
        MH.arm = [a for a in L6.ARMS if a[0] == prec[1:]][0]
    else:
        import e10_ab as AB
        MH = AB.make_arm_mheat(S6, jnp, C)
        MH.arm = [a for a in AB.ARMS if a[0] == prec][0]
    R.MHeat = MH
    return MH.arm
