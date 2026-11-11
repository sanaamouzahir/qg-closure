"""grid_study.py -- spatial grid-convergence study of the three 3-D flows (resolution lane, Sanaa 11 Nov 2026).

One process = one (case, N, dt factor) run of ARK3 (integrators/baseline/ark3.py, ARS(3,4,3), heat linearly implicit,
L frozen at u_n) on the SAME semi-discrete operator family as the current comparison runs:
  JAX-Fluids residual of the P3 case setup (ctx16.make_ctx: e2_wrapper.build_residual + e6_core.Ops), reconstruction
  swapped to linear upwind-5 (E17 register_upwind5), positivity limiters as the setup file, and the SMOOTH Riemann flux
  of sfc.py (sfc.soft_flux: Rusanov with alpha = 0.5 (sqrt(u_L^2 + d^2) + c_L + sqrt(u_R^2 + d^2) + c_R)) with d = the
  number frozen in the 64^3 study's own reference record of the case (D_RECORD below; the same d at every N).
Start: the ANALYTIC t = 0 initial condition of the case at N^3 (the case file's lambdas evaluated by JAX-Fluids on the
N^3 cell centres), spun up by the same ARK3 to the study's start time t0, then over the study's window t0 -> T.
Low-q Taylor-Green: the Taylor-Green case with ONLY kappa0 -> 1.242 (ljc.tgc_case rule, the calibrated value).
Steps: constant dt per phase, dt_N = CFL_TARGET dx / SMAX_BOUND[case] rounded so both phases land exactly on t0 and T.
Guard: finiteness + admissibility (rho, p > 0) every GUARD_EVERY steps; on failure the last clean state and the first
bad one are dumped and the process exits 3.  Checkpoint (state + all samples so far) every CKPT_S seconds of wall and at
phase ends; a restart resumes bit for bit from it (preemptable partitions).
Samples every X steps (X chosen so there are ~N_SAMPLES over spin-up + window; also at t0, mid-window and T): scalar
diagnostics (diag_scalars) and spectra (diag_spectra).  Full fields at t = 0, t0, mid-window and T, each also restricted
by exact 2^m block averaging (finite-volume restriction of the conserved cell averages) to 64^3 and 128^3.
Population: every cell of the periodic unit box (no mask exists for these cases).

    <jax py> -B grid_study.py run --case TGV|TGC|KH --N 128 --out OUT [--dt-factor 1] [--max-steps K] [--nan-at K]
    python -B grid_study.py plan        (no jax: dt, steps, samples, sizes per case and N)
Exit 0 ok, 3 non-finite / inadmissible (dumped), 2 refused.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
# GS_TREE: the deployed S5 tree whose modules are reused unchanged (ORCD: ~/s5_trees/611337bb/<repo>); default = this tree
SI = os.environ.get("GS_TREE") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
EXP = os.path.join(SI, "experiments")
S5 = os.path.join(EXP, "S5_3d")
for _p in (SI, os.path.join(S5, "code"), os.path.join(S5, "smooth_flux_cmp", "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", EXP)

# the base experiments (E6 / E17 / X3 / P3 setups): INTEGRATORS_EXPERIMENTS, as the comparison jobs set it (ltj_body.sh:
# the main checkout's experiments/), else this tree's
P3 = os.path.join(os.environ.get("INTEGRATORS_EXPERIMENTS") or EXP, "P3_physics_variety", "cases")
TGV_DIR = os.path.join(P3, "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", "runs", "N64_t4.5", "setup")
KH_DIR = os.path.join(P3, "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6", "runs", "N64_t2.0", "setup")
# d of the smooth flux: the 64^3 study's own reference records (ORCD .../halves_fullT_vs_ark3_3d/reference/<case>.json,
# base dirs lean_two_jobs/work/run_ltj2/reference_start/{TGVL_64,KHr_64}, run_ltj1t/reference_start/TGC_64)
D_RECORD = {"TGV": 0.09821241365715326, "TGC": 0.09804319272044233, "KH": 0.13150288086955494}
CASES = {
    "TGV": dict(dir=TGV_DIR, case="case_TGV_k2_64.json", kappa0=None, t0=1.2, T=2.016032557, smax_bound=1.45,
                words="Taylor-Green vortex, high q (kappa0 0.05)", study_case="TGVL_64"),
    "TGC": dict(dir=TGV_DIR, case="case_TGV_k2_64.json", kappa0=1.242, t0=1.2, T=2.016027, smax_bound=1.45,
                words="Taylor-Green vortex, low q (conduction-dominated, kappa0 1.242)", study_case="TGC_64"),
    "KH": dict(dir=KH_DIR, case="case_KH_k2_64.json", kappa0=None, t0=1.6, T=2.367274944, smax_bound=2.15,
               words="Kelvin-Helmholtz shear layer (kappa0 3e-3)", study_case="KHr_64"),
}
CFL_TARGET = 0.4            # acoustic CFL of the constant step, against the case's bound on max(|v| + c) over the run
N_SAMPLES = 150
GUARD_EVERY = 25           # abort latency <= 25 steps after a NaN / Inf / rho, p <= 0 onset
CKPT_S = 600.0
RESTRICT_TO = (64, 128)
KH_DU, KH_TC, KH_TH = 1.0, 1.0, 4.0


class Refused(Exception):
    pass


def say(msg):
    print("[grid_study %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ pure rules (no jax)
def schedule(case, N, dt_factor=1.0):
    """constant steps landing exactly on t0 and T, NESTED across N: the step counts at N are the 32^3 counts x N/32
    (x 1/dt_factor), so every N has the SAME sample times and the same full-field times (window midpoint exact: the
    window count is even).  Base: dt_32 = CFL_TARGET (1/32) / SMAX_BOUND, n1 = ceil(t0/dt_32), n2 = ceil(window/dt_32)
    rounded up to even; sample every X_32 = round(n_32 / N_SAMPLES) base steps"""
    c = CASES[case]
    if N % 32:
        raise Refused("N must be a multiple of 32 (nested schedule), got %d" % N)
    r = (N // 32) / float(dt_factor)
    if abs(r - round(r)) > 1e-12:
        raise Refused("N/32 / dt_factor must be an integer")
    r = int(round(r))
    dt32 = CFL_TARGET * (1.0 / 32) / c["smax_bound"]
    b1 = int(math.ceil(c["t0"] / dt32 - 1e-9))
    b2 = int(math.ceil((c["T"] - c["t0"]) / dt32 - 1e-9))
    b2 += b2 % 2
    X32 = max(1, int(round((b1 + b2) / float(N_SAMPLES))))
    n1, n2, X = b1 * r, b2 * r, X32 * r
    mid = n1 + n2 // 2
    samples = sorted(set(list(range(0, n1 + n2 + 1, X)) + [0, n1, mid, n1 + n2]))
    return dict(dt_nominal=dt32 / r, n_spin=n1, dt_spin=c["t0"] / n1, n_win=n2, dt_win=(c["T"] - c["t0"]) / n2,
                n_total=n1 + n2, sample_every=X, samples=samples, n_samples=len(samples),
                full_fields={"t0_initial": 0, "spinup_end_t0": n1, "mid_window": mid, "window_end_T": n1 + n2})


def time_of(sch, k):
    c_t0 = sch["n_spin"] * sch["dt_spin"]
    return k * sch["dt_spin"] if k <= sch["n_spin"] else c_t0 + (k - sch["n_spin"]) * sch["dt_win"]


def sizes(N):
    st = 5 * N ** 3 * 8                              # one float64 conserved state
    restr = sum(5 * m ** 3 * 8 for m in RESTRICT_TO if m < N)
    return dict(state_bytes=st, full_dumps_bytes=4 * (st + restr), checkpoint_bytes=st)


def plan():
    out = {}
    for c in CASES:
        for N in (32, 64, 128, 256, 384, 512):
            s = schedule(c, N)
            out["%s_%d" % (c, N)] = dict({k: v for k, v in s.items() if k != "samples"}, **sizes(N))
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------ the operator
def build(case, N, work):
    """(cx, prob, info): ctx16 context at N on the case setup (TGC: kappa0 replaced), smooth flux installed and proven"""
    import copy
    import ctx16
    import sfc
    import jax
    import jax.numpy as jnp
    c = CASES[case]
    src_case = os.path.join(c["dir"], c["case"])
    src_num = os.path.join(c["dir"], "numerical_setup.json")
    if not os.path.exists(src_num):
        raise Refused("no numerical_setup.json in %s" % c["dir"])
    cj = json.load(open(src_case))
    if c["kappa0"] is not None:                      # ljc.tgc_case: ONLY the conductivity coefficient replaced
        cj = copy.deepcopy(cj)
        cj["material_properties"]["transport"]["thermal_conductivity"]["value"] = "lambda T: %r * T**3" % float(c["kappa0"])
    sd = os.path.join(work, "setup_%s" % case)
    os.makedirs(sd, exist_ok=True)
    json.dump(cj, open(os.path.join(sd, "case.json"), "w"), indent=1)
    with open(src_num, "rb") as a, open(os.path.join(sd, "numerical_setup.json"), "wb") as b:
        b.write(a.read())
    name = "GS_%s" % case
    ctx16.CASES16[name] = {"dir": sd, "case": "case.json", "family": "taylor_green", "name": c["words"]}
    cx = ctx16.make_ctx(name, N)
    u0 = cx.S.u
    pr0 = _Prob(cx, cx.norm_weights)
    f_b = pr0._f(u0)
    inst = sfc.install_smooth_flux(_Shim(cx, pr0), jax, jnp, D_RECORD[case], u0, verify=True)
    prob = _Prob(cx, cx.norm_weights)                # fresh object after the patch (jit caches cleared)
    f_a = prob._f(u0)
    df = float(jnp.linalg.norm(f_a - f_b) / jnp.linalg.norm(f_b))
    if not df > 1e-10:
        raise Refused("smooth flux not active in the problem's f (rel change %.3g)" % df)
    info = dict(case=case, words=c["words"], N=N, kappa=cj["material_properties"]["transport"]["thermal_conductivity"],
                mu=cj["material_properties"]["transport"]["dynamic_viscosity"], d=D_RECORD[case],
                flux=inst, rel_change_f_smooth_vs_stock_at_u0=df, h_rk3_closed_over=float(cx.S.h_rk3),
                recon=cx.recon_info, case_file_sha256=sha_file(os.path.join(sd, "case.json")),
                numerical_setup_sha256=sha_file(src_num), source_case=src_case)
    return cx, prob, info


class _Shim:
    """the attributes sfc.install_smooth_flux reads (case.cx, case.prob)"""

    def __init__(self, cx, prob):
        self.cx, self.prob = cx, prob


def _Prob(cx, w):
    """integrators.rhs.jaxfluids_heat.Prob3D without the nested-JVP Hessian compile (ARK3 never calls hvp; at 256^3 the
    nested tangent alone would cost a large share of the GPU)"""
    from integrators.rhs import jaxfluids_heat as JH

    class P(JH.Prob3D):
        def __init__(self, cx, w):
            import jax
            import jax.numpy as jnp
            self.jax, self.jnp, self.xp = jax, jnp, jnp
            self.cx, self.ops, self.w = cx, cx.ops, w
            self._f, self._jC, self._jG = cx.ops._f, cx.ops._jC, cx.ops._jG
            self._dot = jax.jit(lambda a, b, ww: jnp.sum((ww * ww) * jnp.real(a) * jnp.real(b)))
            g = float(cx.gas[0])

            def adm(u):
                rho = u[0]
                p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
                return jnp.all(jnp.isfinite(u)) & jnp.all(rho > 0.0) & jnp.all(p > 0.0)
            self._adm = jax.jit(adm)
            self.hess_mode, self.hess_err, self._hv = "not built (ARK3 run)", None, None
            self.solves, self.n_heat_jvp_in_solves = [], 0
    return P(cx, w)


# ------------------------------------------------------------------------------------------------ diagnostics
def make_diag(cx, case, N):
    """(scalars(u, dt, f_u) -> dict of jnp scalars, spectra(u) -> dict of jnp arrays), both jitted"""
    import jax
    import jax.numpy as jnp
    g, R = float(cx.gas[0]), float(cx.gas[1])
    cv, cp = R / (g - 1.0), g * R / (g - 1.0)
    cj = cx.S.case
    mu = float(cj["material_properties"]["transport"]["dynamic_viscosity"]["value"])
    ks = cj["material_properties"]["transport"]["thermal_conductivity"]["value"]
    kappa0 = float(ks.split(":")[1].split("*")[0])
    dx = 1.0 / N

    def ddx(a, ax):                                   # 2nd-order central, periodic (the P3 diagnostics convention)
        return (jnp.roll(a, -1, axis=ax) - jnp.roll(a, 1, axis=ax)) / (2.0 * dx)

    def prim(u):
        rho = u[0]
        v = u[1:4] / rho
        p = (g - 1.0) * (u[4] - 0.5 * rho * jnp.sum(v * v, axis=0))
        T = p / (rho * R)
        return rho, v, p, T

    def scalars(u, dt, fu):
        rho, v, p, T = prim(u)
        c = jnp.sqrt(g * p / rho)
        vm = jnp.sqrt(jnp.sum(v * v, axis=0))
        G = [[ddx(v[i], j) for j in range(3)] for i in range(3)]
        th = G[0][0] + G[1][1] + G[2][2]
        om = jnp.stack([G[2][1] - G[1][2], G[0][2] - G[2][0], G[1][0] - G[0][1]])
        SS = sum((0.5 * (G[i][j] + G[j][i])) ** 2 for i in range(3) for j in range(3))
        eps_v = jnp.mean(mu * (2.0 * SS - (2.0 / 3.0) * th * th))
        pdil = jnp.mean(p * th)
        dEk = jnp.mean(jnp.sum(v * fu[1:4], axis=0) - 0.5 * vm * vm * fu[0])   # exact semi-discrete dE_kin/dt
        kap = kappa0 * T ** 3
        gT = jnp.stack([ddx(T, j) for j in range(3)])
        q = kap * jnp.sqrt(jnp.sum(gT * gT, axis=0))
        a_cp, a_cv = kap / (rho * cp), kap / (rho * cv)
        vrms = jnp.sqrt(jnp.mean(vm * vm))
        Tm = jnp.mean(T)
        Trms = jnp.sqrt(jnp.mean((T - Tm) ** 2))
        gTrms = jnp.sqrt(jnp.mean(jnp.sum(gT * gT, axis=0)))
        kmean, rmean, cmean = jnp.mean(kap), jnp.mean(rho), jnp.mean(c)
        pe_cell = vm * dx / a_cp
        s_ent = cv * jnp.log(p / rho ** g)                       # specific entropy (up to a constant)
        om2 = jnp.sum(om * om, axis=0)
        gnorm = jnp.sqrt(sum(G[i][j] ** 2 for i in range(3) for j in range(3)))
        dEtot = jnp.mean(fu[4])                                  # = 0 up to round-off (periodic, no source): identity
        extra = dict(dEtot_dt=dEtot, dEth_dt=dEtot - dEk, dilatation_rms=jnp.sqrt(jnp.mean(th * th)),
                     dilatation_max=jnp.max(jnp.abs(th)), vorticity_max=jnp.sqrt(jnp.max(om2)),
                     grad_v_rms=jnp.sqrt(jnp.mean(gnorm ** 2)), grad_v_max=jnp.max(gnorm),
                     p_mean=jnp.mean(p), p_rms=jnp.sqrt(jnp.mean((p - jnp.mean(p)) ** 2)), p_max=jnp.max(p),
                     entropy_mean=jnp.mean(s_ent), entropy_rms=jnp.sqrt(jnp.mean((s_ent - jnp.mean(s_ent)) ** 2)),
                     entropy_min=jnp.min(s_ent), entropy_max=jnp.max(s_ent),
                     rho_mean=rmean, rho_rms=jnp.sqrt(jnp.mean((rho - rmean) ** 2)),
                     u_rms=jnp.sqrt(jnp.mean(v[0] ** 2)), v_rms_comp=jnp.sqrt(jnp.mean(v[1] ** 2)),
                     w_rms=jnp.sqrt(jnp.mean(v[2] ** 2)), v_mean_x=jnp.mean(v[0]), v_mean_y=jnp.mean(v[1]),
                     v_mean_z=jnp.mean(v[2]), speed_min=jnp.min(vm), speed_mean=jnp.mean(vm),
                     kappa_min=jnp.min(kap), Pe_cell_min=jnp.min(pe_cell), grad_T_rms=gTrms, grad_T_max=jnp.max(
                         jnp.sqrt(jnp.sum(gT * gT, axis=0))), mach_mean=jnp.mean(vm / c))
        out = dict(extra, E_kin=jnp.mean(0.5 * rho * vm * vm), E_th=jnp.mean(p / (g - 1.0)), E_tot=jnp.mean(u[4]),
                   mass=jnp.mean(rho), enstrophy=jnp.mean(jnp.sum(om * om, axis=0)), eps_visc=eps_v, p_dilatation=pdil,
                   dEkin_dt=dEk, eps_num=pdil - eps_v - dEk, eps_num_simple=-dEk - eps_v,
                   numerical_share=(pdil - eps_v - dEk) / jnp.maximum(pdil - dEk, 1e-300),
                   numerical_share_simple=(-dEk - eps_v) / jnp.maximum(-dEk, 1e-300),
                   v_rms=vrms, v_max=jnp.max(vm),
                   T_min=jnp.min(T), T_max=jnp.max(T), T_mean=Tm, T_rms=Trms, rho_min=jnp.min(rho), rho_max=jnp.max(rho),
                   p_min=jnp.min(p), mach_max=jnp.max(vm / c), c_mean=cmean,
                   heat_flux_mean=jnp.mean(q), heat_flux_max=jnp.max(q), kappa_mean=kmean, kappa_max=jnp.max(kap),
                   alpha_cp_mean=jnp.mean(a_cp), alpha_cv_max=jnp.max(a_cv),
                   Pe_cell_max=jnp.max(pe_cell), Pe_cell_mean=jnp.mean(pe_cell),
                   Pe_global=vrms * 1.0 * rmean * cp / kmean,
                   Pe_local_gradlength=vrms * (Trms / jnp.maximum(gTrms, 1e-300)) * rmean * cp / kmean,
                   Re_global=rmean * vrms * 1.0 / mu, Ma_global=vrms / cmean, Pr=mu * cp / kmean,
                   cfl_acoustic=jnp.max(vm + c) * dt / dx, cfl_advective=jnp.max(vm) * dt / dx,
                   cfl_thermal_cv_3d=3.0 * jnp.max(a_cv) * dt / dx ** 2,
                   cfl_viscous_3d=3.0 * jnp.max(mu / rho) * dt / dx ** 2)
        if case == "KH":
            ub = jnp.mean(v[0], axis=(0, 2))                      # <u>(y), averaged over x and z
            Tb = jnp.mean(T, axis=(0, 2))
            sT = (Tb - KH_TC) / (KH_TH - KH_TC)
            out["theta_momentum"] = jnp.sum(0.25 - (ub / KH_DU) ** 2) * dx / 2.0                # P3 diagnostics
            out["theta_thermal"] = jnp.sum((Tb - KH_TC) * (KH_TH - Tb)) / (KH_TH - KH_TC) ** 2 * dx / 2.0
            dub = jnp.abs((jnp.roll(ub, -1) - jnp.roll(ub, 1)) / (2.0 * dx))
            h = N // 2
            out["delta_vorticity_lower"] = KH_DU / jnp.max(dub[:h])
            out["delta_vorticity_upper"] = KH_DU / jnp.max(dub[h:])
            out["mixing_width_T_10_90"] = jnp.sum((sT > 0.1) & (sT < 0.9)) * dx / 2.0
            out["v_rms_transverse"] = jnp.sqrt(jnp.mean(v[1] ** 2))
            out["cells_across_layer_vorticity"] = 0.5 * (out["delta_vorticity_lower"] + out["delta_vorticity_upper"]) / dx
            out["cells_across_layer_momentum"] = out["theta_momentum"] / dx
            out["cells_across_layer_mixing"] = out["mixing_width_T_10_90"] / dx
        return out

    k1 = jnp.fft.fftfreq(N, 1.0 / N)
    KX, KY, KZ = jnp.meshgrid(k1, k1, k1, indexing="ij")
    shell = jnp.rint(jnp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)).astype(jnp.int32).ravel()
    nb = int(math.ceil(math.sqrt(3.0) * N / 2.0)) + 2
    jy = [int(round(0.25 * N - 0.5)), int(round(0.75 * N - 0.5))]          # the cell rows nearest the two layers

    def sh(e):
        return jnp.zeros(nb).at[shell].add(e.ravel())

    pe_edges = jnp.linspace(-4.0, 3.0, 57)                 # log10 cell Peclet bins (0.125 decades)
    pe_loc_edges = jnp.linspace(-4.0, 6.0, 81)             # log10 local Peclet bins

    def spectra(u):
        rho, v, p, T = prim(u)
        kap = kappa0 * T ** 3
        pe = jnp.sqrt(jnp.sum(v * v, axis=0)) * dx * rho * cp / kap
        lpe = jnp.log10(jnp.maximum(pe, 1e-300)).ravel()
        idx = jnp.clip(jnp.searchsorted(pe_edges, lpe) - 1, 0, pe_edges.size - 2)
        uh = jnp.fft.fftn(v, axes=(1, 2, 3)) / N ** 3
        wh = jnp.fft.fftn(jnp.sqrt(rho)[None] * v, axes=(1, 2, 3)) / N ** 3
        Th = jnp.fft.fftn(T - jnp.mean(T)) / N ** 3
        rh = jnp.fft.fftn(rho - jnp.mean(rho)) / N ** 3
        kk2 = (2.0 * math.pi) ** 2 * (KX ** 2 + KY ** 2 + KZ ** 2)
        Eu_cells = 0.5 * jnp.sum(jnp.abs(uh) ** 2, axis=0)
        gT = jnp.stack([(jnp.roll(T, -1, axis=j) - jnp.roll(T, 1, axis=j)) / (2.0 * dx) for j in range(3)])
        lpe_loc = jnp.log10(jnp.maximum(jnp.sqrt(jnp.sum(v * v, axis=0)) * (jnp.max(T) - jnp.min(T)) /
                                        jnp.maximum(jnp.sqrt(jnp.sum(gT * gT, axis=0)), 1e-300) * rho * cp / kap,
                                        1e-300)).ravel()
        il = jnp.clip(jnp.searchsorted(pe_loc_edges, lpe_loc) - 1, 0, pe_loc_edges.size - 2)
        G = [[(jnp.roll(v[i], -1, axis=j) - jnp.roll(v[i], 1, axis=j)) / (2.0 * dx) for j in range(3)] for i in range(3)]
        th = G[0][0] + G[1][1] + G[2][2]
        omm = jnp.sqrt((G[2][1] - G[1][2]) ** 2 + (G[0][2] - G[2][0]) ** 2 + (G[1][0] - G[0][1]) ** 2)

        def pdf(x, lo, hi, nbin=80):
            e = jnp.linspace(lo, hi, nbin + 1)
            i = jnp.clip(jnp.searchsorted(e, x.ravel()) - 1, 0, nbin - 1)
            return jnp.zeros(nbin).at[i].add(1.0) / x.size
        sc_g = jnp.sqrt(jnp.mean(G[0][0] ** 2))
        out = dict(E_u=sh(Eu_cells), enstrophy_spectrum=sh(2.0 * kk2 * Eu_cells),
                   E_uu=sh(0.5 * jnp.abs(uh[0]) ** 2), E_vv=sh(0.5 * jnp.abs(uh[1]) ** 2), E_ww=sh(0.5 * jnp.abs(uh[2]) ** 2),
                   E_dilatational=sh(0.5 * jnp.abs(jnp.fft.fftn(th) / N ** 3) ** 2),
                   Pe_local_hist=jnp.zeros(pe_loc_edges.size - 1).at[il].add(1.0) / lpe_loc.size,
                   pdf_dudx_norm=pdf(G[0][0] / sc_g, -15.0, 15.0), pdf_dvdx_norm=pdf(G[1][0] / sc_g, -15.0, 15.0),
                   pdf_vorticity_mag_norm=pdf(omm / jnp.sqrt(jnp.mean(omm ** 2)), 0.0, 10.0),
                   pdf_dilatation_norm=pdf(th / jnp.maximum(jnp.sqrt(jnp.mean(th ** 2)), 1e-300), -15.0, 15.0),
                   pdf_T=pdf(T, 0.5, 4.5), pdf_rho=pdf(rho, 0.0, 2.5), pdf_mach=pdf(jnp.sqrt(jnp.sum(v * v, axis=0)) /
                                                                                   jnp.sqrt(g * p / rho), 0.0, 1.5),
                   norm_scale_dudx=sc_g, E_sqrtrho_u=sh(0.5 * jnp.sum(jnp.abs(wh) ** 2, axis=0)),
                   E_T=sh(0.5 * jnp.abs(Th) ** 2), E_rho=sh(0.5 * jnp.abs(rh) ** 2),
                   Pe_cell_hist=jnp.zeros(pe_edges.size - 1).at[idx].add(1.0) / lpe.size)
        if case == "KH":
            for lab, j in zip(("y025", "y075"), jy):
                for nm, fld in (("u", v[0]), ("v", v[1]), ("w", v[2]), ("T", T)):
                    line = fld[:, j, :]                                      # (x, z) at the layer row
                    a = jnp.fft.rfft(line - jnp.mean(line, axis=0, keepdims=True), axis=0) / N
                    out["E1x_%s_%s" % (nm, lab)] = jnp.mean(jnp.abs(a) ** 2, axis=1)
        return out
    meta = dict(k_phys_shell=(2.0 * math.pi / 1.0) * jnp.arange(nb), k_phys_1d=(2.0 * math.pi / 1.0) * jnp.arange(N // 2 + 1),
                log10_Pe_cell_edges=pe_edges, log10_Pe_local_edges=pe_loc_edges,
                pdf_edges_grad=jnp.linspace(-15.0, 15.0, 81), pdf_edges_vort=jnp.linspace(0.0, 10.0, 81),
                pdf_edges_T=jnp.linspace(0.5, 4.5, 81), pdf_edges_rho=jnp.linspace(0.0, 2.5, 81),
                pdf_edges_mach=jnp.linspace(0.0, 1.5, 81), L_box=1.0, kh_layer_rows=jnp.asarray(jy))
    return jax.jit(scalars), jax.jit(spectra), meta


def restrict(u, m):
    """exact finite-volume restriction of conserved cell averages (5, N, N, N) -> (5, m, m, m) by block means; works on
    device (jnp) or host (np) arrays without leaving the device"""
    N = u.shape[-1]
    r = N // m
    assert r * m == N
    return u.reshape(5, m, r, m, r, m, r).mean(axis=(2, 4, 6))


# ------------------------------------------------------------------------------------------------ the run
def run(a):
    """GPU use: the state, every diagnostic and every spectrum stay on the device (jitted reductions, jnp FFT); at a sample
    the reduced arrays (scalars, spectra, pdfs; and the 4 full fields + their on-device restrictions) are handed to ONE
    background writer thread that does the device->host copy and the file I/O.  No per-step host sync from this driver:
    the guard is one boolean every GUARD_EVERY steps; each sample syncs once (also used for the timing profile).
    (ARK3 itself is the comparator code, unchanged: its shifted solves are host-driven GMRES, so the host syncs inside the
    solver are the comparator's own and identical to the time study's.)"""
    import concurrent.futures as cf
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.baseline import ark3 as A3
    assert jax.config.read("jax_enable_x64"), "float64 required"
    case, N = a.case, int(a.N)
    tag = "%s_N%d_dtx%s" % (case, N, ("%g" % a.dt_factor).replace(".", "p"))
    out = os.path.join(a.out, tag)
    work = os.path.join(out, "work")
    os.makedirs(work, exist_ok=True)
    sch = schedule(case, N, a.dt_factor)
    t_wall0 = time.perf_counter()
    cx, prob, info = build(case, N, work)
    info.update(schedule={k: v for k, v in sch.items() if k != "samples"}, samples=sch["samples"],
                code_sha256=sha_file(__file__), commit=os.environ.get("GS_COMMIT"), device=str(jax.devices()[0]), tag=tag,
                env={k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION",
                                                      "XLA_FLAGS", "S5_SOLVE_TOL", "GS_TREE", "SLURM_JOB_ID",
                                                      "INTEGRATORS_EXPERIMENTS", "GS_MAIN_COMMIT")},
                rules=dict(dt="nested: 32^3 counts x N/32; dt_32 = %g (1/32) / %g, landing on t0 and T" % (
                    CFL_TARGET, CASES[case]["smax_bound"]),
                    start="analytic t = 0 initial condition at N^3, spun up by the same ARK3 to t0",
                    restriction="2^m block means of the conserved variables (exact FV restriction), on device"))
    json.dump(info, open(os.path.join(out, "run_info.json"), "w"), indent=1, default=str)
    scal, spec, smeta = make_diag(cx, case, N)
    sc = A3.ARK3(prob)
    ck_u, ck_j = os.path.join(work, "ckpt.npy"), os.path.join(work, "ckpt.json")
    k, u, rows, specs, solve_its = 0, cx.S.u, [], {}, []
    if os.path.exists(ck_j) and os.path.exists(ck_u):
        ck = json.load(open(ck_j))
        if ck.get("sha256") == sha_file(ck_u) and ck.get("schedule_key") == [sch["n_spin"], sch["n_win"], sch["dt_spin"],
                                                                               sch["dt_win"]]:
            k, u = int(ck["k"]), jnp.asarray(np.load(ck_u))
            rows, solve_its = ck["rows"], ck.get("solve_its", [])
            sz = np.load(os.path.join(work, "ckpt_spectra.npz"))
            specs = {kk: list(sz[kk]) for kk in sz.files}
            say("resumed at step %d of %d" % (k, sch["n_total"]))
    samp = set(sch["samples"])
    full = {v: kname for kname, v in sch["full_fields"].items()}
    writer = cf.ThreadPoolExecutor(max_workers=1)
    pending = []
    prof = dict(diag_sync_s=0.0, n_diag=0, step_s=0.0, steps=0, compile_first_step_s=None, ckpt_s=0.0)

    def _write(kk, t_k, dt, sdev, pdev, fdev, wall):
        s = {n: float(v) for n, v in jax.device_get(sdev).items()}
        s.update(step=kk, t=t_k, dt=dt, wall_s=wall, phase="spin-up" if kk < sch["n_spin"] else "window")
        rows.append(s)
        for n, v in jax.device_get(pdev).items():
            specs.setdefault(n, []).append(np.asarray(v))
        for fname, arr in fdev.items():
            np.save(os.path.join(out, fname), np.asarray(jax.device_get(arr)))
        return kk

    def record(kk, uu):
        dt = sch["dt_spin"] if kk < sch["n_spin"] else sch["dt_win"]
        t1 = time.perf_counter()
        sdev = scal(uu, dt, prob._f(uu))
        pdev = spec(uu)
        fdev = {}
        if kk in full:
            fdev["field_%s_N%d.npy" % (full[kk], N)] = uu
            for m in RESTRICT_TO:
                if m < N:
                    fdev["field_%s_restricted%d.npy" % (full[kk], m)] = restrict(uu, m)
        jax.block_until_ready((sdev, pdev))
        prof["diag_sync_s"] += time.perf_counter() - t1
        prof["n_diag"] += 1
        pending.append(writer.submit(_write, kk, time_of(sch, kk), dt, sdev, pdev, fdev, time.perf_counter() - t_wall0))

    def drain():
        while pending:
            pending.pop(0).result()                      # re-raises a writer error here

    def checkpoint():
        drain()
        t1 = time.perf_counter()
        np.save(ck_u + ".tmp.npy", np.asarray(jax.device_get(u)))
        np.savez(os.path.join(work, "ckpt_spectra.tmp.npz"), **{n: np.asarray(v) for n, v in specs.items()})
        os.replace(os.path.join(work, "ckpt_spectra.tmp.npz"), os.path.join(work, "ckpt_spectra.npz"))
        os.replace(ck_u + ".tmp.npy", ck_u)
        json.dump(dict(k=k, sha256=sha_file(ck_u), rows=rows, solve_its=solve_its,
                       schedule_key=[sch["n_spin"], sch["n_win"], sch["dt_spin"], sch["dt_win"]]), open(ck_j + ".tmp", "w"))
        os.replace(ck_j + ".tmp", ck_j)
        prof["ckpt_s"] += time.perf_counter() - t1

    if k == 0 and not rows:
        record(0, u)
    n_end = sch["n_total"] if a.max_steps is None else min(sch["n_total"], k + int(a.max_steps))
    status, clean, kc = "ok", u, k
    last_ck = t_seg = time.perf_counter()
    seg_steps, first = 0, True
    while k < n_end:
        dt = sch["dt_spin"] if k < sch["n_spin"] else sch["dt_win"]
        u = sc.step(u, time_of(sch, k), dt)
        k += 1
        seg_steps += 1
        if a.nan_at is not None and k == int(a.nan_at):            # smoke test of the guard only
            u = u.at[0, 0, 0, 0].set(jnp.nan)
        if first:                                                   # the compile step, timed apart
            jax.block_until_ready(u)
            prof["compile_first_step_s"] = time.perf_counter() - t_seg
            t_seg, seg_steps, first = time.perf_counter(), 0, False
        if k % GUARD_EVERY == 0 or k in samp or k == n_end:
            if not bool(prob._adm(u)):                              # one host sync per GUARD_EVERY steps
                drain()
                np.save(os.path.join(out, "last_clean_step%07d.npy" % kc), np.asarray(jax.device_get(clean)))
                np.save(os.path.join(out, "first_bad_step%07d.npy" % k), np.asarray(jax.device_get(u)))
                status = "nonfinite_or_inadmissible at step %d (last clean %d, t %.6f)" % (k, kc, time_of(sch, kc))
                say("GUARD: " + status)
                break
            clean, kc = u, k
        if k in samp:
            jax.block_until_ready(u)
            prof["step_s"] += time.perf_counter() - t_seg
            prof["steps"] += seg_steps
            solve_its.extend(int(r["vcycles"]) for r in prob.take() if isinstance(r, dict) and "vcycles" in r)
            record(k, u)
            t_seg, seg_steps = time.perf_counter(), 0
            if prof["n_diag"] % 10 == 0:
                say("step %d/%d t %.4f wall %.0f s, step %.3f s, diag %.3f s/sample" % (
                    k, sch["n_total"], time_of(sch, k), time.perf_counter() - t_wall0,
                    prof["step_s"] / max(1, prof["steps"]), prof["diag_sync_s"] / max(1, prof["n_diag"])))
        if time.perf_counter() - last_ck > CKPT_S or k in (sch["n_spin"], n_end):
            t1 = time.perf_counter()
            checkpoint()
            last_ck = time.perf_counter()
            t_seg += last_ck - t1                                   # checkpoint wall excluded from the step time
    drain()
    writer.shutdown(wait=True)
    solve_its.extend(int(r["vcycles"]) for r in prob.take() if isinstance(r, dict) and "vcycles" in r)
    wall = time.perf_counter() - t_wall0
    st = prof["step_s"] / prof["steps"] if prof["steps"] else None
    dg = prof["diag_sync_s"] / prof["n_diag"] if prof["n_diag"] else None
    res = dict(status=status, steps_done=k, n_total=sch["n_total"], complete=(k == sch["n_total"] and status == "ok"),
               wall_s=wall, solver_counters=sc.c,
               profile=dict(prof, step_mean_s=st, diag_per_sample_s=dg, sample_every=sch["sample_every"],
                            diag_overhead_pct=(100.0 * dg / (st * sch["sample_every"]) if st and dg else None),
                            projected_full_run_s=(st * sch["n_total"] + dg * sch["n_samples"] if st and dg else None)),
               gmres_iters_per_solve=_solve_stats(solve_its))
    try:
        ms = jax.devices()[0].memory_stats() or {}
        res["peak_mem_GB"] = ms.get("peak_bytes_in_use", 0) / 1e9
        res["bytes_limit_GB"] = ms.get("bytes_limit", 0) / 1e9
    except Exception:                                   # noqa: BLE001 (no memory stats on CPU)
        res["peak_mem_GB"] = None
    json.dump(rows, open(os.path.join(out, "scalars.json"), "w"))
    np.savez(os.path.join(out, "spectra.npz"), steps=np.array([r["step"] for r in rows]),
             t=np.array([r["t"] for r in rows]), **{"meta_" + n: np.asarray(v) for n, v in smeta.items()},
             **{n: np.asarray(v) for n, v in specs.items()})
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1, default=str)
    say("END %s: %s, %d/%d steps, wall %.0f s, step %s s, diag overhead %s %%, peak %s GB" % (
        tag, status, k, sch["n_total"], wall, st, res["profile"]["diag_overhead_pct"], res["peak_mem_GB"]))
    return 0 if status == "ok" else 3


def _solve_stats(its):
    its = sorted(its)
    if not its:
        return None
    return dict(n=len(its), median=its[len(its) // 2], max=its[-1], mean=sum(its) / len(its))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--case", required=True, choices=sorted(CASES))
    r.add_argument("--N", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--dt-factor", type=float, default=1.0)
    r.add_argument("--max-steps", type=int, default=None)
    r.add_argument("--nan-at", type=int, default=None)
    sub.add_parser("plan")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        plan()
        return 0
    import sfc  # noqa: F401  FIRST: its chain (foc -> lowq -> hfa -> a3c -> c3d -> s5_run) sets the XLA flags and
    #                          S5_SOLVE_TOL and asserts jax is not yet imported, exactly as in the comparison runs
    import jax
    jax.config.update("jax_enable_x64", True)
    try:
        return run(a)
    except Refused as ex:
        say("REFUSED: %s" % ex)
        return 2


if __name__ == "__main__":
    sys.exit(main())
