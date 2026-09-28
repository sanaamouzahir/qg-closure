"""E3 common: paths, case registry, and the ONE implementation of every E3 metric (L009).

Pure python + numpy (no jax): importable on the ORCD login node and in CPU jobs.

Layout (E3_SPEC.md), E3 root = experiments/E3_step_size_resolution/:
  spec/ code/ setup/<case>/plan.json  runs/<case>/<ladder_run>/{setup,output,tables,logs}
  results/{ladder.csv, norms.csv, h_acc.csv, checks.json}  plots/{png,pdf,json}  report/
Archived run folders under experiments/P1_*/P2_*/E1_*/cost_step_count_run_stats are READ-ONLY inputs.

Definitions (every number carries its population, L001):
  populations (built from the REFERENCE run at each output time, applied identically to every rung):
    blast cases:   shell   = cells with |r - R_s| <= W_SHELL*dx, R_s = the radius of max(-d<p>/dr) of the
                             shell-averaged pressure (bins of width dx, r measured from the box centre, r < 0.5);
                   core    = (T > 0.5 max T) minus shell;
                   ambient = everything that is neither core nor shell;   full = all cells.
                   (core, shell, ambient) is a partition of the box.
    hotspot cases: hot = T > 0.5 max T, rest = complement, full.
    turbulence:    full only.
  fields: rho, mom (vector: sum of the three momentum components squared), E, T (= p/(rho R)).
  norms:  rms_P(x) = sqrt(sum_{cells in P} |x|^2 / n_P);  linf_P(x) = max_{P} |x|.
"""
import csv
import glob
import hashlib
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))           # .../E3_step_size_resolution/code
E3 = os.path.dirname(HERE)
EXPERIMENTS = os.path.dirname(E3)
ROOT = os.path.dirname(EXPERIMENTS)
E1_CODE = os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "code")
E2_CODE = os.path.join(EXPERIMENTS, "cost_step_count_run_stats", "code")
FAMILY_DIR = {"P2": os.path.join(EXPERIMENTS, "P2_point_explosion", "cases"),
              "P1": os.path.join(EXPERIMENTS, "P1_hotspots_thermal_wave", "cases"),
              "P3": os.path.join(EXPERIMENTS, "P3_physics_variety", "cases")}

W_SHELL = 3                 # shock-shell half width in cells
CORE_FRAC = 0.5             # hot core: T > CORE_FRAC * max T
LADDER_M = (1, 2, 4, 8)     # rung m has dt = dt0 / m; m = 8 is the reference
M_REF = 8
S1, S2 = 8, 4               # FD stencil spacings in reference steps (S1*dt_ref = dt0, S2*dt_ref = dt0/2)
FD_SPACINGS = (1, 2, 4, 8, 16, 32, 64)   # all stored FD spacings (reference steps): round-off/truncation plateau
FD_OFFS = tuple(range(-3, 4))
LOCAL_M = (1, 2, 4)         # one-step local-error tests from the reference state with h = dt0/m
# reference-run step offsets saved around every output step n_k (7-node FD stencils at every spacing in
# FD_SPACINGS + local-test targets).  Offsets with n_k + off <= 0 are not stored (early outputs, long spacings).
REF_OFFSETS = tuple(sorted({S * j for S in FD_SPACINGS for j in FD_OFFS} | {M_REF // m for m in LOCAL_M}))
FIELDS = ("rho", "mom", "E", "T")

# Case registry.  lane = the <lane> in the archived case_<lane>_<N>.json; pops = population family.
CASES = {
    "Q1": dict(family="P2", case="blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3", lane="Q1",
               run64="N64_t1.2", run128="N128_t1.2", heater=True, pops="blast", role="core"),
    "K1": dict(family="P2", case="blast_g1.667_kappa0.216T1_mu1e-6_T01e-3", lane="K1",
               run64="N64_t1.2", run128="N128_t1.2", heater=False, pops="blast", role="core"),
    "G125": dict(family="P2", case="blast_g1.25_kappa0.216T3_mu1e-6_T01e-3", lane="C3_g125",
                 run64="N64_t1.2", run128="N128_t1.2", heater=False, pops="blast", role="core"),
    "S": dict(family="P2", case="blast_g1.667_kappa0_mu1e-6_T01e-3", lane="S",
              run64="N64_t1.2", run128="N128_t1.2", heater=False, pops="blast", role="contrast"),
    # heater-free twin of Q1 (coordinator 2026-09-27: heater-coupling test)
    "C3b": dict(family="P2", case="blast_g1.667_kappa0.216T3_mu1e-6_T01e-3", lane="C3_mu1em6",
                run64="N64_t1.2", run128="N128_t1.2", heater=False, pops="blast", role="contrast"),
    # same case, restart ladder forced onto the FROM-IC base step dt0 (not dt0_K), to match Q1's step regime;
    # its reference run is the C3b reference (symlinked runs/C3bp/N64_m8ref -> runs/C3b/N64_m8ref)
    "C3bp": dict(family="P2", case="blast_g1.667_kappa0.216T3_mu1e-6_T01e-3", lane="C3_mu1em6",
                 run64="N64_t1.2", run128="N128_t1.2", heater=False, pops="blast", role="contrast", same_base=True),
    "K0": dict(family="P2", case="blast_g1.667_kappa0.216const_mu1e-6_T01e-3", lane="K0",
               run64="N64_t1.2", run128=None, heater=False, pops="blast", role="contrast"),
    "C3v": dict(family="P2", case="blast_g1.667_kappa0.216T3_mu1.008e-1_T01e-3", lane="C3",
                run64="N64_t1.2", run128=None, heater=False, pops="blast", role="contrast"),
    "P1": dict(family="P1", case="hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7",
               lane="thermal_wave_pilot_k0", run64="N64_t2.0", run128="N128_t2.0", heater=False,
               pops="hotspots", role="contrast"),
    # P3 cases that passed their 128^3 grid test (coordinator 2026-09-26).  windows: time windows reported
    # separately (TGV: pre-transition t <= 1.8 where the 64/128 enstrophy difference is < 0.2, post t >= 3.0 after
    # the enstrophy peak; KH: pre-roll-up t <= 0.3, post t >= 0.5, from the P3 compare_grid tables).
    "TGV": dict(family="P3", case="TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", lane="TGV_k2", run64="N64_t4.5",
                run128="N128_t4.5", heater=False, pops="full", role="P3",
                windows={"pre": (0.0, 1.8), "post": (3.0, 4.5)}),
    "KH": dict(family="P3", case="KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6", lane="KH_k2", run64="N64_t2.0",
               run128="N128_t2.0", heater=False, pops="hotspots", role="P3",
               windows={"pre": (0.0, 0.3), "post": (0.5, 2.0)}),
    "SLAB": dict(family="P3", case="SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6", lane="SLABp_k2",
                 run64="N64_t0.72", run128="N128_t0.72", heater=False, pops="slab", role="P3"),
    # T1: the E1/E2 HIT case (E1 setup/case_hit.json at N cells, TGV WENO numerics num_weno.json, no limiters),
    # from its IC over a short window; no archived adaptive run -> e3_adaptive.py writes setup/T1/tables/steps.csv
    "T1": dict(family="E1", case=None, lane=None, run64=None, run128=None, heater=False, pops="full",
               role="contrast", case_json_src=os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "setup", "case_hit.json"),
               num_json_src=os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "setup", "num_weno.json"),
               t_end=1.0, out_dt=0.05, own_adaptive=True),
}


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def case_run_dir(cid, which="run64"):
    c = CASES[cid]
    if c.get("own_adaptive") and which == "run64":
        return os.path.join(E3, "setup", cid)          # e3_adaptive.py's own adaptive log lives here (tables/)
    r = c[which]
    return None if r is None else os.path.join(FAMILY_DIR[c["family"]], c["case"], "runs", r)


def case_json_path(cid, N):
    c = CASES[cid]
    if "case_json_src" in c:
        return c["case_json_src"]                      # cells set to N by e3_plan / e3_adaptive (make_case_setup)
    return os.path.join(case_run_dir(cid), "setup", "case_%s_%d.json" % (c["lane"], N))


def num_json_path(cid):
    if "num_json_src" in CASES[cid]:
        return CASES[cid]["num_json_src"]
    return os.path.join(case_run_dir(cid), "setup", "numerical_setup.json")


def plan_path(cid, tag=""):
    return os.path.join(E3, "setup", cid + tag, "plan.json")


def ladder_run_dir(cid, N, m, tag=""):
    """m > 0: dt = dt0/m (m = 8 reference); m < 0: an UP rung dt = |m| dt0 (restart ladders only)."""
    if m < 0:
        return os.path.join(E3, "runs", cid + tag, "N%d_x%d" % (N, -m))
    name = "N%d_m%d%s" % (N, m, "ref" if m == M_REF else "")
    return os.path.join(E3, "runs", cid + tag, name)


def state_path(run_dir, k, off=None):
    d = os.path.join(run_dir, "output", "states")
    return os.path.join(d, "u_k%02d.npy" % k if off is None else "u_k%02d_o%+04d.npy" % (k, off))


def local_path(run_dir, k, m):
    return os.path.join(run_dir, "output", "local", "u1_k%02d_h%d.npy" % (k, m))


def ad_path(run_dir, k):
    """AD time derivatives of u_ref(t_k), array (6, 5, N, N, N): [d1u, d2u, d3u, d4u, d5u, PE], dku = k-th time
    derivative of the exact flow through u_ref(t_k), PE = RK3 principal local-error vector
    (one-step error = h^4 PE + O(h^5)); written by e3_ad.py."""
    return os.path.join(run_dir, "output", "ad", "ad_k%02d.npy" % k)


def f_path(run_dir, k):
    return os.path.join(run_dir, "output", "f", "f_k%02d.npy" % k)


def save_atomic(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
        fh.write(chr(10))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------
# adaptive-run step logs (read-only inputs)
# ---------------------------------------------------------------------------------------------------
def read_adaptive_log(run_dir):
    """Rows of the adaptive run's per-step log as dicts of floats for the numeric columns used here.
    steps.csv (P2 recorder: t, dt_used, dtlim_*) or step_history.csv (older lanes).  Explicit column list,
    each checked against the real header (L022)."""
    tables = os.path.join(run_dir, "tables")
    for name in ("steps.csv", "step_history.csv"):
        p = os.path.join(tables, name)
        if os.path.exists(p):
            break
    else:
        raise FileNotFoundError("no steps.csv/step_history.csv in %s" % tables)
    with open(p) as fh:
        rd = csv.DictReader(fh)
        hdr = rd.fieldnames
        rows = list(rd)
    want = {"t": ("t",), "dt_used": ("dt_used", "dt"),
            "dtlim_acoustic": ("dtlim_acoustic", "dt_acoustic"),
            "dtlim_heat_cp": ("dtlim_heat_cp", "dt_heat_cp"),
            "dtlim_heat_cv": ("dtlim_heat_cv", "dt_heat_cv"),
            "dtlim_viscous": ("dtlim_viscous", "dt_viscous"),
            "n_interp_lim": ("n_interp_lim",), "n_flux_lim": ("n_flux_lim",)}
    colmap = {}
    for k, cands in want.items():
        for c in cands:
            if c in hdr:
                colmap[k] = c
                break
    assert "t" in colmap and "dt_used" in colmap, ("adaptive log lacks t/dt_used", p, hdr)
    out = {k: np.array([float(r[c]) for r in rows]) for k, c in colmap.items()}
    out["_file"], out["_header"] = p, hdr
    return out


# ---------------------------------------------------------------------------------------------------
# thermodynamics / fields
# ---------------------------------------------------------------------------------------------------
def eos_of_case(case):
    eos = case["material_properties"]["equation_of_state"]
    return float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])


def pressure(u, gamma):
    rho = u[0]
    ke = 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho
    return (gamma - 1.0) * (u[4] - ke)


def temperature(u, gamma, R):
    return pressure(u, gamma) / (u[0] * R)


def field_arrays(u, gamma, R, T=None):
    """dict field -> array with a leading component axis (mom has 3 components)."""
    if T is None:
        T = temperature(u, gamma, R)
    return {"rho": u[0:1], "mom": u[1:4], "E": u[4:5], "T": T[None]}


def _law(v, what):
    """float, "lambda T: a * T", "lambda T: a * T**n" -> callable of T (numpy); anything else raises (L010)."""
    import re
    if isinstance(v, (int, float)):
        return lambda T, a=float(v): a + 0.0 * T
    m = re.fullmatch(r"lambda T: ([0-9.eE+-]+) \* T(?:\*\*([0-9.eE+-]+))?", str(v))
    if m is None:
        raise ValueError("unrecognised %s law %r" % (what, v))
    a, n = float(m.group(1)), float(m.group(2)) if m.group(2) else 1.0
    return lambda T, a=a, n=n: a * T ** n


def kappa_of_case(case):
    """kappa(T) of the case file (CUSTOM number or power law; PRANDTL: mu(T) c_p / Pr)."""
    tr = case["material_properties"]["transport"]
    tc = tr["thermal_conductivity"]
    if tc["model"] == "CUSTOM":
        return _law(tc["value"], "thermal_conductivity")
    if tc["model"] == "PRANDTL":
        g, R = eos_of_case(case)
        cp = g * R / (g - 1.0)
        mu = _law(tr["dynamic_viscosity"]["value"], "dynamic_viscosity")
        Pr = float(tc["prandtl_number"])
        return lambda T: mu(T) * cp / Pr
    raise ValueError(tc)


def lambda_diff_field(u, case):
    """12 alpha_cv / dx^2 per cell, alpha_cv = kappa(T)/(rho c_v)  (the E2 formula conduction rate, uniform dx)."""
    g, R = eos_of_case(case)
    cv = R / (g - 1.0)
    T = temperature(u, g, R)
    N = u.shape[-1]
    Lx = float(case["domain"]["x"]["range"][1] - case["domain"]["x"]["range"][0])
    dx = Lx / N
    return 12.0 * kappa_of_case(case)(T) / (u[0] * cv) / dx ** 2


def restrict2(u):
    """128^3 -> 64^3 finite-volume restriction: mean over 2x2x2 blocks (exact cell average), any leading axes."""
    s = u.shape
    n = s[-1] // 2
    return u.reshape(s[:-3] + (n, 2, n, 2, n, 2)).mean(axis=(-5, -3, -1))


# ---------------------------------------------------------------------------------------------------
# populations
# ---------------------------------------------------------------------------------------------------
def radius_grid(N):
    x = (np.arange(N) + 0.5) / N - 0.5
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return np.sqrt(X * X + Y * Y + Z * Z)


def shock_radius(p, N):
    """R_s = radius of max(-d<p>/dr) of the shell-averaged pressure (bins of width dx, r < 0.5)."""
    dx = 1.0 / N
    r = radius_grid(N)
    b = np.floor(r / dx).astype(int)
    nb = N // 2
    sel = b < nb
    cnt = np.bincount(b[sel], minlength=nb)
    pb = np.bincount(b[sel], weights=p[sel], minlength=nb) / np.maximum(cnt, 1)
    dp = np.diff(pb) / dx                       # between bin i and i+1, located at (i+1) dx
    i = int(np.argmax(-dp))
    return (i + 1) * dx, float(-dp[i]), pb


def populations(u_ref, gamma, R, pops):
    """dict pop -> boolean mask, plus info (R_s, Tmax, counts).  Built from the REFERENCE state."""
    N = u_ref.shape[-1]
    T = temperature(u_ref, gamma, R)
    Tmax = float(T.max())
    full = np.ones(T.shape, bool)
    info = {"Tmax": Tmax}
    if pops == "blast":
        p = pressure(u_ref, gamma)
        Rs, jump, _ = shock_radius(p, N)
        r = radius_grid(N)
        shell = np.abs(r - Rs) <= W_SHELL / N
        hot = T > CORE_FRAC * Tmax
        core = hot & ~shell
        amb = ~(core | shell)
        m = {"core": core, "shell": shell, "ambient": amb, "full": full}
        info.update(R_s=Rs, max_neg_dpdr=jump)
    elif pops == "slab":
        # planar slab centred at x = 0.5 (P3 SLAB): y,z-averaged profiles vs d = |x - 0.5|; shock = max of
        # -d<p>/dd, thermal front = outermost d with <T> >= 0.5 max<T>; bands +- W_SHELL cells; hot = inside both,
        # between = between front and shock, ambient = outside both (a partition of the box).
        Nx = N
        x = (np.arange(Nx) + 0.5) / Nx
        d = np.abs(x - 0.5)
        p = pressure(u_ref, gamma)
        pb, Tb = p.mean(axis=(1, 2)), T.mean(axis=(1, 2))
        order = np.argsort(d)
        dd, pp, TT = d[order], pb[order], Tb[order]
        du = np.unique(np.round(dd, 12))
        pbin = np.array([pp[np.isclose(dd, v)].mean() for v in du])
        Tbin = np.array([TT[np.isclose(dd, v)].mean() for v in du])
        gp = -np.diff(pbin) / np.diff(du)
        i = int(np.argmax(gp))
        d_s = 0.5 * (du[i] + du[i + 1])
        hotb = np.where(Tbin >= CORE_FRAC * Tbin.max())[0]
        d_f = float(du[hotb.max()]) + 0.5 / Nx
        D3 = np.broadcast_to(d[:, None, None], T.shape)
        shock = np.abs(D3 - d_s) <= W_SHELL / Nx
        front = (np.abs(D3 - d_f) <= W_SHELL / Nx) & ~shock
        lo, hi = min(d_f, d_s), max(d_f, d_s)
        hot = (D3 < lo) & ~shock & ~front
        between = (D3 >= lo) & (D3 <= hi) & ~shock & ~front
        amb = (D3 > hi) & ~shock & ~front
        m = {"shock": shock, "front": front, "hot": hot, "between": between, "ambient": amb, "full": full}
        info.update(d_shock=float(d_s), d_front=float(d_f), max_neg_dpdd=float(gp[i]))
    elif pops == "hotspots":
        hot = T > CORE_FRAC * Tmax
        m = {"hot": hot, "rest": ~hot, "full": full}
    elif pops == "full":
        m = {"full": full}
    else:
        raise ValueError(pops)
    info.update({"n_" + k: int(v.sum()) for k, v in m.items()})
    return m, info


SMOOTH_POPS = {"blast": ("core", "ambient"), "hotspots": ("hot", "rest"), "full": ("full",),
               "slab": ("hot", "between")}


def rms(x, mask):
    """x: (ncomp, N, N, N); mask: (N,N,N) bool.  sqrt(sum_mask sum_comp x^2 / n_mask)."""
    n = int(mask.sum())
    if n == 0:
        return float("nan")
    return float(np.sqrt((x[:, mask] ** 2).sum() / n))


def linf(x, mask):
    if not mask.any():
        return float("nan")
    return float(np.sqrt((x[:, mask] ** 2).sum(axis=0)).max())


# ---------------------------------------------------------------------------------------------------
# time finite differences
# ---------------------------------------------------------------------------------------------------
def fd_weights(offsets=FD_OFFS, kmax=5):
    """w[k, j]: d^k/dt^k u(0) ~ sum_j w[k,j] u(offsets[j] * s) / s^k, exact for polynomials of degree len-1."""
    o = np.asarray(offsets, float)
    n = len(o)
    V = np.array([[oj ** i / math.factorial(i) for oj in o] for i in range(n)])   # V[i,j] = o_j^i / i!
    W = np.linalg.solve(V, np.eye(n))                                             # V W = I  -> rows of W^T
    return W.T[: kmax + 1]                                                        # w[k, j]


def fd_derivatives(states, s_dt, kmax=5):
    """states: list of 7 arrays at offsets -3..3 (spacing s_dt).  Returns [d^0 .. d^kmax]."""
    w = fd_weights(FD_OFFS, kmax)
    out = []
    for k in range(kmax + 1):
        acc = np.zeros_like(states[0])
        for j in range(len(FD_OFFS)):
            if w[k, j] != 0.0:
                acc = acc + w[k, j] * states[j]
        out.append(acc / s_dt ** k)
    return out


def taylor_shift(derivs, delta):
    """u(t + delta) ~ sum_k delta^k/k! d^k;  returns (value, norm-free last term array)."""
    acc = np.zeros_like(derivs[0])
    last = None
    for k, d in enumerate(derivs):
        term = (delta ** k / math.factorial(k)) * d
        acc = acc + term
        last = term
    return acc, last


# RK3 (JAX-Fluids "RK3" = Shu-Osher TVD-RK3, c = (0, 1, 1/2), b = (1/6, 1/6, 2/3)): stability polynomial
# 1 + z + z^2/2 + z^3/6, so its principal (tall-tree) error coefficient is 1/24; for u' = J u (+ const)
# the leading global error is  e(t) = -(t h^3 / 24) u''''(t)  exactly (J commutes with exp(tJ)).
C_RK3 = 1.0 / 24.0

# UP rungs (coordinator 2026-09-26: extend the tested range above dt0 on the restart ladders).
# Pre-registered stability rule: an up rung dt = M dt0 runs from t_K to the last output k_end such that at every
# output k in [K, k_end]  M dt0 <= SAFETY * h_stab(t_k),  h_stab = min(2.51 / (1.05 * 12 max alpha_cv / dx^2),
# h_ac):  RK3 real-axis limit 2.51 on the E2-calibrated conduction eigenvalue (E2 eigs.json H1_64: |lambda(J_G)| /
# lambda_diff = 1.05; lambda_diff = 12 max[kappa/(rho c_v)]/dx^2), i.e. 3.98 x the JAX-Fluids heat_cv formula
# limit (CFL 0.1 dx^2/alpha_cv at CFL 0.5), and the acoustic formula limit h_ac of the adaptive run.  M must
# divide n0 (outputs on step multiples) and k_end >= K + 2.  An instability is recorded as a result.
UP_M = (2, 3, 4, 6, 8, 12, 16)
UP_SAFETY = 0.8
E2_LAMBDA_RATIO = 1.05


def restart_n0(plan, K):
    """Base step of the restart ladder from t_K: dt0_K = out_dt / n0_K, n0_K = ceil(out_dt / min dt_used of the
    adaptive run over (t_K, t_end]) (E3_SPEC 1 applied to the restart horizon; the reference stays dt0/8 of the
    from-IC plan, which is <= dt0_K/8).  K = 0 -> plan n0."""
    if not K:
        return plan["n0"]
    L = {int(r["k"]): r for r in plan.get("limits_at_outputs", [])}
    mins = [L[k]["h_RK3_min_interval"] for k in range(K + 1, plan["n_out"] + 1)
            if L.get(k, {}).get("h_RK3_min_interval")]
    assert mins, "plan has no h_RK3_min_interval rows (re-run e3_plan.py)"
    n0K = int(math.ceil(plan["out_dt"] / min(mins) - 1e-12))
    assert n0K <= plan["n0"], (n0K, plan["n0"])
    return n0K


def rung_spec(plan, m, K=0):
    """(dt, steps_per_output, k_last) of rung m: m > 0 -> dt = out_dt/(n0 m) (n0 = restart_n0 for K > 0, m != 8);
    m < 0 -> UP rung |m| (restart ladders only)."""
    if m < 0:
        u = {x[0]: x for x in up_rungs(plan, K)}[-m]
        return u[4], u[3], u[1]
    n0 = plan["n0"] if (m == M_REF or not K) else restart_n0(plan, K)
    spo = n0 * m
    return plan["out_dt"] / spo, spo, plan["n_out"]


def up_rungs(plan, K):
    """[(M, k_end, h_stab_min_over_window, steps_per_output, dt)] for the restart ladder from t_K: dt = out_dt /
    ceil(n0_K / M) (~ M dt0_K, outputs on step multiples without a divisibility constraint)."""
    L = {int(r["k"]): r for r in plan.get("limits_at_outputs", [])}
    n0K = restart_n0(plan, K)
    out = []
    for M in UP_M:
        spoM = int(math.ceil(n0K / M))
        dtM = plan["out_dt"] / spoM
        if spoM < 1 or dtM <= plan["out_dt"] / n0K * 1.5:
            continue
        k_end = None
        hmin = float("inf")
        for k in range(K, plan["n_out"] + 1):
            r = L.get(k, {})
            hcv, hac = r.get("h_heat_cv"), r.get("h_ac")
            if hcv is None or hac is None:
                break
            hs = min(2.51 / (E2_LAMBDA_RATIO * 12.0 * 0.1 * 0.5) * hcv, hac)   # 2.51/(1.05*12) dx^2/a = 3.98 hcv
            if dtM > UP_SAFETY * hs:
                break
            k_end, hmin = k, min(hmin, hs)
        if k_end is not None and k_end >= K + 2 and all(abs(dtM - o[4]) > 1e-15 for o in out):
            out.append((M, k_end, hmin, spoM, dtM))
    return out
