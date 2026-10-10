set -e; cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments; mkdir -p E29_acoustic_factor_3D/code E29_acoustic_factor_3D/logs; mkdir -p /orcd/pool/005/sanaamz/E29/results; [ -e E29_acoustic_factor_3D/results ] || ln -s /orcd/pool/005/sanaamz/E29/results E29_acoustic_factor_3D/results
mkdir -p E29_acoustic_factor_3D/code; cat > E29_acoustic_factor_3D/code/e29_gpu.py.deploytmp <<'__EOF_E29__'
"""E29 cluster driver (ORCD Slurm GPU jobs only; NOT run before E27 GATE_STATUS = PASS or a main-thread instruction).

Base = the gate configuration of E27 lane O1 (code/o1_gate.py, imported read-only): E26's own cell code (e26_gpu.run_new
-> e15_gpu.march15 -> e10_reuse.StepR), the gate weight set (results/GATE/config.json, currently pe_run) installed by
o1_gpu.install_set, the E25 guard WITH the floor band (o1_gate's byte copy), the deterministic-reduction flag, and the
6c heat block in TEMPERATURE form (o1_gate.install_heat_wrapper(tform=True); provisional gate base 2026-10-10).
E29 adds ONE object: the acoustic part of the preconditioner (e29_ops / e29_step.AcPrec), installed as the outermost
wrapper of the heat preconditioner class F.R.MHeat:
    M^-1 r = k GMRES iterations on A_lin from zero, right-preconditioned by mu(B_P)^-1 [M_heat^-1 r]
    (M_heat = the installed temperature-form 6c instance itself; AcPrec heat='prod' so the T-form is not applied twice;
    mu^-1 by ONE complex solve, pi-elimination + COCG/FFT to tau_ac; A_lin with the face-based frozen L_conv).
Arms: 'base' = the gate scheme (heat-only, T-form); 'ac' = + the acoustic factor (k = 2, tau_ac 1e-6, face L_lin);
      'ack1' = product only (k = 1).
Cases: E29 variants of E26's cases with an ACOUSTIC-CFL ladder on a FIXED window (incident 2026-10-10): every M divides
K, the error is read at the common end time K h_RK3 against the case's own RK3 h_RK3/4 reference (E26 run_ref at the
checkpoints of the variant).  CFL(h_RK3) values: Taylor-Green from the developed small-grid states (vmax ~ 1.28; the
PREP entry measures the 128^3 / 64^3 values and the ladders are re-derived from it before any NEW cell runs).
Entries (pure python listing):  python e29_gpu.py --entries | --next | --remaining | --entry ID
  PREP|<case>              acoustic CFL of h_RK3 and heat |x|max at the stored state (no step), written to PREP json
  REF|<case>               RK3 at h_RK3/4 to the window end (E26 run_ref, checkpoints of the variant)
  E29|<case>|x<M>|<arm>    the ladder cell
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E29 = os.path.dirname(HERE)
EXP = os.path.dirname(E29)
O1_CODE = os.path.join(EXP, "E27_order4_recovery", "code")
for _p in (O1_CODE, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import o1_gate as G  # noqa: E402  (pure python at import; sets E26 paths to GATE -> re-bound below)

Z, F = G.Z, G.F
RES = os.environ.get("E29_RES") or os.path.join(E29, "results", "GPU")
ENT = os.path.join(RES, "entries")
POOL = "/orcd/pool/005/sanaamz/E29"
for _k, _v in (("RES", RES), ("ENT", ENT), ("STEPS", os.path.join(RES, "steps")), ("SLICES", os.path.join(RES, "slices")),
               ("POOL", POOL), ("REFDIR", os.path.join(POOL, "ref")), ("CKPT", os.path.join(POOL, "ckpt"))):
    setattr(Z, _k, _v)

# acoustic-CFL ladders on fixed windows (M in units of h_RK3; every M divides K)
VARIANTS = {
    # coordinator 2026-10-10: Taylor-Green 128^3 at 10/20/40/80/120/200 h_RK3 on a fixed window K = 1200 h_RK3
    # (lcm of the ladder): N = 120 / 60 / 30 / 15 / 10 / 6; acoustic CFL ~ 0.17 .. 3.3 (PREP measures it)
    "E29_TGV128": {"base": "TGVL_128", "K": 1200, "ladder": [10, 20, 40, 80, 120, 200], "cfl_h_est": 0.01673},
    # long window for steps beyond 200x (acoustic CFL 3.6 .. 10.7): K = 2400 h_RK3, N = 12 / 8 / 6 / 4
    "E29_TGV128L": {"base": "TGVL_128", "K": 2400, "ladder": [200, 300, 400, 600], "cfl_h_est": 0.01780},
    "E29_TGV64": {"base": "TGVL_64", "K": 2880, "ladder": [30, 60, 90, 120, 180, 240, 360, 480, 720, 960],
                  "cfl_h_est": 0.0334},
}
# E29 cluster base (coordinator 2026-10-10): the gate's recommended set pe_pfloor + temperature-form 6c, read BY SHA
E29_SET = os.environ.get("E29_SET", "pe_pfloor")
SET_SHA = {"pe_pfloor": "79139cbf3d17aca4ea921e8a357cde9a0d40eeadff5529dcf01e35d900f75d44",
           "pe_run": "f43a34854d366ababfadc2f259d1311c31893893480e5969e4ed1dd08b3c2169"}


def set_path():
    p = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", E29_SET + ".json")
    import hashlib
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert h == SET_SHA[E29_SET], ("weight-set sha mismatch", E29_SET, h)
    return p


ARMS = {"base": None, "ac": {"k": 2, "tau_ac": 1e-6, "llin": "face", "heat": "prod", "visc": "off"},
        "ack1": {"k": 1, "tau_ac": 1e-6, "llin": "face", "heat": "prod", "visc": "off"},
        # one-change arms against 'ac' (2026-10-10, after the 80x profile: the in-situ heat block is ~0.16 s = 2.6 f per
        # apply, 2 per k=2 M^-1, 63 % of M^-1 wall; mu^-1 7 %, A_lin 27 %)
        "ac_tcg1": {"k": 2, "tau_ac": 1e-6, "llin": "face", "heat": "prod", "visc": "off", "tau_cg": 1e-1},
        "ac_tau1": {"k": 2, "tau_ac": 1e-1, "llin": "face", "heat": "prod", "visc": "off"},
        "ac_k3": {"k": 3, "tau_ac": 1e-6, "llin": "face", "heat": "prod", "visc": "off"}}
LEVER_MS = {"E29_TGV128": [120, 200]}            # where the heat-only solve stalls (52-100 inner per pass)
# visc off: production Ops has no viscous-only residual; mu = 1e-6 on every scope case (viscous share of (J - L)v
# measured 1e-5 on the developed TGV state, results/P3/llin_check.json) - declared
AC_LOG = []
AC_LAST = []     # only the most recent instance is kept alive (one per step); its counters are logged when replaced


def _log_ac(inst):
    c = inst._ac.counters()
    c.pop("S_its_per_solve", None)
    c["L_in_Alin_exact"] = inst._acL.n
    c["walls"] = dict(inst._ac.tim)
    AC_LOG.append(c)


def register_variants():
    for name, v in VARIANTS.items():
        cs = dict(Z.CASES[v["base"]])
        cs.update({"K": v["K"], "ladder": list(v["ladder"]), "lock": [], "cbase": [v["K"] // 24], "ref": "own",
                   "name": cs["name"] + " (E29 acoustic ladder)"})
        cs.pop("diag", None)
        Z.CASES[name] = cs
    Z.bind()


register_variants()


ORDER = ["E29_TGV128", "E29_TGV128L"]          # TGV64 later (coordinator priorities 2026-10-10)
DEFAULT_CASES = ["E29_TGV128"]                   # a chain without E29_CASES runs only these (no overlap between chains)
AC_MIN_CFL = 0.7     # acoustic arms only from acoustic CFL ~0.7 (10x ac measured 32 s/step vs 2.8 s base at CFL 0.18)
SPLIT_MS = {"E29_TGV128": [10, 20, 40]}          # corrected split (E26 run_split) on the same window, acoustic CFL <= 0.9


def entries():
    E = []
    sel = [c for c in os.environ.get("E29_CASES", "").replace(",", ":").split(":") if c]   # one chain per subset
    for name in [c for c in ORDER if (c in sel if sel else c in DEFAULT_CASES)]:
        v = VARIANTS[name]
        E += ["PREP|%s" % name, "COST|%s" % name, "REF|%s" % name, "RK3|%s" % name]
        for M in v["ladder"]:
            arms = ("base", "ac", "ack1") if M * v["cfl_h_est"] >= AC_MIN_CFL else ("base",)
            for arm in arms:
                E.append("E29|%s|x%d|%s" % (name, M, arm))
        E += ["SPLIT|%s|x%d" % (name, M) for M in SPLIT_MS.get(name, [])]
        E += ["E29|%s|x%d|%s" % (name, M, a) for M in LEVER_MS.get(name, []) for a in ("ac_tcg1", "ac_tau1", "ac_k3")]
    return E


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def write(eid, row):
    os.makedirs(ENT, exist_ok=True)
    Z.atomic_json(epath(eid), {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
                               "partition": os.environ.get("SLURM_JOB_PARTITION"), "node": os.environ.get("SLURMD_NODENAME")})


def gate_ok():
    try:
        return "PASS" in open(os.path.join(EXP, "E27_order4_recovery", "GATE_STATUS.md")).read().split("\n")[2] \
            or os.environ.get("E29_PROCEED") == "1"
    except OSError:
        return os.environ.get("E29_PROCEED") == "1"


def install_ac(popts):
    """Outermost wrapper of F.R.MHeat (after install_set + the T-form wrapper): apply = AcPrec.apply.
    The march re-installs the heat class at every cell (X.make_step_classes -> e10_prec.install), so - like
    o1_gate.install_heat_wrapper - the wrapper is applied INSIDE e10_prec.install (and once now, for run_cost).
    Incident 2026-10-10: the first version only set F.R.MHeat once and was overwritten (ac == base, 0 instances)."""
    import e10_prec
    inner = e10_prec.install

    def inst(prec):
        out = inner(prec)
        _wrap_ac(popts)
        return out
    e10_prec.install = inst
    _wrap_ac(popts)


def _wrap_ac(popts):
    import e29_step as ST
    from e28_weights import WeightSet
    Base = F.R.MHeat
    if getattr(Base, "_e29_ac", False):
        return
    ws = WeightSet.from_json(set_path())

    class _St:                                            # the attributes AcPrec reads from a step
        pass

    class MHeatAC(Base):
        def __init__(self, ops, un, dt, tau):
            Base.__init__(self, ops, un, dt, tau)
            st = _St()
            st.ws, st.dt, st.un, st.ops = ws, float(dt), un, ops
            st.cx = _St()
            st.cx.gas = (ops.sc.g, ops.sc.R)
            st.L = F.R.Lop(ops, un, "exact")              # separate counter: A_lin's x applications
            st.norm = Z.S6.Norm(un)
            st.c = {"tau_cg": tau}
            heat_inst = self

            class _H:                                     # the installed (T-form) 6c instance as AcPrec's heat block
                log = property(lambda s_: heat_inst.log)

                def apply(s_, v):
                    return Base.apply(heat_inst, v)
            self._ac = ST.AcPrec(st, _H(), "AC", **popts)
            self._acL = st.L
            if AC_LAST:
                _log_ac(AC_LAST.pop())
            AC_LAST.append(self)

        def apply(self, v, tau=None):
            return self._ac.apply(v)

    MHeatAC.arm = getattr(Base, "arm", None)
    MHeatAC._e29_ac = True
    F.R.MHeat = MHeatAC


def run_prep(cx, case):
    import jax.numpy as jnp
    u = cx.S.u
    g, R = cx.gas
    rho = u[0]
    vel = u[1:4] / rho
    p = (g - 1) * (u[4] - 0.5 * jnp.sum(u[1:4] * vel, axis=0))
    vmax = float(jnp.max(jnp.sqrt(g * p / rho) + jnp.sqrt(jnp.sum(vel ** 2, axis=0))))
    N = u.shape[1]
    return {"vmax": vmax, "cfl_of_h": vmax * cx.S.h_rk3 * N, "h_rk3": cx.S.h_rk3, "N": N,
            "cfl_h_est_used": VARIANTS[case]["cfl_h_est"]}


def _med(fn, reps):
    import time
    import jax
    jax.block_until_ready(fn())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def run_cost(cx, case, M=40, reps=10):
    """Coordinator priority (1): GPU wall of one f, one exact L (heat JVP), one L_lin (face-based frozen L_conv), one
    A_lin product, one mu^-1 (ONE COCG/FFT shifted solve to tau_ac 1e-6), one heat-block apply (temperature-form 6c,
    CG 1e-3), one full acoustic-factor M^-1 (k = 2), all at u_n = the stored state, dt = M h_RK3; median of reps."""
    import jax.numpy as jnp
    import numpy as np
    set_path()
    G.O.install_set(E29_SET)
    G.install_heat_wrapper(tform=True, check=False)
    install_ac(ARMS["ac"])
    ops, un = cx.ops, cx.S.u
    dt = M * cx.S.h_rk3
    ops.un = un
    mh = F.R.MHeat(ops, un, dt, 1e-3)
    ac = mh._ac
    v = jnp.asarray(np.random.default_rng(5).standard_normal(un.shape)) * jnp.max(jnp.abs(un.reshape(5, -1)),
                                                                                       axis=1).reshape(5, 1, 1, 1)
    L = F.R.Lop(ops, un, "exact")
    t = {"f": _med(lambda: ops._f(un), reps), "L_exact": _med(lambda: L(v), reps),
         "L_lin_conv_face": _med(lambda: ac.conv.apply_real(v), reps),
         "A_lin": _med(lambda: ac.alin(v), max(3, reps // 2)),
         "mu_inv_one_solve": _med(lambda: ac.mu(v), max(3, reps // 2)),
         "heat_block_Tform": _med(lambda: ac.heat(v), max(3, reps // 2)),
         "Minv_ac_k2": _med(lambda: ac.apply(v), 3)}
    out = {"seconds": t, "over_f": {k: x / t["f"] for k, x in t.items()}, "M": M, "dt": dt,
           "S_its_last_solves": [int(x[0]) for x in ac.mu.its[-3:]], "heat_cg_its_last": mh.log[-1] if mh.log else None,
           "N": int(un.shape[1]), "XLA_FLAGS": os.environ.get("XLA_FLAGS")}
    return out


def run_cell(cx, case, M, arm):
    set_path()
    G.O.install_set(E29_SET)
    G.install_heat_wrapper(tform=True, check=False)
    if ARMS[arm] is not None:
        install_ac(ARMS[arm])
    del AC_LOG[:]
    del AC_LAST[:]
    row = Z.run_new(cx, case, M, "gt" if "TGV" in case else "g", "E29|%s|x%d|%s" % (case, M, arm))
    if row is None:
        return None
    row["e29_arm"], row["e29_popts"], row["e29_set"] = arm, ARMS[arm], E29_SET
    if AC_LAST:
        _log_ac(AC_LAST.pop())
    row["ac_counts_per_step"] = list(AC_LOG)
    if ARMS[arm] is not None and not AC_LOG:          # machine check: an acoustic arm must have used the factor
        row["status"] = "error:acoustic_factor_not_applied"
    row["M"], row["dt"] = M, M * cx.S.h_rk3
    return row


def run_entry(eid):
    if done(eid):
        return
    assert gate_ok(), "E29 cluster runs need E27 GATE_STATUS PASS (or E29_PROCEED=1 from the main thread)"
    p = eid.split("|")
    kind, case = p[0], p[1]
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + G.DETFLAG).strip()
    cs = Z.CASES[case]
    Z._imports(bool(cs.get("hot")))
    G.GB.install(F, cs["fam"], band=True)
    cx = Z.make_ctx(case)
    G.O._capture()
    import traceback
    try:
        if kind == "PREP":
            row = run_prep(cx, case)
        elif kind == "COST":
            row = run_cost(cx, case)
        elif kind == "REF":
            row = Z.guarded(Z.run_ref, cx, case)
        elif kind == "RK3":
            row = Z.guarded(Z.run_rk3, cx, case)
        elif kind == "SPLIT":
            row = Z.guarded(Z.run_split, cx, case, int(p[2][1:]))
        elif kind == "E29":
            row = Z.guarded(run_cell, cx, case, int(p[2][1:]), p[3])
        else:
            raise ValueError(eid)
    except Exception as ex:               # a code error is RECORDED (status error:...), so the chain moves on visibly
        row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:1500], "traceback": traceback.format_exc()[-4000:]}
    if row is not None:
        write(eid, row)


def main():
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in entries()))
    elif "--next" in a:
        # stop the chain ('') as soon as any recorded entry is a code error (O1 rule: a driver bug cannot burn the ladder)
        bad = False
        for e in entries():
            if done(e):
                try:
                    bad = bad or str(json.load(open(epath(e)))["row"].get("status", "")).startswith("error")
                except Exception:
                    bad = True
        print("" if bad else next((e for e in entries() if not done(e)), "").replace("|", "__"))
    elif "--remaining" in a:
        print(sum(1 for e in entries() if not done(e)))
    elif "--entry" in a:
        run_entry(a[a.index("--entry") + 1].replace("__", "|"))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
__EOF_E29__
mv -f E29_acoustic_factor_3D/code/e29_gpu.py.deploytmp E29_acoustic_factor_3D/code/e29_gpu.py
mkdir -p E29_acoustic_factor_3D/code; cat > E29_acoustic_factor_3D/code/e29_ops.py.deploytmp <<'__EOF_E29__'
"""E29: the acoustic factor operators in 3D (JAX, float64 / complex128).  Owner: lane A1.  Periodic unit box,
conserved state u = (rho, m_x, m_y, m_z, E), shape (5, N, N, N), uniform dx.  No clipping anywhere.

Objects (spec E29 section 1):
  L_lin v = L_conv v + L_visc v, frozen at u_n:
     L_conv v = sum_d [ -D6_d(A_d v) + (1/(60 dx)) delta6_d(|A_d| v) ]
        A_d = the Euler flux Jacobian at u_n (cellwise), A_d v by a pointwise jvp of the physical flux;
        |A_d| v = p_d(A_d) v, p_d the quadratic interpolating |lambda| at the three distinct eigenvalues u_d - c, u_d,
        u_d + c of A_d (exact: A_d is diagonalisable with minimal polynomial of degree 3), i.e. the Roe-matrix
        dissipation of the same matrix.  Constant-coefficient symbol -(i s6 A + d6 |A|)/dx = the linear-weight
        upwind-5 flux-split derivative = the linear part of J's convective block (E28 T0/T7, fix (a)).
     L_visc v = the exact linearisation (jvp) of the viscous flux divergence in the production discretisation
        (CENTRAL4 face derivative / CENTRAL4 centre derivative + CENTRAL4 reconstruction, constant mu), heat excluded
        (heat lives in L).  Supplied by the caller as a function visc(u) (see e29_jxf.py); None = no viscosity.
  B_P = dt L_ac, the heat-consistent acoustic operator AT REST (E18 3.2 = spec "E14 3.2"), 6th-order central D:
     L_ac(drho, m, dE) = (-div m, -grad(alpha drho + beta dE), -div(eta m)),
     w = s/(1+s), s = dt |diag L_EE| (frozen-kappa production heat stencil diagonal, supplied by the caller),
     alpha = w p/rho, beta = (1-w)(gamma-1), eta = (1-w) h + w p/((gamma-1) rho), h = gamma p/((gamma-1) rho).
  Shifted solve (B_P - a I) x = q by elimination to ONE complex scalar Helmholtz equation in pi = alpha drho + beta dE:
     S pi := pi - g^2 sum_d [alpha D_d D_d pi + beta D_d(eta D_d pi)] = rhs,  g = dt/a,
     rhs = -(alpha q_rho + beta q_E)/a + (dt/a^2) (alpha div q_m + beta div(eta q_m)),
     back: m = -(q_m + dt grad pi)/a, drho = -(q_rho + dt div m)/a, dE = -(q_E + dt div(eta m))/a.
     S solved by COCG (complex-symmetric recurrence) to tau_ac, conditioned by the FFT inverse of S at the mean
     coefficients (E28 T4's best conditioner), with a GMRES fallback on breakdown (counted, flagged).
  mu(B_P)^-1 r = (1/(a2 Im a)) Im[(B_P - a)^-1 r]  (ONE complex solve; option B: 8/Im a), or the two-solve form.
  A_lin v = E(x) v - EW_{n+1}(x) B v - EW_d(x) B (x v + B v),  B = dt L_lin, x = dt L (L supplied by the caller).
  The preconditioner: k GMRES iterations on A_lin from zero, right-preconditioned by P^-1 = mu(B_P)^-1 M_heat^-1
     (heat factors FIRST), flexible (Z stored).  E, P, W_k, mu coefficients come from a WeightSet (E28 e28_weights;
     env E28_WEIGHTS selects another set) - parameters, never hard-coded.
"""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

C6 = (45.0 / 60.0, -9.0 / 60.0, 1.0 / 60.0)
# true-residual check at every convergence claim (standing rule, ON by default; counters are asserted by the step)
TRUE_RES = {"on": True, "monitor_only": True, "claims_S": 0, "false_S": 0, "claims_inner": 0, "false_inner": 0, "claims_outer": 0,
            "false_outer": 0, "log": []}
C7 = (1.0, -6.0, 15.0, -20.0, 15.0, -6.0, 1.0)          # delta6 at offsets -3..3


# ---------------------------------------------------------------------------------------------- stencils
def D6(v, ax, dx):
    """6th-order central first derivative along array axis ax (periodic)."""
    out = 0.0
    for k, c in enumerate(C6, start=1):
        out = out + c * (jnp.roll(v, -k, ax) - jnp.roll(v, k, ax))
    return out / dx


def delta6(v, ax):
    """Undivided 6th central difference sum_k C7[k] v_{i+k}, k = -3..3 (symbol -64 sin^6(theta/2))."""
    out = 0.0
    for k, c in zip(range(-3, 4), C7):
        out = out + c * jnp.roll(v, -k, ax)
    return out


def s6_symbol(N, dx):
    th = 2 * np.pi * np.fft.fftfreq(N)
    return sum(2 * c * np.sin(k * th) for k, c in enumerate(C6, start=1)) / dx


# ---------------------------------------------------------------------------------------------- gas / Euler
class Gas:
    def __init__(self, gamma, R):
        self.gamma, self.R = float(gamma), float(R)
        self.cv = self.R / (self.gamma - 1.0)

    def prim(self, u):
        rho = u[0]
        vel = u[1:4] / rho
        p = (self.gamma - 1.0) * (u[4] - 0.5 * jnp.sum(u[1:4] * vel, axis=0))
        return rho, vel, p

    def flux(self, u, d):
        """Physical Euler flux along direction d (pointwise)."""
        rho, vel, p = self.prim(u)
        F = jnp.stack([u[1 + d], u[1] * vel[d], u[2] * vel[d], u[3] * vel[d], (u[4] + p) * vel[d]])
        return F.at[1 + d].add(p)


class ConvLin:
    """L_conv frozen at u_n (see module doc).  apply(v) jittable; v real or complex (complex: real/imag separately)."""

    def __init__(self, gas, un, dx):
        self.gas, self.un, self.dx = gas, un, float(dx)
        rho, vel, p = gas.prim(un)
        c = jnp.sqrt(gas.gamma * p / rho)
        self.c = c
        # Lagrange coefficients of p_d(lambda) = |lambda| at l1 = u-c, l2 = u, l3 = u+c, in the monomial basis of A:
        #   p(A) = c0 I + c1 A + c2 A^2.
        self.pc = []
        for d in range(3):
            l1, l2, l3 = vel[d] - c, vel[d], vel[d] + c
            f1, f2, f3 = jnp.abs(l1), jnp.abs(l2), jnp.abs(l3)
            # divided differences
            d12 = (f2 - f1) / (l2 - l1)
            d23 = (f3 - f2) / (l3 - l2)
            d123 = (d23 - d12) / (l3 - l1)
            # Newton form p = f1 + d12 (x - l1) + d123 (x - l1)(x - l2) -> monomial
            c2 = d123
            c1 = d12 - d123 * (l1 + l2)
            c0 = f1 - d12 * l1 + d123 * l1 * l2
            self.pc.append((c0, c1, c2))

    def Av(self, v, d):
        return jax.jvp(lambda w: self.gas.flux(w, d), (self.un,), (v,))[1]

    def absAv(self, v, d):
        c0, c1, c2 = self.pc[d]
        a1 = self.Av(v, d)
        a2 = self.Av(a1, d)
        return c0 * v + c1 * a1 + c2 * a2

    def apply_real(self, v):
        out = 0.0
        for d in range(3):
            ax = d + 1
            out = out - D6(self.Av(v, d), ax, self.dx) + delta6(self.absAv(v, d), ax) / (60.0 * self.dx)
        return out

    def apply(self, v):
        if jnp.iscomplexobj(v):
            return self.apply_real(jnp.real(v)) + 1j * self.apply_real(jnp.imag(v))
        return self.apply_real(v)


# ---------------------------------------------------------------------------------------------- B_P and its shifted solve
class AcRest:
    """Heat-consistent at-rest acoustic operator B_P = dt L_ac (central-6) and its one-scalar shifted solves.

    diagLEE: cellwise |diag L_EE| (energy-row heat Jacobian diagonal) in 1/time units, or None (w = 0, adiabatic)."""

    def __init__(self, gas, un, dx, dt, diagLEE=None, w_override=None):
        self.gas, self.dx, self.dt = gas, float(dx), float(dt)
        rho, vel, p = gas.prim(un)
        g = gas.gamma
        if w_override is not None:
            w = jnp.asarray(w_override) * jnp.ones_like(rho)
        elif diagLEE is None:
            w = jnp.zeros_like(rho)
        else:
            s = self.dt * jnp.abs(diagLEE)
            w = s / (1.0 + s)
        self.w = w
        cT2, e, h = p / rho, p / ((g - 1) * rho), g * p / ((g - 1) * rho)
        self.al = w * cT2
        self.be = (1 - w) * (g - 1)
        self.et = (1 - w) * h + w * e
        N = un.shape[1]
        s6 = s6_symbol(N, dx)
        self.K2 = jnp.asarray(s6[:, None, None] ** 2 + s6[None, :, None] ** 2 + s6[None, None, :] ** 2)
        self.cmean = float(jnp.mean(self.al + self.be * self.et))      # mean c_e^2 (FFT conditioner coefficient)

    # B_P v = -dt (div m, grad pi, div(eta m))
    def apply(self, v):
        dx, dt = self.dx, self.dt
        pi = self.al * v[0] + self.be * v[4]
        divm = sum(D6(v[1 + d], d, dx) for d in range(3))
        divem = sum(D6(self.et * v[1 + d], d, dx) for d in range(3))
        return -dt * jnp.stack([divm, D6(pi, 0, dx), D6(pi, 1, dx), D6(pi, 2, dx), divem])

    def S(self, q, a):
        g2 = (self.dt / a) ** 2
        acc = 0.0
        for d in range(3):
            dq = D6(q, d, self.dx)
            acc = acc + self.al * D6(dq, d, self.dx) + self.be * D6(self.et * dq, d, self.dx)
        return q - g2 * acc

    def rhs(self, p, a):
        dx, dt = self.dx, self.dt
        div_m = sum(D6(p[1 + d], d, dx) for d in range(3))
        div_em = sum(D6(self.et * p[1 + d], d, dx) for d in range(3))
        return -(self.al * p[0] + self.be * p[4]) / a + (dt / a ** 2) * (self.al * div_m + self.be * div_em)

    def back(self, p, pi, a):
        dx, dt = self.dx, self.dt
        m = [-(p[1 + d] + dt * D6(pi, d, dx)) / a for d in range(3)]
        drho = -(p[0] + dt * sum(D6(m[d], d, dx) for d in range(3))) / a
        dE = -(p[4] + dt * sum(D6(self.et * m[d], d, dx) for d in range(3))) / a
        return jnp.stack([drho, m[0], m[1], m[2], dE])

    def fft_cond(self, a):
        sym = 1.0 + (self.dt / a) ** 2 * self.cmean * self.K2
        return lambda v: jnp.fft.ifftn(jnp.fft.fftn(v) / sym)


# ---- jit-ONCE functional kernels (2026-10-10, cluster: per-instance jax.jit closures recompiled EVERY step, ~25-30 s
#      of compile per step on the GPU).  Coefficients are arguments; dx is static.  Same algebra as AcRest's methods.
from functools import partial as _partial


@_partial(jax.jit, static_argnames=("dx",))
def _c6_S(q, al, be, et, g2, dx):
    acc = 0.0
    for d in range(3):
        dq = D6(q, d, dx)
        acc = acc + al * D6(dq, d, dx) + be * D6(et * dq, d, dx)
    return q - g2 * acc


@_partial(jax.jit, static_argnames=("dx",))
def _c6_rhs(p, al, be, et, a, dt, dx):
    div_m = sum(D6(p[1 + d], d, dx) for d in range(3))
    div_em = sum(D6(et * p[1 + d], d, dx) for d in range(3))
    return -(al * p[0] + be * p[4]) / a + (dt / a ** 2) * (al * div_m + be * div_em)


@_partial(jax.jit, static_argnames=("dx",))
def _c6_back(p, pi, et, a, dt, dx):
    m = [-(p[1 + d] + dt * D6(pi, d, dx)) / a for d in range(3)]
    drho = -(p[0] + dt * sum(D6(m[d], d, dx) for d in range(3))) / a
    dE = -(p[4] + dt * sum(D6(et * m[d], d, dx) for d in range(3))) / a
    return jnp.stack([drho, m[0], m[1], m[2], dE])


@jax.jit
def _fft_apply(v, sym):
    return jnp.fft.ifftn(jnp.fft.fftn(v) / sym)


def make_shift_solver(ac, a, tol, maxit=500, cond="fft"):
    """Returns solve(p) -> (x, its, rel_res, breakdown) for (B_P - a I) x = p, p real or complex (5,N,N,N)."""
    a = complex(a)
    if type(ac) is AcRest:                       # jit-once kernels (no per-instance compile)
        al, be, et, dt, dx = ac.al, ac.be, ac.et, ac.dt, ac.dx
        g2 = (dt / a) ** 2
        Sop = lambda q: _c6_S(q, al, be, et, g2, dx)  # noqa: E731
        sym = 1.0 + g2 * ac.cmean * ac.K2
        C = (lambda v: _fft_apply(v, sym)) if cond == "fft" else (lambda v: v)
        rhs = lambda p: _c6_rhs(p, al, be, et, a, dt, dx)  # noqa: E731
        back = lambda p, pi: _c6_back(p, pi, et, a, dt, dx)  # noqa: E731
    else:
        Sop = jax.jit(lambda q: ac.S(q, a))
        C = jax.jit(ac.fft_cond(a)) if cond == "fft" else (lambda v: v)
        rhs = jax.jit(lambda p: ac.rhs(p, a))
        back = jax.jit(lambda p, pi: ac.back(p, pi, a))

    def bil(x, y):
        return jnp.sum(x * y)

    def solve(p):
        p = jnp.asarray(p, dtype=complex)
        b = rhs(p)
        bn = float(jnp.linalg.norm(b))
        x = jnp.zeros_like(b)
        if bn == 0.0:
            return back(p, x), 0, 0.0, False
        r = b
        z = C(r)
        q = z
        rz = bil(r, z)
        its = 0
        rel = 1.0
        brk = False
        while its < maxit:
            Aq = Sop(q)
            its += 1
            qAq = bil(q, Aq)
            if (not np.isfinite(complex(qAq))) or abs(complex(qAq)) < 1e-300:
                brk = True
                break
            al = rz / qAq
            x = x + al * q
            r = r - al * Aq
            rel = float(jnp.linalg.norm(r)) / bn
            if rel <= tol:
                break
            z = C(r)
            rz2 = bil(r, z)
            q = z + (rz2 / rz) * q
            rz = rz2
        if brk or rel > tol:
            # fallback: restarted GMRES on the same conditioned operator, flagged
            x, its2, rel = gmres_c(Sop, b, tol, C, restart=30, maxit=maxit, x0=x)
            its += its2
            brk = True
        # standing rule (coordinator 2026-10-09): true residual at every convergence claim; > 1.5 x the claim ->
        # continue from the true residual (restarted GMRES), logged.  One extra S matvec per claim (counted in its).
        if TRUE_RES["on"]:
            tr = float(jnp.linalg.norm(b - Sop(x))) / bn
            its += 1
            TRUE_RES["claims_S"] += 1
            if tr > 1.5 * max(rel, tol):                 # MONITOR ONLY since 2026-10-10 (coordinator): logged, no restart
                TRUE_RES["false_S"] += 1
                TRUE_RES["log"].append({"where": "COCG", "claimed": float(rel), "true": tr})
        return back(p, x), its, rel, brk
    return solve


def gmres_c(Aop, b, tol, cond=None, restart=30, maxit=500, x0=None):
    """Right-conditioned restarted complex GMRES with unitary Givens (E28 T6 _gmres logic), jnp arrays."""
    Cf = cond if cond is not None else (lambda v: v)
    bn = float(jnp.linalg.norm(b))
    x = jnp.zeros_like(b) if x0 is None else x0
    r = b - Aop(x) if x0 is not None else b
    its = 0
    while True:
        beta = float(jnp.linalg.norm(r))
        if beta / bn <= tol or its >= maxit:
            return x, its, beta / bn
        V = [r / beta]
        Z = []
        H = np.zeros((restart + 1, restart), complex)
        g = np.zeros(restart + 1, complex)
        g[0] = beta
        cs = np.zeros(restart, complex)
        sn = np.zeros(restart, complex)
        k = 0
        for j in range(restart):
            z = Cf(V[j])
            Z.append(z)
            wv = Aop(z)
            its += 1
            for _ in range(2):
                for i in range(j + 1):
                    hh = complex(jnp.vdot(V[i], wv))
                    H[i, j] += hh
                    wv = wv - hh * V[i]
            H[j + 1, j] = float(jnp.linalg.norm(wv))
            V.append(wv / H[j + 1, j] if abs(H[j + 1, j]) > 0 else wv)
            for i in range(j):
                t = np.conj(cs[i]) * H[i, j] + np.conj(sn[i]) * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t
            rr = np.sqrt(abs(H[j, j]) ** 2 + abs(H[j + 1, j]) ** 2)
            cs[j], sn[j] = H[j, j] / rr, H[j + 1, j] / rr
            H[j, j], H[j + 1, j] = rr, 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = np.conj(cs[j]) * g[j]
            k = j + 1
            if abs(g[j + 1]) / bn <= tol or its >= maxit:
                break
        y = np.linalg.solve(np.triu(H[:k, :k]), g[:k])
        x = x + sum(y[i] * Z[i] for i in range(k))
        r = b - Aop(x)


class MuInv:
    """mu(B_P)^-1 by partial fractions over ws.mu_roots; mode 'one' (default, ruled) or 'two'."""

    def __init__(self, ac, ws, tol, mode="one", maxit=500, cond="fft"):
        self.ac, self.ws, self.mode = ac, ws, mode
        self.r1, self.r2 = ws.mu_roots
        self.s1 = make_shift_solver(ac, self.r1, tol, maxit, cond)
        self.s2 = make_shift_solver(ac, self.r2, tol, maxit, cond) if mode == "two" else None
        self.cnt = {"apply": 0, "shift": 0, "S": 0, "breakdown": 0}
        self.its = []

    def __call__(self, q):
        self.cnt["apply"] += 1
        x1, i1, _, b1 = self.s1(q)
        self.cnt["shift"] += 1
        self.cnt["S"] += i1
        self.cnt["breakdown"] += int(b1)
        if self.mode == "one":
            self.its.append((i1,))
            return jnp.imag(x1) / (self.ws.a2 * np.imag(self.r1))
        x2, i2, _, b2 = self.s2(q)
        self.cnt["shift"] += 1
        self.cnt["S"] += i2
        self.cnt["breakdown"] += int(b2)
        self.its.append((i1, i2))
        return jnp.real((x1 - x2) / (self.ws.a2 * (self.r1 - self.r2)))


# ---------------------------------------------------------------------------------------------- A_lin and the inner GMRES
def polymat(cs, X, v):
    """sum_k cs[k] X^k v by Horner (X callable)."""
    acc = cs[-1] * v
    for c in cs[-2::-1]:
        acc = X(acc) + c * v
    return acc


class ALin:
    """A_lin v = E(x) v - EW_{n+1}(x) B v - EW_d(x) B (x v + B v); x = dt L (Lfun callable), B = dt L_lin."""

    def __init__(self, ws, dt, Lfun, Llin):
        self.ws, self.dt, self.Lfun, self.Llin = ws, float(dt), Lfun, Llin
        self.cnt = {"Alin": 0, "L": 0, "Llin": 0}

    def X(self, v):
        self.cnt["L"] += 1
        return self.dt * self.Lfun(v)

    def B(self, v):
        self.cnt["Llin"] += 1
        return self.dt * self.Llin(v)

    def __call__(self, v):
        """ONE Horner pass over the combined vector coefficients (as production A8): deg(E) applications of x plus one
        for x v, instead of three separate polynomials (13 -> 6 x-applications for option B; same algebra)."""
        self.cnt["Alin"] += 1
        ws = self.ws
        Bv = self.B(v)
        t = self.B(self.X(v) + Bv)
        n = max(len(ws.E), len(ws.Wnp1), len(ws.Wd))
        c = lambda a, k: a[k] if k < len(a) else 0.0  # noqa: E731
        vecs = [c(ws.E, k) * v - c(ws.Wnp1, k) * Bv - c(ws.Wd, k) * t for k in range(n)]
        acc = vecs[-1]
        for vk in vecs[-2::-1]:
            acc = vk + self.X(acc)
        return acc


class InnerGMRES:
    """M^-1 r ~ A_lin^-1 r by k GMRES iterations from zero, right-preconditioned (flexible) by Pinv, in the solve's
    scaled variables (w = production norm weights, so the inner least squares uses the same norm as the outer)."""

    def __init__(self, alin, Pinv, k, w=None):
        self.alin, self.Pinv, self.k, self.w = alin, Pinv, int(k), w
        self.cnt = {"apply": 0, "Pinv": 0}
        self.rel = []          # inner least-squares residual estimate |b - A_lin x| / |b| per application

    def __call__(self, v):
        self.cnt["apply"] += 1
        w = self.w if self.w is not None else 1.0
        b = v * w
        bn = float(jnp.linalg.norm(b))
        if bn == 0.0:
            return jnp.zeros_like(v)
        V = [b / bn]
        Z = []
        H = np.zeros((self.k + 1, self.k))
        kk = 0
        for j in range(self.k):
            zj = self.Pinv(V[j] / w) * w
            self.cnt["Pinv"] += 1
            Z.append(zj)
            q = self.alin(zj / w) * w
            for _ in range(2):
                for i in range(j + 1):
                    hh = float(jnp.vdot(V[i], q))
                    H[i, j] += hh
                    q = q - hh * V[i]
            H[j + 1, j] = float(jnp.linalg.norm(q))
            if not np.all(np.isfinite(H[:j + 2, j])):     # non-finite column: keep the iterations before it (counted)
                self.cnt["nonfinite"] = self.cnt.get("nonfinite", 0) + 1
                Z.pop()
                break
            kk = j + 1
            if H[j + 1, j] <= 1e-14 * bn:
                break
            V.append(q / H[j + 1, j])
        if kk == 0:                                       # nothing usable: fall back to P^-1 v (flagged)
            self.rel.append(float("nan"))
            z0 = self.Pinv(V[0] / w) * w
            return (z0 * bn) / w if bool(jnp.all(jnp.isfinite(z0))) else jnp.zeros_like(v)
        e1 = np.zeros(kk + 1)
        e1[0] = bn
        y, *_ = np.linalg.lstsq(H[:kk + 1, :kk], e1, rcond=None)
        x = sum(float(y[i]) * Z[i] for i in range(kk))
        self.rel.append(float(np.linalg.norm(e1 - H[:kk + 1, :kk] @ y)) / bn)
        if kk < self.k and TRUE_RES["on"]:          # early exit = a convergence claim: check it (one A_lin product)
            est = float(np.linalg.norm(e1 - H[:kk + 1, :kk] @ y))
            tr = float(jnp.linalg.norm(b - self.alin(x / w) * w))
            TRUE_RES["claims_inner"] += 1
            if tr > 1.5 * max(est, 1e-14 * bn):
                TRUE_RES["false_inner"] += 1
                TRUE_RES["log"].append({"where": "inner_gmres", "claimed": est / bn, "true": tr / bn})
        return x / w


# ---------------------------------------------------------------------------------------------- B_P with candidate (a)
def d6_symbol(N, dx):
    """symbol of -Q = -delta6/(60 dx): +64 sin^6(theta/2)/(60 dx) >= 0."""
    th = 2 * np.pi * np.fft.fftfreq(N)
    return 64.0 * np.sin(th / 2) ** 6 / (60.0 * dx)


class AcRestA(AcRest):
    """B_P = dt L_ac with E28 T7 candidate (a) at rest: L_ac v = -sum_d D6_d(Ahat_d v) + sum_d Q_d(|Ahat_d| v),
    Q_d = delta6_d/(60 dx), |Ahat_d| = Ahat_d^2 / c_e (exact at rest: eigenvalues 0, +-c_e), c_e^2 = alpha + beta eta.
    At rest |Ahat_d| v = (pi/c_e, c_e m_d e_d, eta pi/c_e), so the shifted solve still reduces to ONE scalar equation in
    pi (derived in E29 LOG 2026-10-09), now with nested directional inverses K_d = r I - dt Q_d(c_e .):
       S pi = R pi - dt^2 sum_d [alpha D_d K_d^-1 D_d pi + beta D_d(eta K_d^-1 D_d pi)],
       R pi = r pi - dt sum_d [alpha Q_d(pi/c_e) + beta Q_d(eta pi/c_e)],
       rhs = -(alpha q_rho + beta q_E) + dt sum_d [alpha D_d K_d^-1 q_d + beta D_d(eta K_d^-1 q_d)],
       back: m_d = -K_d^-1(q_d + dt D_d pi), rho = (-q_rho - dt div m + dt sum_d Q_d(pi/c_e))/r,
             E = (-q_E - dt div(eta m) + dt sum_d Q_d(eta pi/c_e))/r.
    K_d^-1 by FFT-preconditioned Richardson along axis d (constant-coefficient inverse at mean c_e), to tol_K
    (|K| >= |r|: well conditioned).  S is scaled by 1/r so the FFT conditioner is O(1) like the central case."""

    def __init__(self, gas, un, dx, dt, diagLEE=None, w_override=None, tol_K=1e-12, maxit_K=60, diss_speed="ce"):
        """diss_speed 'ce' = candidate (a) exactly (|Ahat| of the heat-consistent matrix itself); 'c' = arm (a'): the same
        matrix |Ahat| rescaled by c/c_e so that the acoustic grid-scale dissipation speed equals the ADIABATIC c used
        by J / A_lin (eigenvectors unchanged; at w = 0 identical to (a))."""
        super().__init__(gas, un, dx, dt, diagLEE, w_override)
        self.ce = jnp.sqrt(self.al + self.be * self.et)
        rho, vel, p = gas.prim(un)
        s = jnp.sqrt(gas.gamma * p / rho) / self.ce if diss_speed == "c" else jnp.ones_like(self.ce)
        self.g1 = s / self.ce          # multiplies pi in the rho / E dissipation rows
        self.g2 = s * self.ce          # momentum dissipation speed
        self.cebar = float(jnp.mean(self.g2))
        self.ce2bar = float(jnp.mean(self.ce * self.ce))
        N = un.shape[1]
        self.d6 = d6_symbol(N, dx)
        self.s6 = s6_symbol(N, dx)
        self.tol_K, self.maxit_K = tol_K, maxit_K
        self.nK = 0

    def Q(self, v, d):
        return delta6(v, d) / (60.0 * self.dx)

    def apply(self, v):
        dx, dt = self.dx, self.dt
        pi = self.al * v[0] + self.be * v[4]
        divm = sum(D6(v[1 + d], d, dx) for d in range(3))
        divem = sum(D6(self.et * v[1 + d], d, dx) for d in range(3))
        qr = sum(self.Q(self.g1 * pi, d) for d in range(3))
        qe = sum(self.Q(self.g1 * self.et * pi, d) for d in range(3))
        out = [-divm + qr]
        for d in range(3):
            out.append(-D6(pi, d, dx) + self.Q(self.g2 * v[1 + d], d))
        out.append(-divem + qe)
        return dt * jnp.stack(out)

    def Kinv(self, v, d, a):
        """K_d^-1 v, K_d = a I - dt Q_d(c_e .), FFT-preconditioned Richardson to tol_K (jittable while_loop)."""
        shp = [1, 1, 1]
        shp[d] = -1
        sym = jnp.asarray((a + self.dt * self.cebar * self.d6).reshape(shp))
        Pc = lambda r: jnp.fft.ifft(jnp.fft.fft(r, axis=d) / sym, axis=d)  # noqa: E731
        Kop = lambda x: a * x - self.dt * self.Q(self.g2 * x, d)  # noqa: E731
        vn = jnp.linalg.norm(v)
        tol = self.tol_K * vn

        def cond(st):
            x, r, it = st
            return jnp.logical_and(jnp.linalg.norm(r) > tol, it < self.maxit_K)

        def body(st):
            x, r, it = st
            x = x + Pc(r)
            return x, v - Kop(x), it + 1
        x0 = Pc(v)
        x, r, it = jax.lax.while_loop(cond, body, (x0, v - Kop(x0), 0))
        return x

    def R(self, pi, a):
        return a * pi - self.dt * sum(self.al * self.Q(self.g1 * pi, d) + self.be * self.Q(self.g1 * self.et * pi, d)
                                      for d in range(3))

    def S(self, q, a):
        dx, dt = self.dx, self.dt
        acc = 0.0
        for d in range(3):
            y = self.Kinv(D6(q, d, dx), d, a)
            acc = acc + self.al * D6(y, d, dx) + self.be * D6(self.et * y, d, dx)
        return (self.R(q, a) - dt * dt * acc) / a

    def rhs(self, p, a):
        dx, dt = self.dx, self.dt
        acc = 0.0
        for d in range(3):
            y = self.Kinv(p[1 + d], d, a)
            acc = acc + self.al * D6(y, d, dx) + self.be * D6(self.et * y, d, dx)
        return (-(self.al * p[0] + self.be * p[4]) + dt * acc) / a

    def back(self, p, pi, a):
        dx, dt = self.dx, self.dt
        m = [-self.Kinv(p[1 + d] + dt * D6(pi, d, dx), d, a) for d in range(3)]
        qr = sum(self.Q(self.g1 * pi, d) for d in range(3))
        qe = sum(self.Q(self.g1 * self.et * pi, d) for d in range(3))
        drho = (-p[0] - dt * sum(D6(m[d], d, dx) for d in range(3)) + dt * qr) / a
        dE = (-p[4] - dt * sum(D6(self.et * m[d], d, dx) for d in range(3)) + dt * qe) / a
        return jnp.stack([drho, m[0], m[1], m[2], dE])

    def fft_cond(self, a):
        N = self.d6.size
        dt, c, c2 = self.dt, self.cebar, self.ce2bar
        d6 = [self.d6.reshape([-1 if i == d else 1 for i in range(3)]) for d in range(3)]
        s6 = [self.s6.reshape([-1 if i == d else 1 for i in range(3)]) for d in range(3)]
        sym = a + dt * c * (d6[0] + d6[1] + d6[2])
        for d in range(3):
            sym = sym + dt * dt * c2 * s6[d] ** 2 / (a + dt * c * d6[d])
        sym = jnp.asarray(sym / a * np.ones((N, N, N)))
        return lambda v: jnp.fft.ifftn(jnp.fft.fftn(v) / sym)


class ConvFace:
    """L_conv, FACE-based frozen form (E29 P6 gap decomposition, link J5): the exact jvp at u_n of the replica residual
    'primitive linear upwind-5 reconstruction + Roe flux with |A| frozen at the base state's face Roe averages'.
    Linear in v by construction (|A| does not move); differs from the real J only by HLLC-vs-Roe and the dropped
    d|A|/du (P6: 3e-3 / 2.5e-3 on TGV 16^3, against 7 % for the cell-centred ConvLin)."""

    _cache = {}

    def __init__(self, gas, un, dx):
        from p6_gap_decomp import Replica
        self.un = un
        key = (gas.gamma, gas.R, float(dx))
        if key not in ConvFace._cache:
            def jv(ub, v, _g=gas, _dx=float(dx)):
                rep = Replica(_g, _dx, "roe_frozen", "prim", ubase=ub)
                return jax.jvp(rep.f, (ub,), (v,))[1]
            ConvFace._cache[key] = jax.jit(jv)
        self._j = ConvFace._cache[key]

    def apply_real(self, v):
        return self._j(self.un, v)


# ---------------------------------------------------------------------------------------------- Doppler-aware B_P (arm)
class AcF2A:
    """EXPLORATORY ARM (not the spec structure): heat-consistent acoustic operator BOOSTED to the local velocity (E28 T6
    'F2', 3D) with candidate-(a) dissipation:  Ahat_d(u) = T(u)^-1 (Ahat0_d + u_d I) T(u),
    T(u): (rho, m - u rho, E - u.m + |u|^2/2 rho);  |Ahat_d(u)| = T^-1 p_d(Ahat0_d + u_d) T, p_d the quadratic
    interpolating |lambda| at u_d - c_e, u_d, u_d + c_e.  L v = sum_d [-D6_d(Ahat_d v) + Q_d(|Ahat_d| v)], B = dt L.
    Reduces to AcRestA at u = 0 and to ConvLin (exact Euler) at w = 0.  No elimination is derived for variable u
    (E28 T7): the shifted solve is flexible complex GMRES on (B - a) right-preconditioned by the at-rest (a) elimination
    solve (AcRestA, COCG to tol_c)."""

    def __init__(self, gas, un, dx, dt, diagLEE=None, w_override=None):
        self.rest = AcRestA(gas, un, dx, dt, diagLEE, w_override)
        r = self.rest
        self.dx, self.dt = r.dx, r.dt
        rho, vel, p = gas.prim(un)
        self.vel = vel
        self.al, self.be, self.et, self.ce = r.al, r.be, r.et, r.ce
        self.w = r.w
        self.cmean = r.cmean

    def T(self, v):
        u = self.vel
        mp = v[1:4] - u * v[0]
        Ep = v[4] - jnp.sum(u * v[1:4], axis=0) + 0.5 * jnp.sum(u * u, axis=0) * v[0]
        return jnp.concatenate([v[0:1], mp, Ep[None]])

    def Ti(self, v):
        u = self.vel
        m = v[1:4] + u * v[0]
        E = v[4] + jnp.sum(u * v[1:4], axis=0) + 0.5 * jnp.sum(u * u, axis=0) * v[0]
        return jnp.concatenate([v[0:1], m, E[None]])

    def A0u(self, vp, d):
        """(Ahat0_d + u_d I) applied in rest-frame variables."""
        pi = self.al * vp[0] + self.be * vp[4]
        out = jnp.stack([vp[1 + d], pi * (d == 0), pi * (d == 1), pi * (d == 2), self.et * vp[1 + d]])
        return out + self.vel[d] * vp

    def absA0u(self, vp, d):
        ud, c = self.vel[d], self.ce
        l1, l2, l3 = ud - c, ud, ud + c
        f1, f2, f3 = jnp.abs(l1), jnp.abs(l2), jnp.abs(l3)
        d12 = (f2 - f1) / (l2 - l1)
        d23 = (f3 - f2) / (l3 - l2)
        d123 = (d23 - d12) / (l3 - l1)
        c2 = d123
        c1 = d12 - d123 * (l1 + l2)
        c0 = f1 - d12 * l1 + d123 * l1 * l2
        a1 = self.A0u(vp, d)
        return c0 * vp + c1 * a1 + c2 * self.A0u(a1, d)

    def apply_real(self, v):
        vp = self.T(v)
        out = 0.0
        for d in range(3):
            out = out - D6(self.Ti(self.A0u(vp, d)), d + 1, self.dx) + delta6(self.Ti(self.absA0u(vp, d)), d + 1) / (60.0 * self.dx)
        return self.dt * out

    def apply(self, v):
        if jnp.iscomplexobj(v):
            return self.apply_real(jnp.real(v)) + 1j * self.apply_real(jnp.imag(v))
        return self.apply_real(v)


class MuInvF2:
    """mu(B_F2)^-1 by ONE complex shifted solve (B real): flexible GMRES on (B - a) right-preconditioned by the at-rest
    candidate-(a) elimination solve to tol_c."""

    def __init__(self, ac, ws, tol, tol_c=1e-2, restart=30, maxit=300):
        self.ac, self.ws, self.tol = ac, ws, tol
        self.a = ws.mu_roots[0]
        a = complex(self.a)
        Bj = jax.jit(ac.apply)
        self.Aop = lambda x: Bj(x) - a * x  # noqa: E731
        self.prec_solve = make_shift_solver(ac.rest, a, tol_c, maxit=100)
        self.restart, self.maxit = restart, maxit
        self.cnt = {"apply": 0, "shift": 0, "S": 0, "breakdown": 0, "Bmv": 0}
        self.its = []

    def __call__(self, q):
        self.cnt["apply"] += 1
        qc = jnp.asarray(q, dtype=complex)

        def C(v):
            x, its, _, brk = self.prec_solve(v)
            self.cnt["S"] += its
            self.cnt["breakdown"] += int(brk)
            return x
        x, its, rel = gmres_c(self.Aop, qc, self.tol, C, restart=self.restart, maxit=self.maxit)
        self.cnt["Bmv"] += its
        self.cnt["shift"] += 1
        if TRUE_RES["on"]:
            tr = float(jnp.linalg.norm(qc - self.Aop(x)) / jnp.linalg.norm(qc))
            TRUE_RES["claims_S"] += 1
            if tr > 1.5 * max(rel, self.tol):
                TRUE_RES["false_S"] += 1
                TRUE_RES["log"].append({"where": "F2_gmres", "claimed": float(rel), "true": tr})
        self.its.append((its,))
        return jnp.imag(x) / (self.ws.a2 * np.imag(self.a))
__EOF_E29__
mv -f E29_acoustic_factor_3D/code/e29_ops.py.deploytmp E29_acoustic_factor_3D/code/e29_ops.py
mkdir -p E29_acoustic_factor_3D/code; cat > E29_acoustic_factor_3D/code/e29_step.py.deploytmp <<'__EOF_E29__'
"""E29 3D step driver (laptop CPU now; the same driver is the candidate cluster harness).  Owner: lane A1.

The implicit-slope step with production pieces IMPORTED READ-ONLY (never re-implemented):
  e8_step.Step8      f (linear-weight JAX-Fluids residual, counted), jfd_n (FD product, eps 1e-7, f_n reused), Geval
                     (true residual, 2 f), L = exact heat JVP at u_n (Lop, counted), Norm of u_n
  e8_step.pred_exactL_pc   exact-L SBDF2 predictor (tau_P 1e-3, tau_cg_pred 1e-3)
  e10_reuse.GCRO / Kept    GCRO(10), kept space carried across the step's passes (item 1), flexible (Z stored)
  e10_lev6 6c heat block   (production M_heat: five factors (I - gamma dt L_k) by Jacobi-CG 1e-3 + one exact-L
                           Richardson correction each)
  e15_gpu.E1Rule + e25_guard (guard |G_k| <= c |G0|, c = 1e-3 heaters / TGV; floor band ON: rescue pass at tau_in/10)
The step algebra (F, Lhs, A) uses the WeightSet coefficients (E28 e28_precond F8w / Lhs8w / A8w; option B = production
to round-off, checked by test_e29_step.py).  Item 2 OFF (true G every pass); items 3 and 5 OFF (full chord with the
W_d term, as spec E29 section 1 writes A; the heaters' production item 3 = A without the W_d term is a declared
deviation, see LOG / draft spec).  Caps 10 passes / 100 inner; tau_in 3e-3 (flow family, E26 'gt' arm).

Preconditioners (form):
  'H'      production 6c heat block only (the base).
  'AC'     the E29 preconditioner: k GMRES iterations on A_lin from zero, right-preconditioned (flexible) by
           P^-1 = mu(B_P)^-1 M_heat^-1 (heat FIRST); mu^-1 by ONE complex shifted solve (pi-elimination + COCG/FFT to
           tau_ac).  k = 1 is the plain product mu(B_P)^-1 M_heat^-1 (GCRO is scale-invariant).
  'ACrev'  control: mu^-1 applied BEFORE the heat block (spec: catastrophic; one confirming run).
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E29 = os.path.dirname(HERE)
EXP = os.path.dirname(E29)
sys.path.insert(0, HERE)
import e29_jxf as JX  # noqa: E402  (sets sys.path for E8 / E10 / E17 / cost code)

for p in (os.path.join(EXP, "E15_final_config_validation", "code"), os.path.join(EXP, "E25_e1_guard", "code"),
          os.path.join(EXP, "E12_cheap_variant_decisive", "code"), os.path.join(EXP, "E28_acoustic_factor_F123", "code")):
    if p not in sys.path:
        sys.path.append(p)

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import e6_core as C  # noqa: E402
import e8_scheme as S6  # noqa: E402
import e8_step as S8  # noqa: E402
import e10_reuse as R  # noqa: E402
import e29_ops as O  # noqa: E402
from e28_weights import WeightSet  # noqa: E402

_F = {}


def _rules():
    """e15_gpu.E1Rule guarded by e25_guard (band on).  e15_gpu is pure python at import."""
    if "F" not in _F:
        import e15_gpu as F
        import e25_guard as GD
        F.R = R
        _F["F"], _F["GD"] = F, GD
    return _F["F"], _F["GD"]


def F8w(ws, L, dt, un, Nn, Nn1):
    n = max(len(ws.P), len(ws.Wn), len(ws.Wnm1))
    c = lambda a, k: a[k] if k < len(a) else 0.0  # noqa: E731
    return S6.horner(L, [c(ws.P, k) * un + dt * c(ws.Wn, k) * Nn + dt * c(ws.Wnm1, k) * Nn1 for k in range(n)], dt)


def Lhs8w(ws, L, dt, u, Nu, Ndu):
    n = max(len(ws.E), len(ws.Wnp1), len(ws.Wd))
    c = lambda a, k: a[k] if k < len(a) else 0.0  # noqa: E731
    return S6.horner(L, [c(ws.E, k) * u - dt * c(ws.Wnp1, k) * Nu - dt ** 2 * c(ws.Wd, k) * Ndu for k in range(n)], dt)


def A8w(ws, L, dt, v, Jv, JJv):
    h1 = Jv - L(v)
    h2 = JJv - L(Jv)
    n = max(len(ws.E), len(ws.Wnp1), len(ws.Wd))
    c = lambda a, k: a[k] if k < len(a) else 0.0  # noqa: E731
    return S6.horner(L, [c(ws.E, k) * v - dt * c(ws.Wnp1, k) * h1 - dt ** 2 * c(ws.Wd, k) * h2 for k in range(n)], dt)


class GCROTrue(R.GCRO):
    """Production GCRO(10) + the standing true-residual rule (coordinator 2026-10-09, after E28 T1's false
    convergences): at every 'ok' claim the true residual |b - A delta| is computed (one chord product = 2 f, counted by
    the step's f counter); if it exceeds 1.5 x max(claimed residual, tol |b|) the solve CONTINUES from the true
    residual (same kept space; the remaining new-vector budget = maxnew - used) and the event is logged."""

    def solve(self, b, kept):
        from e29_ops import TRUE_RES
        bn = R.l2(b)
        maxnew0 = self.maxnew
        delta, used, events, rhs = None, 0, [], b
        try:
            while True:
                self.maxnew = maxnew0 - used
                d, r, h1, h2, rec = R.GCRO.solve(self, rhs, kept)
                used += rec["new"]
                delta = d if delta is None else delta + d
                if rec["status"] != "ok" or not TRUE_RES["on"]:
                    break
                rt = b - self.As(delta)[0]
                tn = R.l2(rt)
                TRUE_RES["claims_outer"] += 1
                claim = max(R.l2(r), self.tol * bn)
                events.append({"claimed_rel": R.l2(r) / bn, "true_rel": tn / bn})
                if tn <= 1.5 * claim or TRUE_RES.get("monitor_only", False):   # monitor-only (2026-10-10)
                    if tn > 1.5 * claim:
                        TRUE_RES["false_outer"] += 1
                        TRUE_RES["log"].append({"where": "outer_gcro(monitor)", "claimed": R.l2(r) / bn, "true": tn / bn})
                    r = rt
                    break
                TRUE_RES["false_outer"] += 1
                TRUE_RES["log"].append({"where": "outer_gcro", "claimed": R.l2(r) / bn, "true": tn / bn})
                rec["status"] = "false_converged"
                if used >= maxnew0 or (len(events) > 1 and rec["new"] == 0):   # budget gone / no progress possible
                    rec["status"] = "inner_cap" if used >= maxnew0 else "false_converged_stuck"
                    rec["status"] = "inner_cap"
                    r = rt
                    break
                rhs = rt
        finally:
            self.maxnew = maxnew0
        rec["new"] = used
        rec["true_checks"] = events
        rec["final_rel"] = R.l2(r) / bn if bn > 0 else None
        return delta, r, None, None, rec


class Cx:
    """Minimal context for Step8: ops + gas."""

    def __init__(self, S, ops):
        self.S, self.ops = S, ops
        self.gas = JX.gas_of(S)


def heat_block_class():
    return S8.mheat_class({"prec_heat": "l6c"})


class AcPrec:
    """The E29 preconditioner object, physical units in and out (the caller scales).  Counters and walls kept."""

    def __init__(self, st, mh, form, k=2, tau_ac=1e-6, mu_mode="one", w_mode="hc", ac_maxit=500, tau_cg=None,
                 llin="cell", bp="c6", xL="exact", visc="on", heat="T"):
        """llin: 'cell' (ConvLin, cell-centred frozen coefficients) | 'face' (ConvFace, P6 link J5).
        bp: 'c6' (spec: central-6 B_P) | 'a' (E28 T7 candidate (a) at rest, AcRestA).
        xL: 'exact' (x = dt L, the step's exact heat JVP, inside A_lin) | 'frozen' (frozen-kappa energy-row L_k, the
            6c factors' operator: cheaper, no kappa' / rho-m coupling; the outer GCRO corrects).
        visc: 'on' (L_visc = jvp of the viscous residual) | 'off' (dropped from L_lin; mu = 1e-6 cases).
        heat: DEFAULT 'T' since 2026-10-10 (coordinator: provisional gate base, confirmed on the production GPU code);
            'prod' = production 6c (labelled CONTROL arm only).
            'prod' (production 6c block on the energy row; rho, m pass through) | 'T' (the same 6c block applied in
            TEMPERATURE form: E(x) is block-triangular because x = dt L has only an energy row and L acts on T(rho,m,E);
            its exact inverse keeps rho, m and sets dE = M_EE^-1(r_E - e_T(r)) + e_T(r), with
            e_T = u.dm - |u|^2/2 drho + c_v T drho the energy change at fixed temperature (isothermal slaving).
            The production form handles the rho/m -> E coupling only through one Richardson correction per factor,
            which is 512x off on a rho-noise vector at CFL 8 (E29 LOG); one change, inside P only)."""
        """tau_cg: heat CG tolerance of the heat block INSIDE this preconditioner (None = the step's production 1e-3);
        when given, a separate 6c block with that tolerance is built here (parameter, coordinator 2026-10-09)."""
        if tau_cg is not None:
            mh = heat_block_class()(st.ops, st.un, st.dt, float(tau_cg))
        self.tau_cg = st.c["tau_cg"] if tau_cg is None else float(tau_cg)
        self.st, self.mh, self.form, self.k = st, mh, form, int(k)
        ws, dt, un, ops = st.ws, st.dt, st.un, st.ops
        g, Rg = st.cx.gas
        self.gas = O.Gas(g, Rg)
        dx = 1.0 / un.shape[1]
        t0 = time.perf_counter()
        sc = ops.sc
        Tn = sc.temperature(un)
        kf = sc.kappa_faces(Tn)
        diagLEE = sc.diagK(kf) / (un[0] * sc.cv)             # frozen-kappa energy-row heat diagonal (1/time)
        import functools
        AC = {"c6": O.AcRest, "a": O.AcRestA, "ac": functools.partial(O.AcRestA, diss_speed="c"), "f2k": O.AcF2A}[bp]
        self.ac = AC(self.gas, un, dx, dt, diagLEE=diagLEE if w_mode == "hc" else None)
        self.llin_kind, self.bp = llin, bp
        self.w_mean = float(jnp.mean(self.ac.w))
        self.w_max = float(jnp.max(self.ac.w))
        self.mu = O.MuInv(self.ac, ws, tau_ac, mode=mu_mode, maxit=ac_maxit) if bp != "f2k" else             O.MuInvF2(self.ac, ws, tau_ac)
        if llin == "cell":
            self.conv = O.ConvLin(self.gas, un, dx)
            conv_j = jax.jit(self.conv.apply_real)
        else:
            self.conv = O.ConvFace(self.gas, un, dx)
            conv_j = self.conv.apply_real
        jV = getattr(ops, "_jV", None)             # production Ops has no viscous-only residual (cluster: visc='off')
        assert visc == "off" or jV is not None, "visc='on' needs ops._jV (laptop e29_jxf.make_ops)"
        self.nLlin = 0

        def Llin(v):
            self.nLlin += 1
            return conv_j(v) + jV(un, v) if visc == "on" else conv_j(v)
        self.Llin = Llin
        self.xL = xL
        self.Lx = st.L if xL == "exact" else S6.Lop(ops, un, "frozen")
        alin0 = O.ALin(ws, dt, self.Lx, Llin)

        def alin_timed(v):
            t1 = time.perf_counter()
            z = alin0(v)
            jax.block_until_ready(z)
            self.tim["alin"] += time.perf_counter() - t1
            return z
        alin_timed.cnt = alin0.cnt
        self.alin = alin_timed
        self.inner = O.InnerGMRES(self.alin, self.Pinv, self.k, w=st.norm.w)
        self.tim = {"heat": 0.0, "mu": 0.0, "alin": 0.0, "total": 0.0}
        self.heat_mode = heat
        if heat == "T":
            rho_n, vel_n, p_n = self.gas.prim(un)
            self._u = vel_n
            self._cvT = self.gas.cv * p_n / (rho_n * self.gas.R)
        self.t_build = time.perf_counter() - t0
        self.n_apply = 0
        self.n_heat = 0

    def heat(self, v):
        t0 = time.perf_counter()
        if self.heat_mode == "T":
            eT = jnp.sum(self._u * v[1:4], axis=0) - 0.5 * jnp.sum(self._u ** 2, axis=0) * v[0] + self._cvT * v[0]
            w = jnp.zeros_like(v).at[4].set(v[4] - eT)
            z = v.at[4].set(self.mh.apply(w)[4] + eT)
        else:
            z = self.mh.apply(v)
        jax.block_until_ready(z)
        self.n_heat += 1
        self.tim["heat"] += time.perf_counter() - t0
        return z

    def muinv(self, v):
        t0 = time.perf_counter()
        z = self.mu(v)
        jax.block_until_ready(z)
        self.tim["mu"] += time.perf_counter() - t0
        return z

    def Pinv(self, v):
        if self.form == "HT":                      # control: heat block only (temperature form if heat='T'), no mu^-1
            return self.heat(v)
        if self.form == "ACrev":
            return self.heat(self.muinv(v))
        return self.muinv(self.heat(v))

    def apply(self, v):
        t0 = time.perf_counter()
        self.n_apply += 1
        z = self.Pinv(v) if self.k == 1 else self.inner(v)
        jax.block_until_ready(z)
        self.tim["total"] += time.perf_counter() - t0
        return z

    def counters(self):
        return {"Minv": self.n_apply, "heat_blocks": self.n_heat, "mu_apply": self.mu.cnt["apply"],
                "shift_solves": self.mu.cnt["shift"], "S_matvecs": self.mu.cnt["S"], "cocg_breakdown":
                self.mu.cnt["breakdown"], "Alin": self.alin.cnt["Alin"], "L_in_Alin": self.alin.cnt["L"],
                "Llin": self.nLlin, "tau_cg": self.tau_cg,
                "heat_cg_its": sum(int(x[0]) for app in self.mh.log for x in app),
                "heat_n_Lx": getattr(self.mh, "n_Lx", 0), "w_mean": self.w_mean, "w_max": self.w_max,
                "S_its_per_solve": [int(x[0]) for x in self.mu.its],
                "inner_rel_median": float(np.median(self.inner.rel)) if self.inner.rel else None,
                "inner_rel_max": float(np.max(self.inner.rel)) if self.inner.rel else None}


class Step29(S8.Step8):
    """One implicit-slope step.  hist: un, un1, fn, fn1 and (un2, fn2) or Jfn (step 1)."""

    def __init__(self, cx, hist, dt, ws, state_key, cfg=None):
        c = {"tau_P": 1e-3, "tau_cg_pred": 1e-3, "tau_cg": 1e-3, "tau_in": 3e-3, "inner_cap": 100, "outer_cap": 10,
             "restart": 10}
        c.update(cfg or {})
        super().__init__(cx, hist, dt, c)
        self.ws = ws
        self.state_key = state_key
        self._e1_d, self._e1_forced, self._e1_extrap = [], set(), False
        self.e_hist = list(hist.get("e_hist", []))
        self._lastGd = None
        self._Nh = None

    # e_est for the E1 rule (verbatim logic of e12 StepS2.s2_eest)
    def s2_eest(self):
        Gd = self._lastGd
        if Gd is None or Gd.get("N") is None or Gd.get("Nd") is None:
            return None
        if self._Nh is None:
            h, L = self.h, self.L
            Nn, Nn1 = h["fn"] - L(h["un"]), h["fn1"] - L(h["un1"])
            self._Nh = (Nn, Nn1, h["fn2"] - L(h["un2"]), None) if h.get("un2") is not None else \
                (Nn, Nn1, None, h["Jfn"] - L(h["fn"]))
        Nn, Nn1, Nn2, Ndn = self._Nh
        vec, _ = S8.FM.eest2_vec(self.dt, Gd["N"], Gd["Nd"], Nn, Nn1, Nn2=Nn2, Ndn=Ndn)
        return float(self.norm(vec))

    def heat_xmax(self, iters=20):
        """Heat |x|max of the step: (a) stencil estimate dt (56/27) max|diag L_EE| (frozen kappa; E28 convention), (b)
        power iteration (iters exact-L applications on the energy field of a random vector; diagnostic, NOT counted)."""
        sc = self.ops.sc
        Tn = sc.temperature(self.un)
        kf = sc.kappa_faces(Tn)
        dg = float(jnp.max(jnp.abs(sc.diagK(kf) / (self.un[0] * sc.cv))))
        v = jnp.zeros_like(self.un).at[4].set(jnp.asarray(np.random.default_rng(1).standard_normal(self.un.shape[1:])))
        lam = 0.0
        for _ in range(iters):
            y = self.ops._jG(self.un, v)
            y = jnp.zeros_like(y).at[4].set(y[4])
            lam = float(jnp.linalg.norm(y) / jnp.linalg.norm(v))
            v = y / jnp.linalg.norm(y)
        return {"xmax_stencil": self.dt * dg * 56.0 / 27.0, "xmax_power": self.dt * lam}

    def Geval(self, u, F):
        fu = self.f(u)
        nfu = S6.f_(S6._n2(fu))
        e = S8.EPS_C * (1.0 + S6.f_(S6._n2(u))) / nfu if nfu > 0 else 0.0
        Jfu = (self.f(u + e * fu) - fu) / e if e > 0 else jnp.zeros_like(fu)
        N, Nd = fu - self.L(u), Jfu - self.L(fu)
        lhs = Lhs8w(self.ws, self.L, self.dt, u, N, Nd)
        Gd = {"fu": fu, "Jfu": Jfu, "N": N, "Nd": Nd, "lhs": lhs, "e": e}
        self._lastGd = Gd
        return F - lhs, Gd

    def A(self, v):
        Jv = self.jfd_n(v)
        return A8w(self.ws, self.L, self.dt, v, Jv, self.jfd_n(Jv))

    def run(self, form="H", popts=None):
        F_, GD = _rules()
        GD.install(F_, self.state_key, band=True)
        c, h, dt, ops, L, nrm = self.c, self.h, self.dt, self.ops, self.L, self.norm
        w = nrm.w
        un, un1, fn, fn1 = h["un"], h["un1"], h["fn"], h["fn1"]
        t_start = time.perf_counter()
        tm = {}

        def T(name, fn_):
            t0 = time.perf_counter()
            out = S8._sync_tree(fn_())
            tm[name] = tm.get(name, 0.0) + time.perf_counter() - t0
            return out
        Nn, Nn1 = T("history", lambda: (fn - L(un), fn1 - L(un1)))
        uP, pinfo, _ = T("predictor", lambda: S8.pred_exactL_pc(ops, un, un1, Nn, Nn1, dt, c["tau_P"], c["tau_cg_pred"]))
        F = T("F", lambda: F8w(self.ws, L, dt, un, Nn, Nn1))
        t0 = time.perf_counter()
        mh = heat_block_class()(ops, un, dt, c["tau_cg"])
        prec = None
        if form != "H":
            prec = AcPrec(self, mh, form, **(popts or {}))
        tm["build"] = time.perf_counter() - t0
        nA = [0]
        tA = [0.0]

        def As(zs):
            t1 = time.perf_counter()
            out = S8._sync_tree(self.A(zs / w) * w)
            tA[0] += time.perf_counter() - t1
            nA[0] += 1
            return out, None, None
        tM = [0.0]

        def Ms(vs):
            t1 = time.perf_counter()
            z = mh.apply(vs / w) if prec is None else prec.apply(vs / w)
            z = S8._sync_tree(z * w)
            tM[0] += time.perf_counter() - t1
            return z
        G0, Gd = T("G", lambda: self.Geval(uP, F))
        g0 = nrm(G0)
        xinfo = self.heat_xmax() if self.c.get("xmax", True) else None
        rule = F_.E1Rule(g0, self)
        vec_bytes = int(np.prod(un.shape)) * 8
        cap_pairs = max(10, min(200, int(10e9 // (2 * vec_bytes))))
        solver = GCROTrue(As, Ms, c["restart"], c["tau_in"], c["inner_cap"], cap_pairs)
        tr0 = dict(O.TRUE_RES, log=None)
        kept = R.Kept()
        outer = []
        status, fired = "not_converged", "cap_hit"
        u, r = uP, G0
        ok0 = math.isfinite(g0) and bool(S6._isfin(G0))
        if not ok0:
            status, fired = "nonfinite", "nonfinite_before_solve"
        k = 0
        while ok0:
            armed = getattr(rule, "band", {}).get("outcome") == "armed_not_run"
            if k >= c["outer_cap"] and not armed:      # pass cap 10 (a rescue armed at pass 10 still runs)
                break
            t1 = time.perf_counter()
            dS, rS, _, _, srec = solver.solve(r * w, kept)
            d = S8._sync_tree(dS / w)
            tm["solve"] = tm.get("solve", 0.0) + time.perf_counter() - t1
            self._e1_d.append(float(nrm(d)))
            u = u + d
            G1, Gd1 = T("G", lambda: self.Geval(u, F))
            g1 = nrm(G1)
            st0, kind, thr = rule.update(g1)
            outer.append({"k": k + 1, "its": srec["new"], "status": srec["status"], "G_over_G0": g1 / g0,
                          "true_checks": srec.get("true_checks"),
                          "d": self._e1_d[-1], "kept": kept.n, "clause": kind,
                          "rescue": bool(rule.band.get("rescue_pass") == k + 1)})
            k += 1
            if not bool(S6._isfin(u)) or not math.isfinite(g1):
                status, fired = "nonfinite", "nonfinite"
                break
            if st0:
                status, fired = ("failed_stop_rule" if kind.startswith("FAIL") else "ok"), kind
                break
            r = G1
        if fired == "cap_hit":
            status = "failed_stop_rule"
        if O.TRUE_RES["on"]:                       # assert-backed: every 'ok' pass carried a true-residual check
            assert all(o["true_checks"] for o in outer if o["status"] == "ok"), "true-residual rule not applied"
        e_acc = self.s2_eest() if status == "ok" else None
        info = {"status": status, "stop": fired, "passes": len(outer), "G0": g0, "outer": outer,
                "inner_its": [o["its"] for o in outer], "inner_total": sum(o["its"] for o in outer),
                "inner_cap_hit": any(o["its"] >= c["inner_cap"] and o["status"] != "ok" for o in outer),
                "guard": rule.guard_summary(), "n_f": self.nf, "n_L": L.n, "n_A": nA[0], "A_s": tA[0], "Minv_s": tM[0],
                "phases_s": tm, "wall_s": time.perf_counter() - t_start, "pred_its": pinfo.get("fgmres_its"),
                "heat_cg_its": sum(int(x[0]) for app in mh.log for x in app), "heat_n_Lx": getattr(mh, "n_Lx", 0),
                "form": form, "popts": dict(popts or {}), "e_est_accept": e_acc, "heat_x": xinfo,
                "true_res": {k: O.TRUE_RES[k] - tr0[k] for k in tr0 if k not in ("on", "log")}}
        if prec is not None:
            info["prec"] = prec.counters()
            info["prec"]["walls"] = dict(prec.tim)
            info["prec"]["build_s"] = prec.t_build
            info["n_L_total"] = L.n                    # L counter includes A_lin's x applications (same Lop)
        fu = self._lastGd["fu"] if self._lastGd is not None else None
        return u, fu, info


# ------------------------------------------------------------------------------------------------ march helpers
def rk3(ops, u, dt, n):
    f = ops._f
    for _ in range(n):
        u1 = u + dt * f(u)
        u2 = 0.75 * u + 0.25 * (u1 + dt * f(u1))
        u = u / 3.0 + (2.0 / 3.0) * (u2 + dt * f(u2))
    return u


def acoustic_cfl(gas, u, dt):
    g, Rg = gas
    rho = u[0]
    vel = u[1:4] / rho
    p = (g - 1) * (u[4] - 0.5 * jnp.sum(u[1:4] * vel, axis=0))
    c = jnp.sqrt(g * p / rho)
    vmax = float(jnp.max(c + jnp.sqrt(jnp.sum(vel ** 2, axis=0))))
    return vmax * dt * u.shape[1], vmax


def march(cx, ws, state_key, M, nsteps, form="H", popts=None, cfg=None, log=None, u0=None, wall_limit=None):
    """1 RK3 start interval (ceil(M) substeps of dt/ceil(M), production convention) + nsteps scheme steps.
    Returns dict with per-step info, end state, end time, start f-calls."""
    S, ops = cx.S, cx.ops
    h = S.h_rk3
    dt = M * h
    u0 = S.u if u0 is None else u0
    ns = int(math.ceil(M - 1e-12))
    t0 = time.perf_counter()
    un = rk3(ops, u0, dt / ns, ns)
    start = {"f": 3 * ns, "wall_s": time.perf_counter() - t0}
    fn, fn1 = ops._f(un), ops._f(u0)
    e = S8.EPS_C * (1.0 + S6.f_(S6._n2(un))) / S6.f_(S6._n2(fn))
    hist = {"un": un, "un1": u0, "fn": fn, "fn1": fn1, "Jfn": (ops._f(un + e * fn) - fn) / e}
    start["f"] += 3
    steps = []
    u = un
    for j in range(nsteps):
        st = Step29(cx, hist, dt, ws, state_key, cfg)
        ops.un = un
        u_new, fu, info = st.run(form, popts)
        info["j"] = j + 1
        info["t_end"] = S.t + (j + 2) * dt
        steps.append(info)
        if log is not None:
            log(info)
        if info["status"] != "ok":
            break
        hist = {"un": u_new, "un1": hist["un"], "fn": fu, "fn1": hist["fn"], "un2": hist["un1"], "fn2": hist["fn1"]}
        un = u_new
        u = u_new
        if wall_limit is not None and sum(s["wall_s"] for s in steps) > wall_limit:
            break
    return {"steps": steps, "u_end": u, "t_end": S.t + (len([s for s in steps if s["status"] == "ok"]) + 1) * dt,
            "start": start, "dt": dt, "M": M}


# ------------------------------------------------------------------------------------------------ isolated inner solve
def isolated_setup(st):
    """Predictor, F, 6c block and G0 of a Step29 (one f pair); returns a dict reused across preconditioner variants."""
    c, h, dt, ops, L = st.c, st.h, st.dt, st.ops, st.L
    un, un1, fn, fn1 = h["un"], h["un1"], h["fn"], h["fn1"]
    Nn, Nn1 = fn - L(un), fn1 - L(un1)
    uP, pinfo, _ = S8.pred_exactL_pc(ops, un, un1, Nn, Nn1, dt, c["tau_P"], c["tau_cg_pred"])
    F = F8w(st.ws, L, dt, un, Nn, Nn1)
    G0, _ = st.Geval(uP, F)
    return {"uP": uP, "F": F, "G0": G0, "g0": st.norm(G0), "pred_its": pinfo.get("fgmres_its")}


def isolated_solve(st, setup, form="H", popts=None, tau=3e-3, cap=100, tau_cg=1e-3):
    """ONE GCRO(10) solve of A delta = G0 (kept space empty = production pass 1), measured."""
    w = st.norm.w
    mh = heat_block_class()(st.ops, st.un, st.dt, tau_cg)
    prec = AcPrec(st, mh, form, **(popts or {})) if form != "H" else None
    nf0, nL0 = st.nf, st.L.n
    t0 = time.perf_counter()
    As = lambda zs: (S8._sync_tree(st.A(zs / w) * w), None, None)  # noqa: E731
    Ms = lambda vs: S8._sync_tree((mh.apply(vs / w) if prec is None else prec.apply(vs / w)) * w)  # noqa: E731
    solver = GCROTrue(As, Ms, 10, tau, cap, 200)
    b = setup["G0"] * w
    d, r, _, _, rec = solver.solve(b, R.Kept())
    true_rel = float(jnp.linalg.norm(b - As(d)[0]) / jnp.linalg.norm(b))
    out = {"form": form, "popts": dict(popts or {}), "tau_cg": tau_cg, "its": rec["new"], "status": rec["status"],
           "final_rel": rec["final_rel"], "true_rel": true_rel, "f": st.nf - nf0, "L": st.L.n - nL0,
           "wall_s": time.perf_counter() - t0, "heat_cg_its": sum(int(x[0]) for app in mh.log for x in app),
           "true_checks": rec.get("true_checks")}
    if prec is not None:
        out["prec"] = prec.counters()
        out["prec"].pop("S_its_per_solve", None)
        out["prec"]["walls"] = dict(prec.tim)
    return out
__EOF_E29__
mv -f E29_acoustic_factor_3D/code/e29_step.py.deploytmp E29_acoustic_factor_3D/code/e29_step.py
chmod +x E29_acoustic_factor_3D/code/*.sh E29_acoustic_factor_3D/code/*.slurm 2>/dev/null || true
sha256sum E29_acoustic_factor_3D/code/e29_gpu.py E29_acoustic_factor_3D/code/e29_ops.py E29_acoustic_factor_3D/code/e29_step.py
