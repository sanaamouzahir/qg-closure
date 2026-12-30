"""s8_cheap.py -- SPEC HERM_partI_cheaper_20261229 (HERM(r,p) on the constant linear part L_ref: members HERM(4,4), HERM(3,3),
HERM(7,1) and the comparators on the same L_ref).  ADDITIVE: a new module beside s8_lref.py / s8_lref_phase.py; no existing
file is edited.  Every new behaviour is behind a switch that is OFF by default (spec rule 0.4):
    S8_CHEAP        '' (default, OFF) | 'on'.  OFF: only arm H0 runs, and H0 IS s8_lref_phase.cmd_run (arm R3a) unchanged
                    (test T1).  ON: the new arms H1 - H5, C1 - C6 and the new case K4.
    relaxed rules   per arm (spec 2.3; default OFF = the locked v3 rules), arms H1 - H4 only.
    S8_PRICE_FPAIR  '' (default, OFF) | 'on': the f-paired prices of PRICE_SPREAD_DIAGNOSIS.md section 5 item 2 (each key
                    timed between two f batches, 7 rounds, price = c_f(shared) x median of r_k = c_k / mean(f before, f after)).
                    OFF: the plain alone-on-the-device prices (prices3d.measure, Phase A protocol).
Commands (python -B s8_cheap.py <cmd> ...):
    run    --arm H0..H5|C1..C6 --case K1..K4 --courant C --out DIR [--variant a|b] [--maxsteps n] [--a4] [--N n]
    ladder --arm ... --case ... --out ROOT     (the spec 4 ladder of one (case, arm): rung order, stop rules, rerun with
                                                variant b on growth failure; one process)
    case   --case K4 --out ROOT                (K4 calibration: lambda0 by the Stage 2 rule, lambda_ref, records)
    ref    --case K4 --leg h|h2 --out ROOT     (RK3 reference, Stage 3 rule h = min(dt_finest/4, 0.8 sqrt 3/lambda_max))
    price  --case K2 --out ROOT                (every key alone on this device; S8_PRICE_FPAIR switch)
    t3     --arm H1|H3|H4 --out DIR            (step-equation residual outside the loop, 10 accepted steps, Courant 0.1)
    collect --root ROOT --csv PATH             (runs.csv with every spec 7 column, from the end.json files)
    tasks                                      (the run list in the spec 6 priority order)

THE MEMBER STEP (spec 2.1, 2.2, 2.3; class HermRP).  X = dt L_ref; per wavenumber k the (n_f x n_f) block X(k) = dt S(k)
(S = s8_lref.LRef.S, n_f = 5: the slab state's 5 fields, = the d + 2 block plus the decoupled m_z row).  Formed ONCE per dt
(set-up, outside the ledger, wall recorded): Einv = E(X)^-1 (batched dense inverse), A_P = Einv P(X), A_j = dt Einv EW_j(X),
A_dj = dt Einv EWd_j(X), A_chi = dt Einv chi(X); the pass map uses (A_1 - dt A_d1 S), A_1 S, dt A_d1 (pre-multiplied).
History: per level n+j the FOURIER data N^_j = FFT(f) - S FFT(u) and D^_j = dt (FFT(J f) - S FFT(f)) (stored at the end of
the step that made the level: no extra evaluation), and u_n.
    r_n   = IFFT(A_P u^_n + sum_{j<=0} A_j N^_j + A_dj D^_j)
    pred  (2.3) N^P = -18 N_n + 9 N_{n-1} + 10 N_{n-2} + 9 D_n + 18 D_{n-1} + 3 D_{n-2}, D^P = -57 N_n + 24 N_{n-1} + 33 N_{n-2}
          + 24 D_n + 57 D_{n-1} + 10 D_{n-2};  u^(0) = r_n + IFFT(A_1 N^P + A_d1 D^P)
    pass  d_k = r_n + Phi(u^(k)) - u^(k),  Phi(u) = IFFT(A_1 N^(u) + A_d1 D^(u)),  u^(k+1) = u^(k) + d_k  (plain fixed point,
          rule 0.6: no Newton / Jacobian solve / Anderson / relaxation / preconditioner).  N(u) = f(u) - L_ref u,
          dt N'(u) = dt (f'(u) - L_ref) f(u), f'(u) f(u) by the locked finite difference (rhem3._jvp_fd's formula: eps =
          sqrt(eps_mach) (1 + |u|) / |f|, one extra f).
    stop  (locked v3 = rhem3._v3_decide + hermlocked exit rule, on full steps): nu = 1 + |u^(0)|; any k: |d_k| <= tol nu
          (tol 3e-10) -> stop; k >= 2 with q_k = |d_k| / |d_(k-1)|: q_k > 1 -> reject; F(q_k) |d_k| <= theta e_ref -> stop
          (F = rhem3.fac_g7, e_ref = the indicator of the last accepted full step at this dt); exit rule T = max(tol nu,
          theta e_ref / F(q_k)), reject when k + passes_needed > B = 19 (hermlocked.passes_needed / exit_target, the lock's
          own functions); 60-pass cap.
          RELAXED (2.3, one switch): theta = 1 (H2: 2); the relative stop also at pass 0 with q_0 = the last measured rate of
          the previous step clipped to [0.001, 0.98] (locked: q_0 = 1, and the lock has no rate decision before pass 2 --
          declared reading: under the relaxed switch the pass-0 test F(q_0) |d_0| <= theta e_ref is added; pass 1 keeps the
          lock's no-decision; everything else as locked).
    accept  f, J f at u_(n+1) (2 f, counted, as the lock's 'est' component) -> N^, D^ of the new level; indicator (2.2)
          e = |IFFT(A_chi eta^)| (eta = the member's fixed combination); e_ref[dt] = e.
    fallback  (any reject, a non-finite or inadmissible iterate): EXACTLY the locked fallback of rhem3._step_1d
          (fallback_schedule 'halves': two HERM(1,2) pieces dt/2 by sch._onestep_1d, Pade (2,3), Section 7.4 piece rule,
          tol_p 1e-7, halving to dt/32, then the run fails) on the locked HERM(3,1) scheme of this run (same L_ref); then f,
          J f at the new level (counted).  The history stays uniform, so no level is ever missing after a fallback; the
          refill rule (HERM(3,1) steps until the history is full) is implemented (refill()) and counted
          (n_refill_h31) but is only reached if a level is non-finite.
    start  (2.1) levels t_1 .. t_(m-1) by the LOCKED HERM(3,1) on L_ref (s8_stage3.herm_build: lock 6 + Section 7.4 pieces)
          marched from t = 0 with step dt/8 (march3, its own HERM(1,2) ramp), every 8th level kept; f and J f at each kept
          level (and t_0); all of it start cost, outside C, reported apart.
Comparators (2.4): s8_methods SBDF4 / SBDF5 / AdamsPade5_i / ARK5 and integrators.baseline.ark4.ARK4 unchanged, their linear
operator = L_ref (s8_lref.install: Lmake returns the constant L_ref, solves on the FFT path by per-wavenumber dense
inverses); multistep start = the HERM start above.  ETDRK4 (class ETDRK4): Cox-Matthews / Kassam-Trefethen, the phi-functions
of the per-wavenumber blocks by the Kassam-Trefethen contour, 32 points, precomputed per dt (see ETDRK4 docstring)."""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import s8_stage3 as S3  # noqa: E402  (sets the Stage 3 sys.path; pure python at import)
import s8_cheap_coef as CF  # noqa: E402

ENABLE = os.environ.get("S8_CHEAP", "").strip().lower() in ("1", "on", "yes")
PRICE_FPAIR = os.environ.get("S8_PRICE_FPAIR", "").strip().lower() in ("1", "on", "yes")
import s8_cheap_blocks as BK  # noqa: E402  (SPEC_2 Part A: S8_BLOCKS = off (default) | pre | eig; checked at import)
BLOCKS = BK.BLOCKS
TOL = 3.0e-10                      # full-step floor (g10p newton_tol), rule 0.7
RUN = dict(tol=TOL, budget=None)   # SPEC_3_rev2 2.3 / 2.4: full-step tolerance and exit budget of THIS process's runs
                                   # (grid-ladder --tol / --budget; default = the lock: 3e-10, B = 19)
B = 19                             # exit budget (hermlocked.BUDGET), rule 0.7
PASS_CAP = 60
THETA_LOCK = 0.1
QCLIP = (0.001, 0.98)
LAMBDA0 = 7.08
MAX_RUN_S = float(os.environ.get("S8_CHEAP_MAX_RUN_S", "1200"))   # rule 4: no single run above 20 min

ARMS = {
    "H0": dict(kind="h31", label="HERM(3,1) locked (R3a)"),
    "H1": dict(kind="member", member="HERM44", relaxed=True, theta=1.0, label="HERM(4,4) relaxed theta 1"),
    "H2": dict(kind="member", member="HERM44", relaxed=True, theta=2.0, label="HERM(4,4) relaxed theta 2"),
    "H3": dict(kind="member", member="HERM33", relaxed=True, theta=1.0, label="HERM(3,3) relaxed theta 1"),
    "H4": dict(kind="member", member="HERM71", relaxed=True, theta=1.0, label="HERM(7,1) relaxed theta 1"),
    "H6": dict(kind="member", member="HERM62", relaxed=True, theta=1.0, label="HERM(6,2) relaxed theta 1 (SPEC_4)"),
    "H5": dict(kind="member", member="HERM44", relaxed=False, theta=THETA_LOCK, label="HERM(4,4) locked rules, pred 2.3"),
    "C1": dict(kind="ms", method="SBDF4", label="SBDF4"),
    "C2": dict(kind="ms", method="SBDF5", label="SBDF5"),
    "C3": dict(kind="ms", method="AdamsPade5_i", label="Adams-Pade 5 (i)"),
    "C4": dict(kind="os", method="ARK4", label="ARK4(3)6L[2]SA"),
    "C5": dict(kind="os", method="ARK5", label="ARK5(4)8L[2]SA"),
    "C6": dict(kind="os", method="ETDRK4", label="ETDRK4 (Kassam-Trefethen, 32 points)"),
    "H31G": dict(kind="member", member="HERM31", relaxed=False, theta=THETA_LOCK, label="HERM(3,1) weights, generic path"),
    # SPEC_2 Part B (L_D = the L_ref lane's variant r2: conduction + viscous Jacobian at the uniform rest state, FFT solves;
    # L_frozen = the locked linear part, rhem3 option L_refresh 'frozen': formed once per step at the step's first
    # formation point (g7: the predictor u^P, NOT u_n -- declared), kept for every pass, re-formed at the next step)
    "B1": dict(kind="h31", lp_arm="R2", variant="r2", spec2=True, label="HERM(3,1) locked on L_D"),
    "B2": dict(kind="member", member="HERM44", relaxed=True, theta=1.0, variant="r2", spec2=True,
               label="HERM(4,4) relaxed theta 1 on L_D"),
    "B3": dict(kind="ms", method="SBDF5", variant="r2", spec2=True, label="SBDF5 on L_D"),
    "B4": dict(kind="ms", method="AdamsPade5_i", variant="r2", spec2=True, label="Adams-Pade 5 (i) on L_D"),
    "B5": dict(kind="h31", lp_arm="R1", variant=None, frozen=True, spec2=True,
               label="WITHDRAWN: L_refresh frozen is not read by the g10p loop; L_frozen = G4 (locked-L lane)"),
}
LP_ARM = {"a": "R3a", "b": "R3b", "r2": "R2", None: "R1"}
CASES = {"K1": dict(D=2.0), "K2": dict(D=10.0), "K3": dict(D=50.0), "K4": dict(D=10.0, warm=True)}
HERM_LADDER = (0.32, 0.64, 1.28, 2.56, 5.12, 10.24)
HERM_BELOW = 0.16
SPEC2_LADDER = (0.32, 0.16, 0.64, 1.28, 2.56)   # SPEC_2 Part B: 0.32, down once, then up until the first failed rung
CMP_LADDER = (0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12)
CMP_FLOOR_ONESTEP = 0.16           # ARK4, ARK5, ETDRK4: start at 0.16, never below
ERR_FAIL = 1e-1
FB_FAIL = 0.05
MIN_COUNTED = 10


class WallLimit(Exception):
    pass


class StartFail(Exception):
    pass


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(tmp, p)


def rjson(p, d=None):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return d


def run_lock(out):
    """machine check (INCIDENT_LOG 2026-12-29, two copies of one run in one folder): refuse to start a run whose folder
    holds a RUNNING.<host>.<pid> marker of a LIVE process on this host; then write this process's marker.  Markers are
    never deleted (rule 0.2); a dead pid (crash, time limit) does not block a resume"""
    import glob
    import socket
    host = socket.gethostname()
    for p in glob.glob(os.path.join(out, "RUNNING.*")):
        parts = os.path.basename(p).split(".")
        if len(parts) >= 3 and parts[1] == host:
            try:
                pid = int(parts[-1])
                os.kill(pid, 0)
            except (ValueError, OSError):
                continue
            if pid != os.getpid():
                raise SystemExit("s8_cheap: %s is being run by live pid %d (marker %s): refused" % (out, pid, p))
    with open(os.path.join(out, "RUNNING.%s.%d" % (host, os.getpid())), "w") as fh:
        fh.write(time.strftime("%FT%TZ", time.gmtime()) + "\n")


def require_on(arm, case):
    if (arm != "H0" or case == "K4") and not ENABLE:
        raise SystemExit("s8_cheap: arm %s / case %s needs the switch S8_CHEAP=on (default OFF: only H0 on K1-K3)"
                         % (arm, case))


# ================================================================================================ cases
def coef_mu(D):
    co = json.load(open(os.environ["S8_COEF"]))["coefficients"]
    return float(co["2:%g" % D]["mu"])


def t_final(mu):
    return min(8.0, 1.0 / (2.0 * mu))


WARM_EPS = 0.05


def install_warm_ic():
    """K4 initial data (spec 4): the Section 8 d = 2 TGV (V0 = 1), temperature x (1 + 0.05 cos x cos y), density / the same
    factor, pressure unchanged (pa_ctx_s8.ic_strings / ic_numpy replaced in THIS process, as s8_lref_phase.install_v0)"""
    import pa_ctx_s8 as X8
    e = repr(WARM_EPS)

    def ic_strings(d):
        assert int(d) == 2
        return {"rho": "lambda x,y,z: 1.0/(1.0 + %s*jnp.cos(x)*jnp.cos(y)) + 0.0*z" % e,
                "u": "lambda x,y,z: jnp.sin(x)*jnp.cos(y) + 0.0*z",
                "v": "lambda x,y,z: -jnp.cos(x)*jnp.sin(y) + 0.0*z",
                "w": "lambda x,y,z: 0.0*x",
                "p": "lambda x,y,z: 100.0 + (jnp.cos(2.0*x) + jnp.cos(2.0*y))/4.0 + 0.0*z"}

    def ic_numpy(np, d, X_, Y, Z):
        assert int(d) == 2
        return dict(rho=1.0 / (1.0 + WARM_EPS * np.cos(X_) * np.cos(Y)), u=np.sin(X_) * np.cos(Y),
                    v=-np.cos(X_) * np.sin(Y), w=0 * X_, p=100.0 + (np.cos(2 * X_) + np.cos(2 * Y)) / 4.0)
    X8.ic_strings, X8.ic_numpy = ic_strings, ic_numpy


def case_record_path(root, case):
    return os.path.join(root, "cases", "%s.json" % case)


def make_case(case, root=None):
    """(cx, info) of K1 - K4.  K1 - K3: s8_lref_phase.make_case (Stage 3 data, lambda0 7.08, mu of level D).  K4: K2 with
    mu = K1's, the warm spot, lambda0 from cases/K4.json (cmd_case)"""
    import pa_ctx_s8 as X8
    c = CASES[case]
    if not c.get("warm"):
        import s8_lref_phase as LP

        class A:
            pass
        a = A()
        a.D, a.mach = c["D"], None
        cx, info = LP.make_case(a)
        info.update(case=case, t_f=t_final(info["mu"]))
        return cx, info
    rec = rjson(case_record_path(root, case)) if root else None
    if not rec or "lambda0" not in rec:
        raise SystemExit("s8_cheap: K4 needs cases/K4.json (run 'case --case K4' first)")
    install_warm_ic()
    cx = X8.make_ctx(2, rec["lambda0"], rec["mu"], n_scale=float(os.environ.get("S8_TEST_NSCALE", "1") or 1))
    info = dict(case=case, D=c["D"], mu=rec["mu"], lambda0=rec["lambda0"], t_f=rec["t_f"], warm_eps=WARM_EPS,
                lambda_ref=rec["lambda_ref"], ic_check=X8.ic_check(__import__("numpy"), cx))
    return cx, info


def cmd_case(a):
    """K4 calibration (spec 4): mu = K1's mu; lambda0 = 10 / (dt_max rho(L_lambda0)/lambda0) at the K4 u(0) (Stage 2 rule:
    s8_stage2._est power_ritz2, z-uniform start, MAXIT 4000, tol 1e-6) with dt_max = K2's (0.3165 dx / s0 of K2);
    t_f = K2's; lambda_ref = sqrt((lambda_min^2 + lambda_max^2) / 2) over the cells of u(0), lambda = lambda0 (T/T0)^3"""
    import numpy as np
    import jax
    import jax.numpy as jnp
    import pa_ctx_s8 as X8
    import s8_linear as SL
    import s8_stage2 as S2
    import ts_spec as TS
    import s8_lref as LR
    assert a.case == "K4"
    w0 = time.time()
    # K2's dt_max in a CHILD process: pa_ctx_s8 installs ONE transport coefficient per process (lambda0, mu), so the K2
    # context (lambda0 = 7.08, mu of D = 10) and the K4 context (lambda0 = 1 per unit, mu of D = 2) cannot share one
    import subprocess
    k2 = json.loads(subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "k2dt"], check=True,
                                   capture_output=True, text=True).stdout.strip().splitlines()[-1])
    s0_2, dx_2, dt_max = k2["s0"], k2["dx"], k2["dt_max"]
    i2 = dict(mu=k2["mu"])
    mu1 = coef_mu(CASES["K1"]["D"])
    tf = t_final(i2["mu"])
    install_warm_ic()
    cx = X8.make_ctx(2, 1.0, mu1, h=1.0, n_scale=float(os.environ.get("S8_TEST_NSCALE", "1") or 1))
    u0 = cx.S.u
    prob = SL.make_prob(cx, "lambda0")
    lin = SL.LinOps(prob)
    G = lambda v: lin.G(u0, v)                                                    # noqa: E731
    jax.block_until_ready(G(u0))
    maxit = int(os.environ.get("S8_TEST_MAXIT", "4000") or 4000)
    est = S2._est(TS, np, jnp, G, u0.shape, 7101, True, maxit)
    lam0 = 10.0 / (dt_max * est["rho"])
    g, R = float(cx.gas[0]), float(cx.gas[1])
    rho, vel, p = LR.primitives(np, u0, g)
    T = p / (rho * R)
    lam = lam0 * (T / X8.T0) ** 3
    lmin, lmax = float(lam.min()), float(lam.max())
    rec = dict(case="K4", mu=mu1, mu_source="K1 (D = 2) Stage 2 calibration", lambda0=lam0, t_f=tf,
               t_f_source="K2", dt_max_K2=dt_max, s0_K2=s0_2, dx=dx_2, rho_lambda0_per_unit=est["rho"],
               power=dict((k, est[k]) for k in ("converged", "iters", "relres", "arnoldi_max_abs", "plain60")),
               lambda_min=lmin, lambda_max=lmax, lambda_ref=math.sqrt((lmin ** 2 + lmax ** 2) / 2.0),
               T_min=float(T.min()), T_max=float(T.max()), warm_eps=WARM_EPS, ic_check=X8.ic_check(np, cx),
               stiffness_K2_lambda0=dt_max * est["rho"] * LAMBDA0, wall_s=time.time() - w0)
    wjson(case_record_path(a.out, "K4"), rec)
    print("K4: lambda0 %.6g (rho/unit %.6g, conv %s) mu %.6g lambda_min %.6g max %.6g ref %.6g t_f %.6g" % (
        lam0, est["rho"], est["converged"], mu1, lmin, lmax, rec["lambda_ref"], tf), flush=True)
    return 0


# ================================================================================================ L_ref with a chosen kappa
KAPPA = {"lambda_ref": None}


def _lref_gvk(LR):
    """L_D with the K4 conductivity: s8_lref.LRef's GV mode ignores kappa; here jvp = kappa jvp(f_G) + jvp(f_V) at u_ref
    (the same rescaling of the conduction tangent as 'full' mode's jC + (kappa - 1) jG).  Subclass, additive."""
    if getattr(LR, "_cheap_gvk", None) is None:
        class LRefGVK(LR.LRef):
            def jvp_ref(self, v):
                jnp = self.jnp
                if self.mode != "GV" or self.kappa == 1.0:
                    return super().jvp_ref(v)
                if jnp.iscomplexobj(v):
                    return self.jvp_ref(jnp.real(v)) + 1j * self.jvp_ref(jnp.imag(v))
                if getattr(self, "_lin", None) is None:
                    import s8_linear as SL
                    self._lin = SL.LinOps(self.p)
                return self.kappa * self.p._jG(self.uP, v) + self._lin.V(self.uP, v)
        LR._cheap_gvk = LRefGVK
    return LR._cheap_gvk


def install_lref(variant, lambda_ref=None):
    """s8_lref.install(variant) and, for K4 (lambda_ref given), s8_lref.build_lref replaced IN THIS PROCESS by the same body
    with kappa = lambda_ref / K(T_ref) (the exact rescaling of the heat tangent at a uniform state, s8_lref 2.1 variant b's
    mechanism), so that every L_ref of the run (member, locked fallback / start scheme, comparators) has conductivity
    lambda_ref.  lambda_ref None: nothing replaced (K1 - K3: the L_ref of the 28 Dec spec, spec 4)."""
    import s8_lref as LR
    LR.install(variant)
    if lambda_ref is None or variant is None:
        return
    KAPPA["lambda_ref"] = float(lambda_ref)
    if getattr(LR, "_cheap_orig_build", None) is None:
        LR._cheap_orig_build = LR.build_lref

    def build_lref(prob, cx, variant_, u0=None):
        import numpy as np
        g, R = float(cx.gas[0]), float(cx.gas[1])
        u0 = cx.S.u if u0 is None else u0
        ur, rec = LR.ref_state(np, u0, g, R, variant_)
        K = LR.k_law(cx)
        rec["K_a"] = float(K(rec["T_a"], rec["rho_ref"]))
        rec["K_ref_own"] = float(K(rec["T_ref"], rec["rho_ref"]))
        kappa = KAPPA["lambda_ref"] / rec["K_ref_own"]
        rec.update(kappa=kappa, lambda_ref=KAPPA["lambda_ref"], kappa_rule="lambda_ref / K(T_ref) (spec 4, K4)",
                   mu=float(cx.mu), lambda0=float(cx.lambda0), t_state=float(getattr(cx.S, "t", 0.0)))
        if variant_ == "r2":                     # L_D on K4 (SPEC_3_rev2 2.1): GV mode, conduction tangent x kappa
            rec["mode"] = "GV, kappa on the conduction tangent (s8_cheap.LRefGVK)"
            return _lref_gvk(LR)(prob, prob.jnp.asarray(ur), kappa=kappa, rec=rec, mode="GV")
        L = LR.LRef(prob, prob.jnp.asarray(ur), kappa=kappa, rec=rec, mode="full")
        return L
    LR.build_lref = build_lref


# ================================================================================================ ledger
class Led:
    """the new arms' count ledger: key -> count, by component ('main' = counted work, 'setup', 'start', 'fallback'
    (pieces, counted in C), 'refill' (counted in C, flagged))"""

    def __init__(self):
        self.counts = {}
        self.comp = "main"

    def charge(self, key, k=1):
        ck = (self.comp, key)
        self.counts[ck] = self.counts.get(ck, 0) + int(k)

    def flat(self):
        return {"%s|%s" % ck: int(n) for ck, n in sorted(self.counts.items())}


# ================================================================================================ Fourier blocks
class FT:
    """FFT / per-wavenumber block products in the (k..., n_f) layout (the layout of s8_lref.LRef.S)"""

    def __init__(self, L, led, n):
        self.L, self.jax, self.jnp, self.led, self.n = L, L.jax, L.jnp, led, int(n)
        jnp, ax = L.jnp, L.ax
        self.S = L.S
        self._fwd = L.jax.jit(lambda v: jnp.moveaxis(jnp.fft.fftn(v, axes=ax), 0, -1))
        self._inv = L.jax.jit(lambda V: jnp.real(jnp.fft.ifftn(jnp.moveaxis(V, -1, 0), axes=ax)))
        self._bm = L.jax.jit(lambda M, V: (M @ V[..., None])[..., 0])

    def fwd(self, v):
        self.led.charge("fft")
        return self._fwd(v)

    def inv(self, V):
        self.led.charge("ifft")
        return self._inv(V)

    def bm(self, M, V, key="bmul"):
        self.led.charge(key)
        return self._bm(M, V)

    def comb(self, terms):
        """sum c_i V_i of Fourier vectors (counted as caxpy: one per term after the first)"""
        out = None
        for c, V in terms:
            if c == 0.0:
                continue
            out = c * V if out is None else out + c * V
            self.led.charge("caxpy")
        return out


def mpoly(jnp, X, cs, I):
    """matrix polynomial sum c_i X^i (Horner, batched)"""
    out = cs[-1] * I
    for c in reversed(cs[:-1]):
        out = X @ out + c * I
    return out


# ================================================================================================ the member
class HermRP:
    """HERM(r,p) of s8_cheap_coef on L_ref (see the module docstring).  rules: relaxed (bool), theta"""

    def __init__(self, prob, L, member, relaxed, theta, h31=None, out=None, pred="2.3"):
        self.p, self.L, self.jnp, self.jax = prob, L, L.jnp, L.jax
        self.m = CF.to_float(CF.MEMBERS[member]())
        self.pred = pred                                      # '2.3' (three stored levels) | 'part1' (rule set RL)
        if pred == "part1":
            q = CF.pred_part1(int(self.m["r"]))
            self.pred_c = [[(float(c), "N", j) for j, c in sorted(q[w]["N"].items(), reverse=True)] +
                           [(float(c), "D", j) for j, c in q[w]["D"].items()] for w in ("N", "D")]
        self.tol = float(RUN["tol"])
        self.budget = int(RUN["budget"] or B)
        self.member = member
        self.relaxed, self.theta = bool(relaxed), float(theta)
        self.led = Led()
        self.n = int(L.uP.size)
        self.ft = FT(L, self.led, self.n)
        self.h31 = h31                                        # the locked HERM(3,1) scheme (fallback pieces / refill)
        self.mats = {}
        self.setup_log = []
        self.e_ref = {}
        self.q_carry = 1.0
        self.cnt = dict(steps=0, passes=0, rejected=0, fell_back=0, refill_h31=0, stop_floor=0, stop_theta=0,
                        stop_theta_pass0=0, reject_rate=0, reject_exit=0, reject_cap=0, reject_nonfinite=0,
                        reject_inadmissible=0)
        self.qs, self.q_last = [], []
        self.steps = []
        self.fb_led = {}
        self.out = out

    # ---------------------------------------------------------------------------------------- set-up (per dt)
    def setup(self, dt):
        if dt in self.mats:
            return self.mats[dt]
        jnp, jax = self.jnp, self.jax
        t1 = time.perf_counter()
        S = self.L.S
        nf = S.shape[-1]
        I = jnp.eye(nf, dtype=S.dtype)
        X = dt * S
        m = self.m
        Einv = jnp.linalg.inv(mpoly(jnp, X, m["E"], I))
        M = dict(P=Einv @ mpoly(jnp, X, m["P"], I))
        M["W"] = {j: dt * (Einv @ mpoly(jnp, X, c, I)) for j, c in m["EW"].items()}
        M["Wd"] = {j: dt * (Einv @ mpoly(jnp, X, c, I)) for j, c in m["EWd"].items()}
        M["chi"] = dt * (Einv @ mpoly(jnp, X, m["chi"], I))
        A1, Ad1 = M["W"][1], M["Wd"][1]
        M["pf"] = A1 - dt * (Ad1 @ S)                        # pass map on F^ = FFT(f)
        M["pu"] = -(A1 @ S)                                   # on U^ = FFT(u)
        M["pj"] = dt * Ad1                                    # on J^ = FFT(J f)
        M["Einv"] = Einv
        jax.block_until_ready(M["pf"])
        cond = float(jnp.max(jnp.linalg.cond(Einv)))
        w = time.perf_counter() - t1
        self.setup_log.append(dict(dt=float(dt), wall_s=w, n_mats=3 + len(M["W"]) + len(M["Wd"]) + 4,
                                   max_cond_Einv=cond))
        self.mats[dt] = M
        return M

    # ---------------------------------------------------------------------------------------- counted primitives
    def f(self, u):
        self.led.charge("f")
        return self.p.f(u, 0.0)

    def jf_fd(self, u, fu):
        """rhem3._jvp_fd's formula (locked jf 'fd'): eps = sqrt(eps_mach) (1 + |u|) / |f|; one f + 2 norms + 2 axpy + 1 scale"""
        from integrators.scheme import rhem3 as R3
        self.led.charge("norm", 2)
        nv = float(self.p.norm(fu))
        if nv == 0.0:
            return 0.0 * fu
        eps = R3.FD_EPS * (1.0 + float(self.p.norm(u))) / nv
        if not (math.isfinite(eps) and eps > 0.0):
            return fu * float("nan")
        self.led.charge("axpy", 2)
        self.led.charge("scale")
        self.led.charge("f_fd")
        return (self.p.f(u + eps * fu, 0.0) - fu) * (1.0 / eps)

    def norm(self, v):
        self.led.charge("norm")
        return float(self.p.norm(v))

    def level(self, u, dt, fu=None):
        """(N^, D^) of a level: FFT(f) - S FFT(u), dt (FFT(J f) - S FFT(f))"""
        ft = self.ft
        if fu is None:
            fu = self.f(u)
        jf = self.jf_fd(u, fu)
        U, Fh, Jh = ft.fwd(u), ft.fwd(fu), ft.fwd(jf)
        N = ft.comb([(1.0, Fh), (-1.0, ft.bm(ft.S, U, "Smul"))])
        D = ft.comb([(dt, Jh), (-dt, ft.bm(ft.S, Fh, "Smul"))])
        return dict(u=u, N=N, D=D, U=U)

    # ---------------------------------------------------------------------------------------- step hooks (S8_BLOCKS)
    # 'off' (this class): the original operations in the original order (A-T1: bit-identical); s8_cheap_blocks.HermFast
    # overrides them for 'pre' / 'eig' (SPEC_2 1.1 - 1.3)
    def _rhist(self, M, lev):
        ft = self.ft
        terms = [(1.0, ft.bm(M["P"], lev(0)["U"]))]
        for j, A in M["W"].items():
            if j <= 0:
                terms.append((1.0, ft.bm(A, lev(j)["N"])))
        for j, A in M["Wd"].items():
            if j <= 0:
                terms.append((1.0, ft.bm(A, lev(j)["D"])))
        rhat = ft.comb(terms)
        return dict(r=ft.inv(rhat))

    def _pred_ND(self, lev):
        ft = self.ft
        if self.pred == "part1":
            return tuple(ft.comb([(c, lev(j)[k]) for c, k, j in cs]) for cs in self.pred_c)
        NP = ft.comb([(-18.0, lev(0)["N"]), (9.0, lev(-1)["N"]), (10.0, lev(-2)["N"]), (9.0, lev(0)["D"]),
                      (18.0, lev(-1)["D"]), (3.0, lev(-2)["D"])])
        DP = ft.comb([(-57.0, lev(0)["N"]), (24.0, lev(-1)["N"]), (33.0, lev(-2)["N"]), (24.0, lev(0)["D"]),
                      (57.0, lev(-1)["D"]), (10.0, lev(-2)["D"])])
        return NP, DP

    def _predict(self, M, lev, ctx):
        ft = self.ft
        NP, DP = self._pred_ND(lev)
        u = ctx["r"] + ft.inv(ft.comb([(1.0, ft.bm(M["W"][1], NP)), (1.0, ft.bm(M["Wd"][1], DP))]))
        self.led.charge("axpy")
        return u

    def _pass(self, M, u, fu, jf, ctx):
        ft = self.ft
        Ph = ft.comb([(1.0, ft.bm(M["pf"], ft.fwd(fu))), (1.0, ft.bm(M["pu"], ft.fwd(u))),
                      (1.0, ft.bm(M["pj"], ft.fwd(jf)))])
        return ctx["r"] + ft.inv(Ph)

    def _accept(self, u, dt, ctx):
        return self.level(u, dt)

    def _indicator(self, M, new, lev):
        ft, m = self.ft, self.m
        eta = ft.comb([(c, (new if j == 1 else lev(j))["N"]) for j, c in m["eta_N"].items()] +
                      [(c, (new if j == 1 else lev(j))["D"]) for j, c in m["eta_D"].items()])
        return self.norm(ft.inv(ft.bm(M["chi"], eta)))

    # ---------------------------------------------------------------------------------------- one step
    def step(self, hist, dt, t):
        """hist: list of levels, newest last (n, n-1, ... as hist[-1], hist[-2], ...).  Returns (new level, record)"""
        M = self.setup(dt)
        ft, p, m = self.ft, self.p, self.m
        lev = lambda j: hist[-1 + j]                                      # noqa: E731  (j <= 0)
        ctx = self._rhist(M, lev)
        u = self._predict(M, lev, ctx)
        nu = 1.0 + self.norm(u)
        e_ref = self.e_ref.get(float(dt))
        q0 = min(QCLIP[1], max(QCLIP[0], self.q_carry)) if self.relaxed else 1.0
        theta = self.theta
        from integrators.scheme import rhem3 as R3
        from integrators.scheme import hermlocked as HL
        nd_prev, rec = None, dict(t=t + dt, dt=dt, passes=[], e_ref=e_ref, q0=q0)
        reason, ok, fu = None, False, None
        for k in range(PASS_CAP):
            self.cnt["passes"] += 1
            fu = self.f(u)
            jf = self.jf_fd(u, fu)
            un = self._pass(M, u, fu, jf, ctx)
            self.led.charge("axpy", 2)
            d = un - u
            nd = self.norm(d)
            q = (nd / nd_prev) if (nd_prev is not None and nd_prev > 0) else None
            rec["passes"].append(dict(k=k, d=nd, q=q))
            if q is not None:
                self.qs.append(q)
            if not math.isfinite(nd) or not bool(self.jnp.all(self.jnp.isfinite(un))):
                reason = "nonfinite"
                self.cnt["reject_nonfinite"] += 1
                break
            u_prev, u = u, un
            if nd <= self.tol * nu:
                ok, kind = True, "floor"
                break
            if k == 0 and self.relaxed and e_ref is not None and R3.fac_g7(q0) * nd <= theta * e_ref:
                ok, kind = True, "theta_pass0"
                break
            if k >= 2 and q is not None:
                if q > 1.0:
                    reason = "rate_gt1"
                    self.cnt["reject_rate"] += 1
                    break
                if e_ref is not None and R3.fac_g7(q) * nd <= theta * e_ref:
                    ok, kind = True, "theta"
                    break
                tg = HL.exit_target(self.tol * nu, e_ref, q, theta)
                pn = HL.passes_needed(nd, q, tg)
                if k + pn > self.budget:
                    reason = "pass_budget"
                    self.cnt["reject_exit"] += 1
                    break
            nd_prev = nd
            fu = None
        else:
            reason = "pass_cap"
            self.cnt["reject_cap"] += 1
        if ok and not p.admissible(u):
            ok, reason = False, "inadmissible"
            self.cnt["reject_inadmissible"] += 1
        self.led.charge("admissible")
        lastq = [x["q"] for x in rec["passes"] if x["q"] is not None]
        if lastq:
            self.q_carry = lastq[-1]
            self.q_last.append(lastq[-1])
        rec.update(npass=len(rec["passes"]), stop=(kind if ok else None), reject=reason)
        if not ok:
            self.cnt["rejected"] += 1
            return None, rec
        self.cnt["stop_" + kind] = self.cnt.get("stop_" + kind, 0) + 1
        new = self._accept(u, dt, ctx)                                    # f, J f at u_(n+1): counted (as 'est')
        e = self._indicator(M, new, lev)
        if math.isfinite(e) and e > 0:
            self.e_ref[float(dt)] = e
        rec["e"] = e
        self.cnt["steps"] += 1
        return new, rec

    # ---------------------------------------------------------------------------------------- fallback (locked)
    def fallback(self, hist, dt, t):
        """rhem3._step_1d's fallback block (fallback_schedule 'halves') on the locked scheme self.h31; counts = the locked
        scheme's ledger diff (component 'fallback' of this run)"""
        from integrators.scheme import rhem3 as R3
        sch = self.h31
        l0 = dict(sch.led.counts)
        un, um, uq = hist[-1]["u"], hist[-2]["u"], hist[-3]["u"]
        sch._den = "Q23"
        sch._sub_kind = "fallback"
        sch._subnet_live = True
        sch._last_st = {}
        sch._fb = {"t_n": float(t), "dt": float(dt), "un": un, "um": um, "uq": uq, "fn": None, "fm": None, "fq": None,
                   "uP": None}
        if sch.o["piece_stop"] == "relative":
            sch._fb.update(sch._piece_eref({}, {"e_prev": None}, dt))
        u, tt = un, t
        try:
            with sch._tag("substep"):
                for frac in R3.FALLBACK_SCHEDULES[sch.o["fallback_schedule"]]:
                    u = sch._onestep_1d(u, tt, frac * dt)
                    tt += frac * dt
        finally:
            sch._subnet_live = False
            sch._fb = None
        for ck, nn in sch.led.counts.items():
            dn = nn - l0.get(ck, 0)
            if dn:
                key = "fallback|%s|%s" % ck
                self.fb_led[key] = self.fb_led.get(key, 0) + int(dn)
        self.cnt["fell_back"] += 1
        p = self.p
        if not bool(self.jnp.all(self.jnp.isfinite(u))) or float(p.norm(u)) > 1e6 * (1.0 + float(p.norm(un))):
            raise R3.StepFail("run failed: the fallback result is non-finite or blown up")
        keep = self.led.comp
        self.led.comp = "fallback"
        try:
            new = self.level(u, dt)
        finally:
            self.led.comp = keep
        return new

    def refill(self, hist, dt, t):
        """spec 2.1 'after a fallback': continue with locked HERM(3,1) steps on L_ref until the history is full.  The
        history here stays uniform after a fallback (the pieces end on the level), so this is reached only when a stored
        level is non-finite; implemented as one locked fallback-style step per missing level, counted n_refill_h31"""
        self.cnt["refill_h31"] += 1
        keep = self.led.comp
        self.led.comp = "refill"
        try:
            return self.fallback(hist, dt, t)
        finally:
            self.led.comp = keep


# ================================================================================================ start (2.1)
def start_levels(a, cx, dt, nlev, out, variant="a"):
    """levels t_0 .. t_(nlev-1) (states) by the locked HERM(3,1) on L_ref at dt/8 (march3, ramp start), every 8th kept.
    Returns (states, sch, prob, record)"""
    import numpy as np
    import s8_lref_phase as LP
    from integrators.scheme import march3
    sch, prob, chk, part = LP.build(a, cx, LP_ARM[variant])
    if not chk["ok"] or not chk["lref_scheme_check"]["ok"]:
        raise StartFail("locked scheme refused: %s" % chk.get("why"))
    w0 = time.time()
    states = {0: cx.S.u}
    h8 = dt / 8.0
    t_end = (nlev - 1) * dt
    if nlev > 1:
        def keep(S):
            j = S["t"] / dt
            if abs(j - round(j)) <= 1e-9 * max(1.0, j) and round(j) >= 1:
                states[int(round(j))] = S["u"]

        def on_start(S, srecs):
            keep(S)

        def on_step(S, rec, u_prev):
            keep(S)
        res = march3.march(sch, cx.S.u, 0.0, h8, t_end, start="ramp1d", on_start=on_start, on_step=on_step)
        if res["status"] not in ("ok", "ok_halved") or any(j not in states for j in range(nlev)):
            raise StartFail("start march %s (levels %s)" % (res["status"], sorted(states)))
        st = res["status"]
    else:
        st = "ok"
    rec = dict(nlev=nlev, dt8=h8, status=st, wall_s=time.time() - w0, ledger=S3.led_counts(sch.led),
               t_levels=[j * dt for j in range(nlev)], check_ok=chk["ok"])
    return [states[j] for j in range(nlev)], sch, prob, rec


# ================================================================================================ ETDRK4 (C6)
KT_M = 32


class ETDRK4:
    """ETDRK4 (Cox & Matthews 2002) with the Kassam & Trefethen (2005) evaluation, on L_ref per wavenumber block.
    u' = L u + N(u), N = f - L_ref u.  Per step: a = E2 u + Q N(u); b = E2 u + Q N(a); c = E2 a + Q (2 N(b) - N(u));
    u_new = E u + f1 N(u) + 2 f2 (N(a) + N(b)) + f3 N(c), with z = h L:
       E = e^z, E2 = e^(z/2), Q = h (e^(z/2) - 1)/z, f1 = h (-4 - z + e^z (4 - 3z + z^2))/z^3,
       f2 = h (2 + z + e^z (z - 2))/z^3, f3 = h (-4 - 3z - z^2 + e^z (4 - z))/z^3.
    PHI-FUNCTIONS OF THE BLOCKS (precomputed per h, set-up outside the ledger): each (n_f x n_f) block A = h S(k) is
    diagonalised A = V diag(lam) V^-1 (batched eig), and every scalar function g(lam_i) is the Kassam-Trefethen contour mean
    over KT_M = 32 points on the circle of radius 1 around lam_i (g(lam + e^(i th_m)), th_m = 2 pi (m - 1/2)/32): the KT
    contour trick, applied to the eigenvalues because ONE circle enclosing a whole block's spectrum (|h lam| up to ~1e2
    here) is not resolved by 32 points (declared deviation, REPORT).  E and E2 are formed the same way (exact e^lam).
    Record (not used): the largest relative difference to scipy.linalg.expm-based phi (augmented-matrix exponential) over
    a sample of blocks, and the largest eigenvector condition number.  Counts: f, Smul (S multiply in Fourier), fft, ifft,
    bmul (block products), caxpy."""
    name = "ETDRK4"
    order = 4
    steps_needed = 1

    def __init__(self, prob, L):
        self.p, self.L, self.jnp, self.jax = prob, L, L.jnp, L.jax
        self.led = Led()
        self.ft = FT(L, self.led, int(L.uP.size))
        self.mats = {}
        self.setup_log = []
        self.c = {"n_f": 0, "n_steps": 0}

    def setup(self, h):
        if h in self.mats:
            return self.mats[h]
        import numpy as np
        t1 = time.perf_counter()
        S = np.asarray(self.L.S)
        sh = S.shape
        A = (h * S).reshape(-1, sh[-1], sh[-1])
        lam, V = np.linalg.eig(A)
        Vi = np.linalg.inv(V)
        th = 2.0 * np.pi * (np.arange(1, KT_M + 1) - 0.5) / KT_M
        z = lam[..., None] + np.exp(1j * th)[None, None, :]
        ez, ez2 = np.exp(z), np.exp(z / 2.0)
        g = dict(Q=np.mean((ez2 - 1.0) / z, axis=-1),
                 f1=np.mean((-4.0 - z + ez * (4.0 - 3.0 * z + z * z)) / z ** 3, axis=-1),
                 f2=np.mean((2.0 + z + ez * (z - 2.0)) / z ** 3, axis=-1),
                 f3=np.mean((-4.0 - 3.0 * z - z * z + ez * (4.0 - z)) / z ** 3, axis=-1))
        out = {}
        for k, v in g.items():
            out[k] = h * np.einsum("bij,bj,bjk->bik", V, v, Vi)
        out["E"] = np.einsum("bij,bj,bjk->bik", V, np.exp(lam), Vi)
        out["E2"] = np.einsum("bij,bj,bjk->bik", V, np.exp(lam / 2.0), Vi)
        condV = float(np.max(np.linalg.cond(V)))
        chk = self._check(A, out, h)
        M = {k: self.jnp.asarray(v.reshape(sh)) for k, v in out.items()}
        self.jax.block_until_ready(M["E"])
        self.setup_log.append(dict(h=float(h), wall_s=time.perf_counter() - t1, max_cond_V=condV, phi_check=chk,
                                   max_abs_h_lambda=float(np.abs(lam).max())))
        self.mats[h] = M
        return M

    @staticmethod
    def _check(A, out, h, nsample=64):
        """record only: |phi_contour - phi_expm| / |phi_expm| (Frobenius) on nsample blocks incl. the largest |A|"""
        import numpy as np
        try:
            from scipy.linalg import expm
        except ImportError:
            return dict(skipped="no scipy")
        nf = A.shape[-1]
        nrm = np.linalg.norm(A, axis=(1, 2))
        idx = sorted(set(list(np.argsort(nrm)[-nsample // 2:]) + list(np.linspace(0, len(A) - 1, nsample // 2).astype(int))))
        worst = {}
        for b in idx:
            Ab = A[b]
            # augmented exponential: exp([[A, I, 0, 0],[0,0,I,0],[0,0,0,I],[0,0,0,0]]) gives phi_1..phi_3 (z^-k (e^z - ...))
            Z = np.zeros((4 * nf, 4 * nf), dtype=complex)
            Z[:nf, :nf] = Ab
            for i in range(3):
                Z[i * nf:(i + 1) * nf, (i + 1) * nf:(i + 2) * nf] = np.eye(nf)
            EZ = expm(Z)
            p1, p2, p3 = EZ[:nf, nf:2 * nf], EZ[:nf, 2 * nf:3 * nf], EZ[:nf, 3 * nf:]
            Zh = np.zeros((2 * nf, 2 * nf), dtype=complex)
            Zh[:nf, :nf] = Ab / 2.0
            Zh[:nf, nf:] = np.eye(nf)
            q1 = expm(Zh)[:nf, nf:]                              # phi_1(A/2)
            ref = dict(E=expm(Ab), E2=expm(Ab / 2.0), Q=h * 0.5 * q1,
                       f1=h * (p1 - 3 * p2 + 4 * p3), f2=h * (p2 - 2 * p3), f3=h * (-p2 + 4 * p3))
            for k, R_ in ref.items():
                d = np.linalg.norm(out[k][b] - R_) / max(np.linalg.norm(R_), 1e-300)
                worst[k] = max(worst.get(k, 0.0), float(d))
        return dict(max_rel_diff=worst, nblocks=len(idx))

    def N(self, u):
        ft = self.ft
        self.led.charge("f")
        self.c["n_f"] += 1
        fu = self.p.f(u, 0.0)
        U = ft.fwd(u)
        return ft.comb([(1.0, ft.fwd(fu)), (-1.0, ft.bm(ft.S, U, "Smul"))]), U

    def step(self, u, t, h):
        M = self.setup(h)
        ft = self.ft
        Nv, V = self.N(u)
        E2V = ft.bm(M["E2"], V)
        a = ft.inv(ft.comb([(1.0, E2V), (1.0, ft.bm(M["Q"], Nv))]))
        Na, Ah = self.N(a)
        b = ft.inv(ft.comb([(1.0, E2V), (1.0, ft.bm(M["Q"], Na))]))
        Nb, _ = self.N(b)
        c = ft.inv(ft.comb([(1.0, ft.bm(M["E2"], Ah)), (1.0, ft.bm(M["Q"], ft.comb([(2.0, Nb), (-1.0, Nv)])))]))
        Nc, _ = self.N(c)
        un = ft.inv(ft.comb([(1.0, ft.bm(M["E"], V)), (1.0, ft.bm(M["f1"], Nv)),
                             (2.0, ft.bm(M["f2"], ft.comb([(1.0, Na), (1.0, Nb)]))), (1.0, ft.bm(M["f3"], Nc))]))
        self.c["n_steps"] += 1
        return un


# ================================================================================================ rungs, errors, mismatch
def rung(cx, C, tf, N=None):
    import pa_ctx_s8 as X8
    s0, dx = X8.smax0(cx), X8.dx_min(cx)
    N = int(N) if N else int(math.ceil(tf * s0 / (dx * C) - 1e-9))
    return dict(courant=C, N=N, dt=tf / N, t_f=tf, courant_actual=(tf / N) * s0 / dx, s0=s0, dx=dx)


def ref_dir(case, root=None):
    if case == "K4":
        return os.path.join(root, "ref", "K4") if root else None
    return os.path.join(os.environ.get("S8_REFDIR", ""), "D%g" % CASES[case]["D"])


def eps_T(np, U, case, root, tf=None):
    rd = ref_dir(case, root)
    if not rd:
        return dict(eps_T=None, why="no reference dir")
    p2, ph = rd + "_h2/state_tf.npy", rd + "_h/state_tf.npy"
    if case == "K4":
        p2, ph = os.path.join(rd + "_h2", "state_tf.npy"), os.path.join(rd + "_h", "state_tf.npy")
    if not os.path.isfile(p2):
        return dict(eps_T=None, why="no reference %s" % p2)
    R = np.load(p2)[:5]
    U = np.asarray(U)[:5]
    nr = float(np.linalg.norm(R))
    out = dict(eps_T=float(np.linalg.norm(U - R)) / nr, ref=p2)
    if os.path.isfile(ph):
        Rh = np.load(ph)[:5]
        out["floor"] = (8.0 / 7.0) * float(np.linalg.norm(Rh - R)) / nr
    return out


def mismatch(np, cx, u, Lrec, lambda_ref):
    """spec 7.5: (|u| + c)/c_ref - 1 (largest, median); lambda/lambda_ref - 1, mu/mu_ref - 1 (smallest, largest)"""
    import s8_lref as LR
    import pa_ctx_s8 as X8
    g, R = float(cx.gas[0]), float(cx.gas[1])
    rho, vel, p = LR.primitives(np, u, g)
    c = np.sqrt(g * p / rho)
    s = np.sqrt(np.sum(vel * vel, axis=0)) + c
    m = s / float(Lrec["c_ref"]) - 1.0
    T = p / (rho * R)
    lam = float(cx.lambda0) * (T / X8.T0) ** 3
    lr = float(lambda_ref)
    return dict(speed_max=float(m.max()), speed_median=float(np.median(m)), lam_min=float((lam / lr - 1).min()),
                lam_max=float((lam / lr - 1).max()), mu_min=0.0, mu_max=0.0, c_ref=float(Lrec["c_ref"]),
                lambda_ref=lr, note="mu constant in the Section 8 family: mu/mu_ref - 1 = 0 exactly")


# ================================================================================================ prices / work
def price_table(root):
    for d in (os.environ.get("S8_CHEAP_PRICES") or "", os.path.join(root or "", "prices")):
        p = os.path.join(d, "prices.json") if d else ""
        if p and os.path.isfile(p):
            return rjson(p), p
    return None, None


ALIAS = {"f_fd": "f", "f_fd_base": "f", "Smul": "bmul", "fdnorm": "norm"}


def price_key(key, pr):
    """price of a ledger key (seconds): exact key, else its base name ('axpy[n=..]' -> 'axpy') / alias"""
    if key in pr:
        return pr[key]
    base = key.split("[")[0]
    base = ALIAS.get(base, base)
    for k in (base, base + "[n]"):
        if k in pr:
            return pr[k]
    for k, v in pr.items():
        if k.split("[")[0] == base:
            return v
    return None


def work(ledger, pr, counted=("main", "pass", "pred", "est", "einv", "fallback", "refill", "substep", "refresh",
                                 "refresh_rejected", "rejected_pass", "other")):
    """C = sum n_k c_k / c_f over counted components (start and setup excluded); split by class"""
    cf = pr["f"]
    split = dict(f=0.0, jv=0.0, block_solves=0.0, operator=0.0, vector=0.0, other=0.0)
    C, miss, start = 0.0, set(), 0.0
    for ck, n in ledger.items():
        parts = ck.split("|")
        comp, key = parts[-2], parts[-1]
        if parts[0] == "fallback":
            comp = "fallback"
        if not n:
            continue
        c = price_key(key, pr)
        if c is None:
            miss.add(key)
            continue
        w = n * c / cf
        if comp in ("start", "setup"):
            start += w
            continue
        C += w
        b = key.split("[")[0]
        cls = ("f" if b == "f" else "jv" if b in ("f_fd", "f_fd_base", "jv", "fdnorm") else
               "block_solves" if b in ("bmul", "solve_r", "solve_c", "fft", "ifft", "gmres_it_r", "gmres_it_c", "bsum",
                                       "bsum+", "bsum+h", "dsum") else
               "operator" if b in ("L_apply", "Smul", "L_form", "lev_blk") else
               "vector" if b in ("axpy", "scale", "norm", "dot", "vop", "caxpy", "admissible", "csum", "gather_bad")
               else "other")
        split[cls] += w
    return dict(C=C, C_start=start, split=split, unpriced=sorted(miss))


def start_march_work(e, pr):
    """work of the start levels made by the locked HERM(3,1) march at dt/8 (start_levels: the march's OWN ledger,
    snapshot at the end of the start, all its components), in f units.  Not in C (spec 7: start cost separate).
    The member's own 'start' component (f, J f of the start levels) is in work()['C_start'] already."""
    st = (e.get("start") or {})
    led = st.get("ledger") or {}
    if not led or e.get("arm") == "H0":
        return 0.0
    w = 0.0
    for ck, n in led.items():
        if not n:
            continue
        c = price_key(ck.split("|")[-1], pr)
        if c is not None:
            w += n * c / pr["f"]
    return w


# ================================================================================================ one run
def _ns(**kw):
    class A:
        pass
    a = A()
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def run_member(a, cx, info, r, root, variant):
    import numpy as np
    import jax.numpy as jnp
    from integrators.scheme import rhem3 as R3
    arm = ARMS[a.arm]
    mem = CF.to_float(CF.MEMBERS[arm["member"]]())
    nlev = mem["levels"]
    dt, N = r["dt"], r["N"]
    w0 = time.time()
    lb = _ns(out=a.out)
    try:
        states, sch, prob, srec = start_levels(lb, cx, dt, nlev, a.out, variant)
    except StartFail as ex:
        return dict(status="failed", reason="start: %s" % ex, wall_s=time.time() - w0)
    probe = float(os.environ.get("S8_ROUNDOFF_PROBE", "0") or 0)
    if probe:                                    # diagnostic only (default 0 = off): start levels scaled by (1 + probe)
        states = [s_ * (1.0 + probe) for s_ in states]
    L = prob.Lmake(cx.S.u)
    if BLOCKS == "off":
        hr = HermRP(prob, L, arm["member"], arm["relaxed"], arm["theta"], h31=sch, out=a.out, pred=arm.get("pred", "2.3"))
    else:
        hr = BK.hermfast_class()(prob, L, arm["member"], arm["relaxed"], arm["theta"], h31=sch, out=a.out, mode=BLOCKS,
                                 pred=arm.get("pred", "2.3"))
    t1 = time.perf_counter()
    hr.setup(dt)
    setup_wall = time.perf_counter() - t1
    hr.led.comp = "start"
    hist = [hr.level(u, dt) for u in states]
    hr.led.comp = "main"
    t = (nlev - 1) * dt
    k0 = nlev - 1
    nsteps = N if not a.maxsteps else min(N, k0 + a.maxsteps)
    status, reason = "ok", None
    a4 = T3Check(hr, cx) if getattr(a, "a4", False) else None
    stf = open(os.path.join(a.out, "steps.jsonl"), "w", buffering=1)
    try:
        for k in range(k0 + 1, nsteps + 1):
            if time.time() - w0 > MAX_RUN_S:
                raise WallLimit("run wall above %g s at step %d" % (MAX_RUN_S, k))
            if any(not bool(jnp.all(jnp.isfinite(h["u"]))) for h in hist[-nlev:]):
                new = hr.refill(hist, dt, t)
                rec = dict(t=t + dt, kind="refill_h31")
            else:
                new, rec = hr.step(hist, dt, t)
                if new is None:
                    new = hr.fallback(hist, dt, t)
                    rec["kind"] = "fallback"
                else:
                    rec["kind"] = "full"
                    if a4 is not None and len(a4.rows) < 10:
                        a4.check(hist, new, dt)
            stf.write(json.dumps({kk: rec.get(kk) for kk in ("t", "kind", "npass", "stop", "reject", "e", "e_ref", "q0")},
                                 default=str) + "\n")
            hist.append(new)
            del hist[:-max(nlev, 3) - 1]
            t = k * dt
            if a4 is not None and len(a4.rows) >= 10 and getattr(a, "a4_only", False):
                break
    except R3.StepFail as ex:
        status, reason = "failed", "fallback failed: %s" % ex
    except WallLimit as ex:
        status, reason = "skipped_wall", str(ex)
    except Exception as ex:                                               # noqa: BLE001
        import traceback
        status, reason = "crash", "%s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc())
    stf.close()
    U = hist[-1]["u"]
    led = dict(hr.led.flat())
    led.update(hr.fb_led)
    counted = max(1, nsteps - k0)
    end = dict(status=status, reason=reason, t_reached=t, U=U, ledger=led, counters=dict(hr.cnt),
               counted_steps=nsteps - k0, start=srec, start_levels=nlev, setup=dict(log=hr.setup_log, wall_s=setup_wall),
               q_median=(sorted(hr.qs)[len(hr.qs) // 2] if hr.qs else None), q_max=(max(hr.qs) if hr.qs else None),
               passes_per_step=hr.cnt["passes"] / counted, fallback_share=hr.cnt["fell_back"] / counted,
               lref=dict(rec=L.rec, form=L.form), a4=(a4.rows if a4 else None), wall_s=time.time() - w0)
    end.update(budget=hr.budget, budget_rejections=hr.cnt["reject_exit"], tol_full=hr.tol, pred=hr.pred)
    if BLOCKS != "off":
        end["blocks"] = dict(mode=BLOCKS, src=BK.BLOCKS_SRC, eig=(hr.eig_record() if hasattr(hr, "eig_record") else None))
    if status == "ok" and end["fallback_share"] > FB_FAIL:
        end.update(status="failed", reason="fallback share %.3f > 5 %%" % end["fallback_share"])
    return end


class T3Check:
    """T3: the member's step equation of an accepted full step recomputed OUTSIDE the solver loop: L by the DIRECT jvp at
    u_ref (L.jvp_ref, no FFT), the polynomials of X by Horner with that jvp, N = f - L u and dt N' = dt (J f - L f) with
    J f by the finite difference (as the scheme) and by the exact jvp; R = E(X) u - [P u_n + dt sum EW N + dt sum EWd dtN'];
    reported |E^-1 R| / (1 + |u|) (E^-1 by the member's FFT block inverse) against 3e-10"""

    def __init__(self, hr, cx):
        self.hr, self.cx, self.rows = hr, cx, []

    def _poly(self, cs, v, h):
        Lj = self.hr.L.jvp_ref
        out = cs[-1] * v
        for c in reversed(cs[:-1]):
            out = h * Lj(out) + c * v
        return out

    def check(self, hist, new, h):
        from integrators.scheme import rhem3 as R3
        hr, p = self.hr, self.hr.p
        Lj = hr.L.jvp_ref
        m = hr.m
        f = lambda x: p.f(x, 0.0)                                       # noqa: E731

        def jfd(x, fx):
            eps = R3.FD_EPS * (1.0 + float(p.norm(x))) / float(p.norm(fx))
            return (p.f(x + eps * fx, 0.0) - fx) * (1.0 / eps)
        u = new["u"]
        lev = {1: u}
        for j in list(m["EW"]) + list(m["EWd"]):
            if j <= 0:
                lev[j] = hist[-1 + j]["u"]
        out = {}
        for tag, jf in (("fd", jfd), ("exact", lambda x, fx: p.jvp(x, fx))):
            N, D = {}, {}
            for j, x in lev.items():
                fx = f(x)
                N[j] = fx - Lj(x)
                D[j] = h * (jf(x, fx) - Lj(fx))
            rhs = self._poly(m["P"], lev[0], h)
            for j, c in m["EW"].items():
                rhs = rhs + h * self._poly(c, N[j], h)
            for j, c in m["EWd"].items():
                rhs = rhs + h * self._poly(c, D[j], h)
            Eu = self._poly(m["E"], u, h)
            R = Eu - rhs
            M = hr.mats[h]
            G = hr.ft._inv(hr.ft._bm(M["Einv"], hr.ft._fwd(R)))
            out[tag] = dict(rel_R=float(p.norm(R)) / float(p.norm(Eu)), G_over_1pu=float(p.norm(G)) / (1.0 + float(p.norm(u))))
        self.rows.append(dict(**{k + "_" + kk: v for k, d in out.items() for kk, v in d.items()}))


def run_onestep_or_ms(a, cx, info, r, root, variant):
    import numpy as np
    import jax.numpy as jnp
    import s8_linear as SL
    import s8_methods as SM
    arm = ARMS[a.arm]
    dt, N = r["dt"], r["N"]
    w0 = time.time()
    prob = SL.make_prob(cx, "lambda0")
    L = prob.Lmake(cx.S.u)
    srec, k0 = None, 0
    if arm["method"] == "ETDRK4":
        m = ETDRK4(prob, L) if BLOCKS == "off" else BK.etd_fast_class()(prob, L)
        t1 = time.perf_counter()
        m.setup(dt)
        setup = dict(log=m.setup_log, wall_s=time.perf_counter() - t1)
    elif BLOCKS != "off" and arm["method"] in ("ARK4", "ARK5"):
        m = BK.FARK(prob, L, arm["method"])
        setup = None
    elif BLOCKS != "off":
        m = BK.FLMS(prob, L, arm["method"])
        setup = None
    elif arm["method"] == "ARK4":
        from integrators.baseline import ark4 as A4
        m = A4.ARK4(prob)
        setup = None
    else:
        m = SM.make(arm["method"], prob)
        setup = None
    u, t = cx.S.u, 0.0
    if arm["kind"] == "ms":
        nlev = m.steps_needed
        try:
            states, sch, _p, srec = start_levels(_ns(out=a.out), cx, dt, nlev, a.out, variant)
        except StartFail as ex:
            return dict(status="failed", reason="start: %s" % ex, wall_s=time.time() - w0)
        lv = [(j * dt, states[j]) for j in range(nlev)]
        t, u = m.init_history(lv)
        k0 = nlev - 1
        stepf = lambda u_, t_, h_: m.step(h_)                          # noqa: E731
    else:
        stepf = m.step
    nsteps = N if not a.maxsteps else min(N, k0 + a.maxsteps)
    n0 = float(prob.norm(u))
    status, reason = "ok", None
    try:
        for k in range(k0 + 1, nsteps + 1):
            if time.time() - w0 > MAX_RUN_S:
                raise WallLimit("run wall above %g s at step %d" % (MAX_RUN_S, k))
            try:
                u1 = stepf(u, t, dt)
            except SM.StepFailed as ex:
                status, reason = "failed", "step_failed: %s" % ex
                break
            nu = float(prob.norm(u1))
            if not math.isfinite(nu):
                status, reason = "failed", "nonfinite (growth)"
                break
            if nu > 1e6 * (1.0 + n0):
                status, reason = "failed", "blowup (growth)"
                break
            if not prob.admissible(u1):
                status, reason = "failed", "inadmissible (growth)"
                break
            u, t = u1, k * dt
    except WallLimit as ex:
        status, reason = "skipped_wall", str(ex)
    except Exception as ex:                                               # noqa: BLE001
        import traceback
        status, reason = "crash", "%s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc())
    led = m.led.flat() if isinstance(m.led, Led) else S3.led_counts(m.led)
    if setup is None and getattr(m, "setup_log", None):
        setup = dict(log=m.setup_log, wall_s=sum(x["wall_s"] for x in m.setup_log))
    return dict(status=status, reason=reason, t_reached=t, U=u, ledger=led, counters=dict(m.c),
                c_start=getattr(m, "c_start", None), counted_steps=nsteps - k0, start=srec, start_levels=k0 + 1,
                setup=setup, lref=dict(rec=L.rec, form=L.form), wall_s=time.time() - w0, blocks=BLOCKS,
                passes_per_step=None, q_median=None, q_max=None, fallback_share=0.0)


def _frozen_hook():
    """B5 (SPEC_2 Part B): the locked scheme built exactly as for H0, then ONE option changed in this process:
    L_refresh 'iterate' -> 'frozen' (rhem3's own lever: no re-formation of L after a pass; L formed once per step at the
    step's first formation point, the predictor u^P in g7, and in a fallback piece at its u0).  Recorded in the run's
    lref_phase/meta.json check as frozen_hook."""
    import s8_stage3 as S3_
    if getattr(S3_, "_cheap_frozen", False):
        return
    hb = S3_.herm_build

    def herm_build_frozen(a_, cx_, part):
        sch, prob, chk = hb(a_, cx_, part)
        chk["frozen_hook"] = dict(L_refresh_before=sch.o.get("L_refresh"), L_refresh="frozen", L_at=sch.o.get("L_at"),
                                  rules=sch.o.get("rules"), pred=sch.o.get("pred"))
        sch.o["L_refresh"] = "frozen"
        return sch, prob, chk
    S3_.herm_build = herm_build_frozen
    S3_._cheap_frozen = True


H31P_MODE = dict(mode="off", pre=[])


def h31_mode():
    """the path of the LOCKED HERM(3,1) (SPEC_9 1): S8_H31_BLOCKS (off | pre) if set, else the process path BLOCKS
    ('pre' -> pre; 'eig' has no locked form -> off); default off = the locked code untouched (bit-identical)"""
    v = (os.environ.get("S8_H31_BLOCKS") or "").strip().lower()
    if v:
        if v not in ("off", "pre"):
            raise SystemExit("s8_cheap: S8_H31_BLOCKS must be off | pre (got %r)" % v)
        return v
    return "pre" if BLOCKS == "pre" else "off"


def run_h31(a, cx, info, r, root, variant):
    """H0 = s8_lref_phase.cmd_run (arm R3a: locked HERM(3,1) on L_ref) UNCHANGED; for K4 its make_case is this module's"""
    import s8_lref_phase as LP
    import numpy as np
    if a.case == "K4":
        LP.make_case = lambda a_: make_case("K4", root)
        LP.t_final = lambda mu: info["t_f"]
    if not getattr(LP, "_cheap_eps_wrapped", False):
        eps0 = LP.eps_T

        def eps_wrap(np_, U, D):                     # record only: save the end state (no numerical effect)
            np_.save(os.path.join(LP._cheap_out, "state_tf.npy"), np_.asarray(U))
            if LP._cheap_case == "K4":
                return dict(eps_T=None, why="K4: eps_T by s8_cheap from state_tf.npy")
            return eps0(np_, U, D)
        LP.eps_T = eps_wrap
        LP._cheap_eps_wrapped = True
    LP._cheap_out, LP._cheap_case = os.path.join(a.out, "lref_phase"), a.case
    sub = os.path.join(a.out, "lref_phase")
    ad = ARMS[a.arm]
    if ad.get("frozen"):                         # WITHDRAWN (29 Dec): rhem3 _passes_v3 (g10p) does not read L_refresh, so
        raise SystemExit("s8_cheap: arm B5 withdrawn: L_refresh 'frozen' is not read by the g10p pass loop (runs = the "
                         "lock); L_frozen = SPEC_3_rev2 G4, owned by the locked-L lane (install_frozen)")
    argv = ["run", "--arm", ad.get("lp_arm") or LP_ARM[variant], "--D", "%g" % CASES[a.case]["D"], "--courant",
            "%g" % a.courant, "--out", sub, "--N", str(r["N"])]
    if a.maxsteps:
        argv += ["--maxsteps", str(a.maxsteps)]
    if getattr(a, "a4", False):
        argv += ["--a4"]
    w0 = time.time()
    import s8_stage3 as S3_
    from integrators.scheme import hermlocked as HLk
    box = {}
    if not getattr(S3_, "_cheap_box", None):
        hb0 = S3_.herm_build

        def herm_build_box(a_, cx_, part):
            r_ = hb0(a_, cx_, part)
            S3_._cheap_box["sch"] = r_[0]
            if H31P_MODE.get("mode") == "pre":       # SPEC_9 1: pre form of the locked path (s8_h31pre; off = untouched)
                import s8_h31pre as H31P
                H31P.install(r_[0])
                H31P_MODE["pre"].append(r_[0])
            return r_
        S3_.herm_build = herm_build_box
        S3_._cheap_box = {}
    S3_._cheap_box.clear()
    H31P_MODE["mode"] = h31_mode()
    H31P_MODE["pre"] = []
    probe = float(os.environ.get("S8_ROUNDOFF_PROBE", "0") or 0)
    from integrators.scheme import march3 as M3_
    m_keep = M3_.march
    if probe:                                    # the locked path's round-off probe: the initial state x (1 + probe)
        def march_probe(sch, u0, *ar, **kw):
            return m_keep(sch, u0 * (1.0 + probe), *ar, **kw)
        M3_.march = march_probe
    b_keep = HLk.BUDGET
    if RUN["budget"]:
        HLk.BUDGET = int(RUN["budget"])          # SPEC_3_rev2 2.4 reruns (B = 40, 80); read by install_exit_rule at build
    try:
        LP.main(argv)
    finally:
        HLk.BUDGET = b_keep
        M3_.march = m_keep
    sch_ = S3_._cheap_box.get("sch")
    box["budget_rejections"] = (getattr(sch_, "v3cnt", {}) or {}).get("r4_pass_budget") if sch_ is not None else None
    box["budget"] = int(RUN["budget"] or b_keep)
    if H31P_MODE["mode"] == "pre":
        import s8_h31pre as H31P
        box["blocks"] = "pre (locked path, s8_h31pre)"
        box["h31pre"] = [H31P.record(x) for x in H31P_MODE["pre"]]
    if probe:
        box["roundoff_probe"] = dict(what="initial state x (1 + probe)", probe=probe)
    e = rjson(os.path.join(sub, "end.json"), {})
    hs = e.get("herm") or {}
    ok = e.get("ok")
    st = "ok" if ok else "failed"
    fb = float(hs.get("steps_fell_back") or 0)
    counted = float(hs.get("counted_steps") or max(1, r["N"] - 3))
    out = dict(status=st, reason=(None if ok else "%s %s" % (e.get("status"), (e.get("err") or "")[:300])),
               t_reached=e.get("t_reached"), ledger=e.get("ledger") or {}, counters=e.get("counters"),
               counted_steps=counted, start_levels=3, passes_per_step=(float(hs["Nbar_k"]) if hs.get("Nbar_k") else None),
               q_median=(e.get("q") or {}).get("q_median"), q_max=(e.get("q") or {}).get("q_max"),
               fallback_share=fb / max(1.0, counted), lref=e.get("lref"), wall_s=time.time() - w0, lref_phase_end=sub,
               eps_T_lref_phase=e.get("eps_T"), a4=e.get("a4"), **box)
    if ok and out["fallback_share"] > FB_FAIL:
        out.update(status="failed", reason="fallback share %.3f > 5 %%" % out["fallback_share"])
    return out


def cmd_run(a):
    import numpy as np
    require_on(a.arm, a.case)
    os.makedirs(a.out, exist_ok=True)
    if os.path.isfile(os.path.join(a.out, "end.json")):
        print("done already:", a.out)
        return 0
    run_lock(a.out)
    root = a.root or os.path.dirname(os.path.dirname(os.path.abspath(a.out)))
    variant = ARMS[a.arm]["variant"] if "variant" in ARMS[a.arm] else a.variant
    if a.case == "K4":
        rec = rjson(case_record_path(root, "K4"))
        if not rec:
            raise SystemExit("s8_cheap: K4 needs %s" % case_record_path(root, "K4"))
        lam_ref = rec["lambda_ref"]
    else:
        lam_ref = None
    cx, info = make_case(a.case, root)
    if ARMS[a.arm]["kind"] != "h31":
        install_lref(variant, lam_ref)
    elif ARMS[a.arm].get("spec2"):
        pass                                     # B1 / B5: s8_lref_phase installs its own arm (R2 / R1)
    else:
        KAPPA["lambda_ref"] = lam_ref
        if lam_ref is not None:
            install_lref(variant, lam_ref)
    r = rung(cx, a.courant, info["t_f"], a.N)
    meta = dict(arm=a.arm, arm_def=ARMS[a.arm], case=a.case, info=info, rung=r, variant=variant, argv=sys.argv,
                utc=time.strftime("%FT%TZ", time.gmtime()), switches=dict(S8_CHEAP=ENABLE, S8_PRICE_FPAIR=PRICE_FPAIR, S8_BLOCKS=BLOCKS))
    wjson(os.path.join(a.out, "meta.json"), meta)
    kind = ARMS[a.arm]["kind"]
    fn = dict(h31=run_h31, member=run_member, ms=run_onestep_or_ms, os=run_onestep_or_ms)[kind]
    end = fn(a, cx, info, r, root, variant)
    ad_ = ARMS[a.arm]
    end.setdefault("predictor", "locked_quintic" if kind == "h31" else (("partI_poly" if ad_.get("pred") == "part1" else
                                                                         "three_level") if kind == "member" else None))
    end.setdefault("blocks", BLOCKS if kind != "h31" else "off (locked path)")
    if kind == "h31":                            # SPEC_9 1: the locked path says which path it ran and why
        cr = BK.CHOICE_REC or {}
        end["h31_choice"] = dict(choice=H31P_MODE.get("mode", "off"),
                                 reason=(cr.get("reason") if BK.AUTO_MIN else
                                         ("requested" if H31P_MODE.get("mode") == "pre" else "off_requested")),
                                 src=("block_choice.json HERM31_RL" if BK.AUTO_MIN else "S8_H31_BLOCKS / S8_BLOCKS"))
    if BK.CHOICE_REC is not None:
        end["block_choice"] = BK.CHOICE_REC
    U = end.pop("U", None)
    if U is None and end.get("lref_phase_end"):
        pass
    end.update(meta)
    if end["status"] == "ok" and U is not None:
        np.save(os.path.join(a.out, "state_tf.npy"), np.asarray(U))
        if not a.maxsteps:
            end.update(eps_T(np, U, a.case, root))
        if end.get("eps_T") is not None and end["eps_T"] > ERR_FAIL:
            end.update(status="failed", reason="eps_T %.3g > 1e-1" % end["eps_T"])
    elif kind == "h31" and end["status"] == "ok":
        end["eps_T"] = end.get("eps_T_lref_phase")
        if a.case == "K4" or end["eps_T"] is None:
            sp = os.path.join(a.out, "lref_phase", "state_tf.npy")
            if os.path.isfile(sp):
                end.update(eps_T(np, np.load(sp), a.case, root))
    lr = (end.get("lref") or {}).get("rec") or {}
    if lr.get("c_ref"):
        lamref = lam_ref if lam_ref is not None else lr.get("K_a")
        end["mismatch_t0"] = mismatch(np, cx, np.asarray(cx.S.u), lr, lamref)
        if U is not None:
            end["mismatch_tf"] = mismatch(np, cx, np.asarray(U), lr, lamref)
    pr, pp = price_table(root)
    if pr:
        end["work"] = work(end.get("ledger") or {}, pr["prices"])
        end["work"]["table"] = pp
        end["work"]["C_start_march"] = start_march_work(end, pr["prices"])
        end["work"]["C_start"] = end["work"]["C_start"] + end["work"]["C_start_march"]
        if end.get("counted_steps"):
            end["work"]["per_step"] = end["work"]["C"] / max(1, end["counted_steps"])
    wjson(os.path.join(a.out, "end.json"), end)
    print("run %s %s C %g N %d: %s eps_T %s pass/step %s q_med %s fb %s wall %.0f s %s" % (
        a.arm, a.case, a.courant, r["N"], end["status"], end.get("eps_T"), end.get("passes_per_step"),
        end.get("q_median"), end.get("fallback_share"), end["wall_s"], (end.get("reason") or "")[:200]), flush=True)
    return 0


# ================================================================================================ ladders (spec 4)
def growth_failure(e):
    return e.get("status") == "failed" and any(w in (e.get("reason") or "") for w in
                                                ("growth", "nonfinite", "blowup", "inadmissible", "blown up"))


def rung_failed(e):
    return e.get("status") != "ok"


def cmd_ladder(a):
    """the spec 4 ladder of (case, arm), rungs in order, each rung's run in this process (out ROOT/runs/<case>_<arm>_C<C>)"""
    require_on(a.arm, a.case)
    root = a.out
    kind = ARMS[a.arm]["kind"]
    cx, info = make_case(a.case, root)
    ladder_rec = []

    tag = "" if BLOCKS == "off" else "_" + BLOCKS

    def one(C, variant="a"):
        d = os.path.join(root, "runs", "%s_%s_C%g%s%s" % (a.case, a.arm, C, "" if variant == "a" else "_b", tag))
        ns = _ns(arm=a.arm, case=a.case, courant=C, out=d, variant=variant, maxsteps=0, N=0, root=root, a4=False)
        e = rjson(os.path.join(d, "end.json"))
        if e is None:
            try:
                cmd_run(ns)
            except SystemExit as ex:
                if "live pid" in str(ex):
                    raise
                wjson(os.path.join(d, "end.json"), dict(status="failed", reason="SystemExit %s" % ex, arm=a.arm,
                                                        case=a.case, rung=dict(courant=C)))
            e = rjson(os.path.join(d, "end.json"), {})
        ladder_rec.append(dict(C=C, variant=variant, status=e.get("status"), eps_T=e.get("eps_T"),
                               reason=(e.get("reason") or "")[:200]))
        if variant == "a" and growth_failure(e) and not ARMS[a.arm].get("spec2"):
            one(C, "b")
        return e

    def counted_ok(C):
        if cx is None:
            return True
        r = rung(cx, C, info["t_f"])
        nl = CF.to_float(CF.MEMBERS[ARMS[a.arm]["member"]]())["levels"] if kind == "member" else \
            (3 if kind == "h31" else 5 if kind == "ms" else 1)
        return (r["N"] - (nl - 1)) >= MIN_COUNTED
    if ARMS[a.arm].get("spec2") or getattr(a, "spec2_ladder", False):
        ok32 = not rung_failed(one(SPEC2_LADDER[0]))
        one(SPEC2_LADDER[1])
        if ok32:
            for C in SPEC2_LADDER[2:]:
                if not counted_ok(C):
                    ladder_rec.append(dict(C=C, status="not_run_fewer_than_10_counted"))
                    break
                if rung_failed(one(C)):
                    break
    elif kind in ("h31", "member"):
        for C in HERM_LADDER:
            if not counted_ok(C):
                ladder_rec.append(dict(C=C, status="not_run_fewer_than_10_counted"))
                break
            if rung_failed(one(C)):
                break
        one(HERM_BELOW)
    else:
        lo = CMP_FLOOR_ONESTEP if kind == "os" else 0.32
        start = CMP_LADDER.index(lo if kind == "os" else 0.32)
        floor_i = CMP_LADDER.index(CMP_FLOOR_ONESTEP) if kind == "os" else 0
        for i in range(start, floor_i - 1, -1):
            one(CMP_LADDER[i])
        for i in range(start + 1, len(CMP_LADDER)):
            if not counted_ok(CMP_LADDER[i]):
                ladder_rec.append(dict(C=CMP_LADDER[i], status="not_run_fewer_than_10_counted"))
                break
            if rung_failed(one(CMP_LADDER[i])):
                break
    wjson(os.path.join(root, "ladders", "%s_%s%s.json" % (a.case, a.arm, tag)),
          dict(case=a.case, arm=a.arm, blocks=BLOCKS, rungs=ladder_rec))
    return 0


# ================================================================================================ reference (K4)
def cmd_ref(a):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import pa_run as PR
    require_on("H0", a.case)
    cx, info = make_case(a.case, a.out)
    d = ref_dir(a.case, a.out) + "_" + a.leg
    os.makedirs(d, exist_ok=True)
    if os.path.isfile(os.path.join(d, "end.json")):
        return 0
    tf = info["t_f"]
    fin = rung(cx, CMP_LADDER[0], tf)
    h = min(fin["dt"] / 4.0, 0.8 * math.sqrt(3.0) / float(cx.lambda_max))
    n = int(math.ceil(tf / h - 1e-9)) * (2 if a.leg == "h2" else 1)
    dt = tf / n
    wjson(os.path.join(d, "meta.json"), dict(case=a.case, dt=dt, n_steps=n, t_f=tf, lambda_max=cx.lambda_max, info=info,
                                             scheme="SSP-RK3 (pa_run.rk3_stepper)",
                                             rule="h = min(dt at Courant 0.04 / 4, 0.8 sqrt 3 / lambda_max(J(u0))); h2 = h/2"))
    step = PR.rk3_stepper(jax, jnp, cx, dt, False)
    U = cx.S.u
    w0 = time.time()
    for k in range(1, n + 1):
        U = step(U)
    jax.block_until_ready(U)
    np.save(os.path.join(d, "state_tf.npy"), np.asarray(U))
    wjson(os.path.join(d, "end.json"), dict(status="ok", k=n, t=n * dt, dt=dt, wall_s=time.time() - w0))
    print("ref %s %s: %d steps wall %.0f s" % (a.case, a.leg, n, time.time() - w0), flush=True)
    return 0


# ================================================================================================ prices
def _sync_leaves(y):
    """(device leaves to wait on, host leaves, other leaves) of y through tuple / list / dict nesting.  Host leaves
    (python bool / int / float / complex, numpy scalars and arrays) are synchronous by construction (float(), bool()
    conversions wait); 'other' (None, opaque objects) cannot be checked."""
    import numbers
    dev, host, other = [], [], []

    def walk(o):
        if isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif hasattr(o, "block_until_ready"):
            dev.append(o)
        elif isinstance(o, numbers.Number) or type(o).__module__ == "numpy":
            host.append(o)
        else:
            other.append(o)
    walk(y)
    return dev, host, other


def _timeit(fn, n):
    """n calls, then wait for EVERY device leaf of the last result.  Machine check (INCIDENT 29 Dec, lev_blk: the old timer
    waited only when the result itself had block_until_ready, so a tuple was timed at dispatch): a result with a leaf that
    is neither a device array nor a host number raises, and so does a result with no leaf at all."""
    t1 = time.perf_counter()
    for _ in range(n):
        y = fn()
    dev, host, other = _sync_leaves(y)
    if other or not (dev or host):
        raise TypeError("s8_cheap _timeit: result %s has %s; it cannot be checked to have finished (it would be timed "
                        "at dispatch).  Return device arrays or host numbers." % (
                            type(y).__name__, ("leaves of type %s" % sorted({type(o).__name__ for o in other}))
                            if other else "no leaf"))
    for x in dev:
        x.block_until_ready()
    return (time.perf_counter() - t1) / n


def cmd_price(a):
    """every key alone on this device.  Plain (switch OFF): per key one warm call, then 3 rounds x 11 calls, price = median
    of the round medians (the prices3d protocol).  f-paired (S8_PRICE_FPAIR on, PRICE_SPREAD_DIAGNOSIS 5.2-5.4): two warm
    rounds dropped; 7 rounds; in each round every key's batch is bracketed by 5 f calls before and after; r_k = c_k /
    mean(f before, f after); price c_k = c_f x median_rounds(r_k), c_f = the median of all bracket f timings (one shared
    c_f); f's IQR / median and the share of f calls within 3 % of the minimum are recorded (flag when IQR/median > 5 %)"""
    import numpy as np
    import jax
    keys, L, dt, R3 = _price_setup(a)
    for k, fn in keys.items():                                           # compile / warm
        _timeit(fn, 2)
    return _price_measure(a, keys, L, dt, R3, np, jax)


def _price_setup(a):
    """the price keys of cmd_price (one transport per process): -> keys {name: callable}, L, dt, R3"""
    import jax
    import jax.numpy as jnp
    import s8_linear as SL
    from integrators.scheme import rhem3 as R3
    require_on("H0", a.case)
    cx, info = make_case(a.case, a.out)
    install_lref("a", None)
    prob = SL.make_prob(cx, "lambda0")
    u0 = cx.S.u
    L = prob.Lmake(u0)
    led = Led()
    ft = FT(L, led, int(u0.size))
    dt = rung(cx, 0.64, info["t_f"])["dt"]
    f0 = prob.f(u0, 0.0)
    U = ft._fwd(u0)
    M = jnp.linalg.inv(jnp.eye(L.nf, dtype=L.S.dtype) - 0.3 * dt * L.S)
    L._setup(R3.G1, dt)
    L._setup(R3.G2, dt)
    n = int(u0.size)
    keys = {
        "f": lambda: prob.f(u0, 0.0), "jv": lambda: prob.jvp(u0, f0), "L_apply": lambda: L.apply(f0),
        "solve_r": lambda: L._solve(R3.G1, f0, dt, "p")[0], "solve_c": lambda: L._solve(R3.G2, f0, dt, "p")[0],
        "fft": lambda: ft._fwd(f0), "ifft": lambda: ft._inv(U), "bmul": lambda: ft._bm(M, U),
        "caxpy": lambda: 1.5 * U + U, "axpy[n=%d]" % n: lambda: 1.5 * f0 + u0, "scale[n=%d]" % n: lambda: 1.5 * f0,
        "norm[n=%d]" % n: lambda: prob.norm(f0), "dot[n=%d]" % n: lambda: prob.dot(f0, u0),
        "vop[n=%d]" % n: lambda: f0 * u0, "admissible": lambda: prob.admissible(u0),
        "L_form[3d]": lambda: prob.Lmake(u0).S,
    }
    keys.update(BK.block_price_keys(jax, jnp, L.S, U, ft._fwd(f0)))     # SPEC_2 Part A fused kernels (pre / eig)
    return keys, L, dt, R3


def cmd_price_audit(a):
    """INCIDENT 29 Dec (lev_blk): for every price key, the type of its result, whether the OLD timer (waited only when
    the result itself has block_until_ready) waited at all, and the per-call time under the old timer, the fixed timer
    and with a wait after every call; ratios to f.  Record only; writes OUT/price_audit.json."""
    import numpy as np
    import jax
    keys, L, dt, R3 = _price_setup(a)

    def old(fn, n):
        t1 = time.perf_counter()
        for _ in range(n):
            y = fn()
        if hasattr(y, "block_until_ready"):
            jax.block_until_ready(y)
        return (time.perf_counter() - t1) / n

    def each(fn, n):
        ts = []
        for _ in range(n):
            t1 = time.perf_counter()
            jax.block_until_ready(fn())
            ts.append(time.perf_counter() - t1)
        return float(np.median(ts))
    rows = {}
    for k, fn in keys.items():
        y = fn()
        jax.block_until_ready(y)
        fn()
        dv, hs, ot = _sync_leaves(y)
        rows[k] = dict(result_type=type(y).__name__, n_device_leaves=len(dv), n_host_leaves=len(hs), n_other=len(ot),
                       old_timer_waited=hasattr(y, "block_until_ready"))
    for k, fn in keys.items():
        r = rows[k]
        r["old_s"] = float(np.median([old(fn, 11) for _ in range(3)]))
        try:
            r["new_s"] = float(np.median([_timeit(fn, 11) for _ in range(3)]))
        except TypeError as ex:
            r["new_s"], r["new_error"] = None, str(ex)[:160]
        r["each_s"] = each(fn, 21)
    cf = rows["f"]["each_s"]
    for r in rows.values():
        for t in ("old", "new", "each"):
            r[t + "_over_f"] = (r[t + "_s"] / cf) if r.get(t + "_s") is not None else None
    bad = sorted(k for k, r in rows.items() if not r["old_timer_waited"] and r["n_device_leaves"])
    wjson(os.path.join(a.out, "price_audit.json"), dict(case=a.case, c_f_each_s=cf, rows=rows, old_timer_did_not_wait=bad))
    for k in sorted(rows):
        r = rows[k]
        print("%-14s %-10s dev %d host %d other %d old_waited %-5s old %.4g new %s each %.4g (x f)" % (
            k, r["result_type"], r["n_device_leaves"], r["n_host_leaves"], r["n_other"], r["old_timer_waited"], r["old_over_f"],
            "%.4g" % r["new_over_f"] if r["new_over_f"] is not None else "RAISES", r["each_over_f"]), flush=True)
    print("old timer did not wait on:", bad, flush=True)
    return 0


def _price_measure(a, keys, L, dt, R3, np, jax):
    t0 = time.time()
    raw = {}
    if PRICE_FPAIR:
        for _ in range(2):
            for k, fn in keys.items():
                _timeit(fn, 3)
        rounds, fts = 7, []
        rk = {k: [] for k in keys}
        ck = {k: [] for k in keys}
        for _ in range(rounds):
            for k, fn in keys.items():
                fb = [_timeit(keys["f"], 1) for _ in range(5)]
                c = float(np.median([_timeit(fn, 1) for _ in range(11)]))
                fa = [_timeit(keys["f"], 1) for _ in range(5)]
                fm = 0.5 * (float(np.median(fb)) + float(np.median(fa)))
                fts += fb + fa
                rk[k].append(c / fm)
                ck[k].append(c)
        cf = float(np.median(fts))
        prices = {k: cf * float(np.median(v)) for k, v in rk.items()}
        prices["f"] = cf
        q1, q3 = np.percentile(fts, [25, 75])
        raw = dict(ratios=rk, abs=ck, f_bracket=fts, f_iqr_over_median=float((q3 - q1) / cf),
                   f_share_within_3pct_of_min=float(np.mean(np.asarray(fts) <= 1.03 * min(fts))),
                   flag=bool((q3 - q1) / cf > 0.05))
        mode = "f-paired (PRICE_SPREAD_DIAGNOSIS 5.2-5.4)"
    else:
        prices = {}
        for k, fn in keys.items():
            meds = [float(np.median([_timeit(fn, 1) for _ in range(11)])) for _ in range(3)]
            prices[k] = float(np.median(meds))
            raw[k] = meds
        mode = "plain alone (3 rounds x 11, median of medians)"
    for g in ("r", "c"):
        su = []
        for i in range(4):
            gg = R3.G1 if g == "r" else R3.G2
            L.dS.pop((complex(gg), float(dt * (2 + i))), None)
            t1 = time.perf_counter()
            jax.block_until_ready(L._setup(gg, dt * (2 + i)))
            su.append(time.perf_counter() - t1)
        prices["solve_setup_" + g] = sorted(su[1:])[1]
        prices["gmres_it_" + g] = 0.0
    dev = dict(device=str(jax.devices()[0]), platform=jax.devices()[0].platform,
               laptop=not bool(os.environ.get("SLURM_JOB_ID")))
    out = dict(case=a.case, dt=dt, prices=prices, ratio_to_f={k: v / prices["f"] for k, v in prices.items()},
               mode=mode, device=dev, wall_s=time.time() - t0, raw=raw,
               flag=("LAPTOP CPU prices (not L40S)" if dev["laptop"] else "alone on the card"))
    wjson(os.path.join(a.out, "prices", "prices.json"), out)
    print("prices (%s): f %.4g s; " % (mode, prices["f"]) + ", ".join("%s %.3g" % (k, v / prices["f"]) for k, v in
                                                                      sorted(prices.items())), flush=True)
    return 0


# ================================================================================================ runs.csv
COLS = ("arm", "arm_label", "case", "variant", "courant", "courant_actual", "N", "dt", "t_f", "status", "reason", "eps_T",
        "floor", "C", "C_f", "C_jv", "C_block_solves", "C_operator", "C_vector", "C_other", "C_per_step",
        "passes_per_step", "q_median", "q_max", "rejected_steps", "fell_back_steps", "fallback_share",
        "counted_h31_steps", "counted_steps", "setup_count", "setup_wall_s", "start_levels", "C_start", "start_wall_s",
        "wall_s", "n_f", "n_f_fd", "n_fft", "n_ifft", "n_bmul", "n_Smul", "n_L_apply", "n_solve_r", "n_solve_c",
        "mismatch_t0_speed_max", "mismatch_t0_speed_median", "mismatch_tf_speed_max", "mismatch_tf_speed_median",
        "mismatch_t0_lam_min", "mismatch_t0_lam_max", "mismatch_tf_lam_min", "mismatch_tf_lam_max", "price_table",
        "unpriced", "path", "predictor", "blocks", "tol_full", "budget", "budget_rejections")


def _winpath(p):
    """a /mnt/c/... path written under WSL, read from Windows python (and vice versa no change)"""
    if os.name == "nt" and p.startswith("/mnt/") and len(p) > 6:
        return p[5].upper() + ":" + p[6:]
    return p


def _sumkey(led, key):
    return sum(v for k, v in led.items() if k.split("|")[-1].split("[")[0] == key and not k.split("|")[-2] == "start")


def row_of(e, path):
    led = e.get("ledger") or {}
    w = dict(e.get("work") or {})
    if w and "C_start_march" not in w and w.get("table") and os.path.isfile(_winpath(w["table"])):
        pr = rjson(_winpath(w["table"]))["prices"]          # end records written before the start-march fix
        w["C_start_march"] = start_march_work(e, pr)
        w["C_start"] = (w.get("C_start") or 0.0) + w["C_start_march"]
    sp = w.get("split") or {}
    cnt = e.get("counters") or {}
    su = e.get("setup") or {}
    lg = su.get("log") if isinstance(su, dict) else None
    r = e.get("rung") or {}
    m0, m1 = e.get("mismatch_t0") or {}, e.get("mismatch_tf") or {}
    st = e.get("start") or {}
    return dict(arm=e.get("arm"), arm_label=(e.get("arm_def") or {}).get("label"), case=e.get("case"),
                variant=e.get("variant"), courant=r.get("courant"), courant_actual=r.get("courant_actual"), N=r.get("N"),
                dt=r.get("dt"), t_f=r.get("t_f"), status=e.get("status"), reason=(e.get("reason") or "")[:160].replace("\n", " "),
                eps_T=e.get("eps_T"), floor=e.get("floor"), C=w.get("C"), C_f=sp.get("f"), C_jv=sp.get("jv"),
                C_block_solves=sp.get("block_solves"), C_operator=sp.get("operator"), C_vector=sp.get("vector"),
                C_other=sp.get("other"), C_per_step=w.get("per_step"), passes_per_step=e.get("passes_per_step"),
                q_median=e.get("q_median"), q_max=e.get("q_max"), rejected_steps=cnt.get("rejected"),
                fell_back_steps=cnt.get("fell_back"), fallback_share=e.get("fallback_share"),
                counted_h31_steps=cnt.get("refill_h31"), counted_steps=e.get("counted_steps"),
                setup_count=(len(lg) if lg else None), setup_wall_s=(su.get("wall_s") if isinstance(su, dict) else None),
                start_levels=e.get("start_levels"), C_start=w.get("C_start"), start_wall_s=st.get("wall_s"),
                wall_s=e.get("wall_s"), n_f=_sumkey(led, "f"), n_f_fd=_sumkey(led, "f_fd"), n_fft=_sumkey(led, "fft"),
                n_ifft=_sumkey(led, "ifft"), n_bmul=_sumkey(led, "bmul"), n_Smul=_sumkey(led, "Smul"),
                n_L_apply=_sumkey(led, "L_apply"), n_solve_r=_sumkey(led, "solve_r"), n_solve_c=_sumkey(led, "solve_c"),
                mismatch_t0_speed_max=m0.get("speed_max"), mismatch_t0_speed_median=m0.get("speed_median"),
                mismatch_tf_speed_max=m1.get("speed_max"), mismatch_tf_speed_median=m1.get("speed_median"),
                mismatch_t0_lam_min=m0.get("lam_min"), mismatch_t0_lam_max=m0.get("lam_max"),
                mismatch_tf_lam_min=m1.get("lam_min"), mismatch_tf_lam_max=m1.get("lam_max"),
                price_table=w.get("table"), unpriced=";".join(w.get("unpriced") or []), path=path,
                predictor=e.get("predictor"), blocks=(e.get("blocks") if not isinstance(e.get("blocks"), dict) else
                                                      e["blocks"].get("mode")),
                tol_full=e.get("tol_full"), budget=e.get("budget"), budget_rejections=e.get("budget_rejections"))


def cmd_collect(a):
    import csv
    rows = []
    for dp, dn, fn in os.walk(a.root):
        if "end.json" in fn and os.path.isfile(os.path.join(dp, "meta.json")) and "lref_phase" not in dp and \
                not os.path.basename(dp).startswith("D"):
            e = rjson(os.path.join(dp, "end.json"))
            if e and e.get("arm"):
                rows.append(row_of(e, dp))
    rows.sort(key=lambda r: (str(r["case"]), str(r["arm"]), float(r["courant"] or 0)))
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("rows", len(rows), "->", a.csv)
    return 0


# ================================================================================================ task list (spec 6)
def tasks():
    """the ladder tasks in the spec 6 priority order (tests, prices, K4 case data and the K4 reference run before the pool,
    in the job script); one line per (case, arm) ladder: '<name> <ladder args>'"""
    out = []
    for case in ("K2", "K1"):
        for arm in ("H0", "H1", "H2", "H3", "H4", "C2", "C3", "C4"):
            out.append("%s_%s --case %s --arm %s" % (case, arm, case, arm))
    for case in ("K2", "K1"):
        for arm in ("C6", "C1", "C5"):
            out.append("%s_%s --case %s --arm %s" % (case, arm, case, arm))
    for arm in ("H2", "H1", "H0", "C2", "C3", "C6"):
        out.append("K4_%s --case K4 --arm %s" % (arm, arm))
    for arm in ("H2", "H1", "H0", "C3", "C6"):
        out.append("K3_%s --case K3 --arm %s" % (arm, arm))
    out.append("K2_H5 --case K2 --arm H5")
    return out


ST3_METHOD = {"C1": "SBDF4", "C2": "SBDF5", "C3": "AdamsPade5_i", "C4": "ARK4", "C5": "ARK5"}


def cmd_t5(a):
    """T5 (spec 2.4): each comparator on L_ref at its smallest completed rung vs its Stage 3 run (L_lambda0 + L_mu part,
    err_l2 of Stage 3 runs.csv, env S8_ST3_RUNS) at the nearest step count N, same case: pass when eps_T(L_ref) <= 3 x
    eps(Stage 3) (or better).  ARK5 has no Stage 3 runs (not_run_failed_verification): reported as 'no Stage 3 record'."""
    import csv
    st3 = list(csv.DictReader(open(os.environ["S8_ST3_RUNS"], newline="")))
    mine = list(csv.DictReader(open(a.csv, newline="")))
    rows = []
    for case in ("K2", "K1", "K3"):
        D = CASES[case]["D"]
        for arm, meth in ST3_METHOD.items():
            ok = [r for r in mine if r["case"] == case and r["arm"] == arm and r["status"] == "ok" and r["eps_T"]]
            if not ok:
                continue
            r = min(ok, key=lambda x: float(x["courant"]))
            N = int(r["N"])
            cand = [x for x in st3 if x["method"] == meth and x["part"] == "lambda0+mu" and float(x["D"]) == D and
                    x["status"] == "ok" and x.get("err_l2")]
            if not cand:
                rows.append(dict(case=case, arm=arm, method=meth, N=N, eps=float(r["eps_T"]), st3=None,
                                 verdict="no Stage 3 record"))
                continue
            c = min(cand, key=lambda x: abs(int(x["N"]) - N))
            e3 = float(c["err_l2"])
            e = float(r["eps_T"])
            rows.append(dict(case=case, arm=arm, method=meth, courant=float(r["courant"]), N=N, eps=e, st3_N=int(c["N"]),
                             st3=e3, ratio=e / e3, verdict=("PASS" if e <= 3.0 * e3 else "FAIL")))
    wjson(os.path.join(a.out, "T5.json"), dict(rows=rows))
    for x in rows:
        print("T5 %s %s %s N %s eps %.3g st3(N %s) %s -> %s" % (x["case"], x["arm"], x["method"], x["N"], x["eps"],
                                                              x.get("st3_N"), x.get("st3"), x["verdict"]), flush=True)
    return 0


def cmd_t3(a):
    """T3 for one member arm: K2, Courant 0.1, the first 10 accepted full steps, residual outside the loop"""
    require_on(a.arm, "K2")
    ns = _ns(arm=a.arm, case="K2", courant=0.1, out=a.out, variant="a", maxsteps=12, N=0, root=a.root, a4=True,
             a4_only=True)
    cmd_run(ns)
    e = rjson(os.path.join(a.out, "end.json"), {})
    rows = e.get("a4") or []
    mx = max((r["fd_G_over_1pu"] for r in rows), default=None)
    mxe = max((r["exact_G_over_1pu"] for r in rows), default=None)
    res = dict(arm=a.arm, n=len(rows), max_fd=mx, max_exact=mxe, ok=bool(rows and len(rows) >= 10 and mx <= TOL),
               rows=rows)
    wjson(os.path.join(a.out, "T3.json"), res)
    print("T3 %s: n %d max |E^-1 R|/(1+|u|) fd %s exact %s -> %s" % (a.arm, len(rows), mx, mxe,
                                                                      "PASS" if res["ok"] else "FAIL"), flush=True)
    return 0

# ================================================================================================ SPEC_3_rev2 grid (G1 - G3)
# contract of the combo driver (section8_combo_20261229/s8_combo_grid.py GRID_CONTRACT):
#   grid-ladder --name NAME --case K --scheme S --lin Lref|LD --rules RL|R1|R2|none --tol TOL --budget B --rungs B12|C18 --out ROOT
#   grid-test --test spec|partA|a4_LD|rl_coef --out DIR
GRID_MEMBERS = ("HERM31", "HERM33", "HERM44", "HERM71", "HERM62")
GRID_COMPS = {"SBDF4": "C1", "SBDF5": "C2", "AdamsPade5_i": "C3", "ARK4": "C4", "ARK5": "C5", "ETDRK4": "C6"}
GRID_RULES = {"RL": dict(relaxed=False, theta=THETA_LOCK, pred="part1"), "R1": dict(relaxed=True, theta=1.0, pred="2.3"),
              "R2": dict(relaxed=True, theta=2.0, pred="2.3")}
GRID_LIN = {"Lref": "a", "LD": "r2"}
GRID_RUNGS = {"B12": ((0.16, 0.32, 0.45, 0.6, 0.9, 1.2, 1.8, 2.4, 3.6, 4.8, 7.2, 9.6), 8),
              "C18": (tuple(sorted({0.6, 0.45, 0.3165, 0.22, 0.158, 0.11, 0.079, 0.056, 0.04, 0.028,
                                    9.6, 7.2, 4.8, 3.6, 2.4, 1.8, 1.2, 0.9})), 8)}
for _s in GRID_MEMBERS:
    for _r, _d in GRID_RULES.items():
        if _s == "HERM31" and _r == "RL":
            ARMS["g%s_%s" % (_s, _r)] = dict(kind="h31", grid=True, label="HERM(3,1) RL = the locked path (H0 / R3a / R2)")
        else:
            ARMS["g%s_%s" % (_s, _r)] = dict(kind="member", member=_s, grid=True, label="%s rules %s" % (_s, _r), **_d)
for _s, _c in GRID_COMPS.items():
    ARMS["g" + _s] = dict(ARMS[_c], grid=True)


def grid_arm(scheme, rules):
    if scheme in GRID_COMPS:
        return "g" + scheme
    if scheme not in GRID_MEMBERS or rules not in GRID_RULES:
        raise SystemExit("s8_cheap grid: scheme %r / rules %r not in this entry" % (scheme, rules))
    return "g%s_%s" % (scheme, rules)


def cmd_grid_ladder(a):
    """one ladder of the grid: rungs in ascending order until the first failed rung (SPEC.md 4 failure rules: status not
    ok, eps_T > 1e-1, fallback share > 5 %); a rung predicted above the 20-min cap (the previous rung's wall per step x N)
    or stopped by it is recorded 'skipped_wall' and the ladder goes on (coarser rungs are cheaper).  Exit 4 at the
    driver's deadline (S8_DEADLINE, epoch s) before a rung; the ladder file is written last, only when it stops."""
    if a.lin not in GRID_LIN:
        print("s8_cheap grid-ladder: linear part %s is not this entry's (Lref, LD only)" % a.lin, flush=True)
        return 2
    arm = grid_arm(a.scheme, a.rules)
    require_on(arm, a.case)
    if BK.AUTO_MIN:                              # one path per scheme for the whole grid (block_choice.json)
        global BLOCKS
        if ARMS[arm]["kind"] == "h31":           # SPEC_9 1: the locked path's own entry HERM31_RL (its own gate)
            BLOCKS, _ = BK.choose("HERM31_RL")
            BK.CHOICE_REC["rules"] = "RL"
        else:
            BLOCKS, _ = BK.choose(a.scheme)
    RUN["tol"] = float(a.tol) if (a.tol and float(a.tol) > 0) else TOL
    RUN["budget"] = int(a.budget) if (a.budget and int(a.budget) != B) else None
    if ARMS[arm]["kind"] == "h31" and RUN["tol"] != TOL:
        raise SystemExit("s8_cheap grid: HERM(3,1) RL runs the locked path: full-step tolerance stays 3e-10")
    root = a.out
    lf = os.path.join(root, "ladders", a.name + ".json")
    if os.path.isfile(lf):
        print("ladder done already:", lf)
        return 0
    gdir = os.environ.get("S8_COMBO_GATES", "")
    bad = [g for g in (a.gates or "").replace(";", ",").split(",") if g and
           not (rjson(os.path.join(gdir, g, "test.json"), {}) or {}).get("ok")]
    if bad:                                      # SPEC_3_rev2 4.2: a failed test stops the tasks that depend on it
        wjson(lf, dict(name=a.name, case=a.case, scheme=a.scheme, lin=a.lin, rules=a.rules, status="not_run_gate_failed",
                       gates_failed=bad, gates_dir=gdir, rungs=[]))
        return 0
    cx, info = make_case(a.case, root)
    cs, nmin = GRID_RUNGS[a.rungs]
    dl = float(os.environ.get("S8_DEADLINE", "0") or 0)
    recs, per_step = [], None
    for C in sorted(cs):
        r = rung(cx, C, info["t_f"])
        if r["N"] < nmin:
            recs.append(dict(courant=C, N=r["N"], status="not_run_N_below_%d" % nmin))
            continue
        d = os.path.join(root, "runs", "%s_C%g" % (a.name, C))
        e = rjson(os.path.join(d, "end.json"))
        if e is None:
            if dl and time.time() > dl - 60:
                print("deadline: stop before rung %g" % C, flush=True)
                return 4
            if per_step and per_step * r["N"] > MAX_RUN_S:
                os.makedirs(d, exist_ok=True)
                e = dict(status="skipped_wall", reason="predicted %.0f s > cap %.0f s (previous rung %.3g s/step)" %
                         (per_step * r["N"], MAX_RUN_S, per_step), arm=arm, case=a.case, rung=r)
                wjson(os.path.join(d, "end.json"), e)
            else:
                ns = _ns(arm=arm, case=a.case, courant=C, out=d, variant=GRID_LIN[a.lin], maxsteps=0, N=0, root=root,
                         a4=False)
                try:
                    cmd_run(ns)
                except SystemExit as ex:
                    if "live pid" in str(ex):
                        raise
                    wjson(os.path.join(d, "end.json"), dict(status="failed", reason="SystemExit %s" % ex, arm=arm,
                                                            case=a.case, rung=r))
                e = rjson(os.path.join(d, "end.json"), {})
        if e.get("wall_s") and r["N"]:
            per_step = float(e["wall_s"]) / r["N"]
        recs.append(dict(courant=C, N=r["N"], status=e.get("status"), eps_T=e.get("eps_T"),
                         budget_rejections=e.get("budget_rejections"), passes_per_step=e.get("passes_per_step"),
                         reason=(e.get("reason") or "")[:200]))
        if e.get("status") == "skipped_wall":
            continue
        if rung_failed(e):
            break
    wjson(lf, dict(name=a.name, case=a.case, scheme=a.scheme, lin=a.lin, rules=a.rules, tol=RUN["tol"],
                   budget=RUN["budget"] or B, blocks=BLOCKS, blocks_src=BK.BLOCKS_SRC, block_choice=BK.CHOICE_REC,
                   arm=arm, rungs=recs))
    return 0


def _cmp_dirs(da, db):
    import numpy as np
    ea, eb = rjson(os.path.join(da, "end.json"), {}), rjson(os.path.join(db, "end.json"), {})
    out = dict(a=da, b=db, status=[ea.get("status"), eb.get("status")], eps_T=[ea.get("eps_T"), eb.get("eps_T")])
    def _sd(d):                                  # the locked path (run_h31) keeps state and steps in lref_phase/
        return os.path.join(d, "lref_phase") if (not os.path.isfile(os.path.join(d, "steps.jsonl")) and
                                                 os.path.isfile(os.path.join(d, "lref_phase", "steps.jsonl"))) else d
    da_, db_ = _sd(da), _sd(db)
    pa, pb = os.path.join(da, "state_tf.npy"), os.path.join(db, "state_tf.npy")
    if not (os.path.isfile(pa) and os.path.isfile(pb)):
        pa, pb = os.path.join(da_, "state_tf.npy"), os.path.join(db_, "state_tf.npy")
    if os.path.isfile(pa) and os.path.isfile(pb):
        Ua, Ub = np.load(pa), np.load(pb)
        out["rel_diff"] = float(np.linalg.norm(Ua - Ub) / np.linalg.norm(Ua))
        out["bit_identical"] = bool(np.array_equal(Ua, Ub))
    sa, sb = os.path.join(da_, "steps.jsonl"), os.path.join(db_, "steps.jsonl")
    if os.path.isfile(sa) and os.path.isfile(sb):
        na = [json.loads(x).get("npass") for x in open(sa)]
        nb = [json.loads(x).get("npass") for x in open(sb)]
        out["same_passes"] = na == nb
        if da_ != da:                            # locked path: also the step kind, stop and fallback of every step
            ka = [tuple(json.loads(x).get(k) for k in ("kind", "npass", "stop", "substep_fallback", "status")) for x in open(sa)]
            kb = [tuple(json.loads(x).get(k) for k in ("kind", "npass", "stop", "substep_fallback", "status")) for x in open(sb)]
            out["same_steps"] = ka == kb
            out["same_passes"] = out["same_passes"] and ka == kb
            out["n_steps_records"] = [len(ka), len(kb)]
    return out


def _sub(cmd, env):
    import subprocess
    e = dict(os.environ)
    e.update(env)
    return subprocess.run([sys.executable, "-B", os.path.abspath(__file__)] + cmd, env=e).returncode


def _grid_subset():
    """LAPTOP SMOKE ONLY: S8_GRID_SUBSET (comma list: partA rows 'H1@0.64', T3 rows 'T3@H1', block_choice schemes 'HERM44')
    restricts grid-test; recorded as 'subset' in test.json, and such a test.json never says ok for partA"""
    v = os.environ.get("S8_GRID_SUBSET", "").strip()
    return set(x.strip() for x in v.split(",") if x.strip()) if v else None


def cmd_grid_test(a):
    """grid-test: spec (T2 coefficients + T3 for HERM(3,3), (4,4), (7,1)), partA (SPEC_2 A-T2/A-T3/A-T4 on this device;
    A-T1 = the laptop evidence, bit-identical, REPORT SPEC 2), a4_LD (SPEC_2 Part B A4 on L_D: HERM(3,1) locked and
    HERM(4,4) R1), rl_coef (SPEC_3_rev2 2.2).  Each run in a child process (one transport per process).  Writes
    OUT/test.json {"ok": ...} last."""
    out = a.out
    os.makedirs(out, exist_ok=True)
    res = dict(test=a.test)
    if a.test == "rl_coef":
        r = CF.check_pred_part1()
        res.update(ok=r["ok"], detail=r)
    elif a.test == "spec":
        r = CF.t2_all()
        res["T2"] = r["ok"]
        t3 = {}
        for arm in ("H3", "H1", "H4", "H6"):
            d = os.path.join(out, "T3_" + arm)
            _sub(["t3", "--arm", arm, "--out", d, "--root", out], {})
            t3[arm] = (rjson(os.path.join(d, "T3.json"), {}) or {}).get("max_fd")
        res.update(T3=t3, ok=bool(r["ok"] and all(v is not None and v <= TOL for v in t3.values())))
    elif a.test == "block_choice":
        # S8_BLOCK_ALG=auto_min: per scheme, counted work per step under off and pre from a short calibration run (K2,
        # L_ref, members R1 at Courant 0.64, comparators at 0.16, 12 steps), priced with THIS card's prices
        # (S8_CHEAP_PRICES); choice = the cheaper path, fixed for the whole grid.  pre is eligible only if
        # $S8_COMBO_GATES/partA/test.json is ok; otherwise every scheme is off (no calibration run).
        gp = os.path.join(os.environ.get("S8_COMBO_GATES", ""), "partA", "test.json")
        pj = rjson(gp, {}) or {}
        pa_ok = bool(pj.get("ok") or (_grid_subset() and pj.get("ok_on_subset")))   # the subset branch: laptop smoke only
        sch = {}
        if pa_ok:
            cal = [(m, "g%s_R1" % m, 0.64) for m in GRID_MEMBERS] + [(c, "g" + c, 0.16) for c in GRID_COMPS]
            if _grid_subset():
                cal = [x for x in cal if x[0] in _grid_subset()]
            for scheme, arm, C in cal:
                r = {}
                for blk in ("off", "pre"):
                    d = os.path.join(out, "runs", "%s_K2_C%g_%s" % (scheme, C, blk))
                    if not os.path.isfile(os.path.join(d, "end.json")):
                        _sub(["run", "--arm", arm, "--case", "K2", "--courant", "%g" % C, "--out", d, "--root", out,
                              "--maxsteps", "12"], {"S8_BLOCKS": blk})
                    e = rjson(os.path.join(d, "end.json"), {}) or {}
                    w, n = e.get("work") or {}, e.get("counted_steps") or 0
                    r[blk] = dict(status=e.get("status"), C_per_step=(w.get("C") / n if (w.get("C") and n) else None),
                                  unpriced=w.get("unpriced"), passes_per_step=e.get("passes_per_step"), path=d)
                co, cp = r["off"]["C_per_step"], r["pre"]["C_per_step"]
                good = (r["pre"]["status"] == "ok" and r["off"]["status"] == "ok" and co and cp
                        and not r["pre"]["unpriced"] and not r["off"]["unpriced"])
                ch = "pre" if (good and cp < co) else "off"
                sch[scheme] = dict(C_off=co, C_pre=cp, choice=ch, calib=r,
                                   why=("cheaper on this card" if good else "calibration incomplete: off"))
        h31_ok = bool(pj.get("ok_h31_rl") or (_grid_subset() and pj.get("ok_h31_rl_on_subset")))
        if not h31_ok:
            sch["HERM31_RL"] = dict(choice="off", reason="pre_not_gated", C_off=None, C_pre=None,
                                    why="locked HERM(3,1) pre form: its partA rows (K2, Courant 0.64 / 1.28, L_ref / L_D) "
                                        "did not pass on this card (or partA missing)")
        elif not _grid_subset() or "HERM31_RL" in _grid_subset():
            r = {}
            for blk in ("off", "pre"):
                d = os.path.join(out, "runs", "HERM31_RL_K2_C0.64_%s" % blk)
                if not os.path.isfile(os.path.join(d, "end.json")):
                    _sub(["run", "--arm", "gHERM31_RL", "--case", "K2", "--courant", "0.64", "--out", d, "--root", out,
                          "--maxsteps", "12"], {"S8_BLOCKS": blk})
                e = rjson(os.path.join(d, "end.json"), {}) or {}
                w, n = e.get("work") or {}, e.get("counted_steps") or 0
                r[blk] = dict(status=e.get("status"), C_per_step=(w.get("C") / n if (w.get("C") and n) else None),
                              unpriced=w.get("unpriced"), passes_per_step=e.get("passes_per_step"), path=d)
            co, cp = r["off"]["C_per_step"], r["pre"]["C_per_step"]
            good = (r["pre"]["status"] == "ok" and r["off"]["status"] == "ok" and co and cp
                    and not r["pre"]["unpriced"] and not r["off"]["unpriced"])
            ch = "pre" if (good and cp < co) else "off"
            sch["HERM31_RL"] = dict(C_off=co, C_pre=cp, choice=ch, calib=r,
                                    reason=("cheaper" if good else "calibration_incomplete"),
                                    why=("cheaper on this card" if good else "calibration incomplete: off"))
        bc = dict(partA_ok=pa_ok, partA_h31_rl_ok=h31_ok, partA_file=gp, subset=sorted(_grid_subset()) if _grid_subset() else None, prices=os.environ.get("S8_CHEAP_PRICES"), schemes=sch,
                  utc=time.strftime("%FT%TZ", time.gmtime()),
                  rule="per scheme min(off, pre) of counted work per step (K2 L_ref, 12 steps, this card's prices); "
                       "fixed for the whole grid; pre only if partA ok")
        fp = os.environ.get("S8_BLOCK_CHOICE") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(out))),
                                                                "block_choice.json")
        wjson(fp, bc)
        res.update(block_choice=bc, file=fp, ok=True)
    elif a.test == "a4_LD":
        t3 = {}
        for arm in ("B1", "B2"):
            d = os.path.join(out, "A4_" + arm)
            _sub(["t3", "--arm", arm, "--out", d, "--root", out], {})
            t3[arm] = (rjson(os.path.join(d, "T3.json"), {}) or {}).get("max_fd")
        res.update(A4=t3, ok=all(v is not None and v <= TOL for v in t3.values()))
    elif a.test == "partA":
        runs = [(m, C, "a") for m in ("H1", "H3", "H4", "H31G", "H6") for C in (0.64, 1.28)] + \
               [(c, 0.16, "a") for c in ("C1", "C2", "C3", "C4", "C5", "C6")] + \
               [("H0", C, v) for v in ("a", "r2") for C in (0.64, 1.28)]       # SPEC_9 1: LOCKED HERM(3,1), RL
        sub = _grid_subset()
        if sub:
            runs = [(x, C, v) for x, C, v in runs if "%s%s@%g" % (x, "" if v == "a" else v, C) in sub]
        rows = []
        for arm, C, v in runs:
            dd = {}
            tag = "" if v == "a" else "_" + v
            for blk in ("off", "pre"):
                dd[blk] = os.path.join(out, "runs", "%s%s_K2_C%g_%s" % (arm, tag, C, blk))
                if not os.path.isfile(os.path.join(dd[blk], "end.json")):
                    _sub(["run", "--arm", arm, "--case", "K2", "--courant", "%g" % C, "--out", dd[blk], "--root", out,
                          "--variant", v], {"S8_BLOCKS": blk})
            rows.append(dict(arm=arm, courant=C, variant=v, **_cmp_dirs(dd["off"], dd["pre"])))
        for x in rows:                           # each row against its OWN round-off floor (member and Courant)
            x["pass_1e-11"] = bool(x.get("rel_diff") is not None and x["rel_diff"] <= 1e-11)
            x["floor"] = None
            if x.get("rel_diff") is not None and (x["rel_diff"] > 1e-11 or x["arm"] == "H0"):   # locked rows: always
                tag = "" if x["variant"] == "a" else "_" + x["variant"]
                dp = os.path.join(out, "runs", "%s%s_K2_C%g_off_probe1e-15" % (x["arm"], tag, x["courant"]))
                if not os.path.isfile(os.path.join(dp, "end.json")):
                    _sub(["run", "--arm", x["arm"], "--case", "K2", "--courant", "%g" % x["courant"], "--out", dp, "--root",
                          out, "--variant", x["variant"]], {"S8_BLOCKS": "off", "S8_ROUNDOFF_PROBE": "1e-15"})
                cp_ = _cmp_dirs(x["a"], dp)
                x["floor"] = cp_.get("rel_diff")
                x["probe_same_passes"] = cp_.get("same_passes")     # does the off path's own 1e-15 probe keep its passes?
            x["bar"] = max(1e-11, 2.0 * (x["floor"] or 0.0))
        t3 = {}
        for arm in [x for x in ("H1", "H3", "H4", "H6") if not sub or "T3@" + x in sub]:
            d = os.path.join(out, "T3_pre_" + arm)
            _sub(["t3", "--arm", arm, "--out", d, "--root", out], {"S8_BLOCKS": "pre"})
            t3[arm] = (rjson(os.path.join(d, "T3.json"), {}) or {}).get("max_fd")
        for x in rows:
            ep = x["eps_T"]
            if x["arm"] == "H0":                 # SPEC_9 1 (locked path): pre must reproduce off, including a failed off
                x["ok"] = bool(x["status"][0] == x["status"][1] and x.get("same_passes") is True
                               and x.get("rel_diff") is not None and x["rel_diff"] <= x["bar"]
                               and (ep[0] is None) == (ep[1] is None)
                               and (ep[0] is None or abs(ep[0] - ep[1]) <= 0.05 * ep[0] + x["bar"]))
                x["rule"] = "same status as off, same passes (and step kind / stop / fallback) at every step, final state " \
                            "within max(1e-11, 2 x the locked off path's own 1e-15-probe floor), eps_T to 2 digits"
                continue
            x["ok"] = bool(x["status"] == ["ok", "ok"] and x.get("same_passes", True) and x.get("rel_diff") is not None
                           and x["rel_diff"] <= x["bar"] and ep[0] and ep[1] and abs(ep[0] - ep[1]) <= 0.05 * ep[0] + x["bar"])
        gen = [x for x in rows if x["arm"] != "H0"]
        h0 = [x for x in rows if x["arm"] == "H0"]
        t3ok = all(v is not None and v <= TOL for v in t3.values())
        res.update(rows=rows, T3_pre=t3, subset=sorted(sub) if sub else None,
                   ok=bool(not sub and all(x["ok"] for x in gen) and t3ok),
                   ok_on_subset=bool(all(x["ok"] for x in gen) and t3ok),
                   # SPEC_9 1: the locked HERM(3,1) pre form has its OWN verdict (it never blocks the other schemes);
                   # floor = the locked path's own round-off floor (initial state x (1 + 1e-15)), same row
                   ok_h31_rl=bool(not sub and len(h0) == 4 and all(x["ok"] for x in h0)),
                   ok_h31_rl_on_subset=bool(h0 and all(x["ok"] for x in h0)),
                   rule="pass: same passes at every step, final states within max(1e-11, 2 x the off path's own round-off "
                        "floor of the SAME member and Courant (start levels x (1 + 1e-15)), measured for every row above "
                        "1e-11), eps_T to 2 digits; T3 with pre <= 3e-10.  pass_1e-11 = the literal bar (recorded)")
    else:
        print("s8_cheap grid-test: test %s is not this entry's" % a.test, flush=True)
        return 2
    wjson(os.path.join(out, "test.json"), res)
    print("grid-test %s: %s" % (a.test, "PASS" if res.get("ok") else "FAIL"), flush=True)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["tasks"]:
        print("\n".join(tasks()))
        return 0
    if argv[:1] == ["k2dt"]:                       # helper of cmd_case (child process): K2's s0, dx, dt_max, mu
        import pa_ctx_s8 as X8
        import s8_stage2 as S2
        cx2, i2 = make_case("K2")
        s0, dx = float(X8.smax0(cx2)), float(X8.dx_min(cx2))
        print(json.dumps(dict(s0=s0, dx=dx, dt_max=S2.C_MAX * dx / s0, mu=float(i2["mu"]))), flush=True)
        return 0
    if argv[:1] == ["t2"]:
        r = CF.t2_all()
        out = argv[argv.index("--out") + 1] if "--out" in argv else None
        if out:
            wjson(os.path.join(out, "T2.json"), r)
        print("T2", "PASS" if r["ok"] else "FAIL", flush=True)
        return 0 if r["ok"] else 1
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "ladder", "case", "ref", "price", "price-audit", "collect", "t3", "t5",
                                    "grid-ladder", "grid-test"))
    ap.add_argument("--arm", default="H0", choices=tuple(ARMS))
    ap.add_argument("--case", default="K2", choices=tuple(CASES))
    ap.add_argument("--courant", type=float, default=0.32)
    ap.add_argument("--out", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--variant", default="a", choices=("a", "b", "r2"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--scheme", default=None)
    ap.add_argument("--lin", default="Lref")
    ap.add_argument("--rules", default="none")
    ap.add_argument("--tol", type=float, default=0.0)
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--rungs", default="B12", choices=("B12", "C18"))
    ap.add_argument("--test", default=None)
    ap.add_argument("--gates", default="")
    ap.add_argument("--maxsteps", type=int, default=0)
    ap.add_argument("--N", type=int, default=0)
    ap.add_argument("--leg", default="h", choices=("h", "h2"))
    ap.add_argument("--csv", default=None)
    ap.add_argument("--a4", action="store_true")
    a = ap.parse_args(argv)
    return dict(run=cmd_run, ladder=cmd_ladder, case=cmd_case, ref=cmd_ref, price=cmd_price, collect=cmd_collect,
                t3=cmd_t3, t5=cmd_t5, **{"grid-ladder": cmd_grid_ladder, "grid-test": cmd_grid_test,
                                    "price-audit": cmd_price_audit})[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
