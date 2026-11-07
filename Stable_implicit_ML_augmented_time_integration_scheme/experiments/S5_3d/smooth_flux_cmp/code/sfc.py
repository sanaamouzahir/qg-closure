"""sfc.py -- the fourth-order comparator job on the SMOOTH convective flux (decisions ../LOG.md; the job of spec
experiments/S5_3d/spec/FOURTH_ORDER_COMPARATORS_spec.md v2 + its corrections, rerun with every method and every
reference on the smooth flux, coordinator order 5 Nov after the order-loss lane: the production HLLC flux switches branch
at velocity sign changes and caps every high-order time scheme at order ~2; the smooth flux restores ~5 / ~4).

The smooth flux (Q15 rule; order-loss job 3 = 28030008, arm lfsoft: ol3.py install_flux 'lfsoft', commit 7339dcee):
the case's single-phase Riemann solve is replaced by Rusanov with a SMOOTH local wave speed,
    F = (F_L + F_R) / 2 - alpha (U_R - U_L) / 2,
    alpha = 0.5 (sqrt(u_L^2 + d^2) + c_L + sqrt(u_R^2 + d^2) + c_R)   (u = face-normal velocity, c = sound speed),
d FROZEN per case (a number), so f is C-infinity in u wherever rho, p > 0 (no abs, no max: the kinks of the production
HLLC / Einfeldt speeds and of the live Rusanov max(|u|+c) are gone).  The upwind-5 reconstruction and the JAX-Fluids
positivity limiters are unchanged (ol3: with the limiters off f is non-finite at the first heater state).  d is chosen
ONCE per case at the reference stage and written into the reference record; every process of every method installs
exactly that number and proves it by an f / J v fingerprint against the record (rel diff <= FP_TOL), every row carries
the tag.  (Until 5 Nov late this job used the frozen-alpha0 Lax-Friedrichs flux; ol3 gave the smooth local speed
formula order 5.03 / 5.05 and member 3.99 / 4.24 on KH / TGV at the clean pair, so Q15 adopts it.)

  d        = SOFT_D x mean over cells of c_sound at the case's stored u0 (c 0): the rule of ol3 (0.1 x mean c).
  alpha0   = RECORD ONLY (not used by the flux): max over the STORED production-flux reference trajectory of the window
             (sampled states, c 0 .. T) of max over cells of (max_d |v_d| + c_sound); the live max wave speed of the
             smooth reference is recorded at every grid point as a ratio to it.
  start    = the case's stored u0 (c = 0), then WARM_H = 48 h_RK3 of RK3 at h_RK3/4 under the smooth flux (the
             switch-on transient: f changes by 17-31 % when the flux is switched; ol2's lead of 48 h): the end state is
             the new u0 of EVERY method and of the reference (c = 0 of the window), t0 shifted by 48 h_RK3 (f is
             autonomous).  The window length and the ladders are unchanged.
  reference = RK3 (integrators/baseline/rk3.make_rk3, the reference step of every earlier job) at h_RK3/4 from the new
             u0 over the window, saved every GRID_EVERY h_RK3 and at T; the self-convergence check of the order job
             (ol.py: the same RK3 at a finer step, |difference| / (2^3 - 1)): RK3 at h/8 AND at h/2 from the same u0,
             |h4 - h8| and |h2 - h4| at every grid point (rel l2 and scheme norm), observed order
             p = log2(|h2 - h4| / |h4 - h8|) at T, Richardson error of the h/4 reference = (8/7) |h4 - h8|.

Thin driver: the run machinery is foc.py / lowq.py / hfa.py UNCHANGED (sha-gated).  This file wraps in-process:
  nnj.case_of  + the smooth flux (d from the record), u0 / t0 = the warmed start (sha-checked), the fingerprint
  hfa.wire_case  hfa's own (the in-job reference record), the window of the case, the record = the one the case used
  hfa.one_run  + row['smooth_flux'] (d, record sha, start sha, fingerprint diffs)
  case.err_ref = the in-job reference's own |h4 - h8| (never the stored production-flux h8 files)
Commands
    python -B sfc.py plan                                                                        (no jax)
    python -B sfc.py gate-prep --out OUT --gate-out SG --g10-out G --prev-out P   the stock-flux identity GATE's inputs
    <jax py> -B sfc.py ref   --out OUT --work W --case C [--stock-work WH]     d, alpha0, warm-up, reference
    <jax py> -B sfc.py arms|ark3 <hfa options> / cmp|retime <foc options>    every one on the smooth flux
Exit 0 ok; 1 an item failed; 2 refused."""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
_FOC = os.path.join(S5, "fourth_order_cmp", "code")
if _FOC not in sys.path:
    sys.path.insert(0, _FOC)
import foc as F  # noqa: E402  (lowq -> hfa -> a3c -> c3d -> s5_run before any jax; no jax here)

H, Q, G, B, C = F.H, F.Q, F.G, F.B, F.C
CAMP = H.CAMPAIGN
WARM_H = 48                        # warm-up under the smooth flux, h_RK3 (ol2.slurm OL_LEAD 48)
GRID_EVERY = 100                   # reference grid (h_RK3) + T
SUB_REF, SUB_FINE, SUB_COARSE = 4, 8, 2
P_LO, P_HI = 2.5, 3.5              # the observed RK3 order of the reference triple must lie here (else flagged)
FLOOR_REL = 1e-13                  # |h4 - h8| rel l2 below this: at round-off, the order is not measurable
FP_TOL = 1e-12                     # fingerprint: |f(u0)|, |J f| of this process vs the record (stock vs smooth ~0.1-0.3)
SOFT_D = 0.1                       # d = SOFT_D x mean sound speed at the stored u0 (ol3.py SOFT_D)
ALPHA_MAX_FILES = 64               # stored production-flux states sampled for the alpha0 record (always c 0 and T)
RULE_ALPHA = ("alpha0 (record only, not used by the flux) = max over the stored production-flux reference states of the "
              "window (c 0 .. T, sampled) of max over cells of (max_d |v_d| + c_sound)")
RULE_D = ("d = %g x mean over cells of the sound speed at the stored u0 (c 0); frozen: one number per case for every "
          "method and the reference" % SOFT_D)
RULE_FLUX = ("F = (F_L + F_R)/2 - alpha (U_R - U_L)/2, alpha = 0.5 (sqrt(u_L^2+d^2) + c_L + sqrt(u_R^2+d^2) + c_R) "
             "(Rusanov with a smooth local wave speed, d frozen; ol3 arm lfsoft)")
STATE = {"out": None, "rec": None, "warn": []}
_ORIG = {}


class Refused(Exception):
    pass


def say(msg):
    print("[sfc %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def warn(msg):
    """a pre-science check that used to refuse: RECORD ONLY (Sanaa, 7 Nov: 'remove these gates').  Printed, collected
    in STATE['warn'] (written into the reference record / the case tag), never raised"""
    say("WARN (record only, not a gate): %s" % msg)
    STATE["warn"].append(str(msg))


def sha_file(p):
    return H.sha256_file(p)


def start_dir(work, case):
    return os.path.join(work, "reference_start", case)


def start_path(work, case):
    return os.path.join(start_dir(work, case), "h4_%06d.npy" % 0)


def grid_of(window, every=GRID_EVERY):
    return sorted(set(list(range(every, window + 1, every)) + [int(window)]))


# ------------------------------------------------------------------------------------------------ numerics (pure)
def wave_speed_max(u, gamma, np):
    """max over cells of (max_d |v_d| + c_sound) of a conserved state (rho, rho u, rho v, rho w, E); ValueError when the
    pressure or the density is not positive (no admissible sound speed)"""
    a = np.asarray(u, dtype=np.float64)
    rho = a[0]
    vel = a[1:4] / rho
    p = (gamma - 1.0) * (a[4] - 0.5 * rho * np.sum(vel * vel, axis=0))
    if not (np.all(rho > 0) and np.all(p > 0)):
        raise ValueError("non-positive density or pressure")
    cs = np.sqrt(gamma * p / rho)
    return float(np.max(np.max(np.abs(vel), axis=0) + cs))


def mean_sound_speed(u, gamma, np):
    """mean over cells of the sound speed of a conserved state; ValueError when the pressure or the density is not
    positive"""
    a = np.asarray(u, dtype=np.float64)
    rho = a[0]
    vel = a[1:4] / rho
    p = (gamma - 1.0) * (a[4] - 0.5 * rho * np.sum(vel * vel, axis=0))
    if not (np.all(rho > 0) and np.all(p > 0)):
        raise ValueError("non-positive density or pressure")
    return float(np.mean(np.sqrt(gamma * p / rho)))


def _wave_or_none(u, gamma, np, alpha0):
    """the live wave speed / alpha0 (a record): None where the state has no admissible sound speed"""
    try:
        return wave_speed_max(np.asarray(u), gamma, np) / alpha0
    except ValueError:
        return None


def pick_samples(cs, T, nmax=ALPHA_MAX_FILES):
    """the stored c in [0, T] used for alpha0: every one when <= nmax, else the stored c nearest to nmax targets evenly
    spaced IN c over [0, T] (a dense base + a sparse extension is not oversampled at the start); always 0 and T"""
    xs = sorted(c for c in set(cs) if 0 <= c <= T)
    if 0 not in xs or T not in xs:
        raise Refused("the stored production-flux reference does not hold c 0 and T = %d" % T)
    if len(xs) <= nmax:
        return xs
    pick = {min(xs, key=lambda c: (abs(c - k * T / float(nmax - 1)), c)) for k in range(nmax)}
    return sorted(pick | {0, T})


def soft_flux(em, gamma, d, sqrt):
    """the smooth single-phase Riemann solve (JAX-Fluids signature, as ol3.py install_flux 'lfsoft'): Rusanov with
    alpha = 0.5 (sqrt(u_L^2 + d^2) + c_L + sqrt(u_R^2 + d^2) + c_R); primitives (rho, u, v, w, p); sqrt = jnp.sqrt"""
    g, dd = float(gamma), float(d)

    def lf(primitives_L, primitives_R, conservatives_L, conservatives_R, axis, **kw):
        FL = em.get_fluxes_xi(primitives_L, conservatives_L, axis)
        FR = em.get_fluxes_xi(primitives_R, conservatives_R, axis)
        uL, uR = primitives_L[1 + axis], primitives_R[1 + axis]
        aL = sqrt(g * primitives_L[4] / primitives_L[0])
        aR = sqrt(g * primitives_R[4] / primitives_R[0])
        alpha = 0.5 * (sqrt(uL * uL + dd * dd) + aL + sqrt(uR * uR + dd * dd) + aR)
        return 0.5 * (FL + FR) - 0.5 * alpha * (conservatives_R - conservatives_L), None, None
    lf.d, lf.gamma = dd, g
    return lf


def install_smooth_flux(case, jax, jnp, d, u_at, verify=True):
    """ol3.py install_flux('lfsoft') with d GIVEN: the instance's single-phase Riemann solve -> soft_flux(d); every
    jit cache cleared so f, its tangent and the nested tangent retrace through it.  verify (the ref stage): refused when
    the patch does not change f, J v (and the Hessian-vector product when the problem has one) at u_at, or the result is
    not finite.  verify False (every campaign process): the patch only -- the caller proves it by the f / J f fingerprint
    against the record (stock and smooth f differ by 17-31 %), which saves a stock compile per process"""
    rsol = case.cx.ops.RC.ss.convective_flux_solver.riemann_solver
    if getattr(rsol, "_sfc_d", None) is not None:
        raise Refused("smooth flux already installed (d %r)" % rsol._sfc_d)
    g = float(case.cx.gas[0])
    if not verify:
        rsol._solve_riemann_problem_xi_single_phase = soft_flux(rsol.equation_manager, g, d, jnp.sqrt)
        rsol._sfc_d = float(d)
        jax.clear_caches()
        return dict(riemann_solver_class=type(rsol).__name__, d=float(d), d_repr=repr(float(d)), gamma=g,
                    rule=RULE_FLUX, verified="by the fingerprint against the reference record")
    pr = case.prob
    f_b = pr._f(u_at)
    j_b = pr.jvp(u_at, f_b)
    hv = getattr(pr, "_hv", None)
    h_b = hv(u_at, 1e-3 * u_at, f_b) if hv is not None else None
    rsol._solve_riemann_problem_xi_single_phase = soft_flux(rsol.equation_manager, g, d, jnp.sqrt)
    rsol._sfc_d = float(d)
    jax.clear_caches()
    f_a = pr._f(u_at)
    j_a = pr.jvp(u_at, f_b)
    nrm = lambda x: float(jnp.linalg.norm(x))                                  # noqa: E731
    df = nrm(f_a - f_b) / nrm(f_b)
    dj = nrm(j_a - j_b) / nrm(j_b)
    dh = (nrm(hv(u_at, 1e-3 * u_at, f_b) - h_b) / max(nrm(h_b), 1e-300)) if hv is not None else None
    ok = bool(jnp.all(jnp.isfinite(f_a)))
    info = dict(riemann_solver_class=type(rsol).__name__, d=float(d), d_repr=repr(float(d)), gamma=g,
                rel_change_of_f=df, rel_change_of_jv=dj, rel_change_of_hvp=dh, finite=ok, rule=RULE_FLUX,
                source="experiments/S5_3d/order_loss/code/ol3.py install_flux 'lfsoft' (commit 7339dcee), d given")
    if not ok or not df > 1e-10 or not dj > 1e-10 or (dh is not None and not dh > 1e-10):
        raise Refused("smooth flux patch not active (rel change of f %.3g, J v %.3g, hvp %s, finite %s)" % (
            df, dj, dh, ok))
    return info


def fingerprint(pr, u):
    """|f(u)| and |J(u) f(u)| in the problem's norm (record + the per-process proof of the same f)"""
    fu = pr._f(u)
    return dict(f_norm=float(pr.norm(fu)), jf_norm=float(pr.norm(pr.jvp(u, fu))))


def fp_diff(a, b):
    return max(abs(a[k] - b[k]) / abs(b[k]) for k in ("f_norm", "jf_norm"))


def build_reference(step, u0, h, window, grid, save, load, norms, finite, wave=None, sub_ref=SUB_REF,
                    sub_fine=SUB_FINE, sub_coarse=SUB_COARSE, block=None):
    """the reference (RK3 at h/sub_ref from u0 over the window; the state saved at every grid point) and its
    self-convergence triple (the same RK3 at h/sub_fine and h/sub_coarse from u0, compared at every grid point with the
    saved h/sub_ref state).  norms(u_ref, u_other) -> dict(rel_l2, scheme_norm).  Returns the record part."""
    if not (sub_ref * sub_ref == sub_fine * sub_coarse and sub_fine == 2 * sub_ref):
        raise Refused("the reference triple must be h/k, h/2k, h/4k... (got %s, %s, %s)" % (sub_coarse, sub_ref, sub_fine))
    G_ = set(int(c) for c in grid)
    out = dict(sub_ref=sub_ref, sub_fine=sub_fine, sub_coarse=sub_coarse, live_wave_over_alpha0={})
    t1 = time.perf_counter()
    u = u0
    for c in range(1, int(window) + 1):
        for _ in range(sub_ref):
            u = step(u, h / sub_ref)
        if c in G_:
            if not finite(u):
                raise Refused("the h/%d reference is non-finite at c %d" % (sub_ref, c))
            save(c, u)
            if wave is not None:
                out["live_wave_over_alpha0"][str(c)] = wave(u)
    if block:
        block(u)
    out["wall_ref_s"] = time.perf_counter() - t1
    for key, sub in (("fine", sub_fine), ("coarse", sub_coarse)):
        t1 = time.perf_counter()
        u = u0
        d = {}
        for c in range(1, int(window) + 1):
            for _ in range(sub):
                u = step(u, h / sub)
            if c in G_:
                d[str(c)] = norms(load(c), u)
        if block:
            block(u)
        out["diff_%s" % key] = d
        out["wall_%s_s" % key] = time.perf_counter() - t1
    ratio = float(sub_fine) / sub_ref                                           # 2: h/4 vs h/8
    out["order"] = {}
    for c in sorted(G_):
        e_f, e_c = out["diff_fine"][str(c)], out["diff_coarse"][str(c)]
        out["order"][str(c)] = {k: (math.log(e_c[k] / e_f[k]) / math.log(ratio)
                                    if (e_f[k] and e_c[k] and e_f[k] > 0 and e_c[k] > 0) else None)
                                for k in ("rel_l2", "scheme_norm")}
    T = str(int(window))
    eT, pT = out["diff_fine"][T], out["order"][T]
    floor = eT["rel_l2"] is not None and eT["rel_l2"] < FLOOR_REL
    good = all(p is not None and P_LO <= p <= P_HI for p in pT.values())
    out["self_convergence"] = dict(
        verdict="PASS" if good else ("PASS (round-off floor)" if floor else "FLAG"),
        order_at_T=pT, h4_vs_h8_at_T=eT, h2_vs_h4_at_T=out["diff_coarse"][T],
        richardson_err_h4_at_T={k: (8.0 / 7.0) * eT[k] for k in eT if eT[k] is not None},
        ol_rule_err_h8_at_T={k: eT[k] / 7.0 for k in eT if eT[k] is not None},
        rule="RK3 at h/%d, h/%d, h/%d from the same u0; p = log2(|h2 - h4| / |h4 - h8|) at T must lie in [%g, %g] "
             "(both norms) or |h4 - h8| < %g rel l2 (round-off: not measurable); otherwise FLAG (recorded, the case "
             "goes on, the report lists it).  Error of the h/4 reference ~ (8/7)|h4 - h8| (Richardson, order 3); the "
             "order job's self error |fine - finer| / 7 beside it" % (sub_coarse, sub_ref, sub_fine, P_LO, P_HI,
                                                                          FLOOR_REL))
    lw = [v for v in out["live_wave_over_alpha0"].values() if v is not None]
    out["live_wave_over_alpha0_max"] = max(lw) if lw else None
    return out


# ------------------------------------------------------------------------------------------------ stock samples (alpha0)
def stock_dirs(case, name, stock_work):
    """the production-flux reference folders the E31 runner resolves for the case (asserted), + the extension of the
    KH / TGV window-2000 reference (job 27818706, read only)"""
    p0 = case.R31.ref_path(name, 0)
    if p0 is None:
        raise Refused("%s: no stored reference file at c 0" % name)
    d = os.path.dirname(p0)
    want = H.BASE_DIRS.get(name) or os.path.join(Q.REF_BASE, name)
    if os.path.realpath(d) != os.path.realpath(want):
        raise Refused("%s: the E31 registry resolves c 0 to %s, not %s (STOP)" % (name, d, want))
    out = [d]
    if name in F.HIGHQ:
        if not stock_work:
            raise Refused("%s: --stock-work (the extended production-flux reference) is required" % name)
        out.append(H.ref_dir(stock_work, name))
    return out


def stock_samples(dirs, T):
    have = {}
    for d in dirs:
        for f in sorted(os.listdir(d)):
            m = H.H4_RE.match(f)
            if m and int(m.group(1)) not in have:
                have[int(m.group(1))] = os.path.join(d, f)
    return [(c, have[c]) for c in pick_samples(list(have), T)]


# ------------------------------------------------------------------------------------------------ the ref stage
def ref(a):
    import nnj as NJ                                    # FIRST (s5_run asserts jax is not imported yet)
    import numpy as np
    import jax
    import jax.numpy as jnp
    import ft3d as FT
    from integrators.baseline import rk3 as RK
    name = a.case
    if name not in F.ALL:
        raise Refused("case %s is not in the scope %s" % (name, list(F.ALL)))
    final = H.ref_json(a.out, name)
    if os.path.exists(final) and C.load(final).get("complete"):
        if C.load(final).get("code_commit") != H.code_commit():
            warn("ref %s: the stored record is of commit %s, this tree is %s (reused)" % (
                name, C.load(final).get("code_commit"), H.code_commit()))
        say("ref %s: done" % name)
        return 0
    win = F.win_of(name)
    case = NJ.case_of(name, win)                       # NOT patched here: the stock case, its stored u0
    H.A.need64(case.u0, "%s u0" % name)
    prov = H.provenance(a, "sfc_ref__%s" % name, case)
    g = float(case.cx.gas[0])
    t0_stock, h = float(case.t0), float(case.h)
    if name in Q.CASES and abs(h - Q.CASES[name]["h_rk3"]) > 1e-15 * Q.CASES[name]["h_rk3"]:
        warn("%s: h_RK3 %r differs from job 27564772's %r" % (name, h, Q.CASES[name]["h_rk3"]))
    # 1. d at the stored u0 (the flux parameter); alpha0 from the stored production-flux trajectory (record only)
    d = SOFT_D * mean_sound_speed(np.asarray(case.u0), g, np)
    a_u0 = wave_speed_max(np.asarray(case.u0), g, np)
    samples = []
    try:                                                # alpha0 is a RECORD (not used by the flux)
        dirs = stock_dirs(case, name, a.stock_work)
        smp = stock_samples(dirs, win)
        u_c0 = np.load(smp[0][1])
        if smp[0][0] != 0 or not np.array_equal(u_c0, np.asarray(case.u0)):
            warn("%s: the stored c 0 file is not the case's u0 (alignment)" % name)
        for c, p in smp:
            samples.append(dict(c=c, path=p, sha256=sha_file(p), a=wave_speed_max(np.load(p), g, np)))
    except (Refused, OSError, ValueError) as ex:
        warn("%s: alpha0 samples unavailable (%s): alpha0 record = the wave speed at u0" % (name, ex))
    alpha0 = max([s["a"] for s in samples] or [a_u0])
    say("ref %s: d %r; alpha0 (record) %.10g from %d stored production-flux states (c 0 .. %d; at c 0: %.6g)" % (
        name, d, alpha0, len(samples), win, a_u0))
    # 2. the f wall stock vs smooth (record only: the locked prices are the production f's)
    pr = case.prob

    def fwall(n=30):
        y = pr._f(case.u0)
        jax.block_until_ready(y)
        t1 = time.perf_counter()
        for _ in range(n):
            y = pr._f(case.u0)
        jax.block_until_ready(y)
        return (time.perf_counter() - t1) / n
    w_stock = fwall()
    inst = install_smooth_flux(case, jax, jnp, d, case.u0)
    w_smooth = fwall()
    say("ref %s: smooth flux installed: %s" % (name, inst))
    # 3. warm-up: RK3 h/4 from the stored u0, WARM_H h_RK3
    step = RK.make_rk3(pr._f, jit=jax.jit)
    u = case.u0
    for _ in range(SUB_REF * WARM_H):
        u = step(u, h / SUB_REF)
    if not bool(jnp.all(jnp.isfinite(u))):
        raise Refused("%s: the warm-up is non-finite" % name)
    sp = start_path(a.work, name)
    H._save_npy(sp, u)
    u0 = jnp.asarray(np.load(sp))
    assert bool(np.array_equal(np.asarray(u0), np.asarray(u)))
    fp = fingerprint(pr, u0)
    Norm = case.R31.Z.S6.Norm

    def norms(u4, uo):
        return dict(rel_l2=FT.rel_l2(u4, uo), scheme_norm=float(Norm(uo)(u4 - uo)))
    ext = H.ref_dir(a.work, name)

    def save(c, uu):
        H._save_npy(os.path.join(ext, "h4_%06d.npy" % c), uu)

    def load(c):
        return jnp.asarray(np.load(os.path.join(ext, "h4_%06d.npy" % c)))
    grid = grid_of(win)
    br = build_reference(step, u0, h, win, grid, save, load, norms, lambda x: bool(jnp.all(jnp.isfinite(x))),
                         wave=lambda x: _wave_or_none(x, g, np, alpha0), block=jax.block_until_ready)
    own = {str(c): dict(br["diff_fine"][str(c)], part="extension") for c in grid}
    files_w = {str(c): dict(path=os.path.join(ext, "h4_%06d.npy" % c), sha256=sha_file(os.path.join(
        ext, "h4_%06d.npy" % c))) for c in grid}
    rec = dict(case=name, words=F.ALL[name]["words"], base_dir=start_dir(a.work, name), c_base=0, window=win, grid=grid,
               h_rk3=h, t0=t0_stock + WARM_H * h, T=t0_stock + (WARM_H + win) * h,
               rule="SMOOTH FLUX reference built in this job: RK3 (integrators/baseline/rk3.make_rk3) at h_RK3/4 from the "
                    "warmed start (c 0 = the stored u0 + %d h_RK3 of the same RK3 under the smooth flux) over the window; "
                    "saved every %d h_RK3 + T; self-convergence by RK3 at h/8 and h/2 from the same start" % (
                        WARM_H, GRID_EVERY),
               files_read_sha256={"0": dict(path=sp, sha256=sha_file(sp))}, files_written_sha256=files_w,
               own_error_h4_vs_h8=own, own_error_at_T=own[str(win)], own_error_at_c_base=None,
               h8_rule="RK3 at h_RK3/8 from the warmed start over the window", wall_h4_s=br["wall_ref_s"],
               wall_h8_s=br["wall_fine_s"], wall_h2_s=br["wall_coarse_s"],
               self_convergence=br["self_convergence"], order_h2_h4_h8=br["order"], diff_h2_vs_h4=br["diff_coarse"],
               smooth_flux=dict(d=d, d_repr=repr(d), d_rule=RULE_D, alpha0=alpha0, alpha0_repr=repr(alpha0),
                                alpha_rule=RULE_ALPHA, flux_rule=RULE_FLUX,
                                samples=samples, wave_at_stored_u0=a_u0, install=inst, gamma=g,
                                live_wave_over_alpha0=br["live_wave_over_alpha0"],
                                live_wave_over_alpha0_max=br["live_wave_over_alpha0_max"],
                                wave_over_alpha0_at_start=wave_speed_max(np.asarray(u0), g, np) / alpha0,
                                f_wall_s=dict(stock=w_stock, smooth=w_smooth, ratio_smooth_over_stock=w_smooth / w_stock,
                                              note="30 jitted f calls at the stored u0, shared GPU: record only; the "
                                                   "costs use the locked L40S unit prices (the production f)"),
                                fingerprint_at_start=fp),
               start=dict(stock_t0=t0_stock, stock_t0_repr=repr(t0_stock), warm_h_rk3=WARM_H, warm_rule="RK3 at "
                          "h_RK3/4 under the smooth flux from the stored u0 (c 0 of the stored reference)",
                          t0=t0_stock + WARM_H * h, path=sp, sha256=sha_file(sp)),
               refs_json=prov.get("refs_json"), utc=C.utc(), code_commit=H.code_commit(),
               job=os.environ.get("SLURM_JOB_ID"), device=C.device(), complete=True,
               warnings_record_only=list(STATE["warn"]))
    H.wjson(final, rec)
    say("ref %s: complete; own |h4 - h8| at T %s; observed order at T %s (%s); live wave / alpha0 max %s" % (
        name, own[str(win)], br["self_convergence"]["order_at_T"], br["self_convergence"]["verdict"],
        br["live_wave_over_alpha0_max"]))
    return 0


# ------------------------------------------------------------------------------------------------ wrappers
def load_record(name):
    out = STATE["out"]
    if not out:
        raise Refused("sfc: OUT unknown (every sfc command takes --out)")
    p = H.ref_json(out, name)
    if not os.path.exists(p):
        raise Refused("%s: no smooth-flux reference record %s (run the ref stage first)" % (name, p))
    r = C.load(p)
    if not (r.get("complete") and r.get("smooth_flux") and r.get("start")):
        raise Refused("%s: %s is not a complete smooth-flux reference record" % (name, p))
    if r.get("code_commit") != H.code_commit():
        warn("%s: the reference record is of commit %s, this tree is %s" % (name, r.get("code_commit"),
                                                                            H.code_commit()))
    return r, sha_file(p)


def apply_smooth(case, jax, jnp, np):
    """the smooth flux with the record's d, the warmed start as u0 / t0, the fingerprint proof"""
    rec, rsha = load_record(case.name)
    st, sf = rec["start"], rec["smooth_flux"]
    if repr(float(case.t0)) != st["stock_t0_repr"] or float(case.h) != float(rec["h_rk3"]):
        warn("%s: the stock t0 / h_RK3 (%r, %r) are not the record's (%s, %r)" % (
            case.name, case.t0, case.h, st["stock_t0_repr"], rec["h_rk3"]))
    if sha_file(st["path"]) != st["sha256"]:
        warn("%s: the start file %s changed since the ref stage" % (case.name, st["path"]))
    u0 = jnp.asarray(np.load(st["path"]))
    if sf.get("d_repr") is None or sf.get("d") is None:
        raise Refused("%s: the reference record carries no flux parameter d (a frozen-alpha0 record?)" % case.name)
    d = float(sf["d"])
    if repr(d) != sf["d_repr"]:
        warn("%s: d does not round-trip (%r vs %s)" % (case.name, d, sf["d_repr"]))
    inst = install_smooth_flux(case, jax, jnp, d, u0, verify=False)
    fp = fingerprint(case.prob, u0)
    dd = fp_diff(fp, sf["fingerprint_at_start"])
    fp_label = "PASS" if dd <= FP_TOL else "WARN"
    if not dd <= FP_TOL:
        warn("%s: f / J f at the start differ from the record by %.3g (> %g)" % (case.name, dd, FP_TOL))
    case.u0, case.t0 = u0, float(rec["t0"])
    case.info = dict(getattr(case, "info", {}) or {}, t0=case.t0, smooth_flux=True)
    own = rec.get("own_error_h4_vs_h8") or {}

    def err_ref(c):
        e = own.get(str(int(round(c)))) if abs(c - round(c)) < 1e-9 else None
        return dict(e_h4_vs_h8=e["scheme_norm"], e_h4_vs_h8_rel_l2=e["rel_l2"],
                    source="the in-job smooth-flux reference (RK3 h/4 vs h/8)") if e else dict(
            note="no in-job reference grid point at c %s" % c)
    case.err_ref = err_ref
    case.sfc = dict(d=d, d_repr=sf["d_repr"], alpha0=sf.get("alpha0"), alpha0_repr=sf.get("alpha0_repr"),
                    record_sha256=rsha, start_sha256=st["sha256"], fingerprint_rel_diff=dd, install=inst,
                    fingerprint_label=fp_label, warnings_record_only=list(STATE["warn"]),
                    warm_h_rk3=st["warm_h_rk3"], t0=case.t0, stock_t0=st["stock_t0"], flux_rule=RULE_FLUX)
    say("%s: smooth flux d %s, warmed start (t0 %s), fingerprint diff %.2g" % (case.name, sf["d_repr"], case.t0, dd))
    return case


def case_of_x(name, cend=None):
    import nnj as NJ
    fresh = name not in NJ._CASE
    case = _ORIG["case_of"](name, cend)
    if fresh:
        import numpy as np
        import jax
        import jax.numpy as jnp
        apply_smooth(case, jax, jnp, np)
    if getattr(case, "sfc", None) is None:
        raise Refused("%s: the case of this process is not on the smooth flux" % name)
    return case


def wire_case_x(a, name):
    if name not in F.ALL:
        raise H.Refused("case %s is not in the scope %s" % (name, list(F.ALL)))
    w = F.win_of(name)
    if int(a.window or H.WINDOW) != w:
        warn("%s: window %s, the case's is %d" % (name, a.window, w))
    case, rf, rrec, rel = Q._ORIG["wire_case"](a, name)          # hfa's own (the in-job record under a.out)
    if not rrec.get("smooth_flux") or getattr(case, "sfc", None) is None:
        raise H.Refused("%s: not a smooth-flux reference record / case" % name)
    if rrec["_record_sha256"] != case.sfc["record_sha256"]:
        warn("%s: the run's reference record differs from the one the case was built from" % name)
    rrec["_reference_key"] = dict(case=name, source="the in-job SMOOTH-FLUX reference (sfc.py ref), not an E31 key",
                                  record_sha256=rrec["_record_sha256"], base_dir=rrec["base_dir"], c_base=0,
                                  d=rrec["smooth_flux"]["d_repr"])
    return case, rf, rrec, rel


def one_run_sf(case, sname, M, N, mon, rel, extra):
    row, kind = _ORIG["one_run"](case, sname, M, N, mon, rel, extra)
    s = dict(getattr(case, "sfc", None) or {})
    row["smooth_flux"] = dict(installed=bool(s), **{k: s.get(k) for k in (
        "d", "d_repr", "alpha0_repr", "record_sha256", "start_sha256", "fingerprint_rel_diff", "warm_h_rk3", "t0",
        "stock_t0", "flux_rule")})
    return row, kind


def patch(out):
    """foc's wrappers (lowq's heat CFL, the last fields, the case dispatcher), then the smooth-flux ones on top"""
    import nnj as NJ
    STATE["out"] = out
    if _ORIG:
        return
    F.patch()
    _ORIG.update(case_of=NJ.case_of, one_run=H.one_run)
    NJ.case_of = case_of_x
    H.wire_case = wire_case_x
    H.one_run = one_run_sf


# ------------------------------------------------------------------------------------------------ the stock gate inputs
def gate_prep(a):
    """the inputs of the stock-flux identity GATE (foc.py identity, unchanged, a SEPARATE out SG): the low-q reference
    record of the stored E31 files (H1_64) and job 27911326's KH / TGV reference records (byte copies, = job
    27818706's).  No jax."""
    if not (a.gate_out and a.g10_out and a.prev_out):
        raise Refused("gate-prep needs --gate-out --g10-out --prev-out")
    if os.path.realpath(a.gate_out) == os.path.realpath(a.out):
        raise Refused("--gate-out must differ from --out (the gate runs the production flux)")
    rc = F.main(["ref", "--out", a.gate_out, "--case", Q.ID_CASE])
    if rc:
        return rc
    for c in F.HIGHQ:
        s = H.ref_json(a.g10_out, c)
        sp = H.ref_json(a.prev_out, c)
        if not (os.path.isfile(s) and os.path.isfile(sp) and B.sha(s) == B.sha(sp)):
            raise Refused("%s: job 27911326's reference record is missing or differs from job 27818706's" % c)
        B._copy(s, H.ref_json(a.gate_out, c))
    say("gate-prep: stock reference records in %s" % a.gate_out)
    return 0


def collect_identity(gate_out, out):
    """byte copies of the gate's verdict records into OUT (the report reads them there); never overwritten"""
    n = 0
    src = os.path.join(F.jroot(gate_out), "identity")
    for f in sorted(os.listdir(src)) if os.path.isdir(src) else []:
        if f.endswith(".json"):
            B._copy(os.path.join(src, f), os.path.join(F.jroot(out), "identity", f))
            n += 1
    return n


def plan():
    for c, part, N, dt, m in F.plan():
        print("%s %s (%s) N %d dt/h_RK3 %.4g window %d (+ warm-up %d h_RK3 under the smooth flux)" % (
            part, c, F.ALL[c]["words"], N, m, F.win_of(c), WARM_H))
    bad = Q.check_plan()
    for b_ in bad:
        print("PLAN MISMATCH: " + b_)
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------ CLI
def _out_of(argv):
    for i, x in enumerate(argv):
        if x == "--out" and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith("--out="):
            return x.split("=", 1)[1]
    return None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else None
    try:
        if cmd in ("arms", "ark3", "cmp", "retime"):
            out = _out_of(argv)
            if not out:
                raise Refused("--out is required")
            import nnj  # noqa: F401  FIRST (no jax before it)
            patch(out)
            return F.main(argv)
        ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
        ap.add_argument("cmd", choices=("plan", "ref", "gate-prep", "collect-identity"))
        ap.add_argument("--out", default=None)
        ap.add_argument("--work", default=None)
        ap.add_argument("--case", default=None)
        ap.add_argument("--stock-work", default=None)
        ap.add_argument("--gate-out", default=None)
        ap.add_argument("--g10-out", default=None)
        ap.add_argument("--prev-out", default=None)
        a = ap.parse_args(argv)
        if a.cmd == "plan":
            return plan()
        if not a.out:
            raise Refused("--out is required")
        if a.cmd == "gate-prep":
            return gate_prep(a)
        if a.cmd == "collect-identity":
            say("collect-identity: %d verdict record(s)" % collect_identity(a.gate_out, a.out))
            return 0
        if not (a.work and a.case):
            raise Refused("ref needs --work and --case")
        a.window, a.toy_base = None, None
        return ref(a)
    except (Refused, F.Refused, H.Refused, Q.Refused, G.Refused, B.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
