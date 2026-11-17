"""cs_case.py -- the conduction-strength (kappa0) sweep cases (16 Nov; coord/cs_build_spec.md, Sanaa's rulings).
Fixed-kappa0 twins of the lean job's TGC builder (lean_two_jobs/code/ljc.py, imported, never edited): ONLY the
conductivity coefficient kappa0 of the parent setup file changes (no kappa0 calibration).
  TGV  parent TGVL_64 (P3 TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6, N64_t4.5, case_TGV_k2_64.json), t0 1.2,
       T_phys = 2000 x 4.0801502738578e-4 (TGVL's window); kappa0 0.1 0.2 0.252 0.317 0.4 0.8
  KH   parent KHr_64 (P3 KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6, N64_t2.0, case_KH_k2_64.json),
       t0 1.6003562338377446, T_phys = 2000 x 3.834593551573516e-4 (KHr's window); kappa0 0.0101 0.0336 0.0502 0.0750
       0.112 0.373
Developed start (ljc's TGC procedure, the KH twin with its own t0): RK3 (rk3.make_rk3) on the PRODUCTION f from u(0) to
t0 at the constant step t0 / ceil(t0 / h_RK3(kappa0, u(0))), finiteness guard every 100 steps, resumable checkpoints;
h_RK3 = 0.9 x 2.51 / |lambda_max(J)| (40 power iterations, seed 7001) at the spun-up state, pinned bit for bit;
window W = round(T_phys / h_RK3) (ljc.window_rule with the 4 W > 4e6 cap); rungs / heat numbers / stiffness = ljc's.
Labels: <flow>k<kappa0 with p for the point>_64 (trailing _64 read by cost3d.grid_of).  extend() adds them to ljc's
LABELS / SRC / T_PHYS in memory, so ljc.wire / build_case / prices accept them.
Commands
    <jax py> -B cs_case.py setup  --case L --root R            the case build (spin-up, h, window, record, start)
    <jax py> -B cs_case.py hprobe --flow TGV|KH --root R --dev U.npy [--kappas k ...]   the h_RK3 probe (no spin-up):
             h at u(0) and at the PARENT's developed state with only kappa0 swapped, stiffness split, step timings,
             cost estimates (spin-up / reference / window) -> R/probe/<label>.json
    python -B cs_case.py labels                                 (no jax)
Exit 0 ok; 1 failed; 2 refused."""
import argparse
import atexit
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "lean_two_jobs", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import ljc  # noqa: E402  (pure python at import)

KH_SETUP = ("P3_physics_variety", "cases", "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6", "runs", "N64_t2.0", "setup")
FLOWS = {
    "TGV": dict(rel=ljc.TGV_SETUP, case="case_TGV_k2_64.json", t0=1.2, win=2000, h_parent=4.0801502738578e-04,
                kappa_parent=0.05, parent="TGVL_64", kappas=(0.1, 0.2, 0.252, 0.317, 0.4, 0.8),
                words="Taylor-Green (TGVL, kappa0 %r T^3)"),
    "KH": dict(rel=KH_SETUP, case="case_KH_k2_64.json", t0=1.6003562338377446, win=2000,
               h_parent=3.834593551573516e-4, kappa_parent=0.003, parent="KHr_64",
               kappas=(0.0101, 0.0336, 0.0502, 0.0750, 0.112, 0.373), words="Kelvin-Helmholtz (KHr, kappa0 %r T^3)"),
}
FAMILY = "taylor_green"            # the E31 / ctx16 family of both parents (e31_run KHr_64: 'taylor_green')
REF_SUBSTEPS = 4 + 8 + 2           # sfc ref: RK3 at h/4 (the reference), h/8 and h/2 (its self-convergence triple)
WARM_STEPS = 48 * 4                # sfc ref warm-up: 48 h_RK3 at h/4
# ADAPTIVE spin-up (Sanaa 16 Nov, cost cut (b); a DEVIATION from ljc's fixed step h_RK3(u(0))): the same stability rule
# h = 0.9 x 2.51 / |lambda_max(J(u))| (40 power iterations, seed 7001, operators traced at dt 1.0) RE-MEASURED at the
# current state every SPIN_CHUNK steps; the step = the last adopted h (<= the measured h at adoption); the stepping
# operators (whose positivity flux limiter closes over dt) are rebuilt at the adopted h whenever the measured h falls
# below it or exceeds it by more than SPIN_REGROW; the last step is shortened to land exactly on t0.
SPIN_CHUNK, SPIN_REGROW = 1000, 1.10
# BUG FIX (16 Nov, coordinator-approved; INCIDENT_LOG): the spin-up STEP uses RK3's worst-direction limit, the imaginary
# axis sqrt(3), not ljc's real-axis 2.51: step = 0.9 x sqrt(3) / |lambda_max| = SPIN_STEP_FAC x ljc's h.  v1 (step = ljc's
# h) blew up on KH 0.0101 at t 1.027 (job 29411090) once the spectrum turned convective.  The RECORDED h_RK3 and the
# window rule stay ljc's (0.9 x 2.51 / |lambda_max|).
SPIN_STEP_FAC = math.sqrt(3.0) / 2.51
SPIN_RULE_V = "adaptive v2"
SPIN_RULES_RESUMABLE = ("adaptive v1", "adaptive v2")
SPIN_RULE = ("ADAPTIVE spin-up (Sanaa 16 Nov, cost cut (b); deviation from ljc's fixed-step rule): RK3 (rk3.make_rk3) "
             "on the PRODUCTION f from u(0) to t0; h_RK3 = 0.9 x 2.51 / |lambda_max(J(u))| (40 power iterations, seed "
             "7001, operators traced at dt 1.0) re-measured every %d steps; step = the adopted h (re-adopted, and the "
             "stepping operators rebuilt at it, when the measured h is below it or more than %g x it); last step "
             "shortened to land on t0; finiteness guard every %d steps" % (SPIN_CHUNK, SPIN_REGROW, ljc.GUARD_EVERY)
             + "; v2 (bug fix 16 Nov): the STEP = sqrt(3) / 2.51 x that h (RK3 imaginary-axis limit), the recorded h_RK3 "
               "unchanged; a v1 checkpoint (the last clean one) is resumed")


def ckpt_resumable(ck_key, key):
    """pure: a checkpoint key is resumable under `key` when every field but the rule matches and its rule is v1 or v2"""
    if not isinstance(ck_key, dict):
        return False
    a = {x: y for x, y in ck_key.items() if x != "rule"}
    b = {x: y for x, y in key.items() if x != "rule"}
    return a == b and ck_key.get("rule") in SPIN_RULES_RESUMABLE


def hf_fraction(u, np, kcut=24):
    """record only: the fraction of the state's fluctuation energy (per field, mean removed) in |k| > kcut (64^3 box)"""
    a = np.asarray(u, dtype=np.float64)
    n = a.shape[-1]
    k1 = np.fft.fftfreq(n) * n
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
    hi = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2) > kcut
    out = []
    for f in a:
        F = np.abs(np.fft.fftn(f - f.mean())) ** 2
        tot = float(F.sum())
        out.append(float(F[hi].sum()) / tot if tot > 0 else 0.0)
    return out


def _peak_at_exit(tag, every=5.0):
    """record only: the process's XLA allocator peak (for the memory caps).  memory_stats() reads 0 at exit (jax's own
    atexit clears the backend first: ltj's peak records are all 0), so a daemon thread polls peak_bytes_in_use every
    `every` s once a jax backend is up (never initialising one itself) and the last value is printed at exit."""
    import threading
    box = {"peak": None, "limit": None}

    def poll():
        while True:
            try:
                xb = sys.modules.get("jax._src.xla_bridge")
                if xb is not None and getattr(xb, "_backends", None):
                    import jax
                    ms = jax.local_devices()[0].memory_stats() or {}
                    if ms.get("peak_bytes_in_use"):
                        box["peak"] = max(int(ms["peak_bytes_in_use"]), box["peak"] or 0)
                        box["limit"] = ms.get("bytes_limit")
            except Exception:                             # noqa: BLE001  record only
                pass
            time.sleep(every)
    threading.Thread(target=poll, daemon=True).start()

    def pr():
        print("[cs_peak] %s peak_bytes_in_use %s bytes_limit %s (polled every %g s)" % (tag, box["peak"], box["limit"],
                                                                                         every), flush=True)
    atexit.register(pr)


def label_of(flow, k):
    return "%sk%s_64" % (flow, repr(float(k)).replace(".", "p"))


def all_cases():
    out = {}
    for fl, d in FLOWS.items():
        for k in d["kappas"]:
            out[label_of(fl, k)] = dict(flow=fl, kappa0=float(k))
    return out


CASES = all_cases()


def say(m):
    print("[cs_case %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def extend(labels=None):
    """ljc's registries extended IN MEMORY by the sweep cases (ljc.py unchanged on disk)"""
    labels = list(labels or CASES)
    for lab in labels:
        c = CASES[lab]
        fd = FLOWS[c["flow"]]
        ljc.SRC[lab] = dict(rel=fd["rel"], case=fd["case"], family=FAMILY, lam0=None, heater=False)
        ljc.T_PHYS[lab] = fd["win"] * fd["h_parent"]
    ljc.LABELS = tuple(ljc.LABELS) + tuple(x for x in labels if x not in ljc.LABELS)
    return labels


def _stack():
    """the lean-job import chain (ltj -> sfc -> foc -> lowq -> hfa -> nnj ...; no jax), as in ltj job 1's setup process"""
    import ltj  # noqa: F401
    return ltj


def _ctx(root, label, kappa, sub):
    parent, num, src = ljc.load_src(label)
    d = os.path.join(ljc.case_dir(root, label), sub)
    case = ljc.tgc_case(parent, kappa)              # the parent verbatim except the conductivity coefficient
    files = ljc.write_setup_files(d, case, num)
    words = FLOWS[CASES[label]["flow"]]["words"] % float(kappa)
    cx = ljc._make_ctx(label, d, FAMILY, words, heater=False)
    return cx, files, words, case, parent, src


def spinup(root, label, cx, h0, kappa, T0):
    """ljc._spinup's loop with the label's own folder and t0 (ljc's is bound to TGC_64 / 1.2)"""
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.baseline import rk3 as RK
    n = int(math.ceil(T0 / h0 - 1e-9))
    dt = T0 / n
    sd = os.path.join(ljc.case_dir(root, label), "spinup", "k%r" % float(kappa))
    os.makedirs(sd, exist_ok=True)
    pj, pu = os.path.join(sd, "ckpt.json"), os.path.join(sd, "ckpt.npy")
    fj, fu = os.path.join(sd, "final.json"), os.path.join(sd, "final.npy")
    key = dict(kappa_repr=repr(float(kappa)), n=n, dt_repr=repr(dt), h0_repr=repr(h0), t0_repr=repr(T0),
               case_sha256=hashlib.sha256(json.dumps(cx.S.case, sort_keys=True).encode()).hexdigest())
    rule = ("RK3 (integrators/baseline/rk3.make_rk3) on the PRODUCTION f (ctx16 operators at kappa %r, dt closed over "
            "= h_RK3(kappa, u(0))), constant dt = %r / ceil(%r / h0), from u(0) at t 0 (ljc._spinup's rule)" % (
                float(kappa), T0, T0))
    if os.path.exists(fj) and os.path.exists(fu):
        try:
            fin = json.load(open(fj, encoding="utf-8"))
            if ckpt_resumable(fin.get("key"), key) and ljc.sha256_file(fu) == fin.get("sha256"):
                say("%s spin-up: final state reused (%s)" % (label, fu))
                return jnp.asarray(np.load(fu)), dict(fin["info"], reused=True)
        except (OSError, ValueError, KeyError):
            pass
    k0, u = 0, cx.S.u
    if os.path.exists(pj) and os.path.exists(pu):
        try:
            ck = json.load(open(pj, encoding="utf-8"))
            if ck.get("key") == key and ljc.sha256_file(pu) == ck.get("sha256"):
                k0, u = int(ck["k"]), jnp.asarray(np.load(pu))
                say("%s spin-up: resumed at step %d of %d" % (label, k0, n))
        except (OSError, ValueError, KeyError):
            k0, u = 0, cx.S.u
    step = RK.make_rk3(cx.ops._f, jit=jax.jit)
    clean, kc = u, k0
    t1 = time.perf_counter()
    for k in range(k0 + 1, n + 1):
        u = step(u, dt)
        if k % ljc.GUARD_EVERY == 0 or k == n:
            if not bool(jnp.all(jnp.isfinite(u))):
                np.save(os.path.join(sd, "last_clean_step%07d.npy" % kc), np.asarray(clean))
                np.save(os.path.join(sd, "first_bad_step%07d.npy" % k), np.asarray(u))
                raise ljc.Refused("%s spin-up: non-finite at step %d (t %.6g); last clean step %d dumped" % (
                    label, k, k * dt, kc))
            clean, kc = u, k
        if k % ljc.CKPT_EVERY == 0 and k < n:
            np.save(pu + ".tmp.npy", np.asarray(u))
            os.replace(pu + ".tmp.npy", pu)
            ljc.wjson(pj, dict(key=key, k=k, sha256=ljc.sha256_file(pu)))
            say("%s spin-up: step %d / %d (%.0f s)" % (label, k, n, time.perf_counter() - t1))
    jax.block_until_ready(u)
    info = dict(kappa=float(kappa), n=n, dt=dt, dt_repr=repr(dt), h0=h0, t0=T0, resumed_from=k0,
                wall_s=time.perf_counter() - t1, guard_every=ljc.GUARD_EVERY, rule=rule, reused=False, dir=sd)
    np.save(fu + ".tmp.npy", np.asarray(u))
    os.replace(fu + ".tmp.npy", fu)
    ljc.wjson(fj, dict(key=key, sha256=ljc.sha256_file(fu), info=info))
    return u, info


def spinup_adaptive(root, label, cx, kappa, T0, max_steps=None):
    """the adaptive spin-up (SPIN_RULE); resumable (checkpoint every ljc.CKPT_EVERY steps: u, t, k, adopted h, history)"""
    import numpy as np
    import jax
    import jax.numpy as jnp
    import ctx16
    ctx16._paths()
    import e6_core as C
    from integrators.baseline import rk3 as RK

    def ops_at(h):
        S2 = copy.copy(cx.S)
        S2.case, S2.num = copy.deepcopy(cx.S.case), copy.deepcopy(cx.S.num)
        S2.h_rk3 = float(h)
        o = C.Ops(S2)
        if float(h) != 1.0:                             # as make_ctx / _ctx_at build the stepping operators
            assert o.sc is not None, o.scalar_error
            C.install_temperature_jvp(o.sc)
        return o
    ops1 = ops_at(1.0)                                  # the measuring operators (make_ctx / _ctx_at rule: dt 1.0)

    def hmeas(u):                                       # ljc's h (recorded) and the v2 step
        h = ljc.H_FAC / ljc._power(ops1._jC, u)
        return h, h * SPIN_STEP_FAC
    sd = os.path.join(ljc.case_dir(root, label), "spinup", "adaptive_k%r" % float(kappa))
    os.makedirs(sd, exist_ok=True)
    pj, pu = os.path.join(sd, "ckpt.json"), os.path.join(sd, "ckpt.npy")
    fj, fu = os.path.join(sd, "final.json"), os.path.join(sd, "final.npy")
    key = dict(kappa_repr=repr(float(kappa)), t0_repr=repr(T0), chunk=SPIN_CHUNK, regrow=SPIN_REGROW, rule=SPIN_RULE_V,
               case_sha256=hashlib.sha256(json.dumps(cx.S.case, sort_keys=True).encode()).hexdigest())
    if os.path.exists(fj) and os.path.exists(fu):
        try:
            fin = json.load(open(fj, encoding="utf-8"))
            if fin.get("key") == key and ljc.sha256_file(fu) == fin.get("sha256"):
                say("%s adaptive spin-up: final state reused (%s)" % (label, fu))
                return jnp.asarray(np.load(fu)), dict(fin["info"], reused=True)
        except (OSError, ValueError, KeyError):
            pass
    k, t, u, hist, hb = 0, 0.0, cx.S.u, [], None
    resumed = None
    if os.path.exists(pj) and os.path.exists(pu):
        try:
            ck = json.load(open(pj, encoding="utf-8"))
            if ckpt_resumable(ck.get("key"), key) and ljc.sha256_file(pu) == ck.get("sha256"):
                k, t, hist = int(ck["k"]), float(ck["t"]), list(ck["hist"])
                rule0 = ck["key"].get("rule")
                hb = float(ck["hb"]) if rule0 == SPIN_RULE_V else None      # a v1 step is never re-used
                u = jnp.asarray(np.load(pu))
                if not bool(jnp.all(jnp.isfinite(u))):
                    raise ValueError("checkpoint state not finite")
                resumed = dict(k=k, t=t, from_rule=rule0, sha256=ck.get("sha256"),
                               hf_fraction_k_gt_24=hf_fraction(u, np))
                hist.append(dict(k=k, t=t, resumed_from=rule0, hf_fraction=resumed["hf_fraction_k_gt_24"]))
                say("%s adaptive spin-up: resumed at step %d, t %.6g from a %s checkpoint (high-k energy fraction %s)"
                    % (label, k, t, rule0, ["%.2e" % x for x in resumed["hf_fraction_k_gt_24"]]))
        except (OSError, ValueError, KeyError):
            k, t, u, hist, hb, resumed = 0, 0.0, cx.S.u, [], None, None
    t1 = time.perf_counter()
    nreb = 0
    hl, hm = hmeas(u)
    if hb is None or hm < hb or hm > SPIN_REGROW * hb:
        hb = hm
    step = RK.make_rk3(ops_at(hb)._f, jit=jax.jit)
    hist.append(dict(k=k, t=t, h_ljc=hl, h_meas=hm, h_adopted=hb, rebuilt=True))
    clean, kc = u, k
    k_start = k
    while t < T0:
        if max_steps is not None and k - k_start >= max_steps:
            raise StepCheckDone("%d steps from k %d: t %.6g, finite, step %.4g" % (k - k_start, k_start, t, hb))
        last = False
        for _ in range(SPIN_CHUNK):
            last = t + hb >= T0 * (1.0 - 1e-14)
            dt = (T0 - t) if last else hb
            u = step(u, dt)
            t = T0 if last else t + dt
            k += 1
            if k % ljc.GUARD_EVERY == 0 or last:
                if not bool(jnp.all(jnp.isfinite(u))):
                    np.save(os.path.join(sd, "last_clean_step%07d.npy" % kc), np.asarray(clean))
                    np.save(os.path.join(sd, "first_bad_step%07d.npy" % k), np.asarray(u))
                    raise ljc.Refused("%s adaptive spin-up: non-finite at step %d (t %.6g); last clean step %d dumped"
                                      % (label, k, t, kc))
                clean, kc = u, k
            if k % ljc.CKPT_EVERY == 0 and not last:
                np.save(pu + ".tmp.npy", np.asarray(u))
                os.replace(pu + ".tmp.npy", pu)
                ljc.wjson(pj, dict(key=key, k=k, t=t, hb=hb, hist=hist, sha256=ljc.sha256_file(pu)))
            if last or (max_steps is not None and k - k_start >= max_steps):
                break
        if last:
            break
        hl, hm = hmeas(u)
        reb = hm < hb or hm > SPIN_REGROW * hb
        if reb:
            hb = hm
            step = RK.make_rk3(ops_at(hb)._f, jit=jax.jit)
            nreb += 1
            say("%s adaptive spin-up: step %d, t %.6g / %r, h %.4g (%.0f s)" % (label, k, t, T0, hb,
                                                                                time.perf_counter() - t1))
        hist.append(dict(k=k, t=t, h_ljc=hl, h_meas=hm, h_adopted=hb, rebuilt=reb))
    jax.block_until_ready(u)
    info = dict(kappa=float(kappa), n=k, t0=T0, h_first=hist[0].get("h_meas"), h_last_measured=hist[-1].get("h_meas"),
                resumed=resumed, step_factor=SPIN_STEP_FAC,
                rebuilds=nreb, wall_s=time.perf_counter() - t1, guard_every=ljc.GUARD_EVERY, rule=SPIN_RULE,
                history=hist, reused=False, dir=sd, deviation="adaptive step (Sanaa 16 Nov, cut (b)); ljc's rule is "
                "the fixed step t0 / ceil(t0 / h_RK3(u(0)))")
    np.save(fu + ".tmp.npy", np.asarray(u))
    os.replace(fu + ".tmp.npy", fu)
    ljc.wjson(fj, dict(key=key, sha256=ljc.sha256_file(fu), info=info))
    say("%s adaptive spin-up: %d steps to t0 %r (h %.4g -> %.4g, %d rebuilds, %.0f s)" % (
        label, k, T0, info["h_first"], info["h_last_measured"], nreb, info["wall_s"]))
    return u, info

class StepCheckDone(Exception):
    """spincheck: the requested number of steps ran (finite)"""


def spincheck(label, root, steps):
    """a short resume check of the adaptive spin-up from the checkpoint under root (no record written)"""
    _stack()
    ljc._jax()
    extend([label])
    c = CASES[label]
    cx, files, words, case, parent, src = _ctx(root, label, c["kappa0"], "spincheck")
    try:
        spinup_adaptive(root, label, cx, c["kappa0"], FLOWS[c["flow"]]["t0"], max_steps=steps)
    except StepCheckDone as ex:
        say("spincheck %s: OK %s" % (label, ex))
        return 0
    say("spincheck %s: reached t0 within %d steps" % (label, steps))
    return 0


def dry_opts():
    """cs.py dry: CS_DRY_T0_H (spin-up to t0 = this x h_RK3(u(0))) and CS_DRY_W (window, h_RK3); None in production"""
    t, w = os.environ.get("CS_DRY_T0_H"), os.environ.get("CS_DRY_W")
    if not (t and w):
        return None
    return dict(t0_h=float(t), W=int(w))


def setup(label, root):
    if label not in CASES:
        raise ljc.Refused("setup: %s is not a sweep case" % label)
    extend([label])
    if ljc.record_complete(root, label):
        say("setup %s: complete record exists, skip" % label)
        return 0
    t1 = time.perf_counter()
    _stack()
    ljc._jax()
    c = CASES[label]
    fd = FLOWS[c["flow"]]
    k, T0 = c["kappa0"], fd["t0"]
    cx, files, words, case, parent, src = _ctx(root, label, k, "setup")
    chk0 = ljc.check_start(cx.S.u, label + " u(0)")
    icd = ljc.ic_rel_diff(cx.S.u, case)
    if not icd["max"] <= ljc.IC_TOL:
        raise ljc.Refused("%s: JAX-Fluids u(0) differs from the numpy IC by %.3g (> %g)" % (label, icd["max"], ljc.IC_TOL))
    h0 = float(cx.S.h_rk3)
    dry = dry_opts()
    if dry:                                         # DRY RUN ONLY (cs.py dry): short spin-up, short window, recorded
        T0 = dry["t0_h"] * h0
        w0 = ljc.window_rule
        ljc.window_rule = lambda T_phys, h, cap=None: dict(w0(T_phys, h, cap), W=dry["W"], T_window=dry["W"] * h,
                                                            ref_steps=4 * dry["W"], dry_shortened=True)
        rt0 = ljc.rung_table

        def rung_table_dry(W, h, acfl_per_dt, kappa_max_cv, dx):   # the short dry window: ljc's rule can give N < 3
            try:
                return rt0(W, h, acfl_per_dt, kappa_max_cv, dx)
            except ljc.Refused as ex:
                N = max(3, int(W) // 20)
                dt = W * h / N
                rcv, rcp = ljc.heat_number(dt, kappa_max_cv, dx)
                say("%s: DRY: rung rule refused on the short window (%s): one registry rung N %d" % (label, ex, N))
                return (N,), [dict(N=N, dt=dt, dt_over_h_rk3=W / float(N), acoustic_cfl=ljc.acfl(acfl_per_dt, dt),
                                   heat_r_cv=rcv, heat_r_cp=rcp, dry=True)]
        ljc.rung_table = rung_table_dry
        say("%s: DRY (t0 = %g h_RK3(u(0)), window %d h_RK3)" % (label, dry["t0_h"], dry["W"]))
    say("%s: kappa0 %r, h_RK3(u(0)) %.6g -> spin-up %d steps to t0 %r" % (label, k, h0, math.ceil(T0 / h0 - 1e-9), T0))
    u, spin = spinup_adaptive(root, label, cx, k, T0)
    chk = ljc.check_start(u, label + " spun-up start")
    gc.collect()
    cx2 = ljc._ctx_at(cx, u, T0)
    nb = ljc._numbers(label, cx2, u, k, W_rule=True)
    st = ljc._stiffness(cx2, u, nb["acfl_per_dt"])
    lam_final = ljc._power(cx2.ops._jC, u)
    ljc._print_numbers(label, nb, extra=" [spun-up start t0 %r, kappa0 %r; lambda_diff/lambda_ac %.4g]" % (
        T0, k, st["ratio_diff_over_ac"]))
    k_parent = parent["material_properties"]["transport"]["thermal_conductivity"]["value"]
    rec = dict(label=label, flow=c["flow"], words=words, kappa0=k, kappa0_repr=repr(k), kappa_parent=k_parent,
               outside_net_training=True,
               h_rk3=nb["h"], h_rk3_repr=repr(nb["h"]), h_rk3_u0=h0, lambda_max=float(cx2.lambda_max),
               lambda_max_final_ops=lam_final, window=nb["window"]["W"], window_rule=nb["window"],
               rungs=list(nb["rungs"]), rung_table=nb["table"], t0=T0, smax_start=nb["smax"],
               acfl_per_dt=nb["acfl_per_dt"], dx=nb["dx"], kappa_max_cv_start=nb["kappa_max_cv"],
               stiffness_start=st, spinup=spin, ic_checks=dict(start=chk, u0_ic=chk0, u0_vs_numpy_ic=icd, tol=ljc.IC_TOL),
               start=ljc._save_start(root, label, u), setup=dict(files=files, parent=src, recon=cx.recon_info),
               start_rule=ljc.START_RULE, interpretations=dict(
                   ljc._interp("TGC_64"), kappa0="FIXED by Sanaa's ruling (16 Nov); no calibration"),
               rules=dict(case="the %s setup verbatim except the conductivity coefficient (%s -> %r T^3)" % (
                   fd["parent"], k_parent, k), kappa0="fixed (Sanaa 16 Nov), no calibration",
                   start="ADAPTIVE spin-up t 0 -> %r at kappa0 (spinup.rule; deviation from ljc's fixed step, Sanaa "
                         "16 Nov); h_RK3 recomputed at the spun-up state" % T0,
                   window="W = round(%d x %r / h_RK3); 4 W > %g -> W = %d" % (fd["win"], fd["h_parent"], ljc.REF_CAP,
                                                                               ljc.REF_SHORT),
                   rungs=ljc.RUNG_WORDS,
                   heat="r_cv = dt kappa_max sum 1/dx^2, kappa = kappa0 T^3 / (rho c_v); r_cp = r_cv / gamma"))
    rec.update(ljc._prov(t1))
    rec.update(complete=True, dry=bool(dry), dry_opts=dry or None)
    ljc.wjson(ljc.record_path(root, label), rec)
    say("setup %s: complete, %s" % (label, ljc.record_path(root, label)))
    return 0


def _time(fn, n):
    import jax
    jax.block_until_ready(fn())
    t1 = time.perf_counter()
    for _ in range(n):
        y = fn()
    jax.block_until_ready(y)
    return (time.perf_counter() - t1) / n


def hprobe(a):
    """h_RK3 per kappa0 at u(0) and at the parent's developed state (kappa swapped), costs estimated"""
    import numpy as np
    _stack()
    jax = ljc._jax()
    import jax.numpy as jnp
    from integrators.baseline import rk3 as RK
    fd = FLOWS[a.flow]
    ks = [float(x) for x in (a.kappas or fd["kappas"])]
    u_dev = jnp.asarray(np.load(a.dev))
    dev_sha = ljc.sha256_file(a.dev)
    rc = 0
    for k in ks:
        lab = label_of(a.flow, k)
        if lab not in CASES:                       # control rows (the parent kappa, TGC 1.242)
            CASES[lab] = dict(flow=a.flow, kappa0=k, control=True)
        extend([lab])
        p = os.path.join(a.root, "probe", lab + ".json")
        t1 = time.perf_counter()
        try:
            cx, files, words, case, parent, src = _ctx(a.root, lab, k, os.path.join("probe_setup"))
            h0, lam0 = float(cx.S.h_rk3), float(cx.lambda_max)
            import ctx16
            r0 = float(ctx16.smax_fn(cx)(cx.S.u)) / min(float(x) for x in cx.ops.sc.dx)
            st0 = ljc._stiffness(cx, cx.S.u, r0)
            cxd = ljc._ctx_at(cx, u_dev, fd["t0"])
            hd = float(cxd.S.h_rk3)
            smax = float(__import__("ctx16").smax_fn(cxd)(u_dev))
            rate = smax / min(float(x) for x in cxd.ops.sc.dx)
            std = ljc._stiffness(cxd, u_dev, rate)
            win = ljc.window_rule(fd["win"] * fd["h_parent"], hd, cap=True)
            step = RK.make_rk3(cxd.ops._f, jit=jax.jit)
            f = cxd.ops._f
            t_step = _time(lambda: step(u_dev, hd / 4), 40)
            t_f = _time(lambda: f(u_dev), 40)
            n_spin = int(math.ceil(fd["t0"] / h0 - 1e-9))
            W = win["W"]
            ref_steps = REF_SUBSTEPS * W + WARM_STEPS
            # the ltj reference process probes every step (finite u, finite f, rho / p min, faces): ~ one more f
            ref_s = ref_steps * (t_step + t_f)
            rec = dict(label=lab, flow=a.flow, kappa0=k, control=bool(CASES[lab].get("control")),
                       h_u0=h0, lambda_u0=lam0, stiff_u0=dict(lambda_diff=st0["lambda_diff"], lambda_ac=st0["lambda_ac"]),
                       h_dev=hd, lambda_dev=float(cxd.lambda_max), stiff_dev=std,
                       dev_state=dict(path=a.dev, sha256=dev_sha, t0=fd["t0"],
                                      note="the PARENT's developed start (kappa0 %r), kappa swapped: an ESTIMATE of the "
                                           "start-state h (the own spin-up smooths T at high kappa0 -> h likely >= "
                                           "this)" % fd["kappa_parent"]),
                       window=win, h_over_parent=hd / fd["h_parent"], step_rk3_s=t_step, f_s=t_f,
                       est=dict(spinup_steps=n_spin, spinup_s=n_spin * t_step, ref_steps=ref_steps,
                                ref_s=ref_s, ref_h4_only_s=(4 * W + WARM_STEPS) * (t_step + t_f),
                                rule="ref = sfc ref (h/4 + h/8 + h/2 legs over W, + 48 h warm-up at h/4) x (RK3 step "
                                     "+ one f for the ltj per-step probe), timings ALONE on the L40S at this state"),
                       wall_s=time.perf_counter() - t1, outside_net_training=not CASES[lab].get("control"))
            say("%s: h(u0) %.4g, h(dev) %.4g (x%.3g of the parent's), diff/ac %.3g; W %d; RK3 step %.4g s, f %.4g s; "
                "spin-up %d steps ~%.2f h; reference %d steps ~%.2f h" % (
                    lab, h0, hd, hd / fd["h_parent"], std["ratio_diff_over_ac"], W, t_step, t_f, n_spin,
                    n_spin * t_step / 3600, ref_steps, ref_s / 3600))
            del cx, cxd, step
        except Exception as ex:                    # noqa: BLE001  recorded, next kappa
            rec = dict(label=lab, kappa0=k, error="%s: %s" % (type(ex).__name__, ex), tb=traceback.format_exc()[-2000:])
            say("%s: FAILED %s" % (lab, rec["error"]))
            rc = 1
        ljc.wjson(p, rec)
        gc.collect()
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("setup")
    s.add_argument("--case", required=True)
    s.add_argument("--root", required=True)
    h = sp.add_parser("hprobe")
    h.add_argument("--flow", required=True, choices=tuple(FLOWS))
    h.add_argument("--root", required=True)
    h.add_argument("--dev", required=True)
    h.add_argument("--kappas", nargs="*", type=float, default=None)
    sp.add_parser("labels")
    q = sp.add_parser("spincheck")
    q.add_argument("--case", required=True)
    q.add_argument("--root", required=True)
    q.add_argument("--steps", type=int, default=200)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "labels":
            for lab, c in CASES.items():
                print(lab, c["flow"], repr(c["kappa0"]))
            return 0
        if a.cmd == "spincheck":
            return spincheck(a.case, a.root, a.steps)
        if a.cmd == "setup":
            _peak_at_exit("setup:" + a.case)
            return setup(a.case, a.root)
        return hprobe(a)
    except ljc.Refused as ex:
        say("REFUSED: %s" % ex)
        return 2


if __name__ == "__main__":
    sys.exit(main())
