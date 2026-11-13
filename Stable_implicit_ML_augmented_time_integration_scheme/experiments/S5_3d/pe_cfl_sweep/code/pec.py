"""pec.py -- the acoustic-CFL x Peclet sweep (HERM = plain Picard g10p, no net) on 3-D Taylor-Green and the KH shear
layer.  Plan: the coordinator's run plan of 12 Nov 2026 (Sanaa: tier A, HERM first, HERMES later as its own job; no
comparators).  Decisions: ../LOG.md.  NO existing file is edited: everything below is a wrapper / in-process patch on
cmp_gaps (cgp.py: the g10p_plain hfa arm), lean_two_jobs (ltj.py: scheduler, smooth flux + smooth positivity, per-step
monitor + finiteness guard, sfc ref; ljc.py: case builder, h_RK3 rule, start save / rebuild, price table).

Cases (labels end in _64: cost3d.grid_of reads it).  Rows = one kappa0 each (the Peclet axis), columns = one dt each
(the acoustic-CFL axis), all on the same 64^3 grid, smooth wave-speed flux, smooth positivity sigma 0.5.
  PT<r>_64  Taylor-Green (TGVL parent: P3 TGV_M0.35 ... kappa0.05T3, case_TGV_k2_64.json), ONLY kappa0 changed.
            Start t0 = 1.2 (TGVL's / TGC's developed time), window T = 2000 x 4.08015e-4 (TGVL's) = 0.816.
  PK<r>_64  KH shear layer (KHr parent: P3 KH_dU1_Th4_Tc1_a0.03 ... kappa3e-3T3 N64_t2.0, case_KH_k2_64.json), ONLY kappa0
            changed.  Start t0 = 1.6 (KHr_64's developed state time, E31 / E30), window T = 2000 x 3.8346e-4 (KHr's) = 0.767.
  Start of every row: RK3 spin-up from u(0) to t0 on the PRODUCTION f (ctx16 operators, no smooth flux) at the constant
  step t0 / ceil(t0 / h_RK3(kappa, u(0))) (ljc TGC rule, generalised to any label / t0), guard every 100 steps.
  h_RK3 = 0.9 x 2.51 / |lambda_max(J)| at the spun-up start (ljc._ctx_at: the eigen rule, 40 power iterations).
kappa0 rule (the Peclet axis):  Pi = acoustic CFL / heat number (c_p) = (smax / min dx) / (kappa_max_cv sum 1/dx^2 / gamma)
  at the spun-up start, kappa_max_cv = max kappa0 T^3 / (rho c_v).  ANCHOR rows keep the production kappa0 (TGV rows 1
  and 5: TGVL 0.05 and TGC 1.242; KH row 1: KHr 3e-3) and record Pi.  CALIBRATED rows: spin up at the trial kappa (the
  plan's table value); Pi(trial) within 10 % of the target -> accepted; else k1 = trial Pi(trial) / Pi_target (exact at the
  trial state: Pi ~ 1 / kappa0 there), one second spin-up at k1, k1 accepted, its Pi recorded and FLAGGED (record only)
  when more than 15 % off the target.  kappa outside the case band -> Refused.
Rungs (the CFL axis): N(c) = max(3, round_half_up(T rate / c)), rate = smax / min dx at the start, c in CFLS; dt = T / N;
  duplicates dropped; DESCENDING (the foc / lowq registry convention).  The phase selects which CFLs run (PHASES).
Per step (monitor patch, every observed state of every run + every reference RK3 step): ltj's probe (finite u / f, min
  rho, min p, faces theta < 1, flux-limiter sum) + dt + acoustic rate smax / min dx + kappa_max_cv (so acoustic CFL, heat
  numbers r_cv / r_cp, Pi and the cell Peclet number per step are exact functions of the series).
Memory: PREALLOCATE false, the scheduler admits by measured memory (budget 0.90 = 10 % headroom); EVERY task process runs
  through pec_shim.py, which sets ITS OWN XLA_PYTHON_CLIENT_MEM_FRACTION = cap / card (cap = 1.25 x the type's declared
  peak) before jax is imported (the job / scheduler environment carries no fraction: ltj_sched's preflight forbids one).

Commands
  python -B pec.py grid [--phase P]                           (no jax) the cell table of the phase
  python -B pec.py config --phase P --cases TGV,KH --py PY --out O --work W --code-root D --case-root CR
                          --price-root PR --stock-work SW --write F [--max-procs 10 --budget 0.90 --margin-mib 2048]
  <jax py> -B pec.py importcheck                              (fresh process, before the scheduler) the real import chain
  <jax py> -B pec.py setup|prices|ref|arms ...                ltj.main (LTJ_JOB=pec, LTJ_CASE_ROOT=the case root)
  python -B pec.py report ...                                 = pec_report.main (no jax)
Exit 0 ok; 1 failed; 2 refused; 4 import check failed."""
import hashlib
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:                                    # the stamped tree FIRST (lean D10), before any import
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "lean_two_jobs", "code"), os.path.join(S5, "g10_stop_fix", "code"),
           os.path.join(S5, "cmp_gaps", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import cgp as CG  # noqa: E402  (g1s -> ltj -> sfc -> foc -> lowq -> hfa; no jax; registers hfa arm g10p_plain)
import ljc  # noqa: E402  (pure python at import)

L = CG.L
S, F, H = L.S, L.F, L.H
ARM, PRESET = CG.NEW_ARM, CG.PRESET                     # "g10p_plain", "g10p"
JOB = "pec"
DRY_ENV = "PEC_DRY"
GAMMA, CV = ljc.GAMMA, ljc.CV
CFLS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.2)
CASEDEF = {
    "TGV": dict(prefix="PT", rel=ljc.TGV_SETUP, case="case_TGV_k2_64.json", family="taylor_green", U=0.35, L=1.0,
                t0=1.2, T_phys=ljc.TGVL_WIN * ljc.TGVL_H, kappa_parent=0.05, k_lo=0.01, k_hi=3.0,
                words="Taylor-Green (TGVL: Mach 0.35, dT 0.5, mu 1e-6), kappa0 %r T^3",
                velocity="V0 = 0.35"),
    "KH": dict(prefix="PK", rel=("P3_physics_variety", "cases", "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6", "runs",
                                 "N64_t2.0", "setup"), case="case_KH_k2_64.json", family="taylor_green", U=1.0, L=1.0,
               t0=1.6, T_phys=2000 * 3.834593551573516e-4, kappa_parent=3e-3, k_lo=1e-3, k_hi=0.3,
               words="KH shear layer (KHr: dU 1, Th/Tc 4, a 0.03, mu 1e-6), kappa0 %r T^3", velocity="dU = 1"),
}
# (row, Pi target, trial kappa0, anchor) -- the plan's table; anchors keep the production kappa0 and are not calibrated
ROWS = {"TGV": ((1, 0.23, 0.05, True), (2, 0.10, 0.11, False), (3, 0.042, 0.25, False), (4, 0.018, 0.56, False),
                (5, 0.0076, 1.242, True)),
        "KH": ((1, 0.31, 3e-3, True), (2, 0.14, 7.5e-3, False), (3, 0.065, 1.8e-2, False), (4, 0.030, 4.5e-2, False),
               (5, 0.014, 0.105, False))}
PHASES = {"pilot": dict(rows=(1, 3, 5), cfls=(0.1, 0.4, 1.2)),
          "fill": dict(rows=(1, 2, 3, 4, 5), cfls=CFLS),
          "all": dict(rows=(1, 2, 3, 4, 5), cfls=CFLS),
          "smoke": dict(rows=(1,), cfls=(1.2,))}
PILOT_CELLS = (PHASES["pilot"]["rows"], PHASES["pilot"]["cfls"])   # "all": these cells are admitted first
# balancing two cards by WORK (reference RK3 steps ~ 14 W, from the plan's Pi targets): ~594k / ~600k steps
GPU_SETS = {"A": ("PT5_64", "PK4_64", "PT2_64", "PK2_64", "PK1_64"),
            "B": ("PK5_64", "PT4_64", "PT3_64", "PK3_64", "PT1_64")}
PI_ACCEPT, PI_FLAG = 0.10, 0.15
CAP_FACTOR = 1.25                                        # pec_shim: per-process cap = 1.25 x the declared peak
DECLARED_MIB = dict(L.DECLARED_MIB)
# the low-q lean job (run_ltj1t, sched.json, read 12 Nov) MEASURED arms_plain 10626 MiB > its declared 10240: the sweep
# declares 11264 so the per-process cap (1.25 x declared = 14080 MiB) stays above the measured peak; setup 2390, prices
# 4588, ref 4530 measured (declared kept: the conservative first-wave numbers)
DECLARED_MIB["arms_plain"] = 11264
# review 12 Nov (blocker): every setup task is ready at start, and ltj_sched's preflight sums the first wave's DECLARED
# peaks (<= 0.92 x card); at 10240 MiB a 2-case fill (10 setups) was refused.  The setup peak measured 2390 MiB in the
# lean job (the same ljc context + power iterations + RK3 spin-up): declared 4096 (cap 5120 MiB per process)
DECLARED_MIB["setup"] = 4096
GUARD_EVERY, CKPT_EVERY = 100, 5000      # ONE checkpoint file, overwritten, deleted when the spin-up ends
DRY_SPIN_STEPS = 2
RULE_WORDS = dict(
    start="RK3 spin-up from u(0) to t0 on the production f (ctx16, no smooth flux), constant dt = t0 / ceil(t0 / "
          "h_RK3(kappa, u(0))), guard every %d steps, checkpoints every %d" % (GUARD_EVERY, CKPT_EVERY),
    h_rk3="0.9 x 2.51 / |lambda_max(J)| at the spun-up start, 40 power iterations (ljc._ctx_at; the eigen rule)",
    pi="Pi = (smax / min dx) / (kappa_max_cv sum_d 1/dx_d^2 / gamma) at the spun-up start (= acoustic CFL / heat r_cp)",
    kappa0="anchor rows: production kappa0; calibrated rows: trial accepted when |Pi/Pi_target - 1| <= %g, else k1 = "
           "trial Pi(trial) / Pi_target and one second spin-up at k1 (accepted; flagged when more than %g off)" % (
               PI_ACCEPT, PI_FLAG),
    rungs="N(c) = max(3, round_half_up(T rate / c)), rate = smax / min dx at the start, c in %s; dt = T / N" % (CFLS,),
    window="T = the parent production window in physical time (TGV 2000 x 4.08015e-4, KH 2000 x 3.8346e-4); W = "
           "round_half_up(T / h_RK3)",
    peclet="cell Pe = U min dx / alpha_max, box Pe = U L / alpha_max, alpha_max = kappa_max_cv (U: TGV V0 0.35, KH dU 1; "
           "L = 1)")


class Refused(Exception):
    pass


def say(msg):
    print("[pec %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ------------------------------------------------------------------------------------------------ the grid (pure)
def label_of(case, row):
    return "%s%d_64" % (CASEDEF[case]["prefix"], int(row))


def row_of(label):
    for case, rows in ROWS.items():
        for r in rows:
            if label_of(case, r[0]) == label:
                return case, dict(row=r[0], pi_target=r[1], kappa_trial=r[2], anchor=r[3])
    raise Refused("%s is not a sweep label" % label)


LABELS = tuple(label_of(c, r[0]) for c in ("TGV", "KH") for r in ROWS[c])


def labels_of(phase, cases):
    ph = PHASES[phase]
    return [label_of(c, r) for c in cases for r in ph["rows"]]


def round_half_up(x):
    return int(math.floor(x + 0.5))


def pi_of(rate, kappa_max_cv, dx):
    """Pi = acoustic CFL / heat r_cp (dt-free): rate / (kappa_max_cv sum 1/dx^2 / gamma)"""
    return float(rate) / (float(kappa_max_cv) * sum(1.0 / float(d) ** 2 for d in dx) / GAMMA)


def calibrate_step(kappa_trial, pi_trial, pi_target):
    """(accepted_trial, k1): accepted when within PI_ACCEPT; k1 = trial Pi(trial) / Pi_target (exact at fixed state)"""
    ok = abs(pi_trial / pi_target - 1.0) <= PI_ACCEPT
    return ok, float("%.4g" % (kappa_trial * pi_trial / pi_target))


def rung_rows(T, h, rate, kappa_max_cv, dx, cfls=CFLS):
    """one row per target CFL: N, dt, dt / h_RK3, realised start CFL, heat r_cv / r_cp; duplicates dropped; N desc"""
    rows, first = [], {}
    for c in cfls:
        N = max(3, round_half_up(T * rate / float(c)))
        dt = T / N
        rcv, rcp = ljc.heat_number(dt, kappa_max_cv, dx)
        rows.append(dict(cfl_target=float(c), N=N, dt=dt, dt_over_h_rk3=dt / h, acoustic_cfl_start=rate * dt,
                         heat_r_cv_start=rcv, heat_r_cp_start=rcp, same_rung_as_cfl=first.get(N)))
        first.setdefault(N, float(c))
    return sorted(rows, key=lambda r: (-r["N"], r["cfl_target"]))


def unique_ns(table):
    """the record's rungs: distinct N, descending (a CFL whose N equals an earlier CFL's shares that rung)"""
    return sorted({int(r["N"]) for r in table}, reverse=True)


def peclets(case, kappa_max_cv, dx):
    U, Lb = CASEDEF[case]["U"], CASEDEF[case]["L"]
    return dict(alpha_max=float(kappa_max_cv), U=U, L=Lb, pe_cell=U * min(dx) / kappa_max_cv,
                pe_box=U * Lb / kappa_max_cv)


def ns_for(rec, cfls):
    """the step counts of the record's rungs at the given CFL targets (refused when a target is not in the record)"""
    by = {round(float(r["cfl_target"]), 9): int(r["N"]) for r in rec["cfl_table"]}
    out = []
    for c in cfls:
        k = round(float(c), 9)
        if k not in by:
            raise Refused("%s: CFL target %r is not in the setup record's table" % (rec.get("label"), c))
        if by[k] not in out:
            out.append(by[k])
    return sorted(out, reverse=True)


# ------------------------------------------------------------------------------------------------ in-process patches
PATCHES = []


def _patch():
    """P1 ljc: the sweep labels (SRC, T_PHYS, LABELS) + setup dispatch; P2 ltj.JOBS['pec']; P3 ltj.Monitor -> PecMonitor,
    ltj.make_probe -> + acoustic rate and kappa_max_cv per observed state (record only; never in the ledger)"""
    if "pec_ljc" not in PATCHES:
        for lab in LABELS:
            case, _r = row_of(lab)
            d = CASEDEF[case]
            ljc.SRC[lab] = dict(rel=d["rel"], case=d["case"], family=d["family"], lam0=None, heater=False)
            ljc.T_PHYS[lab] = d["T_phys"]
        ljc.LABELS = tuple(ljc.LABELS) + tuple(x for x in LABELS if x not in ljc.LABELS)
        _ORIG["ljc_setup"] = ljc.setup
        ljc.setup = setup_x
        PATCHES.append("pec_ljc")
    if JOB not in L.JOBS:
        L.JOBS[JOB] = dict(cases=LABELS, arms=("plain",), new=True, ident={},
                           words="acoustic CFL x Peclet sweep, HERM (g10p plain Picard), TGV + KH")
        PATCHES.append("ltj.JOBS['%s']" % JOB)
    if not getattr(L.Monitor, "_pec", False):
        L.Monitor = _monitor_class(L.Monitor)
        PATCHES.append("ltj.Monitor = PecMonitor (+ dt, acoustic rate, kappa_max_cv per observed state)")
    if not getattr(L.make_probe, "_pec", False):
        _ORIG["make_probe"] = L.make_probe
        L.make_probe = make_probe_x
        PATCHES.append("ltj.make_probe = make_probe_x (+ pec_extra)")
    if not getattr(S.grid_of, "_pec", False):
        _ORIG["grid_of"] = S.grid_of
        S.grid_of = grid_x
        PATCHES.append("sfc.grid_of = grid_x (reference stills at W/2 and T only; Sanaa 12 Nov)")


_ORIG = {}
# ------------------------------------------------------------------------------------------------ stall watchdog
# 13 Nov (main): /orcd/pool reads hung jobs at zero CPU.  Every task process of the sweep beats a heartbeat (each observed
# state of a run, each reference RK3 step, every GUARD_EVERY spin-up steps, each power-iteration context); a daemon
# thread dumps EVERY thread's traceback (faulthandler) and exits 75 when no beat came for PEC_STALL_S seconds (default
# 1800; 0 = off).  The scheduler then retries the task (rc marker 75, max_tries); the traceback is in the task log.
HEART = [time.time(), "start"]
STALL_RC = 75


def beat(where=None):
    HEART[0] = time.time()
    if where:
        HEART[1] = where


def start_watchdog(what):
    import faulthandler
    import threading
    lim = float(os.environ.get("PEC_STALL_S", "1800"))
    faulthandler.enable(all_threads=True)
    if lim <= 0:
        return None
    beat("start %s" % what)

    def run():
        while True:
            time.sleep(min(30.0, lim / 4.0))
            idle = time.time() - HEART[0]
            if idle > lim:
                sys.stderr.write("\n== [pec watchdog] %s: no progress for %.0f s (last beat: %s): tracebacks of every "
                                 "thread follow, exit %d\n" % (what, idle, HEART[1], STALL_RC))
                sys.stderr.flush()
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                sys.stderr.flush()
                os._exit(STALL_RC)
    t = threading.Thread(target=run, name="pec-watchdog", daemon=True)
    t.start()
    return t


EXTRA_COLS = ("dt", "acoustic_rate", "kappa_max_cv", "mean_rho", "mean_rho_u", "mean_rho_v", "mean_rho_w", "mean_E",
              "T_min", "T_max")
N_EXTRA_PROBE = len(EXTRA_COLS) - 1                    # all but dt come from probe.pec_extra


def _monitor_class(base):
    class PecMonitor(base):
        _pec = True

        def observe(self, t, u, extra=None):
            beat("observe t %.6g" % float(t))
            ex = [float(x) for x in extra][:1] if extra else [float("nan")]
            fx = getattr(self.probe, "pec_extra", None)
            more = [float(x) for x in fx(u)] if fx is not None else [float("nan")] * N_EXTRA_PROBE
            return base.observe(self, t, u, extra=ex + more)

        def save(self, path):
            if not path:
                return dict(saved=False, reason="%s not set (laptop / test)" % L.MON_ENV)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            a = self.rows
            tmp = path + ".tmp.%d.npz" % os.getpid()
            cols = list(L.PROBE_COLS) + list(EXTRA_COLS)
            self.np.savez_compressed(tmp, series=a, columns=self.np.asarray(cols[:a.shape[1]] if a.size else cols))
            os.replace(tmp, path)
            return dict(saved=True, path=path, sha256=L.sha_file(path), rows=int(a.shape[0]), columns=cols)

        def summary(self):
            s = base.summary(self)
            R = self.rows
            if len(R) and R.shape[1] >= 10:
                np = self.np
                rate, km = R[:, 8], R[:, 9]
                fr = np.isfinite(rate) & np.isfinite(km)
                if fr.any():
                    s.update(acoustic_rate_max=float(rate[fr].max()), acoustic_rate_min=float(rate[fr].min()),
                             kappa_max_cv_max=float(km[fr].max()), kappa_max_cv_min=float(km[fr].min()))
                s["columns"] = list(L.PROBE_COLS) + list(EXTRA_COLS)
            return s
    return PecMonitor


def make_probe_x(case, jax, jnp, np):
    probe = _ORIG["make_probe"](case, jax, jnp, np)
    k0 = (getattr(case, "info", None) or {}).get("kappa0")
    g, R = float(case.cx.gas[0]), float(case.cx.gas[1])
    cv = R / (g - 1.0)
    mdx = min(float(x) for x in case.cx.ops.sc.dx)
    kk = float(k0) if k0 is not None else float("nan")

    def ex(u):
        rho = u[0]
        vv = u[1:4] / rho
        v2 = jnp.sum(vv * vv, axis=0)
        p = (g - 1.0) * (u[4] - 0.5 * rho * v2)
        c = jnp.sqrt(jnp.where(p > 0, g * p / rho, jnp.nan))
        T = p / (rho * R)
        mu = jnp.mean(u.reshape(u.shape[0], -1), axis=1)       # per-field means (conservation; nof's field_mean)
        return jnp.concatenate([jnp.stack([jnp.max(c + jnp.sqrt(v2)) / mdx, jnp.max(kk * T ** 3 / (rho * cv))]), mu,
                                jnp.stack([jnp.min(T), jnp.max(T)])])
    jx = jax.jit(ex)
    probe.pec_extra = lambda u: np.asarray(jx(u))
    return probe


make_probe_x._pec = True


def grid_x(window, every=None):
    """Sanaa 12 Nov: at most three stills per simulation.  The reference keeps its warmed start (sfc's start file), the
    mid-window state (c = W // 2) and T; the errors of every run are then measured at those two times only (the common
    grid every 100 h_RK3 is NOT stored, so no error series at 100-h_RK3 spacing)"""
    w = int(window)
    return sorted({max(1, w // 2), w})


grid_x._pec = True


# ------------------------------------------------------------------------------------------------ setup (jax side)
def setup_x(label, root):
    if label not in LABELS:
        return _ORIG["ljc_setup"](label, root)
    return pec_setup(label, root)


def _spinup(root, label, cx, h0, kappa, t0, dry=False):
    """ljc._spinup generalised (label folder, t0): RK3 on the production f from u(0) to t0 at dt = t0 / n, n = ceil(t0 /
    h0); guard every GUARD_EVERY steps (last clean + first bad dumped); checkpoints every CKPT_EVERY steps; final state
    reused only on a key match (kappa, n, dt, h0, case sha).  dry: DRY_SPIN_STEPS steps only, nothing saved."""
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.baseline import rk3 as RK
    n = int(math.ceil(t0 / h0 - 1e-9))
    dt = t0 / n
    sd = os.path.join(ljc.case_dir(root, label), "spinup", "k%r" % float(kappa))
    key = dict(kappa_repr=repr(float(kappa)), n=n, dt_repr=repr(dt), h0_repr=repr(h0), t0_repr=repr(float(t0)),
               case_sha256=hashlib.sha256(json.dumps(cx.S.case, sort_keys=True).encode()).hexdigest())
    rule = RULE_WORDS["start"] + "; kappa %r, n %d, dt %r" % (float(kappa), n, dt)
    step = RK.make_rk3(cx.ops._f, jit=jax.jit)
    if dry:
        u = cx.S.u
        for _ in range(DRY_SPIN_STEPS):
            u = step(u, dt)
        jax.block_until_ready(u)
        return u, dict(kappa=float(kappa), n=n, dt=dt, h0=h0, t0=t0, dry_steps=DRY_SPIN_STEPS, rule=rule,
                       note="DRY: %d steps only (the state is NOT at t0)" % DRY_SPIN_STEPS)
    os.makedirs(sd, exist_ok=True)
    pj, pu = os.path.join(sd, "ckpt.json"), os.path.join(sd, "ckpt.npy")
    fj, fu = os.path.join(sd, "final.json"), os.path.join(sd, "final.npy")
    if os.path.exists(fj) and os.path.exists(fu):
        try:
            fin = json.load(open(fj, encoding="utf-8"))
            if fin.get("key") == key and ljc.sha256_file(fu) == fin.get("sha256"):
                say("%s spin-up kappa %r: final state reused (%s)" % (label, kappa, fu))
                return jnp.asarray(np.load(fu)), dict(fin["info"], reused=True)
        except (OSError, ValueError, KeyError):
            pass
    k0, u = 0, cx.S.u
    if os.path.exists(pj) and os.path.exists(pu):
        try:
            ck = json.load(open(pj, encoding="utf-8"))
            if ck.get("key") == key and ljc.sha256_file(pu) == ck.get("sha256"):
                k0, u = int(ck["k"]), jnp.asarray(np.load(pu))
                say("%s spin-up kappa %r: resumed at step %d of %d" % (label, kappa, k0, n))
        except (OSError, ValueError, KeyError):
            k0, u = 0, cx.S.u
    clean, kc = u, k0
    t1 = time.perf_counter()
    for k in range(k0 + 1, n + 1):
        u = step(u, dt)
        if k % GUARD_EVERY == 0 or k == n:
            beat("spin-up %s step %d / %d" % (label, k, n))
            if not bool(jnp.all(jnp.isfinite(u))):
                np.save(os.path.join(sd, "last_clean_step%07d.npy" % kc), np.asarray(clean))
                np.save(os.path.join(sd, "first_bad_step%07d.npy" % k), np.asarray(u))
                raise Refused("%s spin-up kappa %r: non-finite at step %d (t %.6g); last clean step %d dumped" % (
                    label, kappa, k, k * dt, kc))
            clean, kc = u, k
        if k % CKPT_EVERY == 0 and k < n:
            np.save(pu + ".tmp.npy", np.asarray(u))
            os.replace(pu + ".tmp.npy", pu)
            ljc.wjson(pj, dict(key=key, k=k, sha256=ljc.sha256_file(pu)))
            say("%s spin-up kappa %r: step %d / %d (%.0f s)" % (label, kappa, k, n, time.perf_counter() - t1))
    jax.block_until_ready(u)
    info = dict(kappa=float(kappa), n=n, dt=dt, dt_repr=repr(dt), h0=h0, t0=t0, resumed_from=k0,
                wall_s=time.perf_counter() - t1, guard_every=GUARD_EVERY, rule=rule, reused=False, dir=sd)
    np.save(fu + ".tmp.npy", np.asarray(u))
    os.replace(fu + ".tmp.npy", fu)
    ljc.wjson(fj, dict(key=key, sha256=ljc.sha256_file(fu), info=info))
    for x in (pu, pj):                                   # Sanaa 12 Nov: no intermediate states once the end is saved
        if os.path.exists(x):
            os.remove(x)
    return u, info


def _ctx(root, label, case, parent, num, kappa, sub):
    beat("context %s kappa %r" % (label, kappa))
    words = CASEDEF[case]["words"] % float(kappa)
    d = os.path.join(ljc.case_dir(root, label), sub)
    files = ljc.write_setup_files(d, ljc.tgc_case(parent, kappa), num)   # tgc_case: ONLY the conductivity coefficient
    return ljc._make_ctx(label, d, CASEDEF[case]["family"], words, heater=False), files, words


def _measure(case, cx, u):
    """numbers at state u under context cx: smax, dx, rate, kappa_max_cv, Pi, Peclet numbers (kappa = cx's)"""
    import ctx16
    k = _kappa_of(cx)
    smax = float(ctx16.smax_fn(cx)(u))
    dx = [float(x) for x in cx.ops.sc.dx]
    rate = smax / min(dx)
    km = ljc._kappa_max_cv(u, k)
    if not (math.isfinite(smax) and math.isfinite(km) and km > 0):
        raise Refused("non-finite smax %r / kappa_max_cv %r at the state" % (smax, km))
    return dict(kappa=k, smax=smax, dx=dx, acfl_per_dt=rate, kappa_max_cv=km, pi=pi_of(rate, km, dx),
                **peclets(case, km, dx))


def _kappa_of(cx):
    v = cx.S.case["material_properties"]["transport"]["thermal_conductivity"]["value"]
    pre = "lambda T: "
    if not (isinstance(v, str) and v.startswith(pre) and v.endswith(" * T**3")):
        raise Refused("conductivity law %r is not 'lambda T: k * T**3'" % v)
    return float(v[len(pre):-len(" * T**3")])


def dry_grid(dry):
    """the grid of the setup: 64 (production; anything else refused); a DRY run may set PEC_DRY_N (e.g. 16) so the REAL
    builder / calibration / case files complete inside the CPU dry-run slot (L011: no mock, only a coarser grid)"""
    n = int(os.environ.get("PEC_DRY_N", "64"))
    if n != 64 and not dry:
        raise Refused("PEC_DRY_N=%d outside a dry run (production grid is 64^3)" % n)
    if n < 8:
        raise Refused("PEC_DRY_N=%d is below 8" % n)
    return n


def pec_setup(label, root):
    dry = os.environ.get(DRY_ENV) == "1"
    if not dry and ljc.record_complete(root, label):
        say("setup %s: complete record exists, skip" % label)
        return 0
    t1 = time.perf_counter()
    ljc._jax()
    n_grid = dry_grid(dry)
    ljc.N_GRID = n_grid                                  # 64 in production (refused otherwise); dry: PEC_DRY_N
    case, rw = row_of(label)
    cd = CASEDEF[case]
    parent, num, src = ljc.load_src(label)
    k_parent = parent["material_properties"]["transport"]["thermal_conductivity"]["value"]
    t0 = float(cd["t0"])

    def band(k, what):
        if not (cd["k_lo"] <= k <= cd["k_hi"]) and dry:      # dry (coarse grid, 2-step state): clipped, recorded
            kc = min(max(k, cd["k_lo"]), cd["k_hi"])
            say("setup %s DRY: %s %r outside the band, clipped to %r (record only)" % (label, what, k, kc))
            return kc
        if not (cd["k_lo"] <= k <= cd["k_hi"]):
            raise Refused("%s: %s = %r is outside the case band [%g, %g] (STOP this row)" % (
                label, what, k, cd["k_lo"], cd["k_hi"]))
        return k
    kt = band(float(rw["kappa_trial"]), "trial kappa0")
    cx_t, files_t, _ = _ctx(root, label, case, parent, num, kt, os.path.join("calib", "k%r" % kt))
    chk0 = ljc.check_start(cx_t.S.u, label + " u(0)")
    icd = ljc.ic_rel_diff(cx_t.S.u, ljc.tgc_case(parent, kt), N=n_grid)
    if not icd["max"] <= ljc.IC_TOL:
        raise Refused("%s: JAX-Fluids u(0) differs from the numpy IC by %.3g (> %g)" % (label, icd["max"], ljc.IC_TOL))
    u_t, spin_t = _spinup(root, label, cx_t, float(cx_t.S.h_rk3), kt, t0, dry=dry)
    t_state = t0 if not dry else DRY_SPIN_STEPS * spin_t["dt"]
    ljc.check_start(u_t, label + " spun-up start (trial kappa)")
    m_t = _measure(case, ljc._ctx_at(cx_t, u_t, t_state), u_t)
    cal = dict(anchor=bool(rw["anchor"]), pi_target=rw["pi_target"], kappa_trial=kt, pi_trial=m_t["pi"],
               measured_trial=m_t, rule=RULE_WORDS["kappa0"])
    if rw["anchor"]:
        kap, u, spin, cx = kt, u_t, dict(spin_t, note="anchor row: the production kappa0, not calibrated"), cx_t
        files = files_t
        cal.update(accepted="anchor", second_spinup=False)
    else:
        ok, k1 = calibrate_step(kt, m_t["pi"], rw["pi_target"])
        cal.update(k1=k1)
        if dry and os.environ.get("PEC_DRY_FORCE_K1") == "1":
            ok = False                                   # dry: exercise the second-spin-up branch of the calibration
            cal["dry_forced_k1"] = True
        if ok:
            kap, u, spin, cx, files = kt, u_t, spin_t, cx_t, files_t
            cal.update(accepted="trial", second_spinup=False)
        else:
            kap = band(k1, "k1")
            cx, files, _ = _ctx(root, label, case, parent, num, kap, os.path.join("calib", "k%r" % kap))
            ljc.check_start(cx.S.u, label + " u(0) at k1")
            u, spin = _spinup(root, label, cx, float(cx.S.h_rk3), kap, t0, dry=dry)
            if dry:
                t_state = DRY_SPIN_STEPS * spin["dt"]
            cal.update(accepted="k1", second_spinup=True)
    import gc
    gc.collect()
    chk = ljc.check_start(u, label + " spun-up start")
    cx2 = ljc._ctx_at(cx, u, t_state)
    m = _measure(case, cx2, u)
    h = float(cx2.S.h_rk3)
    T = float(cd["T_phys"])
    W = round_half_up(T / h)
    Tw = W * h
    table = rung_rows(Tw, h, m["acfl_per_dt"], m["kappa_max_cv"], m["dx"])
    if min(r["N"] for r in table) < 3:   # (unreachable: N >= 3 by construction; kept as hfa's own rule)
        raise Refused("%s: a rung below 3 steps" % label)
    dev = abs(m["pi"] / rw["pi_target"] - 1.0)
    cal.update(pi_final=m["pi"], pi_rel_dev=dev, flagged=(not rw["anchor"]) and dev > PI_FLAG)
    st = ljc._stiffness(cx2, u, m["acfl_per_dt"])
    words = CASEDEF[case]["words"] % kap
    say("%s: kappa0 %r (%s), Pi %.4g (target %.4g%s), h_RK3 %.6g, W %d, T %.6g" % (
        label, kap, cal["accepted"], m["pi"], rw["pi_target"], ", FLAGGED" if cal["flagged"] else "", h, W, Tw))
    for r in table:
        say("  CFL %.2f N %6d dt %.4e dt/h %8.2f cfl %.4f heat r_cp %.4g" % (
            r["cfl_target"], r["N"], r["dt"], r["dt_over_h_rk3"], r["acoustic_cfl_start"], r["heat_r_cp_start"]))
    rec = dict(label=label, case_family=case, row=rw["row"], words=words, kappa0=kap, kappa0_repr=repr(kap),
               kappa_parent=k_parent, kappa_calibration=cal, h_rk3=h, h_rk3_repr=repr(h),
               lambda_max=float(cx2.lambda_max), window=W, T_window=Tw, T_phys=T, rungs=unique_ns(table),
               cfl_table=table, rung_table=table, t0=t_state, smax_start=m["smax"], acfl_per_dt=m["acfl_per_dt"],
               dx=m["dx"], kappa_max_cv_start=m["kappa_max_cv"], pi_start=m["pi"], peclet_start=peclets(
                   case, m["kappa_max_cv"], m["dx"]), stiffness_start=st, spinup=spin, trial_spinup=spin_t,
               ic_checks=dict(start=chk, u0=chk0, u0_vs_numpy_ic=icd, tol=ljc.IC_TOL),
               setup=dict(files=files, parent=src, recon=cx.recon_info), start_rule=ljc.START_RULE,
               rules=dict(RULE_WORDS, case="the parent setup verbatim except the conductivity coefficient (%s -> %r T^3)"
                          % (k_parent, kap)), velocity=cd["velocity"])
    rec.update(ljc._prov(t1))
    if dry:
        rec.update(complete=False, dry=True)
        ljc.wjson(ljc.record_path(root, label, dry=True), rec)
        say("setup %s DRY: all checks passed; %s" % (label, ljc.record_path(root, label, dry=True)))
        return 0
    rec["start"] = ljc._save_start(root, label, u)
    rec.update(complete=True, dry=False)
    ljc.wjson(ljc.record_path(root, label), rec)
    say("setup %s: complete, %s" % (label, ljc.record_path(root, label)))
    return 0


# ------------------------------------------------------------------------------------------------ config (no jax)
def shim_cmd(py, typ, *args):
    cap = int(round(CAP_FACTOR * DECLARED_MIB[typ]))
    return [py, "-B", os.path.join(CODE, "pec_shim.py"), "--cap-mib", str(cap), "--",
            os.path.abspath(__file__)] + [str(x) for x in args]


def ref_work(label):
    """expected reference length in RK3 steps (~ 14 W, W ~ T rate / (0.35 Pi)): the ordering key (longest first)"""
    case, rw = row_of(label)
    rate = 90.0 if case == "TGV" else 133.0
    return 14.0 * CASEDEF[case]["T_phys"] * rate / (0.35 * rw["pi_target"])


def task_config(a):
    """per label: setup -> ref (gate) -> one arms task PER RUNG (the phase's CFLs), so cells pack in parallel on the
    card.  ORDER (ltj_sched admits ready tasks in config order; a held task never blocks the others): every setup,
    longest reference first; then every reference, longest first; then the arms, smallest CFL (longest cell) first --
    the long low-Peclet references start at once and the short rows' arms fill the card around them.  The old in-job
    price table (exclusive: it waits for an EMPTY card) is OFF by default (--old-prices): costs are repriced from the raw
    counts with the component tables of the separate pec_rcs job.  --labels overrides the phase's label set (balance two
    jobs by work)."""
    cases = [c for c in a.cases.split(",") if c]
    for c in cases:
        if c not in CASEDEF:
            raise Refused("config: case %r is not one of %s" % (c, sorted(CASEDEF)))
    labs = labels_of(a.phase, cases)
    if getattr(a, "labels", None):
        want = [x for x in (",".join(GPU_SETS[a.labels]) if a.labels in GPU_SETS else a.labels).split(",") if x]
        bad = [x for x in want if x not in LABELS]
        if bad:
            raise Refused("config: --labels %s are not sweep labels" % bad)
        labs = want
    labs = sorted(labs, key=lambda x: -ref_work(x))
    base = ["--out", a.out, "--work", a.work]
    wc = "shared GPU (pec %s: up to %d processes on one L40S, admitted by measured memory)" % (a.phase, a.max_procs)
    env = {"FOC_WALL_CONDITION": wc, "LTJ_JOB": JOB, "LTJ_CASE_ROOT": a.case_root}
    T = []

    def add(tid, typ, deps, cmds, exclusive=False, **kw):
        T.append(dict(id=tid, type=typ, deps=list(deps), cmds=cmds, env=dict(env), cwd=a.code_root,
                      exclusive=bool(exclusive), log=os.path.join(a.out, "log", "task_%s.log" % tid.replace(":", "_")),
                      **kw))
    for c in labs:
        add("setup:%s" % c, "setup", [], [shim_cmd(a.py, "setup", "setup", "--case", c)])
    for c in labs:
        add("ref:%s" % c, "ref", ["setup:%s" % c],
            [shim_cmd(a.py, "ref", "ref", *base, "--case", c, *(["--stock-work", a.stock_work] if a.stock_work else []))],
            gate=True)
    if getattr(a, "old_prices", False):
        for c in labs:
            add("prices:%s" % c, "prices", ["setup:%s" % c],
                [shim_cmd(a.py, "prices", "prices", "--case", c, "--price-root", a.price_root)], exclusive=True)
    cells = [(c, cfl) for cfl in sorted(PHASES[a.phase]["cfls"]) for c in labs]
    cells.sort(key=lambda x: (not (row_of(x[0])[1]["row"] in PILOT_CELLS[0] and x[1] in PILOT_CELLS[1]), x[1]))
    for c, cfl in cells:
        add("arms:%s:cfl%s" % (c, cfl), "arms_plain", ["ref:%s" % c],
            [shim_cmd(a.py, "arms_plain", "arms", *base, "--case", c, "--arm", ARM, "--rungs", "cfl:%r" % cfl,
                      "--window-h", "auto")], arms=True)
    return dict(budget=a.budget, margin_mib=a.margin_mib, max_procs=a.max_procs, poll_s=5, settle_s=20, max_tries=2,
                declared_mib=dict(DECLARED_MIB), tasks=T, job="pec_%s_%s" % (a.phase, "+".join(cases)),
                words="CFL x Peclet sweep, phase %s, labels %s, HERM only" % (a.phase, labs), patches=list(PATCHES),
                labels=labs, cfls=list(PHASES[a.phase]["cfls"]), cap_factor=CAP_FACTOR)


def config(a):
    CG.check_arm(ARM)
    for k in ("out", "work", "code_root", "case_root", "price_root", "write"):
        if not getattr(a, k):
            raise Refused("config: --%s is required" % k.replace("_", "-"))
    if not 0 < a.budget <= 0.90:
        raise Refused("config: budget %g: the sweep keeps >= 10 %% headroom (<= 0.90)" % a.budget)
    cfg = task_config(a)
    os.makedirs(os.path.dirname(os.path.abspath(a.write)), exist_ok=True)
    with open(a.write, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(cfg, indent=1))
    say("config %s: %d tasks (%s) -> %s; patches %s" % (a.phase, len(cfg["tasks"]), cfg["words"], a.write, PATCHES))
    return 0


# ------------------------------------------------------------------------------------------------ import check
IMPORTS = ("nnj", "jax", "ctx16", "e6_core", "e6_scheme", "kcache", "e2_wrapper", "integrators.baseline.rk3",
           "integrators.scheme.rhem3", "integrators.rhs.jaxfluids_heat", "integrators.tools.prices3d",
           "integrators.tools.ledger3d", "integrators.tools.cost3d", "c3d", "spos", "sfc", "foc", "hfa", "s5_run",
           "e17_gpu")


def pool_paths():
    """every imported module file and every parent setup file of the sweep that resolves (realpath, symlinks followed)
    under /orcd/pool"""
    out = []
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and os.path.realpath(f).startswith("/orcd/pool"):
            out.append(f)
    for lab in LABELS:
        try:
            d = ljc.src_dir(lab)
            if os.path.realpath(d).startswith("/orcd/pool"):
                out.append(d)
        except Exception:                                # noqa: BLE001  (a missing parent: setup refuses it)
            pass
    return sorted(set(out))


def importcheck():
    """the standing in-job IMPORT PREFLIGHT: this process imports the real chain of every task (pec -> cgp -> g1s ->
    ltj -> sfc -> foc -> lowq -> hfa, then nnj FIRST, jax, the ctx16 / E6 / E17 operators, rk3, rhem3, the cost tools),
    checks the in-process patches and the g10p preset, and that every integrators / ml3d module comes from the stamped
    tree.  Exit 4 on any failure (the body stops before the scheduler)."""
    import importlib
    bad = []
    ljc._jax()                                           # nnj first, x64 on, S5 code dir on the path
    import ctx16
    ctx16._paths()
    for m in IMPORTS:
        try:
            importlib.import_module(m)
            say("importcheck: OK   %s" % m)
        except Exception as ex:                          # noqa: BLE001
            bad.append("%s: %s: %s" % (m, type(ex).__name__, ex))
            say("importcheck: FAIL %s (%s: %s)" % (m, type(ex).__name__, ex))
    try:
        CG.check_arm(ARM)
        say("importcheck: OK   hfa arm %s = plain Picard, preset %s (stop rule v3)" % (ARM, PRESET))
    except Exception as ex:                              # noqa: BLE001
        bad.append("check_arm: %s" % ex)
    want = ("pec_ljc", "ltj.JOBS['%s']" % JOB)
    if not all(w in PATCHES for w in want) or not getattr(L.Monitor, "_pec", False):
        bad.append("patches not active: %s" % PATCHES)
    n, out = L.tree_check()
    if not n or out:
        bad.append("integrators / ml3d modules outside the stamped tree: %s" % out[:5])
    pool = pool_paths()
    if pool:
        bad.append("modules / inputs resolved under /orcd/pool (13 Nov: pool reads hang): %s" % pool[:5])
    for k in ("LTJ_CASE_ROOT", "FOC_LASTFIELD", "LTJ_MON", "LTJ_DUMP"):
        if os.path.realpath(os.environ.get(k) or "").startswith("/orcd/pool"):
            bad.append("%s is on /orcd/pool (%s): use scratch" % (k, os.environ.get(k)))
    say("importcheck: %d modules from the stamped tree; patches %s" % (n, PATCHES))
    if bad:
        for b in bad:
            say("importcheck: STOP %s" % b)
        return 4
    say("importcheck: ALL OK")
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def resolve_rungs(argv):
    """--rungs cfl:<c>[,cfl:<c>...] -> the step counts of the setup record (ljc's wired registry)"""
    out = list(argv)
    for i, x in enumerate(out[:-1]):
        if x == "--rungs" and out[i + 1].startswith("cfl:"):
            c = L._opt(argv, "--case")
            rec = (ljc._CFG.get(c) or {}).get("rec")
            if rec is None:
                raise Refused("--rungs %s: case %s is not wired (no complete setup record)" % (out[i + 1], c))
            cf = [float(y.split(":", 1)[1]) for y in out[i + 1].split(",")]
            out[i + 1] = ",".join(str(n) for n in ns_for(rec, cf))
    return out


def duplicate_of(argv):
    """--rungs cfl:<c> whose N equals an earlier CFL's in the record -> that CFL (its task runs the shared rung)"""
    r = L._opt(argv, "--rungs") or ""
    if not r.startswith("cfl:") or "," in r:
        return None
    rec = (ljc._CFG.get(L._opt(argv, "--case")) or {}).get("rec") or {}
    k = round(float(r.split(":", 1)[1]), 9)
    row = next((x for x in rec.get("cfl_table") or [] if round(float(x["cfl_target"]), 9) == k), None)
    return None if row is None else row.get("same_rung_as_cfl")


def _ap(argv, spec):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    for k, kw in spec:
        ap.add_argument("--" + k, **kw)
    return ap.parse_args(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else None
    try:
        if cmd == "grid":
            a = _ap(argv, [("phase", dict(default="fill", choices=tuple(PHASES)))])
            ph = PHASES[a.phase]
            for c in CASEDEF:
                for r in ROWS[c]:
                    if r[0] in ph["rows"]:
                        print("%s %s row %d Pi target %.4g trial kappa0 %r%s CFLs %s" % (
                            label_of(c, r[0]), c, r[0], r[1], r[2], " (anchor)" if r[3] else "", ph["cfls"]))
            return 0
        if cmd == "config":
            a = _ap(argv, [("phase", dict(required=True, choices=tuple(PHASES))), ("cases", dict(default="TGV,KH")),
                           ("py", dict(required=True)), ("out", dict(default=None)), ("work", dict(default=None)),
                           ("code-root", dict(default=None)), ("case-root", dict(default=None)),
                           ("price-root", dict(default=None)), ("stock-work", dict(default=None)),
                           ("write", dict(default=None)), ("budget", dict(type=float, default=0.90)),
                           ("margin-mib", dict(type=int, default=2048)), ("max-procs", dict(type=int, default=12)),
                           ("labels", dict(default=None)), ("old-prices", dict(action="store_true"))])
            return config(a)
        if cmd == "importcheck":
            return importcheck()
        if cmd == "report":
            import pec_report as PR
            return PR.main(argv[1:])
        if cmd in ("setup", "prices", "ref", "arms"):
            start_watchdog("%s %s" % (cmd, L._opt(argv, "--case")))
            c = L._opt(argv, "--case")
            if c not in LABELS:
                raise Refused("%s: case %r is not one of %s" % (cmd, c, LABELS))
            if os.environ.get("LTJ_JOB") != JOB:
                raise Refused("%s: LTJ_JOB must be %r (got %r)" % (cmd, JOB, os.environ.get("LTJ_JOB")))
            if cmd == "arms":
                if L._opt(argv, "--arm") != ARM:
                    raise Refused("arms: this sweep runs %s only (HERMES joins as its own job)" % ARM)
                CG.check_arm(ARM)
                L.wire(JOB)                              # ljc.wire of the complete records (idempotent in ltj.main)
                dup = duplicate_of(argv)
                if dup is not None:
                    say("arms %s %s: CFL %s shares its rung with CFL %r (same N): nothing to run, rc 0" % (
                        c, ARM, L._opt(argv, "--rungs"), dup))
                    return 0
                argv = resolve_rungs(argv)
                say("arms %s %s rungs %s: patches %s" % (c, ARM, L._opt(argv, "--rungs"), PATCHES))
            return L.main(argv)
        raise Refused("unknown command %r" % cmd)
    except (Refused, ljc.Refused, CG.Refused, L.Refused, S.Refused, F.Refused, H.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


_patch()

if __name__ == "__main__":
    sys.exit(main())
