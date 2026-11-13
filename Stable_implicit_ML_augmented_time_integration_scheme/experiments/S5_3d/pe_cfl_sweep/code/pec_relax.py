"""pec_relax.py -- ADDITIVE start rule for the high-conduction KH rows (Sanaa 13 Nov, option (b)): instead of the RK3
spin-up from u(0) to t0 = 1.6 (1.19M / 510k steps for rows 5 / 4: the hot layer Th = 4 makes h_RK3 at u(0) tiny), the
row starts from the STORED production KH state (KHr_64, t = 1.6003562338377446, E4 states KHr_64/output/state.npy, sha
79ff9fff..., copied to scratch) and RELAXES under the row's own kappa0 before the window opens.  pec.py / ljc.py are not
edited: pec_relax re-binds pec.pec_setup for the relax labels only (every other label: pec's own setup, unchanged).

Relax rule (recorded in every setup record and table as start_label / start_rule):
  T_relax = min(T_RELAX_MAX, max(T_RELAX_MIN, N_DIFF x a^2 / alpha_max)), a = 0.03 (the KH layer half-width),
  alpha_max = max kappa0 T^3 / (rho c_v) at the stored state under the row's kappa0 -- at least N_DIFF = 3 thermal
  diffusion times of the layer, at least 0.1 (about 3 layer shear times a / dU), at most 0.5; RK3 on the production f
  (ctx16 operators at the row's kappa0, no smooth flux), constant dt = T_relax / ceil(T_relax / h_RK3(state)), guard
  every 100 steps, one overwritten checkpoint, the end state kept (= the start; the case's t0 = 1.6003562338 + T_relax).
kappa0 calibration: pec's rule (trial = the plan's kappa0; Pi(trial) within 10 % of the target -> accepted; else
  k1 = trial Pi(trial) / Pi_target and ONE second relax at k1 from the same stored state; flagged when > 15 % off).
Label (every record, every table row): START_LABEL below.
Env: PEC_KH_START (the stored state .npy on scratch; refused on /orcd/pool), PEC_KH_START_SHA (refused on mismatch),
PEC_RELAX_LABELS (default 'PK4_64,PK5_64').
    python -B pec_relax.py <any pec.py command>      (task entry: installs the patch, then pec.main)"""
import hashlib
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import pec as P  # noqa: E402
import ljc  # noqa: E402

KH_T0 = 1.6003562338377446
KH_START_SHA = "79ff9ffff9645cfa3a291f5137a940640b1ade87987aa6fccb3251bf38a0dbd0"
A_LAYER = 0.03
N_DIFF, T_RELAX_MIN, T_RELAX_MAX = 3.0, 0.1, 0.5
START_LABEL = "start: production KH at t0 = 1.6 + relax under kappa0"
SPIN_LABEL = "start: RK3 spin-up from u(0) to t0 under kappa0"


def relax_labels():
    return [x for x in (os.environ.get("PEC_RELAX_LABELS") or "PK4_64,PK5_64").split(",") if x]


def t_relax_rule(alpha_max):
    raw = N_DIFF * A_LAYER ** 2 / float(alpha_max)
    return min(T_RELAX_MAX, max(T_RELAX_MIN, raw)), raw


def load_start():
    import numpy as np
    p = os.environ.get("PEC_KH_START")
    if not p:
        raise P.Refused("PEC_KH_START (the stored production KH state on scratch) is not set")
    if p.startswith("/orcd/pool") or os.path.realpath(p).startswith("/orcd/pool"):
        raise P.Refused("PEC_KH_START %s is on /orcd/pool (pool reads hang): copy it to scratch" % p)
    want = os.environ.get("PEC_KH_START_SHA") or KH_START_SHA
    got = ljc.sha256_file(p)
    if got != want:
        raise P.Refused("PEC_KH_START sha %s != %s" % (got, want))
    u = np.load(p)
    return u, dict(path=p, sha256=got, t=KH_T0, source="E4 states KHr_64/output/state.npy (production KH, kappa 3e-3)")


def restrict(u, n):
    """DRY only: the stored 64^3 state block-averaged to n^3 (conservative, 64 / n cells per block) so the CPU dry run
    exercises the real relax path on the real stored state"""
    import numpy as np
    a = np.asarray(u, dtype=np.float64)
    f = a.shape[1] // n
    return a.reshape(a.shape[0], n, f, n, f, n, f).mean(axis=(2, 4, 6))


def _relax(root, label, cx_state, kappa, T_relax, dry=False):
    """RK3 on the production f from the stored state for T_relax at a constant dt <= h_RK3(state); guard, one
    overwritten checkpoint (deleted at the end), the end state kept and reused on a key match"""
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.baseline import rk3 as RK
    h0 = float(cx_state.S.h_rk3)
    n = int(math.ceil(T_relax / h0 - 1e-9))
    dt = T_relax / n
    if dry:
        step = RK.make_rk3(cx_state.ops._f, jit=jax.jit)
        u = cx_state.S.u
        for _ in range(P.DRY_SPIN_STEPS):
            u = step(u, dt)
        jax.block_until_ready(u)
        return u, dict(kappa=float(kappa), n=n, dt=dt, h_rk3_state=h0, T_relax=T_relax, t_from=KH_T0,
                       t_to=KH_T0 + P.DRY_SPIN_STEPS * dt, dry_steps=P.DRY_SPIN_STEPS, reused=False,
                       rule="DRY: %d RK3 steps of the relax" % P.DRY_SPIN_STEPS)
    sd = os.path.join(ljc.case_dir(root, label), "relax", "k%r" % float(kappa))
    os.makedirs(sd, exist_ok=True)
    key = dict(kappa_repr=repr(float(kappa)), n=n, dt_repr=repr(dt), T_relax_repr=repr(T_relax),
               start_sha=KH_START_SHA, case_sha256=hashlib.sha256(json.dumps(cx_state.S.case, sort_keys=True)
                                                                   .encode()).hexdigest())
    pj, pu = os.path.join(sd, "ckpt.json"), os.path.join(sd, "ckpt.npy")
    fj, fu = os.path.join(sd, "final.json"), os.path.join(sd, "final.npy")
    if os.path.exists(fj) and os.path.exists(fu):
        try:
            fin = json.load(open(fj, encoding="utf-8"))
            if fin.get("key") == key and ljc.sha256_file(fu) == fin.get("sha256"):
                return jnp.asarray(np.load(fu)), dict(fin["info"], reused=True)
        except (OSError, ValueError, KeyError):
            pass
    k0, u = 0, cx_state.S.u
    if os.path.exists(pj) and os.path.exists(pu):
        try:
            ck = json.load(open(pj, encoding="utf-8"))
            if ck.get("key") == key and ljc.sha256_file(pu) == ck.get("sha256"):
                k0, u = int(ck["k"]), jnp.asarray(np.load(pu))
        except (OSError, ValueError, KeyError):
            k0, u = 0, cx_state.S.u
    step = RK.make_rk3(cx_state.ops._f, jit=jax.jit)
    clean, kc, t1 = u, k0, time.perf_counter()
    for k in range(k0 + 1, n + 1):
        u = step(u, dt)
        if k % P.GUARD_EVERY == 0 or k == n:
            P.beat("relax %s step %d / %d" % (label, k, n))
            if not bool(jnp.all(jnp.isfinite(u))):
                np.save(os.path.join(sd, "last_clean_step%07d.npy" % kc), np.asarray(clean))
                np.save(os.path.join(sd, "first_bad_step%07d.npy" % k), np.asarray(u))
                raise P.Refused("%s relax kappa %r: non-finite at step %d" % (label, kappa, k))
            clean, kc = u, k
        if k % P.CKPT_EVERY == 0 and k < n:
            np.save(pu + ".tmp.npy", np.asarray(u))
            os.replace(pu + ".tmp.npy", pu)
            ljc.wjson(pj, dict(key=key, k=k, sha256=ljc.sha256_file(pu)))
    jax.block_until_ready(u)
    info = dict(kappa=float(kappa), n=n, dt=dt, h_rk3_state=h0, T_relax=T_relax, t_from=KH_T0, t_to=KH_T0 + T_relax,
                resumed_from=k0, wall_s=time.perf_counter() - t1, dir=sd, reused=False,
                rule="RK3 on the production f from the stored KH state, constant dt = T_relax / ceil(T_relax / h_RK3)")
    np.save(fu + ".tmp.npy", np.asarray(u))
    os.replace(fu + ".tmp.npy", fu)
    ljc.wjson(fj, dict(key=key, sha256=ljc.sha256_file(fu), info=info))
    for x in (pu, pj):
        if os.path.exists(x):
            os.remove(x)
    return u, info


def relax_setup(label, root):
    """pec.pec_setup's record, with the start = stored production KH state + relax under kappa0"""
    dry = os.environ.get(P.DRY_ENV) == "1"
    if not dry and ljc.record_complete(root, label):
        P.say("setup %s: complete record exists, skip" % label)
        return 0
    t1 = time.perf_counter()
    ljc._jax()
    n_grid = P.dry_grid(dry)
    ljc.N_GRID = n_grid
    import jax.numpy as jnp
    case, rw = P.row_of(label)
    if case != "KH":
        raise P.Refused("relax start is for KH rows only (%s)" % label)
    cd = P.CASEDEF[case]
    parent, num, src = ljc.load_src(label)
    u_st, st_info = load_start()
    if n_grid != u_st.shape[1]:
        u_st = restrict(u_st, n_grid)
        st_info["dry_restricted_to"] = n_grid
    ljc.check_start(u_st, label + " stored production KH state")

    def run(kappa, sub):
        cx0, files, _ = P._ctx(root, label, case, parent, num, kappa, os.path.join(sub, "k%r" % kappa))
        cx_s = ljc._ctx_at(cx0, jnp.asarray(u_st), KH_T0)              # operators + h_RK3 at the stored state
        am = ljc._kappa_max_cv(u_st, kappa)
        T_relax, raw = t_relax_rule(am)
        u, info = _relax(root, label, cx_s, kappa, T_relax, dry=dry)
        info.update(alpha_max_at_stored_state=am, T_relax_raw=raw, T_relax_rule="min(%g, max(%g, %g a^2 / alpha_max)), "
                    "a = %g" % (T_RELAX_MAX, T_RELAX_MIN, N_DIFF, A_LAYER))
        t_state = info["t_to"]
        cx2 = ljc._ctx_at(cx0, u, t_state)
        return cx0, cx2, files, u, info, t_state, P._measure(case, cx2, u)

    def band(k):
        if dry and not (cd["k_lo"] <= k <= cd["k_hi"]):
            return min(max(k, cd["k_lo"]), cd["k_hi"])
        if not (cd["k_lo"] <= k <= cd["k_hi"]):
            raise P.Refused("%s: kappa %r outside [%g, %g]" % (label, k, cd["k_lo"], cd["k_hi"]))
        return k
    kt = band(float(rw["kappa_trial"]))
    cx0, cx2, files, u, info, t_state, m = run(kt, "relax_calib")
    cal = dict(anchor=False, pi_target=rw["pi_target"], kappa_trial=kt, pi_trial=m["pi"], measured_trial=m,
               rule=P.RULE_WORDS["kappa0"] + " (relax start: each trial relaxes from the stored state)")
    ok, k1 = P.calibrate_step(kt, m["pi"], rw["pi_target"])
    cal["k1"] = k1
    kap, trial_info = kt, info
    if dry and os.environ.get("PEC_DRY_FORCE_K1") == "1":
        ok = False
        cal["dry_forced_k1"] = True
    if ok:
        cal.update(accepted="trial", second_relax=False)
    else:
        kap = band(k1)
        cx0, cx2, files, u, info, t_state, m = run(kap, "relax_calib")
        cal.update(accepted="k1", second_relax=True)
    ljc.check_start(u, label + " relaxed start")
    h = float(cx2.S.h_rk3)
    T = float(cd["T_phys"])
    W = P.round_half_up(T / h)
    Tw = W * h
    table = P.rung_rows(Tw, h, m["acfl_per_dt"], m["kappa_max_cv"], m["dx"])
    dev = abs(m["pi"] / rw["pi_target"] - 1.0)
    cal.update(pi_final=m["pi"], pi_rel_dev=dev, flagged=dev > P.PI_FLAG)
    words = cd["words"] % kap + "; " + START_LABEL
    P.say("%s: %s; kappa0 %r (%s), Pi %.4g (target %.4g), T_relax %.4g (%d RK3 steps), h_RK3 %.6g, W %d" % (
        label, START_LABEL, kap, cal["accepted"], m["pi"], rw["pi_target"], info["T_relax"], info["n"], h, W))
    rec = dict(label=label, case_family=case, row=rw["row"], words=words, kappa0=kap, kappa0_repr=repr(kap),
               kappa_parent=parent["material_properties"]["transport"]["thermal_conductivity"]["value"],
               kappa_calibration=cal, h_rk3=h, h_rk3_repr=repr(h), lambda_max=float(cx2.lambda_max), window=W,
               T_window=Tw, T_phys=T, rungs=P.unique_ns(table), cfl_table=table, rung_table=table, t0=t_state,
               smax_start=m["smax"], acfl_per_dt=m["acfl_per_dt"], dx=m["dx"], kappa_max_cv_start=m["kappa_max_cv"],
               pi_start=m["pi"], peclet_start=P.peclets(case, m["kappa_max_cv"], m["dx"]),
               stiffness_start=ljc._stiffness(cx2, u, m["acfl_per_dt"]), spinup=info, trial_spinup=trial_info,
               start_label=START_LABEL, start_state=st_info,
               ic_checks=dict(start=ljc.check_start(u, label + " relaxed start")),
               setup=dict(files=files, parent=src, recon=cx0.recon_info), start_rule=ljc.START_RULE,
               rules=dict(P.RULE_WORDS, start=START_LABEL + ": " + info["rule"] + "; " + info["T_relax_rule"],
                          case="the parent setup verbatim except the conductivity coefficient"),
               velocity=cd["velocity"])
    rec.update(ljc._prov(t1))
    if dry:
        rec.update(complete=False, dry=True)
        ljc.wjson(ljc.record_path(root, label, dry=True), rec)
        P.say("setup %s DRY (relax start): all checks passed; %s" % (label, ljc.record_path(root, label, dry=True)))
        return 0
    rec["start"] = ljc._save_start(root, label, u)
    rec.update(complete=True, dry=False)
    ljc.wjson(ljc.record_path(root, label), rec)
    P.say("setup %s: complete, %s" % (label, ljc.record_path(root, label)))
    return 0


_ORIG = {}


def install():
    if "pec_setup" not in _ORIG:
        _ORIG["pec_setup"] = P.pec_setup

        def pec_setup_x(label, root):
            if label in relax_labels():
                return relax_setup(label, root)
            return _ORIG["pec_setup"](label, root)
        P.pec_setup = pec_setup_x
        P.PATCHES.append("pec_relax: %s start from the stored production KH state + relax" % relax_labels())


if __name__ == "__main__":
    install()
    sys.exit(P.main())
