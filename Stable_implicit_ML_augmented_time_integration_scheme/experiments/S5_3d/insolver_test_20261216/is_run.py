"""is_run.py -- the in-solver screen's children (one process each).  New file; nothing existing edited.
  child  --arm HERM|LPWs2|Ws0|Ws2 --ckpt-dir D [--check] --out RUN/arm_<ARM> --task herm:<case>:<rung>
         = ht_run.child with the G family bound (is_fam.bind) instead of ht_fam: pa_run.child_herm unchanged (march3,
         start 'ramp1d', saves, rolling checkpoint, resume, hermlocked_rec records), ht_run.bind for the arm (HERM:
         the per-pass recorder only; HERMES: eq_passes.install_corr(N2Corr) + ht_piece.install_piece_corr, then the lock's
         install -> the exit rule B 19 acts on HERMES; gate / fire = hn_inloop.LazyLinCorr ALT 0.4, fire = ht_n2).  The
         three nets are ht_n2.ARMS entries added IN MEMORY (is_spec.NETS: name, arch n2w12, 565 parameters, sha256);
         ht_n2.load's guard (sha256 + arch + parameter count) runs BEFORE anything is built (exit 2 on a wrong file).
  ref    --out RUN/ref --task ref:<case>:h|h2
         SSP-RK3 (pa_run.rk3_stepper's step, unchanged) on the case's lab f from the stored start, h = min(dt_min / 4,
         0.8 sqrt(3) / lambda_max(J(u_start))) (pa's rule; lambda_max by lk_ctx.lambda_max at the start state, 20 power
         iterations as pa's re-measure), n = ceil(tau_last / h) steps of tau_last / n (leg h2: 2 n), lambda re-measured
         every 2000 steps (stop if dt lambda / sqrt 3 > 1, pa's rule).  At every distinct save time tau_s of the case's
         rungs (is_spec.ref_taus): a BRANCH step of size tau_s - tau_k from the main state u_k (one RK3 step, side branch;
         the main march unchanged); a tau_s on the main grid (|tau_s - tau_(k+1)| <= 1e-12) saves the main state.  Files:
         <ref run>/branch/state_tau<key>.npy + branch_index.jsonl; rolling checkpoint (ckpt.npy, every 900 s + on TERM).
  ftime  --ckpt-dir D --run RUN/arm_HERM --case C --out DIR
         the case's f timed ALONE (5 warm-ups, median of 30 blocked calls) and each net's fire on the case's state shape
         (ht_n2.time_fire) -> price per fire in f = t_fire / t_f (net-price-measured rule; ht_run.ftime_cmd's rule)."""
import argparse
import json
import math
import os
import signal
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
HT = os.path.join(S5, "hermes_test_eqs_20261207")
PA = os.path.join(S5, "paper_anchored_herm_20261206")
for _d in (HERE, HT, PA, os.path.join(S5, "eqerr_20261122"), os.path.join(S5, "hermes_night_20261129")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import is_spec as GS  # noqa: E402
import ht_n2 as H  # noqa: E402

LAM_EVERY = 2000
CKPT_S = 900.0
STOP = {"flag": False}


def say(m):
    print("[is_run %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def register_nets():
    for arm, spec in GS.NETS.items():
        old = H.ARMS.get(arm)
        if old is not None and old != spec:
            raise SystemExit("is_run: ht_n2.ARMS[%s] already holds %s" % (arm, old))
        H.ARMS[arm] = dict(spec)


def ckpt_path(ckpt_dir, arm):
    return os.path.join(ckpt_dir, "%s_params_final.pkl" % GS.NETS[arm]["name"])


def child(argv):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--arm", required=True, choices=GS.ARMS)
    p.add_argument("--ckpt-dir", default="")
    p.add_argument("--check", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--task", required=True)
    a = p.parse_args(argv)
    register_nets()
    if a.arm != "HERM":
        H.load(ckpt_path(a.ckpt_dir, a.arm), a.arm)       # guard first (exit 2 on a wrong file)
    import is_fam as F
    F.bind(a.task, a.out)
    import ht_run as HR
    R = HR.bind(a.arm, a.ckpt_dir, a.check)
    d = R.tdir(a.out, a.task)
    rc = R.main(["child", "--out", a.out, "--task", a.task])
    segs = sorted(x for x in os.listdir(d) if x.startswith("seg_")) if os.path.isdir(d) else []
    sd = os.path.join(d, segs[-1]) if segs else d
    HR.STATE["rec"].dump(sd)
    corr = HR.STATE.get("corr")
    info = dict(arm=a.arm, arm_name=GS.ARM_NAMES[a.arm], rc=rc, task=a.task, exit_rule="ON",
                mode=(HR.MODE if a.arm != "HERM" else None), gate=(HR.GATE if a.arm != "HERM" else None),
                layout=HR.STATE.get("layout"), ckpt=(H.ARMS[a.arm] if a.arm in H.ARMS else None),
                fires=(corr.cnt if corr else None), fires_by_kind=(corr.by_kind if corr else None),
                fires_piece_by_depth=(corr.by_depth if corr else None),
                piece_corr=(getattr(HR.STATE.get("sch"), "ht_piece_cnt", None)), check=(corr.chk if corr else None),
                n_pass_rows=len(HR.STATE["rec"].rows), family=F.summary(), utc=time.strftime("%FT%TZ", time.gmtime()))
    with open(os.path.join(sd, "ht_arm.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    if corr is not None:
        with open(os.path.join(sd, "ht_fires.json"), "w") as fh:
            json.dump(corr.fire_log, fh)
    say("child %s %s rc %s fires %s" % (a.arm, a.task, rc, info["fires"]))
    return rc


# ------------------------------------------------------------------------------------------------ the reference legs
def _term(*_a):
    STOP["flag"] = True


def _key(tau):
    return repr(float(tau))


def ref_file(d_leg, tau):
    return os.path.join(d_leg, "branch", "state_tau%s.npy" % _key(tau).replace(".", "p").replace("-", "m"))


def ref(argv):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--out", required=True)
    p.add_argument("--task", required=True)
    a = p.parse_args(argv)
    k, cid, leg = a.task.split(":")
    if k != "ref" or not GS.is_new(cid) or leg not in ("h", "h2"):
        raise SystemExit("is_run ref: %s is not a G reference task" % a.task)
    import is_fam as F
    R = F.bind(a.task, a.out)
    import lk_ctx as LC
    LC.enable_x64()
    import jax
    import jax.numpy as jnp
    signal.signal(signal.SIGTERM, _term)
    d = R.tdir(a.out, a.task)
    os.makedirs(os.path.join(d, "branch"), exist_ok=True)
    if os.path.isfile(os.path.join(d, "end.json")):
        return 0
    cx, U, t, kk, meta, resumed = R._build(a, cid, d)
    taus = GS.ref_taus(cid)
    te = GS.ref_tau_end(cid)
    if os.environ.get("IS_TEST_TEND"):                     # smoke / laptop: a short leg (declared in meta)
        te = float(os.environ["IS_TEST_TEND"])
        taus = [x for x in taus if x <= te] + ([te] if te not in taus else [])
    if not resumed:
        dtmin = min(r[1] for r in GS.g_rungs(cid))
        lam0 = float(LC.lambda_max(cx.ops, U[:5], npower=20))
        h = min(dtmin / 4.0, 0.8 * math.sqrt(3.0) / lam0)
        n = int(math.ceil(te / h - 1e-12)) * (2 if leg == "h2" else 1)
        dt = te / n
        meta.update(leg=leg, dt=dt, dt_repr=repr(dt), n_steps=n, tau_end=te, h_rule=h, lambda_max_start=lam0,
                    dt_min=dtmin, branch_taus=taus, t0_abs=GS.g(cid)["t0"], clock="tau = t - t0",
                    scheme="SSP-RK3 (pa_run.rk3_stepper), %s" % ("h" if leg == "h" else "h/2"),
                    rule="h = min(dt_min / 4, 0.8 sqrt(3) / lambda_max(J(u_start))); n = ceil(tau_end / h) (x 2 for h2); "
                         "branch RK3 steps to every save time of the case's rungs",
                    test_tend=os.environ.get("IS_TEST_TEND"))
        if not all(v <= 1e-12 for v in meta["ic_check"].values()):
            R.wjson(os.path.join(d, "fail.json"), dict(why="start / fingerprint check failed", ic=meta["ic_check"]))
            return 2
        R.wjson(os.path.join(d, "meta.json"), meta)
    dt, n = float(meta["dt"]), int(meta["n_steps"])
    g = float(cx.gas[0])
    step = R.rk3_stepper(jax, jnp, cx, dt, False)
    idx = os.path.join(d, "branch", "branch_index.jsonl")
    done = set()
    for line in (open(idx) if os.path.isfile(idx) else []):
        try:
            r = json.loads(line)
            if r.get("ok"):
                done.add(r["tau_key"])
        except ValueError:
            pass

    def save(tau, V, how, hb):
        f = ref_file(d, tau)
        tmp = f + ".tmp.%d.npy" % os.getpid()
        Vn = np.asarray(V)
        fin = bool(np.all(np.isfinite(Vn)))
        if fin:
            np.save(tmp, Vn)
            os.replace(tmp, f)
            done.add(_key(tau))
        with open(idx, "a") as fh:
            fh.write(json.dumps(dict(tau=tau, tau_key=_key(tau), t_abs=GS.g(cid)["t0"] + tau, how=how, h_branch=hb,
                                     ok=fin, file=os.path.basename(f), **R.diag(jnp, V, g))) + "\n")

    w0, last_ck = time.time(), time.time()
    while kk < n:
        t_prev = kk * dt
        U1 = step(U)
        kk += 1
        t_new = kk * dt
        for tau in taus:
            if _key(tau) in done:
                continue
            if abs(tau - t_new) <= 1e-12 * max(1.0, abs(tau)):
                save(tau, U1, "main grid", 0.0)
            elif t_prev < tau < t_new:
                hb = tau - t_prev
                save(tau, R.rk3_stepper(jax, jnp, cx, hb, False)(U), "branch from tau_k", hb)
        U = U1
        if kk % LAM_EVERY == 0:
            lam = float(LC.lambda_max(cx.ops, U[:5], npower=20))
            with open(os.path.join(d, "lambda.jsonl"), "a") as fh:
                fh.write(json.dumps(dict(k=kk, tau=t_new, lam=lam, cfl=dt * lam / math.sqrt(3.0))) + "\n")
            r = dict(k=kk, tau=t_new, wall=time.time() - w0, **R.diag(jnp, U, g))
            with open(os.path.join(d, "series.jsonl"), "a") as fh:
                fh.write(json.dumps(r) + "\n")
            if dt * lam / math.sqrt(3.0) > 1.0 or not r["admissible"]:
                R.wjson(os.path.join(d, "fail.json"), dict(k=kk, tau=t_new, why="dt lambda_max / sqrt 3 = %.3f > 1 or "
                                                           "inadmissible" % (dt * lam / math.sqrt(3.0)), rec=r))
                return 4
        if STOP["flag"] or time.time() - last_ck > CKPT_S:
            R.save_ckpt(np, d, U, t_new, kk, dict(at="term" if STOP["flag"] else "wall"))
            last_ck = time.time()
            if STOP["flag"]:
                return 75
    jax.block_until_ready(U)
    R.save_ckpt(np, d, U, kk * dt, kk, dict(at="end"))
    miss = [x for x in taus if _key(x) not in done]
    R.wjson(os.path.join(d, "end.json"), dict(rc=0 if not miss else 4, tau=kk * dt, k=kk, missing_taus=miss,
                                              wall_segment_s=time.time() - w0, peak_bytes=R.peak_bytes()))
    return 0 if not miss else 4


# ------------------------------------------------------------------------------------------------ fire price
def ftime(argv):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    register_nets()
    import is_fam as F
    F.bind(None, a.run, a.case)
    import lk_ctx as LC
    LC.enable_x64()
    import jax
    import pa_ctx as X
    import ht_run as HR
    cx = X.make_ctx(a.case, GS.coef_of(a.case))
    u = cx.S.u
    f = jax.jit(lambda v: cx.ops._f(v))
    for _ in range(5):
        jax.block_until_ready(f(u))
    ts = []
    for _ in range(30):
        t0 = time.perf_counter()
        jax.block_until_ready(f(u))
        ts.append(time.perf_counter() - t0)
    tf = float(np.median(ts))
    lay = HR.layout_of(u)
    res = dict(case=a.case, device=str(jax.devices()[0]), shape=list(np.shape(u)), layout=lay, t_f_median_s=tf,
               rule="5 warm-ups, median of 30 blocked calls, alone (ht_run.ftime_cmd's rule)", arms={})
    for arm in GS.NETS:
        P = H.load(ckpt_path(a.ckpt_dir, arm), arm)
        med, _ = H.time_fire(H.fire_fn(P, lay), tuple(np.shape(u)))
        res["arms"][arm] = dict(t_fire_median_s=med, price_f_per_fire=med / tf)
        say("%s %s: fire %.3e s, f %.3e s -> %.3f f per fire" % (a.case, arm, med, tf, med / tf))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "is_price_%s.json" % a.case), "w") as fh:
        json.dump(res, fh, indent=1)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    GS.trace_imports()
    cmds = dict(child=child, ref=ref, ftime=ftime)
    if not argv or argv[0] not in cmds:
        raise SystemExit("is_run: %s" % " | ".join(cmds))
    return cmds[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
