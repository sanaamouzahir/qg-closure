"""jx_rhsgate.py -- the GPU gate of the positivity counter (order 22 Nov), the job's FIRST GPU step (before S0 and any
spin-up).  jx_poscount re-states the production right-hand side to keep JAX-Fluids' positivity counts; this gate proves,
on one real state per Pr case (u(0) of the case's own context, JAX-Fluids' HIT initializer), that the re-stated f is the
production f bit for bit under every transform the stack uses, and not slower than MAX_RATIO.
Two independent code paths: the ORIGINAL f = the residual object's own method E2Residual.f (e2_wrapper, as built by
ctx16 / ljc with no wrapper installed: this process runs without JX_POSCOUNT_DIR) and the WRAPPED f =
jx_poscount.counted_f(R, mode).  Checks per (case, mode):
  f       jit(f)(u)                                       bit-identical
  jvp     jit(jvp(f))(u; v)                               bit-identical  (the exact tangent J v: L apply, passes)
  hvp     jit(jvp(jvp(f)))(u; v, w)                       bit-identical  (Prob3D's nested-JVP Hessian product)
  vmap    jit(vmap(f))([u, u + 1e-3 v])                   bit-identical, ONLY where the original f itself vmaps (else n/a)
  time    median wall of N_REP calls (device-synced, after a compile call): wrapped / original <= MAX_RATIO for f, jvp
  count   mode 'all': the counter recorded >= 1 evaluation per call; mode 'plain': jvp calls add none
Verdict: mode 'all' when every case passes it; else mode 'plain' (the counter only in plain f calls; the tangents run the
original f) when every case passes that; else FAIL (the job stops before any build).  -> OUT/checks/rhs_identity.json
    <jax py> -B jx_entry.py jx_rhsgate.py --config CFG --inputs DIR --out RUN
Exit 0 pass (mode chosen); 7 fail."""
import argparse
import json
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(1, CODE)
MAX_RATIO = 1.5
N_REP = 7
CHECKS = ("f", "jvp", "hvp", "vmap")
OPTIONAL = ("hvp", "vmap")                     # n/a when the ORIGINAL f fails them (Prob3D falls back to FD for hvp)


def say(m):
    print("[jx_rhsgate %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def mode_ok(r, max_ratio=MAX_RATIO):
    """pure: (ok, why) of one (case, mode) result record"""
    if r is None:
        return False, "no result"
    if r.get("error"):
        return False, "error: %s" % r["error"][:200]
    why = []
    for k in CHECKS:
        v = r.get(k + "_equal")
        if k in OPTIONAL and v is None and r.get(k + "_orig_supported") is False:
            continue                                     # the production f itself does not support it: nothing to compare
        if v is not True:
            why.append("%s not bit-identical (%s)" % (k, v))
    for k in ("f", "jvp"):
        rat = r.get("ratio_" + k)
        if rat is None or not (rat <= max_ratio):
            why.append("%s wrapped / original = %s > %g" % (k, rat, max_ratio))
    if not r.get("count_ok"):
        why.append("counter did not record as expected (%s)" % r.get("count_note"))
    return (not why), "; ".join(why)


def verdict(results, max_ratio=MAX_RATIO):
    """pure: results {case: {mode: record}} -> dict(ok, mode, per-case reasons)"""
    out = dict(max_ratio=max_ratio, per_case={})
    chosen = None
    for mode in ("all", "plain"):
        oks = {c: mode_ok((v or {}).get(mode), max_ratio) for c, v in results.items()}
        out["per_case"][mode] = {c: dict(ok=o, why=w) for c, (o, w) in oks.items()}
        if results and all(o for o, _w in oks.values()):
            chosen = mode
            break
    out.update(ok=chosen is not None, mode=chosen,
               rule=("mode 'all' if every case passes it, else 'plain' (counter only in plain f calls; jvp paths run the "
                     "original f) if every case passes that, else FAIL"))
    return out


def run_case(label, cfg, inputs, root, nrep):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import jx_case as JC
    import cs_case as CC
    import ljc
    import jx_poscount as PC
    pr = JC.pr_of(label, cfg)
    d = os.path.join(root, label, "setup")
    case, num, _ch = JC.hit_setup(cfg, pr, label, os.path.join(d, "results"), inputs)
    ljc.write_setup_files(d, case, num)
    cx = ljc._make_ctx(label + "_gate", d, CC.FAMILY, "gate %s" % label, heater=False)
    R = cx.ops.RC
    if getattr(R.f, "__func__", None) is None:
        raise RuntimeError("the residual's f is not the class method (a wrapper is installed): the gate needs the "
                           "original")
    u = cx.S.u
    rng = np.random.default_rng(7)
    sc = jnp.asarray(np.abs(np.asarray(u)).reshape(5, -1).max(axis=1)).reshape(5, 1, 1, 1)
    v = jnp.asarray(rng.standard_normal(u.shape)) * 1e-3 * sc
    w = jnp.asarray(rng.standard_normal(u.shape)) * 1e-3 * sc
    U2 = jnp.stack([u, u + v])

    def progs(f):
        return dict(f=jax.jit(f), jvp=jax.jit(lambda a, b: jax.jvp(f, (a,), (b,))[1]),
                    hvp=jax.jit(lambda a, b, c: jax.jvp(lambda x: jax.jvp(f, (x,), (b,))[1], (a,), (c,))[1]),
                    vmap=jax.jit(jax.vmap(f)))

    def call(P, k):
        return {"f": lambda: P["f"](u), "jvp": lambda: P["jvp"](u, v), "hvp": lambda: P["hvp"](u, v, w),
                "vmap": lambda: P["vmap"](U2)}[k]()

    def med(fn):
        jax.block_until_ready(fn())
        ts = []
        for _ in range(nrep):
            t1 = time.perf_counter()
            jax.block_until_ready(fn())
            ts.append(time.perf_counter() - t1)
        return sorted(ts)[len(ts) // 2]
    P0 = progs(R.f)
    base = {}
    sup = {}
    for k in CHECKS:
        try:
            base[k] = np.asarray(jax.block_until_ready(call(P0, k)))
            sup[k] = True
        except Exception as ex:                                 # noqa: BLE001
            if k not in OPTIONAL:
                raise
            sup[k], base[k] = False, None
            say("%s: the ORIGINAL f does not support %s (%s): check n/a" % (label, k, str(ex)[:160]))
    t0 = dict(f=med(lambda: call(P0, "f")), jvp=med(lambda: call(P0, "jvp")))
    res = {}
    for mode in ("all", "plain"):
        r = dict(t_orig_f=t0["f"], t_orig_jvp=t0["jvp"], **{k + "_orig_supported": sup[k] for k in OPTIONAL})
        try:
            Pw = progs(PC.counted_f(R, mode))
            for k in CHECKS:
                if not sup[k]:
                    r[k + "_equal"] = None
                    continue
                x = np.asarray(jax.block_until_ready(call(Pw, k)))
                r[k + "_equal"] = bool(x.shape == base[k].shape and np.array_equal(x, base[k], equal_nan=True))
                if not r[k + "_equal"]:
                    r[k + "_max_abs_diff"] = float(np.nanmax(np.abs(x - base[k])))
            r["t_wrap_f"] = med(lambda: call(Pw, "f"))
            r["t_wrap_jvp"] = med(lambda: call(Pw, "jvp"))
            r["ratio_f"] = r["t_wrap_f"] / r["t_orig_f"]
            r["ratio_jvp"] = r["t_wrap_jvp"] / r["t_orig_jvp"]
            c0 = PC.BOX["calls"]
            jax.block_until_ready(call(Pw, "f"))
            c1 = PC.BOX["calls"]
            jax.block_until_ready(call(Pw, "jvp"))
            c2 = PC.BOX["calls"]
            r["count_f_calls"], r["count_jvp_calls"] = c1 - c0, c2 - c1
            if mode == "all":
                r["count_ok"] = (c1 - c0) >= 1 and (c2 - c1) >= 1
            else:
                r["count_ok"] = (c1 - c0) >= 1 and (c2 - c1) == 0
            r["count_note"] = "f call recorded %d, jvp call recorded %d" % (c1 - c0, c2 - c1)
        except Exception as ex:                                 # noqa: BLE001
            r["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:600])
            r["traceback"] = traceback.format_exc()[-2000:]
        res[mode] = r
        say("%s mode %s: %s" % (label, mode, {k: r.get(k) for k in ("f_equal", "jvp_equal", "hvp_equal",
                                                                     "vmap_equal", "ratio_f", "ratio_jvp", "count_ok",
                                                                     "error")}))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-rep", type=int, default=N_REP)
    a = ap.parse_args(argv)
    import jx_case as JC
    if os.environ.get("JX_POSCOUNT_DIR"):
        raise SystemExit("jx_rhsgate: JX_POSCOUNT_DIR is set: the ORIGINAL f would be wrapped (refused)")
    cfg = JC.load_cfg(a.config)
    JC.register(cfg)
    import cs_case as CC
    import ljc
    CC._stack()
    jax = ljc._jax()
    root = os.path.join(a.out, "gate")
    results, errors = {}, {}
    for lab in JC.labels(cfg):
        try:
            results[lab] = run_case(lab, cfg, a.inputs, root, a.n_rep)
        except Exception as ex:                                 # noqa: BLE001
            errors[lab] = "%s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc()[-1500:])
            results[lab] = {}
            say("%s: gate case FAILED %s" % (lab, errors[lab][:300]))
    v = verdict(results)
    rec = dict(v, results=results, errors=errors, jax=jax.__version__, device=str(jax.devices()[0]),
               job=os.environ.get("SLURM_JOB_ID"), utc=time.strftime("%FT%TZ", time.gmtime()), n_rep=a.n_rep,
               doc=__doc__.split("\n\n")[0])
    p = os.path.join(a.out, "checks", "rhs_identity.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    say("gate: %s (mode %s) -> %s" % ("PASS" if v["ok"] else "FAIL", v["mode"], p))
    return 0 if v["ok"] else 7


if __name__ == "__main__":
    sys.exit(main())
