"""p2d.cfb -- P14: c_fb, the cost of one forward + one backward evaluation of NN2 on one record, relative to one
evaluation of f, on the same GPU in the same process (the unit-price convention: a ratio of medians of synchronised
timings, warm-up excluded).

    <jax python> -B -m p2d.cfb --task TASK.json

  f      the case's own f (the production wiring of nof.run: g10p.wire + hfa.wire_case on the configured reference
         record), at the case's start state, jax.block_until_ready after each call
  net    the configured net (the production loader), loss = sum((forward(P, x) - y)^2) on ONE record of the configured
         record set (il_net.x_of: the 26 inputs; the net's target column / target_norm sigma), forward + backward =
         jax.value_and_grad(loss) w.r.t. the parameters, jitted, synchronised
Writes <out>/cfb.json (medians, reps, device, net sha, record path); the P14 stage reads c_fb from it."""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _median_time(fn, reps, warm):
    import jax
    for _ in range(warm):
        jax.block_until_ready(fn())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), ts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    a = ap.parse_args(argv)
    with open(a.task) as fh:
        task = json.load(fh)
    from p2d import config as C
    from p2d import wiring
    import numpy as np
    cfg = C.from_dict(task["config"])
    os.environ.update({k: str(v) for k, v in (cfg.get("solver.env", {}) or {}).items()})
    os.environ.update({k: str(v) for k, v in (task.get("env") or {}).items()})
    wiring.setup_paths(cfg)
    p = cfg.section("protocols.P14.cfb")
    G1 = wiring.mod(cfg, "g10p")
    _L, H = G1.wire()
    import jax
    import jax.numpy as jnp
    ns = argparse.Namespace(out=os.environ["G10P_SRC_OUT"], work=os.environ["G10P_SRC_WORK"],
                            window=cfg.get_int("solver.window_h_rk3"))
    case, _rf, _rrec, _rel = H.wire_case(ns, p["case"])
    u0 = jnp.asarray(case.u0)
    tf, tfs = _median_time(lambda: case.prob.f(u0, float(case.t0)), int(p["reps"]), int(p["warmup"]))
    from p2d import factory as FA
    mods = {r: wiring.mod(cfg, r) for r in ("nzm", "il_net", "models", "features", "nof_core", "rhem3")}
    fac = FA.SchemeFactory(cfg, mods, print)
    net = fac.load_net(p["net"])
    inner = net.__dict__.get("inner", net)
    il_net = mods["il_net"]
    with np.load(p["record_path"], allow_pickle=False) as z:
        sc = json.loads(str(z["_scalars"]))
        zz = {k: z[k] for k in z.files if k != "_scalars"}
    x = il_net.x_of(zz, sc, inner.meta["consts"], p["q_input"], inner.meta["extra_inputs"])
    sig = np.asarray(inner.meta["target_norm"]["sigma"], dtype=np.float32).reshape((-1, 1, 1, 1))
    y = (np.asarray(zz[p["target_column"]], dtype=np.float32) / sig)[None]
    Mo = mods["models"]
    P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in inner.params]
    xj, yj = jnp.asarray(x[None], jnp.float32), jnp.asarray(y, jnp.float32)

    def loss(P_):
        return jnp.sum((Mo.forward(P_, xj, inner.spec, inner.d, inner.form) - yj) ** 2)
    vg = jax.jit(jax.value_and_grad(loss))
    tb, tbs = _median_time(lambda: vg(P), int(p["reps"]), int(p["warmup"]))
    out = dict(c_fb=tb / tf, t_f_median_s=tf, t_fb_median_s=tb, reps=int(p["reps"]), warmup=int(p["warmup"]),
               t_f_all=tfs, t_fb_all=tbs, device=str(jax.devices()[0]), net=p["net"], record=p["record_path"],
               rule="median(fwd+bwd one record) / median(one f), same process, same GPU; wall used ONLY to form the "
                    "price ratio (the unit-price convention), never as a cost",
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    os.makedirs(task["out"], exist_ok=True)
    with open(os.path.join(task["out"], "cfb.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("[p2d.cfb] c_fb = %.4g f (fb %.4g s / f %.4g s)" % (out["c_fb"], tb, tf), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
