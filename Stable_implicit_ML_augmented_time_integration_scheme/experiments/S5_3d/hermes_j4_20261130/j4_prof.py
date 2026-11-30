"""j4_prof.py -- the card profile of TO_LANE_024 section 3 (the question of TO_LANE_022 section 3: forward + backward of
N2 costs 117 ms per record in J4a's F1 against 0.71 ms per forward in task P).  An ADD-ON: it never stops a job (the
slurm line runs it under `timeout` and ignores its failure), it imports NOTHING of the solver (no hn_inloop, no
integrators, no hermlocked: only j4_common / j4_data / j4_model / j4_train / j4_taskp of this folder, which are numpy
at import, and ml3d.g7.models, the network), and it reads no record: synthetic float32 64^3 records.

What is timed, each with blocked calls, 5 warm-ups, then the median of 30 (hn_inloop.time_lin's rule; fewer calls when
30 would take longer than --item-budget seconds, at least 5, SAID in the row: n, capped):
  P      task P's own N2 forward call (j4_taskp.timing's: jit(ml3d.g7.models.forward), spec dil2t_w8 26 -> 5, float32
         parameters and input, timed by j4_taskp.med itself), batch 1 and batch 5                 -> the cross-check
  A-T0   (N2 alone) and B_s0 (LIN + N2, the stored W x as the job reads it; batch 5 also with W x computed in the
         step), batch 1 and batch 5, THE TRAINER'S OWN FUNCTIONS:
           (i)   N2 forward alone           jit(j4_model.n2_apply)
           (ii)  forward + loss             jit(loss_fn)
           (iii) value and gradient         jit(jax.value_and_grad(loss_fn))     (F1's g_fn)
           (iv)  one whole step             step_fn (value_and_grad + Adam in one jit), the state carried
           (iv') (iv) as the loop does it   dev(host batch) + step_fn + float(loss)
         corr / loss_fn / adam / step_fn are closures inside j4_train.main(): their source text is cut out of
         j4_train.py verbatim (from 'def corr(params, bt):' to 'def dev(h):') and executed with the same names in
         scope; no line of them is retyped.  The batch is built by j4_model.Batcher.host on a synthetic store.  x64 is
         set as the trainer sets it (jax.config.update('jax_enable_x64', True), j4_train.main).
Peak device memory: every configuration (training, batch) runs in ITS OWN process, so the peak is its own; inside a
configuration the peak is read after each item (cumulative within that process: (i) <= (ii) <= (iii) <= (iv)).
Time: --deadline seconds in all (default 480; the slurm line's timeout is 600): a configuration that cannot start
before the deadline is skipped and NAMED; the JSON is rewritten after every configuration, so a kill leaves what is done.
    python j4_prof.py --out DONE/prof_card.json [--n 64] [--reps 30] [--warm 5] [--item-budget 8] [--deadline 480]"""
import argparse
import hashlib
import os
import subprocess
import sys
import textwrap
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402  (numpy only)

# key, training (None = task P), batch, stored W x
CONFIGS = (("P_b1", None, 1, False), ("P_b5", None, 5, False), ("A-T0_b5", "A-T0", 5, False), ("A-T0_b1", "A-T0", 1, False),
           ("B_s0_wx_b5", "B_s0", 5, True), ("B_s0_wx_b1", "B_s0", 1, True), ("B_s0_lin_b5", "B_s0", 5, False))
ITEMS = ("i", "ii", "iii", "iv", "iv_loop")
WHAT = dict(P="task P's N2 forward call (j4_taskp.timing's, j4_taskp.med)", i="(i) N2 forward alone, jit(j4_model.n2_apply)",
            ii="(ii) forward + loss, jit(loss_fn)", iii="(iii) value and gradient, jit(jax.value_and_grad(loss_fn))",
            iv="(iv) one whole step, step_fn (value_and_grad + Adam in one jit)",
            iv_loop="(iv') dev(host batch) + step_fn + float(loss), as the training loop")
SOLVER = ("hn_inloop", "integrators", "hl_job", "hl_job8", "hl_job10", "hl_driver", "eq_passes", "nof_core", "cs", "cs9",
          "j4_sx", "j4_sq", "j4_sc", "j4_hyb", "v2_rec", "v2_unroll", "v2_stageb")
F1_REF = dict(A_T0_fwd_bwd_batch5_s=0.584, taskP_N2_forward_one_state_ms=0.71,
              source="FROM_LANE_020 (J4a F1), task P (taskp_timing.json)")


def say(m):
    print("[j4_prof %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def solver_modules():
    return sorted(m for m in sys.modules if m.split(".")[0] in SOLVER)


def med(f, warm, reps, budget, block):
    """blocked calls: `warm` warm-ups (the first one holds the compilation), then the median of `reps`; fewer (at least
    5) when `reps` calls would take longer than `budget` seconds"""
    t0 = time.perf_counter()
    block(f())
    first = time.perf_counter() - t0
    tw = []
    for _ in range(max(warm - 1, 0)):
        t0 = time.perf_counter()
        block(f())
        tw.append(time.perf_counter() - t0)
    est = float(np.median(tw)) if tw else first
    n = reps if est * reps <= budget else max(min(5, reps), int(budget / est))
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        block(f())
        ts.append(time.perf_counter() - t0)
    return dict(median_s=float(np.median(ts)), min_s=float(np.min(ts)), max_s=float(np.max(ts)), n=n, warm=warm,
                capped=n < reps, first_call_s=first)


class FakeStore(object):
    """fetch -> (x19 float32, t float64) as hn_data.fetch / j4_data.ShmStore.fetch return them; wx float32 or None"""

    def __init__(self, rng, n, nrec, with_wx):
        self.kind = "shm" if with_wx else "memmap"
        self.with_wx = with_wx
        self.x = (0.5 * rng.standard_normal((nrec, 19, n, n, n))).astype(np.float32)
        self.t = (0.3 * rng.standard_normal((nrec, 5, n, n, n))).astype(np.float64)
        self.w_ = (0.3 * rng.standard_normal((nrec, 5, n, n, n))).astype(np.float32)

    def fetch(self, recs):
        return (np.stack([np.asarray(self.x[r["row"]], np.float32) for r in recs]),
                np.stack([np.asarray(self.t[r["row"]], np.float64) for r in recs]))

    def wx(self, key, recs):
        return np.stack([np.asarray(self.w_[r["row"]], np.float32) for r in recs]) if self.with_wx else None


def synth_recs(cases, n, rng):
    return [dict(rid="syn%d" % i, case=c, N=n, step=1 + i, k=2, set="fit", iteration="first", row=i, q_k=0.5 + 0.05 * i,
                 qhat=0.6, ne=1.0, nd=2.0 + i, ncell=float(n ** 3), sd=rng.uniform(0.5, 2.0, 5), w=rng.uniform(0.5, 2.0, 5),
                 ss=rng.uniform(0.5, 2.0, 5) * n ** 3, c4=rng.standard_normal(4), e3=rng.standard_normal(3))
            for i, c in enumerate(cases)]


META = dict(consts=(np.zeros(4), np.ones(4)), extra_inputs=dict(mu=np.zeros(3), sd=np.ones(3)),
            target_norm=dict(sigma=np.full(5, 0.3)))


def trainer_block():
    """the text of j4_train.main's closures corr / loss_fn / adam / step_fn / r_fn, verbatim"""
    src = open(os.path.join(CODE, "j4_train.py")).read()
    i0, i1 = src.index("    def corr(params, bt):"), src.index("    def dev(h):")
    blk = textwrap.dedent(src[i0:i1])
    for need in ("def corr(", "def loss_fn(", "def adam(", "def step_fn(", "jax.value_and_grad(loss_fn)"):
        if need not in blk:
            raise RuntimeError("j4_prof: %r is not in the trainer's closure block" % need)
    return blk, hashlib.sha256(blk.encode()).hexdigest(), hashlib.sha256(src.encode()).hexdigest()


def _dtypes(tree, out=None):
    out = set() if out is None else out
    if isinstance(tree, dict):
        for v in tree.values():
            _dtypes(v, out)
    elif isinstance(tree, (list, tuple)):
        for v in tree:
            _dtypes(v, out)
    else:
        out.add(str(getattr(tree, "dtype", type(tree).__name__)))
    return out


def _walk(jaxpr, acc):
    for v in list(jaxpr.invars) + list(jaxpr.constvars):
        acc.append(str(v.aval.dtype))
    for e in jaxpr.eqns:
        for v in e.outvars:
            acc.append(str(v.aval.dtype))
        for q in e.params.values():
            for s in (q if isinstance(q, (list, tuple)) else [q]):
                if hasattr(s, "eqns"):
                    _walk(s, acc)
                elif hasattr(s, "jaxpr") and hasattr(s.jaxpr, "eqns"):
                    _walk(s.jaxpr, acc)


def child(a):
    """one configuration in its own process (its own peak device memory); the part file is rewritten after each item"""
    import j4_model as M                                 # the trainer's order: numpy modules first, jax after
    import j4_train as JT
    import j4_taskp as TP
    if "jax" in sys.modules:
        raise RuntimeError("j4_prof: jax was imported before the trainer's modules")
    import jax
    jax.config.update("jax_enable_x64", True)            # j4_train.main / j4_taskp.timing
    import jax.numpy as jnp
    from ml3d.g7 import models as Mo
    key, name, B, with_wx = [c for c in CONFIGS if c[0] == a.config][0]
    n = int(a.n)
    dev0 = jax.devices()[0]

    def peak():
        try:
            return int(dev0.memory_stats().get("peak_bytes_in_use", 0))
        except Exception:                                # noqa: BLE001  (CPU backend: no statistics)
            return None

    part = dict(config=key, training=name or "task P", batch=B, grid=n, device=str(dev0), jax=jax.__version__,
                x64=bool(jax.config.jax_enable_x64), rows=[], done=False)

    def add(item, r, **kw):
        r.update(config=key, training=name or "task P", batch=B, item=item, what=WHAT[item if name else "P"],
                 per_record_ms=1e3 * r["median_s"] / B, peak_device_bytes=peak(), **kw)
        part["rows"].append(r)
        JC.wjson(a.part, part)
        say("%s %s: median %.3f ms (%d calls%s), peak %s" % (key, item, 1e3 * r["median_s"], r["n"],
                                                             ", CAPPED" if r["capped"] else "", r["peak_device_bytes"]))

    rng = np.random.default_rng(0)
    if name is None:                                     # ---- task P's call, timed by task P's own function
        spec = Mo.layer_spec("dil2t_w8", 26, 5)
        P = [(jnp.asarray(W_, jnp.float32), jnp.asarray(b_, jnp.float32)) for W_, b_ in Mo.init_params(spec, 3, 0, "sep")]
        x = jnp.asarray(rng.normal(size=(B, 26, n, n, n)), jnp.float32)
        fn = jax.jit(lambda P_, x_: Mo.forward(P_, x_, spec, 3, "sep"))
        t = TP.med(lambda: fn(P, x), a.warm, a.reps)
        add("i", dict(median_s=t, n=a.reps, warm=a.warm, capped=False, timed_by="j4_taskp.med"),
            dtypes=dict(params=sorted(_dtypes(P)), x=str(x.dtype), out=str(fn(P, x).dtype)))
    else:                                                # ---- the trainer's own functions
        cfg = dict(M.TRAININGS[name])
        blk, bsha, fsha = trainer_block()
        recs = synth_recs(cfg["fit"], n, np.random.default_rng(1))[:B]
        store = FakeStore(rng, n, len(recs), with_wx)
        sigN = M.sigma_n(cfg, recs, META)
        if cfg["net"] == "LIN+N2":
            offs = [(-1 if ax is None else int(ax), int(o)) for ax, o in JC.TG.offsets()]   # LIN5's 19 offsets
            Wl, sigL = 0.05 * rng.standard_normal((5, 10 * len(offs))), np.full(5, 0.9)
        else:
            Wl, sigL, offs = np.zeros((5, 190)), np.ones(5), []                              # j4_train.main
        Bt = M.Batcher(cfg, store, META, sigN, sigL, 1.0, use_wx=True)
        Wl_j = jnp.asarray(Wl, jnp.float32)
        train_w = cfg["net"] == "LIN+N2" and not cfg["w_frozen"]
        ns = dict(jax=jax, jnp=jnp, M=M, cfg=cfg, Wl_j=Wl_j, offs=offs, train_w=train_w)
        exec(compile(blk, "j4_train.py[main closures]", "exec"), ns)
        loss_fn, step_fn = ns["loss_fn"], ns["step_fn"]

        def dev(h_):                                     # j4_train.main's dev
            return {k: jnp.asarray(v_) for k, v_ in h_.items()}

        params = jax.tree_util.tree_map(jnp.asarray, dict(P=M.init_n2(cfg)))
        m = jax.tree_util.tree_map(jnp.zeros_like, params)
        v = jax.tree_util.tree_map(jnp.zeros_like, params)
        h = Bt.host(recs)
        bt = dev(h)
        f_i = jax.jit(lambda P_, x_: M.n2_apply(cfg, P_, x_))
        f_ii = jax.jit(loss_fn)
        f_iii = jax.jit(jax.value_and_grad(loss_fn))
        S = dict(p=params, m=m, v=v, k=0)

        def one_step(b_):
            S["k"] += 1
            S["p"], S["m"], S["v"], L_ = step_fn(S["p"], S["m"], S["v"], jnp.asarray(float(S["k"]), jnp.float32),
                                                 jnp.asarray(JT.lr_at(S["k"] - 1, cfg["cos"]), jnp.float32), b_)
            return S["p"], L_

        def loop_step():
            p_, L_ = one_step(dev(h))
            float(L_)
            return p_

        acc = []
        try:
            _walk(jax.make_jaxpr(step_fn)(params, m, v, jnp.asarray(1.0, jnp.float32), jnp.asarray(1e-3, jnp.float32),
                                          bt).jaxpr, acc)
        except Exception as ex:                          # noqa: BLE001  (a report item only)
            acc = ["trace raised %s" % type(ex).__name__]
        part.update(net=cfg["net"], loss=cfg["loss"], spec=M.spec_of(cfg), stored_wx="wx" in h,
                    trainer_closures_sha256=bsha, j4_train_sha256=fsha,
                    dtypes=dict(params=sorted(_dtypes(params)), host_batch={k: str(x_.dtype) for k, x_ in h.items()},
                                device_batch={k: str(x_.dtype) for k, x_ in bt.items()},
                                step_fn_graph={d: acc.count(d) for d in sorted(set(acc))},
                                float64_values_in_step_fn=acc.count("float64")))
        blk_ = jax.block_until_ready
        for item, f in (("i", lambda: f_i(params["P"], bt["x"])), ("ii", lambda: f_ii(params, bt)),
                        ("iii", lambda: f_iii(params, bt)), ("iv", lambda: one_step(bt)), ("iv_loop", loop_step)):
            add(item, med(f, a.warm, a.reps, a.item_budget, blk_))
        part["jit_cache_entries"] = {k: (f_._cache_size() if hasattr(f_, "_cache_size") else None)
                                     for k, f_ in (("i", f_i), ("ii", f_ii), ("iii", f_iii), ("step_fn", step_fn))}
        part["steps_through_step_fn"] = S["k"]
    part.update(done=True, solver_modules_imported=solver_modules(), peak_device_bytes=peak())
    JC.wjson(a.part, part)
    return 0


def summarise(parts, n):
    """the rows of every configuration + the ratios (iii)/(i), (iv)/(i) and per record against task P's batch-1 call"""
    rows = [r for p in parts for r in p.get("rows", [])]
    by = {(r["config"], r["item"]): r for r in rows}
    p1 = by.get(("P_b1", "i"))
    ratios = []
    for key, name, B, wx in CONFIGS:
        if name is None or (key, "i") not in by:
            continue
        ti = by[(key, "i")]["median_s"]
        o = dict(config=key, training=name, batch=B, stored_wx=wx)
        for it in ITEMS[1:]:
            if (key, it) in by:
                o["%s_over_i" % it] = by[(key, it)]["median_s"] / ti
                if p1:
                    o["%s_per_record_over_taskP_one_state" % it] = by[(key, it)]["median_s"] / B / p1["median_s"]
        if p1:
            o["i_per_record_over_taskP_one_state"] = ti / B / p1["median_s"]
        pb = by.get(("P_b%d" % B, "i"))
        if pb:
            o["i_over_taskP_same_batch"] = ti / pb["median_s"]
        ratios.append(o)
    return rows, ratios


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--item-budget", type=float, default=8.0)
    ap.add_argument("--deadline", type=float, default=480.0)
    ap.add_argument("--min-start", type=float, default=30.0, help="a configuration starts only with this many seconds left")
    ap.add_argument("--config")
    ap.add_argument("--part")
    a = ap.parse_args(argv)
    if a.config:
        return child(a)
    old = JC.rjson(a.out) if os.path.exists(a.out) else None
    if old and old.get("finished"):                      # a later segment of the job (requeue): not repeated
        say("done already (%s; complete %s)" % (a.out, old.get("complete")))
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0, parts, skipped, failed = time.time(), [], [], []

    def write(final=False):
        rows, ratios = summarise(parts, a.n)
        JC.wjson(a.out, dict(
            complete=bool(final and not skipped and not failed), finished=final, grid=a.n, rows=rows, ratios=ratios,
            configs=[{k: v for k, v in p.items() if k != "rows"} for p in parts], skipped=skipped, failed=failed,
            wall_s=time.time() - t0, deadline_s=a.deadline, item_budget_s=a.item_budget,
            rule="blocked calls (block_until_ready), %d warm-ups (the first holds the compilation), then the median of %d; "
                 "a row with capped true used fewer calls (n), because %d calls would have taken longer than %.0f s; task "
                 "P's rows are timed by j4_taskp.med (never capped)" % (a.warm, a.reps, a.reps, a.item_budget),
            peak_rule="peak_device_bytes: peak_bytes_in_use of the device in that configuration's own process, read after "
                      "the item (cumulative inside the configuration); None on a CPU",
            f1_reference=F1_REF, solver_modules_imported_parent=solver_modules(),
            note="synthetic float32 %d^3 records; the trainer's own closures (cut verbatim from j4_train.py) and "
                 "j4_model; no record, no solver module" % a.n))

    for key, name, B, wx in CONFIGS:
        left = a.deadline - (time.time() - t0)
        if left < a.min_start:
            skipped.append(dict(config=key, why="%.0f s left of %.0f s: not started" % (max(left, 0.0), a.deadline)))
            continue
        part = "%s.part_%s.json" % (a.out, key)
        if os.path.exists(part):
            os.remove(part)
        cmd = [sys.executable, "-B", os.path.abspath(__file__), "--out", a.out, "--config", key, "--part", part, "--n",
               str(a.n), "--reps", str(a.reps), "--warm", str(a.warm), "--item-budget", str(a.item_budget)]
        why = None
        try:
            rc = subprocess.call(cmd, timeout=left)
            if rc != 0:
                why = "exit %s" % rc
        except subprocess.TimeoutExpired:
            why = "stopped at the deadline (%.0f s)" % a.deadline
        p = JC.rjson(part) if os.path.exists(part) else None
        if p:
            parts.append(p)
            os.remove(part)
        if why or not (p and p.get("done")):
            failed.append(dict(config=key, why=why or "no result", items_done=[r["item"] for r in (p or {}).get("rows", [])]))
        write()
    write(final=True)
    say("card profile: %d rows, skipped %s, failed %s, %.0f s -> %s" % (
        sum(len(p.get("rows", [])) for p in parts), [s["config"] for s in skipped], [f["config"] for f in failed],
        time.time() - t0, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
