"""E27 lane O2: the limiter-2-cycle freeze candidate on lane R1's cells (coordinator 2026-10-10 15:30).
Thin wrapper around E30's driver (experiments/E30_case_breadth/code/e30_gpu.py, imported READ-ONLY: case definitions,
the blast-family configuration -- pe_pfloor, T-form 6c, chord rebuilt every pass, E1 + guard 1e-2, band -- and R1's own
RK3 h/4 reference).  Every O2 output goes to E27 results/O2/E30 (entries, steps, checkpoints); nothing is written into
E30's folders.  Entries (one fresh python process each):
  O2V|<case>|x<M>|s2gfz    full march with stall2g + the freeze (union mask after a stalled pass with a mask change),
                           armed in EVERY step (state reset and the true f restored at each step start)
  O2V|<case>|x<M>|stall2g  the one-change comparator: stall2g alone
Usage: python o2_e30.py --entries | --next | --remaining | --entry ID
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
EXP = os.path.dirname(E27)
RES = os.path.join(E27, "results", "O2", "E30")
ENT = os.path.join(RES, "entries")
POOL = "/orcd/pool/005/sanaamz/E27/O2/e30"
sys.path.insert(0, os.path.join(EXP, "E30_case_breadth", "code"))
sys.path.insert(0, HERE)
import e30_gpu as E  # noqa: E402  (pure python at import; sets GATE_RES to E30's OURS -> the provisional base)

Z, F, O, OG = E.Z, E.F, E.O, E.OG
CELLS = [("B2_64", 1), ("B2_64", 2), ("B2_64", 5)]
MAX_ATTEMPTS = 4


def entries():
    return ["O2V|%s|x%d|%s" % (c, M, v) for c, M in CELLS for v in ("s2gfz", "stall2g")]


def first_wins(eid):
    """Duplicate runs (the same entry on two partitions): the FIRST record is kept; a later one goes to entries/dups."""
    q = epath(eid)
    if not os.path.exists(q):
        return q
    d = os.path.join(os.path.dirname(q), "dups")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, os.path.basename(q).replace(".json", "__job%s.json" % os.environ.get("SLURM_JOB_ID")))


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def next_entry():
    y = os.path.join(os.path.dirname(RES), "YIELD")
    if os.path.exists(y) and os.environ.get("SLURM_JOB_ID", "") in open(y).read().split():
        return ""
    return next((e for e in entries() if not done(e)), "")


def attempts_bump(eid, d):
    q = os.path.join(RES, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(q), exist_ok=True)
    n = (int(open(q).read().strip() or 0) if os.path.exists(q) else 0) + d
    with open(q + ".tmp", "w") as fh:
        fh.write("%d" % n + chr(10))
    os.replace(q + ".tmp", q)
    return n


def write(eid, row):
    prov = {p: O.sha_file(os.path.join(HERE, p)) for p in ("o2_e30.py", "o2_stall.py", "o2_cg.py", "o1_frozen.py")}
    prov["e30_gpu.py"] = O.sha_file(os.path.join(EXP, "E30_case_breadth", "code", "e30_gpu.py"))
    Z.atomic_json(first_wins(eid), {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
                               "node": os.environ.get("SLURMD_NODENAME"),
                               "partition": os.environ.get("SLURM_JOB_PARTITION"), "finished_utc": E._now(),
                               "code_sha256": prov})
    E.log("O2 recorded %s status=%s" % (eid, row.get("status")))


def run_o2(cx, case, M, v):
    import jax.numpy as jnp
    import o1_frozen as FR
    import o2_stall as S
    arm = E.NEWCASES[case]["arm"]
    info = O.install_set(E.config()["set"])
    OG.heat_form_install()
    if getattr(Z.L, "jnp", None) is None:
        Z.L.jnp = Z.jnp
    fns = FR.install(cx.ops.RC, Z.L.make_counted)
    self_test = FR.selftest(fns, cx.ops._f, cx.S.u)
    S.REPCTX["fns"] = fns
    S.install_instruments(cx, fns)
    S.FZ2.update(fns=fns, f_true=cx.ops._f, cx=cx)
    S.install_arm("s2gfz" if v == "s2gfz" else "stall2g")
    per = []
    base_run_step = F.run_step

    def run_step(cls, cap, cx_, hist, dt, cfg, vcfg, mem, e_hist, j, M_, arm_):
        S.FZ2.update(masks=None, n_frozen=0, armed_at_pass=None)
        S.INS["prev"], S.INS["last_change"] = None, None
        cx.ops._f = S.FZ2["f_true"]
        out = base_run_step(cls, cap, cx_, hist, dt, cfg, vcfg, mem, e_hist, j, M_, arm_)
        if S.FZ2["masks"] is not None:
            u_acc = out[0]
            ft = S.FZ2["f_true"](u_acc)
            ff = fns["app"](u_acc, S.FZ2["masks"])[0]
            per.append({"j": j, "armed_at_pass": S.FZ2["armed_at_pass"], "n_frozen": S.FZ2["n_frozen"],
                        "stop": out[5].get("stop_fired"), "unfrozen_check_rel":
                        float(jnp.sqrt(jnp.sum((ft - ff) ** 2)) / jnp.sqrt(jnp.sum(ft ** 2)))})
        cx.ops._f = S.FZ2["f_true"]
        return out
    F.run_step = run_step
    t1 = time.perf_counter()
    try:
        row = Z.run_new(cx, case, M, arm, "O2V|%s|x%d|%s" % (case, M, v))
    finally:
        F.run_step = base_run_step
    if row is None:
        return None
    ss = row.get("steps") or []
    row.update(variant=v, set_info=info, freeze_steps=per, frozen_selftest=self_test, arm_used=arm,
               failed_at=next((x.get("j") for x in ss if x.get("failed")), None),
               o2_wall_s=time.perf_counter() - t1)
    return row


def run_entry(eid):
    if done(eid):
        return 0
    _, case, Mx, v = eid.split("|")
    M = int(Mx[1:])
    if not (E.done("REF|%s" % case) and E.status("REF|%s" % case) == "ok"):
        print("== %s refused: R1's reference REF|%s not recorded" % (eid, case))
        return 0
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + E.DETFLAG).strip()
    if attempts_bump(eid, +1) > MAX_ATTEMPTS:
        write(eid, {"status": "not_run:attempts_exhausted"})
        return 0
    for k, val in (("STEPS", os.path.join(RES, "steps")), ("SLICES", os.path.join(RES, "slices")),
                   ("CKPT", os.path.join(POOL, "ckpt"))):
        setattr(Z, k, val)
    Z.bind()
    Z._imports(False)
    import jax
    if jax.devices()[0].platform == "cpu":
        attempts_bump(eid, -1)
        print("== no GPU visible to JAX: nothing recorded", flush=True)
        return 3
    for k, val in (("STEPS", os.path.join(RES, "steps")), ("SLICES", os.path.join(RES, "slices")),
                   ("CKPT", os.path.join(POOL, "ckpt"))):
        setattr(Z, k, val)
    Z.bind()
    cs = Z.CASES[case]
    Z.ORIG.setdefault("E1Rule", F.E1Rule)
    E.GB.install(F, cs["fam"], band=True)
    cexp = {"blast": 1e-2, "taylor_green": 1e-3}[cs["family"]]
    assert E.GB.GUARD["c"] == cexp and E.GB.BAND["on"] and E.GB.BAND["gcro_patched"], (E.GB.GUARD, E.GB.BAND)
    E.log("O2 start %s (job %s, %s, %s)" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_JOB_PARTITION"),
                                           os.environ.get("SLURMD_NODENAME")))
    cx = Z.make_ctx(case)
    O._capture()
    row = Z.guarded(run_o2, cx, case, M, v)
    if row is None:
        attempts_bump(eid, -1)
        return 0
    row["guard"] = dict(E.GB.GUARD)
    row["heat_form"] = E.config().get("heat_form", "prod")
    write(eid, row)
    return 0


def main():
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in entries()))
    elif "--next" in a:
        print(next_entry().replace("|", "__"))
    elif "--remaining" in a:
        print(sum(0 if done(e) else 1 for e in entries()))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in entries(), eid
        sys.exit(run_entry(eid))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
