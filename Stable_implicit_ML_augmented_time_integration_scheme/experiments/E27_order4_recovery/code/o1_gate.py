"""E27 lane O1 GATE (weekend orders 2026-10-09, E29 section 0) for the adopted weight set.

The set is read from results/GATE/config.json {"set": <name in results/O1/sets>}.  Every entry = E26's own cell code
(e26_gpu.run_new / run_lock / E16 march16 for the hot bump), UNPAUSED, with ONE change: the weight set (o1_gpu.install_set:
production Horner form + Route-2 preconditioner factors).  Comparators (RK3 at h_RK3, the corrected split ladder and its
own maximum, references) are E26's existing entries (results/entries of E26, unchanged, not rerun).
Entries:
  DET|H1_128|x1000|on1, on2, off1, off2  determinism check: strong heater 128^3, 1000 h_RK3, 2 scheme steps, each in a fresh
        process; 'on' = XLA_FLAGS --xla_gpu_deterministic_ops=true, 'off' = without.  Recorded: every step's G0,
        G_final/G0, passes, inner its, error; the on-pair must agree bitwise.
  NEW|<case>|x<M>|<arm>   error ladders (guarded stepping): TGVL_128 2..150 (gt), Q1a_128 10..400 (g), H1_128 10..1000 (g),
        HOT_64 50..3000 dt_cond (ii5g = E16 arm ii, u0 = u_n, items 1+3+5, guard 1e-3).
  LOCK|<case>|x<M>        answer checks (E15 lockstep vs the tight answer) at E26's lock cells, deterministic flag on.
Every non-DET entry runs with --xla_gpu_deterministic_ops=true (set in os.environ before jax is imported).
Imports jax only inside --entry -> Slurm GPU jobs only.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
GATE = os.environ.get("GATE_RES") or os.path.join(E27, "results", "GATE")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import o1_gpu as O  # noqa: E402  (imports e27_gpu -> e26_gpu; pure python)

Z, F, GD, A4 = O.Z, O.F, O.GD, O.A4
ENT = os.path.join(GATE, "entries")
POOL_GATE = "/orcd/pool/005/sanaamz/E27/gate"
for _k, _v in (("RES", GATE), ("ENT", ENT), ("STEPS", os.path.join(GATE, "steps")),
               ("SLICES", os.path.join(GATE, "slices")), ("POOL", POOL_GATE),
               ("REFDIR", "/orcd/pool/005/sanaamz/E26/ref"),          # E26's own references (heaters, hot bump)
               ("CKPT", os.path.join(POOL_GATE, "ckpt"))):
    setattr(Z, _k, _v)
Z.bind()
DETFLAG = "--xla_gpu_deterministic_ops=true"
# Floor band ON (ruling in force 2026-10-09): the E25 guard WITH the band (byte copy of experiments/E25_e1_guard/code/
# e25_guard.py as committed in c2d64e90; its sha256 is asserted below) replaces E26's band-less copy for every gate cell.
import e25_guard_band_copy as GB  # noqa: E402
BAND_SHA = "d64b2aeaa749a1a33742a8f122fe813cd2c9b1ecc128e52844fc8bf62b3f02ff"
assert O.sha_file(os.path.join(HERE, "e25_guard_band_copy.py")) == BAND_SHA, "band guard copy differs from E25's file"
MAX_ATTEMPTS = 3
LADDER = {"TGVL_128": ("gt", [2, 5, 10, 20, 40, 80, 120, 150]),
          "TGVL_64": ("gt", [20]),                                  # coordinator 2026-10-09: one 64^3 cell
          "Q1a_128": ("g", [10, 20, 50, 90, 100, 300, 400]),
          "H1_128": ("g", [10, 20, 50, 90, 450, 1000]),
          "HOT_64": ("ii5g", [50, 100, 200, 500, 1000, 3000])}
LOCK = {"TGVL_128": [10, 40], "Q1a_128": [20, 90], "H1_128": [90, 450]}


def log(msg):
    os.makedirs(A4.LOGS, exist_ok=True)
    with open(os.path.join(A4.LOGS, "progress_GATE.log"), "a") as fh:
        fh.write("%s %s" % (A4._now(), msg) + chr(10))
    print(msg, flush=True)


A4.log = log
Z.log = log


def config():
    return json.load(open(os.path.join(GATE, "config.json")))


def entries():
    order = config().get("order", ["TGVL_128", "TGVL_64", "H1_128", "Q1a_128", "HOT_64"])
    sel = [c for c in os.environ.get("GATE_CASES", "").split(",") if c]      # one chain per case subset (optional)
    if sel:
        order = [c for c in order if c in sel]
    E = ["DET|H1_128|x1000|%s" % t for t in ("on1", "on2", "off1", "off2")] if "H1_128" in order else []
    for c in order:
        arm, Ms = LADDER[c]
        E += ["NEW|%s|x%d|%s" % (c, M, arm) for M in Ms]
        E += ["LOCK|%s|x%d" % (c, M) for M in LOCK.get(c, [])]
    return E


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def next_entry():
    """First unrecorded entry; '' (the chain stops) as soon as any recorded entry of this subset is a code error, so a
    driver bug cannot burn through the ladder (failed steps / non-finite / floor failures are results, not errors)."""
    for e in entries():
        if done(e):
            try:
                st = str(json.load(open(epath(e)))["row"].get("status"))
            except Exception:
                st = "error:unreadable"
            if st.startswith("error") or st == "OOM":
                log("chain stop: %s recorded with status %s" % (e, st))
                return ""
    for e in entries():
        if not done(e):
            return e
    return ""


def write(eid, row):
    s = config()["set"]
    prov = {os.path.basename(p): O.sha_file(p) for p in (os.path.abspath(__file__), os.path.join(HERE, "o1_gpu.py"),
                                                         os.path.join(HERE, "e27_gpu.py"),
                                                         os.path.join(A4.E26_CODE, "e26_gpu.py"))}
    prov["set:" + s] = O.sha_file(os.path.join(O.SETS, s + ".json"))
    rec = {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"), "set": s,
           "node": os.environ.get("SLURMD_NODENAME"), "finished_utc": A4._now(), "code_sha256": prov,
           "xla_flags": os.environ.get("XLA_FLAGS", "")}
    Z.atomic_json(epath(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


def attempts_bump(eid, d):
    p = os.path.join(GATE, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    n = (int(open(p).read().strip() or 0) if os.path.exists(p) else 0) + d
    open(p, "w").write("%d\n" % n)
    return n


# ================================================================================================ jax part
def run_det(cx, tag, eid):
    s = config()["set"]
    info = O.install_set(s)
    row = F.march15(cx, "H1_128", 1000, eid, 3, probe=True, arm="g")
    keep = ("stop_fired", "passes", "inner_its_per_pass", "G0", "G_final_over_G0", "failed", "fail_reason", "n_f",
            "err", "guard_refusals", "finite")
    out = {"status": "ok", "tag": tag, "set_info": info, "xla_flags": os.environ.get("XLA_FLAGS", ""),
           "steps": [{k: st.get(k) for k in keep} for st in (row.get("steps") or [])],
           "start_err": (row.get("start") or {}).get("err"), "mheat_counts": O.mh_counts()}
    out["fingerprint"] = json.dumps([[repr(st.get("G0")), repr(st.get("G_final_over_G0")), st.get("passes"),
                                      st.get("inner_its_per_pass"), repr(st.get("err"))] for st in out["steps"]])
    return out


def run_new_gate(cx, case, M, arm):
    s = config()["set"]
    info = O.install_set(s)
    eid = "NEW|%s|x%d|%s" % (case, M, arm)
    if case == "HOT_64":
        assert arm == "ii5g"
        row = Z.G.march16(cx, "HOT_64", M, "ii", eid)
        if row is None:
            return None
        row["arm"], row["arm_desc"] = arm, "hot bump: u0 = u_n (E16 arm ii), items 1+3+5, E1 + guard 1e-3"
        row.update({k: v for k, v in Z.common(cx, case).items() if k not in row})
        row["recon"] = cx.recon_info["flag"]
        row = Z.summarize_steps(row, case, M)
    else:
        row = Z.run_new(cx, case, M, arm, eid)
        if row is None:
            return None
    row["set_info"] = info
    row["mheat_counts"] = O.mh_counts()
    row["dt"] = M * cx.S.h_rk3
    row["M"] = M
    return row


def run_lock_gate(cx, case, M):
    s = config()["set"]
    info = O.install_set(s)
    row = Z.run_lock(cx, case, M)
    if row is None:
        return None
    row["set_info"] = info
    row["mheat_counts"] = O.mh_counts()
    assert row["mheat_counts"]["n_prec_objects"] > 0, "LOCK: the Route-2 preconditioner was never built"
    return row


def run_entry(eid):
    if done(eid):
        print("already recorded: %s" % eid)
        return
    p = eid.split("|")
    kind, case = p[0], p[1]
    if kind == "DET" and p[3].startswith("off"):
        os.environ["XLA_FLAGS"] = " ".join(x for x in os.environ.get("XLA_FLAGS", "").split() if "deterministic" not in x)
    else:
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()
    n = attempts_bump(eid, +1)
    if n > MAX_ATTEMPTS:
        write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return
    cs = Z.CASES[case]
    Z._imports(bool(cs.get("hot")))
    Z.ORIG.setdefault("E1Rule", F.E1Rule)
    GB.install(F, cs["fam"], band=True)
    assert GB.GUARD["c"] == 1e-3 and GB.GUARD["theta_clause"] is False, GB.GUARD
    assert GB.BAND["on"] and GB.BAND["gcro_patched"], GB.BAND
    if cs.get("hot"):
        Z.X.CONF["heater"] = dict(Z.X.CONF["heater"], items=GD.e1_items("heater"), e10_variant="V135")
    log("start %s (job %s, %s) XLA_FLAGS=%r" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME"),
                                               os.environ.get("XLA_FLAGS")))
    try:
        cx = Z.make_ctx(case)
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800]})
        return
    O._capture()
    if kind == "DET":
        row = Z.guarded(run_det, cx, p[3], eid)
    elif kind == "NEW":
        row = Z.guarded(run_new_gate, cx, case, int(p[2][1:]), p[3])
    elif kind == "LOCK":
        row = Z.guarded(run_lock_gate, cx, case, int(p[2][1:]))
    else:
        raise ValueError(eid)
    if row is None:
        attempts_bump(eid, -1)
        return
    row["guard"] = dict(GB.GUARD)
    row["band"] = {k: v for k, v in GB.BAND.items() if isinstance(v, (int, float, bool, str, type(None)))}
    write(eid, row)


def main():
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in entries()))
    elif "--next" in a:
        print(next_entry().replace("|", "__"))
    elif "--remaining" in a:
        print(sum(1 for e in entries() if not done(e)))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in entries(), eid
        run_entry(eid)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
