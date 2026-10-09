"""E25 (spec/SPEC.md): the E1 guard (Sanaa ruling 2026-10-09) with reuse item 2 off, on the E15 heater / blast cells and
the E16 hot conduction bump.  Imports jax only inside --entry -> Slurm GPU jobs only, NEVER the ORCD login node.
    python e25_gpu.py --next GROUP        first unrecorded entry of the group (no jax; '' when none or smoke missing)
    python e25_gpu.py --remaining GROUP   unfinished entries of the group (no jax)
    python e25_gpu.py --entries GROUP     the ordered entry list (no jax)
    python e25_gpu.py --groups            group names (no jax)
    python e25_gpu.py --entry ID          run ONE entry in this process (the job starts a fresh process per entry)
Env: E15_JOB_T0, E15_GUARD_S (E15's march / lock guard); E25_RES (results override, laptop tests only).
E8/E10/E12/E14/E15/E16 code is imported READ-ONLY; every E15 and E16 module-level output path is redirected to E25.
Scheme per cell = the E15 configuration of that case with (a) reuse item 2 OFF on every heater (ruling 1; items 1+3+5 =
E15 arm c) and (b) the E1 guard of ruling 2 (code/e25_guard.py).  Nothing else changes.
"""
import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E25 = os.path.dirname(HERE)
EXP = os.path.dirname(E25)
E15_DIR = os.path.join(EXP, "E15_final_config_validation")
E16_DIR = os.path.join(EXP, "E16_positivity_and_heat_limit")
for _d in (os.path.join(E16_DIR, "code"), os.path.join(E15_DIR, "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
assert os.environ.get("E15_SUB", "") == "" and os.environ.get("E16_SUB", "") == "", "E25 uses E15/E16 main plans"
import e16_gpu as G  # noqa: E402  (pure python at import; its import points E15 globals at E16 -- undone below)
import e25_guard as GD  # noqa: E402
F = G.F                                     # e15_gpu
X = F.X                                     # e12_gpu
assert F.__name__ == "e15_gpu" and not F.IS_SMOKE and F.LOCK_N == 10 and not G.IS_SMOKE

RES = os.environ.get("E25_RES") or os.path.join(E25, "results")
ENT = os.path.join(RES, "entries")
STEPS = os.path.join(RES, "steps")
SLICES = os.path.join(RES, "slices")
LOGS = os.path.join(E25, "logs")
POOL = "/orcd/pool/005/sanaamz/E25"
REFDIR = os.path.join(POOL, "ref")          # own hot-bump references at 50 / 100 dt_cond only
CKPT = os.path.join(POOL, "ckpt")
for _m in (F, G):
    for _k, _v in (("RES", RES), ("ENT", ENT), ("STEPS", STEPS), ("SLICES", SLICES), ("LOGS", LOGS), ("POOL", POOL),
                   ("REFDIR", REFDIR), ("CKPT", CKPT), ("SUB", "e25")):
        setattr(_m, _k, _v)                 # E15 / E16 globals -> E25 (F.redirect() then points E12/E8 here too)

E15_RES = os.path.join(E15_DIR, "results")  # read-only: plans, REFCHK manifests, comparison records
E16_RES = os.path.join(E16_DIR, "results")  # read-only: hot-bump reference row, comparison records
E16_REFDIR = "/orcd/pool/005/sanaamz/E16/ref"
MAX_ATTEMPTS = 3

HEATER_LADDER = {"Q1a_128": [10, 20, 50, 90, 100, 300], "H1_128": [10, 20, 50, 90, 450, 1000]}
HEATER_LOCK = {"Q1a_128": [20, 90], "H1_128": [450]}
BLAST_LADDER = {"B2_128": [1, 2], "B2_64": [1, 2]}
BLAST_LOCK = {"B2_128": [2], "B2_64": []}
HOT_MS = [50, 100, 200, 500, 1000, 3000]
HOT_ARMS = {"i5g": "i", "ii5g": "ii"}       # E25 label -> E16 step-class arm (i = predictor start, ii = u0 = u_n)
HOT_DEFAULT_ARM = GD.default_arm("HOTCOND")  # Ruling B (2026-10-09): hot-bump family default = ii5g (u0 = u_n)
assert HOT_DEFAULT_ARM == "ii5g" and HOT_ARMS[HOT_DEFAULT_ARM] == "ii"
HOT_OWN_REF_MS = [50, 100]                  # E16's reference covers 200 / 500 / 1000 / 3000 only
HOT_H = 3.2304790146553213e-08

SMOKE_IDS = ["SMOKE|Q1a_128|x300|g", "SMOKE|HOT_64|x200|i5g"]
SMOKE_REC = {"SMOKE|Q1a_128|x300|g": os.path.join(E15_RES, "steps", "NEW__Q1a_128__x300__c", "step_00002.json"),
             "SMOKE|HOT_64|x200|i5g": os.path.join(E16_RES, "steps", "NEW__HOT_64__x200__i5", "step_00002.json")}

GROUPS = {   # one Slurm chain per group
    "H": ["H1_128"],
    "W": ["Q1a_128", "B2_128", "B2_64"],
    "T": ["HOT_64"],
}
# Replicas (added 2026-10-09 ~15:40 after the first results): the strong heater at 1000 h_RK3 failed at step 2 on the ruled
# floor clause (floor 1.029e-3 > 1e-3 |G0|, zero guard refusals) while E15 arm c converged; G0 differed from E15's by
# 1.6e-8 relative (GPU run-to-run non-determinism).  Replicas measure how often this cell fails.  Not part of GROUPS'
# end-job rule (group R is submitted on its own, it rebuilds the tables when it finishes).
REPLICAS = ["REP|H1_128|x1000|g|r2", "REP|H1_128|x1000|g|r3", "REP|H1_128|x1000|g|r4"]

F.ARM_DESC["g"] = ("E25: E15 configuration on the heaters with reuse item 2 OFF (items 1+3+5 = E15 arm c) + the E1 "
                   "guard (theta < 1 and |G| <= c |G0|, c = 1e-3)")
F.ARM_DESC["gb"] = ("E25: E15 blast configuration (E12 arm b, item 1, tau_in 3e-3) + the E1 guard (theta < 1 and "
                    "|G| <= c |G0|, c = 1e-2 provisional)")
G.ARM_DESC.update({"i5g": G.ARM_DESC["i"] + "; reuse item 2 OFF (items 1+3+5); E1 guard c = 1e-3",
                   "ii5g": G.ARM_DESC["ii"] + "; reuse item 2 OFF (items 1+3+5); E1 guard c = 1e-3"})


def mt(M):
    return F.mt(M)


# ------------------------------------------------------------------------------------------------ E15 wrappers
_orig_arm_conf, _orig_class_arm, _orig_run_step = F.arm_conf, F.class_arm, F.run_step


def _arm_conf(case, arm):
    if arm == "g":
        conf = dict(X.CONF["heater"])
        conf.update(items=GD.e1_items("heater"), e10_variant="V135")       # = E15 arm c (ruling 1)
        return conf
    if arm == "gb":
        conf = dict(X.CONF["flow"])
        conf["items"] = GD.e1_items("flow", conf["items"])
        return conf
    return _orig_arm_conf(case, arm)


def _class_arm(arm):
    return {"g": "a", "gb": "b"}.get(arm, _orig_class_arm(arm))


def _run_step(cls, cap, cx, hist, dt, cfg, vcfg, mem, e_hist, j, M, arm):
    GD.e1_items("heater" if 3 in tuple(vcfg["items"]) else "flow", vcfg["items"])   # ruling 1 asserted every step
    out = _orig_run_step(cls, cap, cx, hist, dt, cfg, vcfg, mem, e_hist, j, M, arm)
    u, fu, q, info, mo, rec, st = out
    rule = st._e1_rule
    assert rule is not None and getattr(type(rule), "_e25_guarded", False), "E25: the guarded E1 rule is not wired"
    gs = rule.guard_summary()
    rec["e1_guard"] = gs
    rec["guard_refusals"] = gs["refusals"]
    rec["guard_c"] = gs["c"]
    rec["theta_at_accept"] = gs["theta_at_accept"]
    rec["G_over_G0_at_accept"] = gs["G_over_G0_at_accept"]
    rec["items"] = list(vcfg["items"])
    rec["band"] = gs["band"]                      # Ruling A: fired / floor / rescue G/G0 / outcome (on=False = E25 as run)
    return out


F.arm_conf, F.class_arm, F.run_step = _arm_conf, _class_arm, _run_step


# ------------------------------------------------------------------------------------------------ bookkeeping (no jax)
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def load_row(eid):
    try:
        return json.load(open(epath(eid)))["row"]
    except Exception:
        return None


def case_entries(case):
    if case in HEATER_LADDER:
        E = ["REFCHK|%s" % case] + ["NEW|%s|x%s|g" % (case, mt(M)) for M in HEATER_LADDER[case]]
        E += ["LOCK|%s|x%s|g" % (case, mt(M)) for M in HEATER_LOCK[case]]
    elif case in BLAST_LADDER:
        E = ["REFCHK|%s" % case] + ["NEW|%s|x%s|gb" % (case, mt(M)) for M in BLAST_LADDER[case]]
        E += ["LOCK|%s|x%s|gb" % (case, mt(M)) for M in BLAST_LOCK[case]]
    elif case == "HOT_64":
        E = ["REF|HOT_64"] + ["NEW|HOT_64|x%s|%s" % (mt(M), a) for M in HOT_MS for a in HOT_ARMS]
    else:
        raise KeyError(case)
    return E


def group_entries(grp):
    if grp == "S":
        return list(SMOKE_IDS)
    if grp == "R":
        return list(REPLICAS)
    return [e for c in GROUPS[grp] for e in case_entries(c)]


def all_entries():
    return SMOKE_IDS + REPLICAS + [e for g in GROUPS for e in group_entries(g)]


def smoke_ok():
    return os.path.exists(os.path.join(RES, "SMOKE_PASS"))


def next_entry(grp):
    if grp != "S" and not smoke_ok():
        return ""
    return next((e for e in group_entries(grp) if not done(e)), "")


def remaining(grp):
    return sum(0 if done(e) else 1 for e in group_entries(grp))


def provenance():
    out = F.provenance()                          # E15 code dir + E12/E14/E10/E8
    for d in (HERE, os.path.join(E16_DIR, "code")):
        for f in sorted(os.listdir(d)):
            if f.endswith((".py", ".slurm", ".sh")) and not f.startswith("."):
                out[os.path.relpath(os.path.join(d, f), EXP)] = hashlib.sha256(
                    open(os.path.join(d, f), "rb").read()).hexdigest()
    wt = os.path.join(EXP, "cost_step_count_run_stats", "code", "e2_weno_tangent.py")
    if os.path.exists(wt):
        out[os.path.relpath(wt, EXP)] = hashlib.sha256(open(wt, "rb").read()).hexdigest()
    return out


def atomic_json(path, obj, py=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(py(obj) if py else obj, fh, indent=1, default=str)
    os.replace(tmp, path)


def write(eid, row, py=None):
    rec = {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
           "node": os.environ.get("SLURMD_NODENAME"), "finished_utc": _now(), "code_sha256": provenance()}
    atomic_json(epath(eid), rec, py)
    F.log("recorded %s status=%s" % (eid, row.get("status")))


def attempts_bump(eid, d):
    p = os.path.join(RES, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    n = (int(open(p).read().strip() or 0) if os.path.exists(p) else 0) + d
    open(p, "w").write("%d\n" % n)
    return n


def ensure_plan(case):
    """E15's plan for the case, copied verbatim (K, checkpoint list C, error intervals for every ladder M)."""
    dst = os.path.join(RES, "plan_%s.json" % case)
    if not os.path.exists(dst):
        p = json.load(open(os.path.join(E15_RES, "plan_%s.json" % case)))
        lad = HEATER_LADDER.get(case) or BLAST_LADDER.get(case)
        assert all(str(M) in p["err_intervals"] for M in lad), (case, lad)
        p["copied_from"] = "E15 results/plan_%s.json (verbatim)" % case
        atomic_json(dst, p)
    return json.load(open(dst))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def run_refchk25(case):
    """No jax.  E15's REFCHK for the case must read 'matched'; every E12 h/4 file E25's error checkpoints need is
    re-hashed against E15's stored manifest (E24's procedure)."""
    r15 = json.load(open(os.path.join(E15_RES, "entries", "REFCHK__%s.json" % case)))["row"]
    man = r15.get("manifest_sha256") or {}
    p = ensure_plan(case)
    lad = HEATER_LADDER.get(case) or BLAST_LADDER.get(case)
    need = sorted({j * int(M) for M in lad for j in p["err_intervals"][str(M)]})
    out = {"case": case, "status": None, "e15_refchk_status": r15.get("status"), "ref_dir": F.E12_REFDIR,
           "n_files": len(need), "checks": {}, "missing": [], "mismatch": []}
    for c in need:
        key = "h4_%06d" % c
        pth = os.path.join(F.E12_REFDIR, case, key + ".npy")
        if not os.path.exists(pth) or key not in man:
            out["missing"].append(key)
            continue
        h = sha_file(pth)
        out["checks"][key] = h == man[key]
        if h != man[key]:
            out["mismatch"].append(key)
    ok = r15.get("status") == "matched" and not out["missing"] and not out["mismatch"]
    out["status"] = "matched" if ok else "mismatch"
    return out


# ------------------------------------------------------------------------------------------------ hot bump wiring
_g_load_ref = G.load_ref


def _hot_load_ref(case, c, shape):
    """E25's own reference file if present (50 / 100 dt_cond points), else E16's (read-only)."""
    own = os.path.join(REFDIR, case, "h_%06d.npy" % c)
    p = own if os.path.exists(own) else os.path.join(E16_REFDIR, case, "h_%06d.npy" % c)
    a = G.np.load(p)
    assert a.dtype == G.np.float64 and a.shape == tuple(shape), (p, a.dtype, a.shape)
    return G.jnp.asarray(a)


G.load_ref = _hot_load_ref


def hot_patch_conf():
    """Ruling 1 on the hot bump (E16 reads X.CONF['heater']): items 1+3+5, exactly E21's patch."""
    X.CONF["heater"] = dict(X.CONF["heater"], items=GD.e1_items("heater"), e10_variant="V135")
    assert X.CONF["heater"]["items"] == (1, 3, 5) and X.CONF["heater"]["tau_in"] == 3e-2, X.CONF["heater"]


def run_ref_hot(cx):
    """RK3 at dt_cond from the stored hot-bump state, states at every j*M (M = 50, 100; j = 1..31) into the E25 pool
    (E16 run_ref16 code, PLAN narrowed in memory), own error to 3100 dt_cond.  Then the states at points E16 also stored
    are compared with E16's files (bitwise and max relative difference) = a reference re-use check."""
    G.PLAN["HOT_64"] = dict(G.CASES["HOT_64"], ref_Ms=HOT_OWN_REF_MS, half_end=31 * max(HOT_OWN_REF_MS))
    row = G.run_ref16(cx, "HOT_64")
    if row is None or row.get("status") != "ok":
        return row
    cmp_ = {}
    for c in row["points"]:
        pe = os.path.join(E16_REFDIR, "HOT_64", "h_%06d.npy" % c)
        if os.path.exists(pe):
            a = G.np.load(os.path.join(REFDIR, "HOT_64", "h_%06d.npy" % c))
            b = G.np.load(pe)
            rel = max(float(G.np.max(G.np.abs(a[i] - b[i])) / max(float(G.np.max(G.np.abs(b[i]))), 1e-300))
                      for i in range(a.shape[0]))
            cmp_[str(c)] = {"bitwise_equal": bool(a.tobytes() == b.tobytes()), "max_rel_diff": rel}
    row["e16_overlap_check"] = cmp_
    row["e16_overlap_ok"] = bool(cmp_) and all(v["bitwise_equal"] or v["max_rel_diff"] <= 1e-12 for v in cmp_.values())
    if not row["e16_overlap_ok"]:
        row["status"] = "mismatch_vs_E16"
    return row


def run_hot(cx, M, label, eid):
    hot_patch_conf()
    row = G.march16(cx, "HOT_64", M, HOT_ARMS[label], eid)
    row["arm"], row["arm_desc"], row["e16_arm"] = label, G.ARM_DESC[label], HOT_ARMS[label]
    return row


# ------------------------------------------------------------------------------------------------ smoke
def run_smoke(cx, eid):
    """Wiring check: ONE step, compared with the stored record of the same configuration without the guard (G0 must
    agree to 1e-6 relative; items 1+3+5; the guard fields present)."""
    ref = json.load(open(SMOKE_REC[eid]))
    case, M, arm = eid.split("|")[1], int(eid.split("|")[2][1:]), eid.split("|")[3]
    if case == "HOT_64":
        hot_patch_conf()
        G.PLAN["HOT_64"] = dict(G.CASES["HOT_64"], nsteps=1)
        row = G.march16(cx, "HOT_64", M, HOT_ARMS[arm], eid)
    else:
        row = F.march15(cx, case, M, eid, 2, probe=True, arm=arm)
    s = (row.get("steps") or [{}])[0]
    g0, g0r = s.get("G0"), float(ref["G0"])
    rel = abs(g0 - g0r) / abs(g0r) if (g0 is not None and math.isfinite(g0)) else math.inf
    same = {k: (s.get(k), ref.get(k)) for k in ("stop_fired", "passes", "G_final_over_G0")}
    ok = bool(rel <= 1e-6 and s.get("items") == [1, 3, 5] and s.get("e1_guard") is not None
              and s.get("guard_c") == 1e-3)
    row.update({"smoke": True, "G0": g0, "G0_record": g0r, "record_file": SMOKE_REC[eid], "rel_diff": rel,
                "same_as_record": same, "verdict": "pass" if ok else "fail",
                "criterion": "|G0 - G0_record| / G0_record <= 1e-6, items (1, 3, 5), guard fields present, c = 1e-3"})
    F.log("E25 smoke %s: G0 %r vs %r (rel %.3g) %s -> %s" % (eid, g0, g0r, rel, same, row["verdict"]))
    return row


# ------------------------------------------------------------------------------------------------ dispatch
def run_entry(eid):
    if done(eid):
        return
    kind, case = eid.split("|")[0], eid.split("|")[1]
    if kind != "SMOKE" and not smoke_ok():
        print("== %s refused: no SMOKE_PASS" % eid, flush=True)
        return
    if kind in ("NEW", "LOCK", "REP") and case != "HOT_64" and (load_row("REFCHK|%s" % case) or {}).get("status") != "matched":
        write(eid, {"status": "not_run:reference_unavailable"})
        return
    if kind == "NEW" and case == "HOT_64" and (load_row("REF|HOT_64") or {}).get("status") != "ok":
        write(eid, {"status": "not_run:reference_unavailable"})
        return
    n = attempts_bump(eid, +1)
    if n > MAX_ATTEMPTS:
        write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return
    if kind == "REFCHK":
        try:
            row = run_refchk25(case)
        except Exception as ex:
            row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:500], "traceback": traceback.format_exc()[-3000:]}
        write(eid, row)
        return
    if case == "HOT_64":
        G._imports()                              # E12 + E15 + pred16 in StepR's predictor slot (E16 mechanism)
        GD.install(F, "HOTCOND")
    else:
        F._imports()                              # E12 + E15 (x64 asserted, E1 rule wired, paths redirected to E25)
        GD.install(F, F.PLAN[case]["state"])
        ensure_plan(case)
    assert F.jax.config.read("jax_enable_x64"), "float64 mandatory"
    F.log("start %s (job %s, %s) guard c = %g" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME"),
                                                 GD.GUARD["c"]))
    try:
        cx = G.make_ctx(case) if case == "HOT_64" else F.WK.Ctx(F.PLAN[case]["state"], F.PLAN[case]["grid"])
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:500],
                    "traceback": traceback.format_exc()[-3000:]}, F.WK._py)
        return
    X.CX = cx
    if case == "HOT_64":
        assert abs(cx.S.h_rk3 / HOT_H - 1.0) <= 1e-12, cx.S.h_rk3
    if kind == "SMOKE":
        row = F.guarded(run_smoke, cx, eid)
    elif kind == "REF":
        row = F.guarded(run_ref_hot, cx)
    elif kind == "NEW" and case == "HOT_64":
        row = F.guarded(run_hot, cx, int(eid.split("|")[2][1:]), eid.split("|")[3], eid)
    elif kind == "REP":                           # replica of a ladder cell: E15 march15 with its own record id
        M, arm = int(eid.split("|")[2][1:]), eid.split("|")[3]
        p = ensure_plan(case)
        row = F.guarded(F.march15, cx, case, M, eid, p["K"] // M, set(p["err_intervals"][str(M)]), False, arm)
    elif kind == "NEW":
        row = F.guarded(F.run_new, cx, case, int(eid.split("|")[2][1:]), eid.split("|")[3])
    elif kind == "LOCK":
        row = F.guarded(F.run_lock, cx, case, int(eid.split("|")[2][1:]), eid.split("|")[3])
    else:
        raise ValueError(eid)
    if row is None:                               # checkpointed at the guard: not a crash
        attempts_bump(eid, -1)
        return
    row["guard_c"] = GD.GUARD["c"]
    row["guard_family"] = GD.GUARD["family"]
    row["band_on"] = GD.BAND["on"]                # Ruling A (2026-10-09): default ON after the E25 runs; they ran OFF
    row["band_rescue_solves"] = GD.BAND["rescue_solves"]
    write(eid, row, F.WK._py)
    if kind == "SMOKE" and all(done(e) for e in SMOKE_IDS):
        ok = all((load_row(e) or {}).get("verdict") == "pass" for e in SMOKE_IDS)
        open(os.path.join(RES, "SMOKE_PASS" if ok else "SMOKE_FAIL"), "w").write("%s %s\n" % (
            _now(), {e: ((load_row(e) or {}).get("verdict"), (load_row(e) or {}).get("rel_diff")) for e in SMOKE_IDS}))


def main():
    a = sys.argv[1:]
    if "--groups" in a:
        print(" ".join(GROUPS))
    elif "--next" in a:
        print(next_entry(a[a.index("--next") + 1]).replace("|", "__"))
    elif "--remaining" in a:
        print(remaining(a[a.index("--remaining") + 1]))
    elif "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in group_entries(a[a.index("--entries") + 1])))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in all_entries(), eid
        run_entry(eid)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
