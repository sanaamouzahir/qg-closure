set -e; cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E30_case_breadth; [ -L results ] || { echo results-not-a-symlink >&2; exit 4; }
mkdir -p code; cat > code/e30_gpu.py.deploytmp <<'__EOF_E30__'
"""E30 (spec/E30_spec.md): case breadth for the provisional base (weekend lane R1).

Our scheme = the provisional base exactly as E27's gate driver runs it (o1_gate.run_new_gate: weight set from
results/OURS/config.json -- pe_pfloor -- installed in the production Horner form with the Route-2 preconditioner, 6c in
temperature form, E1 + guard + floor band), on E26's cell code (e26_gpu.run_new), imported READ-ONLY.  Comparators: E26's
own RK3 at h_RK3 / corrected split / split own max / RK3 h/4 reference functions, unchanged.  E30 adds ONLY the case
definitions (e26_gpu.CASES entries, the guard family of each new state, a registry entry for states E8's registry lacks)
and RK3 at h/2 (reference-quality check).
Entries (one fresh python process per entry):
  REF|<case>          RK3 at h_RK3/4 over the window K = 400 h_RK3, states saved at the checkpoints (the reference)
  NEW|<case>|x<M>|<arm>   our scheme at dt = M h_RK3 (arm gt = smooth flows, b = shock family)
  RK3|<case>          RK3 at h_RK3          RK3H|<case>  RK3 at h_RK3/2 (reference quality)
  SPL|<case>|x<M>     corrected split at dt = M h_RK3     SPLF|<case>  the split at its own largest stable step
  VAR|<case>|x<M>|<v> DIAGNOSTIC arms of a failing cell, ONE change each vs the NEW cell (queue: code/var_queue.txt,
                      chain with E30_MODE=var): base (reproducibility), limlog (positivity-limiter counts of every f
                      call), frozenlim (limiter decisions frozen within a step, E27 o1_frozen), floor2 (stop-rule
                      candidate: floor registered at the second stall), armgt (chord frozen at u_n instead of rebuilt
                      every pass), armg (heater family config: items 1+3+5, tau_in 3e-2), eps10 / eps01 (every FD epsilon x10 / x0.1), start4 (RK3 start
                      interval at h_RK3/4), tight (o1_gate.run_tightmarch: the answer check's tight solve
                      at every step = floor-free scheme error); E27 o1_gate.run_var's patches, with the case's own arm and the T-form heat wrapper
Layout read by E27 code/o1_cost_equal.py: ours in results/OURS/entries, comparators in results/GATE/e26_comparators/entries.
Imports jax only inside --entry -> Slurm GPU jobs only, NEVER the ORCD login node.
    python e30_gpu.py --entries | --next | --remaining      (E30_CASES = ':'-separated subset, default all)
    python e30_gpu.py --entry ID
"""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E30 = os.path.dirname(HERE)
EXP = os.path.dirname(E30)
E27C = os.path.join(EXP, "E27_order4_recovery", "code")
RES = os.environ.get("E30_RES") or os.path.join(E30, "results")
OURS = os.path.join(RES, "OURS")
COMP = os.path.join(RES, "GATE", "e26_comparators")
LOGS = os.path.join(E30, "logs")
POOL = "/orcd/pool/005/sanaamz/E30"
os.environ["GATE_RES"] = OURS                      # o1_gate reads OURS/config.json {"set": ..., "heat_form": "T"}
if E27C not in sys.path:
    sys.path.insert(0, E27C)
import o1_gate as OG  # noqa: E402  (pure python at import; imports o1_gpu -> e27_gpu -> e26_gpu)

O, Z, F, GB, A4 = OG.O, OG.Z, OG.F, OG.GB, OG.A4
MAX_ATTEMPTS = 4                                   # preemption requeues bump the counter too (mit_preemptable)
DETFLAG = OG.DETFLAG
LADDER = [1, 2, 5, 10, 20, 50, 100]
K = 400

# ---------------------------------------------------------------- cases (values asserted against the state files)
NEWCASES = {
    "B2_64": {"state": "B2", "grid": 64, "kind": "flow", "arm": "b", "fam": "B2", "family": "blast",
              "name": "shocked blast 64^3", "t0": 0.5020680670647895, "h": 0.004333687743690049},
    "BLOBcm_64": {"state": "BLOBcm", "grid": 64, "kind": "flow", "arm": "b", "fam": "BLOBcm", "family": "blast",
                  "name": "shocked cloud 64^3 (Mach-2 shock, cold blobs; largest-Mach state)",
                  "t0": 0.15003715857914204, "h": 0.0001473334741341253},
    "KHr_64": {"state": "KHr", "grid": 64, "kind": "flow", "arm": "gt", "fam": "KHr", "family": "taylor_green",
               "name": "Kelvin-Helmholtz 64^3 (lowest-stiffness state)", "t0": 1.6003562338377446,
               "h": 0.0003834593551573516},
    "TGVm_64": {"state": "TGVm", "grid": 64, "kind": "flow", "arm": "gt", "fam": "TGVm", "family": "taylor_green",
                "name": "Taylor-Green P3 64^3 (largest-Mach state)", "t0": 0.3001465470681463,
                "h": 0.0002730562676330205},
    "SLABprm_64": {"state": "SLABprm", "grid": 64, "kind": "flow", "arm": "gt", "fam": "SLABprm",
                   "family": "taylor_green", "name": "slab with pressure 64^3", "t0": 0.7204285517947614,
                   "h": 0.001229579318116269},
    "KHm_64": {"state": "KHm", "grid": 64, "kind": "flow", "arm": "gt", "fam": "KHm", "family": "taylor_green",
               "name": "Kelvin-Helmholtz 64^3 (largest-Mach state)", "t0": 0.3000022232441948,
               "h": 0.00011266830175945046},
    "BLOBcr_64": {"state": "BLOBcr", "grid": 64, "kind": "flow", "arm": "b", "fam": "BLOBcr", "family": "blast",
                  "name": "shocked cloud 64^3 (lowest-stiffness state, late)", "t0": 0.9001001363167173,
                  "h": 0.0002004892727224421},
}
ORDER = ["B2_64", "BLOBcm_64", "KHr_64", "TGVm_64", "SLABprm_64", "KHm_64", "BLOBcr_64"]
for _c, _v in NEWCASES.items():
    Z.CASES[_c] = dict(_v, K=K, ladder=list(LADDER), lock=[], cbase=[10], ref="own", group="R")
    GB.STATE_FAMILY.setdefault(_v["state"], _v["family"])
for _k, _v in (("RES", OURS), ("ENT", os.path.join(OURS, "entries")), ("STEPS", os.path.join(RES, "steps")),
               ("SLICES", os.path.join(RES, "slices")), ("LOGS", LOGS), ("POOL", POOL),
               ("REFDIR", os.path.join(POOL, "ref")), ("CKPT", os.path.join(POOL, "ckpt"))):
    setattr(Z, _k, _v)
Z.bind()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress_E30.log"), "a") as fh:
        fh.write("%s [%s] %s\n" % (_now(), os.environ.get("SLURM_JOB_ID"), msg))
    print(msg, flush=True)


OG.log = A4.log = Z.log = O.log = log


def config():
    return json.load(open(os.path.join(OURS, "config.json")))


def cases():
    sel = [c for c in os.environ.get("E30_CASES", "").split(":") if c]
    return [c for c in ORDER if (not sel or c in sel)]


def case_entries(c):
    arm = NEWCASES[c]["arm"]
    return (["REF|%s" % c] + ["NEW|%s|x%d|%s" % (c, M, arm) for M in LADDER] + ["RK3|%s" % c]
            + ["SPL|%s|x%d" % (c, M) for M in LADDER] + ["SPLF|%s" % c, "RK3H|%s" % c])


def var_entries():
    p = os.path.join(HERE, "var_queue.txt")
    return [x.strip() for x in open(p) if x.strip() and not x.startswith("#")] if os.path.exists(p) else []


def entries():
    if os.environ.get("E30_MODE") == "var":
        return var_entries()
    return [e for c in cases() for e in case_entries(c) + case_vars(c)]


def case_vars(c):
    """Diagnostic arms queued for case c (code/var_queue.txt); the normal chain runs them right after c's own entries
    (R1 holds at most 2 GPUs, so diagnostics ride in the case's chain instead of a third job)."""
    return [v for v in var_entries() if v.split("|")[1] == c]


def epath(eid):
    d = (os.path.join(OURS, "entries") if eid.startswith("NEW") else os.path.join(RES, "VAR", "entries")
         if eid.startswith("VAR") else os.path.join(COMP, "entries"))
    return os.path.join(d, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def status(eid):
    try:
        return str(json.load(open(epath(eid)))["row"].get("status"))
    except Exception:
        return "error:unreadable"


def _claim_path(eid):
    return os.path.join(RES, "claims", eid.replace("|", "__") + ".claim")


def claimed_by_other(eid):
    """True when another LIVE Slurm job holds the entry's claim (several chains may share a case: claims, not subsets,
    keep an entry from running twice).  A claim whose job is no longer queued/running is stale."""
    p = _claim_path(eid)
    if not os.path.exists(p):
        return False
    try:
        jid = open(p).read().split()[0]
    except Exception:
        return False
    if jid == os.environ.get("SLURM_JOB_ID"):
        return False
    import subprocess
    try:
        st = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%T"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return True                                  # cannot check: assume live (never risk a double run)
    return "RUNNING" in st


def claim(eid):
    p = _claim_path(eid)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if claimed_by_other(eid):
        return False
    tmp = p + ".tmp.%d" % os.getpid()
    open(tmp, "w").write("%s %s %s" % (os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME"), _now()) + chr(10))
    os.replace(tmp, p)
    return True


def next_entry():
    if os.environ.get("E30_MODE") == "var":
        return next((e for e in var_entries() if not done(e)), "")
    """First unrecorded entry; a case with a recorded code error (status error*/OOM) is skipped entirely so a driver bug
    cannot burn through its ladder (failed steps / non-finite / floors are results, not errors)."""
    for c in cases():
        E = case_entries(c)
        if any(done(e) and (status(e).startswith("error") or status(e) == "OOM") for e in E):
            continue
        for e in E + [v for v in case_vars(c) if not (done(v) and status(v).startswith("error"))]:
            if not done(e) and not claimed_by_other(e):
                return e
    return ""


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def write(eid, row):
    prov = {os.path.basename(p): sha_file(p) for p in (
        os.path.abspath(__file__), os.path.join(E27C, "o1_gate.py"), os.path.join(E27C, "o1_gpu.py"),
        os.path.join(E27C, "e27_gpu.py"), os.path.join(E27C, "e25_guard_band_copy.py"),
        os.path.join(A4.E26_CODE, "e26_gpu.py"), os.path.join(OURS, "config.json"))}
    s = config()["set"]
    prov["set:" + s] = sha_file(os.path.join(O.SETS, s + ".json"))
    rec = {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
           "partition": os.environ.get("SLURM_JOB_PARTITION"), "node": os.environ.get("SLURMD_NODENAME"),
           "gpu": GPU.get("kind"), "restart_count": os.environ.get("SLURM_RESTART_COUNT"), "finished_utc": _now(),
           "config": config(), "code_sha256": prov, "xla_flags": os.environ.get("XLA_FLAGS", "")}
    Z.atomic_json(epath(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


def attempts_bump(eid, d):
    p = os.path.join(RES, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    n = (int(open(p).read().strip() or 0) if os.path.exists(p) else 0) + d
    open(p, "w").write("%d\n" % n)
    return n


GPU = {}


# ================================================================================================ jax part
def run_rk3half(cx, case):
    """RK3 at h_RK3/2 (counted linear-weight f) vs the h/4 reference at every 50 h_RK3 and the window end."""
    h, u = cx.S.h_rk3, cx.S.u
    rk3 = Z.rk3_counted(cx)
    C = [c for c in Z.checkpoints(case) if c % 50 == 0 or c == K]
    rows, prev, t0, st = [], 0, time.perf_counter(), "ok"
    for c in C:
        for _ in range(2 * (c - prev)):
            u = rk3(u, h / 2)
        u = Z.S6.sync(u)
        prev = c
        fin = F.finite(u)
        r = {"c": c, "finite": fin, "wall_cum_s": time.perf_counter() - t0, "f_calls_cum": 3 * 2 * c}
        if fin:
            r["err"] = Z.nrm_err(u, Z.load_ref(case, "h4", c, u.shape))
        rows.append(r)
        log("RK3H %s c %d err %s" % (case, c, r.get("err")))
        if not fin:
            st = "nonfinite"
            break
    return dict(Z.common(cx, case), status=st, rows=rows, errs={r["c"]: r["err"] for r in rows if "err" in r},
                method="SSP-RK3 at h_RK3/2, counted linear-weight f (positivity limiters on)")


def run_var30(cx, case, M, v):
    """ONE change vs the NEW cell (same set, T-form heat wrapper, guard, band, deterministic flag)."""
    arm = NEWCASES[case]["arm"]
    eid = "VAR|%s|x%d|%s" % (case, M, v)
    if v in ("armgt", "armg"):                       # family config swapped: gt = smooth flow, g = heater family
        info = O.install_set(config()["set"])
        OG.heat_form_install()
        row = Z.run_new(cx, case, M, v[3:], eid)
        if row is None:
            return None
        row.update(variant=v, set_info=info, mheat_counts=O.mh_counts())
        return row
    oi, orn = O.install_set, Z.run_new

    def inst2(s):
        out = oi(s)
        OG.heat_form_install()
        return out
    if v in ("eps10", "eps01"):                      # every FD epsilon (slope + Krylov products) x10 / x0.1 (E26 run_diag)
        import e8_step
        e = {"eps10": 1e-6, "eps01": 1e-8}[v]
        e0 = e8_step.EPS_C
        e8_step.EPS_C = e
        F.R.S8.EPS_C = e
        assert F.S8.EPS_C == e and F.R.S8.EPS_C == e, (F.S8.EPS_C, F.R.S8.EPS_C)
        info = O.install_set(config()["set"])
        OG.heat_form_install()
        row = Z.run_new(cx, case, M, arm, eid)
        if row is None:
            return None
        row.update(variant=v, set_info=info, mheat_counts=O.mh_counts(), eps_c=e, eps_c_production=e0)
        return row
    if v == "start4":                                # RK3 start interval at h_RK3/4 (4 M substeps) instead of h_RK3 (E26 diag)
        base = Z.X.build_rk3

        def build4(fC, fG):
            b = base(fC, fG)

            def w(u, dt):
                for _ in range(4):
                    u = b(u, dt / 4.0)
                return u
            return w
        Z.X.build_rk3 = build4
        try:
            info = O.install_set(config()["set"])
            OG.heat_form_install()
            row = Z.run_new(cx, case, M, arm, eid)
        finally:
            Z.X.build_rk3 = base
        if row is None:
            return None
        row["start"]["f_calls_rk3_actual"] = 12 * M
        row["start_note"] = "start interval = 4M RK3 steps at h/4 (12M f calls)"
        Z.summarize_steps(row, case, M)
        row.update(variant=v, set_info=info, mheat_counts=O.mh_counts())
        return row
    if v == "tight":                                 # floor-free scheme error: the answer check's tight solve at every step
        OG.LADDER[case] = (arm, list(LADDER))
        O.install_set = inst2
        try:
            row = OG.run_tightmarch(cx, case, M, config()["set"])
        finally:
            O.install_set = oi
        if row is not None:
            row["arm_used"] = arm
        return row

    def rn2(cx_, case_, M_, arm_, eid_=None):
        assert arm_ == "g", arm_                     # o1_gate.run_var's own arm, replaced by the case's arm
        return orn(cx_, case_, M_, arm, eid_)
    O.install_set, Z.run_new = inst2, rn2
    try:
        row = OG.run_var(cx, case, M, v)
    finally:
        O.install_set, Z.run_new = oi, orn
    if row is not None:
        row["arm_used"] = arm
    return row


def run_entry(eid):
    if done(eid):
        print("already recorded: %s" % eid)
        return 0
    p = eid.split("|")
    kind, case = p[0], p[1]
    if kind != "REF":
        st = status("REF|%s" % case) if done("REF|%s" % case) else None
        if st != "ok":
            write(eid, {"status": "not_run:prerequisite_REF_%s" % st})
            return 0
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()
    if not claim(eid):
        print("== %s is claimed by another live job: not run" % eid, flush=True)
        return 4
    n = attempts_bump(eid, +1)
    if n > MAX_ATTEMPTS:
        write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return 0
    cs = Z.CASES[case]
    Z._imports(False)
    import jax
    d0 = jax.devices()[0]
    if d0.platform != "gpu":                         # incident 2026-10-10 (O2): never record without a GPU
        attempts_bump(eid, -1)
        print("== no GPU visible to JAX (%s): nothing recorded" % d0, flush=True)
        return 3
    GPU["kind"] = d0.device_kind
    import e6_state as ST
    ST.STATES.setdefault("SLABprm", {"source": "e4", "limiters": "on", "heater": False})
    Z.ORIG.setdefault("E1Rule", F.E1Rule)
    GB.install(F, cs["fam"], band=True)
    cexp = {"blast": 1e-2, "taylor_green": 1e-3}[cs["family"]]
    assert GB.GUARD["c"] == cexp and GB.GUARD["theta_clause"] is False, GB.GUARD
    assert GB.BAND["on"] and GB.BAND["gcro_patched"], GB.BAND
    log("start %s (job %s, %s, %s, %s) XLA_FLAGS=%r guard %s" % (
        eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_JOB_PARTITION"), os.environ.get("SLURMD_NODENAME"),
        GPU["kind"], os.environ.get("XLA_FLAGS"), dict(GB.GUARD)))
    try:
        cx = Z.make_ctx(case)
    except Exception as ex:
        import traceback
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800],
                    "traceback": traceback.format_exc()[-3000:]})
        return 0
    O._capture()
    if kind == "REF":
        row = Z.guarded(Z.run_ref, cx, case)
    elif kind == "RK3":
        row = Z.guarded(Z.run_rk3, cx, case)
    elif kind == "RK3H":
        row = Z.guarded(run_rk3half, cx, case)
    elif kind == "SPL":
        row = Z.guarded(Z.run_split, cx, case, int(p[2][1:]))
    elif kind == "SPLF":
        row = Z.guarded(Z.run_splitfree, cx, case)
    elif kind == "NEW":
        row = Z.guarded(OG.run_new_gate, cx, case, int(p[2][1:]), p[3])
    elif kind == "VAR":
        row = Z.guarded(run_var30, cx, case, int(p[2][1:]), p[3])
    else:
        raise ValueError(eid)
    if row is None:                                  # checkpointed at the time guard: not a crash
        attempts_bump(eid, -1)
        return 0
    row["guard"] = dict(GB.GUARD)
    row["heat_form"] = config().get("heat_form", "prod")
    row["band"] = {k: v for k, v in GB.BAND.items() if isinstance(v, (int, float, bool, str, type(None)))}
    row["case_def"] = {k: v for k, v in cs.items()}
    write(eid, row)
    return 0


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
        assert eid in [e for c in ORDER for e in case_entries(c)] + var_entries(), eid
        sys.exit(run_entry(eid))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
__EOF_E30__
mv -f code/e30_gpu.py.deploytmp code/e30_gpu.py
mkdir -p code; cat > code/var_queue.txt.deploytmp <<'__EOF_E30__'
# E30 diagnostic queue (one change per arm vs the NEW cell); run inside the case chain after its own entries
VAR|B2_64|x1|base
VAR|B2_64|x1|limlog
VAR|B2_64|x1|frozenlim
VAR|B2_64|x1|armgt
VAR|B2_64|x1|floor2
VAR|B2_64|x10|unstart
VAR|B2_64|x20|unstart
VAR|BLOBcm_64|x100|unstart
VAR|BLOBcm_64|x2|tight
VAR|BLOBcm_64|x5|tight
VAR|BLOBcm_64|x10|tight
VAR|BLOBcm_64|x2|eps01
VAR|BLOBcm_64|x2|eps10
VAR|KHr_64|x2|tight
VAR|KHr_64|x5|tight
VAR|KHr_64|x10|tight
VAR|TGVm_64|x2|tight
VAR|TGVm_64|x5|tight
VAR|BLOBcm_64|x2|start4
VAR|KHr_64|x2|start4
VAR|KHr_64|x5|start4
VAR|TGVm_64|x2|start4
VAR|BLOBcm_64|x5|start4
VAR|SLABprm_64|x5|armg
VAR|SLABprm_64|x5|unstart
VAR|SLABprm_64|x5|limlog
VAR|SLABprm_64|x5|frozenlim
__EOF_E30__
mv -f code/var_queue.txt.deploytmp code/var_queue.txt
chmod +x code/*.sh code/*.slurm 2>/dev/null || true
sha256sum code/e30_gpu.py code/var_queue.txt
