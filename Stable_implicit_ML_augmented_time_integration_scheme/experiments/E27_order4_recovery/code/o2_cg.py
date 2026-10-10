"""E27 lane O2 (coordinator 2026-10-10 ~05:00, from E28 T1): heat-CG tolerance inside the kappa' preconditioner as a
cost / stability candidate.  ONE change against the GATE cell (o1_gate.run_new_gate: pe_run weights, production
Horner form, E25 guard WITH the floor band, deterministic XLA ops, hot bump from u0 = u_n): the frozen-kappa Jacobi-CG
tolerance of the 6c heat factors tau_cg = 1e-3 (production; the gate's own entries are the baseline) -> 1e-5, 1e-7.
The predictor's CG tolerance (tau_cg_pred) is unchanged.  o1_gate / o1_gpu / e26_gpu are imported READ-ONLY; every
output path is redirected to results/O2/CG (entries, steps, slices) and /orcd/pool/005/sanaamz/E27/O2/cg (checkpoints,
one folder per tolerance so a checkpoint can never be resumed by another variant).
Entries: CG|<case>|x<M>|<tol>   (tol in {1e-05, 1e-07})
Imports jax only inside --entry -> Slurm GPU jobs only.
    python o2_cg.py --entries | --next | --remaining | --entry ID
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
RES = os.environ.get("O2CG_RES") or os.path.join(E27, "results", "O2", "CG")
ENT = os.path.join(RES, "entries")
POOL = "/orcd/pool/005/sanaamz/E27/O2/cg"
if HERE not in sys.path:
    sys.path.insert(0, HERE)
# PHASE 2 (2026-10-10): entries of kind P2 / PC run on the PROVISIONAL BASE = results/GATE_TP/config.json (pe_pfloor,
# 6c in temperature form; o1_gate.run_new_gate installs both from that config).  Decided from argv BEFORE o1_gate is
# imported (o1_gate reads GATE_RES at import); --next / --remaining need no config.
if any(x.startswith(("P2|", "P2__", "PC|", "PC__", "TL|", "TL__", "TR|", "TR__")) for x in sys.argv[1:]):
    os.environ["GATE_RES"] = os.path.join(E27, "results", "GATE_TP")
import o1_gate as GT  # noqa: E402  (pure python at import; sets Z paths to GATE -> re-redirected below)

Z, F, O, GD, GB = GT.Z, GT.F, GT.O, GT.GD, GT.GB
CELLS = [("TGVL_128", "gt", 20), ("TGVL_128", "gt", 120), ("Q1a_128", "g", 20), ("Q1a_128", "g", 400),
         ("HOT_64", "ii5g", 200), ("HOT_64", "ii5g", 1000)]
TOLS = ("1e-05", "1e-07")


# inner (GCRO) tolerance family (added 2026-10-10 01:50 EDT): the strong-heater 1000 h step that fails by a chord stall
# at tau_in 3e-2 converged to round-off with tau_in 1e-8 (O2 SD tight+reset); ONE change tau_in, production stop + band
TI_CELLS = [("H1_128", "g", 1000), ("H1_128", "g", 450)]
TI_TOLS = ("3e-03", "3e-04")
ARM = {c: a for c, a, _ in CELLS + TI_CELLS + [("TGVL_128", "gt", 0), ("H1_128", "g", 0), ("TGVL_128L", "gt", 0)]}


# stop-rule family (added 2026-10-10 02:05 EDT): on the strong heater the true residual is non-monotone for ONE pass
# (1 -> 3.8e-3 -> 5.1e-3 -> 9e-5 -> ... in the tight run) and the floor rule (first pass without a 10 % decrease =
# floor; floor > 1e-3 |G0| -> FAIL) kills a converging step.  ONE change 'stall2': the floor is registered only after
# TWO consecutive passes without a 10 % decrease; everything else = the gate configuration (band included).
ST_CELLS = [("H1_128", "g", 1000), ("H1_128", "g", 450), ("TGVL_128", "gt", 150), ("TGVL_128", "gt", 120),
            ("TGVL_128", "gt", 20), ("Q1a_128", "g", 400)]


# stall2 follow-ups (2026-10-10 02:35 EDT): beyond the rescued cells, the hot bump (gate arm ii5g), replicas
ST2_CELLS = [("H1_128", "g", 1500), ("H1_128", "g", 2250), ("H1_128", "g", 3000), ("Q1a_128", "g", 540),
             ("Q1a_128", "g", 900), ("HOT_64", "ii5g", 200), ("HOT_64", "ii5g", 1000), ("HOT_64", "ii5g", 3000)]


P2_IDENT = [("TGVL_128", 20), ("TGVL_128", 120), ("H1_128", 450), ("Q1a_128", 300), ("HOT_64", 200)]
P2_CEIL = [("H1_128", 1000), ("H1_128", 1500), ("H1_128", 2250), ("Q1a_128", 400), ("Q1a_128", 540), ("Q1a_128", 675),
           ("Q1a_128", 900), ("HOT_64", 1000), ("HOT_64", 3000), ("TGVL_128", 150), ("TGVL_128", 200)]
PC_CELLS = [("Q1a_128", 50), ("Q1a_128", 90), ("Q1a_128", 300), ("Q1a_128", 400), ("H1_128", 90), ("H1_128", 450),
            ("H1_128", 1000)]


# Taylor-Green beyond 200x (PHASE 2): a LONG window, 1600 h_RK3 from the same t0, own RK3 h/4 reference in the O2 pool
TL_LADDER = [200, 300, 400, 600, 800]


def add_long_tg_case():
    cs = dict(Z.CASES["TGVL_128"])
    cs.update(K=1600, ladder=list(TL_LADDER), lock=[], cbase=[100], ref="own", diag=None)
    Z.CASES["TGVL_128L"] = cs
    Z.REFDIR = "/orcd/pool/005/sanaamz/E27/O2/ref"       # own reference files (never E26's or E17's folders)
    Z.bind()


def entries():
    return (["P2|%s|x%d|stall2g" % (c, M) for c, M in P2_IDENT + P2_CEIL]
            + ["TR|TGVL_128L|ref|h4"] + ["TL|TGVL_128L|x%d|stall2g" % M for M in TL_LADDER[1:]]
            + ["P2|H1_128|x1500|stall2gr2", "P2|Q1a_128|x540|stall2gr2"]
            + ["PC|%s|x%d|1e-05" % (c, M) for c, M in PC_CELLS]
            + ["TI|%s|x%d|%s" % (c, M, t) for t in TI_TOLS for c, _, M in TI_CELLS]
            + ["ST|%s|x%d|stall2" % (c, M) for c, _, M in ST_CELLS]
            # (PHASE 2: the stall2g ceiling / identity / replica cells run on the provisional base as P2 entries;
            #  the gate-config stall2g copies queued earlier are dropped - superseded before they ran)
            + ["CG|%s|x%d|%s" % (c, M, t) for t in TOLS for c, _, M in CELLS])


def make_stall2(base, guard=False):
    """stall2: the floor is registered only after TWO consecutive passes without a 10 % decrease of the true |G|
    (O1's 'floor2' hides only the FIRST stall of a step; stall2 can defer several non-consecutive stalls).
    guard=True ('stall2g', coordinator 2026-10-10): fail at once ('FAIL_divergence_guard') if |G_k| > 10 |G0| or the
    residual is non-finite -- part of the stall2g definition."""
    import math as _m
    if guard and "FAIL_divergence_guard" not in Z.X.FAIL_KINDS:
        Z.X.FAIL_KINDS = tuple(Z.X.FAIL_KINDS) + ("FAIL_divergence_guard",)
        F.FAIL_KINDS = tuple(F.FAIL_KINDS) + ("FAIL_divergence_guard",)

    class Stall2Rule(base):
        def __init__(self, g0, st):
            super().__init__(g0, st)
            self._o2_run = 0
            self._o2_deferred = 0

        def update(self, g):
            if guard and (not _m.isfinite(g) or g > 10.0 * self.g0):
                acc, kind, thr = super().update(g)               # logged by the base rule, then overridden
                if self.log:
                    self.log[-1]["clause_base"] = kind
                    self.log[-1]["clause"] = "FAIL_divergence_guard"
                STALL["guard_fired"] = STALL.get("guard_fired", 0) + 1
                return True, "FAIL_divergence_guard", thr
            prev = self.hist[-1]
            defer = False
            if (self.floor is None and _m.isfinite(g) and _m.isfinite(prev) and g >= 0.9 * prev):
                self._o2_run += 1
                defer = self._o2_run < 2
            else:
                self._o2_run = 0
            if not defer:
                return super().update(g)
            self.hist.append(float("inf"))                  # the base rule sees no stall on this pass
            try:
                out = super().update(g)
            finally:
                del self.hist[-2]
            self._o2_deferred += 1
            STALL["deferred"] = STALL.get("deferred", 0) + 1
            if self.log:
                self.log[-1]["o2_stall_deferred"] = True
            return out
    Stall2Rule.__name__ = "Stall2Rule"
    return Stall2Rule


STALL = {}


MAX_ATTEMPTS = 3


def attempts_bump(eid, d):
    q = os.path.join(RES, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(q), exist_ok=True)
    n = (int(open(q).read().strip() or 0) if os.path.exists(q) else 0) + d
    with open(q + ".tmp", "w") as fh:
        fh.write("%d\n" % n)
    os.replace(q + ".tmp", q)
    return n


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
    kinds = os.environ.get("O2CG_KINDS", "")
    kf = os.path.join(os.path.dirname(RES), "KINDS_%s" % os.environ.get("SLURM_JOB_ID", "none"))
    if os.path.exists(kf):
        kinds = open(kf).read().strip()
    kl = kinds.replace("+", ",").split(",")
    if "ST" in kl:
        kl += ["P2", "PC"]                                # PHASE 2: the queued 'ST' chain link runs the base cells
    ok = (lambda e: e.split("|")[0] in kl) if kinds else (lambda e: True)
    return next((e for e in entries() if not done(e) and ok(e)), "")


def log(msg):
    os.makedirs(os.path.join(E27, "logs"), exist_ok=True)
    with open(os.path.join(E27, "logs", "progress_O2cg.log"), "a") as fh:
        fh.write("%s [%s] %s\n" % (GT.A4._now(), os.environ.get("SLURM_JOB_ID"), msg))
    print(msg, flush=True)


def redirect(tol):
    for k, v in (("RES", RES), ("ENT", ENT), ("STEPS", os.path.join(RES, "steps_%s" % tol)),
                 ("SLICES", os.path.join(RES, "slices")), ("POOL", POOL), ("CKPT", os.path.join(POOL, "ckpt_%s" % tol)),
                 ("REFDIR", "/orcd/pool/005/sanaamz/E26/ref")):
        setattr(Z, k, v)
    Z.bind()
    Z.log = log
    GT.A4.log = log


def sums(row):
    ss = row.get("steps") or []
    return {"passes": sum(int(s.get("passes") or 0) for s in ss),
            "inner_its": sum(sum(x or 0 for x in (s.get("inner_its_per_pass") or [])) for s in ss),
            "cg_its_heat": sum(int(s.get("cg_its_heat") or 0) for s in ss),
            "cg_its_total": sum(int(s.get("cg_its_total") or 0) for s in ss),
            "n_L_frozen": sum(int(s.get("n_Lk") or 0) for s in ss),
            "n_L_exact": sum(int(s.get("n_L") or 0) for s in ss),
            "f_raw_steps": sum(int(s.get("n_f") or 0) for s in ss),
            "wall_steps_s": sum(float(s.get("wall_s") or 0.0) for s in ss),
            "clauses": {k: sum(1 for s in ss if s.get("stop_fired") == k) for k in set(s.get("stop_fired") for s in ss)},
            "failed_at": next((s.get("j") for s in ss if s.get("failed")), None)}


def run_ref_long(eid):
    """RK3 at h_RK3/4 from u0 over 1600 h_RK3 (E26 run_ref, counted linear-weight f), states saved at every checkpoint
    of the long case into /orcd/pool/005/sanaamz/E27/O2/ref/TGVL_128L/; self-check: the stored state at 400 h must equal
    E17's certified h/4 reference to <= 1e-12 (same recipe)."""
    import numpy as np
    redirect("ref")
    Z._imports(False)
    redirect("ref")
    add_long_tg_case()
    GB.install(F, "TGVr", band=True)
    cx = Z.make_ctx("TGVL_128L")
    row = Z.guarded(Z.run_ref, cx, "TGVL_128L")
    if row is None:
        return
    if row.get("status") == "ok":
        a = np.load(Z.ref_file("TGVL_128L", 400))
        b = np.load(os.path.join(Z.E17_REFDIR, "TGVL_128", "h4_000400.npy"))
        row["selfcheck_vs_E17_400h_max_rel"] = float(np.max(np.abs(a - b)) / np.max(np.abs(b)))
    prov = {p: O.sha_file(os.path.join(HERE, p)) for p in ("o2_cg.py", "o1_gate.py")}
    Z.atomic_json(first_wins(eid), {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
                               "node": os.environ.get("SLURMD_NODENAME"), "partition": os.environ.get("SLURM_JOB_PARTITION"),
                               "finished_utc": GT.A4._now(), "code_sha256": prov})
    log("recorded %s status=%s" % (eid, row.get("status")))


def run_entry(eid):
    if not done(eid):
        if attempts_bump(eid, +1) > MAX_ATTEMPTS:            # restartable on mit_preemptable: preempted runs retry,
            Z.atomic_json(first_wins(eid), {"entry_id": eid, "row": {"status": "not_run:attempts_exhausted"},
                                       "job_id": os.environ.get("SLURM_JOB_ID")})   # crash loops stop at 3
            return
    if done(eid):
        print("already recorded: %s" % eid)
        return
    kind, case, Mx, tol = eid.split("|")
    if kind == "TR":
        return run_ref_long(eid)
    if kind == "TL":
        nxt = "TR|TGVL_128L|ref|h4"
        if not done(nxt):
            print("== %s refused: reference not recorded" % eid)
            attempts_bump(eid, -1)
            return
    M = int(Mx[1:])
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + GT.DETFLAG).strip()
    redirect(tol)
    if case == "TGVL_128L":
        add_long_tg_case()
    cs = Z.CASES[case]
    Z._imports(bool(cs.get("hot")))
    redirect(tol)                                         # _imports re-binds module paths: redirect again
    if case == "TGVL_128L":
        add_long_tg_case()
    Z.ORIG.setdefault("E1Rule", F.E1Rule)
    GB.install(F, cs["fam"], band=True)
    assert GB.GUARD["c"] == 1e-3 and GB.BAND["on"] and GB.BAND["gcro_patched"], (GB.GUARD, GB.BAND)
    if cs.get("hot"):
        Z.X.CONF["heater"] = dict(Z.X.CONF["heater"], items=GD.e1_items("heater"), e10_variant="V135")
    if kind in ("P2", "PC", "TL"):
        assert GT.config().get("set") == "pe_pfloor" and GT.config().get("heat_form") == "T", GT.config()
    if kind == "CG" or kind == "PC":
        F.P.NEW = dict(F.P.NEW, tau_cg=float(tol))       # THE one change (heat-CG tolerance)
    elif kind in ("ST", "P2", "TL"):
        F.E1Rule = make_stall2(F.E1Rule, guard=tol.startswith("stall2g"))   # THE one change (+ divergence guard)
    else:
        oc = F.arm_conf                                  # THE one change (GCRO inner tolerance tau_in)
        F.arm_conf = lambda c_, a_: dict(oc(c_, a_), tau_in=float(tol))
    log("start %s tau_cg %s tau_in %s (job %s, %s)" % (eid, F.P.NEW["tau_cg"], tol if kind == "TI" else "conf", os.environ.get("SLURM_JOB_ID"),
                                              os.environ.get("SLURMD_NODENAME")))
    cx = Z.make_ctx(case)
    O._capture()
    t0 = time.perf_counter()
    row = Z.guarded(GT.run_new_gate, cx, case, M, ARM[case])
    if row is None:
        return
    row["tau_cg"] = float(tol) if kind in ("CG", "PC") else F.P.NEW.get("tau_cg")
    row["tau_in"] = float(tol) if kind == "TI" else None
    row["one_change"] = {"CG": "tau_cg", "PC": "tau_cg (provisional base)", "TI": "tau_in",
                         "ST": "stall2 (floor after two consecutive no-progress passes)",
                         "P2": "stall2 + divergence guard (provisional base: pe_pfloor, T-form 6c)",
                         "TL": "stall2g, provisional base, LONG Taylor-Green window (1600 h_RK3, own reference)"}[kind]
    row["base"] = GT.config().get("set"), GT.config().get("heat_form", "prod")
    row["stall2_deferred"] = STALL.get("deferred", 0)
    row["stall2_guard_fired"] = STALL.get("guard_fired", 0)
    row["tau_cg_pred"] = F.P.NEW.get("tau_cg_pred")
    row["o2_sums"] = sums(row)
    row["entry_wall_s"] = time.perf_counter() - t0
    row["guard"] = dict(GB.GUARD)
    prov = {p: O.sha_file(os.path.join(HERE, p)) for p in ("o2_cg.py", "o1_gate.py", "o1_gpu.py", "e27_gpu.py")}
    rec = {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
           "node": os.environ.get("SLURMD_NODENAME"), "partition": os.environ.get("SLURM_JOB_PARTITION"),
           "finished_utc": GT.A4._now(), "code_sha256": prov}
    Z.atomic_json(first_wins(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


def main():
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in entries()))
    elif "--next" in a:
        print(next_entry().replace("|", "__"))
    elif "--remaining" in a:
        kinds = os.environ.get("O2CG_KINDS", "")
        kl = kinds.replace("+", ",").split(",") + (["P2", "PC"] if "ST" in kinds else [])
        print(sum(0 if (done(e) or (kinds and e.split("|")[0] not in kl)) else 1 for e in entries()))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in entries(), eid
        run_entry(eid)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
