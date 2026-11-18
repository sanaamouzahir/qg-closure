"""bn_census.py -- Stage A of spec v1 (§6): plain HERM on every FIT / SELECT / TEST case x every rung of §5, scalars only;
then the per-step rows and the census table; checks C1 (settings), C2 (unit test), C3 (identity), C4, C5.
Everything (cases, ladders, thresholds, gate) comes from the config; paths from the command line.  No jax here.
    python -B bn_census.py plan    --config CFG --out RUN [--cs16-run CS16RUN]
    python -B bn_census.py checks  --config CFG --out RUN --cs16-run CS16RUN     C1 record, C2 test, C3 runs + compare
    python -B bn_census.py runs    --config CFG --out RUN --cs16-run CS16RUN     the census pool (cs.run_dag + cs9 rules)
    python -B bn_census.py tables  --config CFG --out RUN [--solver-root DIR]    per-step rows, census table, C4, C5
--solver-root (tables only): read HERM folders laid out <root>/<case>/N<NNNN>/plain (default RUN/solver/HERM), e.g. the
cs16 sweep's own records for a dry test.
Outputs (RUN/census/): steps.csv (one row per step, §6), census.csv / census.md (one row per (case, rung)),
c4.csv, c5.csv, gate_open_rule.txt, provenance.json.  STOP after this stage (spec §6): nothing here writes arrays."""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
for _d in (os.path.join(INL, "cs16"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import bn_classes as BC  # noqa: E402

PY = sys.executable
STEP_COLS = ("case", "flow", "kappa0", "split", "rung", "dt", "n", "t_mid", "third", "class", "class_alt17", "passes", "reject_pass",
             "reason", "late_rate", "max_rate_from2", "w_kind", "gate_open_passes_G1_G5", "gate_open_ks",
             "rates", "d_over_floor", "ch19_25_gate_open")
CENSUS_COLS = ("case", "flow", "kappa0", "split", "rung", "dt", "steps", "F", "M", "S", "L", "W",
               "alt17_F", "alt17_M", "alt17_S", "alt17_L", "alt17_W",
               "late_F", "late_M", "late_S", "late_L", "late_W", "gate_open_per_step", "gate_open_per_eligible_step",
               "status")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def load_cfg(p):
    c = json.load(open(p))
    c["_path"], c["_sha256"] = os.path.abspath(p), sha(p)
    return c


def cases_of(cfg):
    """[(label, flow, kappa0, split, built)] from the config split + labels; the optional TEST build behind its flag"""
    out = []
    for split in ("FIT", "SELECT", "TEST"):
        for flow, ks in cfg["split"][split].items():
            for k in ks:
                lab = cfg["case_labels"][flow].get(repr(float(k)))
                if lab is None:
                    raise SystemExit("config: no case label for %s kappa0 %r" % (flow, k))
                built = True
                if flow == "KH" and abs(float(k) - 0.0101) < 1e-12:
                    built = bool(cfg["build_optional"]["KH_0p0101"])
                out.append((lab, flow, float(k), split, built))
    return out


def rungs_of(cfg, flow):
    return [int(x) for x in cfg["ladders"][flow]]


def run_root(out):
    return os.path.join(out, "solver", "HERM")


def task_env(cfg, label, cs16_run):
    import cs_case as CC
    e = dict(IL_REC_OFF="1")
    if label in CC.CASES:                                 # sweep labels: the cs16 run's case roots (read only)
        e.update(LTJ_CASE_ROOT=os.path.join(cs16_run, "cases"), G10P_SRC_OUT=os.path.join(cs16_run, "ref_out"),
                 G10P_SRC_WORK=os.path.join(cs16_run, "ref_work"), G10P_PRICE_ROOT=os.path.join(cs16_run, "prices"))
    return e


def plan(a, cfg):
    P = dict(config=cfg["_path"], config_sha256=cfg["_sha256"], cs16_run=a.cs16_run, created=time.strftime("%F %T"),
             tree=os.environ.get("S5_CODE_ROOT"), job=os.environ.get("SLURM_JOB_ID"), tasks=[], not_built=[])
    for lab, flow, k, split, built in cases_of(cfg):
        for n in rungs_of(cfg, flow):
            if not built:
                P["not_built"].append(dict(case=lab, flow=flow, kappa0=k, split=split, rung=n,
                                           why="config build_optional.KH_0p0101 false (ruling 4 pending)"))
                continue
            P["tasks"].append(dict(id="census_%s_N%04d" % (lab, n), case=lab, flow=flow, kappa0=k, split=split, N=n))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "census_plan.json"), "w") as fh:
        json.dump(P, fh, indent=1)
    print("plan: %d runs, %d not built -> %s" % (len(P["tasks"]), len(P["not_built"]),
                                                  os.path.join(a.out, "census_plan.json")))
    return P


def herm_cmd(o, label, n, max_steps=None, entry="bn_herm.py"):
    cmd = [PY, "-B", os.path.join(CODE, entry), "run", "--case", label, "--N", str(n), "--arm", "plain", "--out", o,
           "--no-save", "--no-eps"]
    if entry != "bn_herm.py":                             # cs_solver.py / wp_solver.py take the arm name first
        cmd = [PY, "-B", entry, "HERM", "run"] + cmd[4:]          # cmd[4:] starts at --case (fix 18 Nov, job 29556590)
    if max_steps:
        cmd += ["--max-steps", str(int(max_steps))]
    return cmd


def pool(out, tasks, label, nproc):
    import cs
    import cs9  # noqa: F401  (packing check vs the card total, OOM retry: patches cs.run_dag / cs.given_up)
    return cs.run_dag(out, tasks, nproc, label)


def runs(a, cfg):
    import cs
    P = json.load(open(os.path.join(a.out, "census_plan.json")))
    T = []
    for t in P["tasks"]:
        o = run_root(a.out)
        T.append(cs.Task(t["id"], herm_cmd(o, t["case"], t["N"]), dict(task_env(cfg, t["case"], a.cs16_run), NOF_OUT=o),
                         "solver", (), float(t["N"]) * (2.0 if t["flow"] == "KH" else 1.0),
                         done=lambda t=t: os.path.isfile(os.path.join(run_root(a.out), t["case"], "N%04d" % t["N"],
                                                                     "plain", "bn_scalars.csv")) and
                         os.path.isfile(os.path.join(run_root(a.out), t["case"], "N%04d" % t["N"], "plain",
                                                     "summary.json"))))
    return pool(a.out, T, "census, %d runs" % len(T), int(os.environ.get("BN_NPROC", cfg["job"]["max_procs"])))


def checks(a, cfg):
    """C1: the settings record of the census (gate block of the config, plain HERM's live piece setting);
    C2: test_bn_gate.py (the q_d rate test and the gate, CPU toy); C3: per config C3 case, 20 steps:
    HERM (cs_solver/wp_solver, the deployed path) vs BN gate-forced-closed, and HERM vs bn_herm (the census entry, its
    record-only hook) -> bn_c3cmp.  Any failure -> rc != 0 (the job stops before the census)."""
    import cs
    import cs_case as CC
    D = os.path.join(a.out, "checks")
    os.makedirs(D, exist_ok=True)
    res = dict(created=time.strftime("%F %T"), config_sha256=cfg["_sha256"])
    g = cfg["gate"]
    res["C1"] = dict(G1=g["G1_k_min"], G2="plain pre-test (floor; theta on full steps), before the net",
                     G3=g["G3_q_lower"], G4=g["G4_q_upper"], G5=g["G5_level"],
                     G6=dict(channels=g["G6_channels"], margin=g["G6_margin"],
                             ranges="from the FIT set at assembly (not defined at Stage A; census records the scalars)"),
                     rate_test_after_net=g["rate_test_after_net_reads"], stop_full_reads=g["stop_full_reads"],
                     exit_rule_generation=g["exit_rule_generation"], census_arm="plain HERM (substep_net off, no net)")
    c1_ok = (str(g["G5_level"]) == "full") and float(g["G4_q_upper"]) < 1e299 and 0 < float(g["G3_q_lower"]) < 1 \
        and g["exit_rule_generation"] == "off"
    res["C1"]["ok"] = bool(c1_ok)
    r = subprocess.run([PY, "-B", os.path.join(CODE, "test_bn_gate.py")], capture_output=True, text=True,
                       env=dict(os.environ, JAX_PLATFORMS="cpu"))
    res["C2"] = dict(rc=r.returncode, tail=r.stdout[-3000:], err=r.stderr[-1000:])
    steps = int(cfg["checks"]["C3_steps"])
    T, pairs = [], []
    for flow, lab in cfg["checks"]["C3_cases"].items():
        n = int(cfg["checks"]["C3_rungs"][flow])
        e = task_env(cfg, lab, a.cs16_run)
        entry = os.path.join(INL, "cs16", "cs_solver.py") if lab in CC.CASES else os.path.join(INL, "wp16",
                                                                                                "wp_solver.py")
        o_h, o_c, o_b = (os.path.join(D, "c3", v) for v in ("herm", "census_entry", "bn_closed"))
        T.append(cs.Task("c3_herm_%s" % lab, herm_cmd(o_h, lab, n, steps, entry=entry), dict(e, NOF_OUT=o_h),
                         "solver", (), 2.0))
        T.append(cs.Task("c3_census_%s" % lab, herm_cmd(o_c, lab, n, steps), dict(e, NOF_OUT=o_c), "solver", (), 2.0))
        cb = [PY, "-B", os.path.join(CODE, "bn_run.py"), "--bn-config", cfg["_path"], "--bn-mode", "closed", "run",
              "--case", lab, "--N", str(n), "--out", o_b, "--no-save", "--no-eps", "--max-steps", str(steps)]
        eb = dict(e, NOF_OUT=o_b, IL_DATA_ROOT=os.path.join(o_b, "no_rec"), N2D3_NET=os.environ.get("BN_C3_NET", ""),
                  N2D3_NET_SHA256=os.environ.get("BN_C3_NET_SHA256", ""), N2D3_V3_NET_STOP_READS="D")
        T.append(cs.Task("c3_bn_%s" % lab, cb, eb, "solver", (), 2.0))
        sub = lambda o, arm: os.path.join(o, lab, "N%04d" % n, arm + "_smoke")   # noqa: E731
        pairs.append((lab, sub(o_h, "plain"), sub(o_c, "plain"), sub(o_b, "BN")))
    rc_pool = pool(D, T, "C3 identity runs", len(T))
    res["C3"] = dict(pool_rc=rc_pool, steps=steps, pairs=[])
    c3_ok = rc_pool == 0
    for lab, dh, dc, db in pairs:
        for what, other in (("bn_closed", db), ("census_entry", dc)):
            j = os.path.join(D, "c3_%s_%s.json" % (lab, what))
            rr = subprocess.run([PY, "-B", os.path.join(CODE, "bn_c3cmp.py"), "--herm", dh, "--bn", other, "--json", j],
                                capture_output=True, text=True)
            res["C3"]["pairs"].append(dict(case=lab, vs=what, rc=rr.returncode, out=rr.stdout[-1500:]))
            c3_ok = c3_ok and rr.returncode == 0
    res["C3"]["ok"] = bool(c3_ok)
    ok = c1_ok and r.returncode == 0 and c3_ok
    res["ok"] = bool(ok)
    with open(os.path.join(D, "checks_C1_C2_C3.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("checks: C1 %s, C2 rc %d, C3 %s -> %s" % (c1_ok, r.returncode, c3_ok, "OK" if ok else "FAIL"))
    return 0 if ok else 4


# ------------------------------------------------------------------------------------------------ tables
def _list(x):
    return BC.parse_list(x)


def read_solver_dir(d, cc, gate, cc_alt=None):
    """per-step rows of one HERM run folder + the window (t0, T) and dt"""
    steps = BC.classify_solves_csv(os.path.join(d, "solves.csv"), cc)
    alt = {s["step"]: s["cls"] for s in BC.classify_solves_csv(os.path.join(d, "solves.csv"), cc_alt)}         if cc_alt is not None else {}
    row = json.load(open(os.path.join(d, "row.json")))
    dt = float(row["dt"])
    N = int(row.get("N") or row.get("Nt"))
    T = float(row.get("T") or row.get("t_end"))
    t0 = T - N * dt
    tmid = {}
    with open(os.path.join(d, "steps.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                tmid[int(r["step"])] = 0.5 * (float(r["t_from"]) + float(r["t"]))
            except (TypeError, ValueError):
                pass
    sc = {}
    p = os.path.join(d, "bn_scalars.csv")
    if os.path.isfile(p):
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    sc[(int(r["step"]), int(r["k"]))] = [float(r["ch%d" % c]) for c in range(19, 26)]
                except (TypeError, ValueError):
                    pass
    lo, hi, k1 = float(gate["G3_q_lower"]), float(gate["G4_q_upper"]), int(gate["G1_k_min"])
    out = []
    for s in steps:
        rates, D = s["rates"], s["D"]
        last = len(rates) - 1
        stop_last = s["reason"] in BC.ACCEPT_REASONS
        ks = [k for k, r in enumerate(rates) if k >= k1 and r is not None and lo < r <= hi
              and not (stop_last and k == last)]
        fl = float(s["floor"]) * float(s["nu"]) if s["floor"] is not None and s["nu"] is not None else None
        tm = tmid.get(s["step"])
        third = None if tm is None else min(3, 1 + int(3.0 * (tm - t0) / (T - t0)))
        out.append(dict(n=s["step"], cls=s["cls"], cls_alt=alt.get(s["step"]), passes=s["passes"], reject_pass=s["reject_pass"], reason=s["reason"],
                        late_rate=s["late_rate"], max_rate_from2=s["max_rate_from2"], w_kind=s["w_kind"],
                        gate_ks=ks, rates=rates, d_over_floor=[(x / fl if (x is not None and fl) else None) for x in D],
                        t_mid=tm, third=third, sc=[sc.get((s["step"], k)) for k in ks]))
    return out, dt, N, (t0, T)


def fmt(x, nd=4):
    return "" if x is None else ("%.*g" % (nd, x))


def tables(a, cfg):
    cc, g = cfg["classes"], cfg["gate"]
    root = a.solver_root or run_root(a.out)
    C = os.path.join(a.out, "census")
    os.makedirs(C, exist_ok=True)
    srows, crows = [], []
    for lab, flow, k, split, built in cases_of(cfg):
        for n in rungs_of(cfg, flow):
            d = os.path.join(root, lab, "N%04d" % n, "plain")
            base = dict(case=lab, flow=flow, kappa0=k, split=split, rung=n)
            if not built:
                crows.append(dict(base, status="not built (ruling 4)"))
                continue
            if not os.path.isfile(os.path.join(d, "solves.csv")):
                crows.append(dict(base, status="missing run"))
                continue
            st, dt, N, win = read_solver_dir(d, cc, g, cfg.get("classes_alt17"))
            for s in st:
                srows.append(dict(base, dt=dt, n=s["n"], t_mid=fmt(s["t_mid"], 10), third=s["third"], **{
                    "class": s["cls"]}, class_alt17=s["cls_alt"], passes=s["passes"], reject_pass=s["reject_pass"], reason=s["reason"],
                    late_rate=fmt(s["late_rate"]), max_rate_from2=fmt(s["max_rate_from2"]), w_kind=s["w_kind"],
                    gate_open_passes_G1_G5=len(s["gate_ks"]), gate_open_ks=json.dumps(s["gate_ks"]),
                    rates=json.dumps([None if r is None else round(r, 6) for r in s["rates"]]),
                    d_over_floor=json.dumps([None if r is None else float("%.6g" % r) for r in s["d_over_floor"]]),
                    ch19_25_gate_open=json.dumps(s["sc"])))
            cnt = BC.census_counts([dict(cls=s["cls"]) for s in st])
            cna = {"alt17_" + k: v for k, v in BC.census_counts([dict(cls=s["cls_alt"]) for s in st if s["cls_alt"]]).items()}
            lm = {c: statistics.median([s["late_rate"] for s in st if s["cls"] == c and s["late_rate"] is not None])
                  if any(s["cls"] == c and s["late_rate"] is not None for s in st) else None for c in "FMSLW"}
            el = [s for s in st if s["cls"] in cc["eligible"]]
            crows.append(dict(base, dt=dt, steps=len(st), **cnt, **cna, **{"late_" + c: fmt(lm[c], 3) for c in "FMSLW"},
                              gate_open_per_step=fmt(sum(len(s["gate_ks"]) for s in st) / max(1, len(st)), 3),
                              gate_open_per_eligible_step=fmt(sum(len(s["gate_ks"]) for s in el) / max(1, len(el)), 3),
                              status="ok"))
    write_csv(os.path.join(C, "steps.csv"), srows, STEP_COLS)
    write_csv(os.path.join(C, "census.csv"), crows, CENSUS_COLS)
    c4 = c4_table(srows, cfg)
    write_csv(os.path.join(C, "c4.csv"), c4, ("case", "split", "class", "eligible_steps_after_drop", "need", "ok"))
    c5 = c5_table(srows, cfg)
    write_csv(os.path.join(C, "c5.csv"), c5, ("channel", "fit_min", "fit_max", "lo_margin", "hi_margin", "case",
                                              "split", "min", "max", "inside"))
    md = census_md(crows, c4, c5, cfg)
    with open(os.path.join(C, "census.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    with open(os.path.join(C, "gate_open_rule.txt"), "w") as fh:
        fh.write("gate-open pass (census, no net): full step, k >= G1 (%s), plain rate in (G3 %s, G4 %s], not the stopping "
                 "pass (G2: the plain pre-test would stop there).  G5: full steps only.  G6 not applied (its ranges "
                 "come from the FIT set at assembly); the scalars of every gate-open pass are in steps.csv "
                 "ch19_25_gate_open (raw units).\n" % (g["G1_k_min"], g["G3_q_lower"], g["G4_q_upper"]))
    prov = dict(config=cfg["_path"], config_sha256=cfg["_sha256"], solver_root=os.path.abspath(root),
                written=time.strftime("%F %T"), tree=os.environ.get("S5_CODE_ROOT"), job=os.environ.get("SLURM_JOB_ID"),
                files={f: sha(os.path.join(C, f)) for f in ("steps.csv", "census.csv", "c4.csv", "c5.csv", "census.md")})
    with open(os.path.join(C, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=1)
    print("tables: %d step rows, %d census rows -> %s" % (len(srows), len(crows), C))
    return 0


def write_csv(p, rows, cols):
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def c4_table(srows, cfg):
    """C4: every (case, class) cell of FIT/SELECT has >= min distinct eligible steps (after dropping the first steps)"""
    drop, need = int(cfg["stage_b"]["drop_first_steps"]), int(cfg["stage_b"]["min_distinct_steps_per_cell"])
    out = {}
    for r in srows:
        if r["split"] == "TEST" or r["class"] not in cfg["classes"]["eligible"]:
            continue
        key = (r["case"], r["split"], r["class"])
        out.setdefault(key, 0)
        if int(r["n"]) >= drop:
            out[key] += 1
    return [dict(case=k[0], split=k[1], **{"class": k[2]}, eligible_steps_after_drop=v, need=need, ok=v >= need)
            for k, v in sorted(out.items())]


def c5_table(srows, cfg):
    """C5: per scalar input 19..25, the FIT range over gate-open passes of FIT runs (raw units, pooled over flows as
    the spec reads 'the fit set'), and every SELECT / TEST case's min / max against it with the G6 margin"""
    m = float(cfg["gate"]["G6_margin"])
    vals = {}
    for r in srows:
        for v in json.loads(r["ch19_25_gate_open"]):
            if v is None:
                continue
            for i, x in enumerate(v):
                vals.setdefault((r["split"], r["case"], i), []).append(x)
    out = []
    for i in range(7):
        fit = [x for (sp, _c, j), xs in vals.items() if sp == "FIT" and j == i for x in xs]
        if not fit:
            continue
        lo, hi = min(fit), max(fit)
        w = hi - lo
        for (sp, c, j), xs in sorted(vals.items()):
            if j != i or sp == "FIT":
                continue
            ins = (lo - m * w) <= min(xs) and max(xs) <= (hi + m * w)
            out.append(dict(channel=19 + i, fit_min=lo, fit_max=hi, lo_margin=lo - m * w, hi_margin=hi + m * w, case=c,
                            split=sp, min=min(xs), max=max(xs), inside=ins))
    return out


def census_md(crows, c4, c5, cfg):
    L = ["# Stage A census (spec v1 §6) -- plain HERM, scalars only", "",
         "Config sha256 %s. G3 = %s, G4 = %s, G5 = %s. Classes per §2 (config `classes`)." % (
             cfg["_sha256"][:12], cfg["gate"]["G3_q_lower"], cfg["gate"]["G4_q_upper"], cfg["gate"]["G5_level"]), "",
         "| case | split | κ₀ | steps in window | steps | F | M | S | L | W | late F | late M | late S | late L | late W | "
         "gate-open passes / step | / eligible step | status |", "|" + "---|" * 18]
    for r in crows:
        r = dict(r, alt="/".join(str(r.get("alt17_" + c, "")) for c in "FMSLW") if r.get("status") == "ok" else "")
        L.append("| %s |" % " | ".join(str(r.get(c, "")) for c in ("case", "split", "kappa0", "rung", "steps", "F", "M",
                                                                    "S", "L", "W", "alt", "late_F", "late_M", "late_S",
                                                                    "late_L", "late_W", "gate_open_per_step",
                                                                    "gate_open_per_eligible_step", "status")))
    L += ["", "## C4 (eligible steps per (case, class), first steps dropped)", "", "| case | split | class | steps | ok |",
          "|---|---|---|---|---|"] + ["| %s | %s | %s | %s | %s |" % (r["case"], r["split"], r["class"],
                                                                     r["eligible_steps_after_drop"], r["ok"]) for r in c4]
    L += ["", "## C5 (scalar inputs 19-25 vs the FIT range, raw units, margin %s)" % cfg["gate"]["G6_margin"], "",
          "| ch | case | split | min | max | FIT min | FIT max | inside |", "|---|---|---|---|---|---|---|---|"] + [
        "| %d | %s | %s | %.4g | %.4g | %.4g | %.4g | %s |" % (r["channel"], r["case"], r["split"], r["min"], r["max"],
                                                          r["fit_min"], r["fit_max"], r["inside"]) for r in c5]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "checks", "runs", "tables"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cs16-run", default=None)
    ap.add_argument("--solver-root", default=None)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    if a.cmd in ("checks", "runs") and not a.cs16_run:
        raise SystemExit("--cs16-run is required for %s" % a.cmd)
    return dict(plan=plan, checks=checks, runs=runs, tables=tables)[a.cmd](a, cfg) if a.cmd != "plan" else \
        (plan(a, cfg) and 0)


if __name__ == "__main__":
    sys.exit(main())
