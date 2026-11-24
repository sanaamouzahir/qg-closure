"""v2_stageb.py -- STAGE B of the HERMES 3-D training v2 (spec v1 7-9 + 12, rulings v2 R1/R7/R8/R9, item 17):
which steps, which passes, the arrays, the exact targets, the record index.  Additive: bn_select (v1 7-8, unchanged)
does the drawing; this file adds the v2 class column, the generation on the locked twin and the targets.

  classes   class_v2 = the alt17 class, except the exit rule's pass-budget rejects (ruling 17, PROVISIONAL): not wild
            (no rate > 1.5 from pass 2 before the rejecting pass, the budget_rows rule of bn_aprime) and rejecting pass
            (counted from 1) >= L_min -> L; earlier -> E (own quota, up to 150 per FIT case); wild -> W.
  config    derived in memory: classes.eligible += E, quotas.fit_per_case_per_round.E = 150 (ruling 17); written next to
            the selection with its sha (cfg_v2_stageb.json)
  select    census steps.csv (stage A') -> selected_steps.csv (bn_select.select_steps on class_v2) and
            selected_passes_netoff.csv (bn_select.netoff_passes: first gate-open pass + one seeded random, >= 2 floors)
            BEFORE any array; flags (cells under 100 distinct steps -> 'add rungs', reported, never more per step)
  tasks     one generation task per (case, rung) holding selected steps: max-steps = last selected step + 1
  gen       (one task, GPU) the twin = bn_lock_run (lock6 through hl_job10 / hl_driver, unchanged) with v2_rec
            capturing the selected steps' first full attempt and the picked passes; IDENTITY: every picked pass's
            |d_k| / floor must equal the census d_over_floor to 1e-5 (the census keeps 6 digits; else the task fails);
            then, on the same live scheme (the march finished), with TIGHT solves (v2_ops3d, 1e-12):
              u*     M / S / E: Picard continued from the attempt's last iterate to |d| <= 1e-12 nu (cap 400), Newton
                     (rhem3.fixed_point_full_nk, tol 1e-12) if that fails; L: Newton first (16 Nov ruling), Picard
                     polish; the method, residual, passes per step recorded; C6 = residual <= 1e-12 nu
              d_tight at every picked iterate; C7 = |d_tight - d_deployed| / |d| (reported; < 2 %)
            arrays (float64, npz): <data>/steps/<case>_N<rung>_s<n>.npz  (S_*, S_t, h, dt, u0, nu, e_ref, w, ustar)
                                   <data>/recs/<case>_N<rung>_s<n>_k<k>.npz (u, d_dep, d_tight, d_prev, D_prev)
            index rows (spec 12 columns) -> <data>/index_parts/<case>_N<rung>.csv
  index     merge the parts -> record_index.csv; quotas per case x class (C8), exclusions (C9), splits (C10)
  audit     eq_arms.precision_audit on the first 200 records (by index order) -> precision_audit.csv
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
BN = os.path.join(S5, "nn2_inloop1", "benign_v1")
for _d in (os.path.join(S5, "nn2_inloop1", "code"), os.path.join(S5, "nn2_netonoff", "code"),
           os.path.join(S5, "nn2_data_v3", "code"), BN, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import v2_unroll as U  # noqa: E402  (sys.path: this tree first)
import bn_select as BS  # noqa: E402
import bn_classes as BC  # noqa: E402

E_QUOTA = 150
REJECT_CLASSES = ("L", "E")
START_NEED_BYTES = int(1e9)            # v2_budget: a task starts only with >= 1 GB under the cap (one step + records)
REC_ARRAYS = 5                         # arrays per record file (u, d_dep, d_tight, d_prev, D_prev), each u-sized
MAX_TARGET_FAIL_FRAC = 0.05            # = il_roots IL_ROOTS_MAX_ERROR_FRAC (dropped solves allowed per task)
R_HIST = ("u", "um", "uq", "f", "fm", "fq", "Jf")
INDEX_COLS = ("rid", "case", "kappa0", "flow", "rung", "dt", "n", "level", "k", "source", "round", "split", "twin_class",
              "class_index_k", "class_count_k1",
              "twin_passes", "twin_reject_pass", "q_phi", "q_D", "q_d", "d_over_floor", "D_over_floor",
              "Dprev_over_floor", "net_prev", "ch19", "ch20", "ch21", "ch22", "ch23", "ch24", "ch25", "solve_tol",
              "ustar_residual_over_nu", "ustar_method", "label_rule", "fallback_last3", "seed", "sha256", "c7_rel", "census_d_over_floor",
              "step_file", "rec_file", "net_sha256", "nonconverged", "c8_off", "fd_map_residual", "fd_map_residual_source",
              "fd_off")


def say(m):
    print("[v2_stageb %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(p, rows, cols):
    BS.write_csv(p, rows, cols)


# ------------------------------------------------------------------------------------------------ classes / config
READINGS = ("index", "count")
PRIMARY = "index"        # main D18 (22 Nov; Sanaa's L/E boundary ruling pending): the solver's pass INDEX k, as the exit
                         # rule and the A' primary columns read it; the count reading (k + 1) is carried beside it


def class_v2(r, cfg, reading=PRIMARY):
    """ruling 17 on one census steps.csv row (alt17 otherwise); reading 'index': L iff the exit pass index k >= L_min,
    'count': iff k + 1 >= L_min (bn_aprime.budget_rows' rule)"""
    if r["reason"] != "pass_budget":
        return r["class_alt17"]
    cc = cfg["classes_alt17"]
    rates = BC.parse_list(r["rates"])
    rp = int(r["passes"]) - 1
    k0 = int(cc["rate_from_pass"])
    t2 = [x for x in rates[k0:rp] if x is not None]
    if any(not math.isfinite(float(x)) for x in t2) or (t2 and max(t2) > float(cc["wild_rate"])):
        return "W"
    kk = rp if reading == "index" else rp + 1
    return "L" if kk >= int(cc["L_min_reject_pass"]) else "E"


def derived_config(cfg):
    import copy
    c = copy.deepcopy(cfg)
    cls = dict(c["classes_alt17"])
    cls["eligible"] = list(cls["eligible"]) + (["E"] if "E" not in cls["eligible"] else [])
    c["classes"] = cls
    c["quotas"]["fit_per_case_per_round"]["E"] = E_QUOTA
    c["v2_stageb"] = dict(classes="class_v2 (alt17 + ruling 17 pass-budget L / E, provisional)", E_quota=E_QUOTA)
    return c


def select(cfg, census_csv, out):
    rows = read_csv(census_csv)
    for r in rows:
        r["class_v2"] = class_v2(r, cfg, "index")
        r["class_count_k1"] = class_v2(r, cfg, "count")
    dc = derived_config(cfg)
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "cfg_v2_stageb.json")
    with open(p, "w") as fh:
        json.dump(dc, fh, indent=1)
    sel, flags = BS.select_steps(dc, rows, "class_v2")
    write_csv(os.path.join(out, "selected_steps.csv"), sel, BS.SEL_COLS)
    ps = BS.netoff_passes(dc, sel, rows)
    write_csv(os.path.join(out, "selected_passes_netoff.csv"), ps, BS.PASS_COLS)
    cnt = {}
    for r in rows:
        if r["split"] != "TEST":
            cnt[(r["case"], r["class_v2"])] = cnt.get((r["case"], r["class_v2"]), 0) + 1
    # D18: would the count reading change which steps are drawn?  the selection redone under the count reading; per
    # (case, class under index, class under count): the steps whose draw / class differs
    rows_c = [dict(r, class_v2=r["class_count_k1"]) for r in rows]
    sel_c, _ = BS.select_steps(dc, rows_c, "class_v2")
    key = lambda x: (x["case"], x["rung"], x["n"])                      # noqa: E731
    A, Bc = {key(x): x["class"] for x in sel}, {key(x): x["class"] for x in sel_c}
    diff = {}
    for k_ in set(A) | set(Bc):
        if A.get(k_) != Bc.get(k_):
            cell = (k_[0], A.get(k_) or "-", Bc.get(k_) or "-")
            diff[cell] = diff.get(cell, 0) + 1
    write_csv(os.path.join(out, "reading_index_vs_count.csv"),
              [dict(case=c, class_index_k=a, class_count_k1=b, steps=n) for (c, a, b), n in sorted(diff.items())],
              ("case", "class_index_k", "class_count_k1", "steps"))
    with open(os.path.join(out, "select_summary.json"), "w") as fh:
        json.dump(dict(n_steps=len(sel), n_passes=len(ps), flags=flags, census_rows=len(rows),
                       class_v2_counts={"%s|%s" % k: v for k, v in sorted(cnt.items())},
                       config_sha256=hashlib.sha256(open(p, "rb").read()).hexdigest()), fh, indent=1)
    say("selected %d steps, %d net-off passes, %d cells flagged" % (len(sel), len(ps), len(flags)))
    return sel, ps, flags


# ------------------------------------------------------------------------------------------------ extra rungs (v1 7.5)
# Cells under 100 distinct steps on the A' census (index reading, D18): L of KHr_64 (78), TGVL_64 (76), TGVk0p1_64 (65).
# v1 7.5: add rungs, never more records per step.  L steps sit at the S / E transition (A' per-rung L counts: TGVk0p1
# 138: 23, 147: 29; TGVL 123-147: 15-27; KHr 181-203: 36-40), so the new rungs go BETWEEN those census rungs:
EXTRA_RUNGS = {"TGVk0p1_64": (142, 151), "TGVL_64": (126, 134, 142), "KHr_64": (186, 197)}


def extra_cmds(cfg, root):
    """[(case, N, cmd)] the plain lock6 twin runs of the extra rungs (bn_lock_run, as stage A' ran its census)"""
    import bn_aprime as BA
    return [(c, N, BA.lock_cmd(cfg, c, N, root)) for c, rs in sorted(EXTRA_RUNGS.items()) for N in rs]


def extra_tables(cfg, root, out):
    """join (bn_census_join.join_one, as A') + bn_census.tables restricted to the extra rungs -> <out>/census/steps.csv"""
    import argparse as AP
    import bn_aprime as BA
    import bn_census as BN
    import bn_census_join as BJ
    import bn_lock_run as BL
    J = os.path.join(out, "joined", BA.ARM)
    for c, N, _ in extra_cmds(cfg, root):
        d = BL.run_dir(root, c, N, False)
        BJ.join_one(d, os.path.join(J, c, "N%04d" % N, "plain"))
    flows = {}
    for c, rs in EXTRA_RUNGS.items():
        flows.setdefault("KH" if c.startswith("KH") else "TGV", set()).update(rs)
    r0 = BN.rungs_of
    BN.rungs_of = lambda c_, flow: sorted(flows.get(flow, ()))
    try:
        BN.tables(AP.Namespace(out=out, solver_root=J), BA.table_cfg(cfg))
    finally:
        BN.rungs_of = r0
    return os.path.join(out, "census", "steps.csv")


def merge_census(a_prime_csv, extra_csv, out_csv):
    """A' census rows + the extra rungs' rows (only the EXTRA_RUNGS cases; the other cases of a flow at those rungs were
    not run and have no rows); refuses a (case, rung) present in both"""
    A = read_csv(a_prime_csv)
    E_ = [r for r in read_csv(extra_csv) if int(r["rung"]) in EXTRA_RUNGS.get(r["case"], ())]
    have = {(r["case"], r["rung"]) for r in A}
    dup = sorted({(r["case"], r["rung"]) for r in E_} & have)
    if dup:
        raise SystemExit("merge_census: rungs already in the A' census: %s" % dup)
    write_csv(out_csv, A + E_, list(A[0].keys()))
    return len(A), len(E_)


SMOKE_CLASSES = ("F", "M", "S", "L", "E")


def smoke_selection(cfg, census_csv, out):
    """main D25 (c): ONE step of every class F / M / S / L / E (FIT cases, n >= drop, >= 3 passes; per class the step with
    the smallest n, i.e. the shortest march), pass k = 2 regardless of the gate (F has no gate-open pass) -> a selection
    folder with the stage-B files; returns {class: (case, rung, n)} (a class with no candidate -> None)"""
    rows = read_csv(census_csv)
    drop = int(cfg["stage_b"]["drop_first_steps"])
    pick = {}
    for r in rows:
        if r["split"] != "FIT" or int(r["n"]) < drop or int(r["passes"]) < 3:
            continue
        c = class_v2(r, cfg, "index")
        if c not in SMOKE_CLASSES:
            continue
        key = (int(r["n"]), int(r["rung"]), r["case"])
        if c not in pick or key < pick[c][0]:
            pick[c] = (key, r)
    os.makedirs(out, exist_ok=True)
    dc = derived_config(cfg)
    dc["classes"]["eligible"] = list(SMOKE_CLASSES)
    with open(os.path.join(out, "cfg_v2_stageb.json"), "w") as fh:
        json.dump(dc, fh, indent=1)
    steps, passes = [], []
    for c in SMOKE_CLASSES:
        if c not in pick:
            continue
        r = pick[c][1]
        steps.append(dict(case=r["case"], flow=r["flow"], kappa0=r["kappa0"], rung=r["rung"], n=r["n"], **{"class": c},
                          third=r["third"], t_mid=r["t_mid"], split="FIT", seed=0, draw_order=len(steps), quota=0,
                          select_case=0))
        dof = json.loads(r["d_over_floor"])
        passes.append(dict(case=r["case"], rung=r["rung"], n=r["n"], **{"class": c}, split="FIT", k=2, source="net-off",
                           round=0, pick="smoke", d_over_floor=dof[2] if len(dof) > 2 else "", q_phi="", seed=0))
    write_csv(os.path.join(out, "selected_steps.csv"), steps, BS.SEL_COLS)
    write_csv(os.path.join(out, "selected_passes_netoff.csv"), passes, BS.PASS_COLS)
    return {c: ((pick[c][1]["case"], int(pick[c][1]["rung"]), int(pick[c][1]["n"])) if c in pick else None)
            for c in SMOKE_CLASSES}


def tasks(sel_dir):
    """[(case, rung, max_steps, n_steps, n_passes)] longest first (by max_steps)"""
    ps = read_csv(os.path.join(sel_dir, "selected_passes_netoff.csv"))
    by = {}
    for p in ps:
        by.setdefault((p["case"], int(p["rung"])), []).append(p)
    out = [(c, r, max(int(p["n"]) for p in v) + 1, len({p["n"] for p in v}), len(v)) for (c, r), v in by.items()]
    return sorted(out, key=lambda t: -t[2])


# ------------------------------------------------------------------------------------------------ the targets
def ustar(ops, C, sch, S, h, u_start, cls, nu, tol=1e-12, cap=None):
    """(u*, info) by the STORED targets' route and label rule, reused (n2d3_core / n2d3_names, Sanaa 10 Nov):
      continuation  n2d3_core.psi_continue on the deployed map (tight solves): converged to PICARD_TOL (1e-12), or a
                    stall / cap accepted at best <= STALL_ACCEPT (1e-11); cap PICARD_CAP (120), stall STALL_PASSES (4)
      Newton        n2d3_core.newton_exact's switch (job 30135386: KHr M steps stalled on the FD-J.f map's floor and an
                    FD-map Newton never reached 1e-11): J.f EXACT for this solve (sch._fcache None, jf 'exact'), Newton on
                    u = Psi(u) (rhem3 fixed_point_full_nk) to NEWTON_TOL (1e-11); then the continuation as the polish:
                    its root when it converges, else the Newton root itself
      order         reject classes (L, E) Newton first; others continuation first; a method that RAISES is a failed method
    info: method, rule, label_ok, res_over_nu (|Psi(u) - u| / nu of the label on the DEPLOYED map), newton_res, log"""
    import n2d3_core as NK
    import n2d3_names as NM
    import v2_ops3d as O
    from v2_guard import scheme_guarded

    def step_fn(u):
        return U.phi_forward(ops, C, S, h, u)[1]

    def norm(a):
        return float(U.wnorm(a, ops.w))

    def cont(u):
        return NK.psi_continue(step_fn, u, nu, norm, tol=float(NM.PICARD_TOL), cap=int(cap or NM.PICARD_CAP))

    def newton(u):
        keep = (sch._fcache, sch.o.get("jf"))
        with scheme_guarded(sch, dict(solve_tol=O.TIGHT, warm_start="off")):
            sch._fcache, sch.o["jf"] = None, NM.NEWTON_JF
            try:
                u2, info = sch.fixed_point_full_nk(S, h, u, tol=float(NM.NEWTON_TOL), maxit=20, rtol=1e-10)
            finally:
                sch._fcache, sch.o["jf"] = keep
        return (u2 if info.get("converged") else None), dict(status="converged" if info.get("converged") else
                                                            info.get("reason", "maxit"), res=info.get("res"),
                                                            its=info.get("its"))

    def safe(fn, u):
        try:
            return fn(u)
        except Exception as ex:                          # noqa: BLE001  a failed method (recorded), not a crash
            return None, dict(status="raised %s: %s" % (type(ex).__name__, str(ex)[:200]))
    t0 = time.time()
    order = ("newton", "picard") if cls in REJECT_CLASSES else ("picard", "newton")
    log = {}
    for m in order:
        u, i = safe(cont if m == "picard" else newton, u_start)
        log[m] = {k: v for k, v in (i or {}).items() if k not in ("series", "_best_u")}
        if u is None:
            continue
        rule, nres = "picard_" + str(i.get("status")), None
        if m == "newton":
            nres = i.get("res")
            up, ip = safe(cont, u)
            log["polish"] = {k: v for k, v in (ip or {}).items() if k not in ("series", "_best_u")}
            if up is not None and str(ip.get("status")) == "converged":
                u, rule = up, "newton_1e-11+polish_1e-12"
            else:
                rule = "newton_1e-11_root"
        try:
            res = norm(step_fn(u)) / nu
        except Exception as ex:                          # noqa: BLE001
            log["final"] = "raised %s" % type(ex).__name__
            continue
        if not math.isfinite(res):
            continue
        return u, dict(method=m, rule=rule, label_ok=True, res_over_nu=res, newton_res=nres, log=log,
                       wall_s=time.time() - t0)
    return None, dict(method=None, rule=None, label_ok=False, res_over_nu=None, log=log, wall_s=time.time() - t0)


FD_SRC_NEW = "fd_check_23dadc16"
FD_SRC_OLD = "phi_forward_post_label (pre-23dadc16)"   # main 23 Nov (L010): the source is always named
FD_OFF = 1.0e-11                       # main 23 Nov (L004 / L008): a label whose DEPLOYED-map residual is above this is tagged


def fd_map_residual(ops, C, S, h, u, nu):
    """|Psi_FD(u*) - u*| / nu by the DEPLOYED map (the FD-J.f pass the solver iterates, tight solves): an INDEPENDENT
    evaluation of the stored label (not the route's stopping number; the Newton stage runs on the exact-J.f map)"""
    _, d, _ = U.phi_forward(ops, C, S, h, u)
    return float(U.wnorm(d, ops.w)) / float(nu)


def fd_check(data):
    """per class: the distribution of fd_map_residual, records tagged fd_off (> FD_OFF), classes with > 5 % tagged
    (flag: their target would be the root of a different map than the one HERM iterates)"""
    import numpy as np
    rows = read_csv(os.path.join(data, "record_index.csv"))
    by = {}
    for r in rows:
        v = r.get("fd_map_residual")
        if v in (None, "") and r.get("ustar_residual_over_nu") not in (None, ""):
            v = r["fd_map_residual"] = r["ustar_residual_over_nu"]       # the pre-23dadc16 rows: same deployed-map pass
            r["fd_map_residual_source"] = FD_SRC_OLD                        # after the label, named as such
        if v in (None, ""):
            continue
        if not r.get("fd_map_residual_source"):           # L010: never a bare value under the neutral key
            r["fd_map_residual_source"] = "unrecorded"
        x = float(v)
        r["fd_off"] = int(x > FD_OFF)
        by.setdefault(r["twin_class"], []).append(x)
    write_csv(os.path.join(data, "record_index.csv"), rows, INDEX_COLS)
    out = {}
    for c, v in sorted(by.items()):
        a = np.asarray(v)
        out[c] = dict(n=len(v), q=_quant(v), tagged=int((a > FD_OFF).sum()), frac=float((a > FD_OFF).mean()))
    flag = [c for c, d in out.items() if d["frac"] > MAX_TARGET_FAIL_FRAC]
    src = {}
    for r in rows:
        if r.get("fd_map_residual_source"):
            src[r["fd_map_residual_source"]] = src.get(r["fd_map_residual_source"], 0) + 1
    return dict(fd_map_residual_by_class=out, fd_tag=FD_OFF, classes_over_5pct=flag, sources=src,
                note="main 23 Nov: fd_map_residual = |Psi_FD(u*) - u*| / nu on the DEPLOYED map, independent of the route")


def fd_spot(cfg, data, case, n_spot=5, out=None):
    """main 23 Nov: on ONE case, recompute fd_map_residual of up to n_spot records whose value came from the pre-23dadc16
    pass (source FD_SRC_OLD) with THIS code's check on their stored u* (the case's live scheme from a 1-step lock6 march),
    against the stored value: bad if any differs by > 10x or crosses FD_OFF.  -> dict (and json at out)"""
    import numpy as np
    import v2_train as T
    rows = [r for r in read_csv(os.path.join(data, "record_index.csv")) if r["case"] == case
            and r.get("fd_map_residual_source") == FD_SRC_OLD][:int(n_spot)]
    res = dict(case=case, n=len(rows), rows=[], bad=[])
    if rows:
        sch = T.case_scheme(cfg, case, os.path.join(data, "fdspot", case))   # job 30227300: BEFORE any jax import
        import jax.numpy as jnp
        import v2_ops3d as O
        ops, C = O.Ops3D(sch), U.scheme_constants()
        for r in rows:
            z = np.load(os.path.join(data, r["step_file"]))
            S = {k: jnp.asarray(z["S_" + k]) for k in R_HIST}
            S["t"] = float(z["S_t"])
            new = fd_map_residual(ops, C, S, float(z["h"]), jnp.asarray(z["ustar"]), float(z["nu"]))
            old = float(r["fd_map_residual"])
            ratio = new / old if old > 0 else float("inf")
            bad = not (0.1 <= ratio <= 10.0) or ((new > FD_OFF) != (old > FD_OFF))
            res["rows"].append(dict(rid=r["rid"], stored=old, recomputed=new, ratio=ratio, bad=bad))
            if bad:
                res["bad"].append(r["rid"])
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)
    return res


def label_ok(ui):
    """the u* label rule of the stored targets (n2d3_names, Sanaa 10 Nov, NEWTON_POLISH_REQUIRED False): a Picard root
    converged to |d| / nu <= PICARD_TOL (1e-12); a Newton root converged to NEWTON_TOL (1e-11), polished when the polish
    converges (else the Newton root itself, flagged).  (smoke 30110902: Newton on an L step stalls at 2.1e-12, the FD
    map's floor, so the v1 C6 bound 1e-12 is reported per record, not used to drop.)"""
    if "label_ok" in ui:                                 # ustar's own verdict by the n2d3 route (continuation status /
        return bool(ui["label_ok"])                      # Newton convergence on its own map)
    import n2d3_names as NM
    r = ui.get("res_over_nu")
    if r is None or not math.isfinite(float(r)):
        return False
    tol = float(NM.PICARD_TOL) if ui.get("method") == "picard" else float(NM.NEWTON_TOL)
    return float(r) <= tol * 1.0001


def _sha_arrays(**a):
    h = hashlib.sha256()
    for k in sorted(a):
        if a[k] is not None:
            import numpy as np
            h.update(k.encode())
            h.update(np.ascontiguousarray(a[k]).tobytes())
    return h.hexdigest()


def twin_root(out_root):
    """a FRESH twin folder per generation attempt (job 30153455: a task interrupted by a cancel left its twin records, and
    hl_driver refuses to overwrite records -> every retry 'captured nothing'); earlier attempts are kept, never deleted"""
    tag = "a%s_%s_%d" % (os.environ.get("SLURM_JOB_ID", "local"), os.environ.get("SLURM_RESTART_COUNT", "0"),
                         int(time.time() * 1000))
    return os.path.join(out_root, tag)


def gen(cfg, sel_dir, case, rung, data, out_root, census_csv, net_dir=None, rnd=0, cn=None, arm="A"):
    """one (case, rung) task (module docstring).  net_dir given = an IN-LOOP round (v1 8 / 10): HERMES v2 with the net of
    round rnd - 1 (v2_passes under the lock, head gate at the case's c_n / c_p), the SAME selected steps (twin class
    from the census), passes = v2_rec.pick_inloop (first / last / one random net pass, >= 2 floors); no census identity
    (the trajectory is the net's).  Returns rc (0 ok; 5 identity / target failure)"""
    import numpy as np
    import bn_aprime as BA
    BA.clean_parent_env()
    os.environ.update(BA.case_env(cfg, case))
    ps = [p for p in read_csv(os.path.join(sel_dir, "selected_passes_netoff.csv"))
          if p["case"] == case and int(p["rung"]) == int(rung)]
    sel = {(int(s["n"])): s for s in read_csv(os.path.join(sel_dir, "selected_steps.csv"))
           if s["case"] == case and int(s["rung"]) == int(rung)}
    cen = {int(r["n"]): r for r in read_csv(census_csv) if r["case"] == case and int(r["rung"]) == int(rung)}
    want_k = {}
    for p in ps:
        want_k.setdefault(int(p["n"]), []).append(int(p["k"]))
    import nof_core as K
    import v2_rec as R
    net_sha = ""
    BUILT = []                                           # job 30320187: the v2 schemes built, for their counters
    if net_dir:
        import random as _r
        import v2_train as TR                            # job 30227300 class: loading the net imports jax, so the
        TR.pre_jax_solver()                              # solver's s5_run chain is imported FIRST (its own order)
        import v2_net as VN
        import v2_passes as VP
        netv = VN.load(net_dir)
        net_sha = netv.meta.get("weights_sha256", "")
        VP.wrap_lock_patch(dict(net=netv, cn_over_cp=cn, head_gate=True, arm=arm), BUILT)
        lo = float(cfg["stage_c"]["min_d_over_floor"])
        mx = int(cfg["stage_c"]["inloop_max_per_step"])

        def pick(att):
            rng = _r.Random(BS.sub_seed(int(cfg["stage_b"]["seed"]), "inloop", rnd, case, rung, att["step"]))
            ks = R.pick_inloop(att, 3.0e-10 * att["nu"], lo, _NpRng(rng), mx)
            want_k[int(att["step"])] = ks
            return ks
        BOX = R.install(K, lambda st: st is not None and int(st) in want_k, pick=pick)
    else:
        BOX = R.install(K, lambda st: st is not None and int(st) in want_k,
                        pick=lambda att: sorted(want_k.get(int(att["step"]), [])))
    import bn_lock_run as BL
    import argparse as AP
    import v2_budget as VB                            # job 30153455: the scratch byte-budget guard (v2_budget docstring)
    run_dir = VB.run_of(data)
    ok_b, info_b = VB.check(run_dir, START_NEED_BYTES)
    if not ok_b:
        return VB.RC_BUDGET, dict(case=case, rung=int(rung), budget_stop=info_b, why="byte budget (nothing written)")
    ns = AP.Namespace(case=case, N=int(rung), out_root=twin_root(out_root), max_steps=max(want_k) + 1)
    t0 = time.time()
    rc = BL.run(ns, cfg)
    part = os.path.join(data, "index_parts", "%s_N%04d.csv" % (case, int(rung)))
    stat = dict(case=case, rung=int(rung), rc_twin=rc, wall_twin_s=time.time() - t0, rec_err=BOX["err"],
                want_steps=len(want_k), got_steps=len(BOX["caps"]), identity_bad=[], target_fail=[])
    if net_dir:                                          # job 30320187: how often the net fired / was declined
        cnt = {}
        for s_ in BUILT:
            for k_, v_ in (getattr(s_, "v2_cnt", None) or {}).items():
                cnt[k_] = cnt.get(k_, 0) + int(v_)
        stat.update(v2_cnt=cnt, v2_schemes=len(BUILT), steps_no_net_pass=0)
    if BOX["sch"] is None or not BOX["caps"]:
        stat["why"] = "nothing captured"
        return 5, stat
    sch = BOX["sch"]
    import v2_ops3d as O
    ops = O.Ops3D(sch)
    C = U.scheme_constants()
    rows = []
    os.makedirs(os.path.join(data, "steps"), exist_ok=True)
    os.makedirs(os.path.join(data, "recs"), exist_ok=True)
    def one(n):
            cap = BOX["caps"].get(n)
            if cap is None:
                stat["target_fail"].append(dict(n=n, cls=sel[n]["class"], why="not captured", methods=None))
                return
            if net_dir and not want_k.get(n):            # job 30320187: an in-loop step with no picked net pass has no
                stat["steps_no_net_pass"] += 1           # record -> no u*, no step file (L1 wrote 2,757 step files,
                return                                   # 244 GB, for 2 records)
            fl_nu = 3.0e-10 * cap["nu"]
            cr = cen.get(n, {})
            cdof = json.loads(cr["d_over_floor"]) if cr.get("d_over_floor") else []
            for k in ([] if net_dir else want_k[n]):
                got = cap["passes"][k]["nd"] / fl_nu if k < len(cap["passes"]) else None
                ref = cdof[k] if k < len(cdof) else None
                if got is None or ref is None or abs(got - float(ref)) > 1e-5 * max(abs(float(ref)), 1e-300):
                    stat["identity_bad"].append(dict(n=n, k=k, got=got, census=ref))
            S = {k: np.asarray(v) for k, v in cap["S"].items() if k != "t"}
            Sj = {k: ops_dev(v) for k, v in S.items()}
            Sj["t"] = cap["S"]["t"]
            cls = sel[n]["class"]
            u_start = ops_dev(cap["u_last"]) if cap["u_last"] is not None else ops_dev(cap["keep"][max(want_k[n])]["u"])
            us, ui = ustar(ops, C, sch, Sj, cap["h"], u_start, cls, cap["nu"])
            if us is None or not label_ok(ui):
                stat["target_fail"].append(dict(n=n, cls=cls, why="no label (C6)", info=ui,
                                                methods={m: (v.get("why") if isinstance(v, dict) else v)
                                                         for m, v in (ui.get("log") or {}).items()}))
                return
            usn = np.asarray(us)
            u_b = int(np.asarray(cap["keep"][want_k[n][0]]["u"]).nbytes) if want_k[n] else 0
            VB.require(run_dir, sum(int(v.nbytes) for v in S.values()) + 2 * int(usn.nbytes)
                       + REC_ARRAYS * u_b * len(want_k[n]))      # the step file + its records, before any write
            sf = os.path.join(data, "steps", "%s_N%04d_s%05d.npz" % (case, int(rung), n))
            np.savez(sf, **{"S_" + k: v for k, v in S.items()}, S_t=np.float64(cap["S"]["t"]), h=np.float64(cap["h"]),
                     dt=np.float64(cap["dt"]), u0=np.asarray(cap["u0"]), nu=np.float64(cap["nu"]),
                     e_ref=np.float64(cap["e_ref"] if cap["e_ref"] is not None else np.nan),
                     w=np.asarray(cap["w"]) if cap["w"] is not None else np.ones(1), ustar=usn)
            if not want_k[n]:
                return
            for k in want_k[n]:
                kp = cap["keep"][k]
                uk = ops_dev(kp["u"])
                _, dt_, _ = U.phi_forward(ops, C, Sj, cap["h"], uk)
                dtn = np.asarray(dt_)
                c7 = float(np.linalg.norm(dtn - kp["d"]) / max(np.linalg.norm(kp["d"]), 1e-300))
                rf = os.path.join(data, "recs", "%s_N%04d_s%05d_k%02d.npz" % (case, int(rung), n, k))
                arr = dict(u=kp["u"], d_dep=kp["d"], d_tight=dtn, d_prev=kp["d_prev"], D_prev=kp["D_prev"])
                np.savez(rf, **{a: b for a, b in arr.items() if b is not None})
                p = cap["passes"][k]
                ch = scalars(ops, kp, cap, Sj, k)
                rows.append(dict(rid="%s|%d|%d|%d|%s|%d" % (case, int(rung), n, k, "inloop" if net_dir else "netoff", rnd), case=case,
                                 kappa0=sel[n]["kappa0"], flow=sel[n]["flow"], rung=int(rung), dt=cap["dt"], n=n,
                                 class_index_k=cls, class_count_k1=(class_v2(cr, cfg, "count") if cr else ""),
                                 level="full", k=k, source=("in-loop" if net_dir else "net-off"), round=rnd, split=sel[n]["split"], twin_class=cls,
                                 twin_passes=cr.get("passes", ""), twin_reject_pass=cr.get("reject_pass", ""),
                                 q_phi=(p.get("q_gate") if net_dir else p["q"]), q_D=p["q"],
                                 q_d=(p.get("q_d") if net_dir else p["q"]), d_over_floor=p["nd"] / fl_nu,
                                 D_over_floor=p["nD"] / fl_nu,
                                 Dprev_over_floor=(cap["passes"][k - 1]["nD"] / fl_nu if k >= 1 else ""),
                                 net_prev=int(bool(k >= 1 and cap["passes"][k - 1].get("net_on"))),
                                 solve_tol=O.TIGHT, ustar_residual_over_nu=ui["res_over_nu"], ustar_method=ui["method"],
                             fd_map_residual=fd_map_residual(ops, C, Sj, cap["h"], us, cap["nu"]),
                             fd_map_residual_source=FD_SRC_NEW,
                                 label_rule=ui.get("rule"),
                                 fallback_last3="", seed=next((q["seed"] for q in ps if int(q["n"]) == n), ""),
                                 sha256=_sha_arrays(**arr), c7_rel=c7, census_d_over_floor=(cdof[k] if k < len(cdof) else ""),
                                 step_file=os.path.relpath(sf, data), rec_file=os.path.relpath(rf, data), net_sha256=net_sha,
                                 nonconverged=0, **ch))
    for n in sorted(want_k):
        try:
            one(n)
        except VB.BudgetStop as ex:                  # stop cleanly: nothing more written; stat_ok -> rerun regenerates
            stat["budget_stop"] = dict(ex.info, at_step=n)
            break
        except OSError as ex:
            if not VB.is_quota_error(ex):
                stat["target_fail"].append(dict(n=n, cls=sel[n]["class"], why="raised %s: %s" % (
                    type(ex).__name__, str(ex)[:200]), methods=None))
                continue
            stat["budget_stop"] = dict(why="quota OSError: %s" % str(ex)[:200], at_step=n)
            break
        except Exception as ex:                      # noqa: BLE001  job 30129661: one step never kills the task
            stat["target_fail"].append(dict(n=n, cls=sel[n]["class"], why="raised %s: %s" % (type(ex).__name__,
                                                                                         str(ex)[:200]), methods=None))
    if stat.get("budget_stop"):
        stat.update(n_records=len(rows), peak_bytes=U.device_peak_bytes())
        return VB.RC_BUDGET, stat
    write_csv(part, rows, INDEX_COLS)
    stat.update(n_records=len(rows), part=part, peak_bytes=U.device_peak_bytes())
    # a step without a label drops its records (counted, n2d3 / il_roots rule); the task fails on a census identity break,
    # or when more than MAX_TARGET_FAIL_FRAC of its steps lost their label (il_roots' IL_ROOTS_MAX_ERROR_FRAC 0.05)
    stat["target_fail_frac"] = len(stat["target_fail"]) / float(max(1, len(want_k)))
    stat["steps_by_class"] = {}                          # main D25 (a): per class wanted / failed steps and the methods
    for n in want_k:
        c = sel[n]["class"]
        stat["steps_by_class"].setdefault(c, dict(wanted=0, failed=0))["wanted"] += 1
    for f in stat["target_fail"]:
        stat["steps_by_class"].setdefault(f.get("cls"), dict(wanted=0, failed=0))["failed"] += 1
    bad = bool(stat["identity_bad"]) or stat["target_fail_frac"] > MAX_TARGET_FAIL_FRAC
    return (5 if bad else 0), stat


class _NpRng(object):
    """v2_rec.pick_inloop's rng.integers(n) on a seeded random.Random (bn_select's seeding rule)"""

    def __init__(self, r):
        self.r = r

    def integers(self, n):
        return self.r.randrange(int(n))


def ops_dev(a):
    import jax.numpy as jnp
    return None if a is None else jnp.asarray(a)


def scalars(ops, kp, cap, Sj, k):
    """raw inputs 19..25 of the record (bn_herm's definitions: features.raw_consts on u_k with q = the plain rate)"""
    import jax.numpy as jnp
    u = ops_dev(kp["u"])
    q = cap["passes"][k]["q"]
    q = 1.0 if q is None else float(q)
    kap = ops.kappa(u)
    vel = U.axis_speeds_j(u, ops.gamma)
    c = U.raw_consts_j(cap["h"], jnp.max(jnp.asarray(kap)), vel, ops.dx, max(q, 1e-3))
    return dict(ch19=float(c[0]), ch20=float(c[1]), ch21=float(c[2]), ch22=float(c[3]), ch23=float(k), ch24=0.0,
                ch25=float(round(math.log2(float(cap["dt"]) / float(cap["h"])))))


# ------------------------------------------------------------------------------------------------ index + checks
def index(cfg, sel_dir, data):
    rows = []
    for p in sorted(glob.glob(os.path.join(data, "index_parts", "*.csv"))):
        rows += read_csv(p)
    write_csv(os.path.join(data, "record_index.csv"), rows, INDEX_COLS)
    dc = json.load(open(os.path.join(sel_dir, "cfg_v2_stageb.json")))
    q = {}
    for r in rows:
        key = (r["case"], r["split"], r["twin_class"], r["source"], r["round"])
        q[key] = q.get(key, 0) + 1
    qrows = []
    for (case, sp, cls, src, rnd), n in sorted(q.items()):
        want = BS.cell_quota(dc, sp, sp == "SELECT" and case == dc["selection"]["case"], cls,
                             "netoff" if src == "net-off" else "inloop")
        qrows.append(dict(case=case, split=sp, cls=cls, source=src, round=rnd, records=n, quota=want,
                          deficit=(want - n), off_frac=(abs(n - want) / want if want else None),
                          c8_ok=(want == 0 or abs(n - want) <= float(cfg["checks"]["C8_tol"]) * want)))
    off = {(r["case"], r["split"], r["cls"], r["source"], str(r["round"])) for r in qrows if not r["c8_ok"]}
    for r in rows:                                       # main D24 (b): every record of an off cell is tagged
        r["c8_off"] = int((r["case"], r["split"], r["twin_class"], r["source"], str(r["round"])) in off)
    write_csv(os.path.join(data, "record_index.csv"), rows, INDEX_COLS)
    write_csv(os.path.join(data, "quotas_case_class.csv"), qrows,
              ("case", "split", "cls", "source", "round", "records", "quota", "deficit", "off_frac", "c8_ok"))
    lo = float(cfg["stage_c"]["min_d_over_floor"])
    drop = int(cfg["stage_b"]["drop_first_steps"])
    c9 = [r["rid"] for r in rows if float(r["d_over_floor"]) < lo or r["twin_class"] == "W" or int(r["n"]) < drop
          or r["level"] != "full"]
    steps_split = {}
    for r in rows:
        steps_split.setdefault((r["case"], r["rung"], r["n"]), set()).add(r["split"])
    test_cases = set(cfg["pass_criteria_test"]["cases"])
    hs = [r["sha256"] for r in rows]
    c10 = dict(step_in_two_splits=[k for k, v in steps_split.items() if len(v) > 1],
               test_case_records=[r["rid"] for r in rows if r["case"] in test_cases],
               duplicate_hash=len(hs) - len(set(hs)))
    chk = dict(n_records=len(rows), C8_cells_off=[r for r in qrows if not r["c8_ok"]], C9_excluded_present=c9,
               C10=c10, C7_over_2pct=[r["rid"] for r in rows if float(r["c7_rel"]) >= 0.02],
               C6_max_residual_over_nu=max([float(r["ustar_residual_over_nu"]) for r in rows] or [None]),
               C6_records_over_1e12_by_class={c: [r["rid"] for r in rows if r["twin_class"] == c and
                                                  float(r["ustar_residual_over_nu"]) > 1e-12]
                                              for c in sorted({r["twin_class"] for r in rows})},
               C6_residual_quantiles=_quant([float(r["ustar_residual_over_nu"]) for r in rows]),
               C6_note="R8 tight tolerance 1e-12: records above it carry label_rule newton_1e-11_unpolished (main D21: "
                       "the 10 Nov stored-target rule; a departure from R8 for Sanaa's NEXT list)")
    # gating: C9 (exclusions) and C10 (splits / duplicates) stop the job; C8 cells off by > 20 % are REPORTED (v1: such a
    # cell is regenerated -- a decision for Sanaa's list, not an automatic loop), and never stop the training rounds
    chk["ok"] = not c9 and not any(c10[k] for k in c10)
    chk["C8_ok"] = not chk["C8_cells_off"]
    chk["C8_note"] = ("main D24: cells off by > C8_tol do NOT halt the rounds; each is listed with its target (quota), "
                      "achieved count (records) and deficit, its records carry c8_off = 1 in record_index.csv; a "
                      "departure from v1 14 ('regenerate') for Sanaa's NEXT list")
    chk["C8_records_tagged"] = sum(int(r["c8_off"]) for r in rows)
    chk["fd_map"] = fd_check(data)
    # main D25 (b): (case, class) cells with > MAX_TARGET_FAIL_FRAC unlabelled steps (from every task's gen_stat)
    cells = {}
    for f in glob.glob(os.path.join(data, "gen_stat", "*.json")):
        st = json.load(open(f))
        for c, v in (st.get("steps_by_class") or {}).items():
            x = cells.setdefault((st.get("case"), c), dict(wanted=0, failed=0))
            x["wanted"] += int(v.get("wanted", 0))
            x["failed"] += int(v.get("failed", 0))
    chk["unlabelled_by_cell"] = [dict(case=k[0], cls=k[1], **v, frac=(v["failed"] / v["wanted"] if v["wanted"] else None))
                                 for k, v in sorted(cells.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1])))]
    chk["unlabelled_cells_over_5pct"] = [c for c in chk["unlabelled_by_cell"]
                                         if c["frac"] is not None and c["frac"] > MAX_TARGET_FAIL_FRAC]
    with open(os.path.join(data, "checks_stageB.json"), "w") as fh:
        json.dump(chk, fh, indent=1, default=str)
    say("index: %d records; C8 cells off %d; C9 %d; C10 %s" % (len(rows), len(chk["C8_cells_off"]), len(c9), c10))
    return chk


def _quant(v):
    import numpy as np
    if not v:
        return None
    return {q: float(np.quantile(v, q)) for q in (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)}


def audit(data, out_csv, n=200):
    import numpy as np
    from eq_arms import precision_audit
    rows = read_csv(os.path.join(data, "record_index.csv"))[:n]
    recs = []
    for r in rows:
        z = np.load(os.path.join(data, r["rec_file"]))
        s = np.load(os.path.join(data, r["step_file"]))
        recs.append((int(r["k"]), s["ustar"], z["u"], z["d_tight"]))
    a = precision_audit(recs)
    write_csv(out_csv, [dict(k=k, **v) for k, v in a.items()], ("k", "n", "median", "max"))
    return a


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "tasks", "gen", "index", "audit", "fdspot"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--census")
    ap.add_argument("--sel")
    ap.add_argument("--data")
    ap.add_argument("--case")
    ap.add_argument("--rung", type=int)
    ap.add_argument("--out")
    ap.add_argument("--net")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--cn", type=float, default=None)
    ap.add_argument("--arm", default="A")
    a = ap.parse_args(argv)
    raw = open(a.config, "rb").read()
    cfg = json.loads(raw.decode())
    cfg["_sha256"] = hashlib.sha256(raw).hexdigest()
    cfg["_path"] = a.config
    if a.cmd == "select":
        select(cfg, a.census, a.sel)
        return 0
    if a.cmd == "tasks":
        for t in tasks(a.sel):
            print("%s %d %d %d %d" % t)
        return 0
    if a.cmd == "gen":
        try:
            rc, stat = gen(cfg, a.sel, a.case, a.rung, a.data, a.out, a.census, a.net, a.round, a.cn, a.arm)
        except Exception as ex:                          # noqa: BLE001  the stat file is ALWAYS written (job 30129661)
            import traceback
            import v2_budget as VB
            rc, stat = 7, dict(case=a.case, rung=a.rung, raised="%s: %s" % (type(ex).__name__, str(ex)[:500]),
                               traceback=traceback.format_exc()[-3000:], peak_bytes=U.device_peak_bytes())
            if VB.is_quota_error(ex):                    # job 30153455: a quota stop is a budget stop, not a code raise
                rc, stat = VB.RC_BUDGET, dict(stat, budget_stop=dict(why="quota OSError: %s" % str(ex)[:200]))
        try:
            os.makedirs(os.path.join(a.data, "gen_stat"), exist_ok=True)
            with open(os.path.join(a.data, "gen_stat", "%s_N%04d.json" % (a.case, a.rung)), "w") as fh:
                json.dump(stat, fh, indent=1, default=str)
        except OSError as ex:                            # no stat file = not done (stat_ok) -> the rerun regenerates
            print("gen_stat not written: %s" % ex, file=sys.stderr)
        return rc
    if a.cmd == "fdspot":
        r = fd_spot(cfg, a.data, a.case, out=os.path.join(a.data, "fdspot", "%s.json" % a.case))
        return 6 if r["bad"] else 0
    if a.cmd == "index":
        return 0 if index(cfg, a.sel, a.data)["ok"] else 6
    audit(a.data, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
