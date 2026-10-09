"""E5 paths, state list, configuration names and the (dynamic) plan.  Pure python (no jax): safe on the ORCD login node.

Layout, E5 root = experiments/E5_scheme_cost/:
  spec/ code/ results/ (-> POOL /orcd/pool/005/sanaamz/E5/results on ORCD) logs/{progress.log, slurm/} report/
READ-ONLY inputs (D8): KB code (krylov_builtin_vs_own/code: m_tarm, kb_common, kb_paths, m_kb), E2 code + states + M4
entries, E4 code (e4_krylov) + states + M4 entries, E3 code (e3_common.rms), E1 code (nested AD, via E2's path).

Plan (decision D6 order; I10 dependencies; I11 the C1 list):
  U   (state, grid, m)   unit costs U1-U3 (m = 1 only), validation, D2 asymmetry, eigenvalues, history, U4-U6, S1-S3
  C1  (state, grid, m)   29 preconditioner configurations
  C2  (state, grid, m)   planned from the recorded C1 entries (best two preconditioners with an inner solve)
  C3  (state, grid, m)   planned from the best ok entry of C1 u C2 (5 outer solvers x 5 outer tolerances)
  C4  (state, grid, m)   C3's cheapest entry within 1.1x of the best step error, with A = T5(-dt L) only
  C5  (state, grid, m)   C3's same entry, 3 predictors (on the 4-level history, I9)
  S5  (state, 64, m)     remainder R by nested AD, Q1a and B2 at 64^3, m = 5, 20
Order: U(m in 1,5) -> C1(m in 1,5) -> U(m in 10,20) -> C1(m in 10,20) -> C2 -> C3 -> C4 -> C5 -> S5; 64^3 before 128^3.
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))                 # .../E5_scheme_cost/code
E5 = os.path.dirname(HERE)
EXPERIMENTS = os.path.dirname(E5)
ROOT = os.path.dirname(EXPERIMENTS)
KB_CODE = os.path.join(EXPERIMENTS, "krylov_builtin_vs_own", "code")
E1_CODE = os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "code")
E2_ROOT = os.path.join(EXPERIMENTS, "cost_step_count_run_stats")
E2_CODE = os.path.join(E2_ROOT, "code")
E2_ENTRIES = os.path.join(E2_ROOT, "results", "entries")
E3_CODE = os.path.join(EXPERIMENTS, "E3_step_size_resolution", "code")
E4_ROOT = os.path.join(EXPERIMENTS, "E4_followups")
E4_CODE = os.path.join(E4_ROOT, "code")
STV_CODE = os.path.join(EXPERIMENTS, "solve_tolerance_vs_step_error", "code")
E5B_CODE = os.path.join(EXPERIMENTS, "E5b_adi_beam_warming", "code")          # D12: E5b runs under E5's chains
E5B_RESULTS = os.path.join(EXPERIMENTS, "E5b_adi_beam_warming", "results")
E5B_ENTRIES = os.path.join(E5B_RESULTS, "entries")
E5B_HIST = os.path.join(E5B_RESULTS, "histories")
E5C_CODE = os.path.join(EXPERIMENTS, "E5c_solver_savings", "code")             # D13: E5c runs under E5's chains
E5C_RESULTS = os.path.join(EXPERIMENTS, "E5c_solver_savings", "results")
E5C_ENTRIES = os.path.join(E5C_RESULTS, "entries")
E5C_HIST = os.path.join(E5C_RESULTS, "histories")
E5D_CODE = os.path.join(EXPERIMENTS, "E5d_two_level_hermite", "code")          # D14
E5E_CODE = os.path.join(EXPERIMENTS, "E5e_new_scheme_remaining", "code")       # D15
E5F_CODE = os.path.join(EXPERIMENTS, "E5f_fd_jacobian_products", "code")       # D17
PROG_RESULTS = {"E5b": E5B_RESULTS, "E5c": E5C_RESULTS,
                "E5d": os.path.join(EXPERIMENTS, "E5d_two_level_hermite", "results"),
                "E5e": os.path.join(EXPERIMENTS, "E5e_new_scheme_remaining", "results"),
                "E5f": os.path.join(EXPERIMENTS, "E5f_fd_jacobian_products", "results")}
STATUS_FILE = os.path.join(PROG_RESULTS["E5e"], "STATUS.md")                   # E5e F7
POOL = "/orcd/pool/005/sanaamz/E5"

RESULTS_NAME = os.environ.get("E5_RESULTS_NAME", "results")      # "results_checks" for the first checks job
RESULTS_DIR = os.path.join(E5, RESULTS_NAME)
ENTRIES_DIR = os.path.join(RESULTS_DIR, "entries")
HIST_DIR = os.path.join(RESULTS_DIR, "histories")
ATTEMPTS_DIR = os.path.join(RESULTS_DIR, "attempts")
CLAIMS_DIR = os.path.join(RESULTS_DIR, "claims")
CHECKS_DIR = os.path.join(RESULTS_DIR, "checks")
LOGS_DIR = os.path.join(E5, "logs")
PROGRESS_LOG = os.path.join(LOGS_DIR, "progress.log" if RESULTS_NAME == "results" else "progress_%s.log" % RESULTS_NAME)
REPORT_DIR = os.path.join(E5, "report")

STATES_PRE_D11 = ("H1", "Q1a", "B2", "KHr", "T1")          # the original E5 state list (context rows)
STATES = ("BLOBcr", "BLOBcm", "TGVr", "TGVm", "KHr", "KHm", "B1", "B2", "H1", "Q1a")   # D11 + D12/B8 (T1 out, D10)
STATE_SOURCE = {"H1": "e2", "Q1a": "e4L7", "B2": "e2", "B1": "e2", "KHr": "e4L4", "BLOBcr": "e4L4", "TGVr": "e4L4",
                "KHm": "e4L4", "BLOBcm": "e4L4", "TGVm": "e4L4", "T1": "e2"}
STATE_DESC = {"H1": "strong heater (E2 H1, heater Q10, t = 1.1)", "Q1a": "E3 heater (E4 L7 Q1a, heater Q1, t ~ 0.6)",
              "B2": "blast wave, late (E2 B2, baseline blast, t = 0.5)",
              "B1": "blast wave, early (E2 B1, baseline blast, t = 0.02)",
              "KHr": "Kelvin-Helmholtz shear layer (E4 L4 KHr, lowest-ratio output)",
              "BLOBcr": "shock hitting cold clouds (E4 L4 BLOBcr, lowest-ratio output)",
              "TGVr": "Taylor-Green vortex (E4 L4 TGVr, lowest-ratio output)",
              "KHm": "Kelvin-Helmholtz shear layer (E4 L4 KHm, largest-Mach output)",
              "BLOBcm": "shock hitting cold clouds (E4 L4 BLOBcm, largest-Mach output)",
              "TGVm": "Taylor-Green vortex (E4 L4 TGVm, largest-Mach output)",
              "T1": "turbulence (E2 T1, sound-limited; out of scope D10)"}
M_D11 = 20                                                   # D11: the only step multiple of the remaining work
GRIDS = (64, 128)
H_MULTS = (1, 5, 10, 20)
INNER_TOLS_C2 = (1e-2, 1e-3, 1e-4, 1e-6, 1e-10)
OUTER_TOLS_C3 = (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
GAMMAS_M3 = (0.30, 0.357, 0.40, 0.46)
DEGREES_M4 = (8, 16, 32)
GAMMA_M4 = 0.357
C1_INNER_TOL, C1_OUTER = 1e-6, ("fgmres", 20, 1e-8)
S5_CASES = (("Q1a", 64), ("B2", 64))
S5_MULTS = (20,)                                             # D11
S1_STATE = ("Q1a", 64)


def sg(state, grid):
    return "%s_%d" % (state, grid)


# ---------------------------------------------------------------------------------------------- configurations
def base_cfg(**kw):
    c = {"precond": "M0", "family": "none", "gamma": None, "degree": None, "inner": "none",
         "inner_tol": C1_INNER_TOL, "warm": False, "outer": C1_OUTER[0], "restart": C1_OUTER[1],
         "outer_tol": C1_OUTER[2], "predictor": "ext3", "matrix": "full",
         "m7kind": None, "heat": None, "stencil": None, "flux": None, "order": None, "eta": None}
    c.update(kw)
    return c


def cfg_name(c):
    base = _cfg_name0(c)
    if c.get("eta") is not None:                               # E5c Change B
        base = base.rsplit("__out-", 1)[0] + "__out-%s%s_eta%g" % (
            c["outer"], ("%d" % c["restart"]) if c["outer"] in ("fgmres", "gmres") else "", c["eta"])
    return base


def _cfg_name0(c):
    if c["precond"] == "M7":                                   # E5b
        k = c["m7kind"]
        s = "M7" + {"full": "", "heat": "-heatonly", "flow": "-flowonly"}[k]
        if k in ("full", "heat"):
            s += "_%s_%s" % (c["heat"], c["stencil"])
        if k in ("full", "flow"):
            s += "_%s" % c["flux"]
        if k == "full" and c.get("order") == "hf":
            s += "_HF"
        o = c["outer"] + ("%d" % c["restart"] if c["outer"] in ("fgmres", "gmres") else "")
        s += "__out-%s_%.0e" % (o, c["outer_tol"])
        if c.get("inner") not in (None, "none", "direct"):
            s += "__in-%s" % c["inner"]
        return s
    p = c["precond"]
    if c["family"] == "picard":
        p += "-P"
    if c["gamma"] is not None:
        p += "_g%.3f" % c["gamma"]
    if c["degree"] is not None:
        p += "_d%d" % c["degree"]
    s = "%s__in-%s" % (p, c["inner"])
    if c["inner"] not in ("none",):
        s += "_%.0e" % c["inner_tol"]
        s += "_warm" if c["warm"] else "_cold"
    o = c["outer"] + ("%d" % c["restart"] if c["outer"] in ("fgmres", "gmres") else "")
    s += "__out-%s_%.0e" % (o, c["outer_tol"])
    if c["predictor"] != "ext3":
        s += "__pred-%s" % c["predictor"]
    if c["matrix"] != "full":
        s += "__A-%s" % c["matrix"]
    return s


def precond_id(c):
    """identity of a preconditioner (for 'best two' in C2): precond + family + gamma/degree (+ the M7 variant)."""
    return (c["precond"], c["family"], c["gamma"], c["degree"], c.get("m7kind"), c.get("heat"), c.get("stencil"),
            c.get("flux"), c.get("order"))


def c1_configs():
    out = [base_cfg()]                                                          # M0
    exact = [("M1", None), ("M2", None)] + [("M3", g) for g in GAMMAS_M3] + [("M5", None)]
    for inner in ("gmres10", "cg_diag"):                                        # D3 primary + spec literal (exp.)
        for p, g in exact:
            out.append(base_cfg(precond=p, family="exact", gamma=g, inner=inner))
    for d in DEGREES_M4:
        out.append(base_cfg(precond="M4", family="exact", gamma=GAMMA_M4, degree=d, inner="cheb"))
    out.append(base_cfg(precond="M6", family="none", inner="none"))
    for p, g in exact:
        out.append(base_cfg(precond=p, family="picard", gamma=g, inner="cg_diag"))
    for d in DEGREES_M4:
        out.append(base_cfg(precond="M4", family="picard", gamma=GAMMA_M4, degree=d, inner="cheb"))
    assert len(out) == 29, len(out)
    return out


def u6_items():
    """(precond, family, gamma, degree, inner, inner_tol) for U6."""
    out = [("M0", "none", None, None, "none", None), ("M6", "none", None, None, "none", None)]
    for fam, inner in (("exact", "gmres10"), ("picard", "cg_diag")):
        for p, g in [("M1", None), ("M2", None)] + [("M3", gg) for gg in GAMMAS_M3] + [("M5", None)]:
            for tol in INNER_TOLS_C2:
                out.append((p, fam, g, None, inner, tol))
        for d in DEGREES_M4:
            out.append(("M4", fam, GAMMA_M4, d, "cheb", None))
    return out


def u6_name(it):
    p, fam, g, d, inner, tol = it
    s = p + ("-P" if fam == "picard" else "")
    if g is not None:
        s += "_g%.3f" % g
    if d is not None:
        s += "_d%d" % d
    s += "__in-%s" % inner
    if tol is not None:
        s += "_%.0e" % tol
    return s


# ---------------------------------------------------------------------------------------------- entries
def safe_name(entry_id):
    return re.sub(r"[^A-Za-z0-9._=+-]", "_", entry_id.replace("|", "__"))


def _prog_dir(entry_id):
    p = entry_id.split("|", 1)[0]
    return PROG_RESULTS.get(p)


def entry_path(entry_id):
    d = _prog_dir(entry_id)
    return os.path.join(os.path.join(d, "entries") if d else ENTRIES_DIR, safe_name(entry_id) + ".json")


def hist_path(entry_id):
    d = _prog_dir(entry_id)
    return os.path.join(os.path.join(d, "histories") if d else HIST_DIR, safe_name(entry_id) + ".json")


def load_entry(entry_id):
    p = entry_path(entry_id)
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except Exception:
        return None


def u_entries(state, grid, m):
    g = sg(state, grid)
    E = []
    if m == 1:
        for k in ("tf_C", "tf_E", "tf_G"):
            E.append({"entry_id": "U1|%s|%s" % (g, k), "kind": "U1", "item": k})
        for k in ("tL", "tJ", "op_exact", "op_picard", "diag_apply"):
            E.append({"entry_id": "U2|%s|%s" % (g, k), "kind": "U2", "item": k})
        for k in ("axpy", "dot", "norm", "comb4", "comb7", "predictor", "rungs", "rk3_step"):
            E.append({"entry_id": "U3|%s|%s" % (g, k), "kind": "U3", "item": k})
        E.append({"entry_id": "VAL|%s|scalar_heat" % g, "kind": "VAL", "item": "scalar_heat"})
        E.append({"entry_id": "VAL|%s|lee_vs_5field" % g, "kind": "VAL", "item": "lee_vs_5field"})
        for mm in (1, 5, 20):
            E.append({"entry_id": "D2|%s|x%d" % (g, mm), "kind": "D2", "h_mult": mm})
        E.append({"entry_id": "EIG|%s" % g, "kind": "EIG"})
    E.append({"entry_id": "HIST|%s|x%d" % (g, m), "kind": "HIST", "h_mult": m})
    E.append({"entry_id": "U4|%s|x%d" % (g, m), "kind": "U4", "h_mult": m})
    E.append({"entry_id": "U5|%s|x%d" % (g, m), "kind": "U5", "h_mult": m})
    for it in u6_items():
        E.append({"entry_id": "U6|%s|x%d|%s" % (g, m, u6_name(it)), "kind": "U6", "h_mult": m, "item": list(it)})
    if m in (1, 5, 20):
        E.append({"entry_id": "S3|%s|x%d" % (g, m), "kind": "S3", "h_mult": m})
    if m == 5:
        E.append({"entry_id": "S2|%s|x5" % g, "kind": "S2", "h_mult": 5})
    if (state, grid) == S1_STATE and m == 1:
        E.append({"entry_id": "S1|%s|x1" % g, "kind": "S1", "h_mult": 1})
    return E


def solve_entry(phase, state, grid, m, cfg, extra=None):
    e = {"entry_id": "%s|%s|x%d|%s" % (phase, sg(state, grid), m, cfg_name(cfg)), "kind": "solve", "phase": phase,
         "h_mult": m, "cfg": cfg}
    if extra:
        e.update(extra)
    return e


def notrun_entry(phase, state, grid, m, why):
    return {"entry_id": "%s|%s|x%d|not_run" % (phase, sg(state, grid), m), "kind": "notrun", "phase": phase,
            "h_mult": m, "why": why}


def group_entries_done(ents):
    return all(os.path.exists(entry_path(e["entry_id"])) for e in ents)


def _ok_solves(phase, state, grid, m, ents):
    out = []
    for e in ents:
        d = load_entry(e["entry_id"])
        if d is None or e.get("kind") != "solve":
            continue
        r = d.get("row", {})
        if r.get("status") == "ok" and r.get("t_step_mean_ms") is not None:
            out.append((e, r))
    return out


def best_within(ok, factor=1.1):
    """Report rule 9: cheapest entry whose step error is within `factor` x the best step error among ok entries."""
    if not ok:
        return None
    errs = [r.get("step_error_rel") for _, r in ok if r.get("step_error_rel") is not None]
    if not errs:
        return min(ok, key=lambda er: (er[1]["t_step_mean_ms"], er[0]["entry_id"]))
    best_err = min(errs)
    cand = [(e, r) for e, r in ok if r.get("step_error_rel") is not None and r["step_error_rel"] <= factor * best_err]
    return min(cand, key=lambda er: (er[1]["t_step_mean_ms"], er[0]["entry_id"]))


def plan_c1(state, grid, m):
    return [solve_entry("C1", state, grid, m, c) for c in c1_configs()]


def plan_c2(state, grid, m):
    c1 = plan_c1(state, grid, m)
    if not group_entries_done(c1):
        return None                                                              # not ready
    ok = [(e, r) for e, r in _ok_solves("C1", state, grid, m, c1) if e["cfg"]["precond"] not in ("M0", "M4", "M6")]
    best = {}
    for e, r in ok:
        pid = precond_id(e["cfg"])
        if pid not in best or r["t_step_mean_ms"] < best[pid][1]["t_step_mean_ms"]:
            best[pid] = (e, r)
    two = sorted(best.values(), key=lambda er: (er[1]["t_step_mean_ms"], er[0]["entry_id"]))[:2]
    if not two:
        return [notrun_entry("C2", state, grid, m, "no ok C1 entry with an inner solve")]
    out = []
    for e, _ in two:
        for inner in ("cg", "cg_diag", "gmres10", "bicgstab"):
            for tol in INNER_TOLS_C2:
                for warm in (False, True):
                    c = dict(e["cfg"])
                    c.update(inner=inner, inner_tol=tol, warm=warm)
                    out.append(solve_entry("C2", state, grid, m, c, {"from": e["entry_id"]}))
    return out


def plan_c3(state, grid, m):
    c2 = plan_c2(state, grid, m)
    if c2 is None or not group_entries_done(c2):
        return None
    pool = _ok_solves("C1", state, grid, m, plan_c1(state, grid, m)) + _ok_solves("C2", state, grid, m, c2)
    pool = [(e, r) for e, r in pool if e["cfg"]["precond"] != "M6"]          # D10 point 3: no M6 from C2 onward
    if not pool:
        return [notrun_entry("C3", state, grid, m, "no ok entry in C1 u C2 (M6 excluded, D10)")]
    e0, _ = min(pool, key=lambda er: (er[1]["t_step_mean_ms"], er[0]["entry_id"]))
    out = []
    for outer, restart in (("fgmres", 10), ("fgmres", 20), ("fgmres", 30), ("gmres", 30), ("bicgstab", None)):
        for tol in OUTER_TOLS_C3:
            c = dict(e0["cfg"])
            c.update(outer=outer, restart=restart, outer_tol=tol)
            if outer == "gmres":
                c.update(inner_tol=1e-10)
            out.append(solve_entry("C3", state, grid, m, c, {"from": e0["entry_id"]}))
    return out


def c3_best(state, grid, m):
    c3 = plan_c3(state, grid, m)
    if c3 is None or not group_entries_done(c3):
        return None, None
    b = best_within(_ok_solves("C3", state, grid, m, c3))
    return c3, b


def plan_c4(state, grid, m):
    c3, b = c3_best(state, grid, m)
    if c3 is None:
        return None
    if b is None:
        return [notrun_entry("C4", state, grid, m, "no ok C3 entry")]
    c = dict(b[0]["cfg"])
    c.update(matrix="heat_only")
    return [solve_entry("C4", state, grid, m, c, {"from": b[0]["entry_id"]})]


def plan_c5(state, grid, m):
    c3, b = c3_best(state, grid, m)
    if c3 is None:
        return None
    if b is None:
        return [notrun_entry("C5", state, grid, m, "no ok C3 entry")]
    out = []
    for pred in ("ext3h4", "ext4", "sbdf4"):          # ext3h4 = the reference 3-level predictor on the 4-level history
        c = dict(b[0]["cfg"])
        c.update(predictor=pred)
        out.append(solve_entry("C5", state, grid, m, c, {"from": b[0]["entry_id"]}))
    return out


def plan_s5(state, grid, m):
    """S5 uses the best available configuration: C3 rule-9 entry, else the cheapest ok C1/C2 entry."""
    c3, b = c3_best(state, grid, m)
    src = None
    if b is not None:
        src = b[0]
    else:
        c1 = plan_c1(state, grid, m)
        if not group_entries_done(c1):
            return None
        c2 = plan_c2(state, grid, m) or []
        pool = _ok_solves("C1", state, grid, m, c1) + _ok_solves("C2", state, grid, m, c2)
        pool = [(e, r) for e, r in pool if e["cfg"]["precond"] != "M6"]
        if pool:
            src = min(pool, key=lambda er: (er[1]["t_step_mean_ms"], er[0]["entry_id"]))[0]
    if src is None:
        return [notrun_entry("S5", state, grid, m, "no ok configuration")]
    return [{"entry_id": "S5|%s|x%d" % (sg(state, grid), m), "kind": "S5", "h_mult": m, "cfg": src["cfg"],
             "from": src["entry_id"]}]


def u_entries_d11(state, grid):
    """D11 unit group at 20x: the step-independent items (U1-U3, VAL, EIG) with their original ids (already-recorded
    ones are skipped by the worker), D2 at 20x, and HIST / U4 / U5 / U6 / S3 / S2 at 20x."""
    m = M_D11
    E = [e for e in u_entries(state, grid, 1) if e["kind"] in ("U1", "U2", "U3", "VAL", "EIG")]
    E.append({"entry_id": "D2|%s|x%d" % (sg(state, grid), m), "kind": "D2", "h_mult": m})
    E += [e for e in u_entries(state, grid, m) if e["kind"] in ("HIST", "U4", "U5", "U6", "S3")]
    E.append({"entry_id": "S2|%s|x%d" % (sg(state, grid), m), "kind": "S2", "h_mult": m})
    return E


def vstep_entries():
    """D10/D11: E5's own wrapper-vs-EULER-stepper verification of TGVr_128 (TGVr_64 as the control)."""
    return [{"entry_id": "VSTEP|TGVr_%d" % g, "kind": "VSTEP", "state": "TGVr", "grid": g} for g in (64, 128)]


def tgv128_verified():
    """None = not decided yet; True / False = the recorded VSTEP verdict."""
    d = load_entry("VSTEP|TGVr_128")
    if d is None:
        return None
    return d.get("row", {}).get("status") == "pass"


def scope_states_grids():
    out = []
    for g in GRIDS:
        for s in STATES:
            if (s, g) == ("TGVr", 128) and tgv128_verified() is not True:
                continue
            out.append((s, g))
    return out


# ---------------------------------------------------------------------------------------------- E5b (D12)
E5B_FIRST = ("BLOBcr", "BLOBcm", "TGVr", "TGVm")          # 'the first two cases' (clouds, TGV), both outputs
E5B_CHK = (("H1", 64), ("BLOBcr", 64))
E5B_MARCH = (("H1", 64), ("B2", 64), ("KHr", 64))          # KH_k2 = E5's KH state (lowest-ratio output)
E5B_OUTER = (("fgmres", 10), ("fgmres", 20))
E5B_TOLS = (1e-4, 1e-6, 1e-8)


def e5b_chk_entries():
    E = [{"entry_id": "E5b|SELFTEST", "kind": "BSELF"}]
    for s_, g in E5B_CHK:
        q = sg(s_, g)
        E.append({"entry_id": "E5b|P1|%s" % q, "kind": "P1"})
        E.append({"entry_id": "E5b|P2|%s|x20" % q, "kind": "P2", "h_mult": 20})
        for m in (5, 10, 20):
            E.append({"entry_id": "E5b|P3|%s|x%d" % (q, m), "kind": "P3", "h_mult": m})
        for fl in ("rus", "hllc"):
            E.append({"entry_id": "E5b|P4|%s|%s" % (q, fl), "kind": "P4", "flux": fl})
    return E


def e5b_u_entries(state, grid, m):
    q = sg(state, grid)
    items = ["heatlines_H4", "heatlines_H2", "flow_rus", "flow_hllc"]
    items += ["heatpart_%s_%s" % (h, st) for h in ("a", "b", "c") for st in ("H4", "H2")]
    items += ["flowpart_rus", "flowpart_hllc"]
    items += ["full_%s_%s_%s" % (h, st, fl) for h in ("a", "b", "c") for st in ("H4", "H2") for fl in ("rus", "hllc")]
    return [{"entry_id": "E5b|BU|%s|x%d|%s" % (q, m, it), "kind": "BU", "h_mult": m, "item": it} for it in items]


def m7_cfg(kind, heat=None, stencil=None, flux=None, order="fh", outer="fgmres", restart=20, tol=1e-8):
    return base_cfg(precond="M7", family="m7", inner="direct", inner_tol=None, m7kind=kind, heat=heat, stencil=stencil,
                    flux=flux, order=order if kind == "full" else None, outer=outer, restart=restart, outer_tol=tol)


def e5_best_heat_ref(state, grid, m):
    """E5's best heat-only preconditioner at multiple m (M2 or M3 with energy-row CG, from E5 C1)."""
    c1 = plan_c1(state, grid, m)
    if not group_entries_done(c1):
        return None, False
    ok = [(e, r) for e, r in _ok_solves("C1", state, grid, m, c1)
          if e["cfg"]["precond"] in ("M2", "M3") and e["cfg"]["inner"] == "cg_diag"]
    if not ok:
        return None, True
    e, _ = min(ok, key=lambda er: (er[1]["t_step_mean_ms"], er[0]["entry_id"]))
    return e, True


def e5b_bc_entries(state, grid, m):
    ref, ready = e5_best_heat_ref(state, grid, m)
    if not ready:
        return None
    cfgs = []
    for h in ("a", "b", "c"):
        for st in ("H4", "H2"):
            for fl in ("rus", "hllc"):
                cfgs.append(("M7", h, st, fl, "fh"))
    for h in ("a", "b", "c"):
        for st in ("H4", "H2"):
            cfgs.append(("heat", h, st, None, None))
    for fl in ("rus", "hllc"):
        cfgs.append(("flow", None, None, fl, None))
    if state in E5B_FIRST and m == 20:                        # B1: heat-first order on the first two cases only
        for h in ("a", "b"):
            for fl in ("rus", "hllc"):
                cfgs.append(("M7", h, "H4", fl, "hf"))
    out = []
    for outer, rs in E5B_OUTER:
        for tol in E5B_TOLS:
            for kind, h, st, fl, od in cfgs:
                c = m7_cfg("full" if kind == "M7" else kind, h, st, fl, od or "fh", outer, rs, tol)
                out.append(solve_entry("E5b|BC", state, grid, m, c))
            if ref is not None:
                c = dict(ref["cfg"])
                c.update(outer=outer, restart=rs, outer_tol=tol)
                out.append(solve_entry("E5b|BC", state, grid, m, c, {"from": ref["entry_id"], "role": "E5_reference"}))
    if ref is None:
        out.append(notrun_entry("E5b|BC", state, grid, m, "no ok E5 C1 M2/M3 cg_diag entry for the reference"))
    return out


def e5b_best_m7(state, grid, m, require_full=False):
    bc = e5b_bc_entries(state, grid, m)
    if bc is None or not group_entries_done(bc):
        return None, False
    ok = [(e, r) for e, r in _ok_solves("E5b|BC", state, grid, m, bc)
          if e["cfg"]["precond"] == "M7" and (not require_full or e["cfg"]["m7kind"] == "full")]
    return best_within(ok), True


def e5b_march_entries(state, grid):
    b, ready = e5b_best_m7(state, grid, 20)
    if not ready:
        return None
    if b is None:
        return [notrun_entry("E5b|BMARCH", state, grid, 20, "no ok M7 entry at 20x")]
    return [{"entry_id": "E5b|BMARCH|%s|x20|rb%d" % (sg(state, grid), rb), "kind": "BMARCH", "h_mult": 20,
             "cfg": b[0]["cfg"], "rebuild": rb, "nsteps": 40, "from": b[0]["entry_id"]} for rb in (1, 5, 20)]


# ---------------------------------------------------------------------------------------------- E5c (D13)
E5C_CHK = ("BLOBcr", 64)
E5C_ETAS = (0.01, 0.1, 1.0)
E5C_FIXED = (1e-6, 1e-8)


def e5b_best_two(state, grid, m):
    bc = e5b_bc_entries(state, grid, m)
    if bc is None or not group_entries_done(bc):
        return None, False
    ok = [(e, r) for e, r in _ok_solves("E5b|BC", state, grid, m, bc) if e["cfg"]["precond"] == "M7"]
    best = {}
    for e, r in ok:
        pid = precond_id(e["cfg"])
        if pid not in best or r["t_step_mean_ms"] < best[pid][1]["t_step_mean_ms"]:
            best[pid] = (e, r)
    return sorted(best.values(), key=lambda er: (er[1]["t_step_mean_ms"], er[0]["entry_id"]))[:2], True


def e5c_base_cfgs(state, grid, m):
    two, ready = e5b_best_two(state, grid, m)
    if not ready:
        return None
    ref, ready2 = e5_best_heat_ref(state, grid, m)
    if not ready2:
        return None
    out = [(e["cfg"], e["entry_id"], "E5b_best%d" % (i + 1)) for i, (e, _) in enumerate(two)]
    if ref is not None:
        out.append((ref["cfg"], ref["entry_id"], "E5_reference"))
    return out


def e5c_cb_entries(state, grid, m):
    bases = e5c_base_cfgs(state, grid, m)
    if bases is None:
        return None
    if not bases:
        return [notrun_entry("E5c|CB", state, grid, m, "no ok E5b / E5 base configuration")]
    out = []
    for cfg, src, role in bases:
        rs = cfg.get("restart") or 20
        for eta in E5C_ETAS:
            c = dict(cfg)
            c.update(outer="fgmres", restart=rs, eta=eta, outer_tol=1e-12)
            out.append(solve_entry("E5c|CB", state, grid, m, c, {"from": src, "role": role}))
        for tol in E5C_FIXED:
            c = dict(cfg)
            c.update(outer="fgmres", restart=rs, eta=None, outer_tol=tol)
            out.append(solve_entry("E5c|CB", state, grid, m, c, {"from": src, "role": role}))
    return out


def e5c_chk_entries():
    s_, g = E5C_CHK
    bases = e5c_base_cfgs(s_, g, 20)
    if bases is None:
        return None
    q = sg(s_, g)
    E = [{"entry_id": "E5c|EEST|%s|x20" % q, "kind": "EEST", "h_mult": 20}]
    for cfg, src, role in bases:
        if role in ("E5b_best1", "E5_reference"):
            E.append({"entry_id": "E5c|CA|%s|x20|%s" % (q, role), "kind": "CA", "h_mult": 20, "cfg": cfg,
                      "from": src, "role": role})
    return E


def e5c_checks_passed(ents):
    for e in ents:
        if e["kind"] == "CA" and e.get("role") != "E5b_best1":
            continue                                          # inexact-preconditioner Change A row: recorded, not gated
        d = load_entry(e["entry_id"])
        if d is None or d.get("row", {}).get("status") != "pass":
            return False
    return True


def e5c_march_entries(state, grid):
    b, ready = e5b_best_m7(state, grid, 20)
    if not ready:
        return None
    if b is None:
        return [notrun_entry("E5c|CMARCH", state, grid, 20, "no ok M7 entry at 20x")]
    out = []
    for eta in E5C_ETAS + (None,):
        c = dict(b[0]["cfg"])
        c.update(eta=eta, outer_tol=1e-12)
        tag = ("eta%g" % eta) if eta is not None else "tol1e-12"
        out.append({"entry_id": "E5c|CMARCH|%s|x20|%s" % (sg(state, grid), tag), "kind": "CMARCH", "h_mult": 20,
                    "cfg": c, "rebuild": 1, "nsteps": 40, "from": b[0]["entry_id"]})
    return out


def _plan_c2_d12(state, grid, m):
    """E5 C2 (D12/B7): the E5 best-two candidates plus the best M7 configuration at the same multiple."""
    out = plan_c2(state, grid, m)
    if out is None:
        return None
    b, ready = e5b_best_m7(state, grid, m)
    if not ready:
        return None
    if b is not None:
        c = dict(b[0]["cfg"])
        c.update(outer="fgmres", restart=20, outer_tol=1e-8)
        out = out + [solve_entry("C2", state, grid, m, c, {"from": b[0]["entry_id"], "role": "best_M7_D12"})]
    return out


# ---------------------------------------------------------------------------------------------- D14-D17 program
# Global order (E5e F2 with D16 and E5f G2), every stage at 20x before 30x:
#   (1) E5d checks: E5b line-solver self-test + P1-P4 (M8 uses them), E5d C1-C5, C7, C8, e_est plumbing, Change A,
#       GCR / GCRO-DR validation (F6); then C6
#   units (U1-U3, VAL, D2, EIG, histories at 20x and 30x) for every in-scope state and grid (cheap, after the checks)
#   (2) E5e S1 -> S2 -> S3 (64^3)
#   (3) E5d production at 20x (+ old-scheme comparison column, + E5d marched check)
#   (4) E5e O1 (20x) and O2-O4
#   (5) E5e D1-D3
#   (6) E5b/E5c on the new scheme at 20x (calibration of eta with solve-induced errors; flow-only M8f split)
#   (7) E5e X1 at 20x
#   (8) all 30x work (E5d production + comparison, O1, calibration, M8f, X1)
#   (10) E5f (F1, F2, F3 at 20x then 30x; F4 marches at 20x)
# A failed check blocks only its dependents (entries recorded as not_run:blocked_by_check:<names>), never the queue.
#
# Selection rules (written down, used verbatim by the planner on ORCD):
#   best(state, grid, m)   = best_within(ok production rows, 1.1): among status-ok rows, those whose step_error_rel is
#                            <= 1.1 x the smallest step_error_rel; the lowest t_step_mean_ms; ties -> smallest entry_id
#   best_two(state,grid,m) = the same candidate set, grouped by preconditioner identity (prec, stencil, flux); per
#                            identity its cheapest row; the two cheapest identities; ties -> smallest entry_id
#   X1(m)                  = among configuration names (d_cfg_name) that are ok on EVERY in-scope state/grid at m, the
#                            lowest geometric mean of t_step_over_tf / m; ties -> smallest name
#   default (E5e F5, E5f G6) until best() exists: M8a H4 Rusanov, FGMRES(10), eta = 0.1

M_STEPS = (20, 30)                                         # D16
F5 = {"prec": "M8a", "stencil": "H4", "flux": "rus", "restart": 10, "outer": "fgmres", "eta": 0.1, "tol": None}
D_CHK_STATE = ("H1", 64)
D_C8_STATES = (("H1", 64), ("B2", 64))
OM_STATES = (("H1", 64), ("B2", 64), ("KHr", 64))
D1_STATES = (("H1", 128), ("B2", 128), ("KHr", 128))
F4_STATES = (("H1", 64), ("B2", 64), ("KHr", 64), ("BLOBcr", 64), ("TGVr", 64))


def d_cfg_name(c):
    if E5D_CODE not in sys.path:
        sys.path.insert(0, E5D_CODE)
    import e5d_naming
    return e5d_naming.d_cfg_name(c)


def d_entry(phase, state, grid, m, cfg, kind="DSOLVE", extra=None):
    e = {"entry_id": "%s|%s|x%d|%s" % (phase, sg(state, grid), m, d_cfg_name(cfg)), "kind": kind, "phase": phase,
         "h_mult": m, "cfg": cfg}
    if extra:
        e.update(extra)
    return e


def check_status(entry_id):
    d = load_entry(entry_id)
    if d is None:
        return None
    return d.get("row", {}).get("status")


def d_chk1_entries():
    q = sg(*D_CHK_STATE)
    E = [e for e in e5b_chk_entries()]                                   # SELFTEST, P1-P4 (H1_64, BLOBcr_64)
    E += [{"entry_id": "E5d|C1|%s|x20" % q, "kind": "C1", "h_mult": 20},
          {"entry_id": "E5d|C2", "kind": "C2"}, {"entry_id": "E5d|C3", "kind": "C3"},
          {"entry_id": "E5d|C4|%s|x20" % q, "kind": "C4", "h_mult": 20},
          {"entry_id": "E5d|C4|%s|x1" % q, "kind": "C4", "h_mult": 1},
          {"entry_id": "E5d|C5|%s" % q, "kind": "C5"}, {"entry_id": "E5d|C7", "kind": "C7"},
          {"entry_id": "E5d|EESTD|%s|x20" % q, "kind": "EESTD", "h_mult": 20},
          {"entry_id": "E5d|KVAL|%s|x20" % q, "kind": "KVAL", "h_mult": 20}]
    for prec in ("M8b", "M8c"):
        E.append({"entry_id": "E5d|CAD|BLOBcr_64|x20|%s" % prec, "kind": "CAD", "h_mult": 20, "prec": prec})
    for t in ("march", "march_variants", "D1", "D3", "S2"):                 # ORCD-side smoke checks (I17)
        E.append({"entry_id": "E5d|SMK|%s|%s" % (q, t), "kind": "SMK", "target": t})
    E.append({"entry_id": "E5d|SMKF|%s|F1" % q, "kind": "F1", "h_mult": 20, "cfg": dict(F5)})
    E.append({"entry_id": "E5d|SMKF|%s|F2" % q, "kind": "F2", "h_mult": 20, "cfg": dict(F5)})
    E.append({"entry_id": "E5d|SMKF|%s|DMARCH" % q, "kind": "DMARCH", "h_mult": 20, "nsteps": 2, "cfg": dict(F5)})
    for s_, g in D_C8_STATES:
        for var in ("R0", "Rexact", "Rexact_Ndot_new"):
            E.append({"entry_id": "E5d|C8|%s|%s" % (sg(s_, g), var), "kind": "C8", "variant": var})
    return E


def d_chk2_entries():
    return [{"entry_id": "E5d|C6|H1_64", "kind": "C6", "ref_study": True},
            {"entry_id": "E5d|C6|B2_64", "kind": "C6"}]


GATES = {"adi": ["E5b|SELFTEST", "E5b|P1|H1_64", "E5b|P2|H1_64|x20", "E5b|P3|H1_64|x20", "E5b|P1|BLOBcr_64",
                 "E5b|P2|BLOBcr_64|x20", "E5b|P3|BLOBcr_64|x20"],
         "flow_rus": ["E5b|P4|H1_64|rus", "E5b|P4|BLOBcr_64|rus"],
         "flow_hllc": ["E5b|P4|H1_64|hllc", "E5b|P4|BLOBcr_64|hllc"],
         "scheme": ["E5d|C1|H1_64|x20", "E5d|C2", "E5d|C3", "E5d|C4|H1_64|x20", "E5d|C4|H1_64|x1", "E5d|C5|H1_64"],
         "eest": ["E5d|EESTD|H1_64|x20"],
         "krylov": ["E5d|KVAL|H1_64|x20"],
         "changeA": ["E5d|CAD|BLOBcr_64|x20|M8b"],
         "smk_march": ["E5d|SMK|H1_64|march"], "smk_om": ["E5d|SMK|H1_64|march_variants"],
         "smk_d1": ["E5d|SMK|H1_64|D1"], "smk_d3": ["E5d|SMK|H1_64|D3"], "smk_s2": ["E5d|SMK|H1_64|S2"],
         "smk_f12": ["E5d|SMKF|H1_64|F1", "E5d|SMKF|H1_64|F2"], "smk_dmarch": ["E5d|SMKF|H1_64|DMARCH"]}


def failed_gates(names):
    bad = []
    for g in names:
        for eid in GATES[g]:
            st = check_status(eid)
            if st is not None and (st.startswith("error") or st.startswith("not_run") or st == "fail"):
                bad.append(eid)
    return bad


def gates_for(cfg):
    g = ["scheme"]
    if cfg.get("prec") in ("M8a", "M8b"):
        g.append("adi")
    if cfg.get("flux"):
        g.append("flow_" + cfg["flux"])
    if cfg.get("eta") is not None:
        g.append("eest")
    if cfg.get("outer") in ("gcr", "gcrodr"):
        g.append("krylov")
    return g


def gated(e, extra_gates=()):
    """Replace an entry by a recorded not_run row when a check it depends on failed (never blocks the queue)."""
    cfg = e.get("cfg") or {}
    bad = failed_gates(list(gates_for(cfg)) + list(extra_gates))
    if bad:
        return {"entry_id": e["entry_id"], "kind": "notrun", "phase": e.get("phase", e["kind"]), "h_mult": e.get("h_mult"),
                "why": "blocked_by_check:" + ",".join(bad)}
    return e


def u_entries_d14(state, grid):
    E = [e for e in u_entries(state, grid, 1) if e["kind"] in ("U1", "U2", "U3", "VAL", "EIG")]
    for m in M_STEPS:
        E.append({"entry_id": "D2|%s|x%d" % (sg(state, grid), m), "kind": "D2", "h_mult": m})
        E.append({"entry_id": "HIST|%s|x%d" % (sg(state, grid), m), "kind": "HIST", "h_mult": m})
    return E


def d_production_cfgs():
    out = []
    for rs in (10, 20):
        for eta in (0.01, 0.1, 1.0):
            for st in ("H4", "H2"):
                for fl in ("rus", "hllc"):
                    out.append({"prec": "M8a", "stencil": st, "flux": fl, "restart": rs, "outer": "fgmres", "eta": eta,
                                "tol": None})
                out.append({"prec": "M8b", "stencil": st, "flux": None, "restart": rs, "outer": "fgmres", "eta": eta,
                            "tol": None})
            for fl in (None, "rus", "hllc"):
                out.append({"prec": "M8c", "stencil": None, "flux": fl, "restart": rs, "outer": "fgmres", "eta": eta,
                            "tol": None})
    return out


def d_production(state, grid, m):
    return [gated(d_entry("E5d|DS", state, grid, m, c, extra={"role": "production"})) for c in d_production_cfgs()]


def old_comparison_cfgs():
    """Old scheme (E5 section 2) comparison column (E5d E1): the best E5 heat-only configuration (global, from the
    recorded E5 C1 5x rows: M2/M3 with cg_diag, ok on every recorded state/grid, lowest geometric-mean t_step/t_f),
    and M7a/M7b (H4, Rusanov) -- each with FGMRES(20) at 1e-8 and at eta = 0.1."""
    best = None
    rows = {}
    for s_ in STATES_PRE_D11:
        if s_ == "T1":
            continue
        for g in GRIDS:
            for e in plan_c1(s_, g, 5):
                d = load_entry(e["entry_id"])
                if d is None or e["cfg"]["precond"] not in ("M2", "M3") or e["cfg"]["inner"] != "cg_diag":
                    continue
                r = d.get("row", {})
                if r.get("status") == "ok" and r.get("t_step_over_tf"):
                    rows.setdefault(cfg_name(e["cfg"]), []).append((s_, g, r["t_step_over_tf"], e["cfg"]))
    if rows:
        nmax = max(len(v) for v in rows.values())
        cand = [(float(np.exp(np.mean(np.log([x[2] for x in v])))), k, v[0][3]) for k, v in rows.items() if len(v) == nmax]
        if cand:
            best = sorted(cand)[0][2]
    out = []
    for base in ([best] if best else []) + [m7_cfg("full", "a", "H4", "rus"), m7_cfg("full", "b", "H4", "rus")]:
        for tol, eta in ((1e-8, None), (1e-12, 0.1)):
            c = dict(base)
            c.update(outer="fgmres", restart=20, outer_tol=tol, eta=eta)
            out.append(c)
    return out


def old_comparison(state, grid, m):
    return [solve_entry("E5d|OLD", state, grid, m, c, {"role": "old_scheme_comparison"}) for c in old_comparison_cfgs()]


def _ok_rows(ents):
    out = []
    for e in ents:
        if e.get("kind") not in ("DSOLVE", "solve"):
            continue
        d = load_entry(e["entry_id"])
        if d is None:
            continue
        r = d.get("row", {})
        if r.get("status") == "ok" and r.get("t_step_mean_ms") is not None:
            out.append((e, r))
    return out


def d_best(state, grid, m):
    """(cfg, entry_id) of best(state, grid, m), or (None, None) if production at m is not complete / has no ok row."""
    ents = d_production(state, grid, m)
    if not group_entries_done(ents):
        return None, None
    b = best_within(_ok_rows(ents))
    return (b[0]["cfg"], b[0]["entry_id"]) if b else (None, None)


def d_best_two(state, grid, m):
    ents = d_production(state, grid, m)
    if not group_entries_done(ents):
        return None
    ok = _ok_rows(ents)
    if not ok:
        return []
    errs = [r["step_error_rel"] for _, r in ok if r.get("step_error_rel") is not None]
    if errs:
        lim = 1.1 * min(errs)
        ok = [(e, r) for e, r in ok if r.get("step_error_rel") is not None and r["step_error_rel"] <= lim]
    best = {}
    for e, r in ok:
        pid = (e["cfg"]["prec"], e["cfg"].get("stencil"), e["cfg"].get("flux"))
        if pid not in best or (r["t_step_mean_ms"], e["entry_id"]) < (best[pid][1]["t_step_mean_ms"], best[pid][0]["entry_id"]):
            best[pid] = (e, r)
    two = sorted(best.values(), key=lambda er: (er[1]["t_step_mean_ms"], er[0]["entry_id"]))[:2]
    return [e["cfg"] for e, _ in two]


def cfg_or_default(state, grid, m):
    c, _ = d_best(state, grid, m)
    return (c, "E5d_best") if c else (dict(F5), "F5_default")


def e_S1(state, grid, m):
    c = dict(F5)
    return [gated({"entry_id": "E5e|S1|%s|x%d" % (sg(state, grid), m), "kind": "ES1", "h_mult": m, "cfg": c,
                   "nsteps": 300, "cfg_source": "F5_default"}, ("smk_march",))]


def e_S2(state, grid):
    return [gated({"entry_id": "E5e|S2|%s" % sg(state, grid), "kind": "ES2", "cfg": dict(F5), "cfg_source": "F5_default"}, ("smk_march", "smk_s2"))]


def e_S3(state, grid):
    return [gated({"entry_id": "E5e|S3|%s" % sg(state, grid), "kind": "ES3", "cfg": dict(F5), "cfg_source": "F5_default"}, ("smk_march",))]


def e_O1(state, grid, m):
    c, src = cfg_or_default(state, grid, m)
    out = []
    for outer, rs in (("fgmres", 10), ("fgmres", 20), ("gcr", 10), ("bicgstab", None)):
        cc = dict(c)
        if outer == "bicgstab" and cc["prec"] not in ("M8a", "M8b"):
            cc = dict(F5)                                     # BiCGStab only with the direct ADI preconditioner (O1)
        cc.update(outer=outer, restart=rs if rs else cc.get("restart", 10))
        out.append(gated(d_entry("E5e|O1", state, grid, m, cc, extra={"cfg_source": src, "role": "O1"})))
    return out


def e_OM(state, grid):
    c, src = cfg_or_default(state, grid, 20)
    out = []
    for var in ("guess0", "guess_extrap", "gcrodr2", "gcrodr5", "rebuild1", "rebuild5", "rebuild20"):
        e = {"entry_id": "E5e|OM|%s|x20|%s" % (sg(state, grid), var), "kind": "OM", "h_mult": 20, "cfg": dict(c),
             "variant": var, "cfg_source": src}
        out.append(gated(e, ("smk_om", "krylov") if var.startswith("gcrodr") else ("smk_om",)))
    return out


def e_D1(state, grid):
    return [gated({"entry_id": "E5e|D1|%s|x20" % sg(state, grid), "kind": "D1", "h_mult": 20, "cfg": dict(F5)}, ("smk_d1",))]


def e_D2(state, grid):
    out = []
    for cval in (29 / 48, 0.5, 0.278053841136, 0.375):
        c = dict(F5, flow_c=cval)
        out.append(gated(d_entry("E5e|D2", state, grid, 20, c, extra={"role": "D2"})))
    return out


def e_D3(state, grid):
    return [gated({"entry_id": "E5e|D3|%s" % sg(state, grid), "kind": "D3"}, ("smk_d3",))]


def e_calib(state, grid, m):
    two = d_best_two(state, grid, m)
    if two is None:
        return None
    out = []
    for i, c in enumerate(two):
        for eta, tol in ((0.01, None), (0.1, None), (1.0, None), (None, 1e-6), (None, 1e-8)):
            cc = dict(c, eta=eta, tol=tol)
            out.append(gated(d_entry("E5c|NEW", state, grid, m, cc, extra={"calib": True, "role": "best%d" % (i + 1)}),
                             ("changeA",)))
    if not two:
        out.append(notrun_entry("E5c|NEW", state, grid, m, "no ok E5d production row"))
    return out


def e_flowonly(state, grid, m):
    out = []
    for rs in (10, 20):
        for fl in ("rus", "hllc"):
            c = {"prec": "M8f", "stencil": None, "flux": fl, "restart": rs, "outer": "fgmres", "eta": 0.1, "tol": None}
            out.append(gated(d_entry("E5b|NEW", state, grid, m, c, extra={"role": "flow_only"})))
    return out


def x1_cfg(m, sgs):
    names = {}
    for s_, g in sgs:
        ents = d_production(s_, g, m)
        if not group_entries_done(ents):
            return None, False
        for e, r in _ok_rows(ents):
            names.setdefault(d_cfg_name(e["cfg"]), {})[(s_, g)] = (r["t_step_over_tf"], e["cfg"])
    full = [(float(np.exp(np.mean(np.log([v[0] / m for v in d.values()])))), k, next(iter(d.values()))[1])
            for k, d in names.items() if len(d) == len(sgs)]
    if not full:
        return None, True
    return sorted(full)[0][2], True


def e_X1(state, grid, m, sgs):
    c, ready = x1_cfg(m, sgs)
    if not ready:
        return None
    if c is None:
        return [notrun_entry("E5e|X1", state, grid, m, "no configuration ok on every case")]
    return [gated(d_entry("E5e|X1", state, grid, m, c, extra={"role": "X1"}))]


def e_F1F2(state, grid, m):
    return [gated({"entry_id": "E5f|F1|%s|x%d" % (sg(state, grid), m), "kind": "F1", "h_mult": m, "cfg": dict(F5)}, ("smk_f12",)),
            gated({"entry_id": "E5f|F2|%s|x%d" % (sg(state, grid), m), "kind": "F2", "h_mult": m, "cfg": dict(F5)}, ("smk_f12",))]


def e_F3(state, grid, m):
    c, src = cfg_or_default(state, grid, m)
    out = []
    for fd in ({"mode": "none"}, {"mode": "rungs", "kind": "one", "eps": 1e-7}, {"mode": "all", "kind": "one", "eps": 1e-7},
               {"mode": "all", "kind": "central", "eps": 1e-5}):
        cc = dict(c, fd=fd)
        out.append(gated(d_entry("E5f|F3", state, grid, m, cc, extra={"cfg_source": src, "role": "F3"})))
    return out


def e_F4(state, grid):
    c, src = cfg_or_default(state, grid, 20)
    out = []
    for tag, fd in (("a_jvp", {"mode": "none"}), ("c_fd_all", {"mode": "all", "kind": "one", "eps": 1e-7})):
        out.append(gated({"entry_id": "E5f|F4|%s|x20|%s" % (sg(state, grid), tag), "kind": "ES1", "h_mult": 20,
                          "cfg": dict(c, fd=fd), "nsteps": 100, "cfg_source": src}, ("smk_march",)))
    return out


PAUSE_FILE = os.path.join(RESULTS_DIR, "PAUSE_D19")       # D19: production paused while this file exists


def production_paused():
    return os.path.exists(PAUSE_FILE)


def plan(return_blocked=False, summary=None):
    """D14-D17 plan (see the header above), strictly staged; dependent stages are planned on ORCD from recorded
    entries.  [(gid, params, entries)]; blocked = groups not yet emitted.
    D19: while PAUSE_FILE exists, every production stage (E5e S1 onward) is paused: not emitted and not counted as
    blocked, so chains and keeper end once the unpaused work is done.  summary = a list -> every production stage is
    evaluated and (stage kind, gid, state) appended, state in done / pending / not_plannable (pause report only)."""
    out = []
    blocked = [0]
    stage_ok = [True]
    prod_mode = [False]
    paused = production_paused()
    sgs = scope_states_grids()
    sg64 = [(s_, g) for s_, g in sgs if g == 64]

    def add(kind, s_, g, mm, ents):
        if summary is not None and prod_mode[0]:
            gid = "%s|%s|x%s" % (kind, sg(s_, g), mm)
            summary.append(("%s x%s" % (kind, mm), gid, "not_plannable" if ents is None else
                            ("done" if group_entries_done(ents) else "pending")))
            return
        if ents is None:
            blocked[0] += 1
            stage_ok[0] = False
            return
        out.append(("%s|%s|x%s" % (kind, sg(s_, g), mm), {"kind": kind, "state": s_, "grid": g, "h_mult": mm}, ents))
        if not group_entries_done(ents):
            stage_ok[0] = False

    def add_multi(gid, ents):
        out.append((gid, {"kind": "MULTI", "state": D_CHK_STATE[0], "grid": D_CHK_STATE[1], "h_mult": None}, ents))
        if not group_entries_done(ents):
            stage_ok[0] = False

    def stage(fn):
        if prod_mode[0] and summary is not None:
            fn()
            return
        if prod_mode[0] and paused:
            return                                             # D19: paused, neither emitted nor blocked
        if not stage_ok[0]:
            blocked[0] += 1
            return
        fn()

    def s0():
        out.append(("VSTEP|TGVr", {"kind": "VSTEP", "state": "TGVr", "grid": 128, "h_mult": None}, vstep_entries()))
        if tgv128_verified() is None or not group_entries_done(vstep_entries()):
            stage_ok[0] = False

    stage(s0)
    stage(lambda: add_multi("E5d|CHK1", d_chk1_entries()))
    stage(lambda: add_multi("E5d|CHK6", d_chk2_entries()))
    stage(lambda: [add("U", s_, g, "20+30", u_entries_d14(s_, g)) for s_, g in sgs])
    prod_mode[0] = True                                        # D19: everything below is production
    stage(lambda: [add("E5e|S1", s_, g, m, e_S1(s_, g, m)) for m in M_STEPS for s_, g in sg64])
    stage(lambda: [add("E5e|S2", s_, g, "sweep", e_S2(s_, g)) for s_, g in sg64])
    stage(lambda: [add("E5e|S3", s_, g, "ladder", e_S3(s_, g)) for s_, g in sg64])

    def prod(m):
        def f():
            for s_, g in sgs:
                add("E5d|DS", s_, g, m, d_production(s_, g, m))
            for s_, g in sgs:
                add("E5d|OLD", s_, g, m, old_comparison(s_, g, m))
        return f
    stage(prod(20))
    stage(lambda: [add("E5d|DMARCH", s_, g, 20, [gated({"entry_id": "E5d|DMARCH|%s|x20" % sg(s_, g), "kind": "DMARCH",
                                                        "h_mult": 20, "nsteps": 40, "cfg": cfg_or_default(s_, g, 20)[0]}, ("smk_dmarch",))])
                   for s_, g in OM_STATES])
    stage(lambda: [add("E5e|O1", s_, g, 20, e_O1(s_, g, 20)) for s_, g in sgs])
    stage(lambda: [add("E5e|OM", s_, g, 20, e_OM(s_, g)) for s_, g in OM_STATES])
    stage(lambda: ([add("E5e|D1", s_, g, 20, e_D1(s_, g)) for s_, g in D1_STATES if (s_, g) in sgs] +
                   [add("E5e|D2", s_, g, 20, e_D2(s_, g)) for s_, g in sg64] +
                   [add("E5e|D3", s_, g, "-", e_D3(s_, g)) for s_, g in sgs if g == 128]))
    stage(lambda: ([add("E5c|NEW", s_, g, 20, e_calib(s_, g, 20)) for s_, g in sgs] +
                   [add("E5b|NEW", s_, g, 20, e_flowonly(s_, g, 20)) for s_, g in sgs]))
    stage(lambda: [add("E5e|X1", s_, g, 20, e_X1(s_, g, 20, sgs)) for s_, g in sgs])
    stage(prod(30))
    stage(lambda: ([add("E5e|O1", s_, g, 30, e_O1(s_, g, 30)) for s_, g in sgs] +
                   [add("E5c|NEW", s_, g, 30, e_calib(s_, g, 30)) for s_, g in sgs] +
                   [add("E5b|NEW", s_, g, 30, e_flowonly(s_, g, 30)) for s_, g in sgs]))
    stage(lambda: [add("E5e|X1", s_, g, 30, e_X1(s_, g, 30, sgs)) for s_, g in sgs])
    for m in M_STEPS:
        stage(lambda m=m: ([add("E5f|F12", s_, g, m, e_F1F2(s_, g, m)) for s_, g in sgs] +
                           [add("E5f|F3", s_, g, m, e_F3(s_, g, m)) for s_, g in sgs]))
    stage(lambda: [add("E5f|F4", s_, g, 20, e_F4(s_, g)) for s_, g in F4_STATES if (s_, g) in sgs])
    if return_blocked:
        return out, blocked[0]
    return out


def paused_summary():
    """D19 pause report: per production stage, groups done / pending (paused) / not yet plannable (paused)."""
    rows = []
    plan(summary=rows)
    out = {}
    for st, gid, state in rows:
        d = out.setdefault(st, {"done": 0, "pending": 0, "not_plannable": 0})
        d[state] += 1
    return out


def program_of(entry_id):
    for p in ("E5b|", "E5c|", "E5d|", "E5e|", "E5f|"):
        if entry_id.startswith(p):
            return p[:-1]
    return "E5"


def classify_scope(entry_id, h_mult):
    """Scope label of a recorded entry for the report (D10/D11)."""
    parts = entry_id.split("|")
    sgid = parts[1] if len(parts) > 1 else ""
    if sgid.startswith("T1_"):
        return "out_of_scope_D10"
    if h_mult in (1, 5, 10):
        return "context_D11"
    return "in_scope"


def checks_plan():
    """First job (decision 3 / the directive 'test the checks first'): validation, D2, S1-S3 at 64^3 only."""
    out = []
    for s in STATES:
        ents = [e for e in u_entries(s, 64, 1) if e["kind"] in ("VAL", "D2", "EIG", "S1", "S3", "HIST", "U4", "U5")]
        ents += [e for e in u_entries(s, 64, 5) if e["kind"] in ("S2", "S3", "HIST")]
        out.append(("CHK|%s" % sg(s, 64), {"kind": "U", "state": s, "grid": 64, "h_mult": None}, ents))
    return out
