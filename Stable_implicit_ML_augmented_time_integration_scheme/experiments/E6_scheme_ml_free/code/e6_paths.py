"""E6 paths, cases, configurations and the plan.  Pure python (no jax): safe on the ORCD login node.

Layout, E6 root = experiments/E6_scheme_ml_free/:
  spec/ code/ results/ (-> POOL /orcd/pool/005/sanaamz/E6/results on ORCD) logs/{progress.log, slurm/} report/
READ-ONLY inputs (E6 brief; sha256 in code/PROVENANCE.txt and in every entry): KB code (m_tarm, kb_common, kb_paths),
E2 code + states + M4 eigenvalue entries, E4 code (e4_krylov) + states + M4 entries, E3 code (e3_common.rms), E1 code
(nested AD e1_ad, the ladder E3's e3_ad uses), E5 entries (VSTEP|TGVr_128 verdict).  Copied (adapted imports only):
E5 e5_core -> e6_core, E5 e5_state -> e6_state, E5b e5b_m7 -> e6_m7 (sources' sha256 in PROVENANCE.txt).

Plan (H9):  GATE (W0, W1 gate; W2, W3, H6 reported)  ->  [only if the gate verdict is an explicit 'pass']
            SMK (128^3 smoke per case, H8c; gates that case's 128^3 entries)
            T1 (64^3 marches, then 128^3) -> T2 -> T3 -> T4 -> T5 -> T6 (T6W0/T6W1 for the frozen L first; gate T6 marches)
A group whose gate/smoke failed is RECORDED with status not_run:blocked_by_check:<name> (never skipped silently).
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))                 # .../E6_scheme_ml_free/code
E6 = os.path.dirname(HERE)
EXPERIMENTS = os.path.dirname(E6)
ROOT = os.path.dirname(EXPERIMENTS)
KB_CODE = os.path.join(EXPERIMENTS, "krylov_builtin_vs_own", "code")
E1_CODE = os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "code")
E2_ROOT = os.path.join(EXPERIMENTS, "cost_step_count_run_stats")
E2_CODE = os.path.join(E2_ROOT, "code")
E2_ENTRIES = os.path.join(E2_ROOT, "results", "entries")
E3_CODE = os.path.join(EXPERIMENTS, "E3_step_size_resolution", "code")
E4_ROOT = os.path.join(EXPERIMENTS, "E4_followups")
E4_CODE = os.path.join(E4_ROOT, "code")
E5_ROOT = os.path.join(EXPERIMENTS, "E5_scheme_cost")
E5_ENTRIES = os.path.join(E5_ROOT, "results", "entries")
E5B_CODE = os.path.join(EXPERIMENTS, "E5b_adi_beam_warming", "code")          # only named by the e6_core copy
POOL = "/orcd/pool/005/sanaamz/E6"

RESULTS_SUB = os.environ.get("E6_RESULTS_SUB", "")                # "smoke" for the pre-launch smoke job only
RESULTS_DIR = os.path.join(E6, "results", RESULTS_SUB) if RESULTS_SUB else os.path.join(E6, "results")
ENTRIES_DIR = os.path.join(RESULTS_DIR, "entries")
HIST_DIR = os.path.join(RESULTS_DIR, "histories")                # H8(a): created by deploy, driver and worker
ATTEMPTS_DIR = os.path.join(RESULTS_DIR, "attempts")
CLAIMS_DIR = os.path.join(RESULTS_DIR, "claims")
FIG_DIR = os.path.join(RESULTS_DIR, "figs")
STATUS_FILE = os.path.join(RESULTS_DIR, "STATUS.md")
LOGS_DIR = os.path.join(E6, "logs")
PROGRESS_LOG = os.path.join(LOGS_DIR, "progress.log" if not RESULTS_SUB else "progress_%s.log" % RESULTS_SUB)
REPORT_DIR = os.path.join(E6, "report")
WEIGHTS_JSON = os.path.join(HERE, "e6_weights.json")

# ---------------------------------------------------------------------------------------------- cases (spec 4)
CASES = ("TGV", "heater", "blast")
CASE_STATE = {"TGV": "TGVr", "heater": "Q1a", "blast": "B2"}
CASE_DESC = {"TGV": "Taylor-Green vortex (TGV_k2; E4 L4 output TGVr)",
             "heater": "heater (E3 heater Q1, t ~ 0.6; E4 L7 state Q1a)",
             "blast": "blast wave (E2 B2, baseline blast, t = 0.5)"}
STATE_SOURCE = {"B2": "e2", "Q1a": "e4L7", "TGVr": "e4L4"}
GRIDS = (64, 128)
MULTS = (10, 20, 30)
NSTEPS = 10
LONG = ("heater", 64, 20, 50)                                      # the one 50-step march (spec 4)
W1_CASE = "heater"                                                 # W1 'one 64^3 state' (heat-stiff, exercises L, M_heat)
W2_CASES = ("TGV", "heater")
W2_MULTS = (1, 2, 4, 8)

BASE = {"L": "exact", "prec": "both", "tau_in": 1e-2, "tau_cg": 1e-3, "eta": 0.1, "inner_cap": 100, "restart": 10,
        "outer_cap": 10, "stop": "rule", "eps_slope": 1e-7}
T4_VARIANTS = ("none", "heat", "flow")                              # 'both' = T1
T5_VARIANTS = ({"tau_cg": 1e-1}, {"tau_cg": 1e-2}, {"tau_cg": 1e-6}, {"tau_in": 1e-1}, {"tau_in": 1e-4}, {"eta": 0.01})


def cfg(**kw):
    c = dict(BASE)
    c.update(kw)
    return c


def cfg_name(c):
    diff = []
    for k in ("L", "prec", "tau_in", "tau_cg", "eta", "inner_cap", "restart", "outer_cap", "stop", "eps_slope"):
        if c.get(k) != BASE[k]:
            v = c.get(k)
            diff.append("%s-%s" % (k, ("%g" % v) if isinstance(v, float) else v))
    return "base" if not diff else "_".join(diff)


def sg(state, grid):
    return "%s_%d" % (state, grid)


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_.=-]", "_", s.replace("|", "__"))


def entry_path(eid):
    return os.path.join(ENTRIES_DIR, safe_name(eid) + ".json")


def hist_path(eid):
    return os.path.join(HIST_DIR, safe_name(eid) + ".json")


def load_entry(eid):
    try:
        return json.load(open(entry_path(eid)))
    except Exception:
        return None


def status_of(eid):
    d = load_entry(eid)
    return None if d is None else str(d.get("row", {}).get("status"))


def tgv128_verified():
    """E5's VSTEP verdict for TGVr_128 (I13), READ-ONLY.  None = no entry."""
    try:
        d = json.load(open(os.path.join(E5_ENTRIES, "VSTEP__TGVr_128.json")))
    except Exception:
        return None
    return d.get("row", {}).get("status") == "pass"


# ---------------------------------------------------------------------------------------------- the gate (spec 3)
def gate_entries():
    st = CASE_STATE
    E = [{"entry_id": "W0", "kind": "W0"},
         {"entry_id": "W1|%s" % sg(st[W1_CASE], 64), "kind": "W1", "case": W1_CASE, "state": st[W1_CASE], "grid": 64,
          "L": "exact"},
         {"entry_id": "W3", "kind": "W3"}]
    for c in W2_CASES:
        E.append({"entry_id": "W2|%s" % sg(st[c], 64), "kind": "W2", "case": c, "state": st[c], "grid": 64})
    for m in MULTS:                                                # H6: blast 64^3 step-1 phase diagnostic
        E.append({"entry_id": "H6|%s|x%d" % (sg(st["blast"], 64), m), "kind": "MARCH", "case": "blast",
                  "state": st["blast"], "grid": 64, "h_mult": m, "nsteps": 1, "cfg": cfg(), "role": "H6"})
    return E


GATE_IDS = ("W0", "W1|%s" % sg(CASE_STATE[W1_CASE], 64))


def gate_verdict():
    """'pass' only if BOTH gate entries exist and are explicitly 'pass' (L026: never default to pass); 'fail' if any is
    recorded with another status; None while pending."""
    sts = [status_of(e) for e in GATE_IDS]
    if any(s is None for s in sts):
        return None
    return "pass" if all(s == "pass" for s in sts) else "fail"


# ---------------------------------------------------------------------------------------------- production (spec 5)
def march_entry(stage, case, grid, m, c, nsteps=NSTEPS, role=None, extra_id=""):
    st = CASE_STATE[case]
    eid = "%s|%s|x%d|%s|n%d%s" % (stage, sg(st, grid), m, cfg_name(c), nsteps, extra_id)
    return {"entry_id": eid, "kind": "MARCH", "stage": stage, "case": case, "state": st, "grid": grid, "h_mult": m,
            "nsteps": nsteps, "cfg": c, "role": role or stage}


def smoke_entry(case):
    st = CASE_STATE[case]
    return {"entry_id": "SMK|%s" % sg(st, 128), "kind": "SMK", "case": case, "state": st, "grid": 128, "h_mult": 20,
            "cfg": cfg()}


def production_groups():
    G = []

    def grp(gid, ents, state=None, grid=None, kind=None, needs=()):
        G.append((gid, {"state": state, "grid": grid, "kind": kind or "STATE", "needs": list(needs)}, ents))
    for c in CASES:                                                # T1 at 64^3 (+ the 50-step march)
        for m in MULTS:
            e = march_entry("T1", c, 64, m, cfg())
            grp("T1|%s|x%d" % (sg(CASE_STATE[c], 64), m), [e], CASE_STATE[c], 64)
    c, g, m, n = LONG
    grp("T1|%s|x%d|n%d" % (sg(CASE_STATE[c], g), m, n), [march_entry("T1", c, g, m, cfg(), nsteps=n, role="T1long")],
        CASE_STATE[c], g)
    grp("SMK", [smoke_entry(c) for c in CASES], kind="MULTI")      # H8(c): 128^3 smoke per case before production
    for c in CASES:                                                # T1 at 128^3
        for m in MULTS:
            e = march_entry("T1", c, 128, m, cfg())
            grp("T1|%s|x%d" % (sg(CASE_STATE[c], 128), m), [e], CASE_STATE[c], 128, needs=["SMK|%s" % sg(CASE_STATE[c], 128)])
    for gr in GRIDS:                                               # T2
        for c in CASES:
            ents = [{"entry_id": "T2|%s|x%d" % (sg(CASE_STATE[c], gr), m), "kind": "T2", "case": c,
                     "state": CASE_STATE[c], "grid": gr, "h_mult": m, "cfg": cfg()} for m in MULTS]
            grp("T2|%s" % sg(CASE_STATE[c], gr), ents, CASE_STATE[c], gr,
                needs=(["SMK|%s" % sg(CASE_STATE[c], 128)] if gr == 128 else []))
    for gr in GRIDS:                                               # T3
        for c in CASES:
            for m in MULTS:
                e = march_entry("T3", c, gr, m, cfg(), role="T3")
                e["kind"] = "T3"
                grp("T3|%s|x%d" % (sg(CASE_STATE[c], gr), m), [e], CASE_STATE[c], gr,
                    needs=(["SMK|%s" % sg(CASE_STATE[c], 128)] if gr == 128 else []))
    for c in CASES:                                                # T4
        for m in MULTS:
            ents = [march_entry("T4", c, 64, m, cfg(prec=v, inner_cap=300)) for v in T4_VARIANTS]
            grp("T4|%s|x%d" % (sg(CASE_STATE[c], 64), m), ents, CASE_STATE[c], 64)
    for c in CASES:                                                # T5
        ents = [march_entry("T5", c, 64, 20, cfg(**v)) for v in T5_VARIANTS]
        grp("T5|%s|x20" % sg(CASE_STATE[c], 64), ents, CASE_STATE[c], 64)
    grp("T6W", [{"entry_id": "T6W0", "kind": "W0", "L": "frozen"},
                {"entry_id": "T6W1|%s" % sg(CASE_STATE[W1_CASE], 64), "kind": "W1", "case": W1_CASE,
                 "state": CASE_STATE[W1_CASE], "grid": 64, "L": "frozen"}], kind="MULTI")
    for c in CASES:                                                # T6
        grp("T6|%s|x20" % sg(CASE_STATE[c], 64), [march_entry("T6", c, 64, 20, cfg(L="frozen"))], CASE_STATE[c], 64,
            needs=["T6W0", "T6W1|%s" % sg(CASE_STATE[W1_CASE], 64)])
    return G


def plan(return_blocked=False, gate_only=False):
    """Gate group always; production groups only after an explicit gate 'pass'.  A group whose 'needs' entries are
    recorded but not ok/pass is returned as a NOTRUN group (the worker records not_run:blocked_by_check:<names>); a
    group whose needs are unrecorded yet is 'blocked' (counted, not emitted)."""
    out = [("GATE", {"kind": "MULTI", "needs": []}, gate_entries())]
    blocked = 0
    if gate_only or gate_verdict() != "pass":
        return (out, blocked) if return_blocked else out
    for gid, params, ents in production_groups():
        needs = params.get("needs") or []
        sts = {n: status_of(n) for n in needs}
        if any(s is None for s in sts.values()):
            blocked += 1
            continue
        bad = [n for n, s in sts.items() if s not in ("ok", "pass")]
        if bad:
            params = dict(params, kind="NOTRUN", reason="not_run:blocked_by_check:%s" % ",".join(bad))
        out.append((gid, params, ents))
    return (out, blocked) if return_blocked else out
