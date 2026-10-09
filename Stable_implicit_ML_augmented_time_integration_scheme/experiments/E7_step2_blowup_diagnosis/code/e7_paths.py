"""E7 paths, the one cell, the four run configurations and the plan.  Pure python (no jax): safe on the ORCD login node.

E7 = step-2 blow-up diagnosis (spec/SPEC.md, user go 2026-10-05).  Code = copies of the E6b code (sha in PROVENANCE.txt)
with minimal changes; this module replaces e6b_paths (paths/registry/config helpers copied verbatim, plan new).

Cell (all runs): heater state Q1a (E3 heater Q1, t ~ 0.6, E4 L7 state) at 128^3, dt = 20 x dt_RK3, 10 steps,
heat-only preconditioner M_heat = (1 - gamma dt L_kappa)^5 (tau_CG 1e-3), bounded weights, chord iteration with
FGMRES(10), tau_in 1e-2, inner cap 100, outer cap 10 (T: 50), RK3 reference at dt_RK3 from the same state (E6 H2).

Runs, in priority order (two chains share the plan):
  C   control: explicit AB2 predictor u^P = u_n + dt (3/2 f_n - 1/2 f_{n-1}), old top-rung weight (EW_4)(dt L)/E, E6 stop
      rule min(0.1 e_est, 0.1 |G0|), exact heat-Jacobian L, heat-only M  (= the E6 baseline with M_heat only)
  T   tight: SBDF2 heat-implicit predictor with L_kappa + constant top-rung weight (7/1440)/E, L exact, heat-only M
      (the blown-up configuration, E6b J9 config (a) heat twin), stop at |G| <= 1e-8 |G0|, outer cap 50
  C0  control at the EXACT earlier-code configuration (E6 T1|Q1a_128|x20: AB2, old W_4, M = M_heat x M_flow) through
      the new code: the step-by-step reproduction test against the stored E6 entry (the E6 cell used heat x flow)
  X   exact-L predictor: as the blown-up configuration (SBDF2, constant W_4, L exact, heat-only M, e_est rule) but the
      predictor solves ((3/2) I - dt L) u^P = rhs with the exact heat Jacobian L = J_G(u_n) (and N = f - L u with that L)
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
E7 = os.path.dirname(HERE)
EXPERIMENTS = os.path.dirname(E7)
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
E5B_CODE = os.path.join(EXPERIMENTS, "E5b_adi_beam_warming", "code")
E6_ROOT = os.path.join(EXPERIMENTS, "E6_scheme_ml_free")
E6_CODE = os.path.join(E6_ROOT, "code")
E6_ENTRIES = os.path.join(E6_ROOT, "results", "entries")
E6B_ROOT = os.path.join(EXPERIMENTS, "E6b_stabilised_step")
E6B_ENTRIES = os.path.join(E6B_ROOT, "results", "entries")
POOL = "/orcd/pool/005/sanaamz/E7"

RESULTS_SUB = os.environ.get("E7_RESULTS_SUB", "")
RESULTS_DIR = os.path.join(E7, "results", RESULTS_SUB) if RESULTS_SUB else os.path.join(E7, "results")
ENTRIES_DIR = os.path.join(RESULTS_DIR, "entries")
HIST_DIR = os.path.join(RESULTS_DIR, "histories")
STEPS_DIR = os.path.join(RESULTS_DIR, "steps")              # per-step JSON, written the moment each step ends
ATTEMPTS_DIR = os.path.join(RESULTS_DIR, "attempts")
CLAIMS_DIR = os.path.join(RESULTS_DIR, "claims")
FIG_DIR = os.path.join(RESULTS_DIR, "figs")
STATUS_FILE = os.path.join(RESULTS_DIR, "STATUS.md")
LOGS_DIR = os.path.join(E7, "logs")
PROGRESS_LOG = os.path.join(LOGS_DIR, "progress.log" if not RESULTS_SUB else "progress_%s.log" % RESULTS_SUB)
REPORT_DIR = os.path.join(E7, "report")

CASES = ("TGV", "heater", "blast")
CASE_STATE = {"TGV": "TGVr", "heater": "Q1a", "blast": "B2"}
CASE_DESC = {"TGV": "Taylor-Green vortex (TGV_k2; E4 L4 output TGVr)",
             "heater": "heater (E3 heater Q1, t ~ 0.6; E4 L7 state Q1a)",
             "blast": "blast wave (E2 B2, baseline blast, t = 0.5)"}
STATE_SOURCE = {"B2": "e2", "Q1a": "e4L7", "TGVr": "e4L4"}
GRIDS = (64, 128)
MULTS = (10, 20, 30)
NSTEPS = 10
W2_MULTS = (1, 2, 4, 8)

BASE = {"L": "exact", "prec": "both", "tau_in": 1e-2, "tau_cg": 1e-3, "eta": 0.1, "inner_cap": 100, "restart": 10,
        "outer_cap": 10, "stop": "rule", "eps_slope": 1e-7, "pred": "sbdf2", "w4": "const", "tau_P": 1e-6}

# ---------------------------------------------------------------------------------------------- E7 cell and runs
CELL_CASE, CELL_GRID, CELL_MULT, CELL_NSTEPS = "heater", 128, 20, 10
RUNS = (   # (run id, plain-English label, cfg overrides) in priority order
    ("C", "control: explicit AB2 predictor, old top-rung weight, E6 e_est stop rule, heat-only M",
     {"pred": "ab2", "w4": "poly", "prec": "heat"}),
    ("T", "tight: SBDF2 predictor with L_kappa, constant top-rung weight, stop |G| <= 1e-8 |G0|, outer cap 50, heat-only M",
     {"prec": "heat", "stop": "rel1e-8", "outer_cap": 50}),
    ("C0", "control at the exact earlier-code configuration (AB2, old top-rung weight, e_est rule, M = M_heat x M_flow)",
     {"pred": "ab2", "w4": "poly", "prec": "both"}),
    ("X", "exact-L predictor: SBDF2 solved with the exact heat Jacobian L, constant top-rung weight, e_est rule, heat-only M",
     {"prec": "heat", "pred": "sbdf2_exact"}),
    ("B50", "50-step baseline march: exact-L SBDF2 predictor (tau_P 1e-6 as in the 10-step run), bounded weights, slope and "
     "top rung at u^P, constant top-rung weight 7/1440, e_est rule, heat-only M",
     {"prec": "heat", "pred": "sbdf2_exact"}),
)
RUN_NSTEPS = {"B50": 50}                     # task B (2026-10-05): every other run is 10 steps
# earlier-code / blown-up reference entries for the step-by-step comparison (READ-ONLY)
REF_ENTRIES = {"C": os.path.join(E6_ENTRIES, "T1__Q1a_128__x20__base__n10.json"),
               "C0": os.path.join(E6_ENTRIES, "T1__Q1a_128__x20__base__n10.json"),
               "T": os.path.join(E6B_ENTRIES, "J9a__R1__Q1a_128__x20__prec-heat__n10.json"),
               "X": os.path.join(E6B_ENTRIES, "J9a__R1__Q1a_128__x20__prec-heat__n10.json"),
               "B50": "E7X|Q1a_128|x20|prec-heat_pred-sbdf2_exact|n10"}      # an E7 entry id (resolved by entry_path)


def cfg(**kw):
    c = dict(BASE)
    c.update(kw)
    return c


def cfg_name(c):
    diff = []
    for k in BASE:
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


def steps_dir(eid):
    return os.path.join(STEPS_DIR, safe_name(eid))


def load_entry(eid):
    try:
        return json.load(open(entry_path(eid)))
    except Exception:
        return None


def status_of(eid):
    d = load_entry(eid)
    return None if d is None else str(d.get("row", {}).get("status"))


def tgv128_verified():
    try:
        d = json.load(open(os.path.join(E5_ENTRIES, "VSTEP__TGVr_128.json")))
    except Exception:
        return None
    return d.get("row", {}).get("status") == "pass"


def load_entry_e6(eid):
    """An E6 entry (READ-ONLY)."""
    try:
        return json.load(open(os.path.join(E6_ENTRIES, safe_name(eid) + ".json")))
    except Exception:
        return None


def run_entry(rid, label, over, grid=CELL_GRID, nsteps=CELL_NSTEPS):
    st = CASE_STATE[CELL_CASE]
    c = cfg(**over)
    eid = "E7%s|%s|x%d|%s|n%d" % (rid, sg(st, grid), CELL_MULT, cfg_name(c), nsteps)
    return {"entry_id": eid, "kind": "MARCH", "stage": "E7" + rid, "run": rid, "label": label, "case": CELL_CASE,
            "state": st, "grid": grid, "h_mult": CELL_MULT, "nsteps": nsteps, "cfg": c, "role": "E7" + rid,
            "ref_entry": REF_ENTRIES.get(rid)}


def groups(grid=CELL_GRID, nsteps=CELL_NSTEPS):
    st = CASE_STATE[CELL_CASE]
    out = []
    for rid, label, over in RUNS:
        e = run_entry(rid, label, over, grid, RUN_NSTEPS.get(rid, nsteps) if nsteps == CELL_NSTEPS else nsteps)
        out.append(("E7%s|%s" % (rid, sg(st, grid)), {"state": st, "grid": grid, "kind": "STATE", "needs": []}, [e]))
    return out


def plan(return_blocked=False, gate_only=False):
    """The four E7 groups in priority order (C, T, C0, X); E7_GROUP=<run, e.g. E7C> restricts to one group.  E7_SMOKE=1 -> the same four runs at 64^3, 2 steps
    (smoke only, never production; use with E7_RESULTS_SUB=smoke)."""
    if os.environ.get("E7_SMOKE") == "1":
        out = groups(grid=64, nsteps=2)
    else:
        out = groups()
    out = out + zgroups(smoke=os.environ.get("E7_SMOKE") == "1")
    only = os.environ.get("E7_GROUP")                  # one chain per run: the chain's job env names its group
    if only:
        out = [g for g in out if g[0] == only or g[0].split("|")[0] == only]
        assert out, "E7_GROUP %r matches no group" % only
    return (out, 0) if return_blocked else out


# ---------------------------------------------------------------------------------------------- task C (2026-10-05)
# z_N = dt (J - L), z_L = dt L at the saved state of each case (the states of the earlier measured spectra):
#   Taylor-Green TGVr (E4 L4 output), shocked blast B2 (E2, t = 0.5), weak heater Q1a (E4 L7 = E3 heater Q1, t ~ 0.6),
#   strong heater H1 (E2: the heater-lane output with the largest lambda_diff/lambda_ac after the transient), 64^3, 128^3.
Z_STATES = (("TGVr", 64), ("TGVr", 128), ("B2", 64), ("B2", 128), ("Q1a", 64), ("Q1a", 128), ("H1", 64), ("H1", 128))
Z_DESC = {"TGVr": "Taylor-Green vortex", "B2": "shocked blast (t = 0.5)", "Q1a": "weak heater (t ~ 0.6)",
          "H1": "strong heater (stiffest heater output)"}
Z_MULTS = (20, 30)
Z_ARNOLDI = 60                                # Krylov steps per operator; top 30 Ritz values by modulus reported


def zgroups(smoke=False):
    sts = (("H1", 64),) if smoke else Z_STATES
    out = []
    for st, g in sts:
        e = {"entry_id": "E7Z|%s" % sg(st, g), "kind": "ZSPEC", "state": None, "zstate": st, "grid": g,
             "desc": Z_DESC[st], "arnoldi_steps": 20 if smoke else Z_ARNOLDI, "mults": list(Z_MULTS)}
        out.append(("E7Z|%s" % sg(st, g), {"kind": "MULTI", "needs": []}, [e]))
    return out
