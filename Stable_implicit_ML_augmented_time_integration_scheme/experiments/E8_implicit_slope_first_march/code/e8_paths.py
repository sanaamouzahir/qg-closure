"""E8 paths, registry and plan.  Pure python (no jax): safe on the ORCD login node.

E8 = stability confirmation of the implicit-slope scheme on the real code (spec/E8_stability_confirmation_instructions.md,
authoritative; spec/USER_RULING_2026-10-05_2105.md; spec/SPEC.md where the instructions are silent).

Stages (env E8_STAGE): 'smoke' (64^3, 2 steps), 'gate' (instructions Section 1 + synthetic states), 'march' (Sections
2-4).  The smoke job submits the gate chain only if the smoke passes; the gate chain submits the march chains once every
gate entry is recorded (e8_chain.slurm).  Inputs read at RUN TIME on ORCD (never embedded): the states' case.json /
numerical_setup.json / state.json (E2, E4 states folders), the E7 task-C spectra entries (E7 results/entries/E7Z__*.json),
the E7 reference runs (E7B50 50-step baseline, E7X 10-step exact-L run).
"""
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
E8 = os.path.dirname(HERE)
EXPERIMENTS = os.path.dirname(E8)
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
E6_ENTRIES = os.path.join(E6_ROOT, "results", "entries")
E6B_ROOT = os.path.join(EXPERIMENTS, "E6b_stabilised_step")
E6B_ENTRIES = os.path.join(E6B_ROOT, "results", "entries")
E7_ROOT = os.path.join(EXPERIMENTS, "E7_step2_blowup_diagnosis")
E7_ENTRIES = os.path.join(E7_ROOT, "results", "entries")          # READ-ONLY (another agent's study)
E7_STEPS = os.path.join(E7_ROOT, "results", "steps")
POOL = "/orcd/pool/005/sanaamz/E8"

RESULTS_SUB = os.environ.get("E8_RESULTS_SUB", "")
RESULTS_DIR = os.path.join(E8, "results", RESULTS_SUB) if RESULTS_SUB else os.path.join(E8, "results")
ENTRIES_DIR = os.path.join(RESULTS_DIR, "entries")
HIST_DIR = os.path.join(RESULTS_DIR, "histories")
STEPS_DIR = os.path.join(RESULTS_DIR, "steps")
ATTEMPTS_DIR = os.path.join(RESULTS_DIR, "attempts")
CLAIMS_DIR = os.path.join(RESULTS_DIR, "claims")
E8_STATES = os.path.join(E8, "results", "states")                  # synthetic states (shared by every stage)
LOGS_DIR = os.path.join(E8, "logs")
PROGRESS_LOG = os.path.join(LOGS_DIR, "progress.log" if not RESULTS_SUB else "progress_%s.log" % RESULTS_SUB)
REPORT_DIR = os.path.join(E8, "report")
STOP_FILE = os.path.join(E8, "results", "STOP")

CASE_DESC = {"Q1a": "weak heater (E3 heater Q1, t ~ 0.6)", "H1": "strong heater (stiffest heater output, E2)",
             "TGVr": "Taylor-Green vortex", "B2": "shocked blast (t = 0.5)",
             "WAVE": "linear sound wave (synthetic, kappa = 0)", "COND": "conduction bump (synthetic, gas at rest)"}

# ---------------------------------------------------------------------------------------------- configurations
NEW = {"scheme": "new", "arm": "S0", "pred": "exactL_pc", "tau_P": 1e-3, "tau_cg_pred": 1e-3, "tau_in": 1e-3,
       "inner_cap": 100, "outer_cap": 10, "restart": 10, "tau_cg": 1e-3}
COST_ARM = {"S1": {"arm": "S1", "tau_in": 1e-2}, "S2": {"arm": "S2", "tau_in": 1e-2}}    # SPEC.md cost arms
CTL = {"scheme": "control", "L": "exact", "prec": "heat", "tau_in": 1e-3, "tau_cg": 1e-3, "eta": 0.1, "inner_cap": 100,
       "restart": 10, "outer_cap": 10, "stop": "S0", "eps_slope": 1e-7, "pred": "exactL_pc", "w4": "const",
       "tau_P": 1e-3, "tau_cg_pred": 1e-3}


def cfg(base, **kw):
    c = dict(base)
    c.update(kw)
    return c


def mtag(M):
    return ("%g" % M).replace(".", "p")


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_.=-]", "_", s.replace("|", "__"))


def entry_path(eid, entries_dir=None):
    return os.path.join(entries_dir or ENTRIES_DIR, safe_name(eid) + ".json")


def hist_path(eid):
    return os.path.join(HIST_DIR, safe_name(eid) + ".json")


def steps_dir(eid):
    return os.path.join(STEPS_DIR, safe_name(eid))


def load_json(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def load_entry(eid):
    return load_json(entry_path(eid))


def tgv128_verified():
    d = load_json(os.path.join(E5_ENTRIES, "VSTEP__TGVr_128.json"))
    return None if d is None else d.get("row", {}).get("status") == "pass"


def sg(state, grid):
    return "%s_%d" % (state, grid)


# ---------------------------------------------------------------------------------------------- entries
def march(tag, state, grid, M, nsteps, c, section, label, variant=None, ref=None):
    sch = "new-%s" % c["arm"] if c["scheme"] == "new" else "ctl-%s" % c["stop"]
    eid = "E8%s|%s|x%s|%s|n%d" % (tag, sg(state, grid), mtag(M), sch, nsteps)
    return {"entry_id": eid, "kind": "MARCH", "state": state, "grid": grid, "variant": variant, "h_mult": float(M),
            "nsteps": int(nsteps), "cfg": c, "section": section, "label": label, "scheme": c["scheme"],
            "arm": c.get("arm", c.get("stop")), "ref": ref}


E7_B50 = "E7B50|Q1a_128|x20|prec-heat_pred-sbdf2_exact|n50"
E7_X = "E7X|Q1a_128|x20|prec-heat_pred-sbdf2_exact|n10"


def smoke_entries():
    out = []
    for c in (cfg(NEW), cfg(NEW, **COST_ARM["S1"]), cfg(NEW, **COST_ARM["S2"]), cfg(CTL)):
        out.append(march("SMK", "Q1a", 64, 20, 2, c, "smoke", "smoke 64^3, 2 steps"))
    return out


def gate_entries():
    E = []
    E.append({"entry_id": "E8G|weights", "kind": "G_WEIGHTS", "state": None, "section": "1 weights"})
    E.append({"entry_id": "E8G|synth", "kind": "SYNTH", "state": None, "section": "2.5/2.6 states"})
    E.append(dict(march("G3", "Q1a", 128, 20, 3, cfg(NEW), "1 three-step march", "gate: 3-step march"),
                  kind="MARCH"))
    E.append({"entry_id": "E8G|pred|Q1a_128|x20", "kind": "G_PRED", "state": "Q1a", "grid": 128, "h_mult": 20.0,
              "section": "1 predictor out of the answer"})
    for st, g, M in (("Q1a", 128, 20.0), ("TGVr", 128, 1.0)):
        E.append({"entry_id": "E8G|fd|%s" % sg(st, g), "kind": "G_FD", "state": st, "grid": g, "h_mult": M,
                  "section": "1 FD products"})
    for st, g in (("TGVr", 64), ("TGVr", 128), ("B2", 64), ("B2", 128), ("Q1a", 64), ("Q1a", 128), ("H1", 128)):
        E.append({"entry_id": "E8G|arn|%s" % sg(st, g), "kind": "G_ARN", "state": st, "grid": g,
                  "section": "1 acoustic extremes (Ritz residuals)"})
    E.append({"entry_id": "E8G|order|Q1a_128|kappa_over_100", "kind": "G_ORDER", "state": "Q1a", "grid": 128,
              "variant": "kappa/100", "mults": [1, 2, 4, 8], "T_end_hrk3": 64, "section": "1 order"})
    return E


def march_entries():
    E = []
    n = cfg(NEW)
    # 2.1 heaters
    for M in (10, 20, 30, 40):
        E.append(march("H", "Q1a", 128, M, 50, n, "2.1", "weak heater 128^3",
                       ref=({"E7B50": E7_B50, "E7X": E7_X} if M == 20 else None)))
    for M in (10, 20, 30):
        E.append(march("H", "H1", 128, M, 50, n, "2.1", "strong heater 128^3"))
    for M in (20, 30):
        E.append(march("H", "Q1a", 64, M, 50, n, "2.1", "weak heater 64^3"))
    # 2.2 Taylor-Green
    for M in (1, 1.5, 2):
        E.append(march("T", "TGVr", 64, M, 50, n, "2.2", "Taylor-Green 64^3"))
    E.append(march("T", "TGVr", 64, 3, 10, n, "2.2", "Taylor-Green 64^3, at the cap (10 steps)"))
    for M in (1, 2):
        E.append(march("T", "TGVr", 128, M, 20, n, "2.2", "Taylor-Green 128^3"))
    # 2.3 blast
    for M in (0.5, 1):
        E.append(march("B", "B2", 64, M, 50, n, "2.3", "shocked blast 64^3"))
    E.append(march("B", "B2", 128, 1, 10, n, "2.3", "shocked blast 128^3"))
    # 2.4 controls (today's scheme)
    for st, g, M in (("Q1a", 128, 20), ("Q1a", 128, 30), ("TGVr", 64, 1), ("TGVr", 64, 2)):
        E.append(march("C", st, g, M, 50, cfg(CTL), "2.4", "control (today's scheme)",
                       ref=({"E7B50": E7_B50, "E7X": E7_X} if (st, M) == ("Q1a", 20) else None)))
    # 2.5 wave, 2.6 conduction
    for M, ns in ((1, 50), (2, 50), (3, 50), (5, 10), (10, 10)):
        E.append(dict(march("W", "WAVE", 64, M, ns, n, "2.5", "linear sound wave 64^3"), wave=True))
    for M in (20, 30, 50, 100):
        E.append(march("K", "COND", 64, M, 50, n, "2.6", "conduction bump 64^3"))
    # long march (after the 50-step one)
    E.append(march("L", "Q1a", 128, 20, 200, n, "2.1", "weak heater 128^3, long march",
                   ref={"E7B50": E7_B50}))
    # SPEC.md cost arms (after S0 on every cell)
    for M in (20, 30):
        for a in ("S1", "S2"):
            E.append(march("S", "Q1a", 128, M, 50, cfg(NEW, **COST_ARM[a]), "cost arm", "weak heater 128^3, cost arm",
                           ref=({"E7B50": E7_B50} if M == 20 else None)))
    E.append(march("S", "H1", 128, 20, 50, cfg(NEW, **COST_ARM["S1"]), "cost arm", "strong heater 128^3, cost arm"))
    # Section 4 split baseline
    E.append({"entry_id": "E8SPLIT|Q1a_128|T=51x20", "kind": "SPLIT", "state": "Q1a", "grid": 128, "h_mult": 20.0,
              "n_march_steps": 50, "cfl": 0.9, "tau_cg": 1e-6, "section": "4 split baseline"})
    return E


def fair_entries():
    """Fair-comparison control (user approval 2026-10-06): today's scheme exactly as Section 2.4 (slope and top rung at
    u^P, constant top-rung weight 7/1440, exact-L predictor, heat-only M, S0 stop) EXCEPT tau_P = 1e-6 (the E7 setting);
    the four shared cells, same steps / start states / RK3 reference.  Run with E8_RESULTS_SUB=fair_control."""
    E = []
    for st, g, M in (("Q1a", 128, 20), ("Q1a", 128, 30), ("TGVr", 64, 1), ("TGVr", 64, 2)):
        E.append(march("F", st, g, M, 50, cfg(CTL, tau_P=1e-6), "fair control",
                       "control (today's scheme), tau_P = 1e-6",
                       ref=({"E7B50": E7_B50} if (st, M) == ("Q1a", 20) else None)))
    return E


def strong90_entries():
    """Strong heater 128^3 at 90 x h_RK3 (user request 2026-10-06): the E8 production new scheme (option B, no top rung,
    exact-L predictor tau_P 1e-3, A frozen at u_n, heat-only M, FGMRES(10), tau_in 1e-3), 50 steps, same start state as
    the 30x march, three stop rules S0 / S2 / S1 -- all at tau_in = 1e-3 (as requested; the earlier cost arms used
    1e-2).  Run with E8_RESULTS_SUB=strong90."""
    return [march("N", "H1", 128, 90, 50, cfg(NEW, arm=a), "strong90", "strong heater 128^3 at 90x, arm %s" % a)
            for a in ("S0", "S2", "S1")]


def decide_entries():
    """Five deciding runs (user approval 2026-10-06): (N) the E8 production new scheme, S0; (O) the earlier scheme as the
    fair control (today's scheme, constant 7/1440, exact-L predictor tau_P = 1e-6, heat-only M, S0).  Start states as the
    existing marches for each case/grid; same RK3 reference.  Run with E8_RESULTS_SUB=decide."""
    E = []
    # revision 2026-10-06 19:20 (user): 200 steps on Taylor-Green, 50 on the blast, + per-step grid-scale energy E4 of
    # p and rho (scheme and RK3 reference).  The first version (job 25090763) was cancelled before it started; new tag
    # "E" so no entry id of the first version is reused.
    for st, g, M, n in (("TGVr", 128, 20, 200), ("TGVr", 128, 30, 200), ("TGVr", 64, 10, 200), ("B2", 64, 5, 50),
                        ("B2", 128, 10, 50)):
        E.append(dict(march("E", st, g, M, n, cfg(NEW), "decide", "deciding run, new scheme (N)"), e4=True))
        E.append(dict(march("E", st, g, M, n, cfg(CTL, tau_P=1e-6), "decide", "deciding run, earlier scheme (O)"),
                      e4=True))
    return E


def d2_entries():
    """Part D2 (diagnostic): blast chord refresh, new scheme, production settings, arms a/b/c in lockstep.  The 128^3
    M = 10 cell is listed only when results/d2/RUN_128 exists (written by e8_driver --d2-check when arm b or c met the
    1e-6 clause on >= 8 of 10 steps at 64^3)."""
    E = [{"entry_id": "E8D2|B2_64|x5|chord-refresh|n10", "kind": "CHORD", "state": "B2", "grid": 64, "h_mult": 5.0,
          "nsteps": 10, "label": "D2 blast chord refresh (diagnostic)"}]
    if os.path.exists(os.path.join(E8, "results", "d2", "RUN_128")):
        E.append({"entry_id": "E8D2|B2_128|x10|chord-refresh|n10", "kind": "CHORD", "state": "B2", "grid": 128,
                  "h_mult": 10.0, "nsteps": 10, "label": "D2 blast chord refresh (diagnostic)"})
    return E


def decide2_entries():
    """Deciding runs v2 (coordinator 2026-10-07): both schemes, one solver change per case family, everything else
    production (S0 unchanged).  Taylor-Green: heat preconditioner 'l6c' (E10 arm 6c, imported read-only).  Blast: chord
    refresh at every pass.  Order: Taylor-Green 128^3 M = 20 (both schemes) first.  Run with E8_RESULTS_SUB=decide2."""
    E = []
    for st, g, M, n, over in (("TGVr", 128, 20, 200, {"prec_heat": "l6c"}), ("TGVr", 128, 30, 200, {"prec_heat": "l6c"}),
                              ("TGVr", 64, 10, 200, {"prec_heat": "l6c"}), ("B2", 64, 5, 50, {"chord_refresh": "every"}),
                              ("B2", 128, 10, 50, {"chord_refresh": "every"})):
        lab = "6c heat preconditioner" if "prec_heat" in over else "chord refresh every pass"
        E.append(dict(march("V", st, g, M, n, cfg(NEW, **over), "decide2", "decide v2, new scheme (N), " + lab), e4=True))
        E.append(dict(march("V", st, g, M, n, cfg(CTL, tau_P=1e-6, **over), "decide2",
                            "decide v2, earlier scheme (O), " + lab), e4=True))
    return E


def stage():
    return os.environ.get("E8_STAGE", "march")


def entries_for(stg=None):
    stg = stg or stage()
    return {"smoke": smoke_entries, "gate": gate_entries, "march": march_entries, "fair": fair_entries,
            "strong90": strong90_entries, "decide": decide_entries, "d2": d2_entries,
            "decide2": decide2_entries}[stg]()


def group_key(e):
    if e.get("state") is None:
        return e["entry_id"]
    return e["entry_id"]                       # one entry per group: a fresh process per entry (memory, isolation)


def plan(return_blocked=False, gate_only=False):
    out = [(group_key(e), {"kind": e["kind"]}, [e]) for e in entries_for()]
    return (out, 0) if return_blocked else out
