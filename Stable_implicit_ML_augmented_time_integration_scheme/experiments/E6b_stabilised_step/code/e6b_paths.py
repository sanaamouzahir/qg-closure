"""E6b paths, cases, configurations and the plan.  Pure python (no jax): safe on the ORCD login node.

E6b = E6 with (1) the SBDF2 heat-implicit predictor and (2) the constant top-rung weight (7/1440)/E (E6b spec 2,
decisions J1-J8).  Layout as E6: experiments/E6b_stabilised_step/{spec,code,results -> POOL /orcd/pool/005/sanaamz/E6b/
results, logs, report}.  Code: copies of E6's e6_core/e6_state/e6_m7/e6_weights (sha in PROVENANCE.txt) plus the e6b_*
modules; E6's deployed code is never touched (J2/J3: E6 untouched).

Plan (spec 1, J2-J4):
  GATE_CPU  W0b (report), W3b (a)(c) scalar + (b) measured spectra   -- pure numpy, run by the CPU keeper itself
  GATE_GPU  SPEC (missing spectra, J4), W1b, W2b (report), P0         -- preemptable L40S job (J2)
  gate verdict = W3b, W1b and every P0 entry explicitly 'pass' (L026)
  production (only after a PASS and after E6's plan is exhausted, J3):
  S1 -> SMK(128^3) -> T1 -> A1 -> T2 -> T3 (+T3X) -> P1 -> T4 -> T5 -> T6
"""
import importlib.util
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
E6B = os.path.dirname(HERE)
EXPERIMENTS = os.path.dirname(E6B)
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
POOL = "/orcd/pool/005/sanaamz/E6b"

RESULTS_SUB = os.environ.get("E6B_RESULTS_SUB", "")
RESULTS_DIR = os.path.join(E6B, "results", RESULTS_SUB) if RESULTS_SUB else os.path.join(E6B, "results")
ENTRIES_DIR = os.path.join(RESULTS_DIR, "entries")
HIST_DIR = os.path.join(RESULTS_DIR, "histories")
ATTEMPTS_DIR = os.path.join(RESULTS_DIR, "attempts")
CLAIMS_DIR = os.path.join(RESULTS_DIR, "claims")
FIG_DIR = os.path.join(RESULTS_DIR, "figs")
STATUS_FILE = os.path.join(RESULTS_DIR, "STATUS.md")
LOGS_DIR = os.path.join(E6B, "logs")
PROGRESS_LOG = os.path.join(LOGS_DIR, "progress.log" if not RESULTS_SUB else "progress_%s.log" % RESULTS_SUB)
REPORT_DIR = os.path.join(E6B, "report")

CASES = ("TGV", "heater", "blast")
CASE_STATE = {"TGV": "TGVr", "heater": "Q1a", "blast": "B2"}
CASE_DESC = {"TGV": "Taylor-Green vortex (TGV_k2; E4 L4 output TGVr)",
             "heater": "heater (E3 heater Q1, t ~ 0.6; E4 L7 state Q1a)",
             "blast": "blast wave (E2 B2, baseline blast, t = 0.5)"}
STATE_SOURCE = {"B2": "e2", "Q1a": "e4L7", "TGVr": "e4L4"}
GRIDS = (64, 128)
MULTS = (10, 20, 30)
NSTEPS = 10
W1_CASE = "heater"
W2_CASES = ("TGV", "heater")
W2_MULTS = (1, 2, 4, 8)

BASE = {"L": "exact", "prec": "both", "tau_in": 1e-2, "tau_cg": 1e-3, "eta": 0.1, "inner_cap": 100, "restart": 10,
        "outer_cap": 10, "stop": "rule", "eps_slope": 1e-7, "pred": "sbdf2", "w4": "const", "tau_P": 1e-6}
T4_VARIANTS = ("none", "heat", "flow")
T5_VARIANTS = ({"tau_cg": 1e-1}, {"tau_cg": 1e-2}, {"tau_cg": 1e-6}, {"tau_in": 1e-1}, {"tau_in": 1e-4}, {"eta": 0.01})
A1_VARIANTS = ({"pred": "sbdf2", "w4": "poly"}, {"pred": "ab2", "w4": "const"})
P1_VARIANTS = ({"tau_P": 1e-3}, {"tau_P": 1e-10})          # 1e-6 = T1 baseline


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


# ---------------------------------------------------------------------------------------------- spectra (J4)
def eig_files(state, grid, m):
    src = STATE_SOURCE[state]
    if src == "e2":
        base, pre = E2_ENTRIES, ""
    else:
        base = os.path.join(E4_ROOT, "results", "L7" if src == "e4L7" else "L4", "entries")
        pre = "L7__" if src == "e4L7" else "L4__"
    return (os.path.join(base, "%sM4__%s__%d__G__on__zL__%d.json" % (pre, state, grid, m)),
            os.path.join(base, "%sM4__%s__%d__E__on__zN_stable_tangent__%d.json" % (pre, state, grid, m)))


def spectra_missing():
    out = []
    for c in CASES:
        s = CASE_STATE[c]
        for g in GRIDS:
            if not all(os.path.exists(p) for m in (10, 20) for p in eig_files(s, g, m)):
                out.append((c, s, g))
    return out


# ---------------------------------------------------------------------------------------------- gate (spec 3)
def gate_gpu_entries():
    st = CASE_STATE
    E = [{"entry_id": "SPEC|%s" % sg(s, g), "kind": "SPEC", "case": c, "state": s, "grid": g}
         for c, s, g in spectra_missing()]
    E.append({"entry_id": "W1b|%s" % sg(st[W1_CASE], 64), "kind": "W1", "case": W1_CASE, "state": st[W1_CASE],
              "grid": 64, "L": "exact"})
    for c in CASES:
        for g in GRIDS:
            E.append({"entry_id": "P0|%s" % sg(st[c], g), "kind": "P0", "case": c, "state": st[c], "grid": g})
    for c in W2_CASES:
        E.append({"entry_id": "W2b|%s" % sg(st[c], 64), "kind": "W2", "case": c, "state": st[c], "grid": 64})
    return E


def gate_cpu_entries():
    return [{"entry_id": "W0b", "kind": "W0b"}, {"entry_id": "W3b", "kind": "W3b"}]


def gate_ids():
    return ["W3b", "W1b|%s" % sg(CASE_STATE[W1_CASE], 64)] + \
        ["P0|%s" % sg(CASE_STATE[c], g) for c in CASES for g in GRIDS]


def gate_verdict():
    """'pass' only if every gate entry is recorded and explicitly 'pass'; 'fail' if all recorded and any is not."""
    sts = [status_of(e) for e in gate_ids()]
    if any(s is None for s in sts):
        return None
    return "pass" if all(s == "pass" for s in sts) else "fail"


def gate_failures():
    return {e: status_of(e) for e in gate_ids() if status_of(e) not in (None, "pass")}


# ---------------------------------------------------------------------------------------------- E6 exhausted (J3)
def _e6_paths():
    spec = importlib.util.spec_from_file_location("e6_paths_of_E6", os.path.join(E6_CODE, "e6_paths.py"))
    m = importlib.util.module_from_spec(spec)
    old = os.environ.pop("E6_RESULTS_SUB", None)
    try:
        spec.loader.exec_module(m)
    finally:
        if old is not None:
            os.environ["E6_RESULTS_SUB"] = old
    return m


def e6_remaining():
    """E6's planned groups with unrecorded entries + E6 groups waiting on a check (the E6 driver's --remaining
    definition minus its attempts filter, which only makes the count larger or equal).  Exceptions -> large."""
    try:
        m = _e6_paths()
        pl, blocked = m.plan(return_blocked=True)
        n = sum(1 for _, _, ents in pl if any(not os.path.exists(m.entry_path(e["entry_id"])) for e in ents))
        att = os.path.join(m.ATTEMPTS_DIR)
        exhausted = 0
        for g, _, ents in pl:                       # groups that used up their attempts count as done (E6 driver)
            p = os.path.join(att, m.safe_name(g) + ".json")
            try:
                if json.load(open(p)).get("n", 0) >= 2 and any(not os.path.exists(m.entry_path(e["entry_id"]))
                                                             for e in ents):
                    exhausted += 1
            except Exception:
                pass
        return n - exhausted + blocked
    except Exception:
        return 10 ** 6


def e6_done():
    return e6_remaining() == 0


# ---------------------------------------------------------------------------------------------- production
def march_entry(stage, case, grid, m, c, nsteps=NSTEPS, role=None, kind="MARCH"):
    st = CASE_STATE[case]
    eid = "%s|%s|x%d|%s|n%d" % (stage, sg(st, grid), m, cfg_name(c), nsteps)
    return {"entry_id": eid, "kind": kind, "stage": stage, "case": case, "state": st, "grid": grid, "h_mult": m,
            "nsteps": nsteps, "cfg": c, "role": role or stage}


def production_groups():
    G = []
    S = CASE_STATE

    def grp(gid, ents, state=None, grid=None, kind=None, needs=()):
        G.append((gid, {"state": state, "grid": grid, "kind": kind or "STATE", "needs": list(needs)}, ents))
    smk = lambda c: ["SMK|%s" % sg(S[c], 128)]
    for c in CASES:                                                           # S1
        grp("S1|%s|x20" % sg(S[c], 64), [march_entry("S1", c, 64, 20, cfg(), nsteps=50)], S[c], 64)
    grp("S1|%s|x30" % sg(S["heater"], 64), [march_entry("S1", "heater", 64, 30, cfg(), nsteps=50)], S["heater"], 64)
    grp("SMK", [{"entry_id": "SMK|%s" % sg(S[c], 128), "kind": "SMK", "case": c, "state": S[c], "grid": 128,
                 "h_mult": 20, "cfg": cfg()} for c in CASES], kind="MULTI")
    for g in GRIDS:                                                           # T1
        for c in CASES:
            for m in MULTS:
                grp("T1|%s|x%d" % (sg(S[c], g), m), [march_entry("T1", c, g, m, cfg())], S[c], g,
                    needs=smk(c) if g == 128 else [])
    for c in CASES:                                                           # A1
        for m in (10, 20):
            grp("A1|%s|x%d" % (sg(S[c], 64), m), [march_entry("A1", c, 64, m, cfg(**v)) for v in A1_VARIANTS],
                S[c], 64)
    for g in GRIDS:                                                           # T2
        for c in CASES:
            ents = [{"entry_id": "T2|%s|x%d" % (sg(S[c], g), m), "kind": "T2", "case": c, "state": S[c], "grid": g,
                     "h_mult": m, "cfg": cfg()} for m in MULTS]
            grp("T2|%s" % sg(S[c], g), ents, S[c], g, needs=smk(c) if g == 128 else [])
    for g in GRIDS:                                                           # T3 (+ T3X extras per case/grid)
        for c in CASES:
            grp("T3X|%s" % sg(S[c], g), [{"entry_id": "T3X|%s" % sg(S[c], g), "kind": "T3X", "case": c,
                                          "state": S[c], "grid": g, "cfg": cfg()}], S[c], g,
                needs=smk(c) if g == 128 else [])
            for m in MULTS:
                grp("T3|%s|x%d" % (sg(S[c], g), m), [march_entry("T3", c, g, m, cfg(), kind="T3")], S[c], g,
                    needs=smk(c) if g == 128 else [])
    for c in CASES:                                                           # P1
        grp("P1|%s|x20" % sg(S[c], 64), [march_entry("P1", c, 64, 20, cfg(**v)) for v in P1_VARIANTS], S[c], 64)
    for c in CASES:                                                           # T4
        for m in MULTS:
            grp("T4|%s|x%d" % (sg(S[c], 64), m),
                [march_entry("T4", c, 64, m, cfg(prec=v, inner_cap=300)) for v in T4_VARIANTS], S[c], 64)
    for c in CASES:                                                           # T5
        grp("T5|%s|x20" % sg(S[c], 64), [march_entry("T5", c, 64, 20, cfg(**v)) for v in T5_VARIANTS], S[c], 64)
    grp("T6W", [{"entry_id": "T6W1|%s" % sg(S[W1_CASE], 64), "kind": "W1", "case": W1_CASE, "state": S[W1_CASE],
                 "grid": 64, "L": "frozen"}], kind="MULTI")
    for c in CASES:                                                           # T6 (W0b is L-independent)
        grp("T6|%s|x20" % sg(S[c], 64), [march_entry("T6", c, 64, 20, cfg(L="frozen"))], S[c], 64,
            needs=["T6W1|%s" % sg(S[W1_CASE], 64)])
    return G


J9 = True                                   # user ruling 2026-10-05 (COORDINATOR_DECISIONS J9): override subset
PAUSE_J10 = os.path.join(RESULTS_DIR, "PAUSE_J10")       # J10: while it exists, no J9 group is planned


def paused_j10():
    """J10: unrun J9 groups (no entry recorded) per tier and configuration -> {'tier1': {cfg: n_groups}, ...}."""
    smoke, t1, t2 = j9_groups()
    out = {}
    for nm, G in (("smoke", smoke), ("tier1", t1), ("tier2", t2)):
        c = {}
        for gid, _, ents in G:
            if any(os.path.exists(entry_path(e["entry_id"])) for e in ents):
                continue
            k = (ents[0].get("j9_config") or "smoke") + ("-heat" if ents[0].get("cfg", {}).get("prec") == "heat" else "")
            c[k] = c.get(k, 0) + 1
        out[nm] = c
    return out


def j9_groups():
    """J9 subset (COORDINATOR_DECISIONS J9 + additions 1-3).  Returns (smoke, tier1, tier2) group lists.
    Configs: (a) new step, L exact; (b) new step, L := L_kappa; (c) E6 baseline + ONLY the SBDF2 predictor, L exact;
    (d) = (c) with L := L_kappa (E6 T6 cells); (e) E6 baseline exactly (AB2), L exact; (f) = (e) with L := L_kappa
    (E6 T6 cells).  Rules: 'eest' (cfg stop = rule) and 'rel1e-2' (S2).  TIER 1 = (c),(d),(a),(b) x 'eest';
    TIER 2 = (c),(d),(a),(b),(e),(f) x 'rel1e-2'.  Within a tier: R1 20x + R2, then the other R1 cells, then R3."""
    S = CASE_STATE
    CF0 = {"a": cfg(), "b": cfg(L="frozen"), "c": cfg(w4="poly"), "d": cfg(w4="poly", L="frozen"),
           "e": cfg(w4="poly", pred="ab2"), "f": cfg(w4="poly", pred="ab2", L="frozen")}
    RULES = {"eest": "rule", "rel1e-2": "rel1e-2", "rel2e-2": "rel2e-2"}
    FULL = ("a", "b", "c", "e")                        # configs on all R1/R2/R3 cells; d, f only on the E6 T6 cells

    def CF(cn, rl):
        return dict(CF0[cn], stop=RULES[rl])

    def gsfx(rl):
        return "" if rl == "eest" else "|" + rl
    smk = lambda c: ["J9SMK|%s" % sg(S[c], 128)]

    def me(stage, c, g, m, cn, rl, n):
        e = march_entry(stage, c, g, m, CF(cn, rl), nsteps=n)
        e["entry_id"] = "J9%s|%s" % (cn, e["entry_id"])
        e["j9_config"], e["stop_rule"] = cn, rl
        if c == "blast" and g == 64:
            e["flag"] = "expected to fail on positivity"
        return e

    def tier(cns, rl):
        G = []

        def grp(gid, ents, state, grid):
            par = {"state": state, "grid": grid, "kind": "STATE", "needs": smk(ents[0]["case"]) if grid == 128 else []}
            G.append((gid, par, ents))
            tw = []                                             # J9-5: heat-only twin, right after its counterpart
            for e in ents:
                t = dict(e, cfg=dict(e["cfg"], prec="heat"), prec_label="heat")
                t["entry_id"] = e["entry_id"].replace("|" + cfg_name(e["cfg"]) + "|", "|" + cfg_name(t["cfg"]) + "|")                     if ("|" + cfg_name(e["cfg"]) + "|") in e["entry_id"] else e["entry_id"] + "|prec-heat"
                tw.append(t)
            G.append((gid + "|heat", dict(par), tw))

        def r1(mults):
            for g in GRIDS:
                for m in mults:
                    for c in CASES:
                        for cn in cns:
                            if cn in FULL:
                                grp("J9%s|R1|%s|x%d%s" % (cn, sg(S[c], g), m, gsfx(rl)),
                                    [me("R1", c, g, m, cn, rl, NSTEPS)], S[c], g)
                            elif g == 64 and m == 20:
                                grp("J9%s|T6cell|%s|x20%s" % (cn, sg(S[c], 64), gsfx(rl)),
                                    [me("R1", c, 64, 20, cn, rl, NSTEPS)], S[c], 64)
        r1((20,))
        for cn in cns:                                                # R2
            if cn not in FULL:
                continue
            for c in CASES:
                grp("J9%s|R2|%s|x20%s" % (cn, sg(S[c], 64), gsfx(rl)), [me("R2", c, 64, 20, cn, rl, 50)], S[c], 64)
            grp("J9%s|R2|%s|x30%s" % (cn, sg(S["heater"], 64), gsfx(rl)), [me("R2", "heater", 64, 30, cn, rl, 50)],
                S["heater"], 64)
        r1((10, 30))
        for g in GRIDS:                                               # R3
            for c in CASES:
                for cn in cns:
                    ms = MULTS if cn in FULL else ((20,) if g == 64 else ())
                    if not ms:
                        continue
                    ents = [{"entry_id": "J9%s|R3|%s|x%d%s" % (cn, sg(S[c], g), m, gsfx(rl)), "kind": "T2",
                             "case": c, "state": S[c], "grid": g, "h_mult": m, "cfg": CF(cn, rl), "j9_config": cn,
                             "stop_rule": rl} for m in ms]
                    grp("J9%s|R3|%s%s" % (cn, sg(S[c], g), gsfx(rl)), ents, S[c], g)
        return G
    smoke = [("J9SMK", {"kind": "MULTI", "needs": []},
              [{"entry_id": "J9SMK|%s" % sg(S[c], 128), "kind": "SMK", "case": c, "state": S[c], "grid": 128,
                "h_mult": 20, "cfg": CF("c", "eest")} for c in CASES])]
    return smoke, tier(("c", "d", "a", "b"), "eest"), tier(("c", "d", "a", "b", "e", "f"), "rel2e-2")      # J9-4


def _all_recorded(groups):
    return all(os.path.exists(entry_path(e["entry_id"])) for _, _, ents in groups for e in ents)


def _resolve(groups, out):
    blocked = 0
    for gid, params, ents in groups:
        needs = params.get("needs") or []
        sts = {n: status_of(n) for n in needs}
        if any(s is None for s in sts.values()):
            blocked += 1
            continue
        bad = [n for n, s in sts.items() if s not in ("ok", "pass")]
        if bad:
            params = dict(params, kind="NOTRUN", reason="not_run:blocked_by_check:%s" % ",".join(bad))
        out.append((gid, params, ents))
    return blocked


def plan(return_blocked=False, gate_only=False, cpu_only=False, gpu=True):
    """cpu_only: the CPU gate group (W3b waits for SPEC entries: blocked until they are recorded).
    Otherwise: GATE_GPU, then production only after an explicit gate PASS and after E6's plan is exhausted (J3)."""
    out, blocked = [], 0
    spec_ids = ["SPEC|%s" % sg(s, g) for _, s, g in spectra_missing()]
    if cpu_only:
        if any(status_of(e) is None for e in spec_ids):
            out.append(("GATE_CPU0", {"kind": "CPU", "needs": []}, [gate_cpu_entries()[0]]))
            blocked += 1
        else:
            out.append(("GATE_CPU", {"kind": "CPU", "needs": []}, gate_cpu_entries()))
        return (out, blocked) if return_blocked else out
    out.append(("GATE_GPU", {"kind": "MULTI", "needs": []}, gate_gpu_entries()))
    if gate_only:
        return (out, blocked) if return_blocked else out
    v = gate_verdict()
    if v is None:
        blocked += 1
    if J9 and v is not None and e6_done() and not os.path.exists(PAUSE_J10):   # J10: pause file -> no J9 work
        smoke, t1, t2 = j9_groups()
        blocked += _resolve(smoke + t1, out)
        if _all_recorded(t1):                                  # tier 2 only after tier 1 is exhausted (J9 add. 3)
            blocked += _resolve(t2, out)
        else:
            blocked += len(t2)
    if v != "pass":
        return (out, blocked) if return_blocked else out
    if not e6_done():
        blocked += 1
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


def load_entry_e6(eid):
    """An E6 entry (READ-ONLY), for side-by-side numbers (E6 W2 orders, E6 T2 old-step cost)."""
    try:
        return json.load(open(os.path.join(E6_ENTRIES, safe_name(eid) + ".json")))
    except Exception:
        return None
