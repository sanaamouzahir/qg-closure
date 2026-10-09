"""E11 Track D: paths, cell plan and pre-registered numbers.  Pure python (no jax): safe on the ORCD login node.

Track D (spec/SPEC.md): how big a dt the new scheme (E8 production configuration, S0 stop, FD slope) can take on the
heat-dominated cases.  Run order D1 (weak heater 128^3), D3 (hot conduction bump 64^3), D2 (strong heater 128^3).

Simulated-time cap (spec): D1 each run's simulated time <= 1.5 x the 200-step 20x march = 1.5 * 200 * 20 h_RK3 =
6000 h_RK3 (simulated time of a run = nsteps * M * h_RK3, counted from u_n).  D2 "cap the simulated time the same way":
read as the same rule in the strong heater's own h_RK3 (6000 h_RK3(H1)).  D3: no cap in the spec -> 30 steps.

Pre-registered z (computed BEFORE submission from stored ORCD entries, recorded in every entry; the worker also
recomputes them by Arnoldi at the stored state):
  weak heater 128^3   : z_L per 1x = -21.82723383954935/20 (E7Z__Q1a_128 L_fd Arnoldi-60, min Re z at 20x);
                        |z_N| per 1x = 0.005782586503151723 (E8G__arn__Q1a_128 FD Arnoldi-40, h_RK3 (J - L));
  strong heater 128^3 : z_L per 1x = -21.980681701052564/20 (E7Z__H1_128); |z_N| per 1x = 0.0009275936928309697 (E8G);
  hot bump 64^3       : z_L per 1x = -70163277.14784583 * 3.2304790146553213e-08 (E8b P4|build Arnoldi-40 of J_G);
                        |z_N| per 1x = 256.66927342773187 * 3.2304790146553213e-08 (E8b P4|build, FD J - J_G).
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
E11 = os.path.dirname(CODE)
EXPS = os.path.dirname(E11)
E8_CODE = os.path.join(EXPS, "E8_implicit_slope_first_march", "code")
E8B_CODE = os.path.join(EXPS, "E8b_order_diagnosis", "code")
E10_CODE = os.path.join(EXPS, "E10_step_reuse", "code")          # D-6c: e10_prec.install("l6c"), read-only
E8B_HOTCOND = os.path.join(EXPS, "E8b_order_diagnosis", "results", "states", "HOTCOND_64")   # read-only cross-check
SMOKE = os.environ.get("D_SMOKE", "") == "1"             # smoke: 2-step cells + the build, under results/trackD/smoke
DSET = os.environ.get("D_SET", "")                      # "" = Track D (done); "6c" = follow-up D-6c (results/trackD/d6c)
_BASE = os.path.join(E11, "results", "trackD", "d6c") if DSET == "6c" else os.path.join(E11, "results", "trackD")
RES = os.path.join(_BASE, "smoke") if SMOKE else _BASE
ENT = os.path.join(RES, "entries")
STEPS = os.path.join(RES, "steps")
STATES = os.path.join(RES, "states")
ATT = os.path.join(RES, "attempts")
LOGS = os.path.join(E11, "logs", "trackD")
STOP = os.path.join(E11, "results", "trackD", "STOP")
TABLES = os.path.join(RES, "trackD_tables.md")

H_RK3 = {"Q1a": 2.3096753100284842e-05, "H1": 2.802058165838502e-06, "HOTCOND": 3.2304790146553213e-08}
ZL_1X = {"Q1a": -21.82723383954935 / 20.0, "H1": -21.980681701052564 / 20.0,
         "HOTCOND": -70163277.14784583 * 3.2304790146553213e-08}
ZN_1X = {"Q1a": 0.005782586503151723, "H1": 0.0009275936928309697,
         "HOTCOND": 256.66927342773187 * 3.2304790146553213e-08}
CAP_H = {"D1": 1.5 * 200 * 20, "D2": 1.5 * 200 * 20, "D3": None}      # simulated-time cap in units of h_RK3
CASES = (("D1", "Q1a", 128, (60, 100, 200, 400), "weak heater 128^3"),
         ("D3", "HOTCOND", 64, (200, 500, 1000, 3000), "hot conduction bump 64^3"),
         ("D2", "H1", 128, (200, 500, 1000, 2000), "strong heater 128^3"))
NSTEPS_MAX = 30
# Follow-up D-6c (coordinator 2026-10-07): plain new scheme, production settings except the heat preconditioner =
# E10's "l6c" (Lever 6 arm 6c: production L_kappa factor + one exact-L Richardson correction per factor), S0.
# Weak heater: M = 60 (10-step production-vs-6c control), 100, 200, 400 (30 steps or fewer under the 6000 h_RK3 cap);
# strong heater: M = 200, 500, 1000, 20 steps each, NO time cap.  Smoke: weak heater M = 60, 2 steps.
if DSET == "6c":
    CASES = (("D1", "Q1a", 128, (60, 100, 200, 400), "weak heater 128^3, preconditioner l6c"),
             ("D2", "H1", 128, (200, 500, 1000), "strong heater 128^3, preconditioner l6c"))
    CAP_H = {"D1": 1.5 * 200 * 20, "D2": None}
    FIXED_N = {("D1", 60): 10, ("D2", 200): 20, ("D2", 500): 20, ("D2", 1000): 20}
else:
    FIXED_N = {}
PREC = "l6c" if DSET == "6c" else "production"
NEW_CFG = {"scheme": "new", "arm": "S0", "pred": "exactL_pc", "tau_P": 1e-3, "tau_cg_pred": 1e-3, "tau_in": 1e-3,
           "inner_cap": 100, "outer_cap": 10, "restart": 10, "tau_cg": 1e-3}      # = e8_paths.NEW (checked at run time)


def nsteps_for(track, M):
    if (track, M) in FIXED_N:
        return FIXED_N[(track, M)]
    cap = CAP_H[track]
    return NSTEPS_MAX if cap is None else int(min(NSTEPS_MAX, math.floor(cap / M + 1e-9)))


SMOKE_CELLS = {("D1", 60): 2} if DSET == "6c" else {("D1", 60): 2, ("D3", 200): 2}


def cells():
    out = []
    for track, st, g, Ms, label in CASES:
        for M in Ms:
            n = nsteps_for(track, M)
            if SMOKE:
                if (track, M) not in SMOKE_CELLS:
                    continue
                n = SMOKE_CELLS[(track, M)]
            h = H_RK3[st]
            eid = "D|%s|%s_%d|M%d|n%d" % (track, st, g, M, n) + ("|pc-l6c" if DSET == "6c" else "")
            out.append({"entry_id": eid, "track": track, "state": st, "prec": PREC,
                        "grid": g, "M": float(M), "nsteps": n, "label": label, "cfg": dict(NEW_CFG),
                        "pre": {"h_rk3": h, "dt": M * h, "sim_time": n * M * h, "sim_time_over_hrk3": n * M,
                                "cap_over_hrk3": CAP_H[track], "z_L": M * ZL_1X[st], "abs_z_N_max": M * ZN_1X[st],
                                "rk3_ref_steps": (n + 3) * M}})
    return out


def plan():
    """Groups in run order; one python process per group."""
    g = []
    if SMOKE:
        pre = [] if DSET == "6c" else [("D3build", ["D|D3|build"])]
        return pre + [(c["entry_id"], [c["entry_id"]]) for c in cells()]
    for track in (("D1", "D2") if DSET == "6c" else ("D1", "D3", "D2")):
        if track == "D3":
            g.append(("D3build", ["D|D3|build"]))
        for c in cells():
            if c["track"] == track:
                g.append((c["entry_id"], [c["entry_id"]]))
    return g


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def load(eid):
    try:
        return json.load(open(epath(eid)))
    except Exception:
        return None


def smoke_pass():
    """Smoke passes when every smoke entry is recorded, the build is ok, and each 2-step cell has status ok or
    not_converged with both steps finite (a code-path test, not a verdict)."""
    rep, ok = {}, True
    for gid, ents in plan():
        for eid in ents:
            d = load(eid)
            st = (d or {}).get("row", {}).get("status")
            good = st == "ok" if eid.endswith("build") else (
                st in ("ok", "not_converged") and (d or {}).get("row", {}).get("n_steps_done") == 2)
            rep[eid] = st
            ok = ok and bool(good)
    return ok, rep


def remaining():
    return sum(0 if done(e) else 1 for _, ents in plan() for e in ents)


if __name__ == "__main__":
    import sys
    if "--smoke-pass" in sys.argv:
        ok, rep = smoke_pass()
        print(json.dumps({"pass": ok, "entries": rep}))
        sys.exit(0 if ok else 1)
    if "--remaining" in sys.argv:
        print(remaining())
    elif "--groups" in sys.argv:
        print(" ".join(gid.replace("|", "__") for gid, _ in plan()))
    else:
        for c in cells():
            p = c["pre"]
            print("%-28s steps %2d  T = %.4e (%5d h)  z_L = %9.2f  |z_N| = %.3e  RK3 ref steps %d" % (
                c["entry_id"], c["nsteps"], p["sim_time"], p["sim_time_over_hrk3"], p["z_L"], p["abs_z_N_max"],
                p["rk3_ref_steps"]))
