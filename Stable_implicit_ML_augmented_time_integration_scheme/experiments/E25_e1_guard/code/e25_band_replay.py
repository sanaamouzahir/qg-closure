"""Ruling A OFFLINE REPLAY of LOGGED numbers (not a run).  python e25_band_replay.py
Reads the per-pass logs E25 already recorded (results/steps/*/step_*.json, band OFF as run) and states what the floor
tolerance band would have DECIDED on each recorded floor: 'unchanged' (floor <= 1e-3 |G0|), 'band' (one rescue pass at
tau_in / 10), 'fail' (floor > 2e-3 |G0|).  The OUTCOME of a rescue pass cannot be replayed: it is a new inner solve
that was never run; it is reported as 'rescue outcome unknown (needs the GPU run)', together with the reduction the
rescue would have to deliver (floor -> 1e-3 |G0|) and the last logged per-pass contraction for context.
Writes report/E25_band_replay.md and results/band_replay.json.  Pure python, no jax."""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E25 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e25_guard as GD  # noqa: E402

STEPS = os.path.join(E25, "results", "steps")
FOCUS = ["NEW__H1_128__x1000__g", "REP__H1_128__x1000__g__r2", "REP__H1_128__x1000__g__r3",
         "REP__H1_128__x1000__g__r4", "NEW__B2_64__x2__gb"]
NAMES = {"NEW__H1_128__x1000__g": "strong heater 128^3, 1000 h_RK3, ladder cell",
         "REP__H1_128__x1000__g__r2": "strong heater 128^3, 1000 h_RK3, replica 2",
         "REP__H1_128__x1000__g__r3": "strong heater 128^3, 1000 h_RK3, replica 3",
         "REP__H1_128__x1000__g__r4": "strong heater 128^3, 1000 h_RK3, replica 4",
         "NEW__B2_64__x2__gb": "blast 64^3, 2 h_RK3"}


def replay_step(d):
    g0 = d.get("G0")
    gs = d.get("G_norms_true") or []
    fl = d.get("floor_over_G0")
    out = {"j": d.get("j"), "clause_as_run": d.get("stop_fired"), "failed_as_run": d.get("failed"),
           "passes": d.get("passes"), "G0": g0, "G_over_G0_per_pass": [g / g0 for g in gs[1:]] if g0 else None,
           "floor_over_G0": fl, "stall_pass": d.get("stall_pass")}
    if fl is None:
        out["band_decision"] = "no floor registered (band not consulted)"
        out["band_changes_this_step"] = False
        return out
    dec = GD.band_decision(fl)
    out["band_decision"] = dec
    changes = dec == "band" and d.get("stop_fired") == "FAIL_floor_gt_1e-3"
    out["band_changes_this_step"] = changes
    if changes:
        out["rescue_needed_reduction"] = 1e-3 / fl
        g = out["G_over_G0_per_pass"]
        out["last_logged_contraction"] = g[-1] / g[-2] if g and len(g) >= 2 else None
        out["rescue_outcome"] = "unknown: the rescue pass (tau_in/10) was never run; needs the GPU run"
    return out


def main():
    rows = {}
    for sd in sorted(glob.glob(os.path.join(STEPS, "*"))):
        cell = os.path.basename(sd)
        steps = []
        for f in sorted(glob.glob(os.path.join(sd, "step_*.json"))):
            with open(f, encoding="utf-8") as fh:
                steps.append(replay_step(json.load(fh)))
        rows[cell] = steps
    summary = {}
    for cell, steps in rows.items():
        fl = [s for s in steps if s["floor_over_G0"] is not None]
        summary[cell] = {"steps_logged": len(steps), "floors_registered": len(fl),
                         "band_fires": sum(1 for s in steps if s["band_changes_this_step"]),
                         "decisions": sorted({s["band_decision"] for s in fl})}
    out = {"what": "OFFLINE REPLAY OF LOGGED NUMBERS (E25 as run, band OFF), not a run",
           "rule": "floor <= 1e-3 |G0| unchanged; 1e-3 < floor <= 2e-3 one rescue pass at tau_in/10; > 2e-3 fail",
           "focus": {c: rows.get(c) for c in FOCUS}, "summary_all_cells": summary}
    os.makedirs(os.path.join(E25, "results"), exist_ok=True)
    with open(os.path.join(E25, "results", "band_replay.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    L = ["# E25 band replay (Ruling A, 2026-10-09)", "",
         "**OFFLINE REPLAY OF LOGGED NUMBERS — NOT A RUN.** Source: E25 per-pass step records (`results/steps/`), recorded "
         "with the band OFF (as run). The band's *decision* on each recorded floor is exact; the *outcome* of a rescue "
         "pass is unknown (that inner solve at τ_in/10 was never run) and needs the GPU validation "
         "(`spec/BAND_VALIDATION_TODO.md`).", "",
         "Rule: floor ≤ 1e-3‖G0‖ unchanged (accept at ≤ 10·floor); 1e-3 < floor ≤ 2e-3‖G0‖ one rescue pass at τ_in/10, "
         "accept if ‖G‖ ≤ 1e-3‖G0‖ or E1 + guard; floor > 2e-3‖G0‖ fail.", "",
         "## The five cells asked for", "",
         "| cell | step | clause as run | ‖G_k‖/‖G0‖ per pass (as run) | floor/‖G0‖ | band decision | rescue must reduce ‖G‖ by | last logged pass ratio |",
         "|---|---|---|---|---|---|---|---|"]
    for c in FOCUS:
        steps = rows.get(c)
        if steps is None:
            L.append("| %s | — | not on the laptop | | | | | |" % NAMES[c])
            continue
        shown = [s for s in steps if s["floor_over_G0"] is not None or s["failed_as_run"]]
        if not shown:
            L.append("| %s | all %d steps | no floor registered, none failed | | — | band never consulted | | |" % (
                NAMES[c], len(steps)))
            continue
        for s in shown:
            g = ", ".join("%.4g" % x for x in (s["G_over_G0_per_pass"] or []))
            red = s.get("rescue_needed_reduction")
            lc = s.get("last_logged_contraction")
            L.append("| %s | %s | %s | %s | %.4g | %s | %s | %s |" % (
                NAMES[c], s["j"], s["clause_as_run"], g, s["floor_over_G0"],
                s["band_decision"] + (" → rescue (outcome unknown)" if s["band_changes_this_step"] else ""),
                "×%.4f" % red if red else "—", "%.3f" % lc if lc else "—"))
    L += ["", "## Every E25 cell (count of recorded floors and band fires)", "",
          "| cell | steps logged | floors registered | band would fire | decisions on the recorded floors |",
          "|---|---|---|---|---|"]
    for c, v in summary.items():
        L.append("| %s | %d | %d | %d | %s |" % (c, v["steps_logged"], v["floors_registered"], v["band_fires"],
                                                ", ".join(v["decisions"]) or "—"))
    with open(os.path.join(E25, "report", "E25_band_replay.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote report/E25_band_replay.md and results/band_replay.json")


if __name__ == "__main__":
    main()
