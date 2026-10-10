"""Append one ALL_RUNS_TABLE row per recorded C1 entry (results/C1_*/entries) that is not in the table yet (no jax).
Usage: python c1_allruns.py"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
TABLE = os.path.join(os.path.dirname(E27), "E11_overnight_autonomy", "report", "ALL_RUNS_TABLE.md")
NAME = {"H1_128": ("strong heater 128^3 (1/128)", "h_RK3", 9000), "Q1a_128": ("weak heater 128^3 (1/128)", "h_RK3", 2700),
        "HOT_64": ("hot conduction bump 64^3 (1/64)", "dt_cond", None),
        "TGVL_128": ("Taylor-Green 128^3, linear weights (1/128)", "h_RK3", 400),
        "TGVm_64": ("Taylor-Green P3 64^3 (1/64)", "h_RK3", 400)}
STARTER = {"ts1": "first-order Taylor history (u_{-1} = u0 - dt f0, f_{-1} = f0 - dt Jf0; 2 f)",
           "ts2": "ts1 + one redo of the first step with Nddot0 from the discarded step",
           "ts0": "zeroth-order history (N_{-1} = N0)", "tsl": "ts1 with the slope term limited (th = min(1, 0.5|f0|/|dt Jf0|))",
           "rk3": "RK3 start (gate default)", "tsr": "geometric ramp with the scheme's own step over the first interval (first step <= 8 units)"}
BASE = {"pe_pfloor": "results/GATE_TP", "pe_run": "results/GATE_T"}


def main():
    have = open(TABLE, encoding="utf-8").read()
    rows = []
    for p in sorted(glob.glob(os.path.join(E27, "results", "C1_*", "entries", "NEW__*.json"))):
        folder = os.path.basename(os.path.dirname(os.path.dirname(p)))
        cfg = json.load(open(os.path.join(E27, "results", folder, "config.json")))
        r = json.load(open(p))["row"]
        case, M = r.get("case"), r.get("M")
        rid = "C1/%s/%s/x%s" % (folder, case, M)
        if rid in have:
            continue
        nm, unit, K = NAME[case]
        t = r.get("totals") or {}
        ss = r.get("steps") or []
        fs = sum(int(s.get("n_f") or 0) for s in ss)
        ws = sum(float(s.get("wall_s") or 0) for s in ss)
        fa = t.get("f_raw_total", fs + int((r.get("start") or {}).get("fcount_start") or 0))
        wa = t.get("wall_total_s", ws)
        errs = {int(k): v for k, v in (r.get("errs") or {}).items()}
        end = K if K else 31 * M
        e = errs.get(end)
        one = ("starter: " + STARTER[cfg["starter"]]) + ("; tau_cg %g" % cfg["cfg"]["tau_cg"] if cfg.get("cfg") else "")
        for k in ("stall2g", "heat_pc", "s0_rel", "e1_fac", "heat_rich", "onepass_c"):
            if cfg.get(k) is not None:
                one += "; %s = %s" % (k, cfg[k])
        if cfg.get("profile"):
            one += "; cProfile of the first %d steps (diagnostic)" % cfg["profile"]
        scheme = "our scheme (%s weights, 6c heat block in temperature form, guard + band, deterministic); ONE change vs %s: %s" % (
            cfg["set"], cfg.get("baseline") or BASE[cfg["set"]], one)
        rows.append("| %s | 10-10 | %s | %s | %s %s; %.4e | t0 -> %s %s; %d of %s scheme steps | E26 RK3 h/4 reference; split ladder (E26) | lane C1 cost: the RK3 start interval is 81-98 %% of our f on these cells | marches the gate window with the cheap start | completion, error at the window end vs the RK3-start cell, cost at equal error (o1_cost_equal) | %s; err %s; failed at %s | %s (start %s + steps %d) | %.1f s (steps %.1f) | see report/C1_starter_tables.md |" % (
            rid, nm, scheme, M, unit, r.get("dt") or 0.0, end, unit, len(ss), t.get("steps_planned", "?"),
            r.get("status"), "%.4g" % e if e else "-", r.get("failed_at_interval"), fa, fa - fs, fs, wa, ws))
    if rows:
        with open(TABLE, "a", encoding="utf-8", newline="\n") as fh:
            if "## 11. Lane C1 rows" not in have:
                fh.write("\n## 11. Lane C1 rows (E27 cost lane, appended 2026-10-10)\n\n| # | date | case (Δx) | scheme | Δt (M × unit; absolute) | simulation time | compared against | why | what it does | what it checks | result | cost: f-calls | cost: wall | verdict |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
            fh.write("\n".join(rows) + "\n")
    print("appended", len(rows))


if __name__ == "__main__":
    main()
