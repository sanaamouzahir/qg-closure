"""E9 Part H tables.  Fetch the entries from ORCD (data only, one ssh through the WSL socket) into
results/partH_fetched/ (new files; nothing overwritten: an existing fetch gets a timestamp suffix), then print the
markdown tables (H1, per-step H2/H3 per arm, summary, verdict line).
Usage (laptop):  python e9_h_tables.py [--no-fetch]"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))), "experiments", "E9_sound_in_L")
OUT = os.path.join(E9, "results", "partH_fetched")
REMOTE = "~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results/partH/entries"
IDS = ["H2__TGVr_128__x20", "H2__B2_64__x5"]   # v2 run (job 25166741); the first run used H__...


def fetch():
    os.makedirs(OUT, exist_ok=True)
    got = {}
    for i in IDS:
        cmd = ["wsl.exe", "-e", "bash", "-c", "ssh -o BatchMode=yes -o ConnectTimeout=20 orcdw 'cat %s/%s.json 2>/dev/null'"
               % (REMOTE, i)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        txt = r.stdout.replace("\r", "")
        if txt.strip():
            p = os.path.join(OUT, i + ".json")
            if os.path.exists(p):
                p = os.path.join(OUT, "%s.%d.json" % (i, int(time.time())))
            open(p, "w", newline="").write(txt)
            got[i] = p
    return got


def f(x, d=3):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)):
        return str(x)
    if isinstance(x, float):
        return ("%.2e" % x) if (x != 0 and (abs(x) < 1e-2 or abs(x) >= 1e4)) else ("%." + str(d) + "g") % x
    return str(x)


def tables(path):
    rec = json.load(open(path))
    row = rec["row"]
    L = ["\n### %s (job %s, %s)\n" % (rec["entry_id"], rec.get("job_id"), rec.get("finished_utc")),
         "status: %s" % row.get("status")]
    if row.get("status") != "ok":
        L.append("```\n%s\n```" % json.dumps(row, indent=1)[:3000])
        return "\n".join(L)
    if "H1" in row:
        h = row["H1"]
        L.append("\n**H1 self-check**: capture vs production f %s; fwn at capture point %s; weight arrays %s; linearity "
                 "max %s; JIT cache (fwn, jvp, capture) before %s after second state %s (stable: %s); second state: %s"
                 % (f(h["self_check"].get("capture_equals_production_f_rel")),
                    f(h["self_check"].get("fwn_at_capture_point_rel")), h.get("n_weight_arrays"),
                    {k: f(v) for k, v in h["linearity_max"].items()}, h["jit_cache_sizes_fwn_jvp_capture_before"],
                    h["after_second_state"], h["jit_stable"], {k: f(v) for k, v in h["state2"].items()}))
    L.append("\n**timings** (t_f = %s ms): %s" % (f(row["timings"].get("t_f_ms")),
                                                 {k: f(v) for k, v in row["timings"].items() if k != "t_f_ms"}))
    L.append("\n| step | arm | stop | passes | inner its per pass | cap hits | final \\|G\\|/\\|G0\\| | cost (t_f) | "
             "one-step error | Gwn vs prod / err | weight lag / err |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in row["steps"]:
        for arm in ("prod", "Gwn"):
            a = s["arms"][arm]
            L.append("| %d | %s | %s | %d | %s | %d | %s | %s | %s | %s | %s |" % (
                s["step"], arm, a["stop"], a["passes"], a["inner_its_per_pass"], a["inner_cap_hits"],
                f(a["G_final_over_G0"]), f(a["t_step_tf"]), f(a["one_step_err"]),
                f(s.get("diff_Gwn_vs_prod_over_one_step_err")) if arm == "Gwn" else "",
                (f(s.get("weight_lag_over_one_step_err")) + ("" if s.get("weight_lag_valid") else " (tight not reached)"))
                if (arm == "Gwn" and "weight_lag_over_one_step_err" in s) else ""))
        if "tight_full" in s:
            t = s["tight_full"]
            L.append("| %d | tight production G | %s | %d | %s | | %s | %s | | | |" % (
                s["step"], t["stop"], t["passes"], t["inner_its_per_pass"], f(t["G_final_over_G0"]), f(t["t_tf"])))
    L.append("\n**summary**: " + json.dumps(row["summary"]))
    g = row["summary"]["Gwn"]["stops"].get("S0_rel1e-6", 0)
    p = row["summary"]["prod"]["stops"].get("S0_rel1e-6", 0)
    L.append("\n**verdict line**: 1e-6 clause met on %d/%d steps (Gwn) vs %d/%d (production)." % (
        g, row["summary"]["Gwn"]["n_steps"], p, row["summary"]["prod"]["n_steps"]))
    return "\n".join(L)


if __name__ == "__main__":
    got = {} if "--no-fetch" in sys.argv else fetch()
    paths = got or {i: os.path.join(OUT, i + ".json") for i in IDS if os.path.exists(os.path.join(OUT, i + ".json"))}
    if not paths:
        print("no entries yet")
    for i, p in paths.items():
        print(tables(p))
