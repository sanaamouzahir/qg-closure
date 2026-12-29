"""pace walls: per run, start wall, steady per-step wall (median of steps after the first 10 non-start steps), both twins."""
import json, glob, os, statistics as st, sys, csv
B = sys.argv[1]
out = []
for tw in ("pace_2_pace", "pace_3_pace"):
    for e in sorted(glob.glob(os.path.join(B, tw, "run_*", "runs", "*", "end.json"))):
        E = json.load(open(e)); d = os.path.dirname(e)
        a = os.path.join(d, E.get("attempt_dir") or "a1", "steps.jsonl")
        ws, start, kinds = [], 0.0, {}
        if os.path.exists(a):
            for ln in open(a):
                s = json.loads(ln)
                if s.get("start") or str(s.get("kind", "")).startswith("start"):
                    start += s.get("wall_s") or 0.0
                else:
                    ws.append(s.get("wall_s") or 0.0)
        steady = st.median(ws[10:]) if len(ws) > 20 else (st.median(ws) if ws else None)
        out.append(dict(twin=tw, row=E["row"], method=E["method"], status=E["status"], gpu=E.get("gpu_model"),
                        n_steps=len(ws), wall_s=E["wall_s"], start_s=round(start, 2),
                        sum_steps_s=round(sum(ws), 2), med_step_s=steady,
                        mean_step_s=(sum(ws[10:]) / len(ws[10:]) if len(ws) > 20 else None),
                        N_plan=E["N"], end_cause=E.get("end_cause"), rej=E.get("n_rejected_full")))
w = csv.DictWriter(open(os.path.join(B, "an", "pace_walls.csv"), "w", newline=""), fieldnames=list(out[0]))
w.writeheader(); w.writerows(out)
for r in out:
    print("%-12s %-28s %-7s %-12s n=%4d wall=%7.1f start=%6.1f med=%s mean=%s N=%d" % (r["twin"][:6], r["row"], r["status"], r["gpu"], r["n_steps"], r["wall_s"], r["start_s"], "%.4f" % r["med_step_s"] if r["med_step_s"] else None, "%.4f" % r["mean_step_s"] if r["mean_step_s"] else None, r["N_plan"]))
