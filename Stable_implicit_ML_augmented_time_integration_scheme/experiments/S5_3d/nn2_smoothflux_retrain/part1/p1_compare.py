"""Part 1 (NN2_SMOOTHFLUX_RETRAIN spec v1): read-only comparison plain vs netA vs netB on run_ltj2 records.
Per case x rung x arm, never pooled. Pure stdlib. Usage: python p1_compare.py RUNS_DIR OUT_DIR"""
import json, os, sys, statistics as S
from collections import Counter

RUNS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
ARMS = [("plain", "g10_plain"), ("netA", "g10_net__w66884ca4"), ("netB", "g10_net__w14ac168d")]


def med(x):
    x = [v for v in x if v is not None]
    return S.median(x) if x else None


def mx(x):
    x = [v for v in x if v is not None]
    return max(x) if x else None


def g(x, fmt="%.3g"):
    return "-" if x is None else (fmt % x)


rows, per_step = [], {}
for arm, d in ARMS:
    for fn in sorted(os.listdir(os.path.join(RUNS, d))):
        r = json.load(open(os.path.join(RUNS, d, fn)))
        case, N = r["case"], int(r.get("N") or r.get("Nt_planned"))
        st = r.get("steps_detail") or []
        kinds = Counter(s.get("kind") for s in st)
        q1_on, q1_off, qk_on, qk_off = [], [], [], []
        DoverD, cod, after_net, after_off = [], [], [], []
        n_net_att, n_phi, rej_on, rej_off, n_gate_off = 0, 0, 0, 0, 0
        pc_n, pc_net, pc_pass, pc_q, pc_cod, pc_Dd = 0, 0, 0, [], [], []
        fb_steps = []
        for s in st:
            fb_steps.append(bool(s.get("fell_back")))
            for at in s.get("attempts") or []:
                ps = at.get("passes") or []
                for j, p in enumerate(ps):
                    k = int(p.get("k") or 0)
                    on = bool(p.get("net_on")) and p.get("stop") != "phi_first"
                    if p.get("stop") == "phi_first":
                        n_phi += 1
                    if on:
                        n_net_att += 1
                        if p.get("d") and p.get("D") is not None:
                            DoverD.append(p["D"] / p["d"])
                        if p.get("d") and p.get("c") is not None:
                            cod.append(p["c"] / p["d"])
                    elif arm != "plain" and k > 0:
                        n_gate_off += 1
                    rt = p.get("rate_tested")
                    if k == 1 and rt is not None:
                        (q1_on if on else q1_off).append(rt)
                    if k >= 2 and rt is not None:
                        (qk_on if on else qk_off).append(rt)
                    if p.get("reject"):
                        if on:
                            rej_on += 1
                        else:
                            rej_off += 1
                    # contraction of the NEXT plain correction after this pass: |d_(k+1)| / |D_k|
                    if j + 1 < len(ps) and p.get("D") and ps[j + 1].get("d") is not None:
                        (after_net if on else after_off).append(ps[j + 1]["d"] / p["D"])
            for pc in s.get("pieces") or []:
                pc_n += 1
                pc_net += int(pc.get("n_net") or 0)
                pc_pass += int(pc.get("npass") or 0)
                pc_q += [x for x in (pc.get("rates") or []) if x is not None]
                netp = set(pc.get("net_passes") or [])
                for k, (dd, DD) in enumerate(zip(pc.get("d") or [], pc.get("D") or [])):
                    if k in netp and dd:
                        pc_Dd.append(DD / dd)
                pc_cod += [x for x in (pc.get("c_over_d") or []) if x is not None]
        per_step[(case, N, arm)] = fb_steps
        cn = r.get("counters") or {}
        rows.append(dict(
            case=case, N=N, arm=arm, dt_h=r.get("dt_over_h_rk3") or r.get("dt_over_h"), acfl=r.get("acoustic_cfl_u0"),
            status=r.get("status"), completed=r.get("completed"), Nt=len(st),
            fb=sum(fb_steps), skip=sum(v for k_, v in kinds.items() if k_ and "skip" in k_), kinds=dict(kinds),
            q1_off=med(q1_off), q1_on=med(q1_on), qk_off_med=med(qk_off), qk_off_max=mx(qk_off),
            qk_on_med=med(qk_on), qk_on_max=mx(qk_on),
            n_net_att=n_net_att, n_phi_first=n_phi, n_gate_off=n_gate_off, rej_net_on=rej_on, rej_net_off=rej_off,
            DoverD_att=med(DoverD), cod_att=med(cod), next_after_net=med(after_net), next_after_off=med(after_off),
            pieces=pc_n, pc_net=pc_net, pc_pass=pc_pass, pc_q_med=med(pc_q), pc_q_max=mx(pc_q),
            pc_DoverD=med(pc_Dd), pc_cod=med(pc_cod), n_NN=cn.get("n_NN"),
            err_max=r.get("err_T_scheme_norm", r.get("err_T")), err_l2=r.get("err_T_rel_l2"),
            wall=r.get("wall_s")))

# paired per-step: steps where plain took the full step and the arm fell back (same i = same t at fixed dt)
for x in rows:
    p = per_step.get((x["case"], x["N"], "plain"))
    a = per_step[(x["case"], x["N"], x["arm"])]
    x["fb_where_plain_ok"] = None if p is None or x["arm"] == "plain" else sum(
        1 for i in range(min(len(p), len(a))) if a[i] and not p[i])

json.dump(rows, open(os.path.join(OUT, "p1_rows.json"), "w"), indent=1)
H = ("case N dt/h acfl arm st Nt fb fb|plainOK skip q1off q1on qk_off(med/max) qk_on(med/max) netAtt phi1st gateOff "
     "rejOn rejOff D/d c/d next|net next|off pcs pcNet pcPass pcQ(med/max) pcD/d pcC/d nNN errMax errL2 wall")
L = [H]
for x in sorted(rows, key=lambda x: (x["case"], x["N"], ["plain", "netA", "netB"].index(x["arm"]))):
    L.append(" ".join(str(v) for v in [
        x["case"], x["N"], g(x["dt_h"]), g(x["acfl"], "%.2f"), x["arm"], x["status"], x["Nt"], x["fb"],
        g(x["fb_where_plain_ok"], "%d"), x["skip"], g(x["q1_off"]), g(x["q1_on"]),
        g(x["qk_off_med"]) + "/" + g(x["qk_off_max"]), g(x["qk_on_med"]) + "/" + g(x["qk_on_max"]),
        x["n_net_att"], x["n_phi_first"], x["n_gate_off"], x["rej_net_on"], x["rej_net_off"],
        g(x["DoverD_att"]), g(x["cod_att"]), g(x["next_after_net"]), g(x["next_after_off"]),
        x["pieces"], x["pc_net"], x["pc_pass"], g(x["pc_q_med"]) + "/" + g(x["pc_q_max"]), g(x["pc_DoverD"]),
        g(x["pc_cod"]), x["n_NN"], g(x["err_max"]), g(x["err_l2"]), g(x["wall"], "%.0f")]))
L.append("")
L.append("kinds per run:")
for x in sorted(rows, key=lambda x: (x["case"], x["N"], x["arm"])):
    L.append("%s %d %s %s" % (x["case"], x["N"], x["arm"], json.dumps(x["kinds"])))
open(os.path.join(OUT, "p1_table.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
