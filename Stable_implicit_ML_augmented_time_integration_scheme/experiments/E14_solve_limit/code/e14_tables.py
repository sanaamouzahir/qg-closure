"""E14 tables (laptop, no jax): reads results/orcd/results/{entries,steps}[/smoke] and writes report/tables.md.
Track A: per cell and step, every arm.  Track B: per cell and step, the production arm's passes, question (i) at the
stall pass, and the OFFLINE error-based stop rules E1/E2 replayed on the recorded passes (production rule unchanged).
    python e14_tables.py [--sub smoke]"""
import argparse
import glob
import json
import math
import os
import statistics as stt

HERE = os.path.dirname(os.path.abspath(__file__))
E14 = os.path.dirname(HERE)
ARMS = ("a", "b", "c", "d", "e")
ARM_NAME = {"a": "(a) frozen at u_n", "b": "(b) frozen at u^P", "c": "(c) (a) + true-G passes",
            "d": "(d) (a) + re-capture", "e": "(e) slope weights at iterate", "P": "production step C",
            "T": "tight true-G solve"}
CELL_NAME = {"TGVr_64|x5": "Taylor–Green 64³, Δt = 5 h_RK3", "TGVr_64|x10": "Taylor–Green 64³, Δt = 10 h_RK3",
             "B2_64|x2": "shocked blast 64³, Δt = 2 h_RK3", "B2_64|x5": "shocked blast 64³, Δt = 5 h_RK3",
             "TGVr_128|x10": "Taylor–Green 128³, Δt = 10 h_RK3", "TGVr_128|x20": "Taylor–Green 128³, Δt = 20 h_RK3"}


def g(x, f="%.2g"):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)):
        return str(x)
    try:
        if not math.isfinite(x):
            return str(x)
    except TypeError:
        return str(x)
    return f % x


class Ruling:
    """Replay of the ruled stop rule (identical logic to e14_gpu.S0Ruling)."""

    def __init__(self, g0):
        self.g0, self.hist, self.floor = g0, [g0], None

    def update(self, gk):
        prev = self.hist[-1]
        self.hist.append(gk)
        if self.floor is None and gk >= 0.9 * prev:
            self.floor = min(self.hist[1:])
        if gk <= 1e-6 * self.g0:
            return "S0_rel1e-6"
        if self.floor is not None:
            if self.floor <= 1e-3 * self.g0:
                if gk <= 10 * self.floor:
                    return "S0_floor_passes"
            else:
                return "FAIL_floor_gt_1e-3"
        return None


def s2_guard(e_raw, prev_e, g0):
    """User decision (Track B): guarded e = max(e_est, running max of e_est over the last 3 steps, 1e-7 |G0|)."""
    return max([e_raw] + list(prev_e[-3:]) + [1e-7 * g0])


def replay(P, err_t, rule, prev_e=()):
    """rule in ('1e-6', 'E1', 'E2', 'oracle', 'S2r', 'S2r_raw').  Returns dict(pass, kind, ratio, fcount, wall).
    S2r = the repaired S2 (user decision): accept at |G| <= max(0.1 e_g, 10 floor), floor = the ruled pass floor;
    acceptance through the floor term with floor > 1e-3 |G0| fails; cap fails.  e_g = guarded e_est (S2r) or raw
    (S2r_raw)."""
    ps = P["phases"][0]["passes"]
    R = Ruling(P["G0"])
    dprev = None
    g0 = P["G0"]
    for p in ps:
        k = p["k"]
        kind_r = R.update(p["G"])
        fire = None
        if rule in ("S2r", "S2r_raw"):
            if p.get("e_est") is None:
                continue
            eg = s2_guard(p["e_est"], prev_e, g0) if rule == "S2r" else p["e_est"]
            if p["G"] <= 0.1 * eg:
                fire = rule + "_e"
            elif R.floor is not None and p["G"] <= 10 * R.floor:
                fire = rule + "_floor" if R.floor <= 1e-3 * g0 else "FAIL_floor_gt_1e-3"
            if fire is not None:
                return {"pass": k, "kind": fire, "ratio": (p["s"] / err_t) if p.get("s") is not None else None,
                        "fcount": p.get("fcount_cum"), "wall": p["cum"]["wall_s"], "G": p["G_over_G0"],
                        "failed": fire.startswith("FAIL"), "e_raw": p["e_est"], "e_guarded": eg}
            continue
        if rule in ("E1", "E2") and p.get("e_est") is not None and p.get("d") is not None:
            if rule == "E2":
                sh = p["d"]
            else:
                rho = p["d"] / dprev if (dprev and dprev > 0) else None
                sh = rho / (1 - rho) * p["d"] if (rho is not None and rho < 0.9) else math.inf
            if sh <= 0.1 * p["e_est"]:
                fire = rule
        if rule == "oracle" and p.get("s") is not None and p["s"] <= 0.1 * err_t:
            fire = "oracle"
        dprev = p.get("d")
        if fire is None and rule != "oracle" and kind_r is not None:
            fire = kind_r
        if fire is not None:
            return {"pass": k, "kind": fire, "ratio": (p["s"] / err_t) if p.get("s") is not None else None,
                    "fcount": p.get("fcount_cum"), "wall": p["cum"]["wall_s"], "G": p["G_over_G0"],
                    "failed": fire.startswith("FAIL")}
    last = ps[-1] if ps else None
    return {"pass": None, "kind": "cap_hit", "ratio": None, "fcount": last.get("fcount_cum") if last else None,
            "wall": last["cum"]["wall_s"] if last else None, "G": None, "failed": True}


def load(sub, base=None):
    base = base or os.path.join(E14, "results", "orcd", "results")
    if sub:
        base = os.path.join(base, sub)
    cells = {}
    for f in sorted(glob.glob(os.path.join(base, "steps", "*"))):
        cid = os.path.basename(f).replace("__", "|")
        steps = [json.load(open(x)) for x in sorted(glob.glob(os.path.join(f, "step_*.json")))]
        ent = None
        pe = os.path.join(base, "entries", os.path.basename(f) + ".json")
        if os.path.exists(pe):
            ent = json.load(open(pe))["row"]
        cells[cid] = {"steps": steps, "entry": ent}
    return cells


def stop_str(o):
    out = []
    for ph in o.get("phases", []):
        out.append("%s/%d" % ((ph.get("kind") or ph.get("status") or "?").replace("S0_", "").replace("FAIL_floor_gt_1e-3",
                                                                                                    "FAIL"),
                              ph.get("n_passes", 0)))
    return " + ".join(out)


def inner_str(o):
    v = [p["new_vectors"] for ph in o.get("phases", []) for p in ph.get("passes", [])]
    if not v:
        return "–"
    return "%.0f / %d" % (sum(v) / len(v), max(v))


def tables(cells, out):
    W = out.append
    for cid, cd in cells.items():
        S = cd["steps"]
        if not S:
            continue
        ent = cd["entry"] or {}
        W("\n## %s (%s)\n" % (CELL_NAME.get(cid, cid), cid))
        if ent:
            W("Entry status: %s; Δt = %s; h_RK3 = %s; t_f = %.2f ms; time ratios f_W / JVP / capture over t_f = %s / %s / %s."
              % (ent.get("status"), g(ent.get("dt"), "%.4g"), g(ent.get("h_rk3"), "%.4g"), ent.get("t_f_ms") or float("nan"),
                 g(ent.get("ratios", {}).get("fwn")), g(ent.get("ratios", {}).get("jvp")), g(ent.get("ratios", {}).get("cap"))))
        else:
            W("Entry not written yet (partial: %d steps)." % len(S))
        # ---- tight solve
        W("\n### Tight true-G solve (answer reference)\n")
        W("| step | stop | best pass | true ‖G‖/‖G0‖ at answer | one-step error of answer | RK3(h) own error est. | e_est at answer | repeat: diff ÷ one-step error | f-count | wall s |")
        W("|---|---|---|---|---|---|---|---|---|---|")
        for s in S:
            T = s["arms"]["T"]
            rp = s.get("tight_repeat") or {}
            W("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                s["step"], T["stop"], T.get("best_pass"), g(T.get("G_final_true_over_G0")), g(T.get("one_step_err"), "%.3g"),
                g(s.get("rk3_self_err_est")), g(s.get("e_est_tight")), g(rp.get("diff_over_one_step_err")),
                g(T.get("cost_fcount"), "%.0f"), g(T["cost"]["wall_s"], "%.1f")))
        # ---- Track A
        W("\n### Track A: arms per step\n")
        W("Answer ratio = ‖u_arm − u_tight‖ ÷ one-step error of u_tight; pass ≤ 0.1. Stop = clause/passes per phase.\n")
        W("| step | arm | stop clause / passes | inner vectors mean / max | final TRUE ‖G‖/‖G0‖ | f-count | wall s | one-step error | answer ratio | pass |")
        W("|---|---|---|---|---|---|---|---|---|---|")
        for s in S:
            A = s["arms"]
            P = A["P"]
            W("| %d | %s | %s at pass %s | %s | %s | %s | %s | %s | %s | %s |" % (
                s["step"], "production step C", (P.get("stop") or "").replace("S0_", ""), P.get("stop_pass"),
                inner_str({"phases": [{"passes": P["phases"][0]["passes"][:P["stop_pass"] or 0]}]}),
                g((P["phases"][0]["passes"][P["stop_pass"] - 1]["G_over_G0"]) if P.get("stop_pass") else None),
                g(P.get("cost_fcount_at_stop"), "%.0f"), g((P.get("cost_at_stop") or {}).get("wall_s"), "%.1f"),
                g(P.get("one_step_err"), "%.3g"), g(P.get("answer_ratio")), g(P.get("answer_pass"))))
            for a in ARMS + ("a2",):
                if a not in A:
                    continue
                o = A[a]
                W("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    s["step"], ARM_NAME.get(a, a + " (repeat of a)"), stop_str(o), inner_str(o),
                    g(o.get("G_true_final_over_G0")), g(o.get("cost_fcount"), "%.0f"), g(o["cost"]["wall_s"], "%.1f"),
                    g(o.get("one_step_err"), "%.3g"), g(o.get("answer_ratio")), g(o.get("answer_pass"))))
        # summary per arm
        W("\n**Summary over %d steps** (accepted = every phase accepted by the ruled rule; median answer ratio):\n" % len(S))
        W("| arm | accepted | answer passes | median answer ratio | mean f-count | mean wall s | mean passes |")
        W("|---|---|---|---|---|---|---|")
        Ps = [s["arms"]["P"] for s in S]
        W("| production step C | %d/%d | %d/%d | %s | %s | %s | %s |" % (
            sum(1 for p in Ps if p.get("accepted")), len(S), sum(1 for p in Ps if p.get("answer_pass")), len(S),
            g(stt.median([p["answer_ratio"] for p in Ps if p.get("answer_ratio") is not None]) if any(
                p.get("answer_ratio") is not None for p in Ps) else None),
            g(stt.mean([p["cost_fcount_at_stop"] for p in Ps if p.get("cost_fcount_at_stop")]) if any(
                p.get("cost_fcount_at_stop") for p in Ps) else None, "%.0f"),
            g(stt.mean([p["cost_at_stop"]["wall_s"] for p in Ps if p.get("cost_at_stop")]) if any(
                p.get("cost_at_stop") for p in Ps) else None, "%.1f"),
            g(stt.mean([p["stop_pass"] for p in Ps if p.get("stop_pass")]) if any(p.get("stop_pass") for p in Ps) else None,
              "%.1f")))
        for a in ARMS:
            os_ = [s["arms"][a] for s in S if a in s["arms"]]
            rr = [o["answer_ratio"] for o in os_ if o.get("answer_ratio") is not None]
            W("| %s | %d/%d | %d/%d | %s | %.0f | %.1f | %.1f |" % (
                ARM_NAME[a], sum(1 for o in os_ if o.get("accepted")), len(os_),
                sum(1 for o in os_ if o.get("answer_pass")), len(os_), g(stt.median(rr) if rr else None),
                stt.mean([o["cost_fcount"] for o in os_]), stt.mean([o["cost"]["wall_s"] for o in os_]),
                stt.mean([sum(ph["n_passes"] for ph in o["phases"]) for o in os_])))
        # arm d recaptures
        W("\n**Arm (d) weight re-captures** (max |ΔW|, RMS ΔW, share of weights changed by > 1e-3, answer move ‖Δu‖):\n")
        for s in S:
            o = s["arms"].get("d", {})
            rc = o.get("recaptures") or []
            W("- step %d: %s" % (s["step"], "; ".join("r%d max %s rms %s share %s du %s" % (
                x["r"], g(x["dW"]["max_abs"]), g(x["dW"]["rms"]), g(x["dW"]["frac_gt_1e-3"]), g(x.get("du")))
                for x in rc) or "none"))
        # d vs e identity
        de = []
        for s in S:
            A = s["arms"]
            if A.get("d", {}).get("answer_ratio") is not None and A.get("e", {}).get("answer_ratio") is not None:
                de.append((s["step"], A["d"]["answer_ratio"], A["e"]["answer_ratio"]))
        if de:
            W("\n(d) vs (e) answer ratios (fixed point of (d) = root of (e)): " + "; ".join(
                "step %d: %s vs %s" % (k, g(x, "%.3g"), g(y, "%.3g")) for k, x, y in de))
        # ---- Track B
        W("\n### Track B: production step C, every pass\n")
        W("s_k = ‖u_k − u_tight‖; e_est = ‖(7/1440)Δt⁵N⁽⁴⁾‖ at u_k; d_k = ‖u_k − u_{k−1}‖; κ = ‖G_k‖/s_k.\n")
        W("| step | pass | ‖G‖/‖G0‖ | s_k | d_k | e_est | s_k / e_est | s_k / true error | κ | S2 threshold as coded / ‖G‖ | inner vectors | f-count cum | wall cum s | ruled clause |")
        W("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for s in S:
            P = s["arms"]["P"]
            et = s["arms"]["T"]["one_step_err"]
            for p in P["phases"][0]["passes"]:
                W("| %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %d%s | %s | %s | %s |" % (
                    s["step"], p["k"], g(p["G_over_G0"]), g(p.get("s")), g(p.get("d")), g(p.get("e_est")),
                    g(p["s"] / p["e_est"] if p.get("s") is not None and p.get("e_est") else None),
                    g(p["s"] / et if p.get("s") is not None and et else None),
                    g(p["G"] / p["s"] if p.get("s") else None),
                    g(p["S2_thr_as_coded"] / p["G"] if p.get("S2_thr_as_coded") and p["G"] else None),
                    p["new_vectors"], " (cap)" if p.get("inner_cap_hit") else "", g(p.get("fcount_cum"), "%.0f"),
                    g(p["cum"]["wall_s"], "%.1f"), (p.get("fired") or "").replace("S0_", "")))
        W("\n**Question (i)** — at the stall pass (floor registration of the ruled rule):\n")
        W("| step | stall pass | ‖G‖/‖G0‖ there | s_k / e_est | s_k / true one-step error | below 0.1 × both? |")
        W("|---|---|---|---|---|---|")
        for s in S:
            P = s["arms"]["P"]
            sp = P["phases"][0].get("stall_pass")
            et = s["arms"]["T"]["one_step_err"]
            if sp:
                p = P["phases"][0]["passes"][sp - 1]
                a1 = p["s"] / p["e_est"] if p.get("e_est") else None
                a2 = p["s"] / et if et else None
                W("| %d | %d | %s | %s | %s | %s |" % (s["step"], sp, g(p["G_over_G0"]), g(a1), g(a2),
                                                      g(bool(a1 is not None and a2 is not None and a1 <= 0.1 and a2 <= 0.1))))
            else:
                W("| %d | none (no stall in %d passes) | – | – | – | – |" % (s["step"], len(P["phases"][0]["passes"])))
        W("\n**Question (ii)** — offline stop rules on the recorded passes (ruled rule kept as fail-safe):\n")
        W("S2r: repaired S2, ‖G‖ ≤ max(0.1·e_g, 10·floor) with e_g = max(e_est, max e_est of the last 3 steps, 1e-7‖G0‖); S2r_raw: same with raw e_est. Floor = ruled pass floor; floor acceptance with floor > 1e-3‖G0‖ fails.\n")
        W("E1: ŝ = ρ/(1−ρ)·d_k (ρ = d_k/d_{k−1} < 0.9) ≤ 0.1 e_est.  E2: ŝ = d_k ≤ 0.1 e_est.  Oracle: s_k ≤ 0.1 × true error.\n")
        W("| step | rule | stop pass | clause | ‖G‖/‖G0‖ there | e_est raw / guarded | answer ratio | pass | f-count | wall s |")
        W("|---|---|---|---|---|---|---|---|---|---|")
        agg = {}
        for s in S:
            P = s["arms"]["P"]
            et = s["arms"]["T"]["one_step_err"]
            prev_e = [x.get("e_est_tight") for x in S if x["step"] < s["step"] and x.get("e_est_tight") is not None]
            for rule in ("1e-6", "S2r", "S2r_raw", "E1", "E2", "oracle"):
                r = replay(P, et, rule, prev_e)
                agg.setdefault(rule, []).append(r)
                W("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    s["step"], rule, g(r["pass"]), r["kind"].replace("S0_", ""), g(r.get("G")),
                    ("%s / %s" % (g(r["e_raw"]), g(r["e_guarded"]))) if "e_raw" in r else "–", g(r["ratio"]),
                    g(bool(r["ratio"] is not None and r["ratio"] <= 0.1 and not r["failed"])), g(r["fcount"], "%.0f"),
                    g(r["wall"], "%.1f")))
        W("\n| rule | steps accepted | answers passing | mean f-count | mean wall s |")
        W("|---|---|---|---|---|")
        for rule, rs in agg.items():
            ok = [r for r in rs if not r["failed"]]
            W("| %s | %d/%d | %d/%d | %s | %s |" % (
                rule, len(ok), len(rs), sum(1 for r in ok if r["ratio"] is not None and r["ratio"] <= 0.1), len(rs),
                g(stt.mean([r["fcount"] for r in ok if r["fcount"]]) if ok else None, "%.0f"),
                g(stt.mean([r["wall"] for r in ok if r["wall"]]) if ok else None, "%.1f")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="")
    ap.add_argument("--base", default=None)
    a = ap.parse_args()
    cells = load(a.sub, a.base)
    out = ["# E14 tables%s (generated by code/e14_tables.py)" % (" — " + a.sub if a.sub else "")]
    tables(cells, out)
    os.makedirs(os.path.join(E14, "report"), exist_ok=True)
    p = os.path.join(E14, "report", "tables%s.md" % ("_" + a.sub if a.sub else ""))
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    print(p)


if __name__ == "__main__":
    main()
