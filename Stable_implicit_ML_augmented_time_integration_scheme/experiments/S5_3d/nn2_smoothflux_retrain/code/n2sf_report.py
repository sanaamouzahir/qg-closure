"""n2sf_report.py -- the tables of the NN2 smooth-flux retrain (no jax; stdlib only).  md/N2SF_REPORT.md under OUT:
  1. data      per phase x case x rung: drawn three-step / piece records, per split (train / val third), targets found,
               candidates, the loader replay self-check, the smooth-flux install check
  2. training  per net: recipe, epochs, best epoch, best val, zero-net val, records, the history (every epoch), the in-loop
               selection; the validation table per (split, case, window third, kind) and per (split, case, rung)
  3. arms      per case x rung x arm (plain, netA, netB from run_ltj2 = OLD stop rule, comparison rows; plain and the new
               OUT and IN nets = new stop rule): completed, fallbacks,
               skipped attempts, pass-1 / later-pass q of the full-dt attempt with the net on / off, NN2 calls in the
               attempt and in the pieces, pieces and piece passes, piece q, error at T in both norms -- never pooled
  4. equal-error searches per case x rung x arm x comparator (RK3, RK4, ARK3, ARK4, cold) x norm: N*, err(N*), verdict
The priced cost tables are sfc_report's (md/SMOOTH_FLUX_CMP.md, locked L40S prices), run by n2sf.py report beside this."""
import glob
import json
import os
import re
import statistics as St
import sys
import time

sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import n2sf_names as NM  # noqa: E402

CAMP = "halves_fullT_vs_ark3_3d"
LABEL = {"g10_plain": "plain (%s)" % NM.OLD_RULE_WORDS, "g10_net__w66884ca4": "netA (%s)" % NM.OLD_RULE_WORDS,
         "g10_net__w14ac168d": "netB (%s)" % NM.OLD_RULE_WORDS, NM.ARM_PLAIN: "plain (%s)" % NM.NEW_RULE_WORDS}


def _j(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def g(x, fmt="%.3g"):
    return "-" if x is None else (fmt % x)


def med(x):
    x = [v for v in x if v is not None]
    return St.median(x) if x else None


def row_summary(r):
    """one arm row -> the per-run numbers (field names as part1/p1_compare.py on the same hfa rows)"""
    st = r.get("steps_detail") or []
    q1 = {True: [], False: []}
    qk = {True: [], False: []}
    n_att_net = n_phi = 0
    pcs = pc_net = pc_pass = 0
    pc_q = []
    for s in st:
        for at in s.get("attempts") or []:
            for p in at.get("passes") or []:
                k = int(p.get("k") or 0)
                on = bool(p.get("net_on")) and p.get("stop") != "phi_first"
                n_phi += int(p.get("stop") == "phi_first")
                n_att_net += int(on)
                rt = p.get("rate_tested")
                if rt is not None and k == 1:
                    q1[on].append(rt)
                elif rt is not None and k >= 2:
                    qk[on].append(rt)
        for pc in s.get("pieces") or []:
            pcs += 1
            pc_net += int(pc.get("n_net") or 0)
            pc_pass += int(pc.get("npass") or 0)
            pc_q += [x for x in (pc.get("rates") or []) if x is not None]
    kinds = {}
    for s in st:
        kinds[s.get("kind")] = kinds.get(s.get("kind"), 0) + 1
    return dict(completed=r.get("completed"), status=r.get("status"), steps=len(st),
                fallbacks=sum(1 for s in st if s.get("fell_back")),
                skipped=sum(v for k_, v in kinds.items() if k_ and "skip" in k_),
                q1_off=med(q1[False]), q1_on=med(q1[True]), qk_off=med(qk[False]), qk_on=med(qk[True]),
                nn2_attempt=n_att_net, phi_first=n_phi, pieces=pcs, nn2_pieces=pc_net, piece_passes=pc_pass,
                piece_q=med(pc_q), err_rel_l2=r.get("err_T_rel_l2"), err_scheme=r.get("err_T_scheme_norm"),
                dt_over_h=r.get("dt_over_h_rk3"))


def arm_rows(out, cases, aids):
    rows = {}
    for p in sorted(glob.glob(os.path.join(out, "json", CAMP, "runs", "*", "*_N*.json"))):
        if p.endswith((".error.json", ".attempts.json")):
            continue
        r = _j(p)
        base = re.sub(r"__T\d+$", "", str((r or {}).get("arm_id")))     # another window (the dry toy): __T<window>
        if not r or r.get("case") not in cases or base not in aids:
            continue
        x = row_summary(r)
        x["arm_id_raw"] = r["arm_id"]
        rows[(r["case"], int(r["N"]), base)] = x
    return rows


def matches(out, aid, case, N):
    """{(comparator, norm): (N*, err N*, verdict)} from hfa / foc's match files"""
    j = os.path.join(out, "json", CAMP)
    res = {}
    for norm, f in (("rel_l2", "match"), ("scheme", "match_scheme")):
        m = _j(os.path.join(j, f, aid, "%s_N%04d.json" % (case, N)))
        if m:
            res[("ark3", norm)] = (m.get("N_star"), m.get("err_N_star"), str(m.get("verdict", ""))[:60])
        for s in ("rk3", "rk4", "ark4"):
            m = _j(os.path.join(j, "cmpmatch", "%s__%s" % (s, norm), aid, "%s_N%04d.json" % (case, N)))
            if m:
                res[(s, norm)] = (m.get("N_star"), m.get("err_N_star"), str(m.get("verdict", ""))[:60])
    return res


def write(out, gen_outs, models, names, records, cases, old_aids, rc_sfc=None):
    L = ["# NN2 smooth-flux retrain: report", "", "Written %s.  Every table is per case x rung (x arm); nothing pooled." % (
        time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())), "", "sfc_report (priced costs, locked L40S prices): rc %s "
        "(md/SMOOTH_FLUX_CMP.md)." % (rc_sfc,), "",
        "Stop rule: every arm labelled '%s' uses preset %s; any generic g10 wording in md/SMOOTH_FLUX_CMP.md does not apply "
        "to those arms (their rows are checked against rhem3.PRESETS['%s'])." % (NM.NEW_RULE_WORDS, NM.PRESET, NM.PRESET), "",
        "**In-sample caveat.** The evaluation ladders (section 3) march the SAME cases, start states, windows and rungs "
        "that generated the training data. Only the last time third of each case's window was held out of training "
        "(the val split); the first two thirds of every evaluated trajectory were seen in training (as records drawn from "
        "the same trajectories, under the plain scheme for the OUT net and under the OUT net for the IN net). The error at "
        "T, the arms' accuracy number, is taken at the END of the held-out third, so it measures the march through the "
        "held-out third starting from a state reached through trained-on time: out-of-window for that final third only, "
        "not a test on unseen flow. Section 2's validation table gives the a-priori numbers per window third (val = the "
        "held-out third) separately.", ""]
    # 1. data
    L += ["## 1. Data (records drawn per run; split by whole time thirds, the held-out third = val)", "",
          "| phase | case | N | drawn | three | pieces | train n (target) | val n (target) | candidates three / piece | "
          "loader replay | install |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for go in gen_outs:
        for p in sorted(glob.glob(os.path.join(go, "json", CAMP, "n2sf_gen", "*_N*.json"))):
            m = _j(p) or {}
            sp = m.get("splits") or {}
            tr = [v for k, v in sp.items() if k.startswith("train")]
            va = [v for k, v in sp.items() if k.startswith("val")]
            rb = m.get("rebuild_selfcheck") or {}
            ins = (_j(os.path.join(go, "json", CAMP, "n2sf_gen", "%s__summary.json" % m.get("case"))) or {}).get(
                "install_check") or []
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s / %s | %s | %s |" % (
                m.get("phase"), m.get("case"), m.get("N"), m.get("drawn"), m.get("picks_three"), m.get("picks_piece"),
                "%s (%s)" % (tr[0]["n"], tr[0]["with_target"]) if tr else "-",
                "%s (%s)" % (va[0]["n"], va[0]["with_target"]) if va else "-",
                m.get("candidates_three"), m.get("candidates_piece"),
                "ok" if rb and all(v.get("ok") for v in rb.values()) else ("FAIL %s" % [
                    v.get("error") for v in rb.values() if not v.get("ok")] if rb else "-"),
                ",".join(sorted(set(str(x.get("label")) for x in ins))) or "-"))
    L.append("")
    # 2. training
    L += ["## 2. Training", ""]
    for w in ("out", "in"):
        d = os.path.join(models, names[w])
        m = _j(os.path.join(d, "manifest.json"))
        tj = _j(os.path.join(out, "json", CAMP, "n2sf_train", "%s.json" % w)) or {}
        L.append("### %s net (%s)" % (w.upper(), d))
        if not m:
            L += ["not trained (task record: %s)" % {k: tj.get(k) for k in ("rc", "check_ok", "check_why")}, ""]
            continue
        dd = m.get("data") or {}
        L.append("recipe %s; epochs %s, best epoch %s, best val %s, zero-net val %s; records train %s / val %s; "
                 "weights sha256 %s; model check (record only) %s %s" % (
                     json.dumps(m.get("recipe")), m.get("epochs"), m.get("best_epoch"), g(m.get("best_val")),
                     g(m.get("zero_net_val")), dd.get("n_train"), dd.get("n_val"), m.get("weights_sha256"),
                     tj.get("check_label"), tj.get("check_why")))
        sk = tj.get("runs_skipped_replay") or []
        L.append("runs left out by the loader isolation (pass-0 trace replay raised): %d%s" % (
            len(sk), "".join("\n- %s %s %s (%s records): %s" % (x.get("split"), x.get("case"), x.get("label"),
                                                                 x.get("n_records"), x.get("reason")) for x in sk)))
        if m.get("selection"):
            L.append("in-loop selection: %s" % json.dumps({k: m["selection"].get(k) for k in (
                "event", "selected", "reason", "parent_val_epoch0", "warm_best_val", "fresh_best_val")}))
        hist = m.get("history") or []
        if hist:
            L += ["", "training curve (every epoch): " + "; ".join(json.dumps(h_) for h_ in hist)]
        vt = (tj.get("valtable") or {}).get("groups") or {}
        if vt:
            L += ["", "| group (split / case / window or rung / kind) | records | net | zero net | EV |", "|---|---|---|---|---|"]
            for k, v in sorted(vt.items()):
                L.append("| %s | %s | %s | %s | %s |" % (k.replace("|", " / "), v["n"], g(v["net"]), g(v["zero"]), g(v["ev"])))
        L.append("")
    # 3. arms
    aids = list(old_aids) + [NM.ARM_PLAIN]
    for w in ("out", "in"):
        m = _j(os.path.join(models, names[w], "manifest.json"))
        if m and m.get("weights_sha256"):
            aid = NM.ARM_NET + "__w" + m["weights_sha256"][:8]
            LABEL[aid] = "new %s net (%s)" % (w.upper(), NM.NEW_RULE_WORDS)
            aids.append(aid)
    rows = arm_rows(out, cases, aids)
    L += ["## 3. Arms (per case x rung x arm)", "",
          "Error at T = at the end of the HELD-OUT third (see the in-sample caveat above): both norms in the last two "
          "columns.", "",
          "| case | N | dt/h | arm | completed | steps | fallbacks | skipped | q1 off / on | later q off / on | NN2 attempt "
          "| phi-first | pieces | piece passes | NN2 pieces | piece q med | error at T (held-out end), rel l2 | error at T "
          "(held-out end), scheme norm |",
          "|" + "---|" * 18]
    for (c, N, aid), x in sorted(rows.items(), key=lambda kv: (kv[0][0], -kv[0][1], aids.index(kv[0][2]))):
        L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s / %s | %s / %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            c, N, g(x["dt_over_h"]), LABEL.get(aid, aid), x["completed"], x["steps"], x["fallbacks"], x["skipped"],
            g(x["q1_off"]), g(x["q1_on"]), g(x["qk_off"]), g(x["qk_on"]), x["nn2_attempt"], x["phi_first"], x["pieces"],
            x["piece_passes"], x["nn2_pieces"], g(x["piece_q"]), g(x["err_rel_l2"]), g(x["err_scheme"])))
    L.append("")
    # 4. searches
    L += ["## 4. Equal-error searches (cold comparators; N* = the comparator's step count at the arm's error)", "",
          "| case | N | arm | comparator | norm | N* | err(N*) | verdict |", "|---|---|---|---|---|---|---|---|"]
    for (c, N, aid) in sorted(rows, key=lambda k: (k[0], -k[1], aids.index(k[2]))):
        for (s, norm), (ns, en, v) in sorted(matches(out, rows[(c, N, aid)]["arm_id_raw"], c, N).items()):
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s |" % (c, N, LABEL.get(aid, aid), s, norm, ns, g(en), v))
    p = os.path.join(out, "md", "N2SF_REPORT.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("[n2sf_report] %s: %d arm rows, %d lines" % (p, len(rows), len(L)), flush=True)
    return 0
