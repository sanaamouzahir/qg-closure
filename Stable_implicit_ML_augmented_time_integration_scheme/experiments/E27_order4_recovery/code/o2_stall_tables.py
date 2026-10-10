"""E27 lane O2: tables of the weak-heater floor replays (o2_stall.py entries).  Usage: python o2_stall_tables.py ENTRIES OUT.md"""
import glob
import json
import os
import sys


def fe(x):
    return "—" if x is None else "%.2e" % x


def main(d, outp):
    L = ["# Weak-heater Newton floor (20× step 122, 10× step 198): replay diagnostics", "",
         "Cell: weak heater 128³ (Δx = 1/128), linear reconstruction weights, running weight set, E26 arm g (items 1+3+5, "
         "τ_in 3e-2), E25 guard with band, deterministic XLA ops. The failing step is replayed from the saved history, "
         "one change per arm. Per pass: true |G|/|G0|, Newton update |δ_k| (scheme norm), contraction |G_k|/|G_{k−1}|, "
         "GCRO claimed vs true linear residual. Per Newton iterate: positivity-limiter faces (count, newly limited, "
         "released vs the previous iterate) and HLLC selection-code changes per axis (cell-centred indicator).", ""]
    for p in sorted(glob.glob(os.path.join(d, "*.json"))):
        rec = json.load(open(p))
        eid, r = rec["entry_id"], rec["row"]
        L.append("## %s — %s" % (eid.replace("|", " / "), r.get("status")))
        s = r.get("step") or r.get("step_target") or {}
        if eid.startswith("SAVE"):
            L.append("march: %s steps, failed at %s, clauses %s; saved %s" % (r.get("n_steps"), r.get("failed_at"),
                                                                             r.get("clauses"), r.get("saved")))
        if not s:
            L.append("(no step record) %s" % (r.get("error") or ""))
            continue
        g = s.get("G_norms_true") or []
        g0 = s.get("G0") or (g[0] if g else None)
        L.append("step %s: %s, passes %s, |G0| %s, floor/G0 %s, f %s (+%s diagnostic), wall %s s, error %s" % (
            s.get("j"), s.get("stop_fired"), s.get("passes"), fe(g0), fe(s.get("floor_over_G0")), s.get("n_f"),
            s.get("n_f_diag"), "%.1f" % (s.get("wall_s") or 0), fe(s.get("err"))))
        L += ["", "| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |",
              "|---|---|---|---|---|---|---|---|"]
        gc = r.get("gcro") or r.get("gcro_target") or []
        dd = s.get("d_per_pass") or []
        for k in range(1, len(g)):
            c = gc[k - 1] if k - 1 < len(gc) else {}
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
                k, fe(g[k] / g0 if g0 else None), fe(g[k] / g[k - 1] if g[k - 1] else None),
                fe(dd[k - 1] if k - 1 < len(dd) else None), fe(c.get("claimed_rel")), fe(c.get("true_rel")),
                c.get("new"), c.get("kept_in")))
        it = r.get("iters") or r.get("iters_target") or []
        if it:
            L += ["", "| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |",
                  "|---|---|---|---|---|"]
            for x in it:
                L.append("| %d | %s | %s | %s | %s |" % (x["k"], x.get("lim_count"), x.get("lim_new", "—"),
                                                      x.get("lim_released", "—"), x.get("hllc_code_changes_per_axis", "—")))
        L.append("")
    open(outp, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("wrote", outp)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
