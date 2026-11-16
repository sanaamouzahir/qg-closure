"""per_case_piece_table.py -- one table per (flow, dt): rows HERM, the round-4 champion ('parent') and each round-5 net
at its SELECTED checkpoint (<v>_sel), from the per-solve records (solves.csv) and summary.json of each eval run.
Stdlib only.   python per_case_piece_table.py --run RUN [--nets "HERM parent b16x16_sel b8x64_sel b8x16c_sel"]
Per piece type (h/dt = 1, 1/2, 1/4, 1/8, 1/16): solves attempted / accepted (ok) / rejected (not ok), total Picard passes,
mean and max passes per solve.  Pass-cap hits = solves whose reason names the pass cap.  Identities checked per run:
attempted = accepted + rejected per type, and attempted(h/2) = 2 x rejected(h) (each rejected solve spawns two halves).
Writes RUN/report/per_case_piece_table.csv and prints the tables + an IDENTITY line per run."""
import argparse
import csv
import glob
import json
import os

TYPES = (1.0, 0.5, 0.25, 0.125, 0.0625)
TNAME = {1.0: "dt", 0.5: "dt/2", 0.25: "dt/4", 0.125: "dt/8", 0.0625: "dt/16"}


def tkey(x):
    x = float(x)
    for t in TYPES:
        if abs(x - t) < 1e-9:
            return t
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--nets", default="HERM parent b16x16_sel b8x64_sel b8x16c_sel")
    a = ap.parse_args()
    nets = a.nets.split()
    rows, bad = [], []
    cases = sorted({(p.split(os.sep)[-3], int(p.split(os.sep)[-2][1:])) for p in
                    glob.glob(os.path.join(a.run, "eval", "HERM", "runs", "*", "N*", "plain"))})
    for case, N in cases:
        H = None
        for net in nets:
            arm = "plain" if net == "HERM" else "IL2"
            d = os.path.join(a.run, "eval", net, "runs", case, "N%04d" % N, arm)
            sp = os.path.join(d, "summary.json")
            if not os.path.isfile(sp):
                rows.append(dict(flow=case, N=N, net=net, finished=False, note="no summary"))
                continue
            with open(sp) as fh:
                s = json.load(fh)
            st = {}
            caps = 0
            with open(os.path.join(d, "solves.csv")) as fh:
                for r in csv.DictReader(fh):
                    t = tkey(r["h_over_dt"]) if r["h_over_dt"] not in ("", None) else 1.0
                    e = st.setdefault(t, dict(att=0, acc=0, rej=0, passes=0, maxp=0))
                    e["att"] += 1
                    ok = r["ok"] in ("True", "1", "true")
                    e["acc" if ok else "rej"] += 1
                    n = int(float(r["npass"] or 0))
                    e["passes"] += n
                    e["maxp"] = max(e["maxp"], n)
                    if "cap" in (r.get("reason") or "").lower():
                        caps += 1
            for t, e in st.items():
                if e["att"] != e["acc"] + e["rej"]:
                    bad.append("%s %s N%d type %s: att %d != acc %d + rej %d" % (net, case, N, t, e["att"], e["acc"], e["rej"]))
                ch = st.get(t / 2.0, dict(att=0))["att"]
                if ch != 2 * e["rej"]:
                    bad.append("%s %s N%d: attempted(%s) %d != 2 x rejected(%s) %d" % (net, case, N, TNAME.get(t / 2, t / 2),
                                                                                      ch, TNAME.get(t, t), e["rej"]))
            c = s["cost"]["cost_head"]
            dt = s.get("dt")
            if dt is None:
                try:
                    with open(os.path.join(d, "row.json")) as fh:
                        dt = json.load(fh).get("dt")
                except (OSError, ValueError):
                    dt = ""
            if net == "HERM":
                H = s
            row = dict(flow=case, N=N, dt=dt, net=net, finished=bool(s.get("completed")),
                       cost_feq=round(c, 1), cost_vs_HERM=round(c / H["cost"]["cost_head"], 3) if H else "",
                       eps_scheme=s["err_T_scheme_norm"], eps_scheme_vs_HERM=round(s["err_T_scheme_norm"] / H["err_T_scheme_norm"], 3) if H else "",
                       eps_rel_l2=s["err_T_rel_l2"], eps_rel_vs_HERM=round(s["err_T_rel_l2"] / H["err_T_rel_l2"], 3) if H else "",
                       pass_cap_hits=caps)
            for t in TYPES:
                e = st.get(t, dict(att=0, acc=0, rej=0, passes=0, maxp=0))
                n = TNAME[t].replace("/", "_")
                row.update({"%s_att" % n: e["att"], "%s_acc" % n: e["acc"], "%s_rej" % n: e["rej"],
                            "%s_passes" % n: e["passes"], "%s_mean" % n: round(e["passes"] / e["att"], 2) if e["att"] else "",
                            "%s_max" % n: e["maxp"]})
            rows.append(row)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    out = os.path.join(a.run, "report", "per_case_piece_table.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    for case in sorted({r["flow"] for r in rows}):
        for N in sorted({r["N"] for r in rows if r["flow"] == case}):
            R = [r for r in rows if r["flow"] == case and r["N"] == N]
            print("\n## %s N %d  dt %s" % (case, N, R[0].get("dt")))
            print("net | cost (/HERM) | eps scheme (/HERM) | eps rel-l2 (/HERM) | " +
                  " | ".join("%s att/acc/rej pas mean max" % TNAME[t] for t in TYPES) + " | caps | done")
            for r in R:
                if "cost_feq" not in r:
                    print("%s | %s" % (r["net"], r.get("note")))
                    continue
                cells = []
                for t in TYPES:
                    n = TNAME[t].replace("/", "_")
                    cells.append("%d/%d/%d %d %s %d" % (r[n + "_att"], r[n + "_acc"], r[n + "_rej"], r[n + "_passes"],
                                                       r[n + "_mean"] if r[n + "_mean"] != "" else "-", r[n + "_max"]))
                print("%s | %.0f (%s) | %.3e (%s) | %.3e (%s) | %s | %d | %s" % (
                    r["net"], r["cost_feq"], r["cost_vs_HERM"], r["eps_scheme"], r["eps_scheme_vs_HERM"], r["eps_rel_l2"],
                    r["eps_rel_vs_HERM"], " | ".join(cells), r["pass_cap_hits"], r["finished"]))
    print("\nIDENTITY: %s" % ("all hold (attempted = accepted + rejected per type; attempted(h/2) = 2 x rejected(h))"
                              if not bad else "%d MISMATCHES:\n  " % len(bad) + "\n  ".join(bad)))
    print("CSV: %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
