"""t2_report.py -- Test 2 tables and the one-page report (DRAFT spec SPEC_test2_net_first_gate_20261125, sections 5-6).
Every number comes from t2_records.csv (and the training histories for the loss curves).  CPU only.
    python t2_report.py --run RUN
-> t2_by_band.csv, t2_reading.csv, TEST2_REPORT.md"""
import argparse
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import t2_core as C  # noqa: E402

NUM = ("q_k", "qhat", "qhat_t1", "norm_e", "norm_e_t1", "norm_e_prep", "r_zm_floor", "r_1", "r_10", "r_AA", "r_AA5",
       "r_lin", "r_lin_band")


def f3(x):
    return "nan" if not (isinstance(x, (int, float)) and math.isfinite(x)) else ("%.3g" % x)


def load(run):
    recs = C.read_csv(os.path.join(run, "t2_records.csv"))
    nets = [c[2:] for c in recs[0] if c.startswith("r_") and not c.endswith("_unproj")
            and c[2:] not in ("zm_floor", "1", "10", "AA", "AA5", "lin", "lin_band")]
    for r in recs:
        for c in list(r):
            if c in NUM or c.startswith(("r_", "rho_", "sav_")):
                r[c] = C.fnum(r[c])
    return recs, nets


def table(rows, net, sp, cases_or_bands, by):
    hd = ("| %s | n | r_net | rho_net | sav_net | r_net unproj | r_AA | r_AA5 | r_lin | r_1 | r_10 | qhat | zero-mean floor "
          "| frac r_net < r_AA | frac r_net < r_lin |" % by)
    out = [hd, "|" + "---|" * 15]
    for x in cases_or_bands:
        g = [r for r in rows if r["net"] == net and r["split"] == sp and r[by] == x
             and (r["case"] == "all" if by == "band" else r["band"] == "0.6-1")]
        if not g:
            continue
        r = g[0]
        out.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            x, r["n_records"], f3(r["r_net_median"]), f3(r["rho_net_median"]), f3(r["sav_net_median"]),
            f3(r["r_net_unproj_median"]), f3(r["r_AA_median"]), f3(r["r_AA5_median"]), f3(r["r_lin_median"]),
            f3(r["r_1_median"]), f3(r["r_10_median"]), f3(r["qhat_median"]), f3(r["r_zm_floor_median"]),
            f3(r["frac_net_lt_AA"]), f3(r["frac_net_lt_lin"])))
    return out


def history(run, net):
    p = os.path.join(run, "train", net, "history.csv")
    if not os.path.exists(p):
        return None
    h = C.read_csv(p)
    return dict(first=h[0], last=h[-1], n=len(h))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    a = p.parse_args(argv)
    recs, nets = load(a.run)
    cases = sorted({r["case"] for r in recs})
    rows = C.by_band(recs, nets, cases)
    C.write_csv(os.path.join(a.run, "t2_by_band.csv"), rows)
    rd = [C.reading(rows, n) for n in nets]
    rd = [x for x in rd if x is not None]
    C.write_csv(os.path.join(a.run, "t2_reading.csv"), rd)
    meta = {}
    mp = os.path.join(a.run, "run_meta.json")
    if os.path.exists(mp):
        meta = json.load(open(mp))
    L = ["# Test 2: the present network trained at the first gate-open iteration (DRAFT spec)", ""]
    L.append("Records: %d first gate-open (held-out %d = steps with n %% 5 == 0, fit %d). Networks: %s, each reported "
             "on its own (no pooling of seeds). Code commit %s. Wall %s s." % (
                 len(recs), sum(r["split"] == "held" for r in recs), sum(r["split"] == "fit" for r in recs),
                 ", ".join(nets), meta.get("commit", "?"), meta.get("wall_s", "?")))
    L.append("")
    L.append("Medians over the records of each row. r_net uses the run time's zero-mean projection of the output; "
             "'r_net unproj' without it; 'zero-mean floor' = |mean_f e|_S / |e|_S, the part no projected correction "
             "removes. r_AA ... r_10: Test 1's values on the SAME records (joined by case, N, step, k). rho = r qhat, "
             "sav = ln(1/r) / ln(1/qhat). Quartiles in t2_by_band.csv.")
    for n in nets:
        L += ["", "## Network %s" % n, ""]
        h = history(a.run, n)
        if h:
            L.append("Training: %d epochs; loss E (+ band) on FIT, first epoch %s, last %s; held-out projected loss E "
                     "(logged only, never used to choose) first %s, last %s." % (
                         h["n"], f3(C.fnum(h["first"]["train_lossE_with_band"])),
                         f3(C.fnum(h["last"]["train_lossE_with_band"])), f3(C.fnum(h["first"]["heldout_lossE_projected"])),
                         f3(C.fnum(h["last"]["heldout_lossE_projected"]))))
            L.append("")
        L += ["Held-out records, all cases, by band:", ""] + table(rows, n, "held", C.BANDS, "band")
        L += ["", "Held-out records, band 0.6-1, by case:", ""] + table(rows, n, "held", cases + ["all"], "case")
        L += ["", "FIT records (train side of the gap), all cases, by band:", ""] + table(rows, n, "fit", C.BANDS, "band")
    L += ["", "## Section 6 reading (held-out, band 0.6-1, all cases, medians; each network on its own)", "",
          "| network | n | r_net | r_AA (bar) | r_lin (linear ceiling) | zero-mean floor | frac r_net < r_AA | r_net <= r_AA "
          "| r_net <= r_lin | r_net on FIT | gap held/FIT | gap > 1.25 |", "|" + "---|" * 12]
    for x in rd:
        L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            x["net"], x["n"], f3(x["r_net"]), f3(x["r_AA"]), f3(x["r_lin"]), f3(x["r_zm_floor"]), f3(x["frac_net_lt_AA"]),
            "yes" if x["passes_bar"] else "no", "yes" if x["at_linear_ceiling"] else "no", f3(x["r_net_fit"]),
            f3(x["gap_held_over_fit"]), "yes" if x["gap_flag"] else "no"))
    with open(os.path.join(a.run, "TEST2_REPORT.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L[-(len(rd) + 2):]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
