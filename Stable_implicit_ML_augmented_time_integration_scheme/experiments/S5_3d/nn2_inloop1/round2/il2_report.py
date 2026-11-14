"""il2_report.py -- round-2 tables, one row per (net, flow); nothing pooled.  Stdlib only.
    python il2_report.py --run RUN --out OUT
Reads RUN/variants.txt, RUN/train/<name>/DONE.json, RUN/train/models/<name>/il2_groups.json and every solver run's
summary.json under RUN/eval/<name>/runs/<case>/N<NNNN>/IL2/.  Writes OUT/solver.csv + OUT/solver.md (cost, accuracy and
acceptance per net and flow, the warm parent 'parent' first), OUT/train.csv (selection values) and OUT/groups.csv
(projected selection loss per group: case x member x pass bucket x source, parent vs best)."""
import argparse
import csv
import glob
import json
import os

COLS = ("net", "case", "N", "rc", "cost_head", "cost_total", "C_nn_arith_in_cost", "net_forward_wall_s", "err_T_scheme_norm", "err_T_rel_l2", "full_attempts",
        "full_accepted", "full_reject_reasons", "steps_fell_back", "pieces", "pieces_ok", "pieces_failed", "depth_hist",
        "passes_total", "passes_full_per_step", "net_calls_full", "net_calls_pieces", "q_phi_full_median",
        "q_D_full_median", "q_D_full_max", "wall_steps_s_shared_gpu", "peak_gpu_bytes")


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def solver_rows(run, names):
    rows = []
    for name in names:
        for f in sorted(glob.glob(os.path.join(run, "eval", name, "runs", "*", "N*", "IL2", "summary.json"))):
            with open(f) as fh:
                s = json.load(fh)
            rows.append(dict(net=name, case=s.get("case"), N=s.get("N"), rc=s.get("rc"),
                             cost_head=g(s, "cost", "cost_head"), cost_total=g(s, "cost", "cost_total"),
                             C_nn_arith_in_cost=g(s, "cost", "C_nn_arith"), net_forward_wall_s=s.get("net_forward_s"),
                             err_T_scheme_norm=s.get("err_T_scheme_norm"), err_T_rel_l2=s.get("err_T_rel_l2"),
                             full_attempts=s.get("n_full_attempts"),
                             full_accepted=(s.get("n_full_attempts") or 0) - (s.get("full_attempts_rejected") or 0),
                             full_reject_reasons=json.dumps(s.get("full_attempt_reject_reasons")),
                             steps_fell_back=s.get("steps_fell_back"), pieces=s.get("n_pieces"),
                             pieces_ok=s.get("pieces_ok"), pieces_failed=s.get("pieces_failed"),
                             depth_hist=json.dumps(s.get("piece_depth_hist")), passes_total=s.get("passes_total"),
                             passes_full_per_step=s.get("passes_full_per_step"), net_calls_full=s.get("net_calls_full"),
                             net_calls_pieces=s.get("net_calls_pieces"),
                             q_phi_full_median=g(s, "rates_full", "q_phi", "median"),
                             q_D_full_median=g(s, "rates_full", "q_D", "median"),
                             q_D_full_max=g(s, "rates_full", "q_D", "max"), wall_steps_s_shared_gpu=s.get("wall_steps_s"),
                             peak_gpu_bytes=g(s, "peak_memory", "peak_bytes_in_use")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    var = []
    with open(os.path.join(a.run, "variants.txt")) as fh:
        for ln in fh:
            p = ln.split()
            if p and not p[0].startswith("#"):
                var.append(p)
    names = ["parent"] + [p[0] for p in var]
    rows = solver_rows(a.run, names)
    with open(os.path.join(a.out, "solver.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "solver.md"), "w") as fh:
        for case in sorted({r["case"] for r in rows}):
            fh.write("\n## %s\n\n| %s |\n|%s\n" % (case, " | ".join(COLS), "---|" * len(COLS)))
            for r in [r for r in rows if r["case"] == case]:
                fh.write("| %s |\n" % " | ".join("%.4g" % v if isinstance(v, float) else str(v) for v in
                                                 (r[c] for c in COLS)))
    tr, gr = [], []
    for p in var:
        name = p[0]
        dj = os.path.join(a.run, "train", name, "DONE.json")
        d = json.load(open(dj)) if os.path.exists(dj) else {}
        tr.append(dict(net=name, wrule=p[1], select=p[2], lr=p[3], epochs=p[4], seed=p[5], done=bool(d),
                       best_val=d.get("best_val"), best_epoch=d.get("best_epoch"),
                       parent_val_epoch0=d.get("parent_val_epoch0"), zero_net_val=d.get("zero_net_val"),
                       sha_zm=d.get("weights_sha256_zm")))
        gj = os.path.join(a.run, "train", "models", name, "il2_groups.json")
        if os.path.exists(gj):
            G = json.load(open(gj))
            for k in sorted(G["best"]):
                gr.append(dict(net=name, group=k, n=G["best"][k]["n"], parent=g(G, "parent", k, "val"),
                               best=G["best"][k]["val"]))
    for fn, rs in (("train.csv", tr), ("groups.csv", gr)):
        with open(os.path.join(a.out, fn), "w", newline="") as fh:
            if rs:
                w = csv.DictWriter(fh, fieldnames=list(rs[0]))
                w.writeheader()
                w.writerows(rs)
    print("il2_report: %d solver rows, %d variants, %d group rows -> %s" % (len(rows), len(tr), len(gr), a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
