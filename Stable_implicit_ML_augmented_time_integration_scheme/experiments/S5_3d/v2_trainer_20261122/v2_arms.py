"""v2_arms.py -- CPU: the round-1 summaries of arms B-E against arm A (spec 5 kill rules, eq_arms.kill / rank, imported):
  rho_by_qbin   median rho (|e - c|_S / |e|_S, the SELECT validation net passes, val_rho_ep*.csv of the LAST epoch) per
                q bin (0.2-0.4, 0.4-0.6, 0.6-0.8, 0.8-0.95, > 0.95)
  rho_k3        median rho at pass k >= 3
  P_acc         the stage-D runs' P_acc (v2_runs_D.csv), mean over rungs weighted by the steps both arms accept
  S_eq, S_acc   v2_scores select's candidate of the arm's chosen checkpoint (selection.json)
    python -B v2_arms.py --arm X=<arm X RUN> [--arm Y=...] --out DIR   (arm A must be given)
-> arms_round1.csv (one row per arm) and arms_round1.json (kill per arm with its reason, the best two by S_eq then S_acc)"""
import argparse
import csv
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eqerr_20261122"))
import eq_arms as EA  # noqa: E402

QBINS = ((0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, float("inf")))


def qbin(q):
    for lo, hi in QBINS:
        if lo <= q < hi:
            return "%g-%g" % (lo, hi) if hi != float("inf") else ">%g" % lo
    return None


def rho_summary(train_dir):
    eps = sorted({int(os.path.basename(f)[10:13]) for f in glob.glob(os.path.join(train_dir, "val_rho_ep*_*.csv"))})
    if not eps:
        return None
    rows = []
    for f in glob.glob(os.path.join(train_dir, "val_rho_ep%03d_*.csv" % eps[-1])):
        rows += list(csv.DictReader(open(f, newline="")))
    by = {}
    for r in rows:
        b = qbin(float(r["q_gate"]))
        if b:
            by.setdefault(b, []).append(float(r["rho"]))
    k3 = [float(r["rho"]) for r in rows if int(r["k"]) >= 3]
    return dict(epoch=eps[-1], n=len(rows), rho_by_qbin={b: statistics.median(v) for b, v in by.items()},
                rho_k3=statistics.median(k3) if k3 else None)


def pacc_of(runs_csv):
    if not os.path.isfile(runs_csv):
        return None
    num = den = 0.0
    for r in csv.DictReader(open(runs_csv, newline="")):
        try:
            p, n = float(r["P_acc"]), float(r["n_steps_both_accept"])
        except (TypeError, ValueError, KeyError):
            continue
        num += p * n
        den += n
    return num / den if den else None


def summary(run, sel_json=None):
    tr = os.path.join(run, "train_r0")
    s = rho_summary(tr) or {}
    s["P_acc"] = pacc_of(os.path.join(run, "HL", "report", "v2_runs_D.csv"))
    sj = sel_json or os.path.join(run, "scores_D", "selection.json")
    if os.path.isfile(sj):
        ch = (json.load(open(sj)).get("chosen") or {})
        s.update(S_eq=ch.get("S_eq"), S_acc=ch.get("S_acc"))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="X=<RUN>")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    runs = dict(x.split("=", 1) for x in a.arm)
    if "A" not in runs:
        raise SystemExit("arm A (the reference) is required")
    S = {k: summary(v) for k, v in runs.items()}
    kill, rows = {}, []
    for k, s in S.items():
        try:
            kd, why = EA.kill(k, s, S["A"])
        except (KeyError, TypeError) as ex:
            kd, why = None, "not decidable: %s" % ex
        kill[k] = bool(kd)
        rows.append(dict(arm=k, killed=kd, why=why, S_eq=s.get("S_eq"), S_acc=s.get("S_acc"), P_acc=s.get("P_acc"),
                         rho_k3=s.get("rho_k3"), rho_by_qbin=json.dumps(s.get("rho_by_qbin")), n_rho=s.get("n")))
    best = EA.rank({k: (s.get("S_eq"), s.get("S_acc")) for k, s in S.items()}, kill)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "arms_round1.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "arms_round1.json"), "w") as fh:
        json.dump(dict(summaries=S, kill=kill, best_two=best, rule="eq_arms.kill / rank (spec 5)"), fh, indent=1,
                  default=str)
    print(json.dumps(dict(kill=kill, best_two=best), default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
