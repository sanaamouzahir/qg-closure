"""il2_select.py -- round 5: choose each variant's checkpoint on the TARGET metric (15 Nov rule after round 4: the loss
used for early stopping must measure what the round is judged on).  Stdlib only.
    python il2_select.py --run RUN --sel-runs "KHr_64:240 TGVL_64:195" --parent-zm DIR
Selection rungs are NOT the eval rungs (x1/3 of the base dt; eval reports x4, x2, x1, x1/2, x1/4), so the choice is not
made on the cells it is judged on.  Per checkpoint: score = geometric mean over the selection runs of
max(eps_scheme / eps_scheme_HERM, eps_rel_l2 / eps_rel_l2_HERM) (both norms: the goal needs both), same job, same rung;
a run that did not complete scores +inf.  Ties -> lower summed cost head.  Writes RUN/select/selection.csv and
RUN/eval_nets.txt: 'parent <zm>' + per variant '<name>_sel <zm of the chosen checkpoint>' and '<name>_last <zm of the
last checkpoint>'."""
import argparse
import csv
import glob
import json
import math
import os
import re


def summ(run, label, case, N, arm):
    p = os.path.join(run, "sel", label, "runs", case, "N%04d" % N, arm, "summary.json")
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sel-runs", required=True)
    ap.add_argument("--parent-zm", required=True)
    a = ap.parse_args()
    runs = [(x.split(":")[0], int(x.split(":")[1])) for x in a.sel_runs.split()]
    names = []
    with open(os.path.join(a.run, "variants.txt")) as fh:
        for ln in fh:
            p = ln.split()
            if p and not p[0].startswith("#"):
                names.append(p[0])
    herm = {r: summ(a.run, "HERM", r[0], r[1], "plain") for r in runs}
    rows, lines = [], ["parent %s" % a.parent_zm]
    for n in names:
        cks = sorted(glob.glob(os.path.join(a.run, "train", n + "_ep[0-9][0-9]", "DONE.json")))
        best, last = None, None
        for c in cks:
            with open(c) as fh:
                d = json.load(fh)
            lab = os.path.basename(os.path.dirname(c))
            ep = int(re.search(r"_ep(\d+)$", lab).group(1))
            ratios, cost, ok = [], 0.0, True
            for r in runs:
                s, h = summ(a.run, lab, r[0], r[1], "IL2"), herm[r]
                if not s or not h or not s.get("completed") or not s.get("err_T_scheme_norm") or not h.get("err_T_scheme_norm"):
                    ok = False
                    continue
                ratios.append(max(s["err_T_scheme_norm"] / h["err_T_scheme_norm"], s["err_T_rel_l2"] / h["err_T_rel_l2"]))
                cost += float(s["cost"]["cost_head"])
            score = math.exp(sum(math.log(x) for x in ratios) / len(ratios)) if ok and ratios else float("inf")
            rows.append(dict(variant=n, ckpt=lab, epoch_done=ep, score=score, ratios=" ".join("%.3f" % x for x in ratios),
                             cost_sum=cost, val_E=d.get("val"), zm=d["model_zm"]))
            if best is None or (score, cost) < (best[0], best[1]):
                best = (score, cost, d["model_zm"], lab)
            if last is None or ep > last[0]:
                last = (ep, d["model_zm"], lab)
        if best:
            lines.append("%s_sel %s" % (n, best[2]))
            rows.append(dict(variant=n, ckpt="CHOSEN " + best[3], epoch_done="", score=best[0], ratios="", cost_sum=best[1],
                             val_E="", zm=best[2]))
        if last:
            lines.append("%s_last %s" % (n, last[1]))
    os.makedirs(os.path.join(a.run, "select"), exist_ok=True)
    with open(os.path.join(a.run, "select", "selection.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["variant", "ckpt", "epoch_done", "score", "ratios", "cost_sum", "val_E", "zm"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.run, "eval_nets.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("il2_select: %d checkpoints scored; eval nets:\n%s" % (
        len([r for r in rows if not str(r["ckpt"]).startswith("CHOSEN")]), "\n".join(lines)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
