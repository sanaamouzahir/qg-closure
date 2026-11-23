"""v2_pacc.py -- P_acc of the autonomous spec section 0 for ONE (case, N): on the steps that BOTH arms accept on their
first full-step attempt at the same dt from the same step (bn_classes.classify_solves_csv, classes F / M / S, the
census's own classifier), the mean of (HERM passes - HERMES passes - n_net c_n / c_p); n_net = the step's net calls
(HERMES hl_records_v2/step_costs.csv, the pricer's per-step attribution).  CSV only (no jax).
NOTE: 'the same u_n' is approximated by 'the same step index' -- after the first step where the trajectories differ the
states are close but not equal (both march the same N on the same window); reported with that caveat."""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BN = os.path.join(os.path.dirname(HERE), "nn2_inloop1", "benign_v1")
if BN not in sys.path:
    sys.path.insert(1, BN)


def pacc(herm_dir, hermes_dir, cn_over_cp, cc):
    import bn_classes as BC
    h = {s["step"]: s for s in BC.classify_solves_csv(os.path.join(herm_dir, "solves.csv"), cc)}
    m = {s["step"]: s for s in BC.classify_solves_csv(os.path.join(hermes_dir, "solves.csv"), cc)}
    nets = {}
    p = os.path.join(hermes_dir, "hl_records_v2", "step_costs.csv")
    if os.path.isfile(p):
        for r in csv.DictReader(open(p, newline="")):
            try:
                nets[int(r["step"])] = float(r.get("net_calls") or 0.0)
            except (TypeError, ValueError):
                pass
    acc = ("F", "M", "S")
    v = [h[n]["passes"] - m[n]["passes"] - nets.get(n, 0.0) * float(cn_over_cp)
         for n in h if n in m and h[n]["cls"] in acc and m[n]["cls"] in acc]
    return dict(P_acc=(sum(v) / len(v)) if v else None, n_steps_both_accept=len(v),
                net_calls_known=bool(nets), caveat="same step index, not identical u_n")
