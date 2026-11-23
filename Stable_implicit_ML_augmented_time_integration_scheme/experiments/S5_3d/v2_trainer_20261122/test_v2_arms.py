"""test_v2_arms.py -- v2_arms on synthetic arm folders (test input only) with the REAL eq_arms.kill / rank: arm B whose
median rho is below A's in one q bin survives, arm E whose P_acc is not above A's is killed, the best two by S_eq.
    python -B test_v2_arms.py"""
import csv
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_arms as VA  # noqa: E402


def arm(root, name, rhos, pacc, seq, sacc):
    r = os.path.join(root, name)
    os.makedirs(os.path.join(r, "train_r0"))
    os.makedirs(os.path.join(r, "HL", "report"))
    os.makedirs(os.path.join(r, "scores_D"))
    with open(os.path.join(r, "train_r0", "val_rho_ep001_0.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rid", "k", "q_gate", "rho", "head"])
        w.writeheader()
        for i, (q, k, rho) in enumerate(rhos):
            w.writerow(dict(rid=i, k=k, q_gate=q, rho=rho, head=""))
    with open(os.path.join(r, "HL", "report", "v2_runs_D.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["N", "P_acc", "n_steps_both_accept"])
        w.writeheader()
        w.writerow(dict(N=184, P_acc=pacc, n_steps_both_accept=10))
    json.dump(dict(chosen=dict(S_eq=seq, S_acc=sacc)), open(os.path.join(r, "scores_D", "selection.json"), "w"))
    return "%s=%s" % (name, r)


d = tempfile.mkdtemp()
a = [arm(d, "A", [(0.5, 2, 0.6), (0.9, 3, 0.9)], 0.1, 1.10, 1.05),
     arm(d, "B", [(0.5, 2, 0.4), (0.9, 3, 0.95)], 0.2, 1.00, 1.00),
     arm(d, "E", [(0.5, 2, 0.5), (0.9, 3, 0.8)], 0.05, 0.95, 0.90)]
VA.main(sum([["--arm", x] for x in a], []) + ["--out", d])
res = json.load(open(os.path.join(d, "arms_round1.json")))
ok = res["kill"] == {"A": False, "B": False, "E": True} and res["best_two"] == ["B", "A"]
print("%s kill %s best %s" % ("PASS" if ok else "FAIL", res["kill"], res["best_two"]))
print("%d failed" % (0 if ok else 1))
sys.exit(0 if ok else 1)
