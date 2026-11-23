"""test_v2_pacc.py -- v2_pacc on synthetic solves.csv / step_costs.csv (test input only) with the REAL bn_classes and the
REAL bn_config_v2 classes: P_acc = mean over steps both accept of (HERM passes - HERMES passes - net calls x c_n/c_p);
a step HERMES rejects (or HERM rejects) is excluded.   python -B test_v2_pacc.py"""
import csv
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_pacc as P  # noqa: E402

CFG = json.load(open(os.path.join(os.path.dirname(HERE), "nn2_inloop1", "benign_v1", "bn_config_v2.json")))


def solves(d, rows):
    os.makedirs(os.path.join(d, "hl_records_v2"), exist_ok=True)
    with open(os.path.join(d, "solves.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "step", "npass", "reason", "q_phi_list", "D_list", "floor", "nu"])
        w.writeheader()
        for st, n, why in rows:
            w.writerow(dict(kind="full", step=st, npass=n, reason=why, q_phi_list=json.dumps([None] + [0.5] * (n - 1)),
                            D_list=json.dumps([1.0] * n), floor=3e-10, nu=1.0))


root = tempfile.mkdtemp()
h, m = os.path.join(root, "h"), os.path.join(root, "m")
solves(h, [(5, 8, "theta"), (6, 12, "theta"), (7, 9, "pass_budget")])
solves(m, [(5, 6, "theta"), (6, 9, "theta"), (7, 5, "theta")])
with open(os.path.join(m, "hl_records_v2", "step_costs.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["run", "step", "net_calls"])
    w.writerows([["x", 5, 2], ["x", 6, 4], ["x", 7, 1]])
r = P.pacc(h, m, 0.25, CFG["classes_alt17"])
want = ((8 - 6 - 2 * 0.25) + (12 - 9 - 4 * 0.25)) / 2
ok = r["n_steps_both_accept"] == 2 and abs(r["P_acc"] - want) < 1e-12
print("%s P_acc %s (want %s, steps %d)" % ("PASS" if ok else "FAIL", r["P_acc"], want, r["n_steps_both_accept"]))
print("%d failed" % (0 if ok else 1))
sys.exit(0 if ok else 1)
