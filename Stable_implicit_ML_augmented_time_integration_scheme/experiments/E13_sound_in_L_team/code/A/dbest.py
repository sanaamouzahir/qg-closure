"""E13 PART_A: distance of each arm's one-step answer (predictor tau_P 1e-3) from the answer with the smallest
|G_true|/|G0| (whatever its level), in units of that cell's one-step error e1 (mean over predictors of the arm R1).
Also each arm's e1 relative to R1's.  Usage: python dbest.py [cells]  (reads results/A/pred)."""
import glob
import json
import os
import sys

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "A", "pred")
cl = sys.argv[1].split(",") if len(sys.argv) > 1 else [os.path.basename(f)[:-5] for f in sorted(glob.glob(os.path.join(R, "*.json")))]
for c in cl:
    d = json.load(open(os.path.join(R, c + ".json")))
    un_ref = np.load(os.path.join(R, c + "__ref.npy"))
    A = d["arms"]
    best = min(A, key=lambda a: A[a]["runs"]["tauP1e-3"]["Gtrue_over_G0"] or 1e9)
    ub = np.load(os.path.join(R, "%s__%s__tauP1e-3.npy" % (c, best)))
    e1 = A["R1"]["e1"]
    errR1 = A["R1"]["runs"]["tauP1e-3"]["err_rel_step"]
    u1 = np.load(os.path.join(R, "%s__R1__tauP1e-3.npy" % c))
    dstep = np.linalg.norm(u1 - ub) / (errR1 if errR1 else 1)
    print("%s: best = %s (|G_true|/|G0| = %.1e)" % (c, best, A[best]["runs"]["tauP1e-3"]["Gtrue_over_G0"]))
    for a in A:
        u = np.load(os.path.join(R, "%s__%s__tauP1e-3.npy" % (c, a)))
        # distances relative to the step change: |u_a - u_b| / |u_ref - u_n|; err_rel_step is |u - u_ref| / |u_ref - u_n|
        # so d/e1 = (|u_a - u_best| / |u_R1 - u_ref|)
        dab = np.linalg.norm(u - ub) / np.linalg.norm(u1 - ub) * (np.linalg.norm(u1 - ub) / 1.0)
        print("   %-7s e1 %.3e  e1/e1(R1) %.3f  |u - u_best| / |u_R1 - u_ref| = %.3e  G_true/G0 %.1e" % (
            a, A[a]["e1"] or -1, (A[a]["e1"] or 0) / e1, np.linalg.norm(u - ub) / np.linalg.norm(u1 - un_ref),
            A[a]["runs"]["tauP1e-3"]["Gtrue_over_G0"] or -1))
