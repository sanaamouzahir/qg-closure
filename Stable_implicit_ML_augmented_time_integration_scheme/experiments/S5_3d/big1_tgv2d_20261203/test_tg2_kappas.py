"""test_tg2_kappas.py -- tg2_job --kappas (the train / validation split into two jobs, 3 Dec): through the REAL config
(tg2_config.json) and the real mode_of; parse + select_kappas as main() applies them.  Pure (no jax, no GPU)."""
import os
import sys

K = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, K)
import tg2_job as J  # noqa: E402

cfg = J.LJ.load_cfg(os.path.join(K, "tg2_config.json"))
full = J.mode_of(cfg, "full", 64)
ok = True
A = J.select_kappas(full, J.parse(["all", "--run", "/tmp/x", "--mode", "full", "--kappas", "0.2,0.317,0.8"]).kappas)
Bv = J.select_kappas(full, "0.252,0.4")
print("full", full["kappas"], "A", A["kappas"], "B", Bv["kappas"])
ok &= A["kappas"] == [0.2, 0.317, 0.8] and Bv["kappas"] == [0.252, 0.4] and sorted(A["kappas"] + Bv["kappas"]) == sorted(full["kappas"])
ok &= A["rungs"] == full["rungs"] and A["max_steps"] == full["max_steps"] and J.select_kappas(full, "") is full
for bad, mode in (("0.3", "full"), ("0.2,0.2", "full"), ("0.2", "smoke")):
    try:
        J.select_kappas(J.mode_of(cfg, mode, 64), bad)
        ok = False
        print("accepted", bad, mode)
    except SystemExit as ex:
        print("refused", bad, mode, ex)
J.MODE["kappas"] = list(A["kappas"])
labs = [l for l, _ in J._grid_cases(64)]
print("labels A", labs)
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
