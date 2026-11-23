"""test_v2_monitor.py -- v2_monitor on a synthetic log (test input only): weighted epoch means, the 100x dominance alert
fires when one weighted term exceeds 100x the others' sum and not otherwise.   python -B test_v2_monitor.py"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_monitor as M  # noqa: E402

rows = [dict(t=0, ep=0, skipped=0, L_E=1.0, L_band=1.0, L_pass=1.0, L_noharm=1e-11, L_reject=0.0),
        dict(t=1, ep=1, skipped=0, L_E=1.0, L_band=1.0, L_pass=1.0, L_noharm=1e-6, L_reject=0.0)]
tab = M.epoch_table(rows, dict(L_E=1.0, L_band=1.0, L_pass=1.0, L_noharm=2e10, L_reject=1.0))
ok = tab[0]["dominant"] == "" and tab[1]["dominant"] == "L_noharm" and abs(tab[1]["w_L_noharm"] - 2e4) < 1e-6
print("%s weighted epochs %s" % ("PASS" if ok else "FAIL", [(r["epoch"], r["dominant"]) for r in tab]))
print("%d failed" % (0 if ok else 1))
sys.exit(0 if ok else 1)
