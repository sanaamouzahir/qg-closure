"""test_v2_eval_dirs.py -- v2_eval.run_dir over attempt folders (REAL hl_driver.run_folder / hl_job.nof_accept): an
interrupted attempt (no summary) and a complete one (rc 6) -> the complete one; only incomplete -> the latest; the plain
layout unchanged.   python -B test_v2_eval_dirs.py"""
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_eval as VE  # noqa: E402
import hl_driver as D  # noqa: E402

hl = tempfile.mkdtemp()
plain = VE.run_dir(hl, "runs_D", "ep001", "TGVk0p2_64", 184)
a1 = D.run_folder(os.path.join(hl, "runs_D", "ep001", "a1_0_1"), VE.ARM, "TGVk0p2_64", 184)
a2 = D.run_folder(os.path.join(hl, "runs_D", "ep001", "a2_0_2"), VE.ARM, "TGVk0p2_64", 184)
os.makedirs(a1)
os.makedirs(a2)
only_bad = VE.run_dir(hl, "runs_D", "ep001", "TGVk0p2_64", 184)
json.dump(dict(rc=6), open(os.path.join(a1, "summary.json"), "w"))
good = VE.run_dir(hl, "runs_D", "ep001", "TGVk0p2_64", 184)
ok = plain == D.run_folder(os.path.join(hl, "runs_D", "ep001"), VE.ARM, "TGVk0p2_64", 184) and only_bad == a2 and good == a1
print("%s run_dir: plain layout, latest when none complete, the complete attempt otherwise" % ("PASS" if ok else "FAIL"))
print("%d failed" % (0 if ok else 1))
sys.exit(0 if ok else 1)
