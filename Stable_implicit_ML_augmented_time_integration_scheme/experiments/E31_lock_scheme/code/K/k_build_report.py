"""Build report/stage0_K.md = stage0_K_head.md (RECHECK_TABLE <- k_recheck.py) + k_report.py.  python k_build_report.py"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(os.path.dirname(HERE))
env = dict(os.environ, PYTHONIOENCODING="utf-8")


def run(name):
    return subprocess.run([sys.executable, os.path.join(HERE, name)], capture_output=True, text=True, encoding="utf-8",
                          env=env, check=True).stdout


head = open(os.path.join(HERE, "stage0_K_head.md"), encoding="utf-8").read()
out = head.replace("RECHECK_TABLE", run("k_recheck.py").strip()) + "\n" + run("k_report.py")
open(os.path.join(E31, "report", "stage0_K.md"), "w", encoding="utf-8", newline="\n").write(out)
print("written report/stage0_K.md (%d lines)" % out.count("\n"))
