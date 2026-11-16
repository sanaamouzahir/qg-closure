"""wp_report5b.py -- wp_report5.py (unchanged) + the fix of wp_report4's read wrapper (job 29379375, 16 Nov).
wp_report4 replaced wp_solvek.read(d, name="solves_k") by repaired(d, name) WITHOUT the default, so wp_report's HERM /
HERMES path (SK.read(d)) raised TypeError and the report never ran.  Here the wrapper gets the original default back;
repaired() itself is unchanged (a non-'N...' name returns the records as read).  Commands as wp_report.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wp_report5 as W5  # noqa: E402  (installs report2..5 on wp_report)
import wp_report4 as W4  # noqa: E402
import wp_solvek as SK  # noqa: E402


def read(d, name="solves_k"):
    return W4.repaired(d, name)


SK.read = read

if __name__ == "__main__":
    sys.exit(W5.main())
