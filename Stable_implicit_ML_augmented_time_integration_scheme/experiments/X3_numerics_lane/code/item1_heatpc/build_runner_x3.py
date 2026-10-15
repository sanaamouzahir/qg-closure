"""Rebuild the VERSIONED runner E31/code/e31_run_x3.py from the committed E31/code/e31_run.py (git HEAD blob, not the
working copy): the header paragraph + the +pslog token in X3_ARMS, nothing else.  Run again whenever e31_run.py changes
at HEAD (e.g. an X4 coefficient fix), then rerun check_parse_x3.py and the identity check (PERSTEP_LOGGING_OK).
    python build_runner_x3.py            -> writes e31_run_x3.py, prints the HEAD commit, both sha256 and the diff size
"""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31C = os.path.abspath(os.path.join(HERE, "..", "..", "..", "E31_lock_scheme", "code"))
OLD_X3 = ('X3_ARMS = ("mgpc", "chebpc", "mgpcp")   # X3 item 1 (X3_numerics_lane/code/item1_heatpc/x3_heatpc.py), '
          'OFF by default\n')
NEW_X3 = ('X3_ARMS = ("mgpc", "chebpc", "mgpcp", "pslog")   # X3 item 1 (X3_numerics_lane/code/item1_heatpc/x3_heatpc.py), '
          'OFF\n# by default; +pslog = the production Jacobi arm with the per-step operator-count record only (X3 per-step '
          'logging)\n')
HEAD0 = '"""E31 Stage-0 runner (lane R; ORDERS "Shared infrastructure"): '


def main():
    commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", "e31_run.py"], cwd=E31C, capture_output=True,
                            text=True, check=True).stdout.strip()
    src = subprocess.run(["git", "show", "HEAD:./e31_run.py"], cwd=E31C, capture_output=True, check=True).stdout
    s = src.decode("utf-8")
    assert "\r" not in s and s.count(OLD_X3) == 1 and s.count(HEAD0) == 1, "e31_run.py layout changed: update the builder"
    sha_src = hashlib.sha256(src).hexdigest()
    hdr = ('"""VERSIONED COPY e31_run_x3.py (X3 lane, built by X3_numerics_lane/code/item1_heatpc/build_runner_x3.py):\n'
           'e31_run.py at commit %s (sha256 %s...) + the +pslog token (X3_ARMS).  Deployed under its own name so live\n'
           'chains reading e31_run.py never see a swapped runner; the X3 / X4 cells run it through e31_job_x3.slurm.\n'
           'Differs from e31_run.py@%s ONLY in this header paragraph and the X3_ARMS line.\n\n' % (commit, sha_src[:8], commit))
    out = s.replace(OLD_X3, NEW_X3).replace(HEAD0, hdr + HEAD0[3:])
    p = os.path.join(E31C, "e31_run_x3.py")
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out)
    print("built %s from e31_run.py@%s sha256 %s -> sha256 %s" % (p, commit, sha_src,
                                                                hashlib.sha256(out.encode()).hexdigest()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
