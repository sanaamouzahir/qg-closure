"""Build e31_run_x3v2.py = e31_run_x3.py as DEPLOYED on ORCD (sha256 151f52a4...) with ONE dependency fix: the WINS
arms module is imported under a versioned name (code/WINS/wins_arms_x3v2.py), and its sha is recorded in every
entry that uses it.  The deployed e31_run_x3.py and WINS/wins_arms.py are never edited in place (L017).

Crash (job 26002024, e31_X3e1, 2026-10-16): OURS|H1_128|x450|base+e36+e1f001 -> AssertionError at e31_run_x3.py:2711
(opts ['e36', 'e1f001'] not in the allowed set).  Root cause: a PARTIAL DEPLOY, not a typo and not a missing token.
  - e31_run_x3.py@151f52a4 lists e1f001 / e1f0001 in WINS_ARMS (line 2655), so it routes them to
    WINS.split_opts and expects that call to remove them from opts.
  - The X3/X4 combined deploy of 2026-10-15 ~18:00 deliberately did NOT touch code/WINS/ (WINS chain 25915687 was
    live and imports it).  So ORCD kept WINS/wins_arms.py@81ec955a (the WINS deploy of 2026-10-14 23:40), whose ARMS
    has no e1f001 / e1f0001.  The local copy (c008bbdd, commit 9a891bb4) has them.
  - Old split_opts leaves e1f001 in opts, and the runner's allowed-set assert at :2711 fires.  The first 14 cells
    (e1f1 / e1f03) ran correctly: both module versions treat those tokens identically.
  - The pre-launch "dry parse" called e31_run_x3.parse() only (kind / case / M / mode), never the option path, and
    ran on the laptop, whose wins_arms.py was already new.  Reproduced locally: code/preflight_queue.py with the
    81ec955a module injected gives exactly the ORCD assertion (report/TOLLADDER_WINS_20261016.md section 1).

Changes (nothing else; with no WINS token the statements are those of e31_run_x3.py@151f52a4):
  1. header docstring (this build's provenance);
  2. `import wins_arms as WINS` -> `import wins_arms_x3v2 as WINS` (byte copy of wins_arms.py@c008bbdd under a name
     no live job reads);
  3. row["wins"] also records the WINS module file name and sha256 (the 26002024 entries could not show which
     module version ran them).
Run:  python build_runner_x3v2.py   -> writes code/e31_run_x3v2.py (LF), prints its sha256
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "e31_run_x3.py")
SRC_SHA = "151f52a4621917a3079148b518e9149f6d180eb9fa30a5225bff98e254250983"
WSRC = os.path.join(HERE, "WINS", "wins_arms.py")
WSRC_SHA = "c008bbdd16db27b7a5f9394a16a4f79bad8c85876ada379129810a30a9fcd49a"
OUT = os.path.join(HERE, "e31_run_x3v2.py")
WOUT = os.path.join(HERE, "WINS", "wins_arms_x3v2.py")

HEADER = '''"""VERSIONED COPY e31_run_x3v2.py (E31 lane R, built by code/build_runner_x3v2.py on 2026-10-16):
e31_run_x3.py as deployed on ORCD (sha256 151f52a4...) with the WINS arms module imported as
code/WINS/wins_arms_x3v2.py (byte copy of wins_arms.py@c008bbdd, which knows +e1f001 / +e1f0001) and its sha
recorded in row["wins"].  Fixes the 26002024 crash (ORCD kept wins_arms.py@81ec955a, which lacks the X3 item-4
tokens).  Run through e31_job_x3e1_v2.slurm, which runs code/preflight_queue.py on the deployed bytes first.
Differs from e31_run_x3.py@151f52a4 ONLY in the places marked "[x3v2]".
"""
'''

EDITS = [
    ('        import wins_arms as WINS\n',
     '        import wins_arms_x3v2 as WINS                 # [x3v2] versioned name: ORCD wins_arms.py is 81ec955a\n'),
    ('    if wins_info is not None:\n        row["wins"] = wins_info\n',
     '    if wins_info is not None:\n'
     '        row["wins"] = dict(wins_info, wins_module=os.path.basename(WINS.__file__),   # [x3v2] provenance\n'
     '                           wins_module_sha256=sha_file(WINS.__file__))\n'),
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    src = open(SRC, "rb").read()
    assert sha(src) == SRC_SHA, ("e31_run_x3.py is not the deployed 151f52a4", sha(src))
    assert b"\r" not in src
    w = open(WSRC, "rb").read()
    assert sha(w) == WSRC_SHA, ("WINS/wins_arms.py is not c008bbdd", sha(w))
    t = src.decode("utf-8")
    for old, new in EDITS:
        assert t.count(old) == 1, ("edit anchor not unique / missing", old[:80], t.count(old))
        t = t.replace(old, new)
    assert t.startswith('"""')
    t = HEADER + t
    # the WINS module must be in scope at the row assembly: it is bound in run_entry, same function (checked)
    i_imp, i_row = t.index("import wins_arms_x3v2 as WINS"), t.index("wins_module_sha256=sha_file(WINS.__file__)")
    i_def = t.rfind("\ndef run_entry(", 0, i_imp)
    assert i_def > 0 and t.find("\ndef ", i_imp, i_row) < 0, "WINS not bound in the same function as the row assembly"
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(t)
    with open(WOUT, "wb") as fh:
        fh.write(w)
    print("wrote %s sha256 %s" % (OUT, sha(open(OUT, "rb").read())))
    print("wrote %s sha256 %s" % (WOUT, sha(open(WOUT, "rb").read())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
