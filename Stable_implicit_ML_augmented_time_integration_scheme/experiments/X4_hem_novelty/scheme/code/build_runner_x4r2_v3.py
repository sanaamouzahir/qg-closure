"""Build the VERSIONED runner E31/code/e31_run_x4r2_v3.py (production-form rHEM2 + EVERY step attempt recorded,
round-1 verdict STOP 2026-10-17) from the COMMITTED and DEPLOYED e31_run_x4r2.py (git HEAD blob, sha256 4387a0d5...;
imported by jobs 26097951 / 26101337, so it is never edited): the header paragraph, the kind 'RHEMP3' in parse(), and
ONE early dispatch in run_entry (kind RHEMP3 -> X4_hem_novelty/scheme/code/x4_re31_v3.run_entry, imported only for
that kind).  Every other kind, RHEM and RHEMP included, executes the same statements as e31_run_x4r2.py.  No chain
script, queue or payload is produced here (the re-run waits for Sanaa's rulings).
    python -I build_runner_x4r2_v3.py      -> prints source sha256, output sha256, changed-line count
"""
import difflib
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31C = os.path.abspath(os.path.join(HERE, "..", "..", "..", "E31_lock_scheme", "code"))
SRC_SHA = "4387a0d51d0d136604bfa5e82c403d7c6425d7bedb8f4ba589faaa8b429f139f"
KIND_OLD = '    assert kind in ("OURS", "TIGHT", "ONE", "SMOKE", "IDCHK", "XDUMP", "XREPLAY", "RHEM", "RHEMP"), eid\n'
KIND_NEW = ('    assert kind in ("OURS", "TIGHT", "ONE", "SMOKE", "IDCHK", "XDUMP", "XREPLAY", "RHEM", "RHEMP", "RHEMP3"), '
            'eid\n')
DISP_OLD = ('    if kind == "RHEMP":                               # X4R2 rHEM2(E3) W-form, PRODUCTION FORM (ruling 35; x4_re31_v2)\n'
            '        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))\n'
            '        import x4_re31_v2 as X4R2\n'
            '        return X4R2.run_entry(sys.modules[__name__], eid)\n')
DISP_NEW = DISP_OLD + (
    '    if kind == "RHEMP3":                              # X4R2 v3: RHEMP numerics + every step attempt recorded (x4_re31_v3)\n'
    '        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))\n'
    '        import x4_re31_v3 as X4R3\n'
    '        return X4R3.run_entry(sys.modules[__name__], eid)\n')
HEAD0 = '"""VERSIONED COPY e31_run_x4r2.py (X4R2 rHEM2(E3) W-form PRODUCTION FORM'


def build_text():
    src = subprocess.run(["git", "show", "HEAD:./e31_run_x4r2.py"], cwd=E31C, capture_output=True, check=True).stdout
    src = src.replace(b"\r\n", b"\n")
    assert hashlib.sha256(src).hexdigest() == SRC_SHA, ("committed e31_run_x4r2.py is not the deployed 4387a0d5",
                                                        hashlib.sha256(src).hexdigest())
    s = src.decode("utf-8")
    for a in (KIND_OLD, DISP_OLD, HEAD0):
        assert s.count(a) == 1, ("e31_run_x4r2.py layout changed: update the builder", a[:50])
    hdr = ('"""VERSIONED COPY e31_run_x4r2_v3.py (X4R2 v3: every step attempt recorded, round-1 verdict STOP '
           '2026-10-17;\nbuilt by X4_hem_novelty/scheme/code/build_runner_x4r2_v3.py): e31_run_x4r2.py (sha256 %s...) + '
           'the entry kind\nRHEMP3 (x4_re31_v3.py -> x4_rhem2_v3.py, imported only for that kind).  Every other kind, RHEM '
           'and RHEMP\nincluded, runs the e31_run_x4r2.py statements unchanged.  No chain script is built for it yet.\n\n'
           % SRC_SHA[:8])
    out = s.replace(KIND_OLD, KIND_NEW).replace(DISP_OLD, DISP_NEW).replace(HEAD0, hdr + HEAD0[3:])
    return s, out


def main():
    s, out = build_text()
    p = os.path.join(E31C, "e31_run_x4r2_v3.py")
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out)
    nd = sum(1 for ln in difflib.unified_diff(s.splitlines(), out.splitlines(), lineterm="", n=0)
             if ln[:1] in "+-" and not ln.startswith(("+++", "---")))
    print("e31_run_x4r2.py %s -> e31_run_x4r2_v3.py %s (%d changed lines)" % (
        SRC_SHA, hashlib.sha256(out.encode()).hexdigest(), nd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
