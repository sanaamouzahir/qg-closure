"""check_no_watchdog_slurm.py -- static lint: a slurm script that sources il2_env.sh must turn the periodic faulthandler
watchdog OFF and must not drop core files in /home (incidents 17 Nov and 20 Dec 2026: il2_env.sh exports
IL_FAULT_LOG / IL_FAULT_EVERY=600; the pool-guard sitecustomize then dumps every thread's stack every 600 s; some dumps
SIGSEGV a worker inside XLA/CUDA; each crash wrote a ~4 GB core into the /home working directory).

Rules, for every script that sources il2_env.sh (`. .../il2_env.sh` or `source .../il2_env.sh`):
  W1  the first command after EACH such source line is `unset` naming BOTH IL_FAULT_LOG and IL_FAULT_EVERY;
  W2  nothing after the first source line sets IL_FAULT_LOG / IL_FAULT_EVERY again (export / assignment);
  W3  `ulimit -c 0` comes after `set -u` and before the first python launch ($PY ..., python ..., step ..., srun ...);
  W4  `cd "$RUN"` (or `cd $RUN`) comes after `set -u` and before the first python launch.
A script that does not source il2_env.sh only gets W3 / W4 when --all-rules is given.

Usage: python -I tools/check_no_watchdog_slurm.py PATH [PATH ...] [--all-rules]
  PATH = a slurm file, or a directory (its *_nowd.slurm files, recursively).  Stdlib only.
  rc 0 = clean, 1 = findings (one line each: path:line: Wn message), 2 = usage / nothing to check.
"""
import os
import re
import sys

SRC = re.compile(r"^\s*(\.|source)\s+\S*il2_env\.sh\b")
PYRUN = re.compile(r"(^|[\s;&|(])(\$\{?PY\}?\s|python3?\s|step\s+\S+\s|srun\s)")
UNSET = re.compile(r"^\s*unset\s+(.*)$")
SETFAULT = re.compile(r"(^|[\s;&|(])IL_FAULT_(LOG|EVERY)=")
ULIMIT = re.compile(r"^\s*ulimit\s+-c\s+0\s*(#.*)?$")
CDRUN = re.compile(r"""^\s*cd\s+("\$RUN"|\$RUN|"\$\{RUN\}"|\$\{RUN\})(\s|$)""")
SETU = re.compile(r"^\s*set\s+-[a-z]*u")


def _code(line):
    """the line without a trailing comment (good enough for these scripts: no '#' inside quotes on checked lines)"""
    s = line.strip()
    if s.startswith("#"):
        return ""
    return re.sub(r"\s+#.*$", "", line).rstrip()


def check_text(text, all_rules=False):
    """list of (line_no, rule, message); line_no 0 = whole file"""
    lines = text.splitlines()
    code = [_code(x) for x in lines]
    bad = []
    srcs = [i for i, c in enumerate(code) if SRC.search(c)]
    if not srcs and not all_rules:
        return bad
    for i in srcs:
        j = next((k for k in range(i + 1, len(code)) if code[k].strip()), None)
        m = UNSET.match(code[j]) if j is not None else None
        names = set(m.group(1).split()) if m else set()
        if not {"IL_FAULT_LOG", "IL_FAULT_EVERY"} <= names:
            bad.append((i + 1, "W1", "il2_env.sh sourced without `unset IL_FAULT_LOG IL_FAULT_EVERY` as the next command"))
    if srcs:
        for k in range(srcs[0] + 1, len(code)):
            if SETFAULT.search(code[k]):
                bad.append((k + 1, "W2", "IL_FAULT_LOG / IL_FAULT_EVERY set again after il2_env.sh"))
    setu = next((k for k, c in enumerate(code) if SETU.match(c)), None)
    first_py = next((k for k, c in enumerate(code) if PYRUN.search(c) and not re.match(r"^\s*PY=", c)), len(code))
    for rule, rx, what in (("W3", ULIMIT, "`ulimit -c 0`"), ("W4", CDRUN, '`cd "$RUN"`')):
        hits = [k for k, c in enumerate(code) if rx.match(c)]
        if not hits:
            bad.append((0, rule, "no %s line" % what))
            continue
        k = hits[0]
        if setu is None or k < setu:
            bad.append((k + 1, rule, "%s before `set -u` (or no `set -u`)" % what))
        if k > first_py:
            bad.append((k + 1, rule, "%s after the first python launch (line %d)" % (what, first_py + 1)))
    return bad


def check_file(path, all_rules=False):
    with open(path, encoding="utf-8", newline="") as fh:
        text = fh.read()
    bad = check_text(text, all_rules)
    if "\r" in text:
        bad.append((0, "W0", "CR line endings (sbatch / bash need LF)"))
    return bad


def targets(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _dirs, files in os.walk(p):
                out += [os.path.join(root, f) for f in sorted(files) if f.endswith("_nowd.slurm")]
        else:
            out.append(p)
    return out


def main(argv):
    all_rules = "--all-rules" in argv
    paths = [a for a in argv if a != "--all-rules"]
    files = targets(paths)
    if not files:
        print("check_no_watchdog_slurm: nothing to check (%s)" % " ".join(paths))
        return 2
    n = 0
    for f in files:
        for ln, rule, msg in check_file(f, all_rules):
            print("%s:%d: %s %s" % (f, ln, rule, msg))
            n += 1
    print("check_no_watchdog_slurm: %d file(s), %d finding(s)" % (len(files), n))
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
