"""slurm_rc_lint.py -- static check: a slurm wrapper must PROPAGATE its components' return codes (INCIDENT_LOG
2026-11-09, c_stop job 28509815: both arms died rc 1 on "no GPU visible to JAX" and the job ended COMPLETED 0:0 in 14 s;
second occurrence of the class after combined job 28061413, 2026-11-06 -> machine check, lessons rule 4).
    python -B slurm_rc_lint.py <file or dir> ...        exit 1 when any finding (stdlib only)
Findings (per .slurm / .sh file):
  R1  a backgrounded subshell "( ... ) &" whose LAST command is an echo / printf / true / date: the subshell's status is
      that last command's (0), the component's rc is lost (the c_stop pattern: `...; echo "== arm $arm rc $?" ) &`).
  R2  `wait` on several pids in ONE call (`wait "${pids[@]}"`, `wait $P1 $P2`): bash returns only the LAST pid's status.
  R3  background jobs (`&` at the end of a command) but no `exit $<var>` anywhere and no `wait $pid; <var>=$?` pattern:
      the script can only end with the status of its last command.
A line may be exempted with the comment `# rc-lint: ok <reason>`."""
import os
import re
import sys

SUB_END = re.compile(r"\)\s*&\s*(#.*)?$")
BENIGN_LAST = re.compile(r"(^|[;&|]\s*)(echo|printf|true|date|:)\b[^;]*$")
MULTI_WAIT = re.compile(r"(^|[;\s])wait\s+(\"?\$\{[A-Za-z_]+\[@\]\}\"?|\$\w+\s+\$\w+)")
BG = re.compile(r"[^&]&\s*(#.*)?$")
EXIT_VAR = re.compile(r"\bexit\s+\"?\$\{?\w+")
WAIT_RC = re.compile(r"wait\s+\"?\$\{?\w+\}?\"?\s*;\s*\w+=\$\?")


def _subshells(lines):
    """(start, end) line indices of '( ... ) &' blocks (a '(' opening a line, possibly after spaces)"""
    out, stack = [], []
    for i, ln in enumerate(lines):
        code = ln.split("#", 1)[0] if not ln.lstrip().startswith("#") else ""
        s = code.lstrip()
        if s.startswith("(") and not s.startswith("(("):
            stack.append(i)
        if SUB_END.search(ln.rstrip()) and stack:
            out.append((stack.pop(), i))
    return out


def lint_text(text, name="<text>"):
    lines = text.splitlines()
    finds = []
    for a, b in _subshells(lines):
        last = SUB_END.sub("", lines[b].rstrip()).strip()
        if not last and b > a:
            last = lines[b - 1].strip()
        if "rc-lint: ok" in lines[b]:
            continue
        if BENIGN_LAST.search(last):
            finds.append((b + 1, "R1", "background subshell ends with '%s': its status is 0, the component rc is lost"
                          % last[-60:]))
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith("#") or "rc-lint: ok" in ln:
            continue
        if MULTI_WAIT.search(ln.split("#", 1)[0]):
            finds.append((i + 1, "R2", "wait on several pids in one call returns only the last pid's status"))
    body = "\n".join(l.split("#", 1)[0] for l in lines if not l.lstrip().startswith("#"))
    has_bg = any(BG.search(l.split("#", 1)[0].rstrip() + " ") or BG.search(l.split("#", 1)[0].rstrip())
                 for l in lines if not l.lstrip().startswith("#"))
    if has_bg and not EXIT_VAR.search(body) and not WAIT_RC.search(body) and "rc-lint: ok" not in text:
        finds.append((0, "R3", "background jobs but no 'exit $<rc var>' / 'wait $pid; rc=$?': the job status cannot "
                      "reflect its components"))
    return [(name,) + f for f in finds]


def lint_paths(paths):
    finds = []
    for p in paths:
        files = [p] if os.path.isfile(p) else [os.path.join(r, f) for r, _d, fs in os.walk(p) for f in fs
                                                if f.endswith((".slurm", ".sh"))]
        for f in sorted(files):
            with open(f, encoding="utf-8", errors="replace") as fh:
                finds += lint_text(fh.read(), f)
    return finds


if __name__ == "__main__":
    fs = lint_paths(sys.argv[1:] or ["."])
    for f, ln, rule, msg in fs:
        print("%s:%d: %s %s" % (f, ln, rule, msg))
    print("slurm_rc_lint: %d finding(s)" % len(fs))
    sys.exit(1 if fs else 0)
