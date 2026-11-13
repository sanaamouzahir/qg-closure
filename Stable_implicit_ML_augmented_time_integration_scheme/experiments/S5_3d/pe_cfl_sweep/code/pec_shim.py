"""pec_shim.py -- per-process GPU memory cap for the sweep's tasks (Sanaa 12 Nov: PREALLOCATE false + a per-process
MEM_FRACTION; the job body and ltj_sched keep the JOB environment free of any fraction, as ltj_sched's preflight
demands).  Sets XLA_PYTHON_CLIENT_PREALLOCATE=false and XLA_PYTHON_CLIENT_MEM_FRACTION = cap / card total for THIS
process only, BEFORE anything imports jax, then runs the target script as __main__ with the remaining argv.

    python -B pec_shim.py --cap-mib M [--total-mib T] -- TARGET.py ARGS...

card total: --total-mib, else env PEC_CARD_MIB, else nvidia-smi (first GPU), else no fraction is set (CPU: recorded).
The fraction is clipped to [0.05, 0.90].  The chosen values are printed and exported as PEC_SHIM_* (the rows' logs)."""
import os
import runpy
import subprocess
import sys

LO, HI = 0.05, 0.90


def card_total_mib():
    v = os.environ.get("PEC_CARD_MIB")
    if v:
        return int(float(v))
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            return int(float(r.stdout.strip().splitlines()[0]))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def fraction(cap_mib, total_mib):
    if not total_mib or total_mib <= 0:
        return None
    return min(HI, max(LO, float(cap_mib) / float(total_mib)))


def parse(argv):
    if "--" not in argv:
        raise SystemExit("pec_shim: usage: --cap-mib M [--total-mib T] -- TARGET.py ARGS...")
    i = argv.index("--")
    head, tail = argv[:i], argv[i + 1:]
    cap, tot = None, None
    j = 0
    while j < len(head):
        if head[j] == "--cap-mib":
            cap = float(head[j + 1])
            j += 2
        elif head[j] == "--total-mib":
            tot = int(float(head[j + 1]))
            j += 2
        else:
            raise SystemExit("pec_shim: unknown option %r" % head[j])
    if cap is None or not tail:
        raise SystemExit("pec_shim: --cap-mib and a target are required")
    return cap, tot, tail


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cap, tot, tail = parse(argv)
    if "jax" in sys.modules:
        raise SystemExit("pec_shim: jax already imported: the fraction would not apply")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    total = tot or (None if os.environ.get("JAX_PLATFORMS") == "cpu" else card_total_mib())
    fr = fraction(cap, total)
    if fr is not None:
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "%.4f" % fr
    else:
        os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    os.environ["PEC_SHIM_CAP_MIB"] = "%d" % int(cap)
    os.environ["PEC_SHIM_CARD_MIB"] = str(total)
    print("[pec_shim] cap %d MiB, card %s MiB -> XLA_PYTHON_CLIENT_MEM_FRACTION=%s, PREALLOCATE=false; run %s" % (
        int(cap), total, os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "(unset: no card)"), " ".join(tail)),
        flush=True)
    import faulthandler
    faulthandler.enable(all_threads=True)                 # a hard crash / SIGABRT leaves every thread's traceback
    tb = float(os.environ.get("PEC_TB_EVERY_S", "3600"))
    if tb > 0:                                             # 13 Nov: periodic tracebacks (a stall shows where)
        faulthandler.dump_traceback_later(tb, repeat=True)
    target = os.path.abspath(tail[0])
    sys.argv = [target] + tail[1:]
    d = os.path.dirname(target)
    if d not in sys.path:
        sys.path.insert(0, d)
    runpy.run_path(target, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
