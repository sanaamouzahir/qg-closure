"""test_kh2d_gates.py -- machine check for the KH 2-D gates (lesson L032, second wrongly built gate on 17-18 Dec: G6's
fixed 10-step minimum, G10's 8 processes per GPU + dt-computed resume step).  Runs before deploy (laptop) and in the
slurm preflight (stdlib + numpy only; no jax).  Exit 0 = ok.
  (a) a gate packs no more processes per GPU than the pool's production packing: gate10 takes its packing from
      hm_kh2d_run.pack (the pool's function), asserts it per launch, and has no literal / env packing constant
  (b) no expected index or step in a gate is computed from dt arithmetic: no round(... / dt) / int(... / dt) in the gate
      functions; gate10 reads the resume point from the run (stop.json ckpt_k) and compares it with start.json k0."""
import inspect
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hm_kh2d_run as R                                                  # noqa: E402

GATES = (R.gate, R.gate10)
DT_ARITH = re.compile(r"(round|int|ceil|floor)\s*\([^()\n]*(\([^()\n]*\)[^()\n]*)*/\s*(float\()?[\w.]*\bdt\b")


def main():
    bad = []
    src10 = inspect.getsource(R.gate10)
    # (a) packing
    if "pack(card)" not in src10:
        bad.append("(a) gate10 does not take its packing from pack(card)")
    if re.search(r"\bG10_NPAR\b|HM_G10_NPAR", src10):
        bad.append("(a) gate10 has its own packing constant")
    if "assert len(run_) <= pack(card)[1]" not in src10:
        bad.append("(a) gate10 lacks the per-launch packing assert")
    if "fr, nmax = pack(card)" not in inspect.getsource(R.pool):
        bad.append("(a) the pool does not use pack(card)")
    for card in (24.0, 46.0, 80.0, 141.0):
        fr, n = R.pack(card)
        if not (1 <= n <= R.NPROC_MAX and fr * n <= R.CARD_FRAC + 1e-9):
            bad.append("(a) pack(%g) = %r inconsistent" % (card, (fr, n)))
    # (b) no dt arithmetic for expected indices; resume point read from the run
    for fn in GATES:
        for i, line in enumerate(inspect.getsource(fn).splitlines()):
            if DT_ARITH.search(line) and "lesson-ok: L032" not in line:
                bad.append("(b) %s line %d computes an index from dt: %s" % (fn.__name__, i + 1, line.strip()))
    if 'sj.get("ckpt_k")' not in src10 or "k0 != int(ck_k)" not in src10:
        bad.append("(b) gate10 does not compare the resume k with the checkpoint's own k")
    if "HM_TEST_STOP_AT_K" in src10:
        bad.append("(b) gate10 sets a stop step computed outside the run")
    # self-test of the lint on known bad lines
    for line in ("kck = int(round(G10_TRES / float(case.dt)))", "k = round(t / dt)", "n = int(0.02 / c.dt)"):
        if not DT_ARITH.search(line):
            bad.append("lint self-test missed: %s" % line)
    print("test_kh2d_gates:", "OK" if not bad else "FAIL")
    for b in bad:
        print("  " + b)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
