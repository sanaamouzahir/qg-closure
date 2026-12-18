"""test_kh2d_gates.py -- machine check for the KH 2-D gates (lesson L032, second wrongly built gate on 17-18 Dec: G6's
fixed 10-step minimum, G10's 8 processes per GPU + dt-computed resume step).  Runs before deploy (laptop) and in the
slurm preflight (stdlib + numpy only; no jax).  Exit 0 = ok.
  (a) a gate packs no more processes per GPU than the pool's production packing: gate10 takes its packing from
      pack(card) (the pool's function), asserts it per launch, has no literal / env packing constant; the pool uses pack
  (b) no expected index or step in a gate is computed from dt arithmetic: no round/int/ceil/floor(... / dt) in the gate
      functions; gate10 reads the resume point from the run (stop.json ckpt_k) and compares it with start.json k0.
NEGATIVE TEST (always run first): every check must FIRE on fixtures/bad_gate_fixture.py (a deliberately bad gate: an
8-process literal, round(0.02/dt), no read-back), else the test itself fails."""
import importlib.util
import inspect
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DT_ARITH = re.compile(r"(round|int|ceil|floor)\s*\([^()\n]*(\([^()\n]*\)[^()\n]*)*/\s*(float\()?[\w.]*\bdt\b")
CHECKS = ("a1_pack_used", "a2_own_packing_constant", "a3_per_launch_assert", "a4_pool_uses_pack", "a5_pack_consistent",
          "b1_dt_arithmetic", "b2_reads_checkpoint_k", "b3_no_precomputed_stop")


def check(M):
    """{check id: [messages]} for a module M with gate, gate10, pool, pack, NPROC_MAX, CARD_FRAC"""
    bad = {c: [] for c in CHECKS}
    src10 = inspect.getsource(M.gate10)
    if "pack(card)" not in src10:
        bad["a1_pack_used"].append("gate10 does not take its packing from pack(card)")
    if re.search(r"\bG10_NPAR\b|HM_G10_NPAR", src10):
        bad["a2_own_packing_constant"].append("gate10 has its own packing constant")
    if "assert len(run_) <= pack(card)[1]" not in src10:
        bad["a3_per_launch_assert"].append("gate10 lacks the per-launch packing assert")
    if "fr, nmax = pack(card)" not in inspect.getsource(M.pool):
        bad["a4_pool_uses_pack"].append("the pool does not use pack(card)")
    for card in (24.0, 46.0, 80.0, 141.0):
        fr, n = M.pack(card)
        if not (1 <= n <= M.NPROC_MAX and fr * n <= M.CARD_FRAC + 1e-9):
            bad["a5_pack_consistent"].append("pack(%g) = %r inconsistent" % (card, (fr, n)))
    for fn in (M.gate, M.gate10):
        for i, line in enumerate(inspect.getsource(fn).splitlines()):
            if DT_ARITH.search(line) and "lesson-ok: L032" not in line:
                bad["b1_dt_arithmetic"].append("%s line %d: %s" % (fn.__name__, i + 1, line.strip()))
    if 'sj.get("ckpt_k")' not in src10 or "k0 != int(ck_k)" not in src10:
        bad["b2_reads_checkpoint_k"].append("gate10 does not compare the resume k with the checkpoint's own k")
    if "HM_TEST_STOP_AT_K" in src10:
        bad["b3_no_precomputed_stop"].append("gate10 sets a stop step computed outside the run")
    return bad


def negative():
    """every check must fire on the deliberately bad fixture"""
    spec = importlib.util.spec_from_file_location("bad_gate_fixture", os.path.join(HERE, "fixtures", "bad_gate_fixture.py"))
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    res = check(F)
    silent = [c for c in CHECKS if not res[c]]
    return silent, res


def main():
    silent, resF = negative()
    print("negative test (bad fixture):", "every check fires" if not silent else "SILENT: %s" % silent)
    for c in CHECKS:
        print("  %-26s %s" % (c, "FIRES" if resF[c] else "silent"))
    import hm_kh2d_run as R
    res = check(R)
    bad = [(c, m) for c in CHECKS for m in res[c]]
    print("test_kh2d_gates (hm_kh2d_run):", "OK" if not bad else "FAIL")
    for c, m in bad:
        print("  %s: %s" % (c, m))
    return 0 if not bad and not silent else 1


if __name__ == "__main__":
    sys.exit(main())
