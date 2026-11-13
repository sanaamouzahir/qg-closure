"""test_truth_split.py -- the split wrapper (truth_split.py): no jax, no GPU.
  1. small = every N < 256 task (30), big = every N = 256 task (6), disjoint, union = the full 36-task campaign;
  2. select() filters truth_cases.campaign in-process and sets the L40S caps for 'small' only;
  3. the L40S caps fit: worst case under the budget (caps + 0.5 GB context per process) <= 0.90 of a 46068 MiB card.
    python -B test_truth_split.py
"""
import importlib
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def fresh():
    for m in ("truth_split", "truth_campaign", "truth_cases"):
        sys.modules.pop(m, None)
    return importlib.import_module("truth_split")


def main():
    bad = []
    ok = lambda c, m: c or bad.append(m)                                   # noqa: E731
    S = fresh()
    pr = ("P1", "P2", "P3")
    full = S._FULL(pr)
    small, big = S.subset("small", pr), S.subset("big", pr)
    ok(len(full) == 36, "full %d != 36" % len(full))
    ok(len(small) == 30 and all(r["N"] in (64, 128) for r in small), "small: %d tasks" % len(small))
    ok(len(big) == 6 and all(r["N"] == 256 for r in big), "big: %d tasks" % len(big))
    ns, nb, nf = set(r["name"] for r in small), set(r["name"] for r in big), set(r["name"] for r in full)
    ok(not (ns & nb), "overlap")
    ok(ns | nb == nf, "lost tasks")
    ok(S.check(pr) == 0, "check() != 0")
    S.select("big")
    import truth_cases as TC
    import truth_campaign as CAMP
    ok([r["name"] for r in TC.campaign(pr)] == [r["name"] for r in big], "select(big) list")
    ok(CAMP.SINGLE_FRAC == {64: 0.02, 128: 0.07, 256: 0.60}, "select(big) changed the caps")
    S = fresh()
    S.select("small")
    import truth_cases as TC
    import truth_campaign as CAMP
    ok([r["name"] for r in TC.campaign(pr)] == [r["name"] for r in small], "select(small) list")
    ok(CAMP.SINGLE_FRAC[128] == 0.20 and CAMP.SINGLE_FRAC[64] == 0.04 and CAMP.SINGLE_K == 7, "L40S caps")
    card = 46068 * 2 ** 20 / 1e9
    worst = 0.0
    for k in range(1, CAMP.SINGLE_K + 1):
        for combo in itertools.combinations_with_replacement((64, 128), k):
            caps = sum(CAMP.SINGLE_FRAC[n] for n in combo)
            if caps <= CAMP.SINGLE_BUDGET + 1e-9:
                worst = max(worst, caps + 0.5 * k / card)
    ok(worst <= 0.90, "worst-case L40S use %.3f > 0.90" % worst)
    print("worst-case L40S use %.3f of the card (caps + 0.5 GB context per process)" % worst)
    # 4. a run with failed_deterministic.json is skipped (rc 3, never relaunched); without it the state is unchanged
    import tempfile
    import json as _json
    with tempfile.TemporaryDirectory() as out:
        t = dict(small[0])
        d = os.path.join(out, t["name"])
        os.makedirs(d)
        ok(CAMP.state(out, t) == "todo", "state without marker")
        _json.dump(dict(reason="test"), open(os.path.join(d, S.FAILED_MARK), "w"))
        ok(CAMP.state(out, t) == "failed_det", "state with marker")
        called = []
        orig_call = CAMP.subprocess.call
        CAMP.subprocess.call = lambda *a, **k: called.append(a) or 0
        try:
            rc = CAMP.launch("py", out, t, 0, 0.1, out)
        finally:
            CAMP.subprocess.call = orig_call
        ok(rc == 3 and not called, "launch of a failed_det task: rc %s, launched %d" % (rc, len(called)))
        open(os.path.join(d, "truth_done.json"), "w").write("{}")
        ok(CAMP.state(out, t) == "done", "done wins over the marker")
    for m in bad:
        print("FAIL: " + m)
    print("test_truth_split %s" % ("ALL OK" if not bad else "FAILED"))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
