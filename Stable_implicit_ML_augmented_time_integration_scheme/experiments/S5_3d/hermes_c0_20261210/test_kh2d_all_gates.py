"""test_kh2d_all_gates.py -- machine check for the all-cases driver hm_kh2d_all.py (18 Dec).  Additive: the gate checks
of test_kh2d_gates.py (L032: production packing, no dt-arithmetic steps, resume k read from the run) applied to the
new module, plus the all-cases contract:
  c1 meta match   the child refuses (fail.json) unless dt_repr and coef equal the reused HERM task's meta.json, and the
                  coefficient is bound from that meta.json (never a table)
  c2 state drop   a finished run drops its scheme state (ckpt_state.pkl)
  c3 footprint    the pool's projection counts the running states (nmax x state) AND every run's kept files
  c4 L033         every differencing in post is preceded (<= 4 lines) by a same_time(...) assert
  c5 order/set    57 tasks; every no-exit task before every locked task
  c6 cut          T_END_ALL = 4 and the saves are t 0, 2, 4
NEGATIVE TEST (always run first): every check (the 8 gate checks and c1-c6) must FIRE on
fixtures/bad_allcases_fixture.py, else the test itself fails.  Stdlib + numpy only; no jax."""
import importlib.util
import inspect
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_kh2d_gates as TG                                            # noqa: E402

ALL = ("c1_meta_match", "c2_state_drop", "c3_footprint", "c4_l033_same_time", "c5_order_and_set", "c6_t4_cut")
DIFF = re.compile(r"K\.compare\(|np\.load\(pu\)\[:5\] - R|np\.load\(ph\)\[:5\] - R")


def src(fn):
    try:
        return inspect.getsource(fn)
    except (TypeError, OSError):
        return ""


def check_all(M):
    bad = {c: [] for c in ALL}
    sk = src(M.K.child)
    if 'hm_.get("dt_repr") != repr(dt)' not in sk or 'float(hm_.get("coef")) != COEF' not in sk or "fail.json" not in sk:
        bad["c1_meta_match"].append("the child lacks the dt_repr / coef refusal against the HERM meta.json")
    sb = src(M.bind)
    if 'float(m["coef"])' not in sb or "herm_meta(" not in sb:
        bad["c1_meta_match"].append("bind does not take the coefficient from the HERM task's meta.json")
    sc = src(M.child)
    if '"ckpt_state.pkl"' not in sc or "os.remove(st)" not in sc:
        bad["c2_state_drop"].append("the finished run's scheme state is not dropped")
    sp = src(M.pool)
    if "nmax * st_mb" not in sp or "len(tasks) * keep_mb" not in sp or "proj <= 40.0" not in sp:
        bad["c3_footprint"].append("the footprint projection misses running states, kept files or the 40 GB cap")
    lines = src(M.post).splitlines()
    for i, ln in enumerate(lines):
        if DIFF.search(ln) and not any("same_time(" in x for x in lines[max(0, i - 4):i + 1]):
            bad["c4_l033_same_time"].append("post line %d differences without a same-time assert: %s" % (i + 1, ln.strip()))
    if not lines:
        bad["c4_l033_same_time"].append("no post")
    t = M.tasks_all()
    if len(t) != 57 or len(set(t)) != 57:
        bad["c5_order_and_set"].append("%d tasks (%d distinct), not 57" % (len(t), len(set(t))))
    lk = [i for i, x in enumerate(t) if x[1] in ("HL", "RL")]
    nx = [i for i, x in enumerate(t) if x[1] in ("HX", "RX")]
    if lk and nx and min(lk) < max(nx):
        bad["c5_order_and_set"].append("a locked task precedes a no-exit task")
    if float(M.T_END_ALL) != 4.0 or tuple(M.K.T_SAVE) != (0.0, 2.0, 4.0):
        bad["c6_t4_cut"].append("T_END_ALL %r, saves %r" % (M.T_END_ALL, tuple(M.K.T_SAVE)))
    return bad


def negative():
    spec = importlib.util.spec_from_file_location("bad_allcases_fixture",
                                                  os.path.join(HERE, "fixtures", "bad_allcases_fixture.py"))
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    res = dict(TG.check(F), **check_all(F))
    return [c for c in TG.CHECKS + ALL if not res[c]], res


def main():
    silent, resF = negative()
    print("negative test (bad all-cases fixture):", "every check fires" if not silent else "SILENT: %s" % silent)
    for c in TG.CHECKS + ALL:
        print("  %-26s %s" % (c, "FIRES" if resF[c] else "silent"))
    os.environ.pop("HM_TEST_TEND", None)
    import hm_kh2d_all as M
    res = dict(TG.check(M), **check_all(M))
    bad = [(c, m) for c in TG.CHECKS + ALL for m in res[c]]
    print("test_kh2d_all_gates (hm_kh2d_all):", "OK" if not bad else "FAIL")
    for c, m in bad:
        print("  %s: %s" % (c, m))
    return 0 if not bad and not silent else 1


if __name__ == "__main__":
    sys.exit(main())
