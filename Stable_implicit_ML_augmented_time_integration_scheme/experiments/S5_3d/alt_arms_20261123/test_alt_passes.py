"""test_alt_passes.py -- laptop tests of alt_passes on the REAL rhem3 / hermlocked / eq_passes modules (numpy toy of the
rhem3 tests, CPU, no jax).  python -B test_alt_passes.py
 (1) rec: HERM lock6 bit for bit (states, counters, ledger, pass sequences); records written, capped, readable
 (2) u0mem:0 keeps the iterate (final state == HERM), charges axpy only; u0mem:1 uses the memory, ends every step finite
 (3) a fake net guess u_Q + memory through the 'nn1' path == u0mem:1 bit for bit (states); one call per quintic attempt
 (4) the guard: a wild guess is refused on every call and the run == HERM (states)
 (5) Anderson hybrids: aa_u0:m:1 == eq_passes aa:m (states); aa_u0:2:4 charges one nn[oracle_u0] per used attempt;
     aa_u0mem:2 runs finite
 (6) the exit rule still wraps the wrapper (budget 2)
 (7) no memory across a rejected step; parse / tag; other variants go to eq_passes unchanged"""
import os
import shutil
import sys
import tempfile
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(SI, "integrators", "tests"))
import test_rhem3_phi_pretest as TP  # noqa: E402  (sets sys.path: SI first; the toy)
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402

sys.path.insert(0, HERE)
import alt_passes as AP  # noqa: E402
import alt_rec as AR  # noqa: E402

NF = [0]
G10P = dict(preset="g10p")
RUNS = (((), 0.05), ((2, 5), 0.1), ((), 0.15))


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def factory(variant, budget=None, guess=None, rec=None):
    class F(object):
        def __new__(cls, prob, **o):
            s = R3.RHEM3(prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o))
            AP.install(s, variant, guess=guess, recorder=(rec(s) if rec else None))
            HL.install(s, HL.FLAGS_LOCK6)
            if budget is not None:
                s.r4_exit_budget = budget
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def lock6():
    class F(object):
        def __new__(cls, prob, **o):
            return HL.make(prob, HL.FLAGS_LOCK6, **o)
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def toy_feat(sch, s):
    n = np.asarray(s["un"]).size
    return np.zeros((AR.NX, n)), np.arange(AR.NC, dtype=float), np.ones(1)


class MemGuess(object):
    mem = True

    def guess(self, sch, s, me):
        return s["uQ"] if me is None else s["uQ"] + me


class WildGuess(object):
    mem = False

    def guess(self, sch, s, me):
        return s["uQ"] + 1.0e6


def fin(x):
    return np.asarray(x[1]["u"])


def nn(sch, key):
    return sum(v for k, v in sch.led.totals_by_key().items() if key in str(k))


def passes(tr):
    return sum(len(a) for att in tr.att for a in att)


def main():
    tmp = tempfile.mkdtemp(prefix="alt_t_")
    try:
        for i, (rej, dt) in enumerate(RUNS):
            base = TP.march(lock6(), G10P, dt, reject=rej)
            out = os.path.join(tmp, "r%d" % i)
            x = TP.march(factory("rec:2:3", rec=lambda s: AP.Recorder(s, 2, 3, out=out, featfn=toy_feat)), G10P, dt,
                         reject=rej)
            ok, why = TP.same(base, x)
            check("(1) rec == HERM lock6 (reject %s, dt %s) %s" % (list(rej), dt, why), ok)
            rc = x[0].alt_recorder
            fl = sorted(os.listdir(out)) if os.path.isdir(out) else []
            r0 = AR.read(os.path.join(out, fl[0])) if fl else {}
            check("(1) records: %d written (cap 3, %d quintic attempts seen), files %d, target finite, e0 %.3e" % (
                rc.n, rc.seen, len(fl), float(r0.get("e0", np.nan))),
                  0 < rc.n <= 3 and len(fl) == rc.n and bool(np.all(np.isfinite(r0["t"]))) and float(r0["e0"]) > 0
                  and x[0].alt_cnt["records"] == rc.n)
            z = TP.march(factory("u0mem:0"), G10P, dt, reject=rej)
            check("(2) u0mem:0 final state == HERM (dt %s), used %d" % (dt, z[0].alt_cnt["used"]),
                  np.array_equal(fin(z), fin(base)) and z[0].alt_cnt["used"] > 0)
            m1 = TP.march(factory("u0mem:1"), G10P, dt, reject=rej)
            st = AP.summary(m1[0])
            check("(2) u0mem:1 (dt %s): used %d of %d quintic attempts, median f %s, passes %d vs HERM %d, finite" % (
                dt, st["cnt"]["used"], st["cnt"]["quintic"], st["f_used"]["median"], passes(m1[2]), passes(base[2])),
                  st["cnt"]["used"] > 0 and bool(np.all(np.isfinite(fin(m1)))))
            g = TP.march(factory("nn1:F", guess=MemGuess()), G10P, dt, reject=rej)
            check("(3) fake net guess u_Q + memory == u0mem:1 (states, dt %s); calls %d == quintic attempts %d" % (
                dt, g[0].alt_cnt["nn_calls"], g[0].alt_cnt["quintic"]),
                  np.array_equal(fin(g), fin(m1)) and g[0].alt_cnt["nn_calls"] == g[0].alt_cnt["quintic"] > 0)
            w = TP.march(factory("nn1:F", guess=WildGuess()), G10P, dt, reject=rej)
            check("(4) wild guess refused %d / %d, run == HERM states" % (w[0].alt_cnt["guard_fb"],
                                                                         w[0].alt_cnt["nn_calls"]),
                  w[0].alt_cnt["guard_fb"] == w[0].alt_cnt["nn_calls"] > 0 and w[0].alt_cnt["used"] == 0
                  and np.array_equal(fin(w), fin(base)))
            a2 = TP.march(factory("aa:2"), G10P, dt, reject=rej)
            h1 = TP.march(factory("aa_u0:2:1"), G10P, dt, reject=rej)
            check("(5) aa_u0:2:1 == aa:2 (states, dt %s)" % dt, np.array_equal(fin(h1), fin(a2)))
            h4 = TP.march(factory("aa_u0:2:4"), G10P, dt, reject=rej)
            check("(5) aa_u0:2:4: %d oracle starts == %d ledger calls, passes %d vs aa:2 %d, finite" % (
                h4[0].alt_cnt["u0_calls"], nn(h4[0], "nn[oracle_u0]"), passes(h4[2]), passes(a2[2])),
                  h4[0].alt_cnt["u0_calls"] == nn(h4[0], "nn[oracle_u0]") > 0 and passes(h4[2]) <= passes(a2[2])
                  and bool(np.all(np.isfinite(fin(h4)))))
            hm = TP.march(factory("aa_u0mem:2"), G10P, dt, reject=rej)
            check("(5) aa_u0mem:2 finite, used %d, Anderson passes %d" % (hm[0].alt_cnt["used"],
                                                                         hm[0].eq_cnt["aa_pass"]),
                  bool(np.all(np.isfinite(fin(hm)))) and hm[0].alt_cnt["used"] > 0)
            if rej:
                check("(7) no memory right after a rejected step: %d attempts without memory" % m1[0].alt_cnt["no_mem"],
                      m1[0].alt_cnt["no_mem"] >= 2)
        for v in ("u0mem:1", "aa_u0mem:2", "rec:1:2"):
            rec = (lambda s: AP.Recorder(s, 1, 2, out=os.path.join(tmp, "b"), featfn=toy_feat)) if v.startswith("rec") \
                else None
            x = TP.march(factory(v, budget=2, rec=rec), G10P, 0.15)
            check("(6) %s with budget 2: exit rule acted (%d tests)" % (v, x[0].v3cnt.get("r4_exit_tests", 0)),
                  x[0].v3cnt.get("r4_exit_tests", 0) > 0)
        check("(7) parse / tag", AP.parse("aa_u0:2:4") == ("aa_u0", dict(aa=2, f=4.0)) and AP.parse("aa:3") == (None, None)
              and AP.tag("aa_nn1:1:Fm") == "aa_nn1_1_Fm" and AP.tag("aa:3") == "aa_3" and AP.tag("u0mem:0.5") == "u0mem_0p5"
              and AP.parse("nn1:Fm")[1]["net"] == "Fm")
        bad = 0
        for v in ("nn1:X", "aa_u0:2:0.5", "rec:1", "u0mem:"):
            try:
                AP.parse(v)
                bad += 1
            except ValueError:
                pass
        check("(7) bad variants refused", bad == 0)
        e = TP.march(factory("aa:2"), G10P, 0.1)
        check("(7) 'aa:2' goes to eq_passes (kind %s)" % e[0].eq_variant["kind"], e[0].eq_variant["kind"] == "aa"
              and not hasattr(e[0], "alt_cnt"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_alt_passes: %d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
