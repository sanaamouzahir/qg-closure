"""test_r4.py -- the rules4 hooks against the REAL scheme modules (rhem3 / rhem5 marched by march3 on the 24-point numpy
toy of test_bn.py, the harness of integrators/tests/test_rhem3_phi_pretest.py; stub nets as test_rhem5_gate.py), no jax.
    python -B experiments/S5_3d/nn2_inloop1/cs16/test_r4.py
(1) pure: passes_needed, exit_target, exit_decide, rate_fix_decide.
(2) exit rule INERT (act False, any budget): HERM == rhem3 bit for bit (state, counters, ledger, pass sequences, pieces).
(3) exit rule ACTING (small budgets): every 'pass_budget' reject satisfies k + passes_needed > BUDGET recomputed from the
    attempt's own pass record (|d_k|, q_k, e_ref, nu), no earlier pass of that attempt did; pieces never see it; the
    step then falls back (pieces exist); counters = events.
(4) rate fix INERT (mode off): RHEM5 (caps 2.5 / 1.1, floor reads D) == without the hook, bit for bit + hook stream.
(5) rate fix ACTING: on every plain pass (k >= 2) right after a net pass, full steps and pieces, the reject happened
    iff q_d = |d_k| / |d_(k-1)| > 1 (unless the floor stopped it); the fix changed decisions somewhere.
(6) r4_solver.settings / arm_table on the real il_gen arm table (subprocess): A1 caps 2.5 / 1.1 + floor D; the all-off
    gate variant leaves il_gen_nocap's table untouched."""
import math
import os
import subprocess
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(SI, "integrators", "tests"))
sys.path.insert(0, HERE)
import test_rhem3_phi_pretest as TP  # noqa: E402  (sets sys.path: SI first)
import test_rhem5_gate as T5  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import rhem5 as R5  # noqa: E402
import r4_rules as RR  # noqa: E402

check = TP.check


def factory(base, install):
    class F(object):
        def __new__(cls, prob, **o):
            s = base(prob, **o)
            install(s)
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail), F


def pure():
    check("(1) passes_needed 1e-6 -> 1e-9 at q 0.5 = ceil(log2 1000) = 10", RR.passes_needed(1e-6, 0.5, 1e-9) == 10)
    check("(1) passes_needed q >= 1 -> inf, q <= 0 -> 1, nd <= target -> 0",
          RR.passes_needed(1.0, 1.0, 0.1) == math.inf and RR.passes_needed(1.0, 0.0, 0.1) == 1 and
          RR.passes_needed(0.05, 0.5, 0.1) == 0)
    check("(1) target = max(floor nu, theta e_ref (1-q)/q)", RR.exit_target(3e-10, 1e-6, 0.5, 0.1) == 1e-7 and
          RR.exit_target(3e-10, None, 0.5, 0.1) == 3e-10 and RR.exit_target(1e-6, 1e-6, 0.5, 0.1) == 1e-6)
    r, i = RR.exit_decide((None, None), 2, 1e-3, 1.0, 0.5, 3e-10, None, 0.1, 19)
    check("(1) exit: k 2, 1e-3 -> 3e-10 at q 0.5 needs 22 -> 24 > 19 reject", r == ("reject", "pass_budget") and
          i["passes_needed"] == 22)
    r, i = RR.exit_decide((None, None), 2, 1e-8, 1.0, 0.5, 3e-10, None, 0.1, 19)
    check("(1) exit: 1e-8 -> 3e-10 needs 6 -> 8 <= 19 no decision", r == (None, None) and i["passes_needed"] == 6)
    check("(1) exit: a decision / k < 2 / no rate -> untouched",
          RR.exit_decide(("stop", "floor"), 5, 1.0, 1.0, 0.9, 3e-10, None, 0.1, 2)[0] == ("stop", "floor") and
          RR.exit_decide((None, None), 1, 1.0, 1.0, 0.9, 3e-10, None, 0.1, 0)[0] == (None, None) and
          RR.exit_decide((None, None), 3, 1.0, 1.0, None, 3e-10, None, 0.1, 0)[0] == (None, None))
    f = R3.fac_g7
    check("(1) rate fix: floor first", RR.rate_fix_decide(3, 1e-12, 1.0, 5.0, 5.0, 3e-10, None, 0.1, f) == ("stop", "floor"))
    check("(1) rate fix: q 5 but q_d 0.5 -> no reject", RR.rate_fix_decide(3, 1.0, 1.0, 5.0, 0.5, 3e-10, None, 0.1, f) ==
          (None, None))
    check("(1) rate fix: q_d 1.2 -> reject", RR.rate_fix_decide(3, 1.0, 1.0, 0.5, 1.2, 3e-10, None, 0.1, f) ==
          ("reject", "rate_gt1"))
    check("(1) rate fix: k 1 -> no reject", RR.rate_fix_decide(1, 1.0, 1.0, 5.0, 5.0, 3e-10, None, 0.1, f) == (None, None))
    check("(1) rate fix: theta with the scheme's q", RR.rate_fix_decide(2, 1e-9, 1.0, 0.5, 0.5, 3e-10, 1.0, 0.1, f) ==
          ("stop", "theta"))


def exit_inert():
    for pre in ("g10p",):
        for rej, dt in TP.RUNS:
            for b in (2, 3, 19):
                a = TP.march(R3, dict(preset=pre), dt, reject=rej)
                M, F = factory(R3.RHEM3, lambda s, b=b: RR.install_exit_rule(s, b, act=False))
                x = TP.march(M, dict(preset=pre), dt, reject=rej)
                cnt = dict(x[0].v3cnt)
                a[0].v3cnt.update({k: v for k, v in cnt.items() if k.startswith("r4_")})   # the hook's own counters
                ok, why = TP.same(a, x)
                check("(2) exit inert budget %d (reject %s, dt %s): == rhem3 %s; would-rejects %d, tests %d" % (
                    b, list(rej), dt, why, cnt["r4_would_reject"], cnt["r4_exit_tests"]), ok)


def exit_acting():
    acted = 0
    for rej, dt in TP.RUNS:
        for b in (2, 3, 4):
            M, F = factory(R3.RHEM3, lambda s, b=b: RR.install_exit_rule(s, b, act=True))
            s, res, tr, calls = TP.march(M, dict(preset="g10p"), dt, reject=rej)
            fk = float(s.o["newton_tol"])
            bad, n = [], 0
            for att in (a for step in tr.attfull for a in step):
                P = att["passes"]
                for j, e in enumerate(P):
                    k, nd, q = e["k"], e["D"], e.get("raw_rate")
                    if k < 2 or q is None or (e.get("test") not in (None, "pass_budget")):
                        continue
                    nu = e["D"] / e["D_over_nu"]
                    pn = RR.passes_needed(nd, q, RR.exit_target(fk * nu, att.get("e_ref"), q, s.theta))
                    hit = k + pn > b
                    if (e.get("test") == "pass_budget") != hit:
                        bad.append((k, nd, q, pn, e.get("test")))
                    n += int(e.get("test") == "pass_budget")
            pp = [x for x in s.piece_log for e in x.get("v3_passes", []) if e.get("test") == "pass_budget"]
            ev = [x for x in s.r4_log if x["ev"] == "pass_budget"]
            acted += n
            check("(3) exit acting budget %d (reject %s, dt %s): %d pass_budget rejects, each = recomputed rule, none in "
                  "pieces, events %d = counter %d %s" % (b, list(rej), dt, n, len(ev), s.v3cnt["r4_pass_budget"], bad[:2]),
                  not bad and not pp and len(ev) == n == s.v3cnt["r4_pass_budget"] and (n == 0 or len(s.piece_log) > 0))
    check("(3) the exit rule acted somewhere (%d rejects)" % acted, acted > 0)


M5 = types.SimpleNamespace(RHEM3=R5.RHEM5, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)
CAPS = dict(il_gate="on", il_gate_full_max=2.5, il_gate_piece_max=1.1, piece_floor_reads="D", v3_net_stop_reads="D")


def rate_inert():
  for caps in (CAPS, dict(CAPS, il_gate_full_max=0.8, il_gate_piece_max=0.5)):
    for nm, corr in T5.NETS[1:]:
        for opts, rej, dt in T5.NET_CASES:
            sa, sb = TP.Spy(), TP.Spy()
            a = TP.march(M5, dict(opts, **caps), dt, reject=rej, net=TP.StubNet(), corr=corr, hook=sa)
            M, F = factory(R5.RHEM5, lambda s: RR.install_rate_fix(s, mode="off"))
            x = TP.march(M, dict(opts, **caps), dt, reject=rej, net=TP.StubNet(), corr=corr, hook=sb)
            r4 = {k: v for k, v in x[0].v3cnt.items() if k.startswith("r4_")}
            a[0].v3cnt.update(r4)
            ok, why = TP.same(a, x)
            ok2, why2 = TP.same_events(sa.ev, sb.ev)
            check("(4) rate fix inert, net %s %s (reject %s, dt %s): == RHEM5 %s %s; plain-after-net passes %d, would "
                  "change %d" % (nm, opts, list(rej), dt, why, why2, r4["r4_rate_plain_after_net"], r4["r4_rate_changed"]),
                  ok and ok2)


def rate_acting():
    changed, tested = 0, 0
    for caps in (CAPS, dict(CAPS, il_gate_full_max=0.8, il_gate_piece_max=0.5),
                 dict(CAPS, il_gate_full_max=0.5, il_gate_piece_max=0.4)):
      for nm, corr in T5.NETS[1:] + (("-0.97 d", lambda d: -0.97 * d),):
        for opts, rej, dt in T5.NET_CASES:
            M, F = factory(R5.RHEM5, lambda s: RR.install_rate_fix(s, mode="on"))
            s, res, tr, calls = TP.march(M, dict(opts, **caps), dt, reject=rej, net=TP.StubNet(), corr=corr)
            seqs = [a["passes"] for step in tr.attfull for a in step] + [x.get("v3_passes", []) for x in s.piece_log]
            bad = []
            for P in seqs:
                for j in range(1, len(P)):
                    e, pv = P[j], P[j - 1]
                    if not (pv.get("net_on") and not e.get("net_on") and not e.get("phi_pre") and e["k"] >= 2):
                        continue
                    tested += 1
                    t = str(e.get("test") or "")
                    if "floor" in t:
                        continue
                    qd = e.get("q_d")
                    if ("rate_gt1" in t) != (qd is not None and qd > 1.0):
                        bad.append((e["k"], t, qd, e.get("q_D")))
            changed += s.v3cnt["r4_rate_changed"]
            check("(5) rate fix on, caps %s / %s, net %s %s (reject %s, dt %s): plain-after-net passes %d reject iff "
                  "q_d > 1 (%d changed) %s" % (caps["il_gate_full_max"], caps["il_gate_piece_max"], nm, opts, list(rej),
                                               dt, s.v3cnt["r4_rate_plain_after_net"], s.v3cnt["r4_rate_changed"],
                                               bad[:2]), not bad)
    check("(5) plain-after-net passes tested %d, decisions changed %d (> 0)" % (tested, changed), tested > 0 and changed > 0)


def with_eref():
    """(7) composition with cs_eref (A2 / A4): inert rule hooks + Eref == Eref alone, bit for bit; acting runs finish"""
    import cs_eref
    for rej, dt in TP.RUNS:
        Me, _ = factory(R3.RHEM3, lambda s: cs_eref.install(s))
        a = TP.march(Me, dict(preset="g10p"), dt, reject=rej)
        Mx, _ = factory(R3.RHEM3, lambda s: (RR.install_exit_rule(s, 3, act=False), cs_eref.install(s)))
        x = TP.march(Mx, dict(preset="g10p"), dt, reject=rej)
        a[0].v3cnt.update({k: v for k, v in x[0].v3cnt.items() if k.startswith("r4_")})
        ok, why = TP.same(a, x)
        My, _ = factory(R3.RHEM3, lambda s: (RR.install_exit_rule(s, 3, act=True), cs_eref.install(s)))
        y = TP.march(My, dict(preset="g10p"), dt, reject=rej)
        check("(7) HERM: inert exit + Eref == Eref alone (reject %s, dt %s) %s; acting: %d pass_budget, Eref pieces %d" % (
            list(rej), dt, why, y[0].v3cnt["r4_pass_budget"], y[0].v3cnt["cs_eref_pieces"]), ok)
    for nm, corr in T5.NETS[1:]:
        for opts, rej, dt in T5.NET_CASES:
            Me, _ = factory(R5.RHEM5, lambda s: cs_eref.install(s))
            a = TP.march(Me, dict(opts, **CAPS), dt, reject=rej, net=TP.StubNet(), corr=corr)
            Mx, _ = factory(R5.RHEM5, lambda s: (RR.install_rate_fix(s, mode="off"), cs_eref.install(s)))
            x = TP.march(Mx, dict(opts, **CAPS), dt, reject=rej, net=TP.StubNet(), corr=corr)
            a[0].v3cnt.update({k: v for k, v in x[0].v3cnt.items() if k.startswith("r4_")})
            ok, why = TP.same(a, x)
            My, _ = factory(R5.RHEM5, lambda s: (RR.install_rate_fix(s, mode="on"), cs_eref.install(s)))
            y = TP.march(My, dict(opts, **dict(CAPS, il_gate_full_max=0.8, il_gate_piece_max=0.5)), dt, reject=rej,
                         net=TP.StubNet(), corr=corr)
            check("(7) HERMES: inert rate fix + Eref == Eref alone, net %s %s (reject %s, dt %s) %s; acting (tight caps): "
                  "%d changed, Eref pieces %d, theta %d" % (nm, opts, list(rej), dt, why, y[0].v3cnt["r4_rate_changed"],
                                                         y[0].v3cnt["cs_eref_pieces"], y[0].v3cnt["cs_piece_theta"]), ok)


ARMCHK = r"""
import os, sys
sys.path.insert(0, %r)
os.environ.update(%r)
import r4_solver as S
s = S.settings(%r, os.environ)
if s["who"] == "HERMES":
    import il_gen_nocap
    import il_gen as G
    before = dict(G.K.DIAG_ARMS["IL2"]["opts"])
    S.arm_table(s)
    o = G.K.diag_arm_opts("IL2")
    print(repr((s, o["il_gate_full_max"], o["il_gate_piece_max"], o["piece_floor_reads"],
                G.K.DIAG_ARMS["IL2"]["expect"]["f3.piece_floor_reads"], before == G.K.DIAG_ARMS["IL2"]["opts"])))
else:
    print(repr((s,)))
"""


def armtab():
    def run(arm, env):
        r = subprocess.run([sys.executable, "-B", "-c", ARMCHK % (HERE, env, arm)], capture_output=True, text=True)
        return eval(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else ("ERR", r.stderr[-800:])
    x = run("A1", {})
    check("(6) A1: caps 2.5 / 1.1, piece_floor_reads D, expect D, rate on %s" % (x,),
          x[1:5] == (2.5, 1.1, "D", "D") and x[0]["rate"] == "on")
    x = run("A1", dict(R4_FIX_CAPS="off", R4_FIX_FLOOR="d", R4_FIX_RATE="off"))
    check("(6) A1 all fixes off: il_gen_nocap's table untouched (caps 1e300, floor d) %s" % (x,),
          x[1:6] == (1e300, 1e300, "d", "d", True))
    x = run("A3", dict(R4_BUDGET="19"))
    check("(6) A3: exit on, budget 19 %s" % (x,), x[0]["exit"] == "on" and x[0]["budget"] == 19)
    x = run("A3", {})
    check("(6) A3 without R4_BUDGET refused %s" % (x[0],), x[0] == "ERR")


def main():
    pure()
    exit_inert()
    exit_acting()
    rate_inert()
    rate_acting()
    with_eref()
    armtab()
    nf = sum(1 for _n, ok in TP.OK if not ok)
    print("test_r4: %d/%d %s" % (len(TP.OK) - nf, len(TP.OK), "OK" if nf == 0 else "FAILED"))
    return 0 if nf == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
