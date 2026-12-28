"""s8_herm31new.py -- (1) the NEW HERM(3,1) of the Section-8 spec (Sanaa 28 Dec, NEW_HERM31_AND_STARTUP_AS_PASTED.md) on the
locked 3-D HERM, behind a switch that is OFF by default; (2) the multistep comparators' start-up levels from the locked
HERM(1,2) start-up ramp.  Additive: installs on a scheme instance (rhem3.RHEM3 built by hermlocked.make with the lock-6
flag set), no locked file is edited.  Pure python at import.

(1) PIECE EXIT TEST (switch PIECE_EXIT, default False).  The locked 3-D HERM(3,1) = hermlocked FLAGS_LOCK6 (exit rule on
FULL steps, start_tol 3e-10, exact-estimate record; quintic predictor).  Its fallback pieces are rhem3._piece_v3
(stop rule v3): per pass k the decision rhem3._v3_decide(k, |d_k|, nu, q_k, tol_p, None), nu = 1 + |u^(0)| (u^(0) the
piece's initial iterate, rhem3.py:1721), tol_p = piece_floor = 3e-10: stop when |d_k| <= tol_p nu (any k); reject when
q_k > 1 (k >= 2); non-finite iterate; 60 passes.  NEW, in fallback pieces only: after pass k >= 2, if that decision is
'no decision' (the piece stop test does not hold and no failure test fired), the exit test of the full step:
    T_k = tol_p (1 + |u^(0)|) / min(1, q_k),   j_k = ceil(ln(|d_k| / T_k) / ln(1 / q_k)),  j_k = inf if q_k >= 1,
    reject the piece when k + j_k > B, B = 19 (hermlocked.BUDGET, the full step's B),
with j_k computed by hermlocked.passes_needed (the full step's own function, verbatim lock code).  A rejected piece goes
the way of a failed piece today: _piece_v3 raises _OneStepFail -> rhem3._onestep_1d halves it (depth <= 4: dt/32), at
depth 4 StepFail -> march3 ends the run as failed.  Nothing else changes (full step, start ramp, tolerances).
Records per run: sch.s8_piece = {exit_tests, exit_rejects}, sch.s8_piece_log (one row per test).  Note: _piece_v3 counts
every reject in v3cnt['n_reject_gt1'] and words its exception 'rate_gt1'; the pass entry's test is
'reject_piece_pass_budget' and s8_piece['exit_rejects'] separates the new rejects (n_reject_gt1 - exit_rejects = the
true rate > 1 rejects).
DEVIATIONS of the pasted text from the 3-D lock, recorded for Sanaa (not acted on, rule 0.4):
  (a) "T_k is the largest update that the piece stop test accepts": the 3-D piece stop (v3) is the PLAIN floor
      |d_k| <= tol_p nu (no min(1, q) factor; the 1-D piece stop is min(1, q) |d| <= tol_p (1 + |u|)).  The formula as
      pasted (with / min(1, q_k)) is implemented; the floor-only target tol_p nu is logged beside it (j_floor) so the
      difference can be judged (it changes j_k by at most ceil(1) = 1 pass).
      RULING (Sanaa 28 Dec evening): the exit test must predict the stop test the piece really uses, so in 3-D
      T_k = tol_p (1 + |u^(0)|), the PLAIN floor, without min(1, q).  Switch PIECE_TARGET: 'floor' (default, the ruling;
      all Stage 3/4 runs) | 'min1q' (the pasted formula; ONLY the Stage 2 d = 2 pilot, job 35030090 / tree 19296729,
      ran it -- a declared deviation of that pilot).  The other form is logged beside the acting one (T_alt, j_alt).
  (b) "present failure tests (q_k > 0.98 after three re-formations, 60 iterations, non-finite)": the 3-D v3 pieces have
      q_k > 1 at k >= 2 (one re-formation per pass, L at every iterate), 60 passes and non-finite -- those stay as they
      are (the 0.98 / three-re-formations rule is the 1-D one).  RULING (28 Dec evening): kept (q > 1).
NEW COUNT (ruling 28 Dec evening): sch.s8_piece['end_dt32'] (the run ended because a fallback piece failed at dt/32),
sch.s8_piece['end_dt32_exit_only'] (... and EVERY piece failure of that last fallback chain was a piece exit rejection:
the run ends at dt/32 because of exit rejections alone), with the chain's counts (s8_piece['end_chain']).

(2) START-UP LEVELS (ramp_levels).  rhem3.start_ramp1d makes the levels t0 + dt, t0 + 2 dt, t0 + 3 dt by the one-step
member (HERM(1,2)): sub-steps dt/16, dt/16, dt/8, dt/4, dt/2 to t0 + dt, then two half-steps per further level, every
sub-step solved by rhem3._onestep_1d (the ramp's start_tol, = 3e-10 on the lock, in place of tol_p).  ramp_levels runs
EXACTLY that sequence of _onestep_1d calls (component 'start' of the HERM scheme's ledger) and continues the
two-half-step rule to as many levels as the method needs (SBDF5 / Adams-Pade 5: t0 .. t0 + 4 dt).  The first three
levels are bit-identical to start_ramp1d's (test_s8_herm.py).  One call per (case, dt): every multistep method of that
case and dt gets the same levels.  Start-up work stays outside C (the scheme's 'start' component; returned counts)."""
import math
import time

from integrators.scheme import hermlocked as HL

PIECE_EXIT = False                       # the switch (Sanaa: off by default)
PIECE_TARGET = "floor"                   # T_k form: 'floor' = tol_p nu (ruling 28 Dec evening) | 'min1q' = / min(1, q)
BUDGET = HL.BUDGET                       # B = 19, the full step's
COLS = ("k", "nd", "nu", "q", "tol_p", "target", "T", "j", "T_alt", "j_alt", "budget", "acted")
TARGETS = ("floor", "min1q")


def piece_target(tol_p, nu, q, mode=None):
    """T_k: 'floor' -> tol_p (1 + |u^(0)|) (the 3-D piece stop test, ruling 28 Dec evening); 'min1q' -> the pasted
    tol_p (1 + |u^(0)|) / min(1, q_k).  mode None -> the module switch PIECE_TARGET"""
    mode = PIECE_TARGET if mode is None else mode
    if mode not in TARGETS:
        raise ValueError("piece_target: mode %r not in %s" % (mode, TARGETS))
    T = float(tol_p) * float(nu)
    if mode == "min1q" and q is not None and q > 0:
        T = T / min(1.0, float(q))
    return T


def piece_exit_decide(res, it, nd, nu, q, floor, budget, mode=None):
    """pure: the decision of the locked piece test `res` -> (result, info).  Acts only on 'no decision' at k >= 2 with a
    rate (the full-step exit_decide's guard)"""
    mode = PIECE_TARGET if mode is None else mode
    if res != (None, None) or it < 2 or q is None:
        return res, None
    alt = "min1q" if mode == "floor" else "floor"
    T = piece_target(floor, nu, q, mode)
    j = HL.passes_needed(nd, q, T)
    Ta = piece_target(floor, nu, q, alt)
    ja = HL.passes_needed(nd, q, Ta)
    hit = (it + j) > int(budget)
    info = dict(k=int(it), nd=float(nd), nu=float(nu), q=float(q), tol_p=float(floor), target=mode, T=T,
                j=(None if j == math.inf else int(j)), T_alt=Ta, j_alt=(None if ja == math.inf else int(ja)),
                budget=int(budget), acted=bool(hit))
    return (("reject", "piece_pass_budget") if hit else res), info


def install_piece_exit(sch, budget=BUDGET, on=None, target=None):
    """the NEW HERM(3,1) piece rule on one lock-6 scheme instance.  on None -> the module switch PIECE_EXIT; target None
    -> the module switch PIECE_TARGET"""
    on = PIECE_EXIT if on is None else bool(on)
    target = PIECE_TARGET if target is None else target
    if target not in TARGETS:
        raise ValueError("install_piece_exit: target %r not in %s" % (target, TARGETS))
    sch.s8_piece = dict(on=on, target=target, exit_tests=0, exit_rejects=0, budget=int(budget),
                        piece_fail_exit=0, end_dt32=False, end_dt32_exit_only=False, end_chain=None)
    sch.s8_piece_log = []
    if not on or getattr(sch, "s8_piece_installed", False):
        return sch
    if not HL.is_rhem3(sch) or not getattr(sch, "hl_installed", False):
        raise TypeError("install_piece_exit: needs a hermLOCKED rhem3 scheme (hermlocked.make / install first)")
    from integrators.scheme import rhem3 as R3
    ctx = {"piece": False, "hit": False}
    pv, dv, ov = sch._piece_v3, sch._v3_decide, sch._onestep_1d

    def _piece_v3(*a, **k):
        keep, ctx["piece"] = ctx["piece"], True
        keeph, ctx["hit"] = ctx["hit"], False
        try:
            return pv(*a, **k)
        except Exception:
            if ctx["hit"] and sch._subnet_live:          # this piece failed BY the new exit test (record only)
                sch.s8_piece["piece_fail_exit"] += 1
            raise
        finally:
            ctx["piece"], ctx["hit"] = keep, keeph

    def _onestep_1d(u0, t0, h, depth=0):                 # record only: the dt/32 end and its cause
        if depth != 0 or not sch._subnet_live:
            return ov(u0, t0, h, depth=depth)
        c0, e0 = sch.halve_cnt["fallback"], sch.s8_piece["piece_fail_exit"]
        try:
            return ov(u0, t0, h, depth=depth)
        except R3.StepFail as ex:
            if "after 4 halvings" in str(ex):
                nfail = sch.halve_cnt["fallback"] - c0 + 1     # halvings of this chain + the final dt/32 failure
                nexit = sch.s8_piece["piece_fail_exit"] - e0
                sch.s8_piece.update(end_dt32=True, end_dt32_exit_only=bool(nexit == nfail),
                                    end_chain=dict(t0=float(t0), h=float(h), piece_failures=int(nfail),
                                                   exit_failures=int(nexit)))
            raise

    def _v3_decide(it, nd, nu, q, floor, e_ref=None):
        res = dv(it, nd, nu, q, floor, e_ref)
        if not (ctx["piece"] and sch._subnet_live):          # fallback pieces only (never the start ramp, never a full step)
            return res
        new, info = piece_exit_decide(res, it, nd, nu, q, floor, budget, target)
        if info is None:
            return res
        sch.s8_piece["exit_tests"] += 1
        sch.s8_piece["exit_rejects"] += int(info["acted"])
        ctx["hit"] = ctx["hit"] or bool(info["acted"])
        sch.s8_piece_log.append(info)
        return new

    sch._piece_v3 = _piece_v3
    sch._v3_decide = _v3_decide
    sch._onestep_1d = _onestep_1d
    sch.s8_piece_installed = True
    return sch


def make_herm31(prob, piece_exit=None, target=None, **opts):
    """HERM(3,1) as Section 8 runs it: hermlocked lock 6 (+ the new piece rule when the switch is on)"""
    sch = HL.make(prob, HL.FLAGS_LOCK6, **opts)
    return install_piece_exit(sch, on=piece_exit, target=target)


# ------------------------------------------------------------------------------------------------ start-up levels
def ramp_levels(sch, u0, t0, dt, nlev):
    """levels [(t0, u0), (t0 + dt, u1), ..., (t0 + (nlev - 1) dt, u_(nlev-1))] by the HERM(1,2) start-up ramp of the
    locked scheme `sch` (rhem3.start_ramp1d's sequence of _onestep_1d calls, continued).  Returns (levels, record);
    record['counts'] = the scheme's counter diff (start-up work, outside C)."""
    if nlev < 2:
        raise ValueError("nlev >= 2")
    s0, t0w = sch.cnt.snap(), time.perf_counter()
    sch._den = "Q23"
    hs = [dt / 16, dt / 16, dt / 8, dt / 4, dt / 2]
    u, t = u0, t0
    sch._sub_kind = "ramp"
    with sch.led.component("start", sticky=True):
        for hh in hs:
            u = sch._onestep_1d(u, t, hh)
            t += hh
            sch.cnt.d["n_rampsteps"] += 1
        levels = [(t0, u0), (t0 + dt, u)]
        for k in range(nlev - 2):
            tk = t0 + (k + 1) * dt
            uk = levels[-1][1]
            uh = sch._onestep_1d(uk, tk, 0.5 * dt)
            uk2 = sch._onestep_1d(uh, tk + 0.5 * dt, 0.5 * dt)
            sch.cnt.d["n_rampsteps"] += 2
            levels.append((tk + dt, uk2))
    rec = dict(kind="s8_ramp_levels", nlev=int(nlev), dt=float(dt), t_levels=[float(x[0]) for x in levels],
               wall_s=time.perf_counter() - t0w, counts=sch.cnt.diff(s0),
               start_tol=float(sch.floor_knobs["start_tol"]))
    return levels, rec
