"""integrators.scheme.rhem3 -- the THREE-STEP order-5 member (rHEM3, the 1-D "SANAA-5" exact scheme) on the 3-D lane, a
sibling of the production two-step scheme (scheme/rhem2.py, unchanged).  Element table and open items: scheme/RHEM3.md.

Step (W-form, X = dt L, W = EW / E, N(u) = f(u) - L u, Ndot(u) = J(u) f(u) + f_t - L f(u)):
    u - dt W1(X) N(u) - dt^2 Wd(X) Ndot(u) = (P/E)(X) u_n + dt W0(X) N_n + dt Wm1(X) N_{n-1} + dt Wm2(X) N_{n-2}
    E(z) = 1 - (3/5) z + (3/20) z^2 - (1/60) z^3   (Pade (2,3)),   P = [1, 2/5, 1/20],  EW1 = [307/540, -3/20, 1/60],
    EW0 = [19/40, 1/20], EWm1 = [-1/20], EWm2 = [7/1080], EWd = [-19/180, 1/60], EW_omega = [3/10]
    (exact rationals in weights/rhem3_Q23.json, sha256 asserted against weights/SHA256.txt).
E^-1 by partial fractions: one real pole and one complex pair -> one REAL and one COMPLEX shifted solve
(I - g dt L) w = v per action (prob's Lmake(u).solve; on the 3-D stack the exact-energy-row MG-GMRES of
rhs/jaxfluids_heat.L3D, complex128 for the complex shift).

The step is the 1-D reference integrators/sanaa/rhem3.py (HighOrderIntegration_18oct_v2, RHEM3._step_core) in its f-form:
  r     = P(X) u_n + h EW0(X) N_n + h EWm1(X) N_{n-1} + h EWm2(X) N_{n-2}       (one Horner pass, at the step's L)
  G(u)  = u - E^-1 [ r + h EW1(X) N(u) + h^2 EWd(X) Ndot(u) ]                   (one action per pass)
  predictor: 'rational' (cubic N-extrapolation through the explicit step, ONE action) | 'quintic' (action-free quintic
             Hermite extrapolation of u) | 'ml3' (quintic + the Step-1 net), guard: admissible and
             |u^P - u_n| <= 3 |u_n - u_{n-1}| + 0.5 |u_n|, else the rational predictor (free predictors), else 2 u_n - u_{n-1}
             if admissible, else u_n.  First step (no estimate yet): rational.
  passes: Picard u <- u - G(u) with the contraction-rate stop  fac(q) |du_k| <= theta e_prev  or |du_k| <= tol (1 + |u^P|),
          fac = q ('q') or q / (1 - q), q = min(0.9, q) ('exact'); q = the carried rate on pass 0, then the measured ratio
          |du_k| / |du_{k-1}| (secant rate when a pass net is on).  Cap 60 passes.
  L: at the predictor ('pred', the 3-D production rule: one re-linearisation per step; DEFAULT), at every iterate
     ('iterate', the 1-D default) or when the pass was slow ('adaptive'); record field Lfresh.
  Newton fallback: 'predicted' (the 3-D two-step production rule: rho = W1(0) dt |(J - L) dP| / |dP| > 0.5 before a pass
     -> Newton-GMRES for the rest of the step; DEFAULT) or 'measured' (the 1-D rule: measured rate > picard_rate -> L
     refresh (iterate / adaptive), then Newton-GMRES).
  estimate: alpha = -1/36 N_{n-2} + 1/4 N_{n-1} + 1/4 N_n + 1/2 h Ndot_n - 17/36 N_{n+1} + 1/6 h Ndot_{n+1};
     e_sharp = h |E^-1 EW_omega alpha| (ONE action) or the learned estimate e_bound 10^min(0, net) (est_net).
Start (the two-step production rules, plan decision D9): 'half2' (default) or 'ramp<K>' by the two-step package's one-step
member to t0 + dt, then ONE tight two-step step to t0 + 2 dt, then the first three-step step tight (damped Newton to
1e-9 (1 + |u|)), Newton guess the guarded predictor or u_n (tight_guess='u_n').  'exact' history (u1, u2 given) is
offered for identity tests; option first='estimate' gives the 1-D first step (estimate at the predictor, then passes).
StepFail -> scheme/march3.py halves dt and restarts.

Control flow is host-driven, exactly like the production two-step scheme and L3D: every stop test, guard and switch
reads a float on the host, and the GMRES Arnoldi (inner shifted solves and the outer Newton) keeps its Hessenberg on the
host.  The vector kernels (quintic extrapolation, alpha, pole combination) are jitted with h / weights as traced scalars
when prob.xp is jax.numpy (retraces counted); the primitives (f, J v, L v, solves) are prob's own jitted functions.
Every primitive is counted twice: rhem2-compatible Counters (plus n_pass, n_Lrefresh, ...) and the ledger3d Ledger
(component, key) that prices the run (Cmeas).  Pure python at import (numpy; jax only through prob.xp).
"""
import hashlib as _hashlib
import json as _json
import math
import os as _os
import sys as _sys
import time
from fractions import Fraction as Fr

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_SIROOT = _os.path.dirname(_os.path.dirname(_HERE))
if _SIROOT not in _sys.path:
    _sys.path.append(_SIROOT)
from integrators.scheme import rhem2 as R2  # noqa: E402
from integrators.tools import ledger3d as LG  # noqa: E402

StepFail = R2.StepFail

# ------------------------------------------------------------------------------------------------ coefficients (exact)
_WDIR = _os.path.join(_os.path.dirname(_HERE), "weights")
_WFILE = _os.path.join(_WDIR, "rhem3_Q23.json")


def _load_coefficients():
    raw = open(_WFILE, "rb").read()
    sha = _hashlib.sha256(raw).hexdigest()
    rec = {}
    for ln in open(_os.path.join(_WDIR, "SHA256.txt"), encoding="utf-8"):
        p = ln.split()
        if len(p) >= 2 and not ln.startswith("#"):
            rec[p[1]] = p[0]
    assert rec.get("rhem3_Q23.json") == sha, ("weights/rhem3_Q23.json changed: sha256", sha, rec.get("rhem3_Q23.json"))
    d = _json.loads(raw.decode("utf-8"))["coefficients"]
    return {k: [Fr(x) for x in v] for k, v in d.items()}


EX3 = _load_coefficients()
for _k, _n in (("E", 4), ("P", 3), ("EW1", 3), ("EW0", 2), ("EWm1", 1), ("EWm2", 1), ("EWd", 2), ("EWom", 1),
               ("ALPHA3", 6), ("PRED3_N", 4), ("PRED3_ND", 4), ("QUINTIC", 6)):
    assert len(EX3[_k]) == _n, (_k, EX3[_k])
# the scheme's order conditions, exact (a transcription error cannot pass): E(0) = 1, P(0) = 1 and
# P(0) + EW1(0) + EW0(0) + EWm1(0) + EWm2(0) consistency on u = const / u = t at x = 0 (sum of N-weights = 1)
assert EX3["E"][0] == 1 and EX3["P"][0] == 1
assert EX3["EW1"][0] + EX3["EW0"][0] + EX3["EWm1"][0] + EX3["EWm2"][0] == 1, "N-weights at x = 0 must sum to 1"
assert sum(EX3["QUINTIC"][0::2]) == 1, "quintic extrapolation weights on u must sum to 1"
C3 = {k: [float(x) for x in v] for k, v in EX3.items()}
HEM3 = {k: C3[k] for k in ("E", "P", "EW1", "EW0", "EWm1", "EWm2", "EWd", "EWom")}
ALPHA3, PRED3_N, PRED3_ND, QUINTIC = (tuple(C3[k]) for k in ("ALPHA3", "PRED3_N", "PRED3_ND", "QUINTIC"))
W1_0 = C3["EW1"][0] / C3["E"][0]                      # W1(0) = 307/540: the contraction factor of the passes at x = 0

STOP_BOUNDS = ("q", "exact")
STOP_BOUND_CODE = {"q": 0.0, "exact": 1.0}
STOP_QCAP = 0.9
PASS_CAP = 60
PICARD_RATE_PRED = 0.5                                # 'predicted' fallback threshold (the two-step production value)
TIGHT = R2.TIGHT


def stop_factor(rate, bound):
    """multiplier of |du_k| in the stop test (1-D rhem3.stop_factor, statement for statement)"""
    if bound == "q":
        return rate
    q = float(rate)
    if not math.isfinite(q) or q < 0.0:
        q = STOP_QCAP
    q = min(STOP_QCAP, q)
    return q / (1.0 - q)


def _pf3():
    """poles / residues / shifts of 1/E for the Pade (2,3) denominator: numpy roots + 3 Newton polishes on E (rhem2._pf)"""
    import numpy as np
    E = C3["E"]
    Ef = lambda x: E[0] + E[1] * x + E[2] * x ** 2 + E[3] * x ** 3          # noqa: E731
    Ep = lambda x: E[1] + 2 * E[2] * x + 3 * E[3] * x ** 2                  # noqa: E731
    roots = np.roots(E[::-1])
    re_ = [complex(r) for r in roots if abs(r.imag) < 1e-12]
    up = [complex(r) for r in roots if r.imag > 1e-12]
    assert len(re_) == 1 and len(up) == 1, roots
    out = []
    for r in (re_[0].real, up[0]):
        for _ in range(3):
            r = r - Ef(r) / Ep(r)
        A = 1.0 / Ep(r)
        out.append({"rho": complex(r), "A": complex(A), "g": complex(1.0 / r), "c": complex(-A / r)})
    return out


PF3 = _pf3()
G1, C1 = PF3[0]["g"].real, PF3[0]["c"].real
G2, C2 = PF3[1]["g"], PF3[1]["c"]
_C1_RAW = C1
C1 = 1.0 - 2.0 * C2.real                              # zeroth moment exact: c1 + 2 Re c2 = 1 / E(0) = 1 (rhem2 rule)
assert abs(C1 - _C1_RAW) <= 1e-13 * abs(_C1_RAW), (C1, _C1_RAW)
RHO1, RHO2 = PF3[0]["rho"].real, PF3[1]["rho"]
# 1/E(x) = sum_k A_k / (x - rho_k) checked at three points (the partial fractions are exact to rounding)
for _x in (-0.7, -3.0, -40.0):
    _e = 1.0 / (C3["E"][0] + C3["E"][1] * _x + C3["E"][2] * _x ** 2 + C3["E"][3] * _x ** 3)
    _pfv = C1 / (1.0 - G1 * _x) + 2.0 * (C2 / (1.0 - G2 * _x)).real
    assert abs(_pfv - _e) <= 1e-13 * abs(_e), (_x, _pfv, _e)

OPTIONS = {
    "pred": "rational",            # 'rational' | 'quintic' | 'ml3' (needs pred_net)
    "pred_fallback": True,         # free predictor failing the guard / the rate test -> the rational predictor
    "stop_bound": "exact",         # 'q' | 'exact'
    "picard_rate": 0.9,            # 'measured' rule threshold (1-D base value)
    "fallback": "predicted",       # 'predicted' (3-D production) | 'measured' (1-D)
    "newton_switch": True,         # 'measured': after the refreshes, switch to Newton-GMRES (False: fail the step, 1-D default)
    "L_at": "pred",                # 'pred' | 'iterate' | 'adaptive'
    "max_refresh": 3,
    "refresh_rate": 0.2,
    "first": "tight",              # first three-step step after a start: 'tight' (damped Newton) | 'estimate' (1-D)
    "tight_guess": "pred",         # 'pred' | 'u_n'  (Newton guess on the tight step)
    "cap_action": "fail",          # 60 passes reached: 'fail' (StepFail) | 'accept' (1-D: keep the last iterate)
    "newton": "on",                # 'on' | 'off' (Sanaa 2026-10-22): 'off' = no Newton anywhere (passes, start, first
                                   # step): Picard with L at the iterate; StepFail on non-contraction (see NO_NEWTON)
    "slow_passes": 2,              # newton 'off': this many consecutive passes with a measured rate > picard_rate fail
    "rules": "3d",                 # '3d' | '1d' (Sanaa 2026-10-22, refined): '1d' = the 1-D data lane EXACTLY (RULES_1D)
    "check_admissible": True,      # admissibility after every pass (3-D production); False = the 1-D loop
    "newton_tol": 1e-9,
    "est": "exact",                # 'exact' | 'ml' (needs est_net)
    "est_check": 32,
    "step_diag": False,            # True: the step record also carries pred_err = |u_P - u*| (one extra, uncounted norm:
                                   # a diagnostic of the probe / data logs, never on a priced run)
    "pass_secant": None,           # None: secant rate rules on iff a pass net is on (1-D v3 rule)
    "start": "half2",
    "pass_gate": 0.2,              # rules 'g7' with a pass net: the net runs only when the Phi-secant q_Phi > pass_gate
    "max_slow": 3,                 # rules 'g7': slow passes (0.98 < rate <= 1) allowed per attempt; the next one rejects
    "inloop_record": None,         # rules 'g7': None | callable(step context dict) called once per accepted formula step
                                   # (data lane only: the in-loop records; never on a priced run)
    "warm_start": "off",           # 'off' | 'on' (2026-10-22, design note item (h)): each shifted solve of E^-1 starts
                                   # from the previous solve of the same shift, role family and dt (WARM_FAMILY) instead
                                   # of 0; same operator, preconditioner, tolerance and cap.  'off' = bit-identical
    "substep_net": "off",          # 'off' | 'on' (3-D fallback study, spec experiments/S5_3d/spec/FALLBACK_STUDY_3D_spec.md
                                   # v1 section 1A): the pass net (NN2) also inside the sub-step FALLBACK solves
                                   # (_onestep_1d_solve, never the start ramp), on passes k > 0 whose g7 gate secant
                                   # q_Phi > pass_gate; rate / refresh / stop tested on the applied update D_k = d_k + c_k;
                                   # a non-finite correction -> c_k = 0 for that pass (counted).  'off' = bit-identical
    "fallback_schedule": "ramp",   # 'ramp' | 'halves' (ARK3 comparator spec v2 section 1b, Sanaa 1 Nov): the pieces of
                                   # the sub-step FALLBACK of a rejected macro step: 'ramp' = SUBSTEP_SIZES_1D x dt (the
                                   # adopted rule, default); 'halves' = SUBSTEP_SIZES_HALVES x dt (dt/2, then dt/2 from the
                                   # end of the first half).  The nested halving of a failed piece is unchanged (depth
                                   # <= 4).  The start ramp is never affected.  'ramp' = bit-identical
    "piece_reject": "substep_1d",  # the rejection rule of a sub-step FALLBACK piece (ARK3 comparator spec v2 1b, Sanaa
                                   # 1 Nov: a recorded, named choice): 'substep_1d' = today's one-step-member solver rules
                                   # (rate > picard_rate after 3 refreshes; 60 passes; a non-finite iterate; an
                                   # inadmissible / non-finite end state; a solver exception) -- default, bit-identical;
                                   # 'rate_gt1' = the same + a pass rate > 1 rejects the piece at once (the full-step g7
                                   # attempt's rule 7a analogue).  The start ramp always uses 'substep_1d'
    "piece_start": "auto",         # the initial iterate of the two top-level halves of the 'halves' fallback (ARK3
                                   # comparator spec v2 1b + DESIGN_halving_start_history_20261101.md section 4, Sanaa
                                   # 1 Nov): 'auto' (default, today: Taylor-2 / rational / u0) | 'uq_half' (S1: piece 1
                                   # [t_n, t_n + dt/2] starts from the quintic Hermite u_Q through (u_(n-2), u_(n-1), u_n)
                                   # and their f, evaluated at the piece end) | 'hermite3' (S2: piece 2 [t_n + dt/2,
                                   # t_(n+1)] starts from the non-uniform quintic Hermite through (u_(n-1), u_n,
                                   # u_(n+1/2)) and their f, evaluated at t_(n+1)).  Guarded (admissible and |v - u0| <=
                                   # 3 |u_n - u_(n-1)| + 0.5 |u_n|, the predictor's guard) -> 'auto'.  Other pieces: 'auto'
    "jf": "exact",                 # 'exact' | 'fd' (spec experiments/S5_3d/spec/HALVES_FD_RELSTOP_spec.md v1 1.3a, Sanaa
                                   # 3 Nov): every J(u) v of the scheme (passes, estimate, history, pieces, start ramp --
                                   # all go through RHEM3.jvp) by the forward difference [f(u + eps v) - f(u)] / eps,
                                   # eps = sqrt(eps_mach) (1 + |u|) / |v| (|.| = the scheme norm), f(u) reused from the
                                   # scheme's last f calls (FD_CACHE entries, by identity), so ONE extra f per J.f
                                   # (ledger key 'f_fd'; a cache miss costs one more, key 'f_fd_base').  hvp unchanged
                                   # (Newton paths only).  'exact' = bit-identical
    "piece_stop": "abs",           # 'abs' | 'relative' (same spec 1.3b): the stop of a sub-step FALLBACK piece.  'abs' =
                                   # min(1, rate) |D_k| <= 1e-7 (1 + |u^P|) (today, bit-identical); 'relative' =
                                   # F(q) |D_k| <= theta_piece e_piece, F = q/(1-q), q = min(0.98, rate) (pass 0: rate
                                   # 1 -> q 0.98), theta_piece = 0.1, e_piece = e_ref (h_piece / dt_ref)^5, OR the floor
                                   # |D_k| <= PIECE_FLOOR (1 + |u^P|) (PIECE_FLOOR = S5_PIECE_FLOOR, default 1e-9; option
                                   # 'piece_floor' overrides it).  e_ref = the estimate the rejected attempt's stop rule
                                   # used (lagged e_prev, or the first-step estimate at the predictor); when that is
                                   # unavailable the last finite estimate of the run (carried, with its own dt); when
                                   # none exists yet the 'abs' rule (counted).  The start ramp always keeps 'abs'
    "pred_after_fallback": "rational",   # 'rational' | 'free' (same spec, Sanaa's addition 3 Nov): the predictor of the
                                   # formula step right AFTER a sub-step fallback (e_prev None, the history u_(n-2),
                                   # u_(n-1), u_n complete).  'rational' = today (every e_prev-None step uses the rational
                                   # predictor, bit-identical); 'free' = o['pred'] there too (e.g. 'quintic', with its
                                   # guard).  The first step after the START always uses the rational predictor
    "inexact": "off",              # 'off' | 'on' (same spec, scope addition 3 Nov): the shifted solves of the passes of a
                                   # g7 attempt (pass k >= 1) and of a sub-step FALLBACK piece (pass k >= 1) stop at the
                                   # true relative residual tol_k = max(INEXACT_FLOOR, min(INEXACT_CAP, INEXACT_ETA |D_(k-1)|
                                   # / (1 + |u^P|))) (|.| = the scheme norm, D_(k-1) the update just applied) instead of
                                   # S5_SOLVE_TOL; pass 0, predictor, estimate, history, start ramp: S5_SOLVE_TOL.  Every
                                   # such solve logged (role, shift, tol, iterations, true residual).  'off' = bit-identical
    "skip_after_fallback": "off",  # 'off' | 'on' (same spec, scope addition 3 Nov; a g7 rule change approved for the new
                                   # arm): after a macro step that fell back, the next steps go straight to the halves
                                   # fallback (no full-dt attempt) until SKIP_M - 1 steps were skipped (the SKIP_M-th step
                                   # after the fallback attempts the full dt) or the last fallback's predicted full-dt
                                   # pass rate q_hat = max over its ok top-level pieces of (dt / h_p) q_(p,1) < SKIP_QHAT
                                   # (q_(p,1) = the piece's pass-1 rate).  'off' = bit-identical
    # ---- floor knobs (spec HALVES_FLOORFIX, 3 Nov: the error-floor diagnosis floor_checks/).  None = today's constant
    # (bit-identical); every value is recorded in scheme_options and in the run row.
    "start_tol": None,             # the stop of the START RAMP one-step-member solves: min(1, rate) |D_k| <= start_tol
                                   # (1 + |u^P|); None = START_TOL_1D (1e-7)
    "piece_abs_tol": None,         # the 'abs' stop of a sub-step FALLBACK piece (piece_stop 'abs', and 'relative' without
                                   # an estimate): min(1, rate) |D_k| <= piece_abs_tol (1 + |u^P|); None = START_TOL_1D
    "piece_floor": None,           # piece_stop 'relative': the floor |D_k| <= piece_floor (1 + |u^P|); None = PIECE_FLOOR
    "stop_unified": "off",         # 'off' = today (bit-identical) | 'on' (spec G10_STOP_FIX v2.3, preset 'g10s'): ONE stop
                                   # rule (function stop_unified) for full steps and fallback pieces: relative F(q) |D_k| <=
                                   # 0.1 e_ref OR floor F(q) |D_k| <= floor (1 + |u^P|).  e_ref(h), full step or piece = the
                                   # most recent accepted estimate of any kind e_last (h / h_last)^5 (full step: the bound
                                   # estimate at its accepted state; piece: EW_omega(0) h |alpha| over four equal levels of
                                   # accepted pieces, alpha_parts + ALPHA3, no extra solve); none (floor alone) only until the
                                   # first estimate exists.  est_first is never computed; pass 0 of the first attempt after
                                   # the start or a fallback uses rate 1.  Records: e_ref_used, e_ref_src, the piece estimate
    "piece_theta": None,           # piece_stop 'relative': theta_piece; None = PIECE_THETA (0.1)
    "inexact_floor": None,         # inexact 'on': tol_k floor; None = INEXACT_FLOOR (= S5_SOLVE_TOL)
    "inexact_cap": None,           # inexact 'on': tol_k cap; None = INEXACT_CAP (1e-6)
    "inexact_eta": None,           # inexact 'on': tol_k = eta |D_(k-1)| / (1 + |u^P|); None = INEXACT_ETA (0.1)
    "piece_eref": "attempt",       # piece_stop 'relative': where e_ref comes from.  'attempt' = today (the rejected
                                   # attempt's estimate, else carried, else none).  'capped' (bug fix, floor_checks/04, 3
                                   # Nov): e_ref = min(attempt estimate, the last ACCEPTED formula step's estimate scaled to
                                   # this dt by (dt / dt_acc)^5); the source recorded per piece ('accepted_cap' when the cap
                                   # bit, 'attempt_uncapped' when no accepted step exists yet)
    "piece_stop_cap": None,        # piece_stop 'relative': None = today (a theta stop needs only F(q) |D| <= theta e_piece);
                                   # a float c (bug fix, floor_checks/04: 1e-7 = the old absolute rule) = a theta stop also
                                   # needs min(1, q) |D| <= c (1 + |u^P|) (the floor stop is unchanged)
    "member_only": "off",          # 'off' | 'on' (piece-member order arm only): every macro step goes straight to the
                                   # sub-step fallback path (no full-dt attempt); with fallback_schedule 'whole' each step
                                   # is ONE one-step-member solve of size dt.  'off' = bit-identical
    "piece_halve": "on",           # 'on' | 'off': 'off' = a failed fallback piece is NOT halved (the run fails, recorded);
                                   # the start ramp keeps its halving.  'on' = today (bit-identical)
    "start_exact": "off",          # 'off' | 'on': the start from EXACT history (the order-demonstration arm only): the
                                   # levels t0, t0 + dt, t0 + 2 dt given by RHEM3.exact_start_fn(t0, dt) -> (u1, u2) (set
                                   # by the driver: reference states), through exact_history; the ramp is not run.
                                   # 'off' = the start ramp (bit-identical)
    "jf_est": "same",              # 'same' | 'exact': with jf 'fd', 'exact' keeps the EXACT J.f inside the embedded
                                   # estimate (ledger component 'est': the accepted-state estimate and the first-step
                                   # estimate); 'same' = the jf rule everywhere (bit-identical).  The full-step floor is
                                   # the existing option 'newton_tol' (1e-9); theta the existing keyword 'theta' (0.1)
    # ---- beat_ark3_night levers (spec BEAT_ARK3_NIGHT_20261104, 4 Nov).  Every default = today (bit-identical).
    "est_mode": "sharp",           # 'sharp' | 'bound': the embedded estimate of an ACCEPTED formula step.  'sharp' = today
                                   # e = h |E^-1 EW_omega alpha| (ONE E^-1 action per kept step); 'bound' = the action-free
                                   # e_bound = EW_omega(0) h |alpha| (already computed today, record only) is used as e_prev
                                   # (no E^-1).  The first-step estimate (est_first) is unchanged
    "solve_tol": None,             # None = today (S5_SOLVE_TOL for every solve not under the inexact rule); a float = every
                                   # such solve (pass 0, predictor, estimate, history, pieces' pass 0, start ramp) stops at
                                   # that TRUE relative residual through L3D.solve_tx (same operator, preconditioner, cap)
    "L_refresh": "iterate",        # 'iterate' | 'frozen' | 'every' (order diagnostics, lever 5): 'iterate' = today (rules
                                   # 'g7': L and the history part r re-formed at every iterate; pieces: at pass 0 and on
                                   # slow passes, at most 3 times); 'frozen' = L (and r) kept at the attempt's start point
                                   # (g7: the predictor; a piece: its u0) -- the W-form with a lagged L; 'every' = the
                                   # pieces ALSO re-form L at every iterate (no cap), so a converged piece solves the member
                                   # with L at its own root (the formula step already does).  The start ramp never changes
    "L_mode": "heat",              # 'heat' | 'zero' (order diagnostic, lever 5): 'heat' = today (L = the exact heat
                                   # Jacobian, rhs/jaxfluids_heat.L3D); 'zero' = L = 0 (X = 0: every rational weight at its
                                   # x = 0 value, E^-1 = identity, the whole f in N; Picard on the full f): removes the
                                   # stiffness of the weights, so stiff order reduction cannot act (a small-dt arm only)
    "pass_accel": "off",           # 'off' | 'anderson' (lever 2, R4 arms L2-1 + L2-3, a DECLARED bundle): rules 'g7', NO pass
                                   # net: the full-step attempt's passes by classical Anderson acceleration (type II,
                                   # _aa_corr, ported verbatim from 203d8e32) with (L2-1) the stop and the rate tested on the
                                   # RESIDUAL d_k = Phi(u_k) - u_k, never on the accelerated update, the accepted iterate
                                   # u_k + d_k; (L2-3) a windowed rate test: no rate rejection on passes k <= aa_depth, then
                                   # reject when |d_k| > |d_(k-2)| or |d_k| > 3 |d_0|.  Pieces / start unchanged.  'off' =
                                   # today (bit-identical)
    "aa_depth": 4,                 # Anderson depth m
    "aa_mix": 1.0,                 # Anderson mixing beta (1 = undamped)
    "einv_pair": "off",            # 'off' | 'on' (lever 3, R2 item FU): the real and the complex shifted solve of every
                                   # E^-1 action (pole pair of 1/E) as ONE fused lockstep GMRES (rhs/pair_solve.py,
                                   # L3D.solve_pair): same operator, preconditioner, tolerance rule (inexact / solve_tol /
                                   # S5_SOLVE_TOL) and warm guesses; ledger: solve_r + solve_c counted, ONE gmres_it_pair per
                                   # lockstep iteration.  The two-step package's start members (den E3) unchanged.
                                   # 'off' = today (bit-identical)
    # ---- named rule presets (spec experiments/S5_3d/spec/G10_LOCK_AND_FULLRUN_spec.md v1, Sanaa 4 Nov).  None = today
    # (bit-identical: no option is touched).
    "preset": None,                # None | 'g10': ONE option selects every switch of the preset (PRESETS[name]); the
                                   # preset's switches WIN over every other option, explicit ones included (the g7 rule
                                   # set's own pred 'rational' among them); rules must be 'g7'.  The only way to change a
                                   # preset switch is preset_override
    "preset_override": None,       # None | {switch: value}: replaces the named preset switches (keys must be preset keys;
                                   # e.g. the identity stage's g10 minus switch 7 and minus the e_ref bug fix)
    # ---- stop rule v3 TEST (spec experiments/S5_3d/spec/G10_STOP_FIX_v3_TEST_spec.md, Sanaa 9 Nov; preset 'g10p').
    # 'off' = today (bit-identical: no line of the g10 / g10s paths changes).
    "stop_v3": "off",              # 'off' | 'on' (spec v1.1, Sanaa 9 Nov ~21:00): full steps (_passes_v3) and fallback
                                   # pieces (_piece_v3): L re-formed ONCE per pass at the current iterate (pass 0: at the
                                   # predictor / the piece's initial iterate), i.e. ONE map Psi(u) = Phi(u; L(u)); plain
                                   # floor |D_k| <= floor nu (newton_tol / piece_floor, no F(q)); never a stop / reject on
                                   # the pass-0 -> 1 ratio; reject at q > 1 from pass 2; full steps: relative stop
                                   # F(q)|D_k| <= theta e_ref, e_ref = the last ACCEPTED full step's estimate at the SAME dt
                                   # (no scaling), none -> floor only; pieces: no relative stop; a rejected attempt goes
                                   # straight to the halves fallback (no retry)
    "v3_net_stop_reads": "D",      # 'D' | 'd' (merge of 10 Nov, OPEN QUESTION for Sanaa -- not decided here): with stop_v3
                                   # and an NN2 v2.1 pass net, what the floor / stop / reject of _passes_v3 / _piece_v3
                                   # read: 'D' = the applied update D_k = d_k + c_k and q = |D_k| / |D_(k-1)| (the merge
                                   # f8dbba3c, default, unchanged); 'd' = the plain update d_k alone and q = |d_k| /
                                   # |d_(k-1)|.  The iterate is u + D_k either way.  No net: d_k = D_k, bit-identical
    "v3_phi_pretest": "on",        # 'on' | 'off' (Sanaa 11 Nov: the g7 rule 3 / g6 "plain Phi tested before the net",
                                   # HOI 1-D rhem3.py:817-831, restored in g10p and extended by Sanaa's order of 11 Nov
                                   # to the floor).  stop_v3 with an NN2 v2.1 pass net, FULL steps: on a pass whose gate
                                   # is open, BEFORE the net is called, the step stops with u_k + d_k (no net call, no
                                   # features, no net charge) if (i) |d_k| <= floor nu (the full-step floor / nu of
                                   # _v3_decide; stop 'phi_pre_floor'; overrides the 24 Oct "no plain-floor accept before
                                   # the net" rule) or (ii) from pass 2 with e_ref present, F(q_Phi) |d_k| <= theta e_ref
                                   # (q_Phi = the gate secant of _v3_net, F = fac_g7, q cap 0.98; stop 'phi_pre_theta').
                                   # Pieces: v3_phi_pretest_piece.  'off' = 4ff4bdab bit for bit.  No net: never read
    "v3_phi_pretest_piece": "floor",  # 'floor' | 'off' (Sanaa 11 Nov, explicit order; PIECES only, deliberately
                                   # overriding there the 24 Oct "no plain-floor accept before the net"): stop_v3 with an
                                   # NN2 v2.1 net in fallback pieces (substep_net 'on'), on a pass whose gate is open (the
                                   # full-step gate of _v3_net), BEFORE the net is called: |d_k| <= piece_floor nu (the
                                   # floor and nu of _v3_decide for pieces; v3 pieces have no e_ref) -> the piece stops
                                   # with u_k + d_k (stop 'phi_pre_floor'): no net call, no features, no net charge.  Full
                                   # steps: v3_phi_pretest.  'off' = 4ff4bdab bit for bit.  No net: never
                                   # read (bit-identical)
    "net_zero_mean": "on",         # 'on' | 'off' (Sanaa 11 Nov, "lock 2": ON for the production net path): the pass
                                   # net's correction c_k has EACH field's cell mean removed, c_k <- c_k - mean_f(c_k)
                                   # (fields on axis 0; a 1-D state is one field), BEFORE it is added (D_k = d_k + c_k),
                                   # at every place the net is applied (_net_corr: full steps, pieces, sub-step
                                   # fallback); charged one 'norm' + one 'axpy' of the state length per net call (= the
                                   # diagnostic arm C2's wrapper, bit for bit).  'off' = 929b91d5 bit for bit.  No net:
                                   # never read (bit-identical)
}
# g10 (LOCKED, spec G10_LOCK_AND_FULLRUN v1): g7 + these 7 switches.  Everything else is g7 / the driver's wiring (theta
# 0.1, q cap 0.98, <= 3 slow passes, full-step floor newton_tol 1e-9, halves fallback depth <= 4, NN2 gate 0.2, the start
# ramp with its 1e-7 stop, every other solve at S5_SOLVE_TOL), recorded per row by the drivers.
G10_SWITCHES = (
    (1, "J.f by finite difference everywhere", {"jf": "fd"}),
    (2, "relative piece stop + the e_ref bug fix (e_ref capped by the last accepted estimate; theta stop also under the "
        "old 1e-7 rule)", {"piece_stop": "relative", "piece_eref": "capped", "piece_stop_cap": 1.0e-7}),
    (3, "quintic Hermite predictor, also right after a fallback", {"pred": "quintic", "pred_after_fallback": "free"}),
    (4, "inexact solves on passes k >= 1", {"inexact": "on"}),
    (5, "skip the full-dt attempt after a fallback", {"skip_after_fallback": "on"}),
    (6, "warm-started shifted solves", {"warm_start": "on"}),
    (7, "estimate without an extra shifted solve", {"est_mode": "bound"}))
PRESETS = {"g10": {k: v for _n, _w, d in G10_SWITCHES for k, v in d.items()}}
PRESET_RULES = {"g10": "g7"}                            # the rule set every preset is defined on top of
# g10s (spec G10_STOP_FIX v2.3, Sanaa 8 Nov): g10 + the unified stop of full steps and
# pieces (option stop_unified; floors 1e-10 (1 + |u^P|) with F(q) inside; e_ref only from accepted full steps; no est_first;
# the 1e-7 piece cap removed).  The production g10 above is untouched.
G10S_SWITCHES = (
    ("U", "one stop rule for full steps and pieces: F(q) |D_k| <= 0.1 e_ref (accepted full-step estimates only) or "
          "F(q) |D_k| <= 1e-10 (1 + |u^P|); no estimate at the predictor; no 1e-7 piece cap",
     {"stop_unified": "on", "newton_tol": 1e-10, "piece_floor": 1e-10, "piece_stop_cap": None}),)
PRESETS["g10s"] = dict(PRESETS["g10"], **{k: v for _n, _w, d in G10S_SWITCHES for k, v in d.items()})
PRESET_RULES["g10s"] = "g7"
# g10p (TEST preset, spec G10_STOP_FIX_v3_TEST, Sanaa 9 Nov): g10 + stop rule v3 (option stop_v3) + skip-after-fallback
# OFF + floors 3e-10 (plain, no F(q)) + no 1e-7 piece cap.  g10 and g10s above are untouched.
G10P_SWITCHES = (
    ("V3", "stop rule v3: L re-formed at the iterate every pass; plain floor |D_k| <= 3e-10 (1 + |u^P|); no pass-1 "
           "decisions; reject q > 1 from pass 2; full-step relative stop with e_ref from the last accepted full "
           "step at the same dt; no piece relative stop; no retry",
     {"stop_v3": "on", "newton_tol": 3.0e-10, "piece_floor": 3.0e-10, "piece_stop_cap": None}),
    ("NS", "skip-after-fallback OFF: the full dt is attempted on every step", {"skip_after_fallback": "off"}))
PRESETS["g10p"] = dict(PRESETS["g10"], **{k: v for _n, _w, d in G10P_SWITCHES for k, v in d.items()})
PRESET_RULES["g10p"] = "g7"


def preset_switches(name, override=None):
    """the EFFECTIVE switch values of preset `name` with `override` ({switch: value}, keys must be preset keys)"""
    if name not in PRESETS:
        raise ValueError("RHEM3: unknown preset %r (offered: %s)" % (name, ", ".join(sorted(PRESETS))))
    sw = dict(PRESETS[name])
    for k, v in (override or {}).items():
        if k not in sw:
            raise ValueError("RHEM3: preset_override key %r is not a switch of preset %s (%s)" % (k, name, sorted(sw)))
        sw[k] = v
    return sw


INEXACT_ETA = 0.1                                      # inexact: solve tolerance = 0.1 x the relative size of the update
INEXACT_CAP = 1e-6
INEXACT_FLOOR = float(_os.environ.get("S5_SOLVE_TOL", "1e-10"))  # = the solves' own tolerance (rhs/jaxfluids_heat
#                                                         SOLVE_TOL, same variable and default): never tighter
SKIP_M = 4
SKIP_QHAT = PICARD_RATE_PRED                            # 0.5
FD_EPS = math.sqrt(2.220446049250313e-16)               # jf 'fd': sqrt of the float64 machine epsilon
FD_CACHE = 4                                            # jf 'fd': f(u) values kept for reuse (identity of u and t)
PIECE_THETA = 0.1                                       # piece_stop 'relative' (spec 1.3b)
PIECE_FLOOR = float(_os.environ.get("S5_PIECE_FLOOR", "1e-9"))    # piece_stop 'relative': the absolute floor (Sanaa
#                                                         3 Nov: 1e-9 (1 + |u^P|), the full step's floor)
#                                                         (one constant; the job sets / records it: hfr.slurm, every row)
PIECE_EST_POWER = 5                                     # e_piece = e_ref (h / dt_ref)^5: local error of the order-4
                                                        # one-step member ~ h^5
# warm start: the store a solve reads its guess from.  Key = (family, shift, dt, complex data); the family of a role:
# a slow-pass refresh re-evaluates G at the iterate of the pass just done (its guess = that pass's solve); the first-step
# estimate shares the estimate's store; every other role its own (start ramp, sub-steps, predictor, passes, estimate)
WARM_FAMILY = {"refresh": "pass", "est_first": "est"}
# the action audit: every E^-1 action and every shifted solve is tagged with the role it serves (RHEM3._role)
AUDIT_ROLES = ("pass", "refresh", "pred", "est", "est_first", "start", "substep", "newton", "other")
AUDIT_KEYS = ("actions", "solves_r", "solves_c", "krylov_r", "krylov_c", "vcycles_r", "vcycles_c", "Bapply_r", "Bapply_c",
              "warm_tried_r", "warm_tried_c", "warm_used_r", "warm_used_c")


# Sanaa 2026-10-22: the option set of every S5 arm and of the ml3d lane (data generation and runs): NO Newton anywhere,
# L re-formed once per OUTER Picard pass at the current iterate (never per inner Krylov iteration), the 1-D stop rule
# q/(1-q)|d| <= theta e_prev; a step whose passes do not contract (measured rate > 0.9 on two consecutive passes, or 60
# passes above tolerance) fails -> the production halving rule (scheme/march3.py: dt halved, at most 3 times)
NO_NEWTON = {"newton": "off", "L_at": "iterate", "fallback": "measured", "picard_rate": 0.9, "stop_bound": "exact",
             "cap_action": "fail"}


# Sanaa 2026-10-22 (refined ruling): the 1-D data lane EXACTLY (HOI ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/data.py:
# REGISTRY['rHEM3'] = RHEM3(solver='hybrid') + BASE_OPTS(picard_rate 0.9, stop_bound 'exact'), advance(start='ramp')):
# rational predictor, first step = estimate at the predictor then Picard, L re-formed at the iterate after every pass +
# the slow-rate refresh (rate > 0.9: refresh L at the iterate, redo the pass, at most max_refresh = 3), theta 0.1, pass
# cap 60 (the iterate kept), NO Newton anywhere; a step whose passes do not contract (or that ends non-finite /
# inadmissible / blown up) is REDONE as one-step-member sub-steps h/16, h/16, h/8, h/4, h/2 (Picard, L refreshed; a
# failing sub-step halved, depth <= 4; counter n_subfb, e_prev reset, no records); start 'ramp1d' (march3) = the 1-D
# _ramp_history(t0, u0, dt, 3).  The one difference: the shifted solves are MG-GMRES to S5_SOLVE_TOL (default 1e-10;
# the g7-port data lane sets and asserts 1e-12, ml3d/g7/data.py) instead of the 1-D exact banded solves.
RULES_1D = {"rules": "1d", "pred": "rational", "first": "estimate", "L_at": "iterate", "fallback": "measured",
            "newton_switch": False, "picard_rate": 0.9, "stop_bound": "exact", "cap_action": "accept",
            "check_admissible": False}       # Newton never runs: measured rule + newton_switch False + no tight steps
START_TOL_1D = 1e-7            # 1-D _one_step_solve start_tol
START_MAX_REFRESH_1D = 3       # start_max_refresh
START_REFRESH_RATE_1D = 0.2    # start_refresh_rate
SUBSTEP_SIZES_1D = (1.0 / 16, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0 / 2)
SUBSTEP_SIZES_HALVES = (1.0 / 2, 1.0 / 2)               # fallback_schedule 'halves' (spec ARK3_COMPARATOR_3D v2 1b)
FALLBACK_SCHEDULES = {"ramp": SUBSTEP_SIZES_1D, "halves": SUBSTEP_SIZES_HALVES, "whole": (1.0,)}   # 'whole': the
#                                                         piece-member order arm only (one piece = the macro step)
PIECE_REJECT_RULES = ("substep_1d", "rate_gt1")
PIECE_STARTS = ("auto", "uq_half", "hermite3")
PLOG_ONLY = ("net_passes", "gate", "d", "D", "c_over_d", "stop_value", "iterates")   # piece_log keys, never in sub_log


def hermite_weights(nodes, s):
    """the Hermite interpolant through (x_i, u_i, dt f_i) (x in units of dt, degree 2m - 1) evaluated at s:
    p(s) = sum_i wu_i u_i + dt sum_i wf_i f_i; returns (wu, wf) (exact rational arithmetic, then float)"""
    m = len(nodes)
    n = 2 * m
    X = [Fr(x).limit_denominator(10 ** 9) for x in nodes]
    S_ = Fr(s).limit_denominator(10 ** 12)
    A = [[x ** j for j in range(n)] for x in X] + [[(j * x ** (j - 1)) if j > 0 else Fr(0) for j in range(n)] for x in X]
    # w solves A^T w = phi(s): p(s) = phi(s)^T A^-1 b = w^T b
    M = [[A[r][c] for r in range(n)] + [S_ ** c] for c in range(n)]
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    w = [float(M[r][n] / M[r][r]) for r in range(n)]
    return w[:m], w[m:]


def hermite_eval(nodes, us, fs, s, dt):
    """sum_i wu_i u_i + dt sum_i wf_i f_i (hermite_weights): numpy or jax.numpy arrays"""
    wu, wf = hermite_weights(nodes, s)
    out = 0.0
    for w, u in zip(wu, us):
        out = out + w * u
    for w, f in zip(wf, fs):
        out = out + (dt * w) * f
    return out
# piece_log: the named rule that rejected a piece, from its failure (record only)
PIECE_RULE_WORDS = {"rate": "rate > picard_rate after 3 refreshes", "cap": "60-pass cap", "nonfinite_iterate":
                    "non-finite iterate", "inadmissible": "end state inadmissible or non-finite", "exception":
                    "solver exception", "rate_gt1": "pass rate > 1 (rate_gt1, at once)"}

# Sanaa 2026-10-26 (orders ORDERS_3D_NN1_NN2_JOB_20261026): the 1-D adopted scheme EXACTLY, rule set g7_20261024 of the
# 1-D package (HOI integrators/sanaa/rhem3.py: g6 rules 1, 2, 3, 5, 6 + g7 rules 7a, 7b; best arm = in-loop pass net +
# stop on the applied update D_k (corrected_rate) + gate q_Phi > 0.2).  The 3-D-only first-step allowance of 26 Oct is
# REMOVED (Sanaa 27 Oct): the FIRST step of a run (and the first step after a sub-step fallback, e_prev None) is the 1-D
# g7 first step (HOI rhem3.py:951-956 with 712, 934, 946): one attempt from u_P with the rate fallback ON, so a rate above
# max(0.98, 2 crate_p), or any reject of the attempt, rejects the step at once -> the sub-step fallback; no u_R / u_Q / u_H
# retry (counter n_first_step_reject).  Per pass k:
#   d_k = Phi(u_k) - u_k (L formed at u_k); q_Phi = min(1, |d_k - d_{k-1} + D_{k-1}| / |D_{k-1}|) (pass 0: the carried
#   secant, 1e-3 before any; after a pass with no net: |d_k| / |D_{k-1}|);  net only if q_Phi > pass_gate;
#   no net on the pass: rate |d_k| / |D_{k-1}| tested BEFORE (k > 0);  net: Phi-first test F(q) |d_k| <= theta e_prev
#   (q = q_Phi, pass 0: min(1, crate_p)) -> accept u_k + d_k; else D_k = d_k + c_k and the rate |D_k| / |D_{k-1}| tested
#   AFTER the net (k > 0);  rate test: rate > 1 -> reject the attempt at once (rule 6); 0.98 < rate <= 1 -> a slow pass is
#   counted, no refresh recompute (rule 2), the 4th slow pass rejects;  stop F(q_D) |D_k| <= theta e_prev, F = q/(1-q), q_D
#   = min(0.98, |D_k| / |D_{k-1}|) (pass 0: min(1, crate_p)), or the floor |D_k| <= 1e-9 (1 + |u_P|) AFTER the net (7b);
#   crate_p <- max(0.3 crate_p, q_D,1) at pass 1;  60 passes -> reject (7a);  a rejected attempt -> retry from u_Q if
#   |u_Q - u_H|_w <= (h^3/120) |u_n|_w else the cubic Hermite u_H, operators built at that start (rule 5; norm = the 3-D
#   field-weighted norm, Sanaa 26 Oct); a failed retry -> the sub-step fallback (h/16, h/16, h/8, h/4, h/2).
#   A learned start (pred 'nn1') as the 1-D free predictors: guard failure -> u_R; on the first attempt a rate above
#   max(0.98, 2 crate_p) -> the attempt restarts once from u_R (1-D free-predictor rate fallback).
#   e_prev = the exact embedded estimate (est 'exact').
# Job 2 fixes (Sanaa 28 Oct, spec NN2_3d_g7port_job2_fixes_spec.md v1; every q here is a SECANT, never the true contraction):
#   (defect 1) a non-finite pass quantity -- |d_k|; at k > 0 the gate secant (qphi_u: |d_k| / |D_{k-1}| after a pass with no
#   net, s_k = |d_k + c_{k-1}| / |D_{k-1}| after a net pass); a tested rate (|d_k| / |D_{k-1}| before, q_k = |D_k| / |D_{k-1}|
#   after the net); |D_k| after the net -- REJECTS the attempt at once ('rate_nonfinite', counter n_reject_nonfinite_rate),
#   before any test compares it (as the 1-D g7 NaN guard, HOI rhem3 _fin); the carried p (crate_p) and m (_q_meas) are
#   updated only from finite values.  Bit-identical whenever every one of these is finite.
#   (ruling 3, spec v2 3' / 3'' and the 28 Oct pass-0 ruling) ONE function, g7_q_in, gives the q fed to the net -- the 1-D g7
#   net q with pass0_q='train': k = 0 min(1, p); after a net pass min(1, s_k); after a pass with no net qphi_k uncapped -- the
#   scheme writes that same value as the record's `q_in`; the trainer reads `q_in`.  Pass-0 placeholder = p still its seed.
RULES_G7 = {"rules": "g7", "pred": "rational", "first": "estimate", "L_at": "iterate", "fallback": "measured",
            "newton_switch": False, "picard_rate": 0.98, "stop_bound": "exact", "cap_action": "fail",
            "check_admissible": False, "est": "exact"}
G7_QCAP = 0.98
RETRY_QTOL = 1.0 / 120.0


def _nullctx():
    import contextlib
    return contextlib.nullcontext()


def _solve_strict(E, blocks, order, extra_order_at_zero=True):
    """HOI integrators/sanaa/coefficients._solve_strict, statement for statement (the numerators of a member)"""
    import numpy as np

    def _pmul(a, b):
        out = [0.0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            for j, bj in enumerate(b):
                out[i + j] += ai * bj
        return out
    sizes = [d + 1 for _, d, _, _ in blocks]
    nunk = sum(sizes)
    D = len(E) + 2
    rows, rhs = [], []
    kmax = order + 1 if extra_order_at_zero else order
    for k in range(kmax):
        def u(s_):
            return [s_ ** k if k > 0 else 1.0]

        def N(s_):
            return [(k * s_ ** (k - 1) if k >= 1 else 0.0), -(s_ ** k if k > 0 else 1.0)]

        def Nd(s_):
            return [(k * (k - 1) * s_ ** (k - 2) if k >= 2 else 0.0), -(k * s_ ** (k - 1) if k >= 1 else 0.0)]
        A = np.zeros((D, nunk))
        off = 0
        for (name, d, s_, kind), n in zip(blocks, sizes):
            mult = {'u': u, 'N': N, 'Nd': Nd}[kind](s_)
            for i in range(n):
                for j, mj in enumerate(mult):
                    if i + j < D:
                        A[i + j, off + i] -= mj
            off += n
        b = np.zeros(D)
        for i, v in enumerate(_pmul(list(E), u(1))):
            b[i] = -v
        if k < order:
            rows.append(A)
            rhs.append(b)
        else:
            rows.append(A[:1])
            rhs.append(b[:1])
    A = np.vstack(rows)
    b = np.concatenate(rhs)
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    resid = np.linalg.norm(A @ sol - b)
    if rank < nunk or resid > 1e-9:
        raise ValueError("strict-accuracy system not uniquely solvable (rank %d/%d, residual %.1e)" % (rank, nunk, resid))
    out, off = {}, 0
    for (name, d, s_, kind), n in zip(blocks, sizes):
        out[name] = [float(v) for v in sol[off:off + n]]
        off += n
    return out


def one_step_1d(E):
    """HOI coefficients.one_step(E): the one-step member's numerators for the denominator E (the 1-D start member of
    rHEM3 uses E = the Pade (2,3) denominator)"""
    blocks = [('P', 4, 0.0, 'u'), ('EW1', 4, 1.0, 'N'), ('EW0', 3, 0.0, 'N'), ('EWd0', 2, 0.0, 'Nd'), ('EWd1', 3, 1.0, 'Nd')]
    return _solve_strict(E, blocks, order=4)


ONE1D = one_step_1d(C3["E"])


class _ZeroL:
    """L_mode 'zero' (order diagnostic): the zero operator with the L3D adapter surface the scheme uses -- apply = 0,
    every shifted solve (I - g dt 0) w = v is w = v (complex-cast for a complex shift, as the adapter), 0 iterations,
    no per-solve record (nothing priced: a diagnostic arm)"""

    def __init__(self):
        self.dS = {}

    def apply(self, v):
        return 0.0 * v

    @staticmethod
    def _id(g, v):
        return v.astype(complex) if isinstance(g, complex) else v

    def solve(self, g, v, dt, cycles=None):
        return self._id(g, v), 0

    def solve_x0(self, g, v, dt, x0=None):
        return self._id(g, v), 0

    def solve_tx(self, g, v, dt, tol, x0=None, warm=False):
        return self._id(g, v), 0


class _OneStepFail(Exception):
    """the 1-D RuntimeError of a one-step-member solve (-> the sub-step is halved)"""


class Counters3(R2.Counters):
    KEYS = R2.Counters.KEYS + ("n_pass", "n_Lrefresh", "n_Lform", "n_predfb", "n_predguard", "n_firstest", "n_NN",
                               "n_MAC", "n_feat", "n_est_check", "n_subfb", "n_starthalve", "n_rampsteps", "n_inadm",
                               "n_Lrefresh_pass", "n_Lrefresh_sub",
                               # rules 'g7' (26 Oct): retries, rejections by rule, net / gate / Phi-first passes
                               "n_retry", "n_retry_uQ", "n_retry_uH", "n_retry_ok", "n_reject_rate_gt1", "n_reject_slow",
                               "n_reject_cap", "n_reject_diverged", "n_phi_first", "n_gate_off", "n_net_pass", "n_slow",
                               "n_first_step_reject", "n_reject_nonfinite_rate",
                               "n_est_bound")   # beat_ark3_night: accepted steps whose e_prev is the action-free e_bound   # n_Lrefresh = pass (formula) + sub (start / sub-steps)


def _size(a):
    s = getattr(a, "size", None)
    return int(s) if s is not None else 1


class _CountedProb:
    """the problem seen through the ledger: dot / norm charged as vector ops, admissible atomic.  Every other attribute
    is the problem's own (numerics unchanged)."""

    def __init__(self, p, led):
        self._p = p
        self._led = led

    def __getattr__(self, k):
        return getattr(self._p, k)

    def dot(self, a, b):
        self._led.charge(LG.vkey("dot", _size(a)))
        return self._p.dot(a, b)

    def norm(self, a):
        self._led.charge(LG.vkey("norm", _size(a)))
        return self._p.norm(a)

    def admissible(self, u):
        with self._led.atomic("admissible"):
            return self._p.admissible(u)


class _PredFallback(Exception):
    pass


class _SkipAttempt(R2.StepFail):
    """skip_after_fallback 'on': the full-dt attempt of this step is not made (the step goes to the halves fallback)"""
    def __init__(self, msg):
        R2.StepFail.__init__(self, msg)


class _NoContract(Exception):
    pass


class _Reject(Exception):
    """rules 'g7': the attempt is rejected (rate > 1, slow-pass cap, 60-pass cap, non-finite iterate)"""

    def __init__(self, kind, k=None, rate=None):
        Exception.__init__(self, "%s at pass %s (rate %s)" % (kind, k, rate))
        self.kind, self.k, self.rate = kind, k, rate


def stop_unified(q, nD, e_ref, nu, theta, floor):
    """the ONE stop test of full steps and fallback pieces (option stop_unified 'on', spec G10_STOP_FIX v2.1): (stop, kind):
    'theta' (the relative test) when e_ref exists and F(q) |D_k| <= theta e_ref, else 'floor' when F(q) |D_k| <= floor nu
    (nu = 1 + |u^P|), else no stop.  F(q) = q / (1 - q), q = min(0.98, rate), the same factor in both tests"""
    b = fac_g7(q) * nD
    if e_ref is not None and b <= theta * e_ref:
        return True, "theta"
    if b <= float(floor) * nu:
        return True, "floor"
    return False, None


def piece_stop_relative(rate, nD, thr, nu, floor=None):
    """piece_stop 'relative' (spec HALVES_FD_RELSTOP 1.3b): (stop, kind) -- 'theta' when F(q) |D_k| <= thr (thr = theta_piece
    e_piece, F = q/(1-q), q = min(0.98, rate)), else 'floor' when |D_k| <= PIECE_FLOOR nu (nu = 1 + |u^P|), else no stop"""
    if fac_g7(rate) * nD <= thr:
        return True, "theta"
    if nD <= (PIECE_FLOOR if floor is None else float(floor)) * nu:
        return True, "floor"
    return False, None


def fac_g7(q):
    """F(q) = q / (1 - q), q = min(0.98, q); a non-finite or negative q -> the cap (1-D stop_factor at the g6/g7 cap)"""
    q = float(q)
    if not math.isfinite(q) or q < 0.0:
        q = G7_QCAP
    q = min(G7_QCAP, q)
    return q / (1.0 - q)


def g7_q_in(k, crate_p, qphi_u, prev_net):
    """THE q of pass k that the pass net sees: fed to the net at run time (_passes_g7 -> _nn2_corr) AND written as the
    record's `q_in`, which the trainer reads (ml3d/g7/train.record_q); the loader recomputes it with this function for Job
    1's pass-0 records (data.rebuild_placeholders) -- one code path (Job 2 fixes spec v2 3' / 3'' and Sanaa's 28 Oct
    ruling: pass 0 as the 1-D pass0_q='train', HOI rhem3.py:779).  A SECANT, never the true contraction:
        k = 0:                  q_in = min(1, p)               p = crate_p, the carried pass-1 rate (the 1.0 seed before any)
        k >= 1, c_{k-1} != 0:   q_in = min(1, s_k)             s_k = |d_k + c_{k-1}| / |D_{k-1}|  (as 1-D H3:733)
        k >= 1, c_{k-1} = 0:    q_in = qphi_k (uncapped)       qphi_k = |d_k| / |d_{k-1}| = |d_k| / |D_{k-1}|  (as 1-D H3:727)
    qphi_u = the loop's gate secant of pass k (uncapped); prev_net = (c_{k-1} != 0).  At k >= 1 a non-finite qphi_u stays itself
    (builtin min(1, nan) = 1 would make up a q).  The gate (m) and the stop rule are unchanged.  The channel builder applies
    its own floor max(q, 1e-3) (features.pass_channels), at run time and in training alike."""
    if k == 0:
        return float(min(1.0, float(crate_p)))
    q = float(qphi_u)
    if prev_net and math.isfinite(q):
        return float(min(1.0, q))
    return q


def _is_jax(xp):
    return getattr(xp, "__name__", "").startswith("jax")


class RHEM3(R2.RHEM2):
    """the three-step scheme; prob interface as rhem2.RHEM2.  See the module docstring and RHEM3.md."""

    def __init__(self, prob, fields=None, pass_net=None, est_net=None, pred_net=None, record=None, record_passes=None,
                 trace=None, pass_tight=None, timing=False, **opts):
        r2kw = {k: opts.pop(k) for k in ("nohess", "theta", "gmres_max", "tcyc") if k in opts}
        for k in opts:
            if k not in OPTIONS:
                raise ValueError("RHEM3: unknown option %r (offered: %s)" % (k, ", ".join(sorted(OPTIONS))))
        if opts.get("rules") == "1d":                    # the 1-D data-lane option set, explicit options on top
            opts = dict(RULES_1D, **opts)
        elif opts.get("rules") == "g7":                  # the 1-D adopted scheme (g7), explicit options on top
            opts = dict(RULES_G7, **opts)
        self.o = dict(OPTIONS, **opts)
        o = self.o
        self.preset_record = None
        if o["preset"] is not None:                      # a named preset: its switches win (see OPTIONS['preset'])
            assert o["rules"] == PRESET_RULES.get(o["preset"]), "preset %r needs rules %r (got %r)" % (
                o["preset"], PRESET_RULES.get(o["preset"]), o["rules"])
            assert o["preset_override"] is None or isinstance(o["preset_override"], dict), o["preset_override"]
            sw = preset_switches(o["preset"], o["preset_override"])
            o.update(sw)
            self.preset_record = dict(name=o["preset"], override=dict(o["preset_override"] or {}), effective=dict(sw))
        else:
            assert o["preset_override"] is None, "preset_override needs a preset"
        assert o["rules"] in ("3d", "1d", "g7"), o["rules"]
        assert o["pred"] in ("rational", "quintic", "ml3", "nn1"), o["pred"]
        if o["pred"] == "nn1":
            assert o["rules"] == "g7" and pred_net is not None, "pred='nn1' needs rules 'g7' and pred_net"
        if o["rules"] == "g7":
            assert o["est"] == "exact", "rules 'g7': e_prev is the exact estimate (the 1-D scheme has no learned estimate)"
        assert o["stop_bound"] in STOP_BOUNDS, o["stop_bound"]
        assert o["fallback"] in ("predicted", "measured"), o["fallback"]
        assert o["L_at"] in ("pred", "iterate", "adaptive"), o["L_at"]
        assert o["first"] in ("tight", "estimate"), o["first"]
        assert o["tight_guess"] in ("pred", "u_n"), o["tight_guess"]
        assert o["cap_action"] in ("fail", "accept"), o["cap_action"]
        assert o["newton"] in ("on", "off"), o["newton"]
        assert o["est"] in ("exact", "ml"), o["est"]
        if o["pred"] == "ml3":
            assert pred_net is not None, "pred='ml3' needs pred_net"
        if o["est"] == "ml":
            assert est_net is not None, "est='ml' needs est_net"
        self.led = LG.Ledger()
        R2.RHEM2.__init__(self, _CountedProb(prob, self.led), **r2kw)
        self.prob_raw = prob
        self.cnt = Counters3()
        self.fields, self.pass_net, self.est_net, self.pred_net = fields, pass_net, est_net, pred_net
        self.record, self.record_passes, self.trace, self.pass_tight = record, record_passes, trace, pass_tight
        # g7-port data recorder (ml3d/g7/data.Recorder; record only, never read by the numerics; None = absent): receives
        # the passes of REJECTED attempts ('1d' lane) and every pass of the 'g7' loop (Sanaa 27 Oct, round 3)
        self.data_recorder = None
        self._crate_measured = False                     # True once crate_p holds a measured rate (pass-0 placeholder flag)
        self.pass_rules = pass_net is not None and (o["pass_secant"] if o["pass_secant"] is not None else True)
        self.timer = LG.SyncTimer(timing)
        self.retrace = LG.RetraceCounter()
        self._den = "Q23"
        self.e_log, self.e_check = [], []
        self._nest = 0
        self._q_meas = None
        self.noncontract = []                            # newton 'off': every non-contraction event (t, loop, pass, rate)
        assert o["warm_start"] in ("off", "on"), o["warm_start"]
        assert o["substep_net"] in ("off", "on"), o["substep_net"]
        if o["substep_net"] == "on":
            assert o["rules"] == "g7" and pass_net is not None, "substep_net 'on' needs rules 'g7' and a pass net"
        assert o["fallback_schedule"] in FALLBACK_SCHEDULES, o["fallback_schedule"]
        assert o["piece_reject"] in PIECE_REJECT_RULES, o["piece_reject"]
        assert o["piece_start"] in PIECE_STARTS, o["piece_start"]
        assert o["jf"] in ("exact", "fd"), o["jf"]
        assert o["piece_stop"] in ("abs", "relative"), o["piece_stop"]
        self._fcache = [] if o["jf"] == "fd" else None   # jf 'fd': [(u, t, f(u, t))], newest first (None: 'exact')
        self.fdjv = {"n_jv_fd": 0, "n_f_fd": 0, "n_f_fd_base": 0, "n_zero_v": 0, "n_nonfinite_eps": 0}
        self._eref_last = None                           # piece_stop 'relative': (e, dt) of the last finite estimate
        assert o["inexact"] in ("off", "on"), o["inexact"]
        assert o["skip_after_fallback"] in ("off", "on"), o["skip_after_fallback"]
        assert o["jf_est"] in ("same", "exact"), o["jf_est"]
        assert o["start_exact"] in ("off", "on"), o["start_exact"]
        assert o["member_only"] in ("off", "on"), o["member_only"]
        assert o["piece_halve"] in ("off", "on"), o["piece_halve"]
        assert o["est_mode"] in ("sharp", "bound"), o["est_mode"]
        assert not (o["est_mode"] == "bound" and o["est"] == "ml"), "est_mode 'bound' needs est 'exact'"
        assert o["L_refresh"] in ("iterate", "frozen", "every"), o["L_refresh"]
        assert o["L_mode"] in ("heat", "zero"), o["L_mode"]
        if o["L_mode"] == "zero":
            assert o["einv_pair"] == "off", "L_mode 'zero' has no shifted solves to fuse"
        assert o["pass_accel"] in ("off", "anderson"), o["pass_accel"]
        assert o["einv_pair"] in ("off", "on"), o["einv_pair"]
        if o["pass_accel"] == "anderson":
            assert o["rules"] == "g7" and pass_net is None, "pass_accel 'anderson' needs rules 'g7' and no pass net"
            assert int(o["aa_depth"]) >= 1 and float(o["aa_mix"]) > 0.0, (o["aa_depth"], o["aa_mix"])
            assert o["inloop_record"] is None, "pass_accel 'anderson' keeps no in-loop records"
        assert o["solve_tol"] is None or (math.isfinite(float(o["solve_tol"])) and float(o["solve_tol"]) > 0.0),             o["solve_tol"]
        # floor knobs (None = today's module constant: bit-identical); the effective values, recorded by the drivers
        self.floor_knobs = dict(
            start_tol=float(START_TOL_1D if o["start_tol"] is None else o["start_tol"]),
            piece_abs_tol=float(START_TOL_1D if o["piece_abs_tol"] is None else o["piece_abs_tol"]),
            piece_floor=float(PIECE_FLOOR if o["piece_floor"] is None else o["piece_floor"]),
            piece_theta=float(PIECE_THETA if o["piece_theta"] is None else o["piece_theta"]),
            inexact_floor=float(INEXACT_FLOOR if o["inexact_floor"] is None else o["inexact_floor"]),
            inexact_cap=float(INEXACT_CAP if o["inexact_cap"] is None else o["inexact_cap"]),
            inexact_eta=float(INEXACT_ETA if o["inexact_eta"] is None else o["inexact_eta"]),
            newton_tol=float(o["newton_tol"]), theta=float(self.theta), jf=o["jf"], jf_est=o["jf_est"],
            start_exact=o["start_exact"], solve_tol_env=_os.environ.get("S5_SOLVE_TOL"), piece_eref=o["piece_eref"],
            piece_stop_cap=(None if o["piece_stop_cap"] is None else float(o["piece_stop_cap"])))
        assert o["piece_eref"] in ("attempt", "capped"), o["piece_eref"]
        assert o["stop_unified"] in ("off", "on"), o["stop_unified"]
        self._unified = o["stop_unified"] == "on"
        if self._unified:
            assert o["rules"] == "g7" and o["piece_stop"] == "relative" and o["pass_accel"] == "off", (
                "stop_unified needs rules g7, piece_stop relative, no Anderson")
            assert o["first"] != "tight", "stop_unified: the tight first-step path has no unified stop (not wired)"
            self.floor_knobs["stop_unified"] = "on"      # (the key exists only under the rule: g10 records unchanged)
        self._eref_acc = None                            # piece_eref 'capped': (e, dt) of the last ACCEPTED formula step
        self._e_last = None                              # stop_unified: (e, h, 'full_step' | 'piece') most recent accepted estimate
        self._lvl_res = (None, None, False)
        self._levels = []                                # stop_unified: the last 4 accepted-piece levels (t, u, f, Jf), ascending t
        self.capcnt = {"n_cap_blocked": 0, "n_eref_capped": 0, "n_eref_uncapped": 0}   # record only
        for k_, v_ in self.floor_knobs.items():
            if isinstance(v_, float):
                assert math.isfinite(v_) and v_ > 0.0, (k_, v_)
        # record only (never read by the numerics): halvings of the start ramp vs the fallback pieces (n_starthalve
        # counts both); the accumulated stop-error estimate F(q) |D| = q/(1-q) |D| (q = min(0.98, rate)) at acceptance
        # of every start-ramp solve, fallback piece and accepted formula step; per-solve start-ramp records
        self.halve_cnt = {"start_ramp": 0, "fallback": 0}
        self.stop_sum = {"start": 0.0, "pieces": 0.0, "formula": 0.0, "n_start": 0, "n_pieces": 0, "n_formula": 0}
        self._pending_formula_stop = None
        self.start_log = None                            # record only: set to a list by a driver
        self.exact_start_fn = None                       # start_exact 'on': (t0, dt) -> (u1, u2), set by the driver
        self._itol = None                                # inexact: the tolerance of the solves of the current G call
        self.solve_log = [] if o["inexact"] == "on" else None   # inexact: (role, kind, tol, its, rel_true) per solve
        self._skip = {"last_fell_back": False, "since": 0, "qhat": None}
        self.skipcnt = {"n_skipped": 0, "n_retry_m": 0, "n_retry_rate": 0}
        self._fb_q1 = []                                 # skip: (h, pass-1 rate) of the current fallback's ok top pieces
        self.paircnt = {"n_pair": 0, "its_pair": 0, "its_r": 0, "its_c": 0}   # record only (einv_pair 'on')
        self.aacnt = {"n_aa_pass": 0, "n_aa_nonfinite": 0, "n_reject_window": 0, "n_aa_accepted": 0}   # record only
        self.piece_stop_cnt = {"n_theta": 0, "n_floor": 0, "n_abs_noest": 0, "src_attempt": 0, "src_carried": 0,
                               "src_none": 0}
        self._fb = None                                 # the fallback's step context (piece_start, piece_log only)
        self.piece_log = None                            # record only: set to a list to log one entry per sub-step
                                                         # FALLBACK piece solve (size, depth, passes, rates, net passes,
                                                         # its own ledger counts and device-synced wall, end state);
                                                         # None = off, the default (nothing recorded, no extra sync)
        self._pdepth = 0                                 # record only: the halving depth of the piece being solved
        self.piece_keep_iterates = False                 # record only: piece_log also keeps every pass iterate (arm D)
        self._subnet_live = False                        # True only inside the sub-step fallback of _step_1d
        self.subnet = {"n_pass": 0, "n_gate_off": 0, "n_nonfinite": 0}   # substep_net 'on' only; never in Counters3
        self.sub_log = None                              # record only: set to a list to log one entry per one-step-member
                                                         # solve (host values already synced; numerics never read it;
                                                         # None = off, the default: nothing grows in production marches)
        self.audit = {}                                  # {role: {AUDIT_KEYS: n}} (host-side counts, numerics untouched)
        self._rtag = []                                  # explicit role tags (sub-step fallback, first-step estimate)
        self._ws = {}                                    # warm start: (family, shift, dt, complex) -> last solve's y
        self._a0 = {}
        assert o["stop_v3"] in ("off", "on"), o["stop_v3"]
        self._v3 = o["stop_v3"] == "on"
        assert o["v3_net_stop_reads"] in ("D", "d") and (o["v3_net_stop_reads"] == "D" or self._v3), \
            ("v3_net_stop_reads 'D' | 'd' ('d' only with stop_v3 on)", o["v3_net_stop_reads"])
        if self._v3:
            # merge of 10 Nov (Sanaa ruling 3): stop_v3 runs plain Picard (no pass net: bit-identical to bb022135) OR an
            # NN2 v2.1 pass net under the clean-q rule v21_cross_l (_passes_v3 / _piece_v3); any other pass net is refused
            assert o["rules"] == "g7" and (pass_net is None or _is_v21_net(pass_net)) and o["pass_accel"] == "off" and \
                not self._unified, ("stop_v3 needs rules g7, no pass net or an NN2 v2.1 pass net, no Anderson, "
                                    "stop_unified off")
            assert (o["substep_net"] == "off" or _is_v21_net(pass_net)) and o["inloop_record"] is None and \
                o["first"] != "tight", "stop_v3: plain, or an NN2 v2.1 net (substep_net 'on' only with one)"
            self.floor_knobs["stop_v3"] = dict(L="re-formed at the iterate every pass (v1.1)")
            if pass_net is not None:
                self.floor_knobs["stop_v3"]["net"] = ("NN2 v2.1 net: applied only on clean passes (v21_cross_l: k >= 2 "
                                                      "under L re-formed every pass) with min(1, q_gate) > pass_gate; "
                                                      "floor / stop / reject on the applied update D_k = d_k + c_k")
                if o["v3_net_stop_reads"] == "d":
                    self.floor_knobs["stop_v3"]["net"] = self.floor_knobs["stop_v3"]["net"].replace(
                        "on the applied update D_k = d_k + c_k", "on the plain update d_k (iterate u + D_k)")
                self.floor_knobs["stop_v3"]["stop_reads"] = o["v3_net_stop_reads"]   # open question (Sanaa), recorded
                self.floor_knobs["stop_v3"]["phi_pretest"] = o["v3_phi_pretest"]   # g7 rule 3 restored (11 Nov)
                self.floor_knobs["stop_v3"]["phi_pretest_piece"] = o["v3_phi_pretest_piece"]   # pieces (11 Nov)
        self._v3_eref = {}                               # stop_v3: {dt: estimate of the last ACCEPTED full step at that dt}
        self.v3cnt = {"n_refresh": 0, "n_stop_floor": 0, "n_stop_theta": 0, "n_reject_gt1": 0, "n_reject_q09": 0,
                      "n_reject_cap": 0, "n_reject_nonfinite": 0}   # record only
        assert o["v3_phi_pretest"] in ("on", "off"), o["v3_phi_pretest"]
        self._v3_pre = self._v3 and pass_net is not None and o["v3_phi_pretest"] == "on"
        assert o["v3_phi_pretest_piece"] in ("floor", "off"), o["v3_phi_pretest_piece"]
        self._v3_pre_piece = self._v3 and pass_net is not None and o["v3_phi_pretest_piece"] == "floor"
        if self._v3_pre or self._v3_pre_piece:           # (the keys exist only under the rules: other records unchanged)
            self.v3cnt["n_stop_phi_pre_floor"] = 0
        if self._v3_pre:
            self.v3cnt["n_stop_phi_pre_theta"] = 0
        assert o["net_zero_mean"] in ("on", "off"), o["net_zero_mean"]
        self._net_zm = pass_net is not None and o["net_zero_mean"] == "on"
        self.stop_hook = None                            # record only: callable(dict) at every ACCEPTED full step and
                                                         # fallback piece (start state, h, the L point of the stopping pass,
                                                         # accepted state, nu); the numerics never read it.  None = off
        self._last_piece_stop = None
        self.pass_hook = None                            # record only (NN2 data v3, spec NN2_DATA_V3): callable(dict) at
                                                         # every stop_v3 solve begin / pass / end (full attempts and fallback
                                                         # pieces); the numerics never read it.  None = off (bit-identical).
                                                         # Merge 10 Nov: with a v2.1 net the pass event also carries the
                                                         # net's c_k, the applied D_k and both rates (d and D)
        self._kern = self._build_kernels()

    # ------------------------------------------------------------------------------------------- kernels (jitted on jax)
    def _build_kernels(self):
        def quintic(uq, fq, um, fm, un, fn, h, w):
            return w[0] * uq + w[1] * h * fq + w[2] * um + w[3] * h * fm + w[4] * un + w[5] * h * fn

        def alpha_parts(fq, fm, fn, Jfn, fu, Jfu, uq, um, un, u, h, a):
            a_f = a[0] * fq + a[1] * fm + a[2] * fn + a[3] * h * Jfn + a[4] * fu + a[5] * h * Jfu
            a_u = a[0] * uq + a[1] * um + a[2] * un + a[3] * h * fn + a[4] * u + a[5] * h * fu
            return a_f, a_u

        def polecomb(w1, w2, c1, c2):
            return c1 * w1 + 2.0 * (c2 * w2).real

        ks = {"quintic": quintic, "alpha_parts": alpha_parts, "polecomb": polecomb}
        if _is_jax(self.p.xp):
            import jax
            ks = {k: jax.jit(self.retrace.wrap(k, f)) for k, f in ks.items()}
        return ks

    def _V(self, kind, n, k=1):
        if k:
            self.led.charge(LG.vkey(kind, n), int(k))

    # ------------------------------------------------------------------------------------------- counted primitives
    def f(self, u, t):
        with self.led.atomic("f"):
            r = self.timer.time("f", R2.RHEM2.f, self, u, t)
        if self._fcache is not None:                     # jf 'fd' only: keep f(u, t) for the J.f that follows
            self._fcache.insert(0, (u, t, r))
            del self._fcache[FD_CACHE:]
        return r

    def jvp(self, u, v, t):
        if self._fcache is not None and not (self.o["jf_est"] == "exact" and "est" in self.led._comp):
            return self._jvp_fd(u, v, t)
        with self.led.atomic("jv"):
            return self.timer.time("jv", R2.RHEM2.jvp, self, u, v, t)

    def _fcache_get(self, u, t):
        for (uc, tc, fc) in self._fcache:
            if uc is u and (tc is t or (tc is not None and t is not None and float(tc) == float(t))):
                return fc
        return None

    def _jvp_fd(self, u, v, t):
        """jf 'fd': J(u) v ~ [f(u + eps v) - f(u)] / eps, eps = sqrt(eps_mach) (1 + |u|) / |v| (scheme norm); f(u) from the
        cache (the scheme's own f(u, t) call just before), else one more f (key 'f_fd_base').  Forward-difference error
        ~ (eps / 2) |f''(u)[v, v]| + 2 eps_mach |f(u)| / eps, i.e. relative ~ sqrt(eps_mach) ~ 1.5e-8 for |u|, |v|-scaled
        problems.  |v| = 0 -> 0; a non-finite / zero eps -> NaN (the caller's non-finite handling, as an exact J.f of a
        non-finite v).  The f calls go to the raw problem (not RHEM2.f: n_f counts ordinary f only)"""
        p = self.prob_raw                                # the two norms of eps are part of the operator: charged under
        n = _size(u)                                     # the kept key 'fdnorm[n=..]' (priced as norm[n=..] by the
        self.fdjv["n_jv_fd"] += 1                        # report), not as stop-test bookkeeping (review D1, 3 Nov)
        self.led.charge("fdnorm[n=%d]" % int(n))
        nv = float(p.norm(v))
        if nv == 0.0:
            self.fdjv["n_zero_v"] += 1
            return 0.0 * v
        self.led.charge("fdnorm[n=%d]" % int(n))
        eps = FD_EPS * (1.0 + float(p.norm(u))) / nv
        if not (math.isfinite(eps) and eps > 0.0):
            self.fdjv["n_nonfinite_eps"] += 1
            return v * float("nan")
        f0 = self._fcache_get(u, t)
        if f0 is None:
            with self.led.atomic("f_fd_base"):
                f0 = self.timer.time("f_fd_base", self.prob_raw.f, u, t)
            self.fdjv["n_f_fd_base"] += 1
        self._V("axpy", n)
        up = u + eps * v
        with self.led.atomic("f_fd"):
            f1 = self.timer.time("f_fd", self.prob_raw.f, up, t)
        self.fdjv["n_f_fd"] += 1
        self._V("axpy", n)
        self._V("scale", n)
        return (f1 - f0) * (1.0 / eps)

    def hvp(self, u, v, w, t):
        with self.led.atomic("hv"):
            return self.timer.time("hv", R2.RHEM2.hvp, self, u, v, w, t)

    def Lap(self, v):
        with self.led.atomic("L_apply"):
            return self.timer.time("L_apply", R2.RHEM2.Lap, self, v)

    def setL(self, u):
        self.cnt.d["n_Lform"] += 1
        if self.o["L_mode"] == "zero":                   # order diagnostic: L = 0 (no stiffness in the weights)
            self.L, self.Lpoint = _ZeroL(), u
            return
        with self.led.atomic("L_form[3d]"):
            self.timer.time("L_form[3d]", R2.RHEM2.setL, self, u)

    def ft(self, u, t):
        return self.p.ft(u, t)

    def solve(self, g, v, dt, tan=False):
        cplx = isinstance(g, complex) and g.imag != 0.0
        kind = "c" if cplx else "r"
        ss = getattr(self.prob_raw, "solves", None)
        n0 = len(ss) if isinstance(ss, list) else None
        fresh = LG.setup_is_fresh(self.L, g, dt)
        role = self._role()
        warm = self.o["warm_start"] == "on" and not (tan and self.tcyc is not None)
        with self.led.component("einv"):
            with self.led.atomic("solve_" + kind):
                if self._itol is not None and not (tan and self.tcyc is not None):
                    w = self.timer.time("solve_" + kind, self._solve_tol, g, v, dt, role, float(self._itol), warm)
                elif self.o["solve_tol"] is not None and not (tan and self.tcyc is not None):
                    w = self.timer.time("solve_" + kind, self._solve_tol, g, v, dt, role, float(self.o["solve_tol"]),
                                        warm)
                elif warm:
                    w = self.timer.time("solve_" + kind, self._solve_warm, g, v, dt, role)
                else:
                    w = self.timer.time("solve_" + kind, R2.RHEM2.solve, self, g, v, dt, tan)
            ss = getattr(self.prob_raw, "solves", None)
            rec = ss[-1] if (n0 is not None and isinstance(ss, list) and len(ss) > n0) else None
            LG.charge_solve_inner(self.led, kind, rec, fresh)
            if rec is not None and rec.get("warm") and rec.get("nA_r0"):
                # the guess's residual b - A x0: one operator application, priced as one more GMRES iteration (an upper
                # bound: an iteration = V-cycle + application + orthogonalisation); exact count kept in warm_resid_<kind>
                self.led.info("gmres_it_" + kind, int(rec["nA_r0"]))
                self.led.info("warm_resid_" + kind, int(rec["nA_r0"]))
        if self.solve_log is not None and rec is not None and "tol" in rec:      # inexact: the per-solve log
            self.solve_log.append((role, kind, float(rec["tol"]), int(rec.get("vcycles") or 0),
                                   None if rec.get("rel_true") is None else float(rec["rel_true"])))
        a = self._audit_row(role)
        a["solves_" + kind] += 1
        if rec is not None:
            its = int(rec.get("vcycles") or 0)
            a["krylov_" + kind] += its
            a["vcycles_" + kind] += its
            a["Bapply_" + kind] += int(rec.get("nB") or 0)
            if rec.get("warm"):
                a["warm_tried_" + kind] += 1
                a["warm_used_" + kind] += int(bool(rec.get("warm_used")))
        return w

    def _solve_pair(self, v, dt):
        """einv_pair 'on': the action's two shifted solves fused (rhs/pair_solve.py).  Tolerance: the inexact tolerance of
        the current G call, else solve_tol, else S5_SOLVE_TOL (rhs SOLVE_TOL); warm guesses from the same stores as the
        separate solves (warm_start 'on'); charges solve_r + solve_c (their overhead keys), gmres_it_pair = lockstep
        iterations (+ 1 when a warm guess was tried: its residual, as solve()), set-ups of new (shift, dt)."""
        from integrators.rhs import pair_solve as PS
        JH = PS.install()
        role = self._role()
        warm = self.o["warm_start"] == "on"
        tol = float(self._itol) if self._itol is not None else (
            float(self.o["solve_tol"]) if self.o["solve_tol"] is not None else float(JH.SOLVE_TOL))
        keys = [(WARM_FAMILY.get(role, role), complex(g), float(dt), cz) for g, cz in ((G1, False), (G2, True))]
        prev = [self._ws.get(k) if warm else None for k in keys]
        fr1, fr2 = LG.setup_is_fresh(self.L, G1, dt), LG.setup_is_fresh(self.L, G2, dt)
        with self.led.component("einv"):
            self.led.charge("solve_r")
            self.led.charge("solve_c")
            with self.led.suppress():
                y1, y2, rec = self.timer.time("solve_pair", self.L.solve_pair, G1, G2, v, dt, tol,
                                              None if prev[0] is None else prev[0][4],
                                              None if prev[1] is None else prev[1][4])
            if fr1:
                self.led.info("solve_setup_r", 1)
            if fr2:
                self.led.info("solve_setup_c", 1)
            self.led.info("gmres_it_pair", int(rec["vcycles"]) + int(rec.get("nA_r0") or 0))
            self.led.info("vcycle_pair_r", int(rec["vcycles_each"][0]))
            self.led.info("vcycle_pair_c", int(rec["vcycles_each"][1]))
        if warm:
            self._ws[keys[0]], self._ws[keys[1]] = y1, y2
        self.cnt.d["n_S_real"] += 1
        self.cnt.d["n_S_cplx"] += 1
        self.cnt.vcyc.append(("pair", int(rec["vcycles"])))
        self.paircnt["n_pair"] += 1
        self.paircnt["its_pair"] += int(rec["vcycles"])
        self.paircnt["its_r"] += int(rec["vcycles_each"][0])
        self.paircnt["its_c"] += int(rec["vcycles_each"][1])
        mk = "mode_" + str(rec.get("mode"))
        self.paircnt[mk] = self.paircnt.get(mk, 0) + 1
        if self.solve_log is not None:
            self.solve_log.append((role, "pair", tol, int(rec["vcycles"]), float(rec["rel_true"])))
        a = self._audit_row(role)
        a["solves_r"] += 1
        a["solves_c"] += 1
        a["krylov_r"] += int(rec["vcycles_each"][0])
        a["krylov_c"] += int(rec["vcycles_each"][1])
        a["vcycles_r"] += int(rec["vcycles_each"][0])
        a["vcycles_c"] += int(rec["vcycles_each"][1])
        return y1, y2

    def _solve_tol(self, g, v, dt, role, tol, warm):
        """inexact 'on': the shifted solve at the tolerance tol (rhs/jaxfluids_heat L3D.solve_tx: the warm path's GMRES with
        that tolerance; same operator, preconditioner, iteration cap); warm_start 'on': the guess of the store, as
        _solve_warm"""
        cplx = isinstance(g, complex) and g.imag != 0.0
        fx = getattr(self.L, "solve_tx", None)
        if fx is None:
            raise TypeError("inexact 'on' needs an L with solve_tx (rhs/jaxfluids_heat.L3D)")
        prev, key = None, None
        if warm:
            cz = isinstance(g, complex) or bool(self.p.xp.iscomplexobj(v))
            key = (WARM_FAMILY.get(role, role), complex(g), float(dt), cz)
            prev = self._ws.get(key)
        y, cyc = fx(g, v, dt, tol, None if prev is None else prev[4], warm=warm)
        if warm:
            self._ws[key] = y
        self.cnt.d["n_S_cplx" if cplx else "n_S_real"] += 1
        self.cnt.vcyc.append(("c" if cplx else "r", cyc))
        return y

    def _G_at(self, G, u, nD, nu):
        """G(u) with the inexact tolerance of the update just applied (inexact 'on'); else G(u) itself"""
        if self.o["inexact"] != "on":
            return G(u)
        fk = self.floor_knobs
        t = fk["inexact_eta"] * float(nD) / float(nu)
        self._itol = max(fk["inexact_floor"], min(fk["inexact_cap"], t)) if math.isfinite(t) else fk["inexact_floor"]
        try:
            return G(u)
        finally:
            self._itol = None

    def _solve_warm(self, g, v, dt, role):
        """rhem2.RHEM2.solve (same counters) through L.solve_x0 with the guess of the store (warm_start 'on')"""
        cplx = isinstance(g, complex) and g.imag != 0.0
        cz = isinstance(g, complex) or bool(self.p.xp.iscomplexobj(v))
        key = (WARM_FAMILY.get(role, role), complex(g), float(dt), cz)
        fx = getattr(self.L, "solve_x0", None)
        if fx is None:
            raise TypeError("warm_start 'on' needs an L with solve_x0 (rhs/jaxfluids_heat.L3D)")  # not a numerical failure: never caught as one
        prev = self._ws.get(key)
        y, cyc = fx(g, v, dt, None if prev is None else prev[4])
        self._ws[key] = y
        self.cnt.d["n_S_cplx" if cplx else "n_S_real"] += 1
        self.cnt.vcyc.append(("c" if cplx else "r", cyc))
        return y

    # ------------------------------------------------------------------------------------------- action audit
    def _role(self):
        """the role an E^-1 action / shifted solve serves: the sticky ledger component ('start' = the start ramp,
        'refresh' = a slow-pass L refresh), else an explicit tag ('substep' = the one-step sub-steps of a sub-step
        fallback, 'est_first' = the first step's estimate at the predictor), else the innermost of the ledger components
        pass / pred / est / newton, else 'other'.  A rejected formula attempt's counts move to 'rejected_<role>'."""
        led = self.led
        if led._sticky:
            return led._sticky[-1]
        if self._rtag:
            return self._rtag[-1]
        for c in reversed(led._comp):
            if c in ("pass", "pred", "est", "newton"):
                return c
        return "other"

    def _tag(self, role):
        """an explicit role tag for the block (popped on exit, exceptions included)"""
        import contextlib

        @contextlib.contextmanager
        def cm():
            self._rtag.append(role)
            try:
                yield
            finally:
                self._rtag.pop()
        return cm()

    def _audit_row(self, role):
        a = self.audit.get(role)
        if a is None:
            a = self.audit[role] = {k: 0 for k in AUDIT_KEYS}
        return a

    def _audit_snap(self):
        return {r: dict(d) for r, d in self.audit.items()}

    def _audit_relabel(self, snap, prefix="rejected_"):
        """every count since snap moves from role r to prefix + r (a rejected formula attempt)"""
        for r in list(self.audit):
            if r.startswith(prefix):
                continue
            d0 = snap.get(r, {})
            cur = self.audit[r]
            moved = {k: cur[k] - d0.get(k, 0) for k in AUDIT_KEYS}
            if any(moved.values()):
                dst = self._audit_row(prefix + r)
                for k, n in moved.items():
                    cur[k] -= n
                    dst[k] += n

    def action_audit(self):
        """{role: counts} plus 'total' (every role summed)"""
        out = {r: dict(d) for r, d in sorted(self.audit.items())}
        tot = {k: 0 for k in AUDIT_KEYS}
        for d in self.audit.values():
            for k in AUDIT_KEYS:
                tot[k] += d[k]
        out["total"] = tot
        return out

    def kappa(self, u):
        if self.fields is None:
            return None
        with self.led.atomic("kappa"):
            return self.fields.kappa(u)

    def speed(self, u):
        if self.fields is None:
            return None
        with self.led.atomic("speed"):
            return self.fields.speed(u)

    def _nn(self, net, *x):
        with self.led.atomic(LG.net_key(net)):
            out = self.timer.time(LG.net_key(net), net.infer, *x)
        self.cnt.d["n_NN"] += 1
        return out

    def _feat(self, fn, key=None):
        """one whole run-time feature build, charged as ONE key.  key: the builder's name ('feat[pass_channels]', ...),
        given explicitly: the 1-D lambda rule (ledger3d.feat_key, the first name a lambda loads) would read the MODULE
        alias of `lambda: F3.pass_channels(...)` and charge all three builders as 'feat[F3]', a key no price table holds"""
        key = key or LG.feat_key(fn)
        with self.led.component("feat"):
            out = self.timer.time(key, fn)
            self.led.charge(key)
        self.cnt.d["n_feat"] += 1
        return out

    # ------------------------------------------------------------------------------------------- the rational action
    def einv(self, v, dt, tan=False):
        n = _size(v)
        self._audit_row(self._role())["actions"] += 1
        if self._den == "E3":                            # the two-step package's start members (rhem2 poles)
            out = R2.RHEM2.einv(self, v, dt, tan)
        else:
            assert self._den == "Q23", self._den
            self.cnt.d["n_actions"] += 1
            if self.o["einv_pair"] == "on" and not (tan and self.tcyc is not None) and not self.p.xp.iscomplexobj(v):
                w1, w2 = self._solve_pair(v, dt)
            else:
                w1 = self.solve(G1, v, dt, tan)
                w2 = self.solve(G2, v, dt, tan)
            out = self._kern["polecomb"](w1, w2, C1, C2)
        with self.led.component("einv"):
            self._V("scale", n)
            self._V("vop", n)
            self._V("axpy", n)
        return out

    def _polewise(self, terms, dt, tan=False):
        raise AssertionError("polewise is a two-step ablation; not offered by the three-step scheme")

    def _vterms(self, terms):
        """rhem2.weighted / horner coefficient grouping, charged: one scale per filled slot, one axpy per further term"""
        deg = max(len(p) for p, _, _ in terms) - 1
        V = []
        n = None
        for k in range(deg + 1):
            acc = None
            for p, s, v in terms:
                if k < len(p) and p[k] != 0.0:
                    n = _size(v)
                    if acc is None:
                        acc = (s * p[k]) * v
                        self._V("scale", n)
                    else:
                        acc = acc + (s * p[k]) * v
                        self._V("axpy", n)
            V.append(acc)
        return deg, V, n

    def weighted(self, terms, dt, extra=None, tan=False):
        """rhem2.RHEM2.weighted (same arithmetic), charged"""
        if self.polewise:
            return self._polewise(terms + (extra or []), dt, tan)
        deg, V, n = self._vterms(terms)
        acc = V[deg]
        for k in range(deg - 1, -1, -1):
            acc = dt * self.Lap(acc) if V[k] is None else V[k] + dt * self.Lap(acc)
            self._V("scale" if V[k] is None else "axpy", n)
        if extra is not None:
            acc = acc + extra
            self._V("axpy", n)
        return self.einv(acc, dt, tan)

    def horner(self, terms, dt):
        deg, V, n = self._vterms(terms)
        acc = V[deg]
        for k in range(deg - 1, -1, -1):
            acc = dt * self.Lap(acc) if V[k] is None else V[k] + dt * self.Lap(acc)
            self._V("scale" if V[k] is None else "axpy", n)
        return acc

    def gmres(self, A, b, rtol):
        """rhem2.RHEM2.gmres (same arithmetic) with its vector updates charged (dot / norm through the counted problem)"""
        with self.led.component("gmres"):
            n = _size(b)
            x, info = self._gmres_body(A, b, rtol, n)
        return x, info

    def _gmres_body(self, A, b, rtol, n):
        import numpy as np
        p = self.p
        bn = p.norm(b)
        if not (bn > 0.0) or not math.isfinite(bn):
            return 0.0 * b, {"its": 0, "rel": 0.0 if bn == 0.0 else float("nan"), "status": "zero_rhs" if bn == 0.0
                             else "nonfinite_rhs"}
        m = self.gmres_max
        V = [b / bn]
        self._V("scale", n)
        H = np.zeros((m + 1, m))
        g = np.zeros(m + 1)
        g[0] = bn
        cs, sn = np.zeros(m), np.zeros(m)
        k_used, rel, status = 0, 1.0, "maxit"
        for k in range(m):
            self.cnt.d["n_krylov"] += 1
            w = A(V[k])
            for _ in range(2):
                for i in range(k + 1):
                    hij = p.dot(V[i], w)
                    H[i, k] += hij
                    w = w - hij * V[i]
                    self._V("axpy", n)
            hn = p.norm(w)
            H[k + 1, k] = hn
            for i in range(k):
                a, bb = H[i, k], H[i + 1, k]
                H[i, k], H[i + 1, k] = cs[i] * a + sn[i] * bb, -sn[i] * a + cs[i] * bb
            a, bb = H[k, k], H[k + 1, k]
            den = math.hypot(a, bb)
            cs[k], sn[k] = (a / den, bb / den) if den > 0 else (1.0, 0.0)
            H[k, k], H[k + 1, k] = cs[k] * a + sn[k] * bb, 0.0
            g[k + 1] = -sn[k] * g[k]
            g[k] = cs[k] * g[k]
            k_used = k + 1
            rel = abs(g[k + 1]) / bn
            if not math.isfinite(rel):
                status = "nonfinite"
                break
            if rel <= rtol:
                status = "ok"
                break
            if hn == 0.0:
                status = "breakdown"
                break
            V.append(w / hn)
            self._V("scale", n)
        y = np.linalg.solve(np.triu(H[:k_used, :k_used]), g[:k_used]) if k_used else np.zeros(0)
        x = None
        for i in range(k_used):
            x = float(y[i]) * V[i] if x is None else x + float(y[i]) * V[i]
            self._V("scale" if i == 0 else "axpy", n)
        if status == "maxit" and rel > R2.GMRES_STAG:
            status = "stagnation"
        return x, {"its": k_used, "rel": float(rel), "status": status}

    # ------------------------------------------------------------------------------------------- 1-D polynomial algebra
    def _comb(self, terms):
        """terms = [(coeffs, vector, scalar)] -> list c_i = sum scalar*coeffs[i]*vector (1-D RHEM2._comb, charged)"""
        xp = self.p.xp
        d = max(len(c) for c, _, _ in terms)
        out = [None] * d
        for c, v, a in terms:
            for i, ci in enumerate(c):
                w = (a * ci) * v
                out[i] = w if out[i] is None else out[i] + w
        n_ = _size(terms[0][1])
        ne = sum(len(c) for c, _, _ in terms)
        nfill = sum(o is not None for o in out)
        self._V("scale", n_, nfill)
        self._V("axpy", n_, ne - nfill)
        self._V("vop", n_, d - nfill)
        return [xp.zeros_like(terms[0][1]) if o is None else o for o in out]

    def _hornerX(self, h, cs):
        """sum_i (h L)^i c_i by Horner (1-D RHEM2._horner with Xv(v) = h L v)"""
        out = cs[-1]
        for c in reversed(cs[:-1]):
            out = h * self.Lap(out) + c
        self._V("axpy", _size(cs[-1]), len(cs) - 1)
        return out

    # ------------------------------------------------------------------------------------------- one three-step step
    def step(self, S, dt, tight=False):
        """S: {u, um, uq, f, fm, fq, Jf (= J f + f_t at u), t, e_prev, crate (Newton), crate_p (passes)}.
        Returns (new S, record).  StepFail on a failed attempt (its record appended to the exception)."""
        s0 = self.cnt.snap()
        l0 = self.led.snapshot()
        t0w = time.perf_counter()
        self._att = None
        base = {"kind": "three_step", "t": S["t"] + dt, "t_from": S["t"], "dt": dt, "tight": bool(tight)}
        if self.o["rules"] in ("1d", "g7"):
            self._a0 = self._audit_snap()
            return self._step_1d(S, dt, s0, l0, t0w)
        try:
            S2, rec = self._step_body(S, dt, tight)
        except StepFail as ex:
            self._attempt_record(ex, s0, t0w, base)
            ex.records[-1]["ledger"] = _ckeys(self.led.diff(l0))
            raise
        rec.update(self.cnt.diff(s0))
        rec["ledger"] = _ckeys(self.led.diff(l0))
        rec["wall_s"] = time.perf_counter() - t0w
        return S2, rec

    def _step_1d(self, S, dt, s0, l0, t0w):
        """1-D RHEM2._step_body: the formula step; on failure (no contraction, a non-finite / blown-up / inadmissible
        state) the macro step is redone as one-step-member sub-steps (SUBSTEP_SIZES_1D x dt); the history stays uniform"""
        p, xp = self.p, self.p.xp
        nrec0 = len(self.record) if self.record is not None else 0
        npr0 = len(self.record_passes) if self.record_passes is not None else 0
        reason = None
        self._last_iter = None
        skip = self._skip_decide()
        self._pending_formula_stop = None
        try:
            if skip is not None:                         # skip_after_fallback 'on': no full-dt attempt this step
                self._last_st = {"crate_p": S.get("crate_p", 1.0), "crate": S.get("crate", 1.0), "attempts": [],
                                 "skipped": True}
                raise _SkipAttempt(skip)
            S2, rec = self._step_body(S, dt, False)
            u = S2["u"]
            ok = bool(xp.all(xp.isfinite(u)))
            if ok and p.norm(u) <= 1e6 * (1.0 + p.norm(S["u"])) and p.admissible(u):
                rec.update(self.cnt.diff(s0))
                rec["ledger"] = _ckeys(self.led.diff(l0))
                rec["wall_s"] = time.perf_counter() - t0w
                rec["substep_fallback"] = False
                try:                                           # piece_eref 'capped': the last accepted estimate
                    e_acc_ = float(S2.get("e_prev"))
                    if math.isfinite(e_acc_) and e_acc_ > 0.0:
                        self._eref_acc = (e_acc_, float(dt))
                        if self._unified:
                            self._e_last = (e_acc_, float(dt), "full_step")
                except (TypeError, ValueError):
                    pass
                if self._v3:                                   # stop_v3: e_ref of later steps at the SAME dt
                    try:
                        e_v3 = float(S2.get("e_prev"))
                        if math.isfinite(e_v3) and e_v3 > 0.0:
                            self._v3_eref[float(dt)] = e_v3
                    except (TypeError, ValueError):
                        pass
                if self.stop_hook is not None:                 # record only
                    lst_h = getattr(self, "_last_st", None) or {}
                    self.stop_hook(dict(kind="full", S=S, h=float(dt), u=u, Lpt=lst_h.get("Lpt_stop"),
                                        nu=lst_h.get("nu_stop"), stop=dict(lst_h.get("stop") or {}),
                                        npass=lst_h.get("npass_step"),
                                        e_ref=(lst_h.get("e_ref_used") if lst_h.get("e_ref_used") is not None else
                                               (lst_h.get("stop") or {}).get("e_prev_used"))))
                if self._pending_formula_stop is not None:     # record only: the accepted step's stop-error estimate
                    self.stop_sum["formula"] += self._pending_formula_stop
                    self.stop_sum["n_formula"] += 1
                    self._pending_formula_stop = None
                if self.o["skip_after_fallback"] == "on":
                    self._skip.update(last_fell_back=False, since=0, qhat=None)
                if self.o["piece_stop"] == "relative":       # the last finite estimate of the run (carried)
                    self._carry_eref(S2.get("e_prev"), dt)
                return S2, rec
            self.cnt.d["n_inadm"] += 1
            reason = "accepted state non-finite, blown up or inadmissible"
            self.last_bad = {"t": float(S["t"] + dt), "reason": reason, "u_bad": u, "u_good": S["u"],
                             "passes": list((self._att or {}).get("corr") or [])}
        except (StepFail, ValueError, FloatingPointError) as ex:     # 1-D RHEM2.step (rhem2.py:341) also falls back on a
            reason = "%s: %s" % (type(ex).__name__, ex)              # solver exception (LinAlgError is a ValueError);
            # RuntimeError is NOT caught (1-D catches it as its no-contraction signal; here that is StepFail, and on the
            # GPU a RuntimeError is how XLA reports OOM / device errors, which must not be retried as sub-steps)
            self.last_bad = {"t": float(S["t"] + dt), "reason": reason, "u_bad": self._last_iter, "u_good": S["u"],
                             "passes": list((self._att or {}).get("corr") or [])}
        # the rejected formula attempt, for the logs (the numerics never read it; its pass rows go to the data recorder
        # when one is attached, below): its passes
        # (q per pass, |du|), its slow-pass refreshes, the reason it was rejected, the e_prev its stop rule used
        lst_ = getattr(self, "_last_st", None) or {}             # set at the top of this attempt's _step_body
        hist_ = lst_.get("hist") or []
        attempt = {"attempt_npass": len(hist_),
                   "attempt_rates": [float(c["rate"]) for c in hist_ if c.get("rate") is not None],
                   "attempt_du": [float(c["du"]) for c in hist_ if c.get("du") is not None],
                   "attempt_modes": [c.get("mode") for c in hist_],
                   "attempt_Lrefresh_at": [list(x) for x in lst_.get("Lref_at", [])],
                   "attempt_reason": reason, "attempt_first": S.get("e_prev") is None,
                   "attempt_e_prev_used": (float(lst_["e_prev"]) if lst_.get("e_prev") is not None else None)}
        if self._unified:                                # stop_unified: the e_ref the attempt's stop test really used
            attempt.update(attempt_e_ref_used=lst_.get("e_ref_used"), attempt_e_ref_src=lst_.get("e_ref_src"))
        self._att = None
        if self.data_recorder is not None and lst_.get("pass_buf"):
            self.data_recorder.rejected(lst_["pass_buf"], reason)            # the last (rejected) attempt's passes
            lst_["pass_buf"] = []
        # the rejected attempt's slow-pass refreshes are NOT the redundant refresh work of a main step (C_refresh counts
        # the accepted main steps only, as the 1-D definition; 1-D cannot separate them in a run with sub-step
        # fallbacks and deducts none there): they move to 'refresh_rejected' (still in Cmeas / C_adj)
        self.led.relabel(l0, "refresh", "refresh_rejected")
        self._audit_relabel(self._a0)                    # the action audit: the attempt's actions -> rejected_<role>
        if self.record is not None:                      # training records: accepted formula steps only
            del self.record[nrec0:]
        if self.record_passes is not None:
            del self.record_passes[npr0:]
        self.cnt.d["n_subfb"] += 1
        self._fb_q1 = []
        un, tt = S["u"], S["t"]
        u = un
        self._den = "Q23"
        self._sub_kind = "fallback"                          # record only: the data recorder's sub-step flag
        sn0 = dict(self.subnet)
        self._subnet_live = True                             # substep_net: the net may act only in these solves
        self._fb = {"t_n": float(tt), "dt": float(dt), "un": S["u"], "um": S["um"], "uq": S["uq"], "fn": S["f"],
                    "fm": S["fm"], "fq": S["fq"], "uP": lst_.get("uP")}   # the step context of the pieces (read only)
        if self.o["piece_stop"] == "relative":           # e_ref of the pieces (spec 1.3b): the rejected attempt's own
            self._fb.update(self._piece_eref(lst_, S, dt))   # estimate, else the carried one, else none (the 'abs' rule)
        try:
            with self._tag("substep"):
                for frac in FALLBACK_SCHEDULES[self.o["fallback_schedule"]]:
                    u = self._onestep_1d(u, tt, frac * dt)
                    tt += frac * dt
                    self.cnt.d["n_rampsteps"] += 1
        finally:
            self._subnet_live = False
            self._fb = None
        if not bool(xp.all(xp.isfinite(u))) or p.norm(u) > 1e6 * (1.0 + p.norm(un)):   # 1-D advance guard (base.py:246):
            raise StepFail("run failed: the sub-step result is non-finite or blown up (|u| > 1e6 (1 + |u_n|))")  # run fails
        t1 = S["t"] + dt
        f1 = self.f(u, t1)
        Jf1 = self.jvp(u, f1, t1) + self.ft(u, t1)
        est_end_ = self._piece_level(t1, u, f1, Jf1) if self._unified else None   # the last piece's estimate (no extra f)
        lst = getattr(self, "_last_st", None) or {}          # the 1-D carried rates live on the scheme: the failed
        S2 = {"u": u, "um": un, "uq": S["um"], "f": f1, "fm": S["f"], "fq": S["fm"], "Jf": Jf1, "t": t1,   # attempt's
              "e_prev": None, "crate": lst.get("crate", S.get("crate", 1.0)),                          # updates stay
              "crate_p": lst.get("crate_p", S.get("crate_p", 1.0))}
        if self.o["pred_after_fallback"] == "free":          # the next step may use the free predictor (history complete)
            S2["after_fallback"] = True
        if self.o["skip_after_fallback"] == "on":            # the skip state for the next steps (record: rec below)
            qh = [(float(dt) / hp) * q1 for hp, q1 in self._fb_q1 if hp > 0 and q1 is not None]
            self._skip.update(last_fell_back=True, since=(self._skip["since"] + 1) if skip is not None else 0,
                              qhat=max(qh) if qh else None)
        rec = {"t": t1, "dt": dt, "status": "accepted", "kind": "three_step_substep_fallback", "t_from": S["t"],
               "substep_fallback": True, "fallback_reason": reason, "e_est": None, "npass": 0, "stop": "substeps",
               "modes": [], "rho": [], "rates": []}
        rec.update(attempt)
        if self._unified:                                # record only: the estimate of the macro step's last piece
            rec["piece_est_end"] = (est_end_[0] if est_end_ is not None else None)
            rec["four_levels_end"] = bool(est_end_ is not None and est_end_[2])
        if self.o["substep_net"] == "on":                    # record only ('off': the record is unchanged)
            rec["substep_net"] = {k: self.subnet[k] - sn0[k] for k in self.subnet}
        if self.o["fallback_schedule"] != "ramp":            # record only ('ramp': the record is unchanged)
            rec["fallback_schedule"] = self.o["fallback_schedule"]
        if self.o["skip_after_fallback"] == "on":            # record only
            rec["attempt_skipped"] = skip is not None
            rec["skip_state"] = dict(self._skip)
        rec.update(self.cnt.diff(s0))
        rec["ledger"] = _ckeys(self.led.diff(l0))
        rec["wall_s"] = time.perf_counter() - t0w
        return S2, rec

    def _skip_decide(self):
        """skip_after_fallback 'on': None = attempt the full dt this step; else the reason the attempt is skipped"""
        if self.o["member_only"] == "on":                 # the piece-member order arm: never a full-dt attempt
            return "member_only: no full-dt attempt (the one-step member alone)"
        if self.o["skip_after_fallback"] != "on" or not self._skip["last_fell_back"]:
            return None
        qh = self._skip["qhat"]
        if qh is not None and qh < SKIP_QHAT:
            self.skipcnt["n_retry_rate"] += 1
            return None
        if self._skip["since"] + 1 >= SKIP_M:
            self.skipcnt["n_retry_m"] += 1
            return None
        self.skipcnt["n_skipped"] += 1
        return "attempt skipped: the previous step fell back (%d skipped since the last attempt, q_hat %s)" % (
            self._skip["since"], qh)

    def _piece_level(self, t, u, f, Jf, h_est=None):
        """stop_unified (spec v2.3): keep the accepted level (t, u, f, J.f) of a fallback piece and, when the last four levels are
        equally spaced, the estimate of the piece that ended at this level: e = EW_omega(0) s |alpha| (s = the spacing; the full
        step's formula, alpha_parts + ALPHA3, L as currently set), no solve.  Returns (e or None, s or None, four equal
        levels?); when t repeats the last level (a halved piece restarting, the next macro step's first piece) nothing new is
        computed and the result at that level is returned (the estimate of the piece that ended there)"""
        L_ = self._levels
        if L_ and abs(L_[-1][0] - float(t)) <= 1e-12 * (1.0 + abs(float(t))):
            return self._lvl_res
        L_.append((float(t), u, f, Jf))
        del L_[:-4]
        self._lvl_res = (None, None, False)
        if len(L_) < 4:
            return self._lvl_res
        g1, g2, g3 = L_[1][0] - L_[0][0], L_[2][0] - L_[1][0], L_[3][0] - L_[2][0]
        if not (g3 > 0.0 and abs(g1 - g3) <= 1e-9 * g3 and abs(g2 - g3) <= 1e-9 * g3):
            return self._lvl_res
        p, n = self.p, _size(u)
        with self.led.component("est"):
            a_f, a_u = self._kern["alpha_parts"](L_[0][2], L_[1][2], L_[2][2], L_[2][3], L_[3][2], L_[3][3], L_[0][1], L_[1][1],
                                                 L_[2][1], L_[3][1], g3, ALPHA3)
            alpha = a_f - self.Lap(a_u)
            self._V("axpy", n, 12)
            self._V("scale", n, 2)
            e = float(HEM3["EWom"][0] * g3 * p.norm(alpha))
        if math.isfinite(e) and e > 0.0:
            self._e_last = (e, g3, "piece")
        self._lvl_res = (e, g3, True)
        return self._lvl_res

    def _carry_eref(self, e, dt):
        """piece_stop 'relative': keep (e, dt) as the run's last finite positive full-step estimate"""
        try:
            e = float(e)
        except (TypeError, ValueError):
            return
        if math.isfinite(e) and e > 0.0:
            self._eref_last = (e, float(dt))

    def _piece_eref(self, lst_, S, dt):
        """piece_stop 'relative': the reference estimate of this macro step's fallback pieces -- (1) the estimate the
        rejected attempt's stop rule used (st['e_prev']: the lagged e_prev of the last accepted formula step, or the
        first-step estimate at the predictor after a fallback), (2) else the run's last finite estimate (carried, its
        own dt), (3) else none (the pieces use the 'abs' rule, counted).  stop_unified 'on': ONLY the last ever accepted
        full step's estimate at its own dt (self._eref_acc), else none (the floor alone); never the attempt's or the carry"""
        if self._unified:                                # spec v2.3: each piece reads self._e_last at its own start
            return {"e_ref": None, "dt_ref": None, "e_ref_src": None}
        e = lst_.get("e_prev")
        try:
            e = float(e) if e is not None else None
        except (TypeError, ValueError):
            e = None
        if e is not None and math.isfinite(e) and e > 0.0:
            src = "attempt_lagged" if S.get("e_prev") is not None else "attempt_first_estimate"
            self.piece_stop_cnt["src_attempt"] += 1
            self._carry_eref(e, dt)
            if self.o["piece_eref"] == "capped":         # bug fix (floor_checks/04): never above the last accepted step
                if self._eref_acc is not None:
                    ea = self._eref_acc[0] * (float(dt) / self._eref_acc[1]) ** PIECE_EST_POWER
                    if ea < e:
                        self.capcnt["n_eref_capped"] += 1
                        return {"e_ref": ea, "dt_ref": float(dt), "e_ref_src": src + "|accepted_cap",
                                "e_ref_attempt": e}
                    return {"e_ref": e, "dt_ref": float(dt), "e_ref_src": src + "|below_accepted"}
                self.capcnt["n_eref_uncapped"] += 1
                return {"e_ref": e, "dt_ref": float(dt), "e_ref_src": src + "|attempt_uncapped"}
            return {"e_ref": e, "dt_ref": float(dt), "e_ref_src": src}
        if self._eref_last is not None:
            self.piece_stop_cnt["src_carried"] += 1
            return {"e_ref": self._eref_last[0], "dt_ref": self._eref_last[1], "e_ref_src": "carried"}
        self.piece_stop_cnt["src_none"] += 1
        return {"e_ref": None, "dt_ref": None, "e_ref_src": "none"}

    # ------------------------------------------------------------------------------------------- the 1-D start member
    def _onestep_1d(self, u0, t0, h, depth=0):
        """1-D RHEM2._one_step: one step of the one-step member (Pade (2,3) denominator, numerators one_step_1d) solved by
        _onestep_1d_solve; a failed or inadmissible solve halves the sub-step (depth <= 4), counted n_starthalve"""
        p, xp = self.p, self.p.xp
        try:
            self._pdepth = depth                             # record only (piece_log)
            self._last_piece_stop = None
            u = self._onestep_1d_solve(u0, t0, h)
            if bool(xp.all(xp.isfinite(u))) and p.admissible(u):
                if self.stop_hook is not None and self._subnet_live and self._last_piece_stop is not None:   # record only
                    self.stop_hook(dict(self._last_piece_stop, kind="piece", depth=int(depth), u=u))
                return u
            if self.piece_log and self._subnet_live and self.piece_log[-1].get("ok"):   # record only
                self.piece_log[-1].update(ok=False, rule="inadmissible", reason="end state inadmissible / non-finite",
                                          u_end=None)
            if self._subnet_live and depth == 0 and self.o["skip_after_fallback"] == "on" and self._fb_q1:
                # the piece stopped (its q_1 logged as ok) but its end state failed: a failed piece for q_hat (q >= 1)
                h_, q_ = self._fb_q1[-1]
                self._fb_q1[-1] = (h_, max(1.0, q_ if q_ is not None else 1.0))
            raise _OneStepFail("start: inadmissible state")
        except (_OneStepFail, FloatingPointError, ValueError) as ex:
            if depth >= 4:
                raise self._fail("one-step member failed after 4 halvings at t %.6g (%s)" % (t0, ex),
                                 {"k": None, "mode": "one_step", "dt": h})
            if self.o["piece_halve"] == "off" and self._subnet_live:     # piece-member order arm: no halving
                raise self._fail("one-step member piece failed at t %.6g, h %.6g, no halving (%s)" % (t0, h, ex),
                                 {"k": None, "mode": "one_step", "dt": h})
            self.cnt.d["n_starthalve"] += 1
            self.halve_cnt["fallback" if self._subnet_live else "start_ramp"] += 1     # record only
            uh = self._onestep_1d(u0, t0, 0.5 * h, depth=depth + 1)
            return self._onestep_1d(uh, t0 + 0.5 * h, 0.5 * h, depth=depth + 1)

    def _onestep_1d_solve(self, u0, t0, h):
        """1-D RHEM2._one_step_solve, solver 'production' without start_newton: f-form residual of the one-step member;
        guess 'auto' (Taylor-2 unless its second-order term is not small, then the rational guess, one action);
        Picard passes, L refreshed at the iterate on pass 0 and when the rate exceeds 0.2 (at most 3 refreshes); stop
        min(1, rate) |du| <= 1e-7 (1 + |u^P|); a rate above picard_rate after the refreshes, or 60 passes -> _OneStepFail"""
        p, o = self.p, self.o
        t1 = t0 + h
        plog = self.piece_log is not None and self._subnet_live          # record only: fallback pieces, never the ramp
        if plog:
            _pl0, _pt0 = self.led.snapshot(), time.perf_counter()
            self._piece_u0 = u0
        setup, G, uP0 = self._onestep_ops(u0, t0, h)
        setup(u0)
        est_prev_ = self._piece_level(t0, u0, self._last_f0, self._last_Ndf0) if (self._unified and self._subnet_live) else None
        uP = self._piece_initial_iterate(u0, t0, h, uP0)
        u = uP
        nu = 1.0 + p.norm(u)
        self._piece_nu = float(nu)                           # record only (piece_log 'nu')
        if self._v3 and self._subnet_live:              # stop rule v3 (fallback pieces only; the start ramp unchanged)
            return self._piece_v3(u0, t0, h, u, nu, G, setup, plog, _pl0 if plog else None, _pt0 if plog else None)
        g = G(u)
        Lpt = u0                                             # record only: the point of the current L
        drec = self.data_recorder
        if drec is not None:
            drec.sub_begin(getattr(self, "_sub_kind", "ramp"), u0, t0, h, uP)
        refreshed, want_refresh = 0, False
        fresh_prev_ = False                                  # NN2 v2.1 rule: was pass k-1's L re-formed at its own iterate
        # substep_net 'on' (fallback study 1A): the net acts only in the sub-step FALLBACK (never the start ramp); nd_prev
        # is then |D_(k-1)|, the applied update (= |d_(k-1)| on every pass without the net: 'off' is bit-identical)
        use_net = o["substep_net"] == "on" and self.pass_net is not None and self._subnet_live
        du_prev, D_prev, nd_prev, prev_net, net0 = self._piece_net_history(u0, t0, h)
        g7rule = o["piece_reject"] == "rate_gt1" and self._subnet_live   # fallback pieces only, never the start ramp
        slog = {"kind": getattr(self, "_sub_kind", "ramp"), "h": float(h), "npass": 0, "n_net": 0, "n_nonfinite": 0,
                "rates": []}
        # piece_stop 'relative' (spec 1.3b): fallback pieces only (never the start ramp); e_piece = e_ref (h / dt_ref)^5
        rel = o["piece_stop"] == "relative" and self._subnet_live and self._fb is not None
        thr_rel, e_piece = None, None
        # the 'abs' tolerance: fallback pieces piece_abs_tol, the start ramp start_tol (both default START_TOL_1D)
        abs_tol = self.floor_knobs["piece_abs_tol" if self._subnet_live else "start_tol"]
        if rel:
            if self._unified:                            # spec v2.3: the most recent accepted estimate, full step or piece
                er, dr, src_ = self._e_last if self._e_last is not None else (None, None, "none")
                self.piece_stop_cnt["src_%s" % src_] = self.piece_stop_cnt.get("src_%s" % src_, 0) + 1
                slog.update(four_levels=bool(est_prev_ is not None and est_prev_[2]),
                            est_prev=(est_prev_[0] if est_prev_ is not None else None),
                            est_prev_h=(est_prev_[1] if est_prev_ is not None else None))
            else:
                er, dr, src_ = self._fb.get("e_ref"), self._fb.get("dt_ref"), self._fb.get("e_ref_src")
            if er is not None and dr:
                e_piece = float(er) * (float(h) / float(dr)) ** PIECE_EST_POWER
                thr_rel = self.floor_knobs["piece_theta"] * e_piece
                slog.update(e_piece=e_piece, e_ref=float(er), dt_ref=float(dr), e_ref_src=src_,
                            stop_rule="unified" if self._unified else "relative")
            elif self._unified:                          # no estimate exists yet: the floor alone decides
                slog.update(e_piece=None, e_ref=None, dt_ref=None, e_ref_src="none", stop_rule="unified")
            else:
                slog.update(e_piece=None, e_ref_src="none", stop_rule="abs (no estimate)")
        try:
            for it in range(PASS_CAP):
                du = -1.0 * g
                nd = p.norm(du)
                rate = nd / nd_prev if it > 0 and nd_prev > 0 else 1.0
                D, nD, net_on = du, nd, False
                fresh_ = Lpt is u                                # L re-formed at THIS iterate
                self._v21_crossL = v21_cross_l(it, fresh_, fresh_prev_)   # NN2 v2.1 only: no clean q on this pass
                fresh_prev_ = fresh_
                if use_net and (it > 0 or net0):
                    D, nD, rate, net_on = self._subnet_pass(du, nd, rate, du_prev, D_prev, nd_prev, prev_net, u, u0, h,
                                                            slog)
                    if plog:                                     # record only: the g7 gate secant of this pass
                        slog.setdefault("gate", []).append([int(it), float(self._last_gate_q), bool(net_on)])
                if drec is not None:                             # record only (the sub-step records, spec v4 1c)
                    drec.sub_row(dict(k=it, u=u, dup=du, dup_prev=du_prev, kappa=self.kappa(u),
                                      rate=float(rate), q_unc=float(rate) if it > 0 else None,
                                      rho=float(rate) if it > 0 else None, Lfresh=int(Lpt is u),
                                      placeholder=int(it == 0), net_on=int(net_on), dx=getattr(self.fields, "dx", None),
                                      refreshed=int(refreshed)))
                slog["npass"] = it + 1
                if it > 0:
                    slog["rates"].append(float(rate))
                if plog:                                         # record only: the pass series of the piece
                    slog.setdefault("d", []).append(float(nd))
                    slog.setdefault("D", []).append(float(nD))
                    slog.setdefault("c_over_d", []).append(float(self._last_c_ratio) if net_on else None)
                    if thr_rel is not None or (rel and self._unified):   # [F(q) |D|, theta e_piece, |D|, floor]
                        slog["stop_value"] = [float(fac_g7(rate) * nD), None if thr_rel is None else float(thr_rel), float(nD),
                                              float(self.floor_knobs["piece_floor"] * nu)]
                    else:
                        slog["stop_value"] = [float(min(1.0, rate) * nD), float(abs_tol * nu)]
                    if self.piece_keep_iterates:
                        slog.setdefault("iterates", []).append(u)
                if plog and net_on:
                    slog.setdefault("net_passes", []).append(int(it))
                if g7rule and it > 0 and rate > 1.0:
                    raise _OneStepFail("piece: pass rate %.4g > 1 (rate_gt1 rule)" % float(rate))
                if it > 0 and rate > o["picard_rate"] and (refreshed >= START_MAX_REFRESH_1D or (
                        o["L_refresh"] == "frozen" and self._subnet_live)):      # 'frozen': no refresh to wait for
                    self.noncontract.append({"t": float(t1), "loop": "one-step member", "pass": it, "rate": float(rate),
                                             "rule": "rate > %g after %d refreshes" % (o["picard_rate"], refreshed)})
                    raise _OneStepFail("start: functional corrections do not contract")
                elif o["L_refresh"] == "every" and self._subnet_live:      # 'every': the pieces re-form L every pass
                    want_refresh = True
                elif refreshed < START_MAX_REFRESH_1D and ((it > 0 and rate > START_REFRESH_RATE_1D) or it == 0) and                         not (o["L_refresh"] == "frozen" and self._subnet_live):      # 'frozen': pieces keep L at u0
                    want_refresh = True
                self.cnt.d["n_corr"] += 1
                self.cnt.d["n_corr_func"] += 1
                u = u + D                                        # D = du on every pass without the net
                if not bool(p.xp.all(p.xp.isfinite(u))):
                    raise _OneStepFail("start corrections diverged")
                if rel and self._unified:                        # the unified stop (the full step's function)
                    stop_now, kind_ = stop_unified(rate, nD, e_piece, nu, self.floor_knobs["piece_theta"],
                                                   self.floor_knobs["piece_floor"])
                    if stop_now:
                        slog["stop_kind"] = kind_
                elif thr_rel is not None:                        # piece_stop 'relative'
                    stop_now, kind_ = piece_stop_relative(rate, nD, thr_rel, nu, self.floor_knobs["piece_floor"])
                    cap_ = self.floor_knobs["piece_stop_cap"]
                    if stop_now and kind_ == "theta" and cap_ is not None and min(1.0, rate) * nD > cap_ * nu:
                        stop_now = False                             # bug fix (floor_checks/04): the absolute upper cap
                        self.capcnt["n_cap_blocked"] += 1
                    if stop_now:
                        slog["stop_kind"] = kind_
                else:
                    stop_now = min(1.0, rate) * nD <= abs_tol * nu   # nD = nd on every pass without the net
                    if stop_now and rel:
                        slog["stop_kind"] = "abs_noest"
                if stop_now:
                    if self.stop_hook is not None:                       # record only (the stop's L point)
                        self._last_piece_stop = dict(u0=u0, t0=float(t0), h=float(h), Lpt=Lpt, nu=float(nu), npass=it + 1,
                                                     stop_kind=slog.get("stop_kind"))
                    sk_ = "pieces" if self._subnet_live else "start"       # record only: the stop-error estimate
                    self.stop_sum[sk_] += float(fac_g7(rate) * nD)
                    self.stop_sum["n_" + sk_] += 1
                    if self.start_log is not None and not self._subnet_live:   # record only: the start-ramp solves
                        self.start_log.append(dict(h=float(h), t0=float(t0), depth=int(self._pdepth), npass=it + 1,
                                                   rates=list(slog["rates"]), D_last=float(nD), nu=float(nu),
                                                   stop_value=[float(min(1.0, rate) * nD), float(abs_tol * nu)],
                                                   F_q_D=float(fac_g7(rate) * nD), ok=True))
                    if rel:
                        self.piece_stop_cnt[{"theta": "n_theta", "floor": "n_floor"}.get(slog["stop_kind"],
                                                                                          "n_abs_noest")] += 1
                    if drec is not None:
                        drec.sub_end(True, "stop", u)
                    if self.sub_log is not None:
                        self.sub_log.append(dict({k: v for k, v in slog.items() if k not in PLOG_ONLY}, ok=True,
                                                 n_refresh=int(refreshed)))
                    if self._subnet_live and self._pdepth == 0 and o["skip_after_fallback"] == "on":
                        # q_hat input: the pass-1 rate (a piece that stopped at pass 0 has none: not used)
                        self._fb_q1.append((float(h), float(slog["rates"][0]) if slog["rates"] else None))
                    if plog:
                        self._piece_rec(slog, True, refreshed, None, t0, h, u, _pl0, _pt0)
                    return u
                if want_refresh:
                    refreshed += 1
                    self.cnt.d["n_Lrefresh"] += 1
                    self.cnt.d["n_Lrefresh_sub"] += 1                # a one-step (start ramp / sub-step) refresh
                    setup(u)
                    Lpt = u
                    want_refresh = False
                nd_prev = nD
                du_prev = du
                D_prev, prev_net = D, net_on
                g = self._G_at(G, u, nD, nu) if self._subnet_live else G(u)
            raise _OneStepFail("start corrections did not converge in %d iterations" % PASS_CAP)
        except Exception as ex:
            if self.start_log is not None and not self._subnet_live:       # record only
                self.start_log.append(dict(h=float(h), t0=float(t0), depth=int(self._pdepth), npass=slog["npass"],
                                           rates=list(slog["rates"]), ok=False, reason=str(ex)[:120]))
            if drec is not None:
                drec.sub_end(False, str(ex)[:80], None)
            if self.sub_log is not None:
                self.sub_log.append(dict({k: v for k, v in slog.items() if k not in PLOG_ONLY}, ok=False,
                                         n_refresh=int(refreshed), reason=str(ex)[:80]))
            if plog:
                self._piece_rec(slog, False, refreshed, str(ex)[:120], t0, h, None, _pl0, _pt0)
            if self._subnet_live and self._pdepth == 0 and o["skip_after_fallback"] == "on":
                # a failed top-level piece: the strongest 'do not retry' signal -> q at least 1 in q_hat
                self._fb_q1.append((float(h), max([1.0] + [float(x) for x in slog["rates"] if math.isfinite(x)])))
            raise

    def _piece_initial_iterate(self, u0, t0, h, uP0):
        """HOOK (spec v2 1b: a separate design lane decides the starting point): the initial iterate of one one-step-
        member solve (start ramp and fallback pieces).  Today, unchanged: the 'auto' guess uP0() (Taylor-2, else the
        rational guess), u0 itself when that guess is inadmissible."""
        uP = uP0()
        branch = getattr(self, "_auto_branch", None)
        if not self.p.admissible(uP):
            uP = u0
            branch = "u0 (auto guess inadmissible)"
        info = {"auto_branch": branch, "start": "auto"}
        cand, kind = self._piece_start_candidate(u0, t0, h)
        if cand is not None:
            if self._piece_guard(cand, u0):
                info.update(start="auto (guard fallback of %s)" % kind, guard_fallback=True)
            else:
                uP = cand
                info.update(start=kind, guard_fallback=False)
        self._piece_start_info = info                    # record only (piece_log)
        return uP

    def _piece_start_candidate(self, u0, t0, h):
        """piece_start (S1 / S2): the candidate start of a top-level half of the 'halves' fallback, or (None, None)"""
        fb, choice = self._fb, self.o["piece_start"]
        if choice == "auto" or fb is None or not self._subnet_live or self._pdepth != 0 or \
                self.o["fallback_schedule"] != "halves":
            return None, None
        dt, tn = fb["dt"], fb["t_n"]
        s0, s1 = (float(t0) - tn) / dt, (float(t0) + float(h) - tn) / dt
        n = _size(u0)
        if choice == "uq_half" and abs(s0) < 1e-9:
            self._V("axpy", n, 5)
            return hermite_eval((-2.0, -1.0, 0.0), (fb["uq"], fb["um"], fb["un"]), (fb["fq"], fb["fm"], fb["fn"]), s1,
                                dt), "uq_half"
        if choice == "hermite3" and abs(s0 - 0.5) < 1e-9:
            self._V("axpy", n, 5)
            return hermite_eval((-1.0, 0.0, 0.5), (fb["um"], fb["un"], u0), (fb["fm"], fb["fn"], self._last_f0), s1,
                                dt), "hermite3"
        return None, None

    def _piece_guard(self, v, u0):
        """True = reject the candidate start (the predictor guard: inadmissible, or |v - u0| > 3 |u_n - u_(n-1)| +
        0.5 |u_n| with u_n, u_(n-1) the macro step's)"""
        p, fb = self.p, self._fb
        if not bool(p.xp.all(p.xp.isfinite(v))) or not p.admissible(v):
            return True
        self._V("axpy", _size(v), 2)
        lim = 3.0 * p.norm(fb["un"] - fb["um"]) + 0.5 * p.norm(fb["un"])
        return p.norm(v - u0) > lim

    def _piece_net_history(self, u0, t0, h):
        """HOOK (spec v2 1b: a separate design lane decides a first-pass history input): the history the sub-step net
        sees before pass 0 of a piece -- (d_(-1), D_(-1), |D_(-1)|, net used on the previous pass, net allowed at pass
        0).  Today, unchanged: (None, None, 0.0, False, False): no history and the net never acts on pass 0.  An
        override returning allow_pass0 True lets _subnet_pass run on pass 0 with these history values (its g7 gate
        decides, as on every other pass)."""
        return None, None, 0.0, False, False

    @staticmethod
    def _piece_rule(reason):
        """the named rule (PIECE_RULE_WORDS key) that rejected a piece, from its failure message (record only)"""
        r = str(reason or "")
        if "rate_gt1" in r:
            return "rate_gt1"
        if "do not contract" in r:
            return "rate"
        if "did not converge" in r:
            return "cap"
        if "diverged" in r:
            return "nonfinite_iterate"
        if "inadmissible" in r:
            return "inadmissible"
        return "exception"

    def _piece_rec(self, slog, ok, refreshed, reason, t0, h, u, l0, tw0):
        """piece_log (record only, ARK3 comparator spec v2 1b): one fallback piece solve -- size, start time, halving
        depth, passes, per-pass rates, net calls and the passes they ran on, refreshes, ok / why it failed, its own
        ledger counts ('comp|key', the solve only: the halving retry of a failed piece is its own pieces) and its
        device-synchronised wall (the end state blocked on; perf_counter); the end state of a converged piece"""
        if u is not None:
            LG.block(u)
        self.piece_log.append(dict(h=float(h), t0=float(t0), depth=int(self._pdepth), npass=int(slog["npass"]),
                                   rates=list(slog["rates"]), n_net=int(slog["n_net"]),
                                   net_passes=list(slog.get("net_passes") or []), n_nonfinite=int(slog["n_nonfinite"]),
                                   gate=list(slog.get("gate") or []),
                                   start=dict(getattr(self, "_piece_start_info", None) or {}),
                                   u_start=getattr(self, "_piece_u0", None),
                                   d=list(slog.get("d") or []), D=list(slog.get("D") or []),
                                   c_over_d=list(slog.get("c_over_d") or []), stop_value=slog.get("stop_value"),
                                   iterates=slog.get("iterates"), parent_uP=(self._fb or {}).get("uP"),
                                   n_refresh=int(refreshed), ok=bool(ok), reason=reason,
                                   **({k: slog.get(k) for k in ("stop_rule", "stop_kind", "e_piece", "e_ref", "dt_ref",
                                                                "e_ref_src", "four_levels", "est_prev", "est_prev_h")} if "stop_rule" in slog else {}),
                                   rule=None if ok else self._piece_rule(reason), nu=getattr(self, "_piece_nu", None),
                                   rule_set=self.o["piece_reject"], schedule=self.o["fallback_schedule"],
                                   map="one-step member (Pade (2,3), one_step_1d numerators)",
                                   ledger=_ckeys(self.led.diff(l0)), wall_s=time.perf_counter() - tw0, u_end=u))

    def _subnet_pass(self, du, nd, rate, d_prev, D_prev, nD_prev, prev_net, u, u0, h, slog):
        """substep_net 'on', one sub-step pass k > 0 (fallback study 1A): the g7 gate secant (as _passes_g7: after a pass
        without the net |d_k| / |D_(k-1)|, after a net pass |d_k - d_(k-1) + D_(k-1)| / |D_(k-1)|); the net only when
        min(1, q_Phi) > pass_gate, fed q_in = g7_q_in (the trained q); D_k = d_k + c_k and the rate |D_k| / |D_(k-1)|
        (tested by the caller, as g7 tests the applied update).  A non-finite |D_k| -> c_k = 0 for this pass (plain
        Picard, counted n_nonfinite; never a sub-step failure, so the fallback path is unchanged).
        Returns (D, |D|, rate, net applied)."""
        p = self.p
        n = _size(du)
        if prev_net:
            qphi_u = float(p.norm(du - d_prev + D_prev)) / max(float(nD_prev), 1e-300)
            self._V("axpy", n, 2)
        else:
            qphi_u = float(rate)
        self._last_gate_q = qphi_u                       # record only (piece_log: the gate secant per pass)
        if _is_v21_net(self.pass_net) and getattr(self, "_v21_crossL", False):
            self._v21_off = getattr(self, "_v21_off", 0) + 1          # NN2 v2.1: no clean q -> plain pass
            return du, nd, rate, False
        if not (math.isfinite(float(nd)) and math.isfinite(qphi_u) and min(1.0, qphi_u) > float(self.o["pass_gate"])):
            self.subnet["n_gate_off"] += 1
            return du, nd, rate, False
        c = self._net_corr(du, d_prev, u, u0, h, g7_q_in(1, 1.0, qphi_u, prev_net))
        D = du + c
        self._V("axpy", n)
        nD = p.norm(D)
        if self.piece_log is not None:                   # record only: |c_k| / |d_k| (uncounted norm)
            self._last_c_ratio = float(p.norm(c)) / max(float(nd), 1e-300)
        if not math.isfinite(float(nD)):
            self.subnet["n_nonfinite"] += 1
            slog["n_nonfinite"] += 1
            return du, nd, rate, False
        self.subnet["n_pass"] += 1
        slog["n_net"] += 1
        return D, nD, (nD / nD_prev if nD_prev > 0 else 1.0), True

    def _onestep_ops(self, u0, t0, h):
        """the one-step member's operators at (u0, t0, h) (1-D RHEM2._one_step_solve, factored out unchanged):
        setup(Lu) forms L at Lu and the history part r; G(u) = u - Phi_L(u); uP() = the 'auto' guess"""
        p = self.p
        O = ONE1D
        P1, EW1_, EW0_, EWd0, EWd1 = O["P"], O["EW1"], O["EW0"], O["EWd0"], O["EWd1"]
        t1 = t0 + h
        f0 = self.f(u0, t0)
        Ndf0 = self.jvp(u0, f0, t0) + self.ft(u0, t0)
        box = {}

        def setup(Lu):
            self.setL(Lu)
            box["r"] = self._hornerX(h, self._comb([(P1, u0, 1.0), (EW0_, f0, h), ([0.0] + list(EW0_), u0, -1.0),
                                                    (EWd0, Ndf0, h * h), ([0.0] + list(EWd0), f0, -h)]))

        def G(u):
            fu = self.f(u, t1)
            Jfu = self.jvp(u, fu, t1) + self.ft(u, t1)
            return u - self.einv(box["r"] + self._hornerX(h, self._comb(
                [(EW1_, fu, h), ([0.0] + list(EW1_), u, -1.0), (EWd1, Jfu, h * h), ([0.0] + list(EWd1), fu, -h)])), h)

        self._last_f0 = f0                               # record only: f(u0) of this piece (the hermite3 start reuses it)
        self._last_Ndf0 = Ndf0                           # stop_unified: J.f at u0 (the piece-level estimate reuses it)

        def uP(which=None):
            """the 'auto' guess; which = 'taylor2' | 'rational' forces a branch (diagnostics only)"""
            if which == "taylor2" or (which is None and p.norm(0.5 * h * h * Ndf0) <= 0.2 * p.norm(h * f0) +
                                      1e-12 * (1.0 + p.norm(u0))):
                self._auto_branch = "taylor2"
                return u0 + h * f0 + 0.5 * h * h * Ndf0
            self._auto_branch = "rational"
            return self.einv(box["r"] + self._hornerX(h, self._comb(
                [(EW1_, f0, h), ([0.0] + list(EW1_), u0, -1.0), (EWd1, Ndf0, h * h), ([0.0] + list(EWd1), f0, -h)])), h)
        return setup, G, uP

    def onestep_full_ops(self, u0, t0, h, eps_rel=1e-5):
        """data lane only: the one-step equation G1(u) = u - Phi_{L(u)}(u) (L re-formed at u) and its full Jacobian
        applied by CENTRAL differences of G1 (L re-formed at both points; relative step eps_rel; error O(eps^2) +
        round-off, ~1e-10 relative): returns (G1, J(u, v)).  The three-step equation has the exact one (pass_map_full)."""
        p = self.p
        setup, G, _ = self._onestep_ops(u0, t0, h)

        def G1(u):
            setup(u)
            return G(u)

        def J(u, v):
            nv = float(p.norm(v))
            if nv == 0.0:
                return 0.0 * v
            e = eps_rel * (1.0 + float(p.norm(u))) / nv
            return (G1(u + e * v) - G1(u - e * v)) * (0.5 / e)
        return G1, J

    def onestep_full_nk(self, u0, t0, h, u_start, tol=1e-12, maxit=12, rtol=1e-8):
        """data lane only: the root u* of the one-step equation G1 (onestep_full_ops) by Newton-Krylov from u_start to
        |G1(u)| <= tol (1 + |u|); returns (u*, info) as fixed_point_full_nk"""
        p = self.p
        G1, J = self.onestep_full_ops(u0, t0, h)
        u = u_start
        info = {"converged": False, "its": 0, "gmres": [], "jacobian": "central differences"}
        for it in range(int(maxit) + 1):
            g = G1(u)
            nd, nu = float(p.norm(g)), 1.0 + float(p.norm(u))
            info["res"] = nd / nu
            if not math.isfinite(nd):
                info["reason"] = "nonfinite residual"
                break
            if nd <= tol * nu:
                info["converged"] = True
                break
            if it == int(maxit):
                info["reason"] = "maxit"
                break
            uu = u
            x, gi = self.gmres(lambda v: J(uu, v), -1.0 * g, rtol)
            info["gmres"].append([int(gi.get("its", 0)), float(gi.get("rel", float("nan")))])
            if x is None or gi.get("status") in ("nonfinite", "nonfinite_rhs"):
                info["reason"] = "gmres %s" % gi.get("status")
                break
            u = u + x
            info["its"] = it + 1
        return u, info

    def onestep_newton_increment(self, u0, t0, h, u, rtol=1e-12):
        """data lane only: x_N = (I - Phi1'(u))^-1 d, d = Phi1(u) - u = -G1(u), with the full one-step Jacobian
        (onestep_full_ops; I - Phi1' = G1'); returns (x_N, d, gmres info)"""
        G1, J = self.onestep_full_ops(u0, t0, h)
        d = -1.0 * G1(u)
        x, gi = self.gmres(lambda v: J(u, v), d, rtol)
        return x, d, gi

    def start_ramp1d(self, u0, t0, dt):
        """the 1-D practical start of the three-level member (RHEM2._ramp_history(t0, u0, dt, 3), defaults K = 4,
        start_skip 1, start_ramp 'fixed', start_half 'onestep', start_halves True): one-step-member sub-steps dt/16, dt/16,
        dt/8, dt/4, dt/2 to t0 + dt, then two macro steps of two half-steps each; the levels t0 + dt, t0 + 2 dt, t0 + 3 dt.
        Returns (S at t0 + 3 dt, records)."""
        if self.o["start_exact"] == "on":                   # the exact-history start (order-demonstration arm only)
            if self.exact_start_fn is None:
                raise TypeError("start_exact 'on' needs RHEM3.exact_start_fn (set by the driver)")   # a code error
            u1, u2 = self.exact_start_fn(t0, dt)
            return self.exact_history(u0, u1, u2, t0, dt)
        s0, t0w = self.cnt.snap(), time.perf_counter()
        self._den = "Q23"
        hs = [dt / 16, dt / 16, dt / 8, dt / 4, dt / 2]
        u, t = u0, t0
        self._sub_kind = "ramp"                              # record only: the data recorder's sub-step flag
        with self.led.component("start", sticky=True):
            for hh in hs:
                u = self._onestep_1d(u, t, hh)
                t += hh
                self.cnt.d["n_rampsteps"] += 1
            levels = [(t0, u0), (t0 + dt, u)]
            for k in range(2):
                tk = t0 + (k + 1) * dt
                uk = levels[-1][1]
                uh = self._onestep_1d(uk, tk, 0.5 * dt)
                uk2 = self._onestep_1d(uh, tk + 0.5 * dt, 0.5 * dt)
                self.cnt.d["n_rampsteps"] += 2
                levels.append((tk + dt, uk2))
            (tq, uq), (tm, um), (tn, un) = levels[-3:]
            fq, fm, fn = self.f(uq, tq), self.f(um, tm), self.f(un, tn)
            Jfn = self.jvp(un, fn, tn) + self.ft(un, tn)
        rec = {"start": "ramp1d", "start_rule": "ramp1d", "kind": "start_ramp1d", "status": "accepted", "t": tn,
               "levels_t": [tq, tm, tn], "wall_s": time.perf_counter() - t0w}
        rec.update(self.cnt.diff(s0))
        S = {"u": un, "um": um, "uq": uq, "f": fn, "fm": fm, "fq": fq, "Jf": Jfn, "t": tn, "e_prev": None,
             "crate": 1.0, "crate_p": 1.0}
        return S, [rec]

    def _fail3(self, msg, info):
        return self._fail(msg, info)

    def _step_body(self, S, h, tight):
        p, xp, o = self.p, self.p.xp, self.o
        un, um, uq, fn, fm, fq, Jfn, tn = S["u"], S["um"], S["uq"], S["f"], S["fm"], S["fq"], S["Jf"], S["t"]
        tn1 = tn + h
        n = _size(un)
        theta = self.theta
        e_prev = S.get("e_prev")
        crate_p, crate = S.get("crate_p", 1.0), S.get("crate", 1.0)
        first = e_prev is None
        if first and o["first"] == "tight":
            tight = True
        E, P, EW1, EW0, EWm1, EWm2, EWd, EWOM = (HEM3[k] for k in ("E", "P", "EW1", "EW0", "EWm1", "EWm2", "EWd", "EWom"))
        st = self._last_st = {"e_prev": e_prev, "crate_p": crate_p, "crate": crate, "q_meas": self._q_meas, "pass_buf": [],
              "dup_prev": None, "du_prev": None, "net_corr": 0.0, "tight_res": float("nan"), "stop": {}}
        e_prev_step = e_prev
        crate_start = crate_p
        Lpts = {}

        def setup(Lu):
            """L at the point Lu; r in the f-form (1-D setup(L) with fform=True)"""
            self.setL(Lu)
            d = {"L": self.L, "Lpt": Lu}
            r = self._hornerX(h, self._comb([(P, un, 1.0), (EW0, fn, h), ([0.0] + list(EW0), un, -1.0),
                                             (EWm1, fm, h), ([0.0] + list(EWm1), um, -1.0),
                                             (EWm2, fq, h), ([0.0] + list(EWm2), uq, -1.0)]))
            d["r"] = r
            return d

        def use(d):
            self.L = d["L"]
            self.Lpoint = d["Lpt"]
            return d

        def Nvec(d):
            if "Nn" not in d:
                use(d)
                d["Nn"] = fn - self.Lap(un)
                d["Nm"] = fm - self.Lap(um)
                d["Nq"] = fq - self.Lap(uq)
                d["Ndn"] = Jfn - self.Lap(fn)
                self._V("axpy", n, 4)
            return d

        Sd = [None]
        S0 = [None]

        def setup0():
            if S0[0] is None:
                S0[0] = setup(un)
            return use(S0[0])

        Fbox = [None]

        def G(u):
            with self.led.component("pass"):
                d = use(Sd[0])
                self.cnt.d["n_resid"] += 1
                fu = self.f(u, tn1)
                Fbox[0] = fu
                Jfu = self.jvp(u, fu, tn1) + self.ft(u, tn1)
                self._V("axpy", n, 3)
                return u - self.einv(d["r"] + self._hornerX(h, self._comb(
                    [(EW1, fu, h), ([0.0] + list(EW1), u, -1.0), (EWd, Jfu, h * h), ([0.0] + list(EWd), fu, -h)])), h)

        G.Fbox = Fbox

        def rational_pred():
            with self.led.component("pred"):
                d = Nvec(setup0())
                Sd[0] = d
                NP = self._comb([([PRED3_N[0]], d["Nq"], 1.0), ([PRED3_N[1]], d["Nm"], 1.0),
                                 ([PRED3_N[2]], d["Nn"], 1.0), ([PRED3_N[3]], d["Ndn"], h)])[0]
                hNdP = self._comb([([PRED3_ND[0]], d["Nq"], 1.0), ([PRED3_ND[1]], d["Nm"], 1.0),
                                   ([PRED3_ND[2]], d["Nn"], 1.0), ([PRED3_ND[3]], d["Ndn"], h)])[0]
                self._V("axpy", n)
                use(d)
                return self.einv(d["r"] + self._hornerX(h, self._comb([(EW1, NP, h), (EWd, hNdP, h)])), h)

        # ---------------- predictor ----------------
        pmode = o["pred"]
        if first and not (S.get("after_fallback") and o["pred_after_fallback"] == "free"):
            pmode = "rational"
        free_pred = pmode in ("quintic", "ml3")
        uR_g7 = None
        with self.led.component("pred"):
            self._V("axpy", n, 5)
            self._V("scale", n)
            uQ = self._kern["quintic"](uq, fq, um, fm, un, fn, h, QUINTIC)
            if pmode == "nn1":
                # learned starting iterate (NN1, 26 Oct): u^0 = u_R + s * g(channels); u_R = the rational predictor (one
                # action, counted as in the base arm); a guard failure falls back to u_R (no further action)
                uR_g7 = rational_pred()
                with self.led.component("pred"):
                    uP = self._nn1_start(uR_g7, uQ, uq, um, un, fq, fm, fn, h, st)
                free_pred = True
            elif pmode == "quintic":
                uP = uQ
            elif pmode == "ml3":
                pred_channels3 = _features3d().pred_channels3        # local name = the builder's: ledger key feat[pred_channels3]
                net = self.pred_net
                kap, spd = self.kappa(un), self.speed(un)
                x, c, sQ = self._feat(lambda: pred_channels3(uq, um, un, fq, fm, fn, h, kap, spd,
                                                                self.fields.dx, consts=net.meta.get("consts"), xp=xp),
                                       key="feat[pred_channels3]")
                y = self._nn(net, x, c)
                self.cnt.d["n_MAC"] += int(net.meta["macs_per_point"]) * _cells(x)
                uP = uQ + _bcast(xp, sQ, y) * y
                self._V("axpy", n)
            else:
                uP = None
        if uP is None:
            uP = rational_pred()
        guard_log = {}

        def guard(v):
            if not p.admissible(v):
                return True
            self._V("axpy", n, 2)
            lim = 3.0 * p.norm(un - um) + 0.5 * p.norm(un)
            dist = p.norm(v - un)
            guard_log.update(lim=lim, dist=dist)
            return dist > lim

        decision = pmode
        if pmode == "nn1" and guard(uP):
            uP = uR_g7
            self.cnt.d["n_predfb"] += 1
            free_pred = False
            decision = "rational (guard fallback of the learned start)"
        if guard(uP) and free_pred and o["pred_fallback"]:
            uP = rational_pred()
            self.cnt.d["n_predfb"] += 1
            free_pred = False
            decision = "rational (fallback)"
        if guard(uP):
            ul = 2.0 * un - um
            self._V("axpy", n)
            if p.admissible(ul):
                uP, decision = ul, "linear"
            else:
                uP, decision = un, "u_n"
            self.cnt.d["n_predguard"] += 1
        if tight and o["tight_guess"] == "u_n":
            uP, decision = un, "u_n (tight_guess)"
        st["pred_decision"] = decision                   # record only: the predictor branch that fired
        uP0 = uP
        st["uP"] = uP0                                   # record only (the halves fallback diagnostics / starts)

        # ---------------- tight first step (3-D production) ----------------
        if tight and o["newton"] == "off":
            # the first three-step step after a start, tight WITHOUT Newton: Picard passes, L at the iterate every pass,
            # to |d| <= 1e-9 (1 + |u^P|) (theta = 0 removes the estimate test; e_prev is a placeholder never used)
            Sd[0] = setup(uP)
            stt = dict(st, e_prev=1.0, stop={})
            keep = (o["L_at"], o["newton_tol"])
            o["L_at"], o["newton_tol"] = "iterate", TIGHT
            try:
                u = self._passes(uP, False, stt, Sd, setup, use, G, un, h, tn, tn1, 0.0, what="first three-step step")
            finally:
                o["L_at"], o["newton_tol"] = keep
            crate_p = stt["crate_p"]
            st["pass_buf"], st["tight_res"] = stt["pass_buf"], stt["tight_res"]
            ninfo = {"corr": stt.get("hist", []), "stop": "tight_picard"}
            npass_step = stt.get("npass_step", 0)
            stop_kind = "tight_picard"
        elif tight:
            d = setup(uP)
            Sd[0] = d
            with self.led.component("newton"):
                u1, ninfo = self.newton(uP, tn1, h, d["r"], EW1, EWd, True, None, crate)
            use(d)
            for c_ in ninfo["corr"]:
                c_.setdefault("mode", "tight_newton")
            self.cnt.d["n_corr_newton"] += len(ninfo["corr"])
            cs = ninfo["corr"]
            crate = (cs[1]["du"] / cs[0]["du"]) if len(cs) >= 2 and cs[0]["du"] and cs[1]["du"] is not None else 1.0
            u = u1
            npass_step = 0
            stop_kind = ninfo.get("stop")
        else:
            # ---------------- first step (1-D semantics): estimate at the predictor ----------------
            first_est = False
            if first and (self._unified or self._v3):    # the unified stop / v3: no estimate at the predictor
                first_est = True                         # (the 1-D first-step rejection semantics are unchanged)
            elif first:
                d = Nvec(Sd[0] if Sd[0] is not None else setup0())
                Sd[0] = d
                with self._tag("est_first"), self.led.component("est"):
                    use(d)
                    fP = self.f(uP, tn1)
                    NP_ = fP - self.Lap(uP)
                    NdP_ = self.jvp(uP, fP, tn1) + self.ft(uP, tn1) - self.Lap(fP)
                    aP = (ALPHA3[0] * d["Nq"] + ALPHA3[1] * d["Nm"] + ALPHA3[2] * d["Nn"] + ALPHA3[3] * h * d["Ndn"]
                          + ALPHA3[4] * NP_ + ALPHA3[5] * h * NdP_)
                    self._V("axpy", n, 8)
                    self._V("scale", n, 2)
                    st["e_prev"] = float(p.norm(h * self.einv(self._hornerX(h, self._comb([(EWOM, aP, 1.0)])), h)))
                self.cnt.d["n_firstest"] += 1
                first_est = True
            e_prev_step = st["e_prev"]
            fb = free_pred and o["pred_fallback"]
            if o["rules"] == "g7":
                u = self._solve_g7(uP, (uR_g7 if (pmode == "nn1" and free_pred) else None), uQ, st, Sd, setup, use, G,
                                   un, um, fn, fm, h, tn, tn1, theta, first_est=first_est)
                if st.get("start_used") is not None:
                    uP0 = st["start_used"]
                    decision = st.get("start_kind", decision)
            else:
              try:
                try:
                    u = self._solve_from(uP, fb or first_est, st, Sd, setup, setup0, use, G, un, h, tn, tn1, theta)
                except _PredFallback:
                    if free_pred and fb:
                        self.cnt.d["n_predfb"] += 1
                        uP = rational_pred()
                        uP0 = uP
                        decision = "rational (rate fallback)"
                    if first_est:
                        raise _NoContract("first step: corrections did not contract")
                    u = self._solve_from(uP, False, st, Sd, setup, setup0, use, G, un, h, tn, tn1, theta)
              except (_NoContract, _PredFallback) as ex:
                raise self._fail3(str(ex) or "corrections do not contract", {"k": None, "mode": "picard"})
            npass_step = st.get("npass_step", 0)
            stop_kind = st["stop"].get("kind")
            crate_p, crate = st["crate_p"], st["crate"]
            ninfo = {"corr": st.get("hist", []), "stop": stop_kind}
        xpall = xp.all
        if not bool(xpall(xp.isfinite(u))):
            raise self._fail3("nonfinite accepted state", {"k": None, "mode": "accept"})
        if not p.admissible(u):
            raise self._fail3("inadmissible accepted state", {"k": None, "mode": "accept"})
        self._att = None

        # ---------------- embedded estimate at the accepted state ----------------
        d = use(Sd[0])
        with self.led.component("est"):
            fu = self.f(u, tn1)
            Jfu = self.jvp(u, fu, tn1) + self.ft(u, tn1)
            self._nest += 1
            a_f, a_u = self._kern["alpha_parts"](fq, fm, fn, Jfn, fu, Jfu, uq, um, un, u, h, ALPHA3)
            alpha = a_f - self.Lap(a_u)
            self._V("axpy", n, 12)
            self._V("scale", n, 2)
            e_bound = float(EWOM[0] * h * p.norm(alpha))
            e_feat = None
            if o["est"] == "ml":
                est_features = _features3d().est_features            # local name = the builder's: ledger key feat[est_features]
                net = self.est_net
                kap = self.kappa(un)
                feats, eb, es = self._feat(lambda: est_features(alpha, h, kap, self.fields.dx, self.fields.w,
                                                                   ewom=EWOM[0], xp=xp),
                                                key="feat[est_features]")
                self.cnt.d["n_MAC"] += int(net.meta["macs"])
                import numpy as np
                z = (np.asarray(feats, dtype=float) - np.asarray(net.meta["mu"])) / np.asarray(net.meta["sd"])
                e_est = float(eb * 10 ** min(0.0, float(self._nn(net, z))))
                e_feat = [float(v) for v in np.asarray(feats)]
                if (self._nest % int(o["est_check"])) == 0:
                    ev = h * self.einv(self._hornerX(h, self._comb([(EWOM, alpha, 1.0)])), h)
                    self.e_check.append((tn1, float(p.norm(ev)), e_est))
                    self.cnt.d["n_est_check"] += 1
            elif o["est_mode"] == "bound":             # beat_ark3_night: the action-free estimate as e_prev
                e_est = e_bound
                self.cnt.d["n_est_bound"] += 1
            else:
                e_vec = h * self.einv(self._hornerX(h, self._comb([(EWOM, alpha, 1.0)])), h)
                self._V("scale", n)
                e_est = float(p.norm(e_vec))
            self.e_log.append((tn1, e_est))

        rec = {"t": tn1, "dt": h, "status": "accepted", "kind": "three_step", "t_from": tn, "tight": bool(tight),
               "first": bool(first), "predictor": decision, "guard_detail": guard_log, "e_est": e_est,
               "e_bound": e_bound, "e_prev_used": e_prev_step, "e_features": e_feat, "npass": npass_step,
               "stop": stop_kind, "n_corr_step": len(ninfo["corr"]), "modes": [c.get("mode") for c in ninfo["corr"]],
               "rho": [c.get("rho") for c in ninfo["corr"]], "rates": [c.get("rate") for c in ninfo["corr"]],
               "krylov_per_corr": [c.get("gmres_its") for c in ninfo["corr"]], "crate_p": crate_p, "crate_n": crate,
               "refreshed": st.get("refreshed", 0), "L_at": o["L_at"], "fallback": o["fallback"]}
        rec.update({k: st["stop"].get(k, float("nan")) for k in ("rate0", "nd1", "rate_stop", "stop_fac")})
        eru_ = {"e_ref_used": st.get("e_ref_used"), "e_ref_src": st.get("e_ref_src")} if self._unified else {}   # stop_unified
        rec.update(eru_)
        cl = ninfo["corr"]
        rec["pass_bounds"] = [float(c.get("bound", float("nan"))) for c in cl]
        rec["pass_thr"] = float(cl[-1]["thr"]) if cl and "thr" in cl[-1] else float("nan")
        bl = rec["pass_bounds"][-1] if rec["pass_bounds"] else float("nan")
        rec["stop_margin"] = (rec["pass_thr"] / bl) if (stop_kind == "theta" and bl > 0) else float("nan")
        rec["Lrefresh_at"] = list(st.get("Lref_at", []))
        if o["step_diag"]:
            rec["pred_err"] = float(p.norm(u - uP0))
        rec["stop_bound"] = STOP_BOUND_CODE[o["stop_bound"]]
        rec["theta"] = theta
        if o["rules"] == "g7":
            rec["g7"] = {"attempts": st.get("attempts"), "retry": st.get("retry"), "start_kind": decision,
                         "q_meas_end": self._q_meas}
        if self.record is not None:
            self.record.append(dict(h=h, t=tn, un=un, um=um, uq=uq, fn=fn, fm=fm, fq=fq, uP=uP0, u1=u, alpha=alpha,
                                    e_sharp=e_est, e_bound=e_bound, kappa=self.kappa(un), upp=Jfn,
                                    dx=getattr(self.fields, "dx", None), ncorr=0, rate0=rec["rate0"], npass=npass_step,
                                    nd1=rec["nd1"], e_prev_used=e_prev_step if e_prev_step is not None else float("nan"),
                                    theta=theta, stop_bound=rec["stop_bound"], rate_stop=rec["rate_stop"],
                                    stop_fac=rec["stop_fac"], Jf1=Jfu, tight=bool(tight), **eru_))
        if self.record_passes is not None:
            ep = float(e_prev_step) if e_prev_step is not None else float("nan")
            # vel = the speed at the ITERATE u^(k) (the quantity the pass net is fed at run time); record-only, uncounted
            for q in st["pass_buf"]:
                q.pop("t_pass0", None)
                self.record_passes.append(dict(q, h=h, t_step=float(tn), ustar=u, un=un, dx=getattr(self.fields, "dx", None),
                                               npass=len(st["pass_buf"]), ustar_res=float(st["tight_res"]), e_prev=ep,
                                               vel=(q["vel"] if q.get("vel") is not None else
                                                    (self.fields.speed(q["u"]) if self.fields is not None else None)),
                                               crate_start=float(crate_start), **eru_))
        S2 = {"u": u, "um": un, "uq": um, "f": fu, "fm": fn, "fq": fm, "Jf": Jfu, "t": tn1, "e_prev": e_est,
              "crate": crate, "crate_p": crate_p}
        if o["rules"] == "g7" and o["inloop_record"] is not None:     # data lane only (the in-loop records)
            o["inloop_record"]({"scheme": self, "S": S, "h": h, "u": u, "uP": uP0, "vecs": st.get("vecs") or [],
                                "e_prev": e_prev_step, "rec": rec, **eru_})
        return S2, rec

    # ------------------------------------------------------------------------------------------- rules 'g7' (26 Oct)
    def _nn1_start(self, uR, uQ, uq, um, un, fq, fm, fn, h, st):
        """NN1, the learned starting iterate: u^0 = u_R + s * g, s and the channels from ml3d/nn12.nn1_channels (the one
        builder the data writer, the trainer and the scheme share)"""
        N12 = _nn12()
        net, xp = self.pred_net, self.p.xp
        kap, spd = self.kappa(un), self.speed(un)
        x, c, sc = self._feat(lambda: N12.nn1_channels(uR, uQ, uq, um, un, fq, fm, fn, h, kap, spd, self.fields.dx,
                                                        self.fields.w, crate_p=float(st["crate_p"]),
                                                        consts=net.meta.get("consts"), xp=xp),
                              key="feat[nn1_channels]")
        y = self._nn(net, x, c)
        self.cnt.d["n_MAC"] += int(net.meta["macs_per_point"]) * _cells(x)
        self._V("axpy", _size(un))
        return uR + _bcast(xp, sc, y) * y

    def _net_corr(self, d, d_prev, u, un, h, q_in):
        """the pass correction AS APPLIED: c_k = _nn2_corr(...), then (net_zero_mean 'on') each field's cell mean removed,
        c_k - mean_f(c_k), charged one 'norm' (the per-field reductions) + one 'axpy' (the subtraction) of the state
        length.  'off': _nn2_corr's c_k unchanged and uncharged (929b91d5 bit for bit)."""
        c = self._nn2_corr(d, d_prev, u, un, h, q_in)
        if not self._net_zm:
            return c
        xp = self.p.xp
        nf = int(c.shape[0]) if getattr(c, "ndim", 1) >= 2 else 1
        m = xp.mean(xp.real(c).reshape((nf, -1)), axis=1)       # per-field cell means (uniform grid), on the device
        if getattr(c, "ndim", 1) >= 2:
            c = c - m.reshape((nf,) + (1,) * (c.ndim - 1))
        else:
            c = c - m[0]
        n = _size(c)
        self._V("norm", n)
        self._V("axpy", n)
        return c

    def _nn2_corr(self, d, d_prev, u, un, h, q_in):
        """NN2, the pass correction c_k = s * net(channels) (ml3d/nn12.nn2_channels; s = max(q, 1e-3) max|d_k| per field)"""
        net, xp = self.pass_net, self.p.xp
        kap = self.kappa(u)
        if _is_g7_net(net) and net.meta.get("target_norm") is not None:
            # NN2 training v2 (spec NN2_RETRAIN_V2p1 item 1; additive: a manifest WITHOUT 'target_norm' never enters):
            # the q-free target scale s = sigma * max|d_k| per field (sigma fitted on the training records, in the
            # manifest); q_in still feeds the log10 q channel.  c_k = s * net(x), the trainer's inverse exactly.
            g7f = _g7features()
            x, sc = self._feat(lambda: g7f.pass_channels(d, d_prev, u, un, kap, self.fields.g, h, self.fields.dx,
                                                         consts=net.meta.get("consts"), rate=q_in, xp=xp,
                                                         target_norm=net.meta["target_norm"]),
                               key="feat[pass_channels_g7]")
            y = self._nn(net, x)
            self.cnt.d["n_MAC"] += int(net.meta["macs_per_point"]) * _cells(x)
            self._V("scale", _size(d))
            return _bcast(xp, sc, y) * y
        if _is_g7_net(net):                              # the g7-port net (ml3d/g7): its own 23-channel builder, no FiLM
            g7f = _g7features()
            x, sc = self._feat(lambda: g7f.pass_channels(d, d_prev, u, un, kap, self.fields.g, h, self.fields.dx,
                                                         consts=net.meta.get("consts"), rate=q_in, xp=xp),
                               key="feat[pass_channels_g7]")
            y = self._nn(net, x)
            self.cnt.d["n_MAC"] += int(net.meta["macs_per_point"]) * _cells(x)
            self._V("scale", _size(d))
            return _bcast(xp, sc, y) * y
        N12 = _nn12()
        x, c, sc = self._feat(lambda: N12.nn2_channels(d, d_prev, u, un, kap, self.fields.g, h, self.fields.dx, q_in,
                                                        consts=net.meta.get("consts"), xp=xp),
                              key="feat[nn2_channels]")
        y = self._nn(net, x, c)
        self.cnt.d["n_MAC"] += int(net.meta["macs_per_point"]) * _cells(x)
        self._V("scale", _size(d))
        return _bcast(xp, sc, y) * y

    def _solve_g7(self, uP, uR, uQ, st, Sd, setup, use, G, un, um, fn, fm, h, tn, tn1, theta, first_est=False):
        """the 1-D g7 attempt sequence: main attempt from u_P (a learned start: one rate fallback to u_R), then the rule-5
        retry from u_Q / u_H with the operators at that start; a rejected retry -> StepFail (-> the sub-step fallback)"""
        p = self.p
        n = _size(un)
        st["attempts"] = []
        st["start_used"] = None
        st["retry"] = None
        fb = uR is not None
        rej = (_Reject, ValueError, FloatingPointError)      # 1-D solve_from: RuntimeError / ValueError / LinAlgError
        if self._v3:
            # stop rule v3: ONE attempt from u_P (L at the predictor); a reject -> StepFail -> the halves fallback (no retry)
            try:
                Sd[0] = setup(uP)
                return self._passes_g7(uP, st, Sd, setup, G, un, h, tn1, theta, "main", False)
            except rej as ex:
                raise self._fail3("v3: the attempt was rejected (%s); no retry" % (getattr(ex, "kind", None)
                                                                                 or type(ex).__name__),
                                  {"k": getattr(ex, "k", None), "mode": "picard", "reject": getattr(ex, "kind", "v3")})
        if first_est:
            # the 1-D g7 first step: solve_from(u_P, fb or first_est) -> the rate fallback is ON; a _PredFallback, or any
            # reject (1-D solve_from turns it into _PredFallback when fb), -> 'first step: corrections did not contract'
            # -> the sub-step fallback of step(); a learned start counts its predictor fallback as 1-D (npredfb)
            try:
                Sd[0] = setup(uP)
                return self._passes_g7(uP, st, Sd, setup, G, un, h, tn1, theta, "main", True)
            except (_PredFallback,) + rej as ex:
                if fb:
                    self.cnt.d["n_predfb"] += 1
                self.cnt.d["n_first_step_reject"] += 1
                raise self._fail3("first step: corrections did not contract (%s)" % (getattr(ex, "kind", None)
                                                                                     or type(ex).__name__),
                                  {"k": getattr(ex, "k", None), "mode": "picard", "reject": "first_step"})
        go_R = False
        try:
            Sd[0] = setup(uP)
            return self._passes_g7(uP, st, Sd, setup, G, un, h, tn1, theta, "main", fb)
        except _PredFallback:
            go_R = True
        except rej:
            go_R = fb                                        # 1-D: a rejected free-predictor attempt -> u_R first
        if go_R:
            self.cnt.d["n_predfb"] += 1
            st["start_used"], st["start_kind"] = uR, "rational (fallback of the learned start)"
            try:
                Sd[0] = setup(uR)
                return self._passes_g7(uR, st, Sd, setup, G, un, h, tn1, theta, "rational_fallback", False)
            except rej:
                pass
        with self.led.component("pred"):
            uH = _features3d().hermite_u(un, um, fn, fm, h)
            self._V("axpy", n, 3)
            self._V("scale", n)
            sQ = float(p.norm(uQ - uH))
            thr = RETRY_QTOL * float(h) ** 3 * float(p.norm(un))
            self._V("axpy", n)
        which = "uQ" if sQ <= thr else "uH"
        start = uQ if which == "uQ" else uH
        self.cnt.d["n_retry"] += 1
        self.cnt.d["n_retry_" + which] += 1
        st["retry"] = {"start": which, "s_Q": sQ, "thr": thr, "ok": False}
        st["start_used"], st["start_kind"] = start, "retry from %s" % which
        try:
            Sd[0] = setup(start)
            u = self._passes_g7(start, st, Sd, setup, G, un, h, tn1, theta, "retry", False)
        except rej as ex:
            raise self._fail3("g7: the retry from %s was rejected too (%s)" % (which, ex),
                              {"k": getattr(ex, "k", None), "mode": "picard", "reject": getattr(ex, "kind", type(ex).__name__)})
        st["retry"]["ok"] = True
        self.cnt.d["n_retry_ok"] += 1
        return u

    def _g7_rate(self, rho, slow, k, st, fb, ent):
        """the rate test of one pass (1-D order): learned-start rate fallback, rule 6 (rate > 1 rejects), rule 2 (slow
        pass counted; the (max_slow + 1)-th rejects)"""
        pr = float(self.o["picard_rate"])
        if not math.isfinite(float(rho)):                # defect 1 (28 Oct): a NaN rate used to pass `not (rho > pr)`
            self.cnt.d["n_reject_nonfinite_rate"] += 1
            ent["reject"] = "rate_nonfinite"
            raise _Reject("rate_nonfinite", k, rho)
        if not (rho > pr):
            return slow
        if fb and rho > max(pr, 2.0 * float(st["crate_p"])):
            ent["reject"] = "rate_fallback_to_rational"
            raise _PredFallback()
        if rho > 1.0:
            self.cnt.d["n_reject_rate_gt1"] += 1
            ent["reject"] = "rate_gt1"
            raise _Reject("rate_gt1", k, rho)
        if slow >= int(self.o["max_slow"]):
            self.cnt.d["n_reject_slow"] += 1
            ent["reject"] = "slow_cap"
            raise _Reject("slow_cap", k, rho)
        self.cnt.d["n_slow"] += 1
        return slow + 1

    def _aa_corr(self, hist, d):
        """classical Anderson acceleration (type II; Walker & Ni 2011 form) of the Picard map, depth m = aa_depth, mixing
        beta = aa_mix, on the attempt's own iterates: with dF_i = d_(i+1) - d_i, dU_i = u_(i+1) - u_i over the last m
        differences, gamma = argmin |d_k - dF gamma| in the scheme inner product (prob.dot; normal equations, Tikhonov
        shift 1e-12 trace), the applied update D_k = beta d_k - (dU + beta dF) gamma; returns c_k = D_k - d_k, or None (a
        plain pass) with fewer than two points or a non-finite / singular system (counted n_aa_nonfinite).
        Ported from rhem3 at 203d8e32 (beat_ark3_night); only the counters moved to self.aacnt."""
        import numpy as np
        p, o = self.p, self.o
        m = min(int(o["aa_depth"]), len(hist) - 1)
        if m < 1:
            return None
        beta = float(o["aa_mix"])
        n = _size(d)
        H = hist[-(m + 1):]
        dF = [H[i + 1][1] - H[i][1] for i in range(m)]
        dU = [H[i + 1][0] - H[i][0] for i in range(m)]
        self._V("axpy", n, 2 * m)
        Gm = np.empty((m, m))
        r = np.empty(m)
        for i in range(m):
            r[i] = float(p.dot(dF[i], d))
            for j in range(i, m):
                Gm[i, j] = Gm[j, i] = float(p.dot(dF[i], dF[j]))
        gam = None
        if np.all(np.isfinite(Gm)) and np.all(np.isfinite(r)):
            try:
                gam = np.linalg.solve(Gm + 1e-12 * max(float(np.trace(Gm)), 1e-300) * np.eye(m), r)
            except np.linalg.LinAlgError:
                gam = None
        if gam is None or not np.all(np.isfinite(gam)):
            self.aacnt["n_aa_nonfinite"] += 1
            return None
        c = (beta - 1.0) * d
        self._V("scale", n)
        for i in range(m):
            c = c - float(gam[i]) * (dU[i] + beta * dF[i])
        self._V("axpy", n, 2 * m)
        self.aacnt["n_aa_pass"] += 1
        return c

    def _passes_aa(self, u0, st, Sd, setup, G, un, h, tn1, theta, attempt):
        """pass_accel 'anderson' (beat_ark3_night, R4 L2-1 + L2-3): the g7 attempt with Anderson-accelerated passes, the
        stop and the rate on the RESIDUAL.  Pass k: d_k = -G(u_k) (one E^-1 action); stop when F(q_d) |d_k| <= theta e_prev
        (q_d = min(0.98, |d_k| / |d_(k-1)|) inside F; pass 0: the carried rate) or |d_k| <= newton_tol (1 + |u^P|): accept
        u_k + d_k (the plain map's step from u_k); else u_(k+1) = u_k + D_k, D_k = d_k + c_k (Anderson; plain when c is
        None).  Rate (windowed): no rejection for k <= aa_depth; then reject when |d_k| > |d_(k-2)| or |d_k| > 3 |d_0|;
        a non-finite |d_k| / |D_k| / iterate rejects at once; 60 passes reject.  L re-formed at the iterate after every pass
        (L_refresh 'frozen' keeps it).  As in g7, the rate test runs before the stop test; the learned-start rate fallback
        (fb) does not apply (no net: no _PredFallback is raised; _solve_g7's reject paths are unchanged)."""
        p, xp, o = self.p, self.p.xp, self.o
        if self.data_recorder is not None:               # never on a data lane (records are the g7 loop's)
            raise TypeError("pass_accel 'anderson' with a data recorder attached")
        n = _size(u0)
        e_prev = st["e_prev"]
        if not (e_prev is not None and e_prev > 0.0):
            raise _Reject("e_prev_not_positive", 0, e_prev)
        m = int(o["aa_depth"])
        log = []
        att = {"attempt": attempt, "passes": log, "reason": None, "crate_p_start": float(st["crate_p"]),
               "e_prev": float(e_prev), "thr": float(theta * e_prev), "accel": "anderson (residual stop, windowed rate)"}
        st["attempts"].append(att)
        st["vecs"] = []
        st["stop"].clear()
        st["hist"] = hist = []
        st["refreshed"] = 0
        u = u0
        nu = 1.0 + p.norm(u)
        ntol = float(o["newton_tol"]) * nu
        sl = getattr(self.prob_raw, "solves", None)
        self._g7_si = len(sl) if isinstance(sl, list) else 0
        self._att = {"loop": "g7 anderson " + attempt, "corr": hist, "fail_corr": None}
        aa_hist, nds = [], []
        try:
            g = G(u)
            for it in range(PASS_CAP):
                self.cnt.d["n_corr"] += 1
                self.cnt.d["n_pass"] += 1
                self.cnt.d["n_corr_func"] += 1
                ent = {"k": it}
                log.append(ent)
                d = -1.0 * g
                nd = p.norm(d)
                self._V("scale", n)
                ent["d"] = float(nd)
                if not math.isfinite(float(nd)):
                    self.cnt.d["n_reject_nonfinite_rate"] += 1
                    ent["reject"] = "rate_nonfinite"
                    raise _Reject("rate_nonfinite", it, nd)
                nds.append(float(nd))
                qd = min(1.0, float(st["crate_p"])) if it == 0 else (nds[-1] / nds[-2] if nds[-2] > 0 else 1.0)
                ent["rate_tested"] = float(qd) if it > 0 else None
                if it > m and (nds[-1] > nds[-3] or nds[-1] > 3.0 * nds[0]):     # L2-3: the windowed rate test
                    self.aacnt["n_reject_window"] += 1
                    ent["reject"] = "aa_window"
                    raise _Reject("aa_window", it, qd)
                if it == 1 and math.isfinite(float(qd)):
                    st["crate_p"] = max(0.3 * float(st["crate_p"]), qd)
                    self._crate_measured = True
                fac = fac_g7(qd)
                bound = fac * nd
                ent.update(q_D=float(qd), bound=float(bound))
                if it == 0:
                    st["stop"]["rate0"], st["stop"]["nd1"] = float(qd), float(nd)
                if bound <= theta * e_prev or nd <= ntol:                      # L2-1: the stop on the residual
                    kind = "theta" if bound <= theta * e_prev else "floor"
                    u = u + d
                    self._V("axpy", n)
                    self._last_iter = u
                    self._g7_solves(ent, sl)
                    if not bool(xp.all(xp.isfinite(u))):
                        self.cnt.d["n_reject_diverged"] += 1
                        ent["reject"] = "diverged"
                        raise _Reject("diverged", it)
                    ent["stop"] = kind
                    hist.append({"k": it, "mode": "picard_aa", "rho": None, "du": float(nd), "rate": float(qd),
                                 "gmres_its": 0, "bound": float(bound), "thr": float(theta * e_prev)})
                    st["stop"].update(kind=kind, npass=it + 1, e_prev_used=float(e_prev), rate_stop=float(qd),
                                      stop_fac=float(fac))
                    self._pending_formula_stop = float(bound)                  # record only
                    st["npass_step"] = it + 1
                    self.aacnt["n_aa_accepted"] += 1
                    return u
                aa_hist.append((u, d))
                del aa_hist[:-(m + 1)]
                c = self._aa_corr(aa_hist, d) if it > 0 else None
                D = d if c is None else d + c
                if c is not None:
                    self._V("axpy", n)
                nD = p.norm(D) if c is not None else nd
                ent.update(c=float(p.norm(c)) if c is not None else 0.0, D=float(nD), net_on=c is not None)
                if not math.isfinite(float(nD)):
                    self.cnt.d["n_reject_nonfinite_rate"] += 1
                    ent["reject"] = "rate_nonfinite"
                    raise _Reject("rate_nonfinite", it, nD)
                u = u + D
                self._last_iter = u
                self._V("axpy", n)
                hist.append({"k": it, "mode": "picard_aa", "rho": None, "du": float(nd), "rate": float(qd),
                             "gmres_its": 0, "bound": float(bound), "thr": float(theta * e_prev)})
                self._g7_solves(ent, sl)
                if not bool(xp.all(xp.isfinite(u))):
                    self.cnt.d["n_reject_diverged"] += 1
                    ent["reject"] = "diverged"
                    raise _Reject("diverged", it)
                if o["L_refresh"] != "frozen":
                    Sd[0] = setup(u)
                g = self._G_at(G, u, nD, nu)
            self.cnt.d["n_reject_cap"] += 1
            log[-1]["reject"] = "pass_cap"
            raise _Reject("pass_cap", PASS_CAP)
        except _Reject as ex:
            att["reason"] = getattr(ex, "kind", "reject")
            raise

    def _passes_g7(self, u0, st, Sd, setup, G, un, h, tn1, theta, attempt, fb):
        """the 1-D g7 corrections loop (corrected_rate + pass_gate + Phi-first + floor after the net); see RULES_G7"""
        if self.o["pass_accel"] == "anderson":           # beat_ark3_night lever 2 ('off': never reached, bit-identical)
            return self._passes_aa(u0, st, Sd, setup, G, un, h, tn1, theta, attempt)
        if self._v3:                                     # stop rule v3 ('off': never reached, bit-identical)
            return self._passes_v3(u0, st, Sd, setup, G, un, h, tn1, theta, attempt)
        p, xp, o = self.p, self.p.xp, self.o
        n = _size(u0)
        e_prev = st["e_prev"]
        unified = self._unified
        if not unified or e_prev is not None:
            assert e_prev is not None, "passes need the lagged estimate"
            if not (e_prev > 0.0):                           # a zero / non-finite estimate: reject the attempt, never abort
                raise _Reject("e_prev_not_positive", 0, e_prev)
        # stop_unified (spec v2.3): e_ref = the most recent accepted estimate of any kind, e_last (h / h_last)^5; none (floor alone)
        # only until the first estimate exists.  Non-unified: e_prev
        e_ref_, e_ref_src_ = e_prev, "prev"
        if unified:
            if self._e_last is not None:
                e_ref_, e_ref_src_ = self._e_last[0] * (float(h) / self._e_last[1]) ** PIECE_EST_POWER, self._e_last[2]
            else:
                e_ref_, e_ref_src_ = None, "none"
        thr_ = float(theta * e_ref_) if e_ref_ is not None else float("nan")     # NaN: no relative test (stop_unified)
        net = self.pass_net
        gate = float(o["pass_gate"])
        keep_vec = o["inloop_record"] is not None
        log, vecs = [], []
        att = {"attempt": attempt, "passes": log, "reason": None, "crate_p_start": float(st["crate_p"]),
               "e_prev": float(e_prev) if e_prev is not None else None, "thr": thr_ if e_ref_ is not None else None}
        if unified:
            att.update(e_ref_exists=e_ref_ is not None, e_ref=(float(e_ref_) if e_ref_ is not None else None),
                       e_ref_src=e_ref_src_)
            st.update(e_ref_used=att["e_ref"], e_ref_src=e_ref_src_)
        st["attempts"].append(att)
        st["vecs"] = vecs
        st["stop"].clear()
        st["hist"] = hist = []
        st["refreshed"] = 0
        u = u0
        nu = 1.0 + p.norm(u)
        ntol = float(o["newton_tol"]) * nu
        sl = getattr(self.prob_raw, "solves", None)
        self._g7_si = len(sl) if isinstance(sl, list) else 0
        g = G(u)
        ndD_prev, d_prev, D_prev, prev_net, slow = 0.0, None, None, False, 0
        fresh_prev_ = False                              # NN2 v2.1 rule: was pass k-1's L re-formed at its own iterate
        self._att = {"loop": "g7 " + attempt, "corr": hist, "fail_corr": None}
        drec = self.data_recorder
        if drec is not None:
            drec.begin(attempt, u0)
        try:
            for it in range(PASS_CAP):
                self.cnt.d["n_corr"] += 1
                self.cnt.d["n_pass"] += 1
                self.cnt.d["n_corr_func"] += 1
                ent = {"k": it}
                log.append(ent)
                d = -1.0 * g
                nd_d = p.norm(d)
                self._V("scale", n)
                if it == 0:
                    qphi_u = float(self._q_meas) if self._q_meas is not None else 1e-3
                elif not prev_net:
                    qphi_u = nd_d / ndD_prev if ndD_prev > 0 else 1.0
                else:
                    qphi_u = float(p.norm(d - d_prev + D_prev)) / max(float(p.norm(D_prev)), 1e-300)
                    self._V("axpy", n, 2)
                # defect 1: a non-finite |d_k| or gate secant (k > 0) rejects the attempt (below, after the record row),
                # before any test compares it (gate, rate test, Phi-first, net); m (_q_meas) is carried from finite values
                # only; pass 0's qphi_u = m is tested too (defensive: a non-g7 loop could carry a NaN m).  As the 1-D g7
                # NaN guard (HOI rhem3 _fin, nan_guard_20261028).
                rate_ok = math.isfinite(float(nd_d)) and math.isfinite(float(qphi_u))     # k = 0: qphi_u = m (finite by construction)
                qphi = min(1.0, qphi_u) if rate_ok else float("nan")
                if it > 0 and rate_ok:
                    self._q_meas = qphi
                net_on = rate_ok and net is not None and qphi > gate
                fresh_ = self.Lpoint is u                                # L re-formed at THIS iterate
                if net_on and _is_v21_net(net) and v21_cross_l(it, fresh_, fresh_prev_):    # NN2 v2.1: no clean q
                    net_on = False
                    self._v21_off = getattr(self, "_v21_off", 0) + 1
                fresh_prev_ = fresh_
                q_in = g7_q_in(it, st["crate_p"], qphi_u, prev_net)      # ruling 3: THE q the net sees = the record's q_in
                ent.update(d=float(nd_d), q_phi=float(qphi), q_phi_uncapped=float(qphi_u), net_on=bool(net_on))
                if drec is not None:                                     # record only (the g7 data rule)
                    # placeholder (28 Oct ruling): pass 0 with p still its 1.0 seed (no real pass-1 rate measured yet in
                    # the run: the net would get min(1, seed) = 1); placeholder_rule names the rule (Job 1's flags followed it
                    # too, with defect 1: the loader rebuilds them)
                    # q_in = g7_q_in (what the net is / would be fed: the trainer's q); rate = the v3 record rate (pass 0:
                    # min(1, p); k > 0: the gate secant, capped with a net) -- kept as written by Job 1, NOT read by the
                    # trainer; labels (28 Oct, NEW records only): q_unc = the uncapped gate secant (k > 0 only); q_carried =
                    # m at pass 0 (None before any measurement); rho = |d_k| / |D_{k-1}| (k > 0 only).  A quantity that
                    # does not exist is None (absent), never NaN.
                    drec.row(dict(k=it, u=u, dup=d, dup_prev=(None if it == 0 else d_prev), kappa=self.kappa(u),
                                  rate=float(min(1.0, float(st["crate_p"])) if it == 0 else (qphi if net is not None else qphi_u)),
                                  q_in=q_in,
                                  q_unc=(None if it == 0 else float(qphi_u)),
                                  q_carried=(float(self._q_meas) if (it == 0 and self._q_meas is not None) else None),
                                  rho=(float(nd_d / ndD_prev) if (it > 0 and ndD_prev > 0) else None),
                                  Lfresh=int(self.Lpoint is u), placeholder=int(it == 0 and not self._crate_measured),
                                  placeholder_rule="p_seed",
                                  net_on=int(net_on), dx=getattr(self.fields, "dx", None), ent=ent))
                if not rate_ok:                                          # defect 1: reject at once
                    self.cnt.d["n_reject_nonfinite_rate"] += 1
                    ent["reject"] = "rate_nonfinite"
                    raise _Reject("rate_nonfinite", it, qphi_u)
                if net is not None and not net_on:
                    self.cnt.d["n_gate_off"] += 1
                if not net_on and it > 0:                                # no net on the pass: the rate test BEFORE
                    rho = nd_d / ndD_prev if ndD_prev > 0 else 0.0
                    ent["rate_tested"] = float(rho)
                    slow = self._g7_rate(rho, slow, it, st, fb, ent)
                corr = None
                nd_c = 0.0
                if net_on:
                    q0 = min(1.0, float(st["crate_p"])) if it == 0 else qphi
                    if unified and e_prev is None and it == 0:   # stop_unified: never a rate carried from a rejected attempt
                        q0 = 1.0
                    if e_ref_ is not None and fac_g7(q0) * nd_d <= theta * e_ref_:   # rule 3 (Phi first): u_k + d_k, no net
                        if keep_vec:
                            vecs.append({"k": it, "u": u, "d": d, "d_prev": d_prev, "D_prev": D_prev, "q": qphi_u,
                                         "net": False})
                        u = u + d
                        self._V("axpy", n)
                        self.cnt.d["n_phi_first"] += 1
                        sr_ = min(1.0, float(st["crate_p"])) if it == 0 else (nd_d / ndD_prev if ndD_prev > 0 else 1.0)
                        if unified and e_prev is None and it == 0:   # the q actually used (q0 = 1), recorded
                            sr_ = 1.0
                        if it == 1 and math.isfinite(float(sr_)):    # 1-D: crate_p updated before the Phi-first return
                            st["crate_p"] = max(0.3 * float(st["crate_p"]), sr_)     # (finite only: defect 1)
                            self._crate_measured = True
                        if it == 0:
                            st["stop"]["rate0"], st["stop"]["nd1"] = float(sr_), float(nd_d)
                        ent.update(stop="phi_first", D=float(nd_d), c=0.0, q_D=float(sr_), bound=float(fac_g7(q0) * nd_d))
                        self._g7_solves(ent, sl)
                        if not bool(xp.all(xp.isfinite(u))):
                            self.cnt.d["n_reject_diverged"] += 1
                            ent["reject"] = "diverged"
                            raise _Reject("diverged", it)
                        st["stop"].update(kind="phi_first", npass=it + 1,
                                          e_prev_used=float(e_prev) if e_prev is not None else None, rate_stop=float(q0),
                                          stop_fac=float(fac_g7(q0)))
                        if unified:
                            st["stop"].update(e_ref_exists=True, e_ref_src=e_ref_src_)
                        self._pending_formula_stop = float(fac_g7(q0) * nd_d)         # record only
                        st["npass_step"] = it + 1
                        if drec is not None:
                            drec.end(True, "phi_first")
                        return u
                    # ruling 3: the net gets q_in = g7_q_in (above), the record's q_in (k = 0: min(1, p), 28 Oct ruling)
                    corr = self._net_corr(d, d_prev if it > 0 else None, u, un, h, q_in)
                    self.cnt.d["n_net_pass"] += 1
                    D = d + corr
                    self._V("axpy", n)
                    nd_c = p.norm(corr)
                    nd_D = p.norm(D)
                else:
                    D = d
                    nd_D = nd_d
                ent.update(c=float(nd_c), D=float(nd_D))
                if not math.isfinite(float(nd_D)):                       # defect 1: a non-finite net correction (|D_k|,
                    self.cnt.d["n_reject_nonfinite_rate"] += 1           # pass 0 included: no rate test there) rejects
                    ent["reject"] = "rate_nonfinite"                     # before the update, the stop test and p
                    raise _Reject("rate_nonfinite", it, nd_D)
                if net_on and it > 0:                                    # net on the pass: the rate test AFTER, on D
                    rhoD = nd_D / ndD_prev if ndD_prev > 0 else 0.0
                    ent["rate_tested"] = float(rhoD)
                    slow = self._g7_rate(rhoD, slow, it, st, fb, ent)
                if keep_vec:
                    vecs.append({"k": it, "u": u, "d": d, "d_prev": d_prev, "D_prev": D_prev, "q": qphi_u,
                                 "net": corr is not None})
                u = u + D
                self._last_iter = u
                self._V("axpy", n)
                self._V("vop", n)
                srate = min(1.0, float(st["crate_p"])) if it == 0 else (nd_D / ndD_prev if ndD_prev > 0 else 1.0)
                # stop_unified: the first attempt after the start or a fallback (e_prev None, with or without a carried e_ref)
                # never stops on a rate carried from a rejected attempt: pass 0 uses q = 1, F = F(0.98) = 49
                qs_ = 1.0 if (unified and e_prev is None and it == 0) else srate
                fac = fac_g7(qs_)
                bound = fac * nd_D
                if it == 1 and math.isfinite(float(srate)):              # finite only (defect 1)
                    st["crate_p"] = max(0.3 * float(st["crate_p"]), srate)
                    self._crate_measured = True
                floor_ok = nd_D <= ntol
                ent.update(q_D=float(qs_), bound=float(bound), slow=int(slow))     # qs_ = srate except a floor-only pass 0
                hist.append({"k": it, "mode": "picard", "rho": None, "du": float(nd_D), "rate": float(qs_),
                             "gmres_its": 0, "bound": float(bound), "thr": thr_})
                if it == 0:
                    st["stop"]["rate0"] = float(qs_)
                    st["stop"]["nd1"] = float(nd_D)
                self._g7_solves(ent, sl)
                if not bool(xp.all(xp.isfinite(u))):
                    self.cnt.d["n_reject_diverged"] += 1
                    ent["reject"] = "diverged"
                    raise _Reject("diverged", it)
                if unified:
                    stop_now_, kind = stop_unified(qs_, nd_D, e_ref_, nu, theta, o["newton_tol"])
                else:
                    stop_now_ = bound <= theta * e_prev or floor_ok
                    kind = "theta" if bound <= theta * e_prev else "floor"
                if stop_now_:
                    st["Lpt_stop"] = Sd[0].get("Lpt") if isinstance(Sd[0], dict) else None   # record only
                    st["nu_stop"] = float(nu)
                    ent["stop"] = kind
                    st["stop"].update(kind=kind, npass=it + 1, e_prev_used=float(e_prev) if e_prev is not None else None,
                                      rate_stop=float(qs_), stop_fac=float(fac))
                    if unified:
                        st["stop"].update(e_ref_exists=e_ref_ is not None, e_ref_src=e_ref_src_)
                    self._pending_formula_stop = float(fac * nd_D)                    # record only
                    st["npass_step"] = it + 1
                    if drec is not None:
                        drec.end(True, kind)
                    return u
                if o["L_refresh"] != "frozen":                           # beat_ark3_night: 'frozen' keeps L at the start
                    Sd[0] = setup(u)                                     # L at the iterate before the next pass
                ndD_prev, d_prev, D_prev, prev_net = nd_D, d, D, corr is not None
                g = self._G_at(G, u, nd_D, nu)
            self.cnt.d["n_reject_cap"] += 1
            log[-1]["reject"] = "pass_cap"
            raise _Reject("pass_cap", PASS_CAP)
        except (_Reject, _PredFallback) as ex:
            att["reason"] = getattr(ex, "kind", "rate_fallback_to_rational")
            if drec is not None:
                drec.end(False, att["reason"])
            raise

    # ------------------------------------------------------------------------------------------- stop rule v3 (TEST)
    def _v3_decide(self, it, nd, nu, q, floor, e_ref=None):
        """stop rule v3, ONE pass k = it (pure; spec G10_STOP_FIX_v3_TEST v1.1).  L is re-formed at the iterate before
        every pass, so the iteration is ONE map Psi(u) = Phi(u; L(u)) and q = |D_k| / |D_(k-1)| is its rate.  Returns
        (action, kind), action 'stop' | 'reject' | None: plain floor |D_k| <= floor nu at any pass; from pass k >= 2 only
        (never on the pass-0 -> 1 ratio): reject at q > 1, then the relative stop F(q) |D_k| <= theta e_ref (full steps:
        e_ref given; pieces: None)"""
        if nd <= float(floor) * nu:
            return "stop", "floor"
        if q is not None and it >= 2:
            if q > 1.0:
                return "reject", "rate_gt1"
            if e_ref is not None and fac_g7(q) * nd <= self.theta * float(e_ref):
                return "stop", "theta"
        return None, None

    def _passes_v3(self, u0, st, Sd, setup, G, un, h, tn1, theta, attempt):
        """stop rule v3, the full-step attempt (plain Picard).  Pass 0 runs under L at the predictor (the caller's
        setup(u_P)); after every pass that does not stop, L (and r) are re-formed ONCE at the new iterate."""
        p, xp, o = self.p, self.p.xp, self.o
        n = _size(u0)
        e_ref = self._v3_eref.get(float(h))
        log = []
        att = {"attempt": attempt, "passes": log, "reason": None, "crate_p_start": float(st["crate_p"]),
               "e_prev": None, "thr": (float(theta * e_ref) if e_ref is not None else None), "rule": "v3",
               "e_ref": e_ref, "e_ref_src": "accepted_full_step_same_dt" if e_ref is not None else "none"}
        st["attempts"].append(att)
        st.update(e_ref_used=e_ref, e_ref_src=att["e_ref_src"])
        st["vecs"] = []
        st["stop"].clear()
        st["hist"] = hist = []
        st["refreshed"] = 0
        st["Lref_at"] = []
        u = u0
        nu = 1.0 + p.norm(u)
        floor = float(o["newton_tol"])
        sl = getattr(self.prob_raw, "solves", None)
        self._g7_si = len(sl) if isinstance(sl, list) else 0
        g = G(u)
        nd_prev, nform = None, 0
        net = self.pass_net                              # merge 10 Nov: None = plain (bb022135 g10p, bit-identical)
        nv = self._v3_net_state(net)
        rd = net is not None and o["v3_net_stop_reads"] == "d"    # open question (Sanaa): the stop reads d_k, not D_k
        ndd_prev = None
        self._att = {"loop": "v3 " + attempt, "corr": hist, "fail_corr": None}
        if self.pass_hook is not None:                   # record only
            self.pass_hook(dict(ev="begin", kind="full", attempt=attempt, u0=u, h=float(h), t1=float(tn1), nu=float(nu)))
        try:
            for it in range(PASS_CAP):
                self.cnt.d["n_corr"] += 1
                self.cnt.d["n_pass"] += 1
                self.cnt.d["n_corr_func"] += 1
                d = -1.0 * g
                nd = float(p.norm(d))
                self._V("scale", n)
                nd_d, D, ninfo = nd, d, None
                pre = False
                if net is not None:                      # NN2 v2.1: D_k = d_k + c_k on clean passes; nd = |D_k| below
                    fresh = isinstance(Sd[0], dict) and Sd[0].get("Lpt") is u
                    # v3_phi_pretest: the floor and the relative stop's threshold, tested on the plain d_k before the net
                    pre_thr = (self.theta * float(e_ref)) if (self._v3_pre and it >= 2 and e_ref is not None) else None
                    pfl = (floor * nu) if self._v3_pre else None
                    D, nd, ninfo = self._v3_net(it, d, nd, u, un, h, nv, fresh, piece=False, pre_thr=pre_thr,
                                                pre_floor=pfl)
                    pre = ninfo.get("phi_pre")           # None | 'phi_pre_floor' | 'phi_pre_theta'
                q = (nd / nd_prev) if (nd_prev is not None and nd_prev > 0) else None
                ent = {"k": it, "d": nd_d, "D": nd, "D_over_nu": nd / nu, "raw_rate": q, "clean_rate": q,
                       "refreshed_before": it >= 1, "L_at": "iterate" if it >= 1 else "predictor", "test": None}
                nds, qs = nd, q                          # what the floor / stop / reject read (default: |D_k|, its rate)
                if ninfo is not None:
                    ent.update(ninfo)
                    q_d = ninfo["q_d"] = (nd_d / ndd_prev) if (ndd_prev is not None and ndd_prev > 0) else None
                    if rd:
                        nds, qs = nd_d, q_d
                    if pre:                              # the pre-test read |d_k| (and q_Phi, the gate secant)
                        nds, qs = nd_d, ninfo["q_gate"]
                    ent.update(stop_reads=o["v3_net_stop_reads"], q_D=q, q_d=q_d, q_stop=qs, nd_stop=nds)
                log.append(ent)
                if not math.isfinite(nd):
                    self.v3cnt["n_reject_nonfinite"] += 1
                    ent["test"] = ent["reject"] = "rate_nonfinite"
                    raise _Reject("rate_nonfinite", it, nd)
                uk = u                                   # record only: the iterate of pass k (pass_hook)
                u = u + D
                self._last_iter = u
                self._V("axpy", n)
                hist.append({"k": it, "mode": "picard", "rho": None, "du": nd, "rate": q, "gmres_its": 0,
                             "bound": float(fac_g7(q) * nd) if q is not None else float("nan"),
                             "thr": att["thr"] if att["thr"] is not None else float("nan")})
                self._g7_solves(ent, sl)
                if not bool(xp.all(xp.isfinite(u))):
                    self.v3cnt["n_reject_nonfinite"] += 1
                    ent["test"] = ent["reject"] = "diverged"
                    raise _Reject("diverged", it)
                act, kind = ("stop", pre) if pre else self._v3_decide(it, nds, nu, qs, floor, e_ref)
                if self.pass_hook is not None:           # record only
                    self.pass_hook(self._v3_hook_pass("full", it, uk, d, D, nds, nu, qs, act, kind, ninfo, nv, nd_d, nd, q))
                if act == "stop":
                    ent["test"] = ent["stop"] = kind
                    self.v3cnt["n_stop_" + kind] += 1
                    st["Lpt_stop"] = Sd[0].get("Lpt") if isinstance(Sd[0], dict) else None
                    st["nu_stop"] = float(nu)
                    st["stop"].update(kind=kind, npass=it + 1, e_prev_used=None, rate_stop=qs,
                                      stop_fac=(float(fac_g7(qs)) if qs is not None else None), e_ref_exists=e_ref is not None,
                                      e_ref_src=att["e_ref_src"])
                    self._pending_formula_stop = float(fac_g7(qs) * nds) if qs is not None else float(nds)   # record only
                    st["npass_step"] = it + 1
                    st["refreshed"] = nform
                    if self.pass_hook is not None:       # record only
                        self.pass_hook(dict(ev="end", kind="full", ok=True, reason=kind, u=u))
                    return u
                if act == "reject":
                    ent["test"] = ent["reject"] = kind
                    self.v3cnt["n_reject_gt1"] += 1
                    raise _Reject(kind, it, qs)
                Sd[0] = setup(u)                         # L (and r) re-formed ONCE, at the new iterate
                nform += 1
                self.v3cnt["n_refresh"] += 1
                nd_prev = nd
                ndd_prev = nd_d
                g = self._G_at(G, u, nd, nu)
            self.v3cnt["n_reject_cap"] += 1
            log[-1]["test"] = log[-1]["reject"] = "pass_cap"
            raise _Reject("pass_cap", PASS_CAP)
        except _Reject as ex:
            att["reason"] = getattr(ex, "kind", "v3")
            st["refreshed"] = nform
            if self.pass_hook is not None:               # record only
                self.pass_hook(dict(ev="end", kind="full", ok=False, reason=att["reason"], u=None))
            raise

    def _piece_v3(self, u0, t0, h, u, nu, G, setup, plog, pl0, pt0):
        """stop rule v3, one fallback piece (plain Picard, no relative stop).  Pass 0 runs under L at the piece's initial
        iterate u_P (the caller formed L at u0 only for the guess); after every pass that does not stop, L (and r) are
        re-formed ONCE at the new iterate"""
        p = self.p
        assert self.data_recorder is None, "stop_v3 pieces keep no data-recorder rows"
        floor = float(self.floor_knobs["piece_floor"])
        slog = {"kind": getattr(self, "_sub_kind", "ramp"), "h": float(h), "npass": 0, "n_net": 0, "n_nonfinite": 0,
                "rates": [], "stop_rule": "v3", "e_piece": None, "e_ref": None, "dt_ref": None,
                "e_ref_src": "none (v3: no piece relative stop)"}
        passes = slog["v3_passes"] = []
        nd_prev, nform = None, 0
        # merge 10 Nov: the net acts in fallback pieces only with substep_net 'on' (as the old piece loop); else plain
        net = self.pass_net if (self.o["substep_net"] == "on" and self._subnet_live) else None
        nv = self._v3_net_state(net)
        rd = net is not None and self.o["v3_net_stop_reads"] == "d"   # open question (Sanaa): the stop reads d_k
        ndd_prev = None
        if self.pass_hook is not None:                   # record only
            self.pass_hook(dict(ev="begin", kind="piece", u0=u0, uP=u, t0=float(t0), h=float(h), nu=float(nu),
                                depth=int(getattr(self, "_pdepth", 0) or 0)))
        try:
            setup(u)                                     # pass 0: L at the piece's initial iterate
            Lpt = u
            g = G(u)
            for it in range(PASS_CAP):
                du = -1.0 * g
                nd = float(p.norm(du))
                nd_d, ninfo = nd, None
                d_plain = du                             # record only (pass_hook): the plain d_k of this pass
                pre = False
                if net is not None:                      # NN2 v2.1: D_k = d_k + c_k on clean passes; nd = |D_k| below
                    # v3_phi_pretest_piece 'floor': the plain floor tested on |d_k| before the net (gate-open passes)
                    pfl = (floor * nu) if self._v3_pre_piece else None
                    du, nd, ninfo = self._v3_net(it, du, nd, u, u0, h, nv, Lpt is u, piece=True, slog=slog, pre_floor=pfl)
                    pre = ninfo.get("phi_pre")           # None | 'phi_pre_floor'
                q = (nd / nd_prev) if (nd_prev is not None and nd_prev > 0) else None
                ent = dict(k=it, D=nd, D_over_nu=nd / nu, raw_rate=q, clean_rate=q, refreshed_before=it >= 1,
                           L_at="iterate" if it >= 1 else "initial iterate", test=None)
                nds, qs = nd, q                          # what the floor / stop / reject read (default: |D_k|, its rate)
                if ninfo is not None:
                    ent.update(ninfo, d=nd_d)
                    q_d = ninfo["q_d"] = (nd_d / ndd_prev) if (ndd_prev is not None and ndd_prev > 0) else None
                    if rd:
                        nds, qs = nd_d, q_d
                    ent.update(stop_reads=self.o["v3_net_stop_reads"], q_D=q, q_d=q_d, q_stop=qs, nd_stop=nds)
                passes.append(ent)
                slog["npass"] = it + 1
                if it > 0:
                    slog["rates"].append(float(q) if q is not None else float("nan"))
                if plog:
                    slog.setdefault("d", []).append(nd_d)
                    slog.setdefault("D", []).append(nd)
                self.cnt.d["n_corr"] += 1
                self.cnt.d["n_corr_func"] += 1
                if not math.isfinite(nd):
                    self.v3cnt["n_reject_nonfinite"] += 1
                    ent["test"] = "reject_nonfinite"
                    raise _OneStepFail("start corrections diverged (v3: non-finite |D|)")
                uk = u                                   # record only: the iterate of pass k (pass_hook)
                u = u + du
                if not bool(p.xp.all(p.xp.isfinite(u))):
                    self.v3cnt["n_reject_nonfinite"] += 1
                    ent["test"] = "reject_nonfinite"
                    raise _OneStepFail("start corrections diverged")
                act, kind = ("stop", pre) if pre else self._v3_decide(it, nds, nu, qs, floor, None)
                if self.pass_hook is not None:           # record only
                    self.pass_hook(self._v3_hook_pass("piece", it, uk, d_plain, du, nds, nu, qs, act, kind, ninfo, nv,
                                                      nd_d, nd, q))
                if act == "stop":
                    ent["test"] = kind
                    slog["stop_kind"] = kind
                    self.v3cnt["n_stop_" + kind] += 1
                    self.piece_stop_cnt["n_floor"] += 1
                    self.stop_sum["pieces"] += float(fac_g7(qs) * nds) if qs is not None else float(nds)
                    self.stop_sum["n_pieces"] += 1
                    self._last_piece_stop = dict(u0=u0, t0=float(t0), h=float(h), Lpt=Lpt, nu=float(nu), npass=it + 1,
                                                 stop_kind=kind)
                    if self.sub_log is not None:
                        self.sub_log.append(dict({k: v for k, v in slog.items() if k not in PLOG_ONLY}, ok=True,
                                                 n_refresh=int(nform)))
                    if plog:
                        slog["stop_value"] = [nds, None, nds, floor * nu]
                        self._piece_rec(slog, True, nform, None, t0, h, u, pl0, pt0)
                        self.piece_log[-1]["v3_passes"] = list(passes)
                    if self.pass_hook is not None:       # record only
                        self.pass_hook(dict(ev="end", kind="piece", ok=True, reason=kind, u=u))
                    return u
                if act == "reject":
                    ent["test"] = "reject_" + kind
                    self.v3cnt["n_reject_gt1"] += 1
                    raise _OneStepFail("piece: pass rate %.4g > 1 (rate_gt1 rule, v3)" % float(qs))
                setup(u)                                 # L (and r) re-formed ONCE, at the new iterate
                Lpt = u
                nform += 1
                self.v3cnt["n_refresh"] += 1
                self.cnt.d["n_Lrefresh"] += 1
                self.cnt.d["n_Lrefresh_sub"] += 1
                nd_prev = nd
                ndd_prev = nd_d
                g = self._G_at(G, u, nd, nu)
            self.v3cnt["n_reject_cap"] += 1
            passes[-1]["test"] = "reject_cap"
            raise _OneStepFail("start corrections did not converge in %d iterations" % PASS_CAP)
        except Exception as ex:
            if self.sub_log is not None:
                self.sub_log.append(dict({k: v for k, v in slog.items() if k not in PLOG_ONLY}, ok=False,
                                         n_refresh=int(nform), reason=str(ex)[:80]))
            if plog:
                self._piece_rec(slog, False, nform, str(ex)[:120], t0, h, None, pl0, pt0)
                self.piece_log[-1]["v3_passes"] = list(passes)
            if self.pass_hook is not None:               # record only
                self.pass_hook(dict(ev="end", kind="piece", ok=False, reason=str(ex)[:120], u=None))
            raise

    def _v3_hook_pass(self, kind, it, uk, d, D, nds, nu, qs, act, test, ninfo, nv, nd_d, nD, qD):
        """record only: the pass_hook 'pass' event.  No net: the nn2_data_v3 event of 86eeec09 (d = D, nd = |d_k|, q =
        the rate the stop read).  With a v2.1 net (merge 10 Nov) also the net's correction c_k as the net returned it
        (D_k = d_k + c_k; None when the net did not act on this pass), the applied D_k, |d_k|, |D_k|, both rates and the
        stop-reads switch; nd / q stay what the floor / stop / reject read (v3_net_stop_reads)"""
        ev = dict(ev="pass", kind=kind, k=it, u=uk, d=d, nd=nds, nu=float(nu), q=qs, act=act, test=test)
        if ninfo is not None:
            ev.update(D=D, c=(nv.get("c_last") if ninfo.get("net_on") else None), nd_d=float(nd_d), nD=float(nD),
                      q_D=qD, q_d=ninfo.get("q_d"), net_on=bool(ninfo.get("net_on")), q_gate=ninfo.get("q_gate"),
                      q_in=ninfo.get("q_in"), cross_l=ninfo.get("cross_l"), stop_reads=self.o["v3_net_stop_reads"])
            if ninfo.get("phi_pre"):                     # a plain-Phi pre-test fired: no net call on this pass (c = None)
                ev["phi_pre"] = ninfo["phi_pre"]         # 'phi_pre_floor' | 'phi_pre_theta'
        return ev

    def _v3_net_state(self, net):
        """stop_v3 with an NN2 v2.1 pass net (merge of 10 Nov, Sanaa ruling 3): the per-solve state of the clean-q rule
        and the g7 gate secant.  Only v2.1 nets are allowed in the v3 loops (trained on clean-q passes)."""
        if net is None:
            return None
        if not _is_v21_net(net):
            raise ValueError("stop_v3: only an NN2 v2.1 pass net (manifest with target_norm) may run in the v3 loops")
        return dict(d_prev=None, D_prev=None, nD_prev=None, prev_net=False, fresh_prev=False)

    def _v3_net(self, it, d, nd, u, un, h, nv, fresh, piece, slog=None, pre_thr=None, pre_floor=None):
        """stop_v3 + an NN2 v2.1 net, ONE pass k = it.  fresh = L of this pass formed at this pass's iterate (always true
        under v3: pass 0 at the predictor / the piece's initial iterate, later passes at the iterate).  The net acts only
        where it was trained: a clean pass (v21_cross_l false: k >= 2, both passes under L re-formed at their own
        iterate) with min(1, q_gate) > pass_gate, q_gate = the g7 gate secant (after a plain pass |d_k| / |D_(k-1)|,
        after a net pass |d_k - d_(k-1) + D_(k-1)| / |D_(k-1)|), fed q_in = g7_q_in (the trainer's q).  Returns
        (D_k, |D_k|, record fields); the caller's floor / stop / reject read |D_k| and |D_k| / |D_(k-1)|.  A non-finite
        |D_k|: full step -> the caller rejects (rate_nonfinite, as g7); piece -> c_k = 0 for this pass (as _subnet_pass).
        Plain-Phi pre-tests (None = no test), on an open gate, BEFORE the net: pre_floor (v3_phi_pretest on full steps,
        v3_phi_pretest_piece in pieces): |d_k| <= pre_floor -> phi_pre 'phi_pre_floor'; else pre_thr (v3_phi_pretest,
        full steps only): fac_g7(q_gate) |d_k| <= pre_thr -> phi_pre 'phi_pre_theta'.  Either: the net is NOT called
        (D_k = d_k, c None, no charge) and the caller stops with u + d_k."""
        p = self.p
        n = _size(d)
        cross = v21_cross_l(it, fresh, nv["fresh_prev"])
        nv["fresh_prev"] = bool(fresh)
        qg = None
        if it > 0 and nv["nD_prev"] is not None:
            if nv["prev_net"]:
                qg = float(p.norm(d - nv["d_prev"] + nv["D_prev"])) / max(float(nv["nD_prev"]), 1e-300)
                self._V("axpy", n, 2)
            else:
                qg = float(nd) / nv["nD_prev"] if nv["nD_prev"] > 0 else 1.0
        info = dict(net_on=False, cross_l=bool(cross), q_gate=qg, c=0.0)
        D, nD, c = d, nd, None
        if cross:
            if it > 0:
                self._v21_off = getattr(self, "_v21_off", 0) + 1
        elif not (math.isfinite(float(nd)) and qg is not None and math.isfinite(qg) and
                  min(1.0, qg) > float(self.o["pass_gate"])):
            if piece:
                self.subnet["n_gate_off"] += 1
            else:
                self.cnt.d["n_gate_off"] += 1
        elif pre_floor is not None and float(nd) <= float(pre_floor):
            info.update(phi_pre="phi_pre_floor")         # plain Phi on the floor: no net call, no charge
        elif pre_thr is not None and fac_g7(qg) * float(nd) <= float(pre_thr):
            info.update(phi_pre="phi_pre_theta")         # plain Phi passes the relative stop: no net call, no charge
        else:
            q_in = g7_q_in(it, 1.0, qg, nv["prev_net"])
            c = self._net_corr(d, nv["d_prev"], u, un, h, q_in)
            D = d + c
            self._V("axpy", n)
            nD = float(p.norm(D))
            info.update(net_on=True, q_in=float(q_in), c=float(p.norm(c)))
            if piece and not math.isfinite(nD):          # as _subnet_pass: plain pass, never a piece failure
                self.subnet["n_nonfinite"] += 1
                slog["n_nonfinite"] += 1
                D, nD, c = d, nd, None
                info.update(net_on=False, c=0.0, nonfinite_net=True)
            elif piece:
                self.subnet["n_pass"] += 1
                slog["n_net"] += 1
            else:
                self.cnt.d["n_net_pass"] += 1
        nv.update(d_prev=d, D_prev=D, nD_prev=nD, prev_net=c is not None, c_last=c)   # c_last: record only (pass_hook)
        return D, nD, info

    def _g7_solves(self, ent, sl):
        """record only: the shifted solves since the previous pass record (count, GMRES iterations, worst true residual)"""
        if not isinstance(sl, list):
            return
        i0 = getattr(self, "_g7_si", 0)
        if i0 > len(sl):
            i0 = 0
        new = sl[i0:]
        self._g7_si = len(sl)
        ent["n_solves"] = len(new)
        ent["gmres_its"] = int(sum(int(r.get("vcycles") or 0) for r in new))
        rels = [float(r["rel_true"]) for r in new if r.get("rel_true") is not None]
        ent["gmres_rel_max"] = max(rels) if rels else None

    # ------------------------------------------------------------------------------------------- tight step solves
    def hist_ops(self, S, h):
        """(setup, G) of the step from history S with step h: setup(Lu) forms L at Lu and r; G(u, d) = (u - Phi(u), f(u))
        with the operators of d.  The same formulas as RHEM3._step_body (bit-identical: test_nnj16)."""
        un, um, uq, fn, fm, fq, tn = S["u"], S["um"], S["uq"], S["f"], S["fm"], S["fq"], S["t"]
        tn1 = tn + h
        P, EW1, EW0, EWm1, EWm2, EWd = (HEM3[k] for k in ("P", "EW1", "EW0", "EWm1", "EWm2", "EWd"))

        def setup(Lu):
            self.setL(Lu)
            r = self._hornerX(h, self._comb([(P, un, 1.0), (EW0, fn, h), ([0.0] + list(EW0), un, -1.0),
                                             (EWm1, fm, h), ([0.0] + list(EWm1), um, -1.0),
                                             (EWm2, fq, h), ([0.0] + list(EWm2), uq, -1.0)]))
            return {"L": self.L, "Lpt": Lu, "r": r}

        def G(u, d):
            self.L, self.Lpoint = d["L"], d["Lpt"]
            fu = self.f(u, tn1)
            Jfu = self.jvp(u, fu, tn1) + self.ft(u, tn1)
            return u - self.einv(d["r"] + self._hornerX(h, self._comb(
                [(EW1, fu, h), ([0.0] + list(EW1), u, -1.0), (EWd, Jfu, h * h), ([0.0] + list(EWd), fu, -h)])), h), fu
        return setup, G

    def rational_predictor(self, S, h):
        """the rational predictor u_R of history S (the formulas of _step_body.rational_pred, L at u_n), and the quintic
        u_Q; returns (u_R, u_Q)"""
        un, um, uq, fn, fm, fq, Jfn = S["u"], S["um"], S["uq"], S["f"], S["fm"], S["fq"], S["Jf"]
        setup, _ = self.hist_ops(S, h)
        d = setup(un)
        Nn, Nm, Nq, Ndn = fn - self.Lap(un), fm - self.Lap(um), fq - self.Lap(uq), Jfn - self.Lap(fn)
        NP = self._comb([([PRED3_N[0]], Nq, 1.0), ([PRED3_N[1]], Nm, 1.0), ([PRED3_N[2]], Nn, 1.0),
                         ([PRED3_N[3]], Ndn, h)])[0]
        hNdP = self._comb([([PRED3_ND[0]], Nq, 1.0), ([PRED3_ND[1]], Nm, 1.0), ([PRED3_ND[2]], Nn, 1.0),
                           ([PRED3_ND[3]], Ndn, h)])[0]
        self.L, self.Lpoint = d["L"], d["Lpt"]
        uR = self.einv(d["r"] + self._hornerX(h, self._comb([(HEM3["EW1"], NP, h), (HEM3["EWd"], hNdP, h)])), h)
        uQ = self._kern["quintic"](uq, fq, um, fm, un, fn, h, QUINTIC)
        return uR, uQ

    def phi_increment(self, S, h, u):
        """d = Phi(u) - u with L formed at u (one pass), and f(u)"""
        setup, G = self.hist_ops(S, h)
        dd = setup(u)
        g, fu = G(u, dd)
        return -1.0 * g, fu, dd

    def newton_increment(self, S, h, u, rtol=1e-6):
        """the linearised Newton increment x = (I - Phi'(u))^-1 d at u (L formed at u, its u-dependence not
        differentiated: the scheme's W-form tangent with the Hessian term), by GMRES; returns (x, d, gmres info)"""
        d, fu, dd = self.phi_increment(S, h, u)
        self.L, self.Lpoint = dd["L"], dd["Lpt"]
        A = self.tangent(u, fu, S["t"] + h, h, HEM3["EW1"], HEM3["EWd"])
        x, gi = self.gmres(A, d, rtol)
        return x, d, gi

    # ---- the FULL Jacobian of the pass map (g7 port, Newton target; Sanaa 27 Oct, ruling 3) ---------------------------
    def _dLv(self, u, v, w):
        """d/de [L(u + e v) w] at e = 0: the derivative of the exact heat Jacobian L(u) (Prob3D: ops._jG(u, .); the toy:
        _jH(u, .)) in the direction v, applied to w, by forward mode; a complex w acts by its real and imaginary parts
        (as the operators' own apply)"""
        import jax
        pr = self.prob_raw
        jL = getattr(pr, "_jG", None) or getattr(pr, "_jH")
        xp = self.p.xp

        def one(wr):
            return jax.jvp(lambda uu: jL(uu, wr), (u,), (v,))[1]
        with self.led.atomic("dL_apply"):
            if bool(xp.iscomplexobj(w)):
                return one(xp.real(w)) + 1j * one(xp.imag(w))
            return one(w)

    def pass_map_full(self, S, h, u):
        """the pass map Phi_{L(u)}(u) at u, its pieces, and A(v) = (I - dPhi/du) v with L(u) DIFFERENTIATED: the true
        Newton operator of G(u) = u - Phi_{L(u)}(u), whose root is the step's fixed point u*.  Phi is evaluated exactly as
        hist_ops' G (f-form: r = Horner(P, EW0, EWm1, EWm2 terms) at X = hL, + Horner(EW1, EWd terms of u), E^-1 by the
        two poles); its directional derivative is the same evaluation in forward ("dual") arithmetic: every L application
        L a -> L a' + dL[v] a, every shifted solve w = (I - g h L)^-1 y -> w' = (I - g h L)^-1 (y' + g h dL[v] w), the
        u-dependence through f, J f (f' = J v, (J f)' = H[v, f] + J J v, f_t = 0: autonomous).  dl=False drops the dL
        terms: the frozen-L tangent (== rhem2 tangent; test_g7port).  Returns (Phi, d = Phi - u, A(v, dl=True))."""
        xp = self.p.xp
        tn1 = S["t"] + h
        ft0 = self.ft(u, tn1)
        if not (isinstance(ft0, float) and ft0 == 0.0):
            raise NotImplementedError("pass_map_full: f_t must be 0 (autonomous problems only)")
        setup, G = self.hist_ops(S, h)
        dd = setup(u)
        self.L, self.Lpoint = dd["L"], dd["Lpt"]
        P, EW1, EW0, EWm1, EWm2, EWd = (HEM3[k] for k in ("P", "EW1", "EW0", "EWm1", "EWm2", "EWd"))
        un, um, uq, fn, fm, fq = S["u"], S["um"], S["uq"], S["f"], S["fm"], S["fq"]
        fu = self.f(u, tn1)
        Jfu = self.jvp(u, fu, tn1)
        cr = self._comb([(P, un, 1.0), (EW0, fn, h), ([0.0] + list(EW0), un, -1.0), (EWm1, fm, h), ([0.0] + list(EWm1), um, -1.0),
                         (EWm2, fq, h), ([0.0] + list(EWm2), uq, -1.0)])
        cH = self._comb([(EW1, fu, h), ([0.0] + list(EW1), u, -1.0), (EWd, Jfu, h * h), ([0.0] + list(EWd), fu, -h)])

        def stages(cs):                                  # Horner values fed into each L application (_hornerX order)
            out, st = cs[-1], []
            for c in reversed(cs[:-1]):
                st.append(out)
                out = h * self.Lap(out) + c
            return out, st
        r, sr = stages(cr)
        H, sH = stages(cH)
        y = r + H
        w1 = self.solve(G1, y, h)
        w2 = self.solve(G2, y, h)
        Phi = self._kern["polecomb"](w1, w2, C1, C2)
        d = Phi - u

        def dual(cs_dot, st, v, dl):
            od = cs_dot[-1] if cs_dot is not None else xp.zeros_like(u)
            K = len(st)
            for i in range(K):
                c_dot = cs_dot[K - 1 - i] if cs_dot is not None else None
                Lo = self.Lap(od)
                if dl:
                    Lo = Lo + self._dLv(u, v, st[i])
                od = h * Lo if c_dot is None else h * Lo + c_dot
            return od

        def A(v, dl=True):
            self.L, self.Lpoint = dd["L"], dd["Lpt"]     # L(u) for every application (a caller may have formed another)
            Jv = self.jvp(u, v, tn1)
            Jf_dot = self.hvp(u, v, fu, tn1) + self.jvp(u, Jv, tn1)
            cHd = self._comb([(EW1, Jv, h), ([0.0] + list(EW1), v, -1.0), (EWd, Jf_dot, h * h), ([0.0] + list(EWd), Jv, -h)])
            y_dot = dual(cHd, sH, v, dl)
            if dl:
                y_dot = y_dot + dual(None, sr, v, True)
                w1d = self.solve(G1, y_dot + (G1 * h) * self._dLv(u, v, w1), h)
                w2d = self.solve(G2, y_dot + (G2 * h) * self._dLv(u, v, w2), h)
            else:
                w1d = self.solve(G1, y_dot, h)
                w2d = self.solve(G2, y_dot, h)
            return v - self._kern["polecomb"](w1d, w2d, C1, C2)
        return Phi, d, A

    def newton_increment_full(self, S, h, u, rtol=1e-12):
        """the Newton increment x = (I - dPhi/du)^-1 d at u with the FULL Jacobian (L(u) differentiated; pass_map_full),
        by GMRES; returns (x, d, gmres info).  The frozen-L increment is newton_increment (kept as a switch)."""
        Phi, d, A = self.pass_map_full(S, h, u)
        x, gi = self.gmres(A, d, rtol)
        return x, d, gi

    def fixed_point_full_nk(self, S, h, u_start, tol=1e-12, maxit=12, rtol=1e-8):
        """the step's fixed point u* of G(u) = u - Phi_{L(u)}(u) (the step equation at history S and step h) by
        Newton-Krylov with the FULL Jacobian (pass_map_full: L(u) differentiated), from u_start, to
        |Phi(u) - u| <= tol (1 + |u|) in the scheme norm; independent of any Picard trajectory.  Returns (u*, info):
        converged, iterations, the final relative residual, the GMRES iterations per Newton step."""
        p = self.p
        u = u_start
        info = {"converged": False, "its": 0, "gmres": []}
        for it in range(int(maxit) + 1):
            Phi, d, A = self.pass_map_full(S, h, u)
            nd, nu = float(p.norm(d)), 1.0 + float(p.norm(u))
            info["res"] = nd / nu
            if not math.isfinite(nd):
                info["reason"] = "nonfinite residual"
                break
            if nd <= tol * nu:
                info["converged"] = True
                break
            if it == int(maxit):
                info["reason"] = "maxit"
                break
            x, gi = self.gmres(A, d, rtol)
            info["gmres"].append([int(gi.get("its", 0)), float(gi.get("rel", float("nan")))])
            if x is None or gi.get("status") in ("nonfinite", "nonfinite_rhs"):
                info["reason"] = "gmres %s" % gi.get("status")
                break
            u = u + x
            info["its"] = it + 1
        return u, info

    def fixed_point(self, S, h, u_start, tol=1e-12, maxit=80, newton_rate=0.7, rtol=1e-6):
        """the step's fixed point u* = Phi_{L(u*)}(u*) to |u - Phi(u)|_w <= tol (1 + |u|_w): Picard (L at the iterate)
        while it contracts faster than newton_rate, then Newton-Krylov on the same residual (the W-form tangent at the
        iterate, L re-formed at every iterate).  Returns (u*, info)."""
        p, xp = self.p, self.p.xp
        setup, G = self.hist_ops(S, h)
        u, nd_prev, mode, hist = u_start, None, "picard", []
        info = {"converged": False}
        for it in range(int(maxit)):
            dd = setup(u)
            g, fu = G(u, dd)
            nd = float(p.norm(g))
            nu = 1.0 + float(p.norm(u))
            hist.append([mode, nd / nu])
            if not math.isfinite(nd):
                info.update(reason="nonfinite residual")
                break
            if nd <= tol * nu:
                info.update(converged=True)
                break
            rate = nd / nd_prev if nd_prev else 0.0
            if mode == "picard" and it > 0 and rate > newton_rate:
                mode = "newton"
            if mode == "picard":
                u = u - g
            else:
                A = self.tangent(u, fu, S["t"] + h, h, HEM3["EW1"], HEM3["EWd"])
                x, gi = self.gmres(A, -1.0 * g, rtol)
                hist[-1].append(int(gi.get("its", 0)))
                if x is None or gi.get("status") in ("nonfinite", "nonfinite_rhs"):
                    info.update(reason="gmres %s" % gi.get("status"))
                    break
                u = u + x
            if not bool(xp.all(xp.isfinite(u))):
                info.update(reason="nonfinite iterate")
                break
            nd_prev = nd
        info.update(res=hist[-1][1] if hist else float("nan"), its=len(hist), hist=hist,
                    n_newton=sum(1 for x in hist if x[0] == "newton"))
        return u, info

    def _solve_from(self, uP, fb, st, Sd, setup, setup0, use, G, un, h, tn, tn1, theta):
        """1-D solve_from: L at the predictor (L_at pred / iterate / adaptive), then the pass loop; a failure there with
        no predictor fallback retries once with L(u_n) (the 1-D rule), else StepFail"""
        xp = self.p.xp
        if bool(xp.all(xp.isfinite(uP))):
            try:
                Sd[0] = setup(uP)
                return self._passes(uP, fb, st, Sd, setup, use, G, un, h, tn, tn1, theta)
            except _PredFallback:
                raise
            except _NoContract:
                if fb:
                    raise _PredFallback()
                Sd[0] = setup0()
                return self._passes(uP, fb, st, Sd, setup, use, G, un, h, tn, tn1, theta)
        Sd[0] = setup0()
        try:
            return self._passes(uP, fb, st, Sd, setup, use, G, un, h, tn, tn1, theta)
        except _NoContract:
            if fb:
                raise _PredFallback()
            raise

    def _passes(self, uP, fb_on_switch, st, Sd, setup, use, G, un, h, tn, tn1, theta, what="passes"):
        """the 1-D corrections loop (rhem3._step_core.corrections), with the 3-D 'predicted' Newton switch; newton
        'off': Picard only, StepFail when the measured rate exceeds picard_rate on `slow_passes` consecutive passes or at
        the pass cap above tolerance (both recorded in self.noncontract)"""
        p, xp, o = self.p, self.p.xp, self.o
        n = _size(uP)
        st["stop"].clear()
        if self.data_recorder is not None and st.get("pass_buf"):
            self.data_recorder.rejected(st["pass_buf"], "attempt superseded (%s)" % what)   # a rejected attempt's passes
        st["pass_buf"] = []
        st["hist"] = hist = []
        st["Lref_at"] = []                                   # (pass k, measured rate) of every slow-rate L refresh
        tmode = self.pass_tight is not None and self.record_passes is not None
        if tmode:
            st["tight_res"] = float("nan")
        e_prev = st["e_prev"]
        assert e_prev is not None and e_prev > 0.0, ("passes need the lagged estimate", e_prev)
        u = uP
        nu = 1.0 + p.norm(u)
        g = G(u)
        nd_prev = 0.0
        mode = "picard"
        refreshed = 0
        n_newton = 0
        picard_rate = o["picard_rate"]
        La = o["L_at"]
        noN = o["newton"] == "off"
        slow = 0
        st["refreshed"] = 0
        self._att = {"loop": what, "corr": hist, "fail_corr": None}
        for it in range(PASS_CAP):
            self.cnt.d["n_corr"] += 1
            rho_pred = None
            sw = False
            dup = None
            if mode == "picard":
                dup = -g
                ndp = p.norm(dup)
                self._V("scale", n)
                rho = (ndp / nd_prev if nd_prev > 0 else 0.0) if it > 0 else 0.0
                if noN:
                    if it > 0 and rho > picard_rate:
                        if tmode and nd_prev <= 1e3 * self.pass_tight * nu:
                            st["tight_res"] = nd_prev / nu
                            st["npass_step"] = it
                            return u
                        slow += 1
                        if slow >= int(o["slow_passes"]):
                            ev = {"t": float(tn1), "loop": what, "pass": it, "rate": float(rho),
                                  "rule": "rate > %g on %d consecutive passes" % (picard_rate, slow)}
                            self.noncontract.append(ev)
                            raise self._fail3("%s do not contract: %s (pass %d, rate %.3g)" % (what, ev["rule"], it, rho),
                                              dict(ev, k=it, mode=mode))
                    else:
                        slow = 0
                elif o["fallback"] == "predicted":
                    if ndp > 0.0:
                        self.cnt.d["n_rho"] += 1
                        with self.led.component("pass"):
                            rho_pred = W1_0 * h * p.norm(self.jvp(u, dup, tn1) - self.Lap(dup)) / ndp
                            self._V("axpy", n)
                    else:
                        rho_pred = 0.0
                    if not math.isfinite(rho_pred):
                        raise self._fail3("nonfinite rho at pass %d" % it, {"k": it, "mode": mode, "rho": rho_pred})
                    if rho_pred > PICARD_RATE_PRED:
                        mode = "newton"
                        self.cnt.d["n_switch"] += 1
                        sw = True
                elif rho > picard_rate:
                    if tmode and nd_prev <= 1e3 * self.pass_tight * nu:
                        st["tight_res"] = nd_prev / nu
                        st["npass_step"] = it
                        return u
                    if fb_on_switch and rho > max(picard_rate, 2.0 * st["crate_p"]):
                        raise _PredFallback()
                    if La in ("iterate", "adaptive") and refreshed < o["max_refresh"] and (ndp < nd_prev * 4 or refreshed == 0):
                        refreshed += 1
                        st.setdefault("Lref_at", []).append((int(it), float(rho)))
                        self.cnt.d["n_Lrefresh"] += 1
                        self.cnt.d["n_Lrefresh_pass"] += 1           # a slow-pass refresh of the formula's passes
                        # the REDUNDANT work of a slow-pass refresh (Sanaa 22 Oct, C_adj = Cmeas - C_start - C_refresh;
                        # the 1-D definition, HOI benchmark/main_plots_v3_adjusted.py:7-14 REFRESH_MULTISET: L formed
                        # again + the E^-1 set-up + r (setup), one G(u), dup = -g and its norm), all of it charged to the
                        # sticky component 'refresh' under the 1-D rules; same keys, only the component differs
                        with self.led.component("refresh", sticky=True) if o["rules"] == "1d" else _nullctx():
                            Sd[0] = setup(u)
                            g = G(u)
                            dup = -g
                            ndp = p.norm(dup)
                            self._V("scale", n)
                    elif not o["newton_switch"]:
                        raise _NoContract("corrections do not contract")
                    else:
                        mode = "newton"
                        self.cnt.d["n_switch"] += 1
                        sw = True
            corr = None
            sc = None
            q_in = float("nan")
            if mode == "picard":
                du = dup
                self.cnt.d["n_corr_func"] += 1
                self.cnt.d["n_pass"] += 1
                rate = min(1.0, st["crate_p"]) if it == 0 else (p.norm(du) / nd_prev if nd_prev > 0 else 1.0)
                q_unc = rate                                 # record only: the rate before any cap
                if self.pass_rules and it > 0:
                    dl = st["du_prev"]
                    rate = float(p.norm(dup - st["dup_prev"] + dl) / max(p.norm(dl), 1e-300))
                    q_unc = rate
                    rate = min(rate, 1.0)
                    self._V("axpy", n, 2)
                    st["q_meas"] = self._q_meas = rate
                if self.record_passes is not None:
                    st["pass_buf"].append(dict(t=float(tn), k=it, u=u, dup=dup, dup_prev=(None if it == 0 else st["dup_prev"]),
                                               rate=float(rate), t_pass0=time.perf_counter(),
                                               Lfresh=int(self.Lpoint is u), kappa=self.kappa(u),
                                               q_unc=float(q_unc), rho=float(ndp / nd_prev if (it > 0 and nd_prev > 0)
                                                                            else float("nan")),
                                               placeholder=int(it == 0 and not self._crate_measured)))
                if self.pass_net is not None and _is_g7_net(self.pass_net):
                    # the g7 port (ml3d/g7, spec NN2_3d_g7port_spec v3): the 1-D v3 pass net in the 1-D data lane, as
                    # HOI rhem3.py at dae72da6 lines 386-392: q = the secant on this pass, else the last measured secant
                    # (1e-3 before any); 23 channels incl. the 4 constants (no FiLM); c_k = s * net(x), s per field
                    g7f = _g7features()
                    net = self.pass_net
                    if net.meta.get("target_norm") is not None:      # NN2 v2 nets (q-free s): only via _nn2_corr
                        raise ValueError("a pass net with 'target_norm' (NN2 training v2) is not supported in this loop")
                    qin = rate if it > 0 else (st["q_meas"] if st["q_meas"] is not None else 1e-3)
                    q_in = max(float(qin), 1e-3)
                    kap = self.kappa(u)
                    dprev = None if it == 0 else st["dup_prev"]
                    x, sc = self._feat(lambda: g7f.pass_channels(dup, dprev, u, un, kap, self.fields.g, h, self.fields.dx,
                                                                 consts=net.meta.get("consts"), rate=qin, xp=xp),
                                       key="feat[pass_channels_g7]")
                    y = self._nn(net, x)
                    corr = _bcast(xp, sc, y) * y
                    du = dup + corr
                    st["net_corr"] = float(p.norm(corr))
                    self.cnt.d["n_MAC"] += int(net.meta["macs_per_point"]) * _cells(x)
                    self._V("scale", n)
                    self._V("axpy", n)
                elif self.pass_net is not None:
                    pass_channels = _features3d().pass_channels      # local name = the builder's: ledger key feat[pass_channels]
                    net = self.pass_net
                    qin = rate if it > 0 else (st["q_meas"] if st["q_meas"] is not None else 1e-3)
                    q_in = max(float(qin), 1e-3)
                    kap, spd = self.kappa(u), self.speed(u)
                    dprev = None if it == 0 else st["dup_prev"]
                    x, c, sc = self._feat(lambda: pass_channels(dup, dprev, u, un, kap, spd, h, self.fields.dx,
                                                                   consts=net.meta.get("consts"), rate=qin, xp=xp),
                                            key="feat[pass_channels]")
                    y = self._nn(net, x, c)
                    if self.record_passes is not None and st["pass_buf"]:
                        st["pass_buf"][-1]["vel"] = spd          # the speed the net was fed (at the iterate)
                    corr = _bcast(xp, sc, y) * y
                    du = dup + corr
                    st["net_corr"] = float(p.norm(corr))
                    self.cnt.d["n_MAC"] += int(net.meta["macs_per_point"]) * _cells(x)
                    self._V("scale", n)
                    self._V("axpy", n)
                st["dup_prev"] = dup
                gi = None
            else:
                n_newton += 1
                if n_newton > R2.NEWTON_MAX:
                    raise self._fail3("no convergence in %d Newton corrections" % R2.NEWTON_MAX,
                                      {"k": it, "mode": "cap_reached", "cap": R2.NEWTON_MAX})
                with self.led.component("newton"):
                    fu_ = G.Fbox[0] if G.Fbox[0] is not None else self.f(u, tn1)
                    A = self.tangent(u, fu_, tn1, h, HEM3["EW1"], HEM3["EWd"])
                    du, gi = self.gmres(A, -g, 1e-9)
                if gi["status"] in ("stagnation", "nonfinite", "nonfinite_rhs"):
                    raise self._fail3("gmres %s at pass %d (rel %.3g)" % (gi["status"], it, gi["rel"]),
                                      {"k": it, "mode": mode, "gmres_its": gi["its"], "gmres_rel": gi["rel"],
                                       "gmres_status": gi["status"], "switch": sw})
                self.cnt.d["n_corr_newton"] += 1
                rate = min(1.0, st["crate"]) if it == 0 else (p.norm(du) / nd_prev if nd_prev > 0 else 1.0)
            u = u + du
            self._last_iter = u                              # reference only (no copy): the failure dump's bad state
            nd = p.norm(du)
            self._V("axpy", n)
            self._V("vop", n)
            if mode == "picard":
                st["du_prev"] = du
            if self.trace is not None:
                self.trace.append((float(tn), it, mode, float(rate), float(nd), float(theta * e_prev), refreshed))
            srate = rate
            fac = stop_factor(srate, o["stop_bound"])
            v3r = mode == "picard" and self.pass_rules
            nd_t = ndp if v3r else nd
            bound = fac * nd_t
            if v3r:
                bound += st["net_corr"]
            if self.record_passes is not None and mode == "picard" and st["pass_buf"] and "t_pass0" in st["pass_buf"][-1]:
                xz = xp.zeros_like(du)
                st["pass_buf"][-1].update(delta=du, corr=(xz if corr is None else corr), scale=(0.0 if sc is None else sc),
                                          bound=float(bound),
                                          thr=float(theta * e_prev), refreshed=int(refreshed),
                                          t_pass=time.perf_counter() - st["pass_buf"][-1].pop("t_pass0"), q_in=float(q_in))
            hist.append({"k": it, "mode": mode, "rho": rho_pred, "rho_meas": None if mode != "picard" else
                         (ndp / nd_prev if (it > 0 and nd_prev > 0) else 0.0), "du": nd, "rate": rate,
                         "gmres_its": gi["its"] if gi else 0, "switch": sw, "bound": bound,
                         "thr": float(theta * e_prev)})
            if it == 0:
                st["stop"]["rate0"] = float(srate)
                st["stop"]["nd1"] = float(nd)
            if it == 1:
                if mode == "picard":
                    st["crate_p"] = max(0.3 * st["crate_p"], rate)
                    self._crate_measured = True
                else:
                    st["crate"] = max(0.3 * st["crate"], rate)
            if not bool(xp.all(xp.isfinite(u))):
                raise self._fail3("corrections diverged at pass %d" % it, {"k": it, "mode": mode})
            if o["check_admissible"] and not p.admissible(u):
                raise self._fail3("inadmissible iterate at pass %d (%s)" % (it, mode), {"k": it, "mode": mode, "du": nd})
            tight = self.pass_tight
            if tmode:
                if nd <= tight * nu or it >= 58:
                    st["tight_res"] = nd / nu
                    st["npass_step"] = it + 1
                    st["refreshed"] = refreshed
                    st["stop"]["kind"] = "pass_tight"
                    return u
            elif bound <= theta * e_prev or nd_t <= o["newton_tol"] * nu:
                st["stop"].update(kind="theta" if bound <= theta * e_prev else "tight_abs", npass=it + 1,
                                  e_prev_used=float(e_prev), rate_stop=float(srate), stop_fac=float(fac))
                st["npass_step"] = it + 1
                st["refreshed"] = refreshed
                return u
            if mode == "picard" and (La == "iterate" or (La == "adaptive" and rate > o["refresh_rate"])):
                Sd[0] = setup(u)
            nd_prev = nd_t
            g = G(u)
        st["npass_step"] = PASS_CAP
        st["refreshed"] = refreshed
        st["stop"]["kind"] = "cap"
        if noN:
            self.noncontract.append({"t": float(tn1), "loop": what, "pass": PASS_CAP, "rate": float("nan"),
                                     "rule": "%d passes above tolerance" % PASS_CAP})
        if o["cap_action"] == "accept" and not noN:
            return u
        raise self._fail3("no convergence in %d passes" % PASS_CAP, {"k": None, "mode": "cap_reached", "cap": PASS_CAP})

    # ------------------------------------------------------------------------------------------- start without Newton
    def _picard_tight(self, uP, t1, dt, W1, Wd, rterms_fn, what):
        """a start solve WITHOUT Newton: Picard passes u <- u - G(u) (N-form residual of the given member), L re-formed at
        the current iterate before every pass, to |d| <= 1e-9 (1 + |u^P|); StepFail when the measured rate exceeds
        picard_rate on `slow_passes` consecutive passes or after PASS_CAP passes (recorded in self.noncontract).
        rterms_fn(): the member's right side terms at the CURRENT L (they depend on L through N = f - L u)."""
        p, o = self.p, self.o
        u = uP
        nu = 1.0 + p.norm(uP)
        nd_prev, slow = 0.0, 0
        hist = []
        self._att = {"loop": what, "corr": hist, "fail_corr": None}
        for k in range(PASS_CAP):
            self.setL(u)                                 # L at the current iterate, once per pass
            r = self.horner(rterms_fn(), dt)
            G, _ = self.resid(u, t1, dt, r, W1, Wd)
            d = -1.0 * G
            nd = p.norm(d)
            rate = nd / nd_prev if (k > 0 and nd_prev > 0) else 0.0
            if k > 0 and rate > o["picard_rate"]:
                slow += 1
                if slow >= int(o["slow_passes"]):
                    ev = {"t": float(t1), "loop": what, "pass": k, "rate": float(rate),
                          "rule": "rate > %g on %d consecutive passes" % (o["picard_rate"], slow)}
                    self.noncontract.append(ev)
                    raise self._fail("%s does not contract: %s (pass %d, rate %.3g)" % (what, ev["rule"], k, rate),
                                     dict(ev, k=k, mode="picard"))
            else:
                slow = 0
            u = u + d
            self.cnt.d["n_corr"] += 1
            self.cnt.d["n_corr_func"] += 1
            self.cnt.d["n_pass"] += 1
            hist.append({"k": k, "mode": "picard", "du": nd, "rate": rate, "gmres_its": 0})
            if not bool(p.xp.all(p.xp.isfinite(u))):
                raise self._fail("%s diverged at pass %d" % (what, k), {"k": k, "mode": "picard"})
            if not p.admissible(u):
                raise self._fail("%s: inadmissible iterate at pass %d" % (what, k), {"k": k, "mode": "picard", "du": nd})
            if nd <= TIGHT * nu:
                return u, {"corr": hist, "stop": "tight_picard"}
            nd_prev = nd
        ev = {"t": float(t1), "loop": what, "pass": PASS_CAP, "rate": float("nan"),
              "rule": "%d passes above tolerance" % PASS_CAP}
        self.noncontract.append(ev)
        raise self._fail("%s: %s" % (what, ev["rule"]), dict(ev, k=None, mode="cap_reached"))

    def _member_picard(self, u0, t0, dt, f0=None, Jf0=None):
        """one step of the two-step package's one-step member (its coefficients S_*, E3 denominator), solved WITHOUT
        Newton (the 1-D _one_step_solve 'production' path without start_newton): predictor = rhem2.start's family
        predictor at L(u0) (admissible, else u0), then _picard_tight"""
        C, p = R2.C, self.p
        s0, t0w = self.cnt.snap(), time.perf_counter()
        t1 = t0 + dt
        if f0 is None:
            f0 = self.f(u0, t0)
            Jf0 = self.jvp(u0, f0, t0) + p.ft(u0, t0)
        self.setL(u0)
        N0, Nd0 = f0 - self.Lap(u0), Jf0 - self.Lap(f0)
        uP = self.weighted([(C["S_P"], 1.0, u0), (C["S_W0"], dt, N0), (C["S_Wd0"], dt * dt, Nd0),
                            (C["S_W1"], dt, N0 + dt * Nd0), (C["S_Wd1"], dt * dt, Nd0)], dt)
        guard = "family_predictor"
        if not p.admissible(uP):
            uP, guard = u0, "u0"

        def rterms():
            return [(C["S_P"], 1.0, u0), (C["S_W0"], dt, f0 - self.Lap(u0)), (C["S_Wd0"], dt * dt, Jf0 - self.Lap(f0))]
        try:
            u1, info = self._picard_tight(uP, t1, dt, C["S_W1"], C["S_Wd1"], rterms, "start one-step member")
        except StepFail as ex:
            self._attempt_record(ex, s0, t0w, {"kind": "start_one_step", "t": t1, "t_from": t0, "dt": dt, "tight": True,
                                               "start": "one-step", "guard": guard, "newton": "off"})
            raise
        self._att = None
        f1 = self.f(u1, t1)
        Jf1 = self.jvp(u1, f1, t1) + p.ft(u1, t1)
        rec = {"t": t1, "dt": dt, "guard": guard, "tight": True, "start": "one-step", "e_est": None, "newton": info,
               "n_corr_step": len(info["corr"]), "status": "accepted", "kind": "start_one_step", "t_from": t0,
               "wall_s": time.perf_counter() - t0w, "solver": "picard (newton off)"}
        rec.update(self.cnt.diff(s0))
        S = {"u": u1, "um": u0, "f": f1, "fm": f0, "Jf": Jf1, "t": t1, "e_prev": None, "crate": 1.0, "crate_p": 1.0}
        return S, rec

    def _two_step_picard(self, S, dt):
        """the tight two-step step of the start (rhem2.step's predictor and guard, E3 coefficients), solved WITHOUT
        Newton by _picard_tight"""
        C, p = R2.C, self.p
        s0, t0w = self.cnt.snap(), time.perf_counter()
        un, um, fn, fm, Jfn, t = S["u"], S["um"], S["f"], S["fm"], S["Jf"], S["t"]
        t1 = t + dt
        self.setL(un)
        Nn, Nm, Ndn = fn - self.Lap(un), fm - self.Lap(um), Jfn - self.Lap(fn)
        rterms0 = [(C["P"], 1.0, un), (C["EW0"], dt, Nn), (C["EWm"], dt, Nm)]
        NP = Nm + 2.0 * dt * Ndn
        hNP = 2.0 * Nm - 2.0 * Nn + 3.0 * dt * Ndn
        uP = self.weighted(rterms0 + [(C["EW1"], dt, NP), (C["EWd"], dt, hNP)], dt)
        guard = "hermite"
        lim = 3.0 * p.norm(un - um) + 0.5 * p.norm(un)
        if not p.admissible(uP) or not (p.norm(uP - un) <= lim):
            ul = 2.0 * un - um
            uP, guard = (ul, "linear") if p.admissible(ul) else (un, "u_n")

        def rterms():
            return [(C["P"], 1.0, un), (C["EW0"], dt, fn - self.Lap(un)), (C["EWm"], dt, fm - self.Lap(um))]
        try:
            u1, info = self._picard_tight(uP, t1, dt, C["EW1"], C["EWd"], rterms, "start two-step step")
        except StepFail as ex:
            self._attempt_record(ex, s0, t0w, {"kind": "two_step", "t": t1, "t_from": t, "dt": dt, "tight": True,
                                               "guard": guard, "newton": "off"})
            raise
        self._att = None
        f1 = self.f(u1, t1)
        Jf1 = self.jvp(u1, f1, t1) + p.ft(u1, t1)
        rec = {"t": t1, "dt": dt, "guard": guard, "tight": True, "status": "accepted", "kind": "two_step", "t_from": t,
               "newton": info, "n_corr_step": len(info["corr"]), "wall_s": time.perf_counter() - t0w,
               "solver": "picard (newton off)"}
        rec.update(self.cnt.diff(s0))
        S2 = {"u": u1, "um": un, "f": f1, "fm": fn, "Jf": Jf1, "t": t1, "e_prev": None, "crate": 1.0, "crate_p": 1.0}
        return S2, rec

    def _start_rule_picard(self, rule, u0, t0, dt):
        """the start rules ('half2' | 'onestep' | 'ramp<K>') with every member solved WITHOUT Newton; then the tight
        two-step step; returns (S1 at t0 + dt, S2 at t0 + 2 dt, records)"""
        recs = []
        if rule == "onestep":
            sizes = [dt]
        elif rule == "half2":
            sizes = [0.5 * dt, 0.5 * dt]
        else:
            K = int(rule[4:])
            h = dt / 2.0 ** K
            sizes = [h] + [h * 2.0 ** k for k in range(K)]
        S, f0 = None, None
        try:
            for i, sz in enumerate(sizes):
                if S is None:
                    S, rk = self._member_picard(u0, t0, sz)
                    f0 = S["fm"]
                else:
                    S, rk = self._member_picard(S["u"], S["t"], sz, f0=S["f"], Jf0=S["Jf"])
                rk["start_rule"], rk["start_part"] = rule, "one-step member %d of %d (size dt/%g)" % (i + 1, len(sizes),
                                                                                                    dt / sz)
                recs.append(rk)
            S1 = dict(S)
            S1.update(um=u0, fm=f0, t=t0 + dt, e_prev=None, crate=1.0, crate_p=1.0)
            S2, r2 = self._two_step_picard(S1, dt)
        except StepFail as ex:
            disc = []
            for r_ in recs:
                r_ = dict(r_)
                r_.update(status="discarded_substep", discarded_by=str(ex))
                disc.append(r_)
            ex.records[:0] = disc
            raise
        r2["start_rule"], r2["start_part"] = rule, "two-step tight step to t0 + 2 dt"
        return S1, S2, recs + [r2]

    # ------------------------------------------------------------------------------------------- start (three levels)
    def start_rule3(self, rule, u0, t0, dt):
        """two levels by the two-step package's start rule ('half2' | 'ramp<K>' | 'onestep', E3 denominator), one tight
        two-step step to t0 + 2 dt, then the three-level state (u_{n-2} = u0).  Returns (S at t0 + 2 dt, records)."""
        assert rule == "half2" or rule == "onestep" or (rule.startswith("ramp") and rule[4:].isdigit()), \
            ("three-step start rules: half2 | onestep | ramp<K>", rule)
        self._den = "E3"
        if self.o["newton"] == "off":                     # every start solve by Picard (no Newton anywhere)
            try:
                with self.led.component("start", sticky=True):
                    S1, S2, recs = self._start_rule_picard(rule, u0, t0, dt)
            finally:
                self._den = "Q23"
            S = {"u": S2["u"], "um": S2["um"], "uq": u0, "f": S2["f"], "fm": S2["fm"], "fq": S1["fm"], "Jf": S2["Jf"],
                 "t": t0 + 2.0 * dt, "e_prev": None, "crate": 1.0, "crate_p": 1.0}
            return S, recs
        try:
            with self.led.component("start", sticky=True):
                S1, recs = R2.RHEM2.start_rule(self, rule, u0, t0, dt)
                try:
                    S2, r2 = R2.RHEM2.step(self, S1, dt, tight=True)
                except StepFail as ex:
                    if ex.records:
                        ex.records[-1]["start_rule"], ex.records[-1]["start_part"] = rule, "two-step tight step to t0 + 2 dt"
                    disc = []
                    for r_ in recs:
                        r_ = dict(r_)
                        r_.update(status="discarded_substep", discarded_by=str(ex))
                        disc.append(r_)
                    ex.records[:0] = disc
                    raise
        finally:
            self._den = "Q23"
        r2["start_rule"], r2["start_part"] = rule, "two-step tight step to t0 + 2 dt"
        recs = list(recs) + [r2]
        S = {"u": S2["u"], "um": S2["um"], "uq": u0, "f": S2["f"], "fm": S2["fm"], "fq": S1["fm"], "Jf": S2["Jf"],
             "t": t0 + 2.0 * dt, "e_prev": None, "crate": S2.get("crate", 1.0), "crate_p": 1.0}
        return S, recs

    def exact_history(self, u0, u1, u2, t0, dt):
        """the 'exact' start: three given levels at t0, t0 + dt, t0 + 2 dt (f and J f + f_t evaluated, counted)"""
        with self.led.component("start", sticky=True):
            f0, f1, f2 = self.f(u0, t0), self.f(u1, t0 + dt), self.f(u2, t0 + 2.0 * dt)
            Jf2 = self.jvp(u2, f2, t0 + 2.0 * dt) + self.ft(u2, t0 + 2.0 * dt)
        S = {"u": u2, "um": u1, "uq": u0, "f": f2, "fm": f1, "fq": f0, "Jf": Jf2, "t": t0 + 2.0 * dt, "e_prev": None,
             "crate": 1.0, "crate_p": 1.0}
        return S, [{"start": "exact (given history)", "t": t0 + 2.0 * dt, "status": "accepted"}]


def _ckeys(d):
    return {"%s|%s" % ck: n for ck, n in sorted(d.items())}


def _cells(x):
    s = getattr(x, "shape", ())
    out = 1
    for v in s[1:]:
        out *= int(v)
    return out


def _bcast(xp, s, y):
    """per-field scale (5,) broadcast against a (5, N, N, N) field"""
    s = xp.asarray(s)
    return s.reshape((s.shape[0],) + (1,) * (len(getattr(y, "shape", ())) - 1)) if s.ndim == 1 else s


_F3 = [None]
_N12 = [None]


def _nn12():
    if _N12[0] is None:
        from ml3d import nn12
        _N12[0] = nn12
    return _N12[0]


def _features3d():
    if _F3[0] is None:
        from ml3d import features3d
        _F3[0] = features3d
    return _F3[0]


_G7F = [None]
G7_FEATURES_VERSION = "A-N.2-g7port-3d"          # = ml3d/g7/features.FEATURES_VERSION (asserted on first use)


def _is_v21_net(net):
    """an NN2 training v2.1 pass net (g7 features + a q-free 'target_norm' in its manifest): fed and gated only on a
    clean q (the secant of two passes under the SAME L); on a pass right after an L refresh (or pass 0) it is not
    applied, as it never saw such passes in training (spec NN2_RETRAIN_V2p1 items 3-4).  Older nets: False."""
    return _is_g7_net(net) and net.meta.get("target_norm") is not None


def v21_cross_l(k, fresh, fresh_prev):
    """NN2 v2.1 clean-q rule (fix of 9 Nov, Sanaa): True when pass k and pass k-1 are NOT two passes of one map, i.e.
    the secant |d_k| / |d_(k-1)| is not a clean rate.  Pass 0: no secant (True).  L not re-formed at pass k: the same L
    as pass k-1 (one frozen map Phi(.; L)): clean.  L re-formed at pass k's iterate: clean ONLY when pass k-1's L was
    ALSO re-formed at its own iterate and k >= 2 -- both are passes of the one map Psi(u) = Phi(u; L(u)) (g10p / L at
    the iterate every pass); after a frozen-L pass it is a true frozen -> re-formed switch (cross-L).  Pass 1 stays
    excluded (pass-0 -> 1 ratio: no decisions, no records).  ONE rule for run time and the trainer (n2v2_data.clean_q)."""
    if int(k) < 1:
        return True
    if not fresh:
        return False
    return not (int(k) >= 2 and bool(fresh_prev))


def _is_g7_net(net):
    """a pass net of the g7 port (ml3d/g7/models.Net): its manifest names the g7 features"""
    meta = getattr(net, "meta", None)
    return isinstance(meta, dict) and meta.get("features_version") == G7_FEATURES_VERSION


def _g7features():
    if _G7F[0] is None:
        from ml3d.g7 import features as g7f
        assert g7f.FEATURES_VERSION == G7_FEATURES_VERSION, (g7f.FEATURES_VERSION, G7_FEATURES_VERSION)
        _G7F[0] = g7f
    return _G7F[0]


def build(prob, **kw):
    return RHEM3(prob, **kw)
