"""s8_herm31new.py -- the NEW HERM(3,1) of Section 8 (Sanaa, 28 Dec 2026; HERM_partI_section8_spec_20261228/
NEW_HERM31_AND_STARTUP_AS_PASTED.md, verbatim there): the locked hermLOCKED (integrators/sanaa/hermlocked.py, commit 7131a955,
NOT edited) with ONE change, in the fallback pieces only, behind the switch 'piece_exit' (default False = the locked scheme):

  In every fallback piece, after iteration k >= 2, if the piece stop test min(1, q_k) |d_k| <= tol_p (1 + |u^(0)|) does not
  hold, the exit test of the full step is applied:  j_k = ceil( ln(|d_k| / T_k) / ln(1 / q_k) ),  T_k = tol_p (1 + |u^(0)|) /
  min(1, q_k)  (the largest update the piece stop test accepts),  j_k = inf when q_k >= 1;  the piece is rejected when
  k + j_k > B, B = the budget of the full step (19).  A rejected piece is a failed piece (RuntimeError -> _one_step halves it
  again, down to dt/32; at dt/32 the run stops as failed).  The present failure tests of the pieces stay (q_k > 0.98 after three
  re-formations, 60 iterations, non-finite iterate); the full step, the start-up ramp and every tolerance are unchanged.
  k is the pass index 'it' of the piece loop, the same index the full-step exit rule uses (hermlocked: exit from it = 2).
  j_k = hermlocked.exit_passes_needed(|d_k|, q_k, T_k) (the locked full-step helper: |d| <= T -> 0, q >= 1 -> inf, q <= 0 -> 1).
  'Removal of unnecessary iterations' is NOT implemented (not defined yet).

HOW (additive): RHEM3HermLockedS8 subclasses hermlocked.RHEM3HermLocked; the ONLY overridden scheme method is _one_step_solve,
copied verbatim from hermlocked.py lines 866-944 with exactly two marked lines: '# s8[import]' (the relative import written
absolute, same object) and '# s8[piece_exit]' (the inserted test, a no-op unless the switch is on AND the solve is a fallback
piece AND the pass is a Picard pass). _one_step is wrapped record-only (it stores t0, h for the log, then calls the locked
_one_step). test_s8.py checks the copy against the locked source line by line.
Records (per run): n_piece_exit_tests, n_piece_exit_rejects, piece_exit_log (k, |d_k|, q_k, T_k, j_k, t0, h of the piece)."""
import math
import numpy as np
from HighOrderIntegration.integrators.sanaa import hermlocked as H
from HighOrderIntegration.integrators.sanaa.hermlocked import (RHEM3HermLocked, START_TOL_LOCKED, PIECE_TOL_SWITCH, _V, _polymat,
                                                               newton, LG)

# hl_records.HLRecorder looks up exit_rejects / BUDGET in the module of the scheme's class (sys.modules[type(s).__module__]); the
# locked ones, re-exported unchanged (record only: the recorder evaluates the pure exit rule of the FULL step on every exit test)
exit_rejects = H.exit_rejects
BUDGET = H.BUDGET
NAME = 'HERM31new'
PIECE_EXIT_MSG = 'piece exit rule'
COPIED_FROM = ('integrators/sanaa/hermlocked.py', 866, 944)


class RHEM3HermLockedS8(RHEM3HermLocked):
    """hermLOCKED + the Section-8 piece exit test behind piece_exit (default False). Name starts with RHEM (evaluate traces RHEM*)."""
    def __init__(self, problem, flags=None, piece_exit=False, **kw):
        RHEM3HermLocked.__init__(self, problem, flags=flags, **kw)
        if not isinstance(piece_exit, bool): raise ValueError(f'piece_exit must be a bool, got {piece_exit!r}')
        self.s8_piece_exit = piece_exit
        self.n_piece_exit_tests = 0; self.n_piece_exit_rejects = 0; self.piece_exit_log = []
        self.s8_fallback_failures = []      # record only: every fallback chain that failed at the deepest piece (dt/32), with its cause
        self.hl_tags = dict(self.hl_tags, s8_piece_exit=piece_exit)

    def _s8_piece_exit_test(self, it, nd, rate, tol, nu):
        """the new piece exit test (k = it >= 2): reject -> RuntimeError (= a failed piece: halved by _one_step)"""
        if it < H.EXIT_FROM_K: return
        q = float(rate); qm = min(1.0, q)
        T = math.inf if qm <= 0.0 else float(tol) * float(nu) / qm
        j = H.exit_passes_needed(nd, q, T)
        self.n_piece_exit_tests += 1
        if it + j > self.hl_budget:
            self.n_piece_exit_rejects += 1
            self.piece_exit_log.append(dict(k=int(it), nd=float(nd), q=q, T=float(T), j=(None if j == math.inf else int(j)),
                                            budget=int(self.hl_budget), t0=getattr(self, '_s8_piece_t0', None), h=getattr(self, '_s8_piece_h', None)))
            raise RuntimeError(f'{PIECE_EXIT_MSG}: pass {it}, |d| {float(nd):.3e}, q {q:.4f}, T {float(T):.3e}, j {j} -> k + j > {self.hl_budget}')

    def _one_step(self, u0, t0, h, prev=None, depth=0):
        """record only: the (t0, h) of the solve in progress, for piece_exit_log; then the locked _one_step unchanged.
        A fallback chain fails only when its deepest piece (depth 4 = dt/32) fails; the locked _one_step then re-raises THAT piece's
        error up the chain. At depth 0 the cause is recorded (by_piece_exit: the dt/32 piece was rejected by the piece exit test
        alone, i.e. none of the existing piece failure tests fired on it) and the error is re-raised unchanged."""
        self._s8_piece_t0 = float(t0); self._s8_piece_h = float(h)
        try:
            return RHEM3HermLocked._one_step(self, u0, t0, h, prev=prev, depth=depth)
        except (RuntimeError, ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
            if depth == 0 and self._in_fb:
                self.s8_fallback_failures.append(dict(t0=float(t0), h=float(h), by_piece_exit=str(e).startswith(PIECE_EXIT_MSG),
                                                      reason=f'{type(e).__name__}: {str(e)[:160]}'))
            raise

    # ---- copied verbatim: hermlocked.py lines 866-944 RHEM3HermLocked._one_step_solve; edits marked '# s8[...]' ----
    def _one_step_solve(self, u0, t0, h, prev=None):
        """One step of the one-step member (Padé (2,2) Hermite-Obreschkoff form, same E) from (t0, u0): used by the
        practical start (ramp) and by the substep fallback. Solver 'production' (default): functional corrections with
        the observed-rate test, L refreshed at the iterate on non-contraction (quasi-Newton), then Newton-GMRES with the
        exact tangent action (matrix-free, counted per Krylov vector) — never a dense Jacobian. Stop on the update:
        rate * |du| <= start_tol * (1 + |u|). Solver 'newton': the old damped dense Newton (n tangents per iteration)."""
        m = self._one_step_map(u0, t0, h); EW1_, EWd1, t1, f0, Ndf0 = (m[k] for k in ('EW1_', 'EWd1', 't1', 'f0', 'Ndf0'))
        setup, G_, S, Fbox = m['setup'], m['G_'], m['S'], m['Fbox']
        S[0] = setup(self._L(u0))
        rr = self.opts.get('ramp_recorder')      # record only (27 Oct, campaign nn2_1d_g7rec; default None = no call, arithmetic unchanged)
        if rr is not None: rr.ramp_begin(u0, t0, h)
        def G(u):
            with LG.component('pass'): return G_(u)
        def Jg(u):
            L, Einv = S[0]['L'], S[0]['Einv']
            X = h * L; I = self._eye(); J = self._jac(u, t1); JmL = J - L
            return I - Einv.mat @ (h * (_polymat(EW1_, X) @ JmL) + h * h * (_polymat(EWd1, X) @ (JmL @ J)))
        def jmv(u, v):
            L, Xv, Einv = S[0]['L'], S[0]['Xv'], S[0]['Einv']
            Jv = self._jvp(u, v, t1); Ndv = self._jvp(u, Jv, t1) - self._Lv(L, Jv)
            if hasattr(self.p, 'hvp'):
                f0_ = Fbox[0] if Fbox[0] is not None else self._f(u, t1); self.c.nJ += 1; Ndv = Ndv + self.p.hvp(u, v, f0_, t1); _V('axpy', v.size)
            _V('axpy', v.size, 3)                               # Ndv; J v - L v; v - E^-1(.)
            return v - Einv.apply(self._horner(Xv, self._comb([(EW1_, Jv - self._Lv(L, v), h), (EWd1, Ndv, h * h)])))
        sg = self.opts.get('start_guess', 'auto')
        if sg == 'auto':   # Taylor-2 unless its second-order term is not small against the first (a stiff transient: the explicit series overshoots) -> rational guess
            sg = 'taylor2' if np.linalg.norm(0.5 * h * h * Ndf0) <= 0.2 * np.linalg.norm(h * f0) + 1e-12 * (1.0 + np.linalg.norm(u0)) else 'rational'
            _V('scale', u0.size, 2); _V('norm', u0.size, 3)
        if sg == 'rational':
            # the one-step member with the old-level N, Ndot in place of the new ones (one action): exact for constant N, and the
            # stiff part goes through E^-1 P (no explicit-Taylor overshoot on a stiff transient)
            d = S[0]; _V('axpy', u0.size)
            uP = d['Einv'].apply(d['r'] + self._horner(d['Xv'], self._comb([(EW1_, f0, h), ([0.0] + list(EW1_), u0, -1.0), (EWd1, Ndf0, h * h), ([0.0] + list(EWd1), f0, -h)])))
        elif sg == 'euler': uP = u0 + h * f0; _V('axpy', u0.size)
        else: uP = u0 + h * f0 + 0.5 * h * h * Ndf0; _V('axpy', u0.size, 2)                    # Taylor-2 guess: u_tt = Jf + f_t is already in hand
        if prev is not None and sg in ('hermite', 'quartic'):
            # extrapolation through the previous level too: quartic through (u_p, f_p) at t_p and (u_0, f_0, u_tt0) at t_0 (unequal spacing)
            tp, up = prev; fp = self._fval(up, tp); H = t0 - tp; se = 1.0 + h / H
            A = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 1, 1, 1, 1], [0, 1, 2, 3, 4], [0, 0, 2, 6, 12]], dtype=float)   # p(0), p'(0), p(1), p'(1), p''(1) in s = (t - t_p)/H
            if sg == 'hermite': A = A[:4, :4]; rhs = [up, H * fp, u0, H * f0]; pw = se ** np.arange(4)
            else: rhs = [up, H * fp, u0, H * f0, H * H * Ndf0]; pw = se ** np.arange(5)
            w = np.linalg.solve(A.T, pw)                                   # weights of the extrapolation value on the data
            uP = sum(wi * ri for wi, ri in zip(w, rhs)); _V('axpy', u0.size, len(rhs))
        with LG.atomic('admissible'): uP = self._guess(uP, u0)
        if self.opts.get('start_solver', 'production') == 'newton':      # the old damped dense Newton (n tangents per iteration)
            return newton(G, Jg, uP, self.lin, tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=None, jmv=jmv, chord_at=None)[0]
        tol = (START_TOL_LOCKED if self.hl_flags['start_tol'] else self.opts.get('start_tol', 1e-7)) if not self._in_fb else (PIECE_TOL_SWITCH if self.hl_flags['piece_tol'] else self.opts.get('start_tol', 1e-7))   # hermLOCKED[start_tol] ramp 3e-10; [piece_tol] switch (not in the lock): pieces 1e-7 -> 3e-10 (start_tol is refused: = PIECE_TOL)
        picard_rate = self.opts.get('picard_rate', 0.5); max_refresh = self.opts.get('start_max_refresh', 3)   # hermLOCKED[start_tol]: the rest of the original line, unchanged
        refresh_rate = self.opts.get('start_refresh_rate', 0.2); refresh_first = self.opts.get('start_refresh_first', True)
        if not hasattr(self, '_kry'):
            from HighOrderIntegration.integrators.linear.solvers import KrylovRational   # s8[import]: absolute form of the same import
            self._kry = self.lin if isinstance(self.lin, KrylovRational) else KrylovRational(self.c, rtol=1e-6, restart=40, maxiter=2)   # bounded effort: at most 80 Krylov vectors per Newton solve
        u = uP.copy(); nu = 1.0 + np.linalg.norm(u); _V('vop', u.size); _V('norm', u.size); g = G(u); nd_prev = 0.0; mode = 'picard'; refreshed = 0; want_refresh = False; stalls = 0
        for it in range(60):
            self.c.nnewton += 1
            if mode == 'picard':
                du = -g; nd = np.linalg.norm(du); rate = nd / nd_prev if it > 0 and nd_prev > 0 else 1.0     # no contraction evidence yet at it = 0
                _V('scale', u.size); _V('norm', u.size)
                if rr is not None: rr.ramp_pass(it, u, du, refreshed)      # record only: the pass as this solve saw it (copies; never counted)
                if it > 0 and rate > picard_rate and refreshed >= max_refresh:
                    if not self.opts.get('start_newton', False): raise RuntimeError('start: functional corrections do not contract')   # -> the substep is halved
                    mode = 'newton'; self.c.nswitch += 1
                elif refreshed < max_refresh and ((it > 0 and rate > refresh_rate) or (it == 0 and refresh_first)):
                    want_refresh = True                 # quasi-Newton: L is stale on this transient -> refresh it at the iterate before the next G
                else: self.c.npicard += 1
            if mode == 'newton':
                try: du = self._kry.newton_solve(G, None, u, g, None, jmv, None)
                except RuntimeError: raise RuntimeError('start: Newton-GMRES failed')      # the caller halves the substep
                nd = np.linalg.norm(du); rate = nd / nd_prev if it > 0 and nd_prev > 0 else 1.0; _V('norm', u.size)
                stalls = stalls + 1 if (nd_prev > 0 and nd > 0.9 * nd_prev) else 0
                if stalls >= 3: raise RuntimeError('start: Newton stalled')
            u = u + du; _V('axpy', u.size); _V('vop', u.size)
            if not np.all(np.isfinite(u)): raise RuntimeError('start corrections diverged')
            if min(1.0, rate) * nd <= tol * nu:
                if rr is not None: rr.ramp_end(u)
                return u
            if self.s8_piece_exit and self._in_fb and mode == 'picard': self._s8_piece_exit_test(it, nd, rate, tol, nu)   # s8[piece_exit]: the new HERM(3,1) piece exit test (pieces only; the switch is off by default)
            if want_refresh: refreshed += 1; self.c.nLrefresh += 1; S[0] = setup(self._L(u)); want_refresh = False
            nd_prev = nd; g = G(u)
        raise RuntimeError('start corrections did not converge in 60 iterations')

def make_herm31new(p, flags=None, piece_exit=True, **kw):
    """the NEW HERM(3,1) (switch ON); flags as hermlocked (default FLAGS_LOCKED; piece_tol / budget as tested switches)"""
    return RHEM3HermLockedS8(p, flags=flags, piece_exit=piece_exit, **kw)


def build_scheme(eq, piece_tol=False, budget=19, piece_exit=False):
    """as ml/hermlocked_1d/hl_driver.build_scheme(arm='on') (FLAGS_LOCKED, the production back-end) + the piece_exit switch"""
    from HighOrderIntegration.benchmark import protocols as PR
    flags = dict(H.FLAGS_LOCKED, piece_tol=bool(piece_tol), budget=int(budget))
    s = RHEM3HermLockedS8(eq, flags=dict(flags), piece_exit=bool(piece_exit), backend=PR.BACKEND)
    return s, dict(s.hl_flags, piece_exit=bool(piece_exit))


def register(name=NAME):
    """REGISTRY[name] (switch ON) in THIS process (registry.py on disk untouched); idempotent"""
    from HighOrderIntegration.integrators.registry import REGISTRY
    REGISTRY[name] = make_herm31new
    return REGISTRY
