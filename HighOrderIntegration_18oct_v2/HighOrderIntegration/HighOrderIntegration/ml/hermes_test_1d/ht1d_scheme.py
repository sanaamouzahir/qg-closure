"""ht1d_scheme.py -- the three 1-D arms of the HERMES-vs-HERM test (Sanaa, 7 Dec 2026).  ADDITIVE: no existing file is edited.

  HERM   hl_driver.build_scheme(eq, 'on', piece_tol=False, budget=19, net=False): series ptol1e-7_B19, all lock flags on, exit rule
         ON (the series of the big1 1-D training records: ml/big1_rec1d/b1_rec.py build_scheme).
  N2C / N2W  the SAME locked scheme in its HERMES mode (hermlocked.RHEM3HermLocked(net=True): pass_stop='corrected_rate', the ML-N
         pass rules, g7 rules, exit rule ON) with the stage-1c N2 as the pass net, through a THIN subclass (HermesALT) that plugs
         into three existing hooks and changes nothing else:
           1. the pass-net loader: during the constructor only, rhem3._is_nn2_model / _nn2_load answer for the HERMES pass-net name
              with (N2Fire, meta) (rhem3._nn2_load's own refusal list is applied first); the scheme then takes its NN2 pass branch
              (rhem3 _step_core: corr = sc * self._nn(net, ch)[0, 0]; du = dup + corr)
           2. the gate: self._gate (pass_gate) is an AltGate, a float 0.4 whose comparison `q_gate > gate` (the scheme's own gate
              line) returns the ALT rule: open only at pass k >= 2, finite q_gate, 0.4 < min(1, q_gate), q_gate <= 2.5, and the
              previous pass of the same attempt did not fire; never in a fallback piece (pieces and the start ramp never reach the
              gate: they run the one-step member's own solve, plain)
           3. _feat / _nn of the NN2 branch: the features are (d_k, d_(k-1)) (the scheme's dup and _dup_prev), the forward is
              ht_n2.fire_np(P, d_k, d_(k-1), layout) (numpy, float32 network as trained, c = s y then P_0), charged by the scheme's
              own Integrator._nn as ONE ledger call nn[n2] (atomic: the fire's inner numpy work is not charged separately) plus the
              scheme's own scale + axpy of the applied update.
DECLARED difference (accepted by Sanaa, 7 Dec): the 1-D stop / rate rules stay the 1-D solver's own (corrected_rate: rate and stop
on D_k = d_k + c_k; the gate reads the scheme's q_gate = the Phi-secant min(1, .) after a fired pass, |d_k| / |D_(k-1)| after a plain
one), NOT the 3-D test's "stop reads D, rate q_d".  P_0 kept as trained (flag: it removes the grid mean of c also for 1-D equations
that are not conservative).
S5 modules: ht_n2.py (and the b1 modules it imports) loaded BY PATH from HT_S5_ROOT (the Stable_implicit_ML_augmented_time_
integration_scheme root), sha256 checked against S5_PINS before import."""
import hashlib
import importlib.util
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ht1d_cases as HCASE  # noqa: E402

S5_REL = 'experiments/S5_3d'
S5_PINS = {   # sha256 of the git blobs at hermes-test-eqs-20261207 9600df8e (= the laptop worktree copy)
    'hermes_test_eqs_20261207/ht_n2.py': 'bca8f5faa670ae3da8aa920d1a9f656d12e33569fac728c84e1a336e1889d727',
    'hermes_big1_20261203/b1_n2c.py': 'e2c092fe3603972f1e339c1d735218871038d15ba4f34885dd0aa8886844be2a',
    'hermes_big1_20261203/b1_n2.py': '9b89339e8bf8742f8da3ce7d81a67d12ca3ba88c1e32edabc676411afa61446e',
    'hermes_big1_20261203/b1_rec.py': 'e6792c2c874e0c062fbd2bbe7b82eae0c6785967ef750db14d7883b00d208927',
}
ARMS = ('HERM', 'N2C', 'N2W')
ARM_WORDS = {'HERM': 'HERM (plain Picard, no net), ptol1e-7_B19, exit rule ON',
             'N2C': 'HERMES-coupled: hermLOCKED HERMES mode + stage-1c field-coupled N2 (LPC_s0), ALT gate 0.4',
             'N2W': 'HERMES-uncoupled: hermLOCKED HERMES mode + stage-1c uncoupled widened N2 (LPW_s2), ALT gate 0.4'}
SERIES = 'ptol1e-7_B19'
GATE, G_UPPER, MODE = 0.4, 2.5, 'ALT'
GATE_RULE = ('fire at full-step pass k >= 2 when q_gate is finite, 0.4 < min(1, q_gate) and q_gate <= 2.5, and the previous pass of '
             'the same attempt did not fire (ALT); pass_gate 0.4; full steps only (fallback pieces and the start ramp plain)')
DECLARED_DIFF = ("DECLARED (accepted by Sanaa, 7 Dec): the 1-D stop / rate rules are the 1-D solver's own HERMES rules "
                 "(hermlocked net=True: pass_stop='corrected_rate', rate and theta / floor / exit tests on D_k = d_k + c_k, ML-N "
                 "secant q_gate), not the 3-D test's 'stop reads D, rate q_d'")
P0_FLAG = 'P0 (grid-mean removal of c) kept as trained: it removes the grid mean of c also for 1-D equations that are not conservative'
NET_NAME = 'n2'           # ledger key nn[n2] (the 3-D test's key)
PIECE_STOPS = {'D': 'D on fired passes (ruling 8 Dec): a fallback-piece pass on which the network fired is tested on D = d + c '
                    '(min(1, |D_k| / |d_(k-1)|) |D_k| <= tol nu); passes with no fire unchanged',
               'd': 'd on every pass (7 Dec rule, job 32207181): the piece test reads the plain d_k even when the pass applied d_k + c_k',
               'V': 'VARIANT, not approved (measured for the 8 Dec reply): a fired piece pass never stops; the next (plain) pass verifies'}


# ------------------------------------------------------------------------------------------------ S5 modules
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


_HT = {}


def s5_root(root=None):
    r = root or os.environ.get('HT_S5_ROOT')
    if not r:
        raise SystemExit('ht1d: HT_S5_ROOT is not set (the Stable_implicit_ML_augmented_time_integration_scheme root)')
    return os.path.abspath(r)


def check_s5(root=None):
    """{rel: (sha, ok)}; SystemExit on any mismatch"""
    r = s5_root(root)
    out, bad = {}, []
    for rel, want in sorted(S5_PINS.items()):
        p = os.path.join(r, *S5_REL.split('/'), *rel.split('/'))
        got = sha256(p) if os.path.isfile(p) else None
        out[rel] = got
        if got != want:
            bad.append('%s: %s != %s' % (p, got, want))
    if bad:
        raise SystemExit('ht1d: S5 files differ from the pins: ' + '; '.join(bad))
    return out


def ht_n2(root=None):
    """the S5 module ht_n2 (sha-checked), imported by path once per process"""
    if 'm' not in _HT:
        check_s5(root)
        p = os.path.join(s5_root(root), *S5_REL.split('/'), 'hermes_test_eqs_20261207', 'ht_n2.py')
        spec = importlib.util.spec_from_file_location('ht_n2', p)
        m = importlib.util.module_from_spec(spec)
        sys.modules['ht_n2'] = m
        spec.loader.exec_module(m)
        for name in ('b1_n2c', 'b1_n2', 'b1_rec'):      # whatever the S5 code imported must be the pinned bytes
            mod = sys.modules.get(name)
            if mod is not None and sha256(mod.__file__) != S5_PINS['hermes_big1_20261203/%s.py' % name]:
                raise SystemExit('ht1d: imported %s from %s, not the pinned bytes' % (name, mod.__file__))
        _HT['m'] = m
    return _HT['m']


def ckpt_path(arm):
    """the checkpoint of an arm: env HT_CKPT_<arm> (laptop copies), else ht_n2.ARMS[arm]['src'] (the ORCD file)"""
    return os.environ.get('HT_CKPT_%s' % arm) or ht_n2().ARMS[arm]['src']


_P = {}


def load_params(arm):
    if arm not in _P:
        p = ckpt_path(arm)
        _P[arm] = (ht_n2().load(p, arm), p, ht_n2().ARMS[arm]['sha256'])      # ht_n2.load refuses any other bytes
    return _P[arm]


# ------------------------------------------------------------------------------------------------ the fire
class N2Fire:
    """the pass net the scheme's NN2 branch calls: forward(x), x = (1, 2, n) = (d_k, d_(k-1)) -> (1, 1, n) = c (ht_n2.fire_np)"""
    def __init__(self, arm, P, layout, ckpt, sha, capture=0):
        self.arm, self.P, self.layout, self.ckpt, self.ckpt_sha = arm, P, layout, ckpt, sha
        self.name = NET_NAME
        self.tag = '%s:%s' % (arm, ht_n2().ARMS[arm]['name'])
        self.weights = int(sum(int(np.asarray(layer[0]).size) + (int(np.asarray(layer[1]).size) if len(layer) == 3 else 0)
                               for layer in P))
        self.meta = dict(macs_per_point=self.weights, kind='ht_n2_stage1c', arm=arm, layout=layout)   # record only (Counters.nMAC)
        self.capture, self.captured = int(capture), []

    def forward(self, x):
        x = np.asarray(x)
        d, dp = x[0, 0], x[0, 1]
        c = ht_n2().fire_np(self.P, d, dp, self.layout)
        if len(self.captured) < self.capture:
            self.captured.append(dict(d=np.array(d, float), dp=np.array(dp, float), c=np.array(c, float)))
        return c[None, None, :]


class ZeroFire:
    """TEST ONLY: a fire returning c = 0 (same call / charge path as N2Fire)"""
    def __init__(self, layout):
        self.name, self.layout, self.tag, self.ckpt, self.ckpt_sha = NET_NAME, layout, 'zero', '', ''
        self.meta = dict(macs_per_point=0); self.captured = []

    def forward(self, x):
        return np.zeros((1, 1, np.asarray(x).shape[-1]))


class AltGate(float):
    """pass_gate 0.4 as the scheme reads it: `q_gate > gate` (rhem3 _step_core's gate line) evaluates AltGate.__lt__ (the
    reflected comparison of a float subclass has priority) and returns the ALT decision of the owning scheme"""
    def __new__(cls, g, owner):
        o = float.__new__(cls, g)
        o.owner = owner
        return o

    def __lt__(self, other):
        return self.owner._ht_gate(float(other))


def _nn2_check(opts, problem):
    """rhem3._nn2_load's refusal list (verbatim conditions): the NN2 branch under combinations it was not built for"""
    bad = [k for k, v in (('rules_v=legacy_1903709', opts.get('rules_v') == 'legacy_1903709'), ('pass_secant=False', opts.get('pass_secant', True) is False),
                          ('anderson', int(opts.get('anderson', 0)) > 0), ('spectral_newton', bool(opts.get('spectral_newton', False))),
                          ('ndot', opts.get('ndot') is not None), ("L_at=%r" % opts.get('L_at'), opts.get('L_at', 'iterate') != 'iterate'),
                          ("Lvar='lagged'", getattr(problem, 'Lvar', 'exact') == 'lagged')) if v]
    if bad:
        raise ValueError('ht1d HERMES: the NN2 pass branch cannot be combined with %s' % bad)


def make_class():
    from HighOrderIntegration.integrators.sanaa import hermlocked as H
    from HighOrderIntegration.integrators.base import Integrator
    R3 = sys.modules[H.RHEM3.__module__]

    class PieceFire(H.RHEM3HermLocked):
        """the fallback-piece solve with the N2 fire (ruling 7 Dec, evening: HERMES fires in pieces too). _one_step_solve is
        hermlocked.RHEM3HermLocked._one_step_solve (= rhem2.py:199-276 working copy) COPIED VERBATIM, module names prefixed H.,
        with ONE insertion before `u = u + du`: in a fallback piece (self._in_fb; the start ramp stays plain) on a Picard pass,
        du = self._ht_piece_fire(...) (d_k, or d_k + c_k when the ALT gate opens on the piece's own pass index and rate).
        The piece's stop / rate rules are unchanged (the solver's own: rate = |d_k| / |d_(k-1)|, stop min(1, rate) |d_k| <= tol nu;
        declared). d_(k-1) = the previous plain d of the SAME piece solve (one attempt = one call).
        RULE VERSION piece_stop (ruling 8 Dec, Sanaa): 'D' (default) = on a pass where the network FIRED, the piece stop test reads the
        corrected update D = d + c: min(1, |D_k| / |d_(k-1)|) |D_k| <= tol nu (the previous pass never fired, by ALT, so its applied
        update is d_(k-1)); a pass with no fire is exactly as before, and the carried norm stays |d_k|. 'd' = the 7 Dec rule (the
        test reads the plain d_k on every pass), kept for reproducing the first full run (job 32207181). The extra norm is a
        stop-test norm (bookkeeping): not charged."""
        def _ht_piece_init(self, fire, piece_stop='D'):
            if piece_stop not in PIECE_STOPS:
                raise ValueError('ht1d: piece_stop %r not in %s' % (piece_stop, sorted(PIECE_STOPS)))
            self._ht_piece_stop = piece_stop
            self.hl_tags['piece_stop_reads'] = PIECE_STOPS[piece_stop]
            self._ht_fire = fire
            self._ht_pc = None
            self._ht_npiece = 0
            self.ht_pcnt = dict(piece_gate_evals=0, piece_gate_open=0, fires_piece=0, piece_closed_k_lt_2=0, piece_closed_q=0,
                                piece_closed_alt=0, fires_piece_by_depth={})

        def _ht_piece_fire(self, it, d, rate, nd, h):
            if it == 0:
                self._ht_npiece += 1
                self._ht_pc = dict(dprev=None, last=None, att='p%d' % self._ht_npiece)
            pc, c = self._ht_pc, self.ht_pcnt
            depth = int(round(math.log2(0.5 * float(self.dt) / float(h)))) if getattr(self, 'dt', None) else ''
            c['piece_gate_evals'] += 1
            q = float(rate)
            if it < 2:
                ok = False; c['piece_closed_k_lt_2'] += 1
            elif not (math.isfinite(q) and min(1.0, q) > GATE and q <= G_UPPER):
                ok = False; c['piece_closed_q'] += 1
            elif pc['last'] == it - 1:
                ok = False; c['piece_closed_alt'] += 1
            elif pc['dprev'] is None:
                ok = False; c['piece_closed_k_lt_2'] += 1
            else:
                ok = True; c['piece_gate_open'] += 1
            D = d
            if ok:
                cc = Integrator._nn(self, self._ht_fire, np.stack([np.asarray(d, dtype=float), np.asarray(pc['dprev'], dtype=float)])[None])[0, 0]
                H._V('axpy', d.size)
                D = d + cc
                pc['last'] = it
                c['fires_piece'] += 1
                c['fires_piece_by_depth'][str(depth)] = c['fires_piece_by_depth'].get(str(depth), 0) + 1
            pl = getattr(self, '_ht_plog', None)
            if pl is not None:
                pl.piece_row(pc['att'], depth, h, it, float(nd), float(np.linalg.norm(D)), q, ok, (float(np.linalg.norm(D - d)) if ok else 0.0))
            pc['dprev'] = d
            return D

        def _one_step_solve(self, u0, t0, h, prev=None):
            _V, LG, newton, _polymat = H._V, H.LG, H.newton, H._polymat
            m = self._one_step_map(u0, t0, h); EW1_, EWd1, t1, f0, Ndf0 = (m[k] for k in ('EW1_', 'EWd1', 't1', 'f0', 'Ndf0'))
            setup, G_, S, Fbox = m['setup'], m['G_'], m['S'], m['Fbox']
            S[0] = setup(self._L(u0))
            rr = self.opts.get('ramp_recorder')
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
                _V('axpy', v.size, 3)
                return v - Einv.apply(self._horner(Xv, self._comb([(EW1_, Jv - self._Lv(L, v), h), (EWd1, Ndv, h * h)])))
            sg = self.opts.get('start_guess', 'auto')
            if sg == 'auto':
                sg = 'taylor2' if np.linalg.norm(0.5 * h * h * Ndf0) <= 0.2 * np.linalg.norm(h * f0) + 1e-12 * (1.0 + np.linalg.norm(u0)) else 'rational'
                _V('scale', u0.size, 2); _V('norm', u0.size, 3)
            if sg == 'rational':
                d = S[0]; _V('axpy', u0.size)
                uP = d['Einv'].apply(d['r'] + self._horner(d['Xv'], self._comb([(EW1_, f0, h), ([0.0] + list(EW1_), u0, -1.0), (EWd1, Ndf0, h * h), ([0.0] + list(EWd1), f0, -h)])))
            elif sg == 'euler': uP = u0 + h * f0; _V('axpy', u0.size)
            else: uP = u0 + h * f0 + 0.5 * h * h * Ndf0; _V('axpy', u0.size, 2)
            if prev is not None and sg in ('hermite', 'quartic'):
                tp, up = prev; fp = self._fval(up, tp); Hh = t0 - tp; se = 1.0 + h / Hh
                A = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 1, 1, 1, 1], [0, 1, 2, 3, 4], [0, 0, 2, 6, 12]], dtype=float)
                if sg == 'hermite': A = A[:4, :4]; rhs = [up, Hh * fp, u0, Hh * f0]; pw = se ** np.arange(4)
                else: rhs = [up, Hh * fp, u0, Hh * f0, Hh * Hh * Ndf0]; pw = se ** np.arange(5)
                w = np.linalg.solve(A.T, pw)
                uP = sum(wi * ri for wi, ri in zip(w, rhs)); _V('axpy', u0.size, len(rhs))
            with LG.atomic('admissible'): uP = self._guess(uP, u0)
            if self.opts.get('start_solver', 'production') == 'newton':
                return newton(G, Jg, uP, self.lin, tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=None, jmv=jmv, chord_at=None)[0]
            tol = (H.START_TOL_LOCKED if self.hl_flags['start_tol'] else self.opts.get('start_tol', 1e-7)) if not self._in_fb else (H.PIECE_TOL_SWITCH if self.hl_flags['piece_tol'] else self.opts.get('start_tol', 1e-7))
            picard_rate = self.opts.get('picard_rate', 0.5); max_refresh = self.opts.get('start_max_refresh', 3)
            refresh_rate = self.opts.get('start_refresh_rate', 0.2); refresh_first = self.opts.get('start_refresh_first', True)
            if not hasattr(self, '_kry'):
                from HighOrderIntegration.integrators.linear.solvers import KrylovRational
                self._kry = self.lin if isinstance(self.lin, KrylovRational) else KrylovRational(self.c, rtol=1e-6, restart=40, maxiter=2)
            u = uP.copy(); nu = 1.0 + np.linalg.norm(u); _V('vop', u.size); _V('norm', u.size); g = G(u); nd_prev = 0.0; mode = 'picard'; refreshed = 0; want_refresh = False; stalls = 0
            for it in range(60):
                self.c.nnewton += 1
                if mode == 'picard':
                    du = -g; nd = np.linalg.norm(du); rate = nd / nd_prev if it > 0 and nd_prev > 0 else 1.0
                    _V('scale', u.size); _V('norm', u.size)
                    if rr is not None: rr.ramp_pass(it, u, du, refreshed)
                    if it > 0 and rate > picard_rate and refreshed >= max_refresh:
                        if not self.opts.get('start_newton', False): raise RuntimeError('start: functional corrections do not contract')
                        mode = 'newton'; self.c.nswitch += 1
                    elif refreshed < max_refresh and ((it > 0 and rate > refresh_rate) or (it == 0 and refresh_first)):
                        want_refresh = True
                    else: self.c.npicard += 1
                if mode == 'newton':
                    try: du = self._kry.newton_solve(G, None, u, g, None, jmv, None)
                    except RuntimeError: raise RuntimeError('start: Newton-GMRES failed')
                    nd = np.linalg.norm(du); rate = nd / nd_prev if it > 0 and nd_prev > 0 else 1.0; _V('norm', u.size)
                    stalls = stalls + 1 if (nd_prev > 0 and nd > 0.9 * nd_prev) else 0
                    if stalls >= 3: raise RuntimeError('start: Newton stalled')
                nd_s, rate_s = nd, rate                                                               # ht1d: the stop test's norm / rate
                if mode == 'picard' and self._in_fb:                                                  # ht1d INSERTION 1: the fire
                    du = self._ht_piece_fire(it, du, rate, nd, h)
                    if self._ht_piece_stop == 'D' and self._ht_pc['last'] == it:                     # ht1d INSERTION 2 (ruling 8 Dec):
                        nd_s = np.linalg.norm(du); rate_s = nd_s / nd_prev if it > 0 and nd_prev > 0 else 1.0   # a fired pass's test reads D = d + c
                        pst = getattr(rr, '_pstack', None) if rr is not None else None                # the campaign recorder's piece row of this pass
                        if pst and pst[-1].get('rows'):                                               # records what the stop test read (|D|, its
                            pst[-1]['rows'][-1].update(norm_d=float(nd_s), q=min(1.0, float(rate_s)),  # rate, the accept value), so the lock
                                                       F_q_norm_d=min(1.0, float(rate_s)) * float(nd_s))   # check tests the rule actually applied
                    elif self._ht_piece_stop == 'V' and self._ht_pc['last'] == it:                   # variant V (NOT approved; measured only):
                        nd_s, rate_s = math.inf, 1.0                                                  # never stop on a fired pass (the next plain pass verifies)
                        pst = getattr(rr, '_pstack', None) if rr is not None else None                # RECORD (fix 8 Dec, job 32272353): the campaign
                        if pst and pst[-1].get('rows'):                                               # recorder's accept value of this pass is the
                            pst[-1]['rows'][-1].update(F_q_norm_d=math.inf)                           # one V tested (none: inf); |d|, q kept as measured
                u = u + du; _V('axpy', u.size); _V('vop', u.size)
                if not np.all(np.isfinite(u)): raise RuntimeError('start corrections diverged')
                if min(1.0, rate_s) * nd_s <= tol * nu:                                               # = the original test when no fire
                    if rr is not None: rr.ramp_end(u)
                    return u
                if want_refresh: refreshed += 1; self.c.nLrefresh += 1; S[0] = setup(self._L(u)); want_refresh = False
                nd_prev = nd; g = G(u)
            raise RuntimeError('start corrections did not converge in 60 iterations')

    class HermZeroPieces(PieceFire):
        """TEST ONLY: plain HERM (net=False, the full steps untouched) with the piece fire path and a ZERO corrector (c = 0, the
        gate evaluated, the fire called and charged): its states / records must equal HERM's bit for bit"""
        def __init__(self, problem, flags, fire, piece_stop='D', **kw):
            H.RHEM3HermLocked.__init__(self, problem, flags=flags, net=False, **kw)
            self._ht_piece_init(fire, piece_stop)

    class HermesALT(PieceFire):
        """hermLOCKED HERMES mode with the stage-1c N2 fire and the ALT gate (module docstring)"""
        def __init__(self, problem, flags, fire, piece_stop='D', **kw):
            name = H.HERMES_OPTS['pass_net']
            o1, o2 = R3._is_nn2_model, R3._nn2_load
            R3._is_nn2_model = lambda n: n == name
            R3._nn2_load = lambda n, opts, prob: (_nn2_check(opts, prob), (fire, fire.meta))[1]
            try:
                H.RHEM3HermLocked.__init__(self, problem, flags=flags, net=True, **kw)
            finally:
                R3._is_nn2_model, R3._nn2_load = o1, o2
            if not (self._nn2_pass and self._ml_pass[0] is fire and not self._v3_pass and self._crate_rule and self._pass_rules):
                raise RuntimeError('ht1d HERMES: the scheme did not take the NN2 pass branch under corrected_rate')
            self._ht_piece_init(fire, piece_stop)
            self._gate = AltGate(GATE, self)
            self.opts['pass_gate'] = GATE
            self.opts['pass_net'] = fire.tag
            self.hl_net = fire.tag
            self.hl_tags['net'] = dict(pass_net=fire.tag, pass_stop=H.HERMES_OPTS['pass_stop'], pass_gate=GATE, mode=MODE,
                                       g_upper=G_UPPER, gate_rule=GATE_RULE, layout=fire.layout, declared=DECLARED_DIFF, p0=P0_FLAG)
            self._ht_last_fire = None        # the pass index of the last fire in the current attempt
            self._ht_gate_rec = None         # (k, q_gate, open) of the latest gate evaluation
            self._ht_pending = None
            self.ht_cnt = dict(gate_evals=0, gate_open=0, fires=0, fires_refresh_rerun=0, gate_closed_k_lt_2=0, gate_closed_q=0,
                               gate_closed_alt=0, gate_closed_piece=0)

        def _ht_gate(self, gq):
            it = int(self._att_last['it'])
            if it == 0:
                self._ht_last_fire = None
            c = self.ht_cnt
            c['gate_evals'] += 1
            if self._in_fb:
                ok = False; c['gate_closed_piece'] += 1
            elif it < 2:
                ok = False; c['gate_closed_k_lt_2'] += 1
            elif not (math.isfinite(gq) and min(1.0, gq) > GATE and gq <= G_UPPER):
                ok = False; c['gate_closed_q'] += 1
            elif self._ht_last_fire == it - 1:
                ok = False; c['gate_closed_alt'] += 1
            else:
                ok = True; c['gate_open'] += 1
            self._ht_gate_rec = (it, float(gq), ok)
            return ok

        def _feat(self, fn, *a, **k):
            f = sys._getframe(1)
            if f.f_code.co_name != 'corrections' or 'dup' not in f.f_locals:
                return Integrator._feat(self, fn, *a, **k)
            it, dup = int(f.f_locals['it']), f.f_locals['dup']
            g = self._ht_gate_rec
            if g is None or g[0] != it or not g[2]:
                raise RuntimeError('ht1d HERMES: a net call at pass %d outside the ALT gate (%r)' % (it, g))
            if self._dup_prev is None:
                raise RuntimeError('ht1d HERMES: no d_(k-1) at pass %d' % it)
            self._ht_pending = it
            return np.stack([np.asarray(dup, dtype=float), np.asarray(self._dup_prev, dtype=float)]), 1.0

        def _nn(self, net, x):
            if net is not self._ht_fire:
                return Integrator._nn(self, net, x)
            out = Integrator._nn(self, net, x)       # nNN, t_NN, ledger nn[n2] (atomic)
            it = self._ht_pending
            if self._ht_last_fire == it:
                self.ht_cnt['fires_refresh_rerun'] += 1
            else:
                self.ht_cnt['fires'] += 1
            self._ht_last_fire = it
            return out
    # hl_records.HLRecorder reads the scheme's MODULE (sys.modules[type(s).__module__]) for the pure exit rule exit_rejects / BUDGET:
    # that module is hermlocked's (the class is a thin subclass of its scheme); the class name keeps 'RHEM' first (evaluate traces RHEM*)
    for cls, nm in ((PieceFire, 'RHEM3PieceFire'), (HermZeroPieces, 'RHEM3HermZeroPieces'), (HermesALT, 'RHEM3HermesALT')):
        cls.__module__ = H.__name__
        cls.__qualname__ = cls.__name__ = nm
    return dict(hermes=HermesALT, zero=HermZeroPieces)


_CLS = {}


def build_scheme(eq, arm, layout=None, capture=0, zero=False, piece_stop='D'):
    """(scheme, flags, fire or None) of an arm; layout: the case's network view ('d1' | 'd1_p0slot')"""
    D, _HC, _R = HCASE.hl_modules()
    if arm == 'HERM' and not zero:
        s, flags = D.build_scheme(eq, 'on', piece_tol=False, budget=19, net=False)
        return s, flags, None
    if arm not in ('N2C', 'N2W') and not zero:
        raise ValueError('ht1d: arm %r' % arm)
    from HighOrderIntegration.integrators.sanaa import hermlocked as H
    from HighOrderIntegration.benchmark import protocols as PR
    if 'c' not in _CLS:
        _CLS['c'] = make_class()
    flags = dict(H.FLAGS_LOCKED, piece_tol=False, budget=19)       # = hl_driver.build_scheme('on', piece_tol=False, budget=19)
    if zero:            # TEST ONLY: HERM + the piece fire path with c = 0
        fire = ZeroFire(layout or 'd1')
        s = _CLS['c']['zero'](eq, flags=dict(flags), fire=fire, piece_stop=piece_stop, backend=PR.BACKEND)
        return s, dict(s.hl_flags), fire
    P, path, sha = load_params(arm)
    fire = N2Fire(arm, P, layout or HCASE.layout_of(getattr(eq, 'family', '')), path, sha, capture=capture)
    s = _CLS['c']['hermes'](eq, flags=dict(flags), fire=fire, piece_stop=piece_stop, backend=PR.BACKEND)
    return s, dict(s.hl_flags), fire


# ------------------------------------------------------------------------------------------------ record-only hooks
PASS_COLS = ('run', 'arm', 'level', 'depth', 'step', 'att', 'att_kind', 'h', 'k', 'nd', 'nD', 'q', 'q_d', 'q_D', 'q_gate', 'gate_open', 'fired', 'nc',
             'skip', 'theta_eref', 'bound')


class PassLog:
    """one row per full-step pass (the stop rule's StopIn / StopEval and RunStats.on_pass, which the scheme calls once per pass;
    the gate's (k, q_gate, open) when the pass evaluated it). Record only: wrappers return the originals' results unchanged.
    Attach AFTER hl_records.HLRecorder.attach (it wraps the same hooks; both chains call through)."""
    def __init__(self, run_id, arm):
        self.run_id, self.arm, self.rows = run_id, arm, []
        self.att = 0; self.att_kind = ''; self._x = None; self.hl = None

    def attach(self, s, hl):
        self.s, self.hl = s, hl
        rs = s._rs
        b0, op0, rule0 = rs.begin, rs.on_pass, s._stop_rule

        def begin(kind):
            self.att += 1; self.att_kind = kind
            return b0(kind)

        def rule_fn(x):
            e = rule0.fn(x)
            self._x = (x, e)
            return e

        def on_pass(net_ran, skip, q_phi, q_D, k):
            self._row(net_ran, skip, q_phi, q_D, k)
            return op0(net_ran, skip, q_phi, q_D, k)

        rs.begin, rs.on_pass = begin, on_pass
        s._stop_rule = rule0._replace(fn=rule_fn)
        s._ht_plog = self                      # the piece solve writes its rows through piece_row
        return self

    def piece_row(self, att, depth, h, k, nd, nD, q, gate_open, nc):
        st = self.hl._step if self.hl is not None else None
        self.rows.append(dict(run=self.run_id, arm=self.arm, level='piece', depth=depth, step=(st['step_index'] if st else ''), att=att,
                              att_kind='piece', h=float(h), k=int(k), nd=nd, nD=nD, q=q, q_d=q, q_D=math.nan, q_gate=q,
                              gate_open=int(bool(gate_open)), fired=int(bool(gate_open)), nc=nc, skip='', theta_eref=math.nan, bound=math.nan))

    def _row(self, net_ran, skip, q_phi, q_D, k):
        x, e = self._x if self._x is not None else (None, None)
        g = getattr(self.s, '_ht_gate_rec', None)
        g = g if (g is not None and g[0] == int(k)) else None
        st = self.hl._step if self.hl is not None else None
        f = lambda v: (float(v) if v is not None else math.nan)      # noqa: E731
        self.rows.append(dict(run=self.run_id, arm=self.arm, level='full', depth='', step=(st['step_index'] if st else ''), att=self.att, att_kind=self.att_kind,
                              h=(st['h'] if st else math.nan), k=int(k), nd=f(x.nd_d if x is not None else None),
                              nD=f(x.nd_D if x is not None else None), q=f(e.srate if e is not None else None), q_d=f(q_phi), q_D=f(q_D),
                              q_gate=(g[1] if g else ''), gate_open=(int(g[2]) if g else ''), fired=int(bool(net_ran)),
                              nc=f(x.nc if x is not None else 0.0), skip=skip,
                              theta_eref=(float(x.theta) * float(x.e_prev) if (x is not None and x.e_prev is not None) else math.nan),
                              bound=f(e.bound if e is not None else None)))
        self._x = None


class FieldSaver:
    """the state at the save steps (ht1d_cases.save_steps: t = 0, 1, ..., 5, nearest step), with the actual time: from
    the start levels (practical_start returns the levels at dt, 2 dt, 3 dt) and from every main step (Integrator.step's return).
    Record only (copies)."""
    def __init__(self, N, dt):
        self.N, self.dt = int(N), float(dt)
        self.want = HCASE.save_steps(N, self.N * self.dt)
        self.got = {}

    def _take(self, t, u):
        n = int(round(float(t) / self.dt))
        if n in self.want and abs(n * self.dt - float(t)) <= 1e-9 * max(1.0, abs(float(t))) and n not in self.got:
            self.got[n] = (float(t), np.array(u, dtype=float, copy=True))

    def attach(self, s, u0, t0=0.0):
        self._take(t0, u0)
        ps0, st0 = s.practical_start, s.step

        def practical_start(t, u, dt):
            lv = ps0(t, u, dt)
            for tt, uu in lv:
                self._take(tt, uu)
            return lv

        def step(t, h):
            u = st0(t, h)
            if u is not None and np.all(np.isfinite(u)):
                self._take(t + h, u)
            return u
        s.practical_start, s.step = practical_start, step
        return self
