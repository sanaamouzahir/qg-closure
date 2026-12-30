"""make_s8rp_core.py -- writes s8rp_core.py: the locked 1-D full step (integrators/sanaa/hermlocked.py, RHEM3HermLocked._step_core,
lines 252-811 of the 7131a955 file, NOT edited) copied VERBATIM, with only the member-dependent lines edited.  Every edited line
carries a marker '# s8rp[<what>]'.  The edits (each old text must occur exactly once in the copied block, checked):

  levels      the history window n, n-1, ..., n+jmin of the member (LV), f at every level (FV) and J f + f_t where a
              derivative is read (JV); both through the lock's own cache (_fval, _Jf_ft), so no level is evaluated twice
  weights     E, P, EW_1, EWd_1 of the member; r = P u_n + sum_{j<=0} [h EW_j N_j + h^2 EWd_j Nd_j] in the lock's f-form
              (N_j = f_j - X u_j / h, Nd_j = Jf_j - X f_j / h), the terms in the lock's order (j = 0, -1, ...; value, then
              derivative)
  predictor   N^P, h Nd^P from the member's rule set (RL: Part I 7.1 polynomial; R1 / R2: the three-level predictor of
              SPEC.md 2.3), the terms in the lock's order (oldest value first, derivatives last)
  indicator   e = |h E^-1 chi(X) eta|, eta in the lock's f-form (a_f - L a_u), terms in the lock's order (oldest first,
              value then derivative at each level, the new level last)
  rules       theta of the rule set (RL 0.1 = the lock)
  q0          the rate of pass 0: RL = the lock's min(1, crate_p); R1 / R2 = the last measured rate (k >= 1) of the previous
              attempt, clipped to [0.001, 0.98]; the measured rate is noted after the lock's NaN guard (record of q only)

Nothing else differs: the plain fixed-point pass, L re-formed at every pass, the floor, the theta test with F(q) = q/(1-q),
the rate tests, the exit rule (B), the 60-pass cap, the halves fallback (inherited _step_body), e_ref kept over a fallback.
With the member HERM(3,1) and rule set RL every edited line computes the same floats in the same order as the lock (the test
test_s8rp.py checks it by running both).

  python -B make_s8rp_core.py HERMLOCKED_PY OUT_PY      (default: the pinned hermlocked.py of the package -> ./s8rp_core.py)"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_LINES = (252, 811)
SRC_SHA256 = '7c0652fdc70c'          # first 12 hex of sha256 of the LF hermlocked.py of commit 7131a955 (the pinned package file)

EDITS = [
    # (what, old text, new text)
    ('levels',
     "self._fc = {k: v for k, v in self._fc.items() if k in (float(tn), float(tm), float(tq))}",
     "mb = self.s8m; LV = {j: self.hist[-1 + j] for j in mb['jlev']}; self._fc = {k: v for k, v in self._fc.items() if k in tuple(float(LV[j][0]) for j in mb['jlev'])}   # s8rp[levels]"),
    ('levels',
     "fn, fm, fq = self._fval(un, tn), self._fval(um, tm), self._fval(uq, tq); Jfn = self._Jf_ft(un, tn)",
     "fn, fm, fq = self._fval(un, tn), self._fval(um, tm), self._fval(uq, tq); Jfn = self._Jf_ft(un, tn); FV = {j: self._fval(LV[j][1], LV[j][0]) for j in mb['jlev']}; JV = {j: self._Jf_ft(LV[j][1], LV[j][0]) for j in mb['jdlev']}   # s8rp[levels]"),
    ('weights',
     "E, P, EW1, EW0, EWm1, EWm2, EWd = (HEM3[k] for k in ('E', 'P', 'EW1', 'EW0', 'EWm1', 'EWm2', 'EWd'))",
     "E, P, EW1, EW0, EWm1, EWm2, EWd = (HEM3[k] for k in ('E', 'P', 'EW1', 'EW0', 'EWm1', 'EWm2', 'EWd')); E, P, EW1, EWd = mb['E'], mb['P'], mb['EW'][1], mb['EWd'][1]   # s8rp[weights]"),
    ('indicator',
     "ALPHA, PREDN, PREDND, QUIN, EWOM = ALPHA3, PRED3_N, PRED3_ND, QUINTIC, self.EWom; uniform = True",
     "ALPHA, PREDN, PREDND, QUIN, EWOM = ALPHA3, PRED3_N, PRED3_ND, QUINTIC, self.EWom; uniform = True; EWOM = mb['chi']   # s8rp[indicator]"),
    ('rules',
     "thE1 = self.opts.get('E1', 0.1); theta = thE1 if thE1 is not None else 0.1",
     "thE1 = self.opts.get('E1', 0.1); theta = thE1 if thE1 is not None else 0.1; theta = mb['theta']   # s8rp[rules]"),
    ('weights',
     "r = self._horner(Xv, self._comb([(P, un, 1.0), (EW0, fn, h), ([0.0] + list(EW0), un, -1.0), (EWm1, fm, h), ([0.0] + list(EWm1), um, -1.0), (EWm2, fq, h), ([0.0] + list(EWm2), uq, -1.0)]))",
     "r = self._horner(Xv, self._comb([(P, un, 1.0)] + _s8_rterms(mb, LV, FV, JV, h)))   # s8rp[weights]"),
    ('predictor',
     "NP = self._comb([([PREDN[0]], d['Nq'], 1.0), ([PREDN[1]], d['Nm'], 1.0), ([PREDN[2]], d['Nn'], 1.0), ([PREDN[3]], d['Ndn'], h)])[0]",
     "NP = self._comb(_s8_pterms(self, mb['predN'], d, LV, FV, JV, h))[0]   # s8rp[predictor]"),
    ('predictor',
     "hNdP = self._comb([([PREDND[0]], d['Nq'], 1.0), ([PREDND[1]], d['Nm'], 1.0), ([PREDND[2]], d['Nn'], 1.0), ([PREDND[3]], d['Ndn'], h)])[0]",
     "hNdP = self._comb(_s8_pterms(self, mb['predD'], d, LV, FV, JV, h))[0]   # s8rp[predictor]"),
    ('q0',
     "rate = min(1.0, self.crate_p) if it == 0 else (np.linalg.norm(du) / nd_prev if nd_prev > 0 else 1.0)",
     "rate = self._s8_q0() if it == 0 else (np.linalg.norm(du) / nd_prev if nd_prev > 0 else 1.0)   # s8rp[q0]"),
    ('q0',
     "_fin(rate, 'rate')",
     "_fin(rate, 'rate'); self._s8_note_rate(it, rate)   # s8rp[q0]"),
    ('indicator',
     "a_f = ALPHA[0] * fq + ALPHA[1] * fm + ALPHA[2] * fn + ALPHA[3] * h * Jfn + ALPHA[4] * fu + ALPHA[5] * h * Jfu",
     "a_f, a_u = _s8_eta(mb, LV, FV, JV, u, fu, Jfu, h)   # s8rp[indicator]"),
    ('indicator',
     "a_u = ALPHA[0] * uq + ALPHA[1] * um + ALPHA[2] * un + ALPHA[3] * h * fn + ALPHA[4] * u + ALPHA[5] * h * fu",
     "pass   # s8rp[indicator]: a_u is formed by _s8_eta on the line above"),
    ('indicator',
     "alpha = a_f - self._Lv(L, a_u); _V('axpy', self.n, 11); _V('scale', self.n, 2)",
     "alpha = a_f - self._Lv(L, a_u); _V('axpy', self.n, 2 * len(mb['eta']) - 1); _V('scale', self.n, 2)   # s8rp[indicator]"),
]

HEADER = '''"""s8rp_core.py -- GENERATED by make_s8rp_core.py (do not edit by hand; regenerate and re-run test_s8rp.py).
The locked 1-D full step RHEM3HermLocked._step_core (integrators/sanaa/hermlocked.py lines %d-%d, sha256 %s..., commit 7131a955)
copied verbatim; the member-dependent lines are edited and marked '# s8rp[...]' (see make_s8rp_core.py for the list).
The module namespace is the namespace of hermlocked.py (every name the copied lines read resolves to the same object)."""
import HighOrderIntegration.integrators.sanaa.hermlocked as _HL
globals().update({k: v for k, v in vars(_HL).items() if not (k.startswith('__') and k.endswith('__'))})


def _s8_rterms(mb, LV, FV, JV, h):
    """the old-level terms of r in the lock's order: j = 0, -1, ...; at each level the value pair, then the derivative pair"""
    out = []
    for j in mb['jr']:
        if j in mb['EW']:
            c = mb['EW'][j]; out += [(c, FV[j], h), ([0.0] + list(c), LV[j][1], -1.0)]
        if j in mb['EWd']:
            c = mb['EWd'][j]; out += [(c, JV[j], h * h), ([0.0] + list(c), FV[j], -h)]
    return out


def _s8_N(self, d, j, LV, FV):
    """N_j = f_j - L u_j with the step's L (setup0); levels n, n-1, n-2 through the lock's lazy _D entries"""
    key = {0: 'Nn', -1: 'Nm', -2: 'Nq'}.get(j)
    if key is not None: return d[key]
    k = ('s8N', j)
    if k not in d:
        L = dict.__getitem__(d, 'L'); d[k] = FV[j] - self._Lv(L, LV[j][1]); _V('axpy', self.n)
    return dict.__getitem__(d, k)


def _s8_D(self, d, j, FV, JV):
    """Nd_j = (J f + f_t)_j - L f_j; level n through the lock's lazy _D entry"""
    if j == 0: return d['Ndn']
    k = ('s8D', j)
    if k not in d:
        L = dict.__getitem__(d, 'L'); d[k] = JV[j] - self._Lv(L, FV[j]); _V('axpy', self.n)
    return dict.__getitem__(d, k)


def _s8_pterms(self, terms, d, LV, FV, JV, h):
    """predictor terms [([c], N_j, 1.0) ..., ([c], Nd_j, h) ...] in the order of the rule set's list"""
    return [([c], _s8_N(self, d, j, LV, FV), 1.0) if kind == 'N' else ([c], _s8_D(self, d, j, FV, JV), h) for kind, j, c in terms]


def _s8_eta(mb, LV, FV, JV, u, fu, Jfu, h):
    """a_f = sum c f_j + (c h) Jf_j, a_u = sum c u_j + (c h) f_j, left to right in the order of mb['eta'] (j = 1: the new level)"""
    tf = []; tu = []
    for kind, j, c in mb['eta']:
        if kind == 'N':
            tf.append(c * (fu if j == 1 else FV[j])); tu.append(c * (u if j == 1 else LV[j][1]))
        else:
            tf.append(c * h * (Jfu if j == 1 else JV[j])); tu.append(c * h * (fu if j == 1 else FV[j]))
    a_f = tf[0]
    for x in tf[1:]: a_f = a_f + x
    a_u = tu[0]
    for x in tu[1:]: a_u = a_u + x
    return a_f, a_u


class StepCoreRP:
    """mixin: _step_core of the generic member (the copied lock step with the s8rp edits)"""
'''


def build(src_path, out_path):
    raw = open(src_path, 'rb').read().replace(b'\r\n', b'\n')
    sha = hashlib.sha256(raw).hexdigest()
    if not sha.startswith(SRC_SHA256):
        raise SystemExit(f'{src_path}: sha256 {sha[:12]} is not the pinned hermlocked.py ({SRC_SHA256})')
    lines = raw.decode('utf-8').split('\n')
    a, b = SRC_LINES
    block = '\n'.join(lines[a - 1:b]) + '\n'
    if not block.startswith('    def _step_core(self, t, h):'):
        raise SystemExit('the copied block does not start at _step_core')
    for what, old, new in EDITS:
        n = block.count(old)
        if n != 1: raise SystemExit(f'edit {what}: {old[:60]!r} occurs {n} times (want 1)')
        block = block.replace(old, new)
    text = HEADER % (a, b, SRC_SHA256) + block
    with open(out_path, 'w', newline='\n', encoding='utf-8') as fh: fh.write(text)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def default_src():
    import HighOrderIntegration.integrators.sanaa.hermlocked as HL
    return HL.__file__


if __name__ == '__main__':
    src = sys.argv[1] if len(sys.argv) > 1 else default_src()
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 's8rp_core.py')
    print(build(src, out))
