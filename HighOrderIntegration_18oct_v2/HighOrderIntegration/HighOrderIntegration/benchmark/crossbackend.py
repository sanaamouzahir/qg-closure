"""benchmark/crossbackend.py — the cross-back-end guard, rule R15 (Sanaa, 19 Oct night; replaces "SANAA rows digit-identical").
Two runs of the same (setting, scheme, Nt) on two linear back-ends (Krylov / Banded; the Krylov path stays independent):
  * identical counts -> the errors must agree to round-off (ERR_RTOL_SAME);
  * counts that differ -> allowed only as ONE flipped step decision: the C_5 cost differs by at most COST_RTOL_FLIP
    (~0.5 %) and the error by at most ERR_RTOL_FLIP (the flipped step's own error contribution); every such case is
    LISTED (flip_report), never silently accepted.
Cause: round-off (gbtrf vs dense LU, operator vs dense matvec summation order) can tip one borderline accept/reject or
inner-iteration decision (example: SANAA-ML Burgers smooth Nt128, nS 843 vs 840, C_5 0.3 %)."""
import math

COUNT_KEYS = ('nf', 'nft', 'nJ', 'nL', 'nS', 'nkry', 'nphi', 'nNN', 'nMAC', 'nfft', 'nrfft', 'nsteps', 'nsubfb', 'npredfb')
ERR_RTOL_SAME = 1e-7        # identical decisions: round-off only
COST_RTOL_FLIP = 5e-3       # one flipped step decision ~ 0.5 % of the run's cost
ERR_RTOL_FLIP = 1e-2        # the flipped step changes the final error by its own (small) contribution

def compare(a, b, cost_key='cost'):
    """(ok, flipped, msg) for two rows of the same run on two back-ends. flipped = counts differ (an R15 case to list)."""
    diff = {k: (a.get(k), b.get(k)) for k in COUNT_KEYS if a.get(k) != b.get(k)}
    ea, eb = float(a['err']), float(b['err'])
    if not (math.isfinite(ea) and math.isfinite(eb)):
        return (ea == eb and not diff), bool(diff), f'non-finite error {ea} / {eb}'
    rel_e = abs(ea - eb) / max(abs(ea), 1e-300)
    if not diff:
        return rel_e <= ERR_RTOL_SAME + 1e-14 / max(abs(ea), 1e-300), False, f'same counts, err rel diff {rel_e:.1e}'
    ca, cb = float(a[cost_key]), float(b[cost_key]); rel_c = abs(ca - cb) / max(abs(ca), 1e-300)
    ok = rel_c <= COST_RTOL_FLIP and rel_e <= ERR_RTOL_FLIP
    return ok, True, f'one-flip case: {cost_key} rel diff {rel_c:.2e}, err rel diff {rel_e:.1e}, counts {diff}'

def flip_report(cases):
    """markdown lines listing every R15 flipped case: cases = [(label, scheme, Nt, backend_a, backend_b, msg), ...]"""
    return [f'| {lab} | {sch} | {nt} | {ba} vs {bb} | {msg} |' for lab, sch, nt, ba, bb, msg in cases]
