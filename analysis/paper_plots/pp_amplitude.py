"""pp_amplitude.py -- the amplitude ratio `a`, and the rule that a norm is
not a ranking when correlation is lost.

CONVENTIONS section 6 calls `eps^2 = 1 + a^2 - 2*a*rho` a free consistency
check. Nothing in the repo took it until 2026-08-07, and the first time it
was taken it overturned a headline: the cape/sub Smagorinsky arms looked
14.5-17.0% better than no closure on `eps` while being 24.5% BELOW truth
amplitude at rho ~ 0. See docs/LIKE_FOR_LIKE_2026-08-07.md section 7.

THE FACT THIS MODULE EXISTS TO ENFORCE. Minimising eps^2 over amplitude gives
`a = rho`, so `eps_min = sqrt(1 - rho^2)`. At rho = 0 the best achievable eps
is 1 and it is attained by a DEAD FIELD (a = 0). Once correlation is lost,
`eps` ranks arms by how much energy they removed. Report `a`, and mark the
cell.

Validity: `rho` and `eps` must both come from `metrics.corr_rel` with
centered=False -- the identity holds for the UNCENTRED cosine only. Passing
the `corr_anom`/`rel_anom` pair here is a category error and `assert_identity`
will catch it if a direct amplitude is supplied.
"""
import math

RANKABLE_RHO = 0.2          # |rho| below this: norm not rankable
IDENTITY_TOL = 1e-6         # relative; measured worst case in practice 4.4e-16


def eps_floor(rho):
    """Smallest `eps` reachable at this correlation, over all amplitudes.
    Attained at a = rho; at rho = 0 it is 1.0, attained by predicting
    nothing."""
    r = min(max(float(rho), -1.0), 1.0)
    return math.sqrt(max(0.0, 1.0 - r * r))


def is_rankable(rho, thresh=RANKABLE_RHO):
    return abs(float(rho)) >= thresh


def rank_marker(rho, thresh=RANKABLE_RHO):
    """'' when the norm may be ranked, '!' when it may not. The number is
    never deleted -- only marked."""
    return '' if is_rankable(rho, thresh) else '!'


def amplitude_from(rho, eps, a_direct=None):
    """Amplitude ratio a = ||arm||/||truth||.

    Returns (a, source, detail). Prefers a DIRECTLY measured amplitude and
    uses it to CHECK the identity; falls back to inverting the identity, in
    which case the root choice is reported rather than silently taken.

    Root choice: a = rho +/- sqrt(rho^2 - 1 + eps^2). Validated on all 20
    real cells carrying a direct amplitude -- the '+' root matched to
    <= 1.8e-15 and the '-' root was wrong by O(1) to O(25) and negative in
    every low-rho cell. The '-' root is returned as a candidate ONLY when it
    is positive and the '+' root is not, which has never occurred in
    practice; if BOTH are positive the caller is told, because the
    inversion is then genuinely ambiguous and a direct amplitude is needed.
    """
    rho = float(rho)
    eps = float(eps)
    if a_direct is not None:
        a = float(a_direct)
        assert_identity(rho, eps, a)
        return a, 'direct', {'checked': True}
    disc = rho * rho - 1.0 + eps * eps
    if disc < 0.0:
        # only reachable from inconsistent inputs (e.g. a centered/uncentered
        # mix), so say so rather than returning a NaN that looks like data
        raise ValueError(
            f'no real amplitude satisfies the identity for rho={rho:.6g}, '
            f'eps={eps:.6g} (discriminant {disc:.3e}). Are rho and eps both '
            f'from metrics.corr_rel with centered=False?')
    s = math.sqrt(disc)
    ap, am = rho + s, rho - s
    both = (ap > 0) and (am > 0)
    if both:
        return ap, 'identity-ambiguous', {
            'root_plus': ap, 'root_minus': am,
            'why': ('both roots are positive, so the inversion cannot '
                    'identify the amplitude -- supply a_direct')}
    a = ap if ap > 0 else am
    return a, 'identity', {'root_plus': ap, 'root_minus': am,
                           'root_taken': '+' if a == ap else '-'}


def assert_identity(rho, eps, a, tol=IDENTITY_TOL):
    """CONVENTIONS section 6 free consistency check, per cell."""
    lhs = float(eps) ** 2
    rhs = 1.0 + float(a) ** 2 - 2.0 * float(a) * float(rho)
    rel = abs(lhs - rhs) / max(abs(lhs), 1e-30)
    assert rel <= tol, (
        f'eps^2 = 1 + a^2 - 2*a*rho VIOLATED by rel {rel:.3e}: '
        f'rho={rho:.6g} eps={eps:.6g} a={a:.6g} '
        f'(lhs {lhs:.6g} vs rhs {rhs:.6g}). Either the three numbers are '
        f'not from the same population/frame, or rho/eps are the CENTERED '
        f'pair (corr_anom/rel_anom), for which this identity does not hold.')
    return rel


def cell(rho, eps, a_direct=None):
    """One table cell, fully characterised. Use this in table builders so
    the amplitude and the rankability marker can never be omitted."""
    a, src, detail = amplitude_from(rho, eps, a_direct)
    return {'rho': float(rho), 'eps': float(eps), 'a': a,
            'a_source': src, 'a_detail': detail,
            'abs_a_minus_1': abs(a - 1.0),
            'eps_floor': eps_floor(rho),
            'rankable': is_rankable(rho), 'marker': rank_marker(rho)}


HEADER_NOTE = (
    'rho = uncentred correlation, eps = relative L2, a = ||arm||/||truth||. '
    'At zero correlation the minimum achievable eps is 1, attained by '
    'predicting NOTHING, so an arm nearer 1 is not necessarily nearer the '
    'truth. Cells marked "!" have |rho| < 0.2 and are NOT RANKABLE on eps: '
    'read rho and a instead. Identity eps^2 = 1 + a^2 - 2*a*rho asserted '
    'per cell (CONVENTIONS section 6).')
