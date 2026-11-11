"""seam_gate.py -- the continuity GATE of every movie join (incident 10 Nov: the weak-heater movie joined a pre-run onto
a window started from another solver's state; seam rho_u rel l2 0.22 vs one-frame change 1e-3).  numpy only.

A join = a later movie segment that starts at time t_s, after an earlier segment.  Three states:
  landing  the EARLIER segment's own state at t_s (not shown in the movie; the run's landing file)
  first    the later segment's first frame (at t_s)
  nxt      the later segment's second frame (one frame interval later)
Per field f (rho, rho u, rho v, rho w, E):  seam_f = ||landing_f - first_f||,  scale_f = ||nxt_f - first_f||  (l2; the
two share the reference first_f, so seam_f / scale_f is also the ratio of the relative l2 errors).
ratio = max_f seam_f / scale_f;  the join passes iff ratio <= FACTOR (10) and the two times agree.  A refused join is
never rendered: the caller writes FAILED json and exits nonzero.
"""
import math

import numpy as np

FACTOR = 10.0
FIELDS = ("rho", "rho_u", "rho_v", "rho_w", "E")


def _l2(a):
    return float(np.sqrt(np.sum(np.asarray(a, dtype=np.float64) ** 2)))


def gate(landing, first, nxt, t_landing=None, t_first=None, factor=FACTOR):
    """-> (ok, record).  States (5, N, N, N) float64."""
    landing, first, nxt = (np.asarray(x, dtype=np.float64) for x in (landing, first, nxt))
    assert landing.shape == first.shape == nxt.shape and landing.shape[0] == 5, (landing.shape, first.shape, nxt.shape)
    per = {}
    worst = 0.0
    for i, n in enumerate(FIELDS):
        ref = _l2(first[i])
        s, c = _l2(landing[i] - first[i]), _l2(nxt[i] - first[i])
        r = 0.0 if s == 0.0 else (s / c if c > 0.0 else math.inf)
        per[n] = dict(seam_rel_l2=s / ref if ref > 0 else None, one_frame_rel_l2=c / ref if ref > 0 else None,
                      seam_abs_l2=s, one_frame_abs_l2=c, ratio=r, bit_equal=bool(np.array_equal(landing[i], first[i])))
        worst = max(worst, r)
    t_ok = True
    if t_landing is not None and t_first is not None:
        t_ok = abs(float(t_landing) - float(t_first)) <= 1e-12 * max(1.0, abs(float(t_first)))
    ok = bool(worst <= factor and t_ok)
    rec = dict(ok=ok, factor=factor, max_ratio=worst, t_landing=t_landing, t_first=t_first, times_agree=t_ok,
               bit_equal=bool(np.array_equal(landing, first)), fields=per,
               rule="join passes iff max over fields of ||landing - first|| / ||next - first|| <= %g and the times "
                    "agree; else the movie is refused (never rendered)" % factor)
    return ok, rec
