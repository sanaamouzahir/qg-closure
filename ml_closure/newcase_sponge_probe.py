"""newcase_sponge_probe.py -- reconcile the sponge geometry against the cape.

Written because two of my own numbers disagreed (L003): the geom probe
reported x_gap_to_left_sponge = 1 cell (a sponge-supported column right next
to the body) AND frac_body_in_sponge = 0 with max chi_sponge on the body
= 0.  Both cannot be a useful description of the same field, so the field
itself is dumped here rather than a verdict being written.

Read-only.  Sponge built by the PRODUCTION builder with the run's own yaml
params (L011); no re-implementation.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from newcase_preflight import fine_masks, read_params            # noqa: E402
from refilter_specg import SPONGE_THRESH                          # noqa: E402


def probe(run_dir):
    p = read_params(run_dir)
    chi, sp, _g, _d, _c = fine_masks(run_dir, p)
    L = float(p['grid']['Lx'])
    N = chi.shape[-1]
    d = L / N
    ys = (np.arange(N) + 0.5) * d
    xs = (np.arange(N) + 0.5) * d
    ob = chi > 0.5

    body_cols = np.where(ob.any(axis=0))[0]
    cpk = int(np.argmax(ob.sum(axis=0)))
    out = {
        'run': str(run_dir),
        'bc': p.get('bc'),
        'body_x_range': [float(xs[body_cols.min()]), float(xs[body_cols.max()])],
        'body_rows_at_peak_col': [int(np.where(ob[:, cpk])[0].min()),
                                  int(np.where(ob[:, cpk])[0].max())],
        'chi_obs_first5_at_peak_col': [float(v) for v in chi[:5, cpk]],
        'chi_sponge_first5_at_peak_col': [float(v) for v in sp[:5, cpk]],
        'chi_sponge_col_profile_at_peak_col_max': float(sp[:, cpk].max()),
        'chi_sponge_on_body_max': float(sp[ob].max()),
        # where the sponge lives, per axis, ON THE BODY'S x WINDOW ONLY
        'sponge_rows_in_body_window':
            [int(i) for i in np.where(
                (sp[:, body_cols.min():body_cols.max() + 1] > SPONGE_THRESH)
                .any(axis=1))[0][:6]],
        'n_sponge_rows_in_body_window':
            int(((sp[:, body_cols.min():body_cols.max() + 1] > SPONGE_THRESH)
                 .any(axis=1)).sum()),
        # global support, per axis
        'sponge_x_support_frac': [float(xs[np.where(
            (sp > SPONGE_THRESH).any(axis=0))[0].min()] / L),
            float(xs[np.where((sp > SPONGE_THRESH).any(axis=0))[0].max()] / L)],
        'sponge_y_support_frac': [float(ys[np.where(
            (sp > SPONGE_THRESH).any(axis=1))[0].min()] / L),
            float(ys[np.where((sp > SPONGE_THRESH).any(axis=1))[0].max()] / L)],
        'sponge_cols_left_of_body_max_over_y':
            float(sp[:, :body_cols.min()].max()),
        # the discriminating slice: sponge at the row where the body is,
        # restricted to the body's own columns
        'sponge_max_in_body_bbox':
            float(sp[:int(np.where(ob.any(axis=1))[0].max()) + 1,
                     body_cols.min():body_cols.max() + 1].max()),
        'sponge_thresh': SPONGE_THRESH,
    }
    # x-sponge support measured BELOW the top seam band (the seam spans all
    # x, so a whole-column test cannot see the inlet/outlet strips at all --
    # that is what made the first clearance metric meaningless).
    seam_lo = int(0.8 * N)
    mid = sp[:seam_lo]
    on_cols = np.where((mid > SPONGE_THRESH).any(axis=0))[0]
    left = on_cols[on_cols < N // 2]
    right = on_cols[on_cols > N // 2]
    x_l = float(xs[left.max()]) if left.size else None
    x_r = float(xs[right.min()]) if right.size else None
    D = 2.0 * np.sqrt(ob.sum() * d * d / np.pi)
    out.update({
        'seam_band_row_lo_frac': 0.8,
        'x_left_sponge_edge': x_l,
        'x_right_sponge_edge': x_r,
        'upstream_clearance': (float(xs[body_cols.min()]) - x_l) if x_l else None,
        'upstream_clearance_over_D':
            ((float(xs[body_cols.min()]) - x_l) / D) if x_l else None,
        'downstream_clearance': (x_r - float(xs[body_cols.max()])) if x_r else None,
        'downstream_clearance_over_D':
            ((x_r - float(xs[body_cols.max()])) / D) if x_r else None,
        'D_fine_here': float(D),
    })
    return out


if __name__ == '__main__':
    for rd in sys.argv[1:]:
        print(json.dumps(probe(rd), indent=2, default=float))
