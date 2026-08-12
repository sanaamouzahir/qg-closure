"""Post-reduction gate for the FPSq-chirp lockstep bundle (runs ON ORCD).

Verifies, BEFORE the bundle travels to the figure:
  * every float array in the bundle is fully finite (L016: np.isfinite,
    never truthiness; a NaN in any accumulator would mean a nonfinite
    frame was reduced -- sums propagate NaN, so finite sums == finite
    inputs for every frame that entered them);
  * the window is the lockstep stage window (t_start 23.85, T_shed
    3.712797..., 25 periods reached);
  * the product sha256 recorded by the reducer equals the relay-verified
    stage-stamp sha (LOCKSTEP_STAGE_OK.json), so the truth leg is the
    same bytes the twin ran against (L008: two independent producers);
  * pairing offsets inside tolerance (the reducer already hard-fails,
    reprinted here as evidence).
Prints a JSON line the caller archives with the figure record.
"""
import json

import numpy as np

BUNDLE = '/home/sanaamz/pull_fdns/sq07_subgrid_plus_brinkman.npz'
STAGE_SHA = ('ae7603f3bfa1ca9dff700e1a2c1abf52'
             'c1fd59801e8c44312f06ea317427ae8b')
T_START = 23.85
T_SHED = 3.712797236995479
PERIODS = 25.0

z = np.load(BUNDLE, allow_pickle=True)
nonfinite = {}
for k in z.files:
    a = z[k]
    if a.dtype.kind == 'f':
        n = int((~np.isfinite(a)).sum())
        if n:
            nonfinite[k] = n
assert not nonfinite, 'NONFINITE in bundle: %r' % nonfinite

assert str(z['product_sha256']) == STAGE_SHA, (
    'product sha %s != stage stamp %s' % (z['product_sha256'], STAGE_SHA))
t = np.asarray(z['stat_times'], float)
assert abs(float(z['t_start']) - T_START) < 1e-12
assert abs(float(z['T_shed']) - T_SHED) < 1e-8
reached = (t.max() - T_START) / T_SHED
assert reached > PERIODS - 0.1, 'window short: %.3f periods' % reached
assert float(z['pairing_offset_max']) <= float(z['pairing_tolerance'])

print('SQ07_VERIFY ' + json.dumps(dict(
    nonfinite=0,
    n_stats=int(z['n_stats']),
    t_window=[float(t.min()), float(t.max())],
    periods_reached=round(reached, 4),
    D=float(z['D']),
    n_m_rig=int(z['n_m_rig']),
    pairing_offset_max=float(z['pairing_offset_max']),
    pairing_tolerance=float(z['pairing_tolerance']),
    U_min=float(z['U_min']), U_max=float(z['U_max']),
    product_sha256=str(z['product_sha256']),
    slurm_job=str(z['slurm_job']))))
