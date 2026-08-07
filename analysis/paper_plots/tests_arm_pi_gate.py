"""Unit-test the re-specified _arm_pi_integrity against the REAL runs.

Each case is a run this audit classified from independent evidence
(launch timestamp / nosource-zero control / post-fix meta keys); the gate
must reproduce that classification. Numbers are the measured ones from
docs/INJECTION_AUDIT_2026-08-07.md.
"""
import sys
import types
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.modules.setdefault('pp_style', types.ModuleType('pp_style'))
import pp_rarm as R


class Case:
    def __init__(self, valid):
        self.valid = valid


def mk(arm_rms, truth_rms, npx=1000):
    v = np.ones(npx, dtype=bool)
    return ({'arm_s_Pi2': np.full(npx, arm_rms ** 2),
             'truth_s_Pi2': np.full(npx, truth_rms ** 2)}, Case(v))


V4 = 'nr_perfect_v4_injrec'
V3 = 'nr_perfect_v3'
NN = 'nr_nn_v2_fieldrec'

TESTS = [
    # (name, arm, recorder, arm_rms, truth_rms, extra_meta, expect_ok)
    ('NR_SGSBRINK_20P  post-fix, ratio 225 -> MUST PASS',
     'sgs_brink', V4, 234.6, 1.040,
     {'brink_split': {'max_rel_residual': 4.734777883227906e-16}}, True),
    ('NR_SGSBRINK sgs_brink but split identity loose -> FAIL',
     'sgs_brink', V4, 234.6, 1.040,
     {'brink_split': {'max_rel_residual': 5.8e-2}}, False),
    ('NR_SGSBRINK post-fix but no split recorded -> FAIL',
     'sgs_brink', V4, 234.6, 1.040, {}, False),
    ('NR_perfect_long  pre-fix recorder, exact arm -> FAIL (provenance)',
     'exact', V3, 234.5, 1.041, {}, False),
    ('NR_perfect_long  IF re-run post-fix -> PASS (no magnitude test)',
     'exact', V4, 234.5, 1.041, {}, True),
    ('NR_E_NOSOURCE  pre-fix nosource, arm Pi 5556 -> FAIL',
     'nosource', V3, 5556.0, 1.013, {}, False),
    ('nosource post-fix, arm Pi exactly 0 -> PASS',
     'nosource', V4, 0.0, 1.013, {}, True),
    ('nosource post-fix but arm Pi nonzero -> FAIL (identity)',
     'nosource', V4, 4083.0, 1.013, {}, False),
    ('NR_SGSONLY_20P  pre-fix sgsonly, ratio 4450 -> FAIL',
     'sgsonly', V3, 4628.0, 1.040, {}, False),
    ('sgsonly post-fix, ratio 4450 -> FAIL (closure-comparable magnitude)',
     'sgsonly', V4, 4628.0, 1.040, {}, False),
    ('sgsonly post-fix, ratio 0.6 (real Pi_jac) -> PASS',
     'sgsonly', V4, 0.606, 1.040, {}, True),
    ('mseas NR_ref_nn_houli  nn, ratio 16.95 -> PASS',
     'nn', NN, 17.06, 1.007, {}, True),
    ('nn arm with ratio 298 (NN_case1_LONG blow-up) -> FAIL',
     'nn', NN, 309.5, 1.037, {}, False),
    ('NR_HL_NN  pre-fix hybrid, ratio 15820 -> FAIL (provenance)',
     'hybrid', V3, 16020.0, 1.013, {}, False),
    ('hybrid post-fix -> PASS (source-convention, no magnitude test)',
     'hybrid', V4, 16020.0, 1.013, {}, True),
    ('arm_is_injected_field flag alone satisfies provenance',
     'commut', '', 233.2, 1.013,
     {'Pi_convention': {'arm_is_injected_field': True}}, True),
]

fails = 0
for name, arm, rec, a, t, extra, expect in TESTS:
    z, case = mk(a, t)
    meta = {'sgs_mode': arm, 'recorder_version': rec}
    meta.update(extra)
    out = R._arm_pi_integrity(z, 1.0, case, meta)
    ok = out['ok']
    status = 'ok ' if ok == expect else 'BAD'
    if ok != expect:
        fails += 1
    print('%s | %-62s | ok=%-5s expect=%-5s ratio=%-9s mag_test=%s'
          % (status, name[:62], ok, expect,
             'n/a' if out['ratio'] is None else '%.4g' % out['ratio'],
             out['magnitude_test_applies']))
    if not ok:
        print('        why: %s' % out['why'][:130])

print()
print('FAILURES:', fails)
sys.exit(1 if fails else 0)
