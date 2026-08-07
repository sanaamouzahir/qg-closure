"""tests_metric_identity.py -- the CONVENTIONS section-6 identity, on the
REAL cells. Every (rho, eps, a_direct) below was read from a run's own
progress.csv on 2026-08-07; a_direct = om_arm_rms/om_truth_rms. FULL PRECISION on purpose: at
4-decimal rounding the identity fails at ~1e-5 and the check correctly
rejects it, which is how this fixture got caught the first time.

Guards three things:
  1. the identity holds per cell (it did: worst 4.4e-16 over 20 cells);
  2. inverting it recovers the measured amplitude, '+' root (validated);
  3. the rankability rule fires where correlation is lost -- the case that
     made Smagorinsky look 14.5-17.0% better on cape/sub while damping the
     field 24.5% below truth.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pp_amplitude as A

# member, run, point, rho, eps, a_direct
CELLS = [
    ('FPC-const', 'NR_ref_none_houli', '3T',
     0.13069286000407684, 1.3584490767655786, 1.0593825378950816),
    ('FPC-const', 'NR_ref_none_houli', 'last',
     0.04538873725966013, 1.4030744403861308, 1.030618671201418),
    ('FPC-const', 'NR_ref_smag_cs0.15_houli_20p', '3T',
     0.1259898986298084, 1.2327814440656248, 0.8578529619068644),
    ('FPC-const', 'NR_ref_smag_cs0.15_houli_20p', 'last',
     -0.19665513717863853, 1.4022897253689068, 0.8058864913106493),
    ('FPC-const', 'NR_ref_smag_cs0.15_20p', '3T',
     0.11238780039104351, 1.5752228635815553, 1.334663582539578),
    ('FPC-const', 'NR_ref_smag_cs0.15_20p', 'last',
     0.024498698662406178, 4.019915323882487, 3.9181241810915264),
    ('FPC-const', 'NR_ref_nn_houli', '3T',
     0.038110540774846685, 2.7000432471022204, 2.546433875104066),
    ('FPC-const', 'NR_ref_nn_houli', 'last',
     0.038110540774846685, 2.7000432471022204, 2.546433875104066),
    ('FPCape-const', 'NR_ref_none_houli_t45', '3T',
     0.03690766020998626, 1.2885090597277034, 0.850306561354158),
    ('FPCape-const', 'NR_ref_none_houli_t45', 'last',
     -0.017391391984924696, 1.4584799791106822, 1.0444307729663769),
    ('FPCape-const', 'NR_ref_smag_cs0.15_houli_11p', '3T',
     0.0075545837430152285, 1.1764103592216926, 0.6272306321906234),
    ('FPCape-const', 'NR_ref_smag_cs0.15_houli_11p', 'last',
     0.009096808313952936, 1.2476890605320605, 0.7552943315562083),
    ('FPCape-const', 'NR_ref_smag_cs0.15_11p', '3T',
     0.004139720991963283, 8.874067628499118, 8.821684357253572),
    ('FPCape-const', 'NR_ref_smag_cs0.15_11p', 'last',
     0.00037943041211805967, 12.06925486406292, 12.028135377290733),
    ('FPSub-sail_3900', 'NR_ref_none_houli_t45_8p', '3T',
     0.058780258139612865, 1.553669121885759, 1.249302353292922),
    ('FPSub-sail_3900', 'NR_ref_none_houli_t45_8p', 'last',
     0.13881405058847668, 1.5138238632472711, 1.283773451431001),
    ('FPSub-sail_3900', 'NR_ref_smag_cs0.15_houli_8p', '3T',
     0.14080101518587815, 1.2368052214688592, 0.8820918364766908),
    ('FPSub-sail_3900', 'NR_ref_smag_cs0.15_houli_8p', 'last',
     0.137248942692896, 1.2557942661904071, 0.9091663678537875),
    ('FPSub-sail_3900', 'NR_ref_smag_cs0.15_8p', '3T',
     0.007834050604933564, 12.147528420683196, 12.114134398095691),
    ('FPSub-sail_3900', 'NR_ref_smag_cs0.15_8p', 'last',
     0.009955218321581877, 12.641697050812557, 12.612042483171587),
]

fails = 0
print('%-16s %-30s %-5s %9s %9s %9s %9s %6s' % (
    'member', 'run', 'pt', 'rho', 'eps', 'a_direct', 'a_invert', 'mark'))
for mem, run, pt, rho, eps, ad in CELLS:
    try:
        res = A.assert_identity(rho, eps, ad)
    except AssertionError as e:
        print('IDENTITY FAIL', mem, run, pt, e)
        fails += 1
        continue
    ai, src, det = A.amplitude_from(rho, eps)          # no direct -> invert
    if src == 'identity-ambiguous':
        print('AMBIGUOUS', mem, run, pt, det)
        fails += 1
        continue
    if abs(ai - ad) > 1e-9:
        print('ROOT MISMATCH', mem, run, pt, ai, ad)
        fails += 1
    if det.get('root_taken') != '+':
        print('UNEXPECTED ROOT', mem, run, pt, det)
        fails += 1
    print('%-16s %-30s %-5s %9.4f %9.4f %9.4f %9.4f %6s' % (
        mem[:15], run[:29], pt, rho, eps, ad, ai, A.rank_marker(rho) or 'ok'))

# --- the rule itself -------------------------------------------------------
assert A.rank_marker(0.0454) == '!', 'near-zero rho must be marked'
assert A.rank_marker(-0.1967) == '!', 'negative near-zero rho must be marked'
assert A.rank_marker(0.4795) == '', 'rho 0.48 is rankable'
assert A.rank_marker(1.0000) == '', 'rho 1.0 is rankable'
assert abs(A.eps_floor(0.0) - 1.0) < 1e-15, 'eps floor at rho=0 must be 1'
assert A.eps_floor(1.0) < 1e-15, 'eps floor at rho=1 must be 0'

# a dead field at rho=0 attains eps=1: the pathology, stated as a test
A.assert_identity(0.0, 1.0, 0.0)
print('\ndead field at rho=0 gives eps=1 exactly -- the reason a norm cannot '
      'rank an uncorrelated arm')

# the centered/uncentered category error must be caught, not silently used
try:
    A.assert_identity(0.9, 0.1, 2.0)
    print('MISSED: inconsistent triple accepted')
    fails += 1
except AssertionError:
    print('inconsistent (rho, eps, a) triple correctly rejected')

print('\nFAILURES:', fails)
sys.exit(1 if fails else 0)
