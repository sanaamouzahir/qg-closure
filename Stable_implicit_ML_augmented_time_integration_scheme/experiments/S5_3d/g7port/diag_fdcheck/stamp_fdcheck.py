"""stamp_fdcheck.py -- write the two provenance tables of the FD-check confirmation run (L017), laptop only (needs git):
  (1) GATE in fdcheck_tgv_r0.py: sha256 of the commit-48ad6384 bytes (`git show 48ad6384:./<path>`) of every file Job 1
      ran = the chk gates of g7port_job1_data.slurm AT 48ad6384 (without g7port_stages.sh: not run here) + EXTRA below
      (modules Job 1 imported without a gate);
  (2) the chk lines of fdcheck_tgv_r0.slurm: the sha256 of this folder's runtime file (the driver) as it is now.
  python -B experiments/S5_3d/g7port/diag_fdcheck/stamp_fdcheck.py [--check]   (--check: verify, exit 1 on a mismatch
  or a CR byte)"""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
BASE = '48ad6384e5145a6886e7d036afda871fdeeb1920'
JOB1 = 'experiments/S5_3d/g7port/job/g7port_job1_data.slurm'
SKIP = ('experiments/S5_3d/g7port/job/g7port_stages.sh',)
# ungated modules Job 1 imported (found by the laptop smoke of the real TGV path: provenance.unanchored), at 48ad6384
#   (28 Oct laptop smoke, real TGV point at 8^3: every repo module imported from inside SI or from the experiments tree,
#   the third-party JAX-Fluids package excepted; each is tracked at 48ad6384 and equal there to the laptop main tree)
EXTRA = [
    'integrators/__init__.py', 'integrators/rhs/__init__.py', 'integrators/scheme/__init__.py',
    'experiments/E12_cheap_variant_decisive/code/e12_gpu.py',
    'experiments/E15_final_config_validation/code/e15_gpu.py',
    'experiments/E17_tgv_linear_weights/code/e17_gpu.py',
    'experiments/E1_ad_rung_cost/code/e1_wrapper.py',
    'experiments/E3_step_size_resolution/code/e3_common.py',
    'experiments/E4_followups/code/e4_krylov.py',
    'experiments/E6_scheme_ml_free/code/e6_core.py',
    'experiments/E6_scheme_ml_free/code/e6_paths.py',
    'experiments/E6_scheme_ml_free/code/e6_scheme.py',
    'experiments/E6_scheme_ml_free/code/e6_weights.py',
    'experiments/X3_numerics_lane/code/item1_heatpc/x3_heatpc.py',
    'experiments/cost_step_count_run_stats/code/e2_common.py',
    'experiments/cost_step_count_run_stats/code/e2_krylov.py',
    'experiments/cost_step_count_run_stats/code/e2_paths.py',
    'experiments/cost_step_count_run_stats/code/e2_weno_tangent.py',
    'experiments/cost_step_count_run_stats/code/e2_wrapper.py',
    'experiments/krylov_builtin_vs_own/code/kb_common.py',
    'experiments/krylov_builtin_vs_own/code/kb_paths.py',
    'experiments/krylov_builtin_vs_own/code/kb_results.py',
    'experiments/krylov_builtin_vs_own/code/m_kb.py',
    'experiments/krylov_builtin_vs_own/code/m_tarm.py',
]
# Ungated modules whose ORCD bytes (the ones Job 1 actually imported) differ from 48ad6384's: the ORCD sha is pinned
# instead.  Admitted only if the ORCD file's mtime precedes Job 1's start (Slurm 27092384, 2026-10-28T13:52:30), so
# Job 1 imported exactly these bytes.  29 Oct dry run: the only one of the 59 (LOG.md section 33, takeover).
#   e17_gpu.py: ORCD mtime 2026-10-09 10:30:51 -0400; the E17 lane's uncommitted 9 Oct fix (stage order, poly_tests
#   record); not on the scheme arithmetic path.
ORCD_RAN = {
    'experiments/E17_tgv_linear_weights/code/e17_gpu.py':
        '662573612bdbb87dc62da00dd1624fddec4eb3e49b0e329553e12efbd78da524',
}
DRIVER = 'fdcheck_tgv_r0.py'
SLURM = 'fdcheck_tgv_r0.slurm'
RUNTIME = ['experiments/S5_3d/g7port/diag_fdcheck/' + DRIVER]
GB, GE = '#GATE-BEGIN (stamp_fdcheck.py)', '#GATE-END'
SB, SE = '#SHA-BEGIN (stamp_fdcheck.py)', '#SHA-END'


def at_base(path):
    return subprocess.run(['git', '-C', SI, 'show', '%s:./%s' % (BASE, path)], capture_output=True, check=True).stdout


def job1_gated():
    out = []
    for line in at_base(JOB1).decode().split('\n'):
        if line.startswith('chk $D/'):
            p = line.split()[1][len('$D/'):]
            if p not in SKIP:
                out.append((p, line.split()[2]))
    return out


def gate_lines():
    rows = []
    for p, want in job1_gated():
        got = hashlib.sha256(at_base(p)).hexdigest()
        if got != want:                                  # the commit's bytes must be the bytes Job 1 gated
            raise SystemExit('48ad6384:%s is %s, Job 1 gated %s' % (p, got, want))
        rows.append((p, got))
    for p in EXTRA:
        rows.append((p, ORCD_RAN.get(p) or hashlib.sha256(at_base(p)).hexdigest()))
    out = ['GATE = {']
    for p, h in rows:
        out += ["    '%s':" % p, "        '%s'," % h]
    return out + ['}']


def chk_lines():
    out = []
    for p in RUNTIME:
        with open(os.path.join(SI, p), 'rb') as fh:
            out.append('chk $D/%s %s' % (p, hashlib.sha256(fh.read()).hexdigest()))
    return out


def splice(path, b, e, new, check):
    with open(path, encoding='utf-8') as fh:
        L = fh.read().split('\n')
    i, j = L.index(b), L.index(e)
    if check:
        return L[i + 1:j] == new
    L[i + 1:j] = new
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(L))
    return True


def main(check=False):
    bad = 0
    for f in (DRIVER, SLURM, os.path.basename(__file__), 'test_fdcheck_tgv_r0.py'):
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            with open(p, 'rb') as fh:
                if b'\r' in fh.read():
                    print('CR byte in', f)
                    bad += 1
    if not splice(os.path.join(HERE, DRIVER), GB, GE, gate_lines(), check):
        print('STALE gate table in', DRIVER)
        bad += 1
    if not splice(os.path.join(HERE, SLURM), SB, SE, chk_lines(), check):   # after (1): the driver's final bytes
        print('STALE chk lines in', SLURM)
        bad += 1
    if not check:
        print('stamped %s (%d gated files) and %s (%d chk lines)' % (DRIVER, len(job1_gated()) + len(EXTRA), SLURM,
                                                                      len(RUNTIME)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main('--check' in sys.argv[1:]))
