"""experiments/S5_3d/g7port/diag_fdcheck/fdcheck_tgv_r0.py -- the confirmation run of Job 1's one failed FD check
(Slurm 27092384: TGV_V00.305_k0.0286, rung r0, record r_0: e_L 7.7e-2 > tol 1e-2, L_size 4.8e-9).  Design:
job1_results/FDCHECK_DIAGNOSIS.md section 4; decision rule: AUTONOMY_ORDERS_20261029.md item 3 (pre-registered).

Question: is the 7.7 % mismatch between the analytic dL/du part dA of the full Newton operator and its finite difference a
solve-tolerance floor (it must shrink with SOLVE_TOL) or a real formula error (it does not depend on SOLVE_TOL)?

What it does (one process, one GPU):
  0. Provenance gate (L017): every file Job 1 ran (its 35 sha-gated code / data files, plus the ungated modules it
     imported) must have the bytes of commit 48ad6384 (table GATE below, written by stamp_fdcheck.py from
     `git show 48ad6384:<path>`).  Any difference -> exit 4 before anything is computed.  After the imports, every
     imported repo file is hashed again and written to the output json; at the end the gate is re-checked.
  1. Rebuild the step history of the record by marching the case from t = 0 with the Job 1 code (data.make_case,
     data.scheme rule g7, march3.march start 'ramp1d', the rung's dt) to the stored step t_step (the record's ctx spool
     was deleted by Job 1).  Assert: the rebuilt u_n equals the record's 'un' to <= 1e-12 (max-norm relative); the
     pass map at the record's iterate gives d = Phi(u) - u equal to the record's 'dup' to <= 1e-10 (scheme norm, as
     data.newton_target's d_recompute_rel).
  2. Job 1's own check data.fd_one rerun as is (SOLVE_TOL 1e-12): its e_L against the stored meta value.
  3. A parameterised copy of fd_one (same arithmetic: data._fd_step, data._rmax, rhem3 pass_map_full, hist_ops) for
     every SOLVE_TOL x eps_rel x direction; directions = white noise of seeds 1..4 (seed 1 = Job 1's) + one smooth
     energy-row direction.  The copy at (1e-12, eps_rel 1e-3, seed 1) must equal data.fd_one's e_L.
  4. Measured floors (not the noise_L model): dA at tol vs dA at the tightest tol; the L-part G's, FD_L and its
     Richardson value at tol vs the tightest tol.  Every shifted solve's achieved true residual is logged per cell
     (tolerance reached within SOLVE_MAXIT or not).
  5. The verdict by the pre-registered rule on the seed-1 white-noise direction at eps_rel 1e-3 (Job 1's cell):
        NOISE        e_L(1e-13) <= 0.02 and e_L drops >= 3x per decade of SOLVE_TOL (1e-11 -> 1e-12 -> 1e-13)
        REAL ERROR   e_L(1e-13) >= 0.05
        INCONCLUSIVE otherwise (and on any non-finite value).
     The same rule is applied to every other (direction, eps) cell and reported alongside (not the verdict).

  python -B experiments/S5_3d/g7port/diag_fdcheck/fdcheck_tgv_r0.py --root <records root> --split val
      --case TGV_V00.305_k0.0286 --rung 0 --record r_0 --tols 1e-11 1e-12 1e-13 --eps 1e-2 3e-3 1e-3 3e-4 1e-4
      --seeds 1 2 3 4 --smooth-dir energy --out <json> --work <scratch dir>      [--dry-run: gates + inputs only, no jax]
Run from the SI root.  Never on a login node except --dry-run.  Read-only on the record root."""
import argparse
import hashlib
import json
import math
import os
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if SI not in sys.path:
    sys.path.insert(0, SI)

BASE_COMMIT = '48ad6384e5145a6886e7d036afda871fdeeb1920'      # the code Job 1 (Slurm 27092384) ran
RECORD_SET = 'n2_v3_3d_base'                                  # data.record_set of a base split (asserted in the run)
UN_TOL, D_TOL, COPY_TOL = 1e-12, 1e-10, 1e-9                  # rebuild checks; copy vs data.fd_one (relative)
# the pre-registered rule (AUTONOMY_ORDERS_20261029.md item 3)
RULE_TOLS = (1e-11, 1e-12, 1e-13)
NOISE_MAX, REAL_MIN, DROP_MIN = 0.02, 0.05, 3.0
RULE_TEXT = ('NOISE if e_L(1e-13) <= 0.02 and e_L drops >= 3x per decade of SOLVE_TOL (1e-11 -> 1e-12 -> 1e-13); '
             'REAL ERROR if e_L(1e-13) >= 0.05; otherwise INCONCLUSIVE')

# The bytes of commit 48ad6384 of every file Job 1 ran: its 35 sha-gated files (g7port_job1_data.slurm at 48ad6384,
# without g7port_stages.sh, which this driver does not run) and the ungated modules it imported.  Machine-written by
# stamp_fdcheck.py from `git show 48ad6384:<path>`, except the ungated modules in its ORCD_RAN (the ORCD bytes Job 1
# actually imported, older than Job 1's start); never edited by hand.  Paths relative to the SI root.
#GATE-BEGIN (stamp_fdcheck.py)
GATE = {
    'ml3d/g7/__init__.py':
        'ebdb19239f18d5e29eb38dd76a6381ef1ece78125b186f4568eacd2df8544842',
    'ml3d/g7/features.py':
        '2d3c8ad0afecdcacafc244bc554630c63db4c9f844ea1cc78c68eae20fd67e60',
    'ml3d/g7/models.py':
        '058ed12282e16fb7ad8c76878af06969953421b885bd778f6820d50ee8518260',
    'ml3d/g7/data.py':
        '31e87e0f5d8fa6fa719cbfb7cb67b732cd5433b4d2bcf21f5daeb4881a95fcc0',
    'ml3d/g7/train.py':
        '8fcf2732598c2d8ae1b47bf56de3bf2e0cbd43b9129ea81b5a41f4e611f36c68',
    'ml3d/g7/validate.py':
        'd9faff5a15c3715a3b5a70eb017ae530cb654e39799fc7496fe42bff5d287692',
    'ml3d/g7/init_dil2t_c23_o5_d3_seed0.npz':
        '78077e3cf04aade3281416692f3282824401f87685486bfc43add7e0cb58a7a4',
    'ml3d/__init__.py':
        '2e30c00be86ddc21b26cea37beec70a0e7a965c81348284c1b37fc265beade16',
    'ml3d/fields3d.py':
        '371fd3b39c0e4d32f985948b384f19eabd5fe1b65dcd721bf5bb6881a4ff2404',
    'ml3d/features3d.py':
        '7928c5c65be67dec233554be6fdbed033017a10a9d0f2fe93c7ab314f7d69765',
    'ml3d/toy3d.py':
        '044f371c0574cd979adaddc8b8ee4e476437dab63c02156ff0c63212584acb4c',
    'integrators/scheme/rhem3.py':
        '04dc7b0f2f5dc4b555a13d195c0e80e4e3223b00d97258062ab65dc1d5daed4f',
    'integrators/scheme/rhem2.py':
        'fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2',
    'integrators/scheme/march3.py':
        '3aee132d5ffa156c572f7de1e16f3fbf7f281afbb4f9d4b916c5b7cb45db1a97',
    'integrators/tools/ledger3d.py':
        '0b618b8862084bcdb1ee228096dcbaca5d9877bdf6bf00a086645c836dd041b1',
    'integrators/rhs/jaxfluids_heat.py':
        'd6b32bf8f6a2ea929354206d03cb6c8bcf8264cbedc3bfb93a018e7eb2714ea9',
    'integrators/weights/rhem3_Q23.json':
        'be7f263fcfa4f3db6f75e35e46fdfba2eeea7a23901529178f0fa1f8b02c1596',
    'integrators/weights/rhem2_E3.json':
        'f4a60f0b504bb128e9e54fa30b9e7322530b5f539b453ad45deab2a457106f9b',
    'integrators/weights/SHA256.txt':
        '8ebc6b263546db548ea85e305cf20e2e2c7ba1ea1959c8b207c962885a41865a',
    'experiments/S5_3d/code/s5_run.py':
        '0db32318ea1d1fd269ccd0c9279a81b4da8bf2e6243644074e077ffb6472ef6a',
    'experiments/S5_3d/code/e31ctx.py':
        '90cd9d3d9e042007a81f84e7e798eb53730f07c380e75ad192389bda00195d8c',
    'experiments/S5_3d/code/kcache.py':
        'b8004f8d1ce3e3ab68730d7fdb1cb4b1d892a28fffa8ebf0a03e896b4c3ad73e',
    'ml3d/g7/families.py':
        '87c312303ae2c4e00a97fe179f7bf984bfcb90fb069b490024bdfaeca8d3ff4e',
    'ml3d/g7/init_dil2t_sep_c23_o5_seed0.npz':
        '4528f34f02c3b93351c68b6987b534b68ff5708237a119b0254c9977e72bb48c',
    'experiments/S5_3d/code/ctx16.py':
        'ef102749106e36d62e8697deb2a224ab3dc9323ca22cb9a9f5461568607fbd71',
    'integrators/baseline/rk3.py':
        '068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab',
    'experiments/P3_physics_variety/shared_code/p3_cases.py':
        '68e5b4f9b31e3c741cc3a2bde6638c2b8d4308a9287ac8c906004b2d542a87f6',
    'experiments/P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/setup/case_KH_k2_64.json':
        '073a0f0e96330ea7aa33eafd9a7199e714a431c116f3ab35a8f73183a9593c8d',
    'experiments/P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/setup/numerical_setup.json':
        'bc774983d4dc30d8ccf47d7af1bb131df5bfad4898021b4b32868771e8ea8a70',
    'experiments/P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/case_TGV_k2_64.json':
        '2d8cb3ffeeeb9686365078033cdd8e695967f425bfa3e24260986deb15746932',
    'experiments/P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/numerical_setup.json':
        'bc774983d4dc30d8ccf47d7af1bb131df5bfad4898021b4b32868771e8ea8a70',
    'experiments/P3_physics_variety/cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/runs/N64_t0.72/setup/case_SLABp_k2_64.json':
        '218097fb9e3cf7c33f70a51e6f5b3a7fbaf74e1a05a079980aa7f5e673696b0f',
    'experiments/P3_physics_variety/cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/runs/N64_t0.72/setup/numerical_setup.json':
        'bc774983d4dc30d8ccf47d7af1bb131df5bfad4898021b4b32868771e8ea8a70',
    'experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/setup/case_10k0_64.json':
        '56ff423626575bde27a5827533157500d404aa8b9ad3165fb215b1713da9a141',
    'experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/setup/numerical_setup.json':
        'aaae1b55463b101a7f6079094497bd537d495e74aea1d994faac958ed78c0e6e',
    'integrators/__init__.py':
        'e8d7e0179deb26bb30cc496ae24ead97f3eecef1596d8097d114379cd94570ad',
    'integrators/rhs/__init__.py':
        '39e1abccd7956409f9bd75818e8accd2079ac0bf17f6daf5dd26c8c82694ad08',
    'integrators/scheme/__init__.py':
        '76a60369d29485e9fe0f790a032800dbfa78ee4f9db99d4593e05d119bc49281',
    'experiments/E12_cheap_variant_decisive/code/e12_gpu.py':
        'f7c4cfa1bf90ae958af1a909c8a9a164a6bcf2e688967703c87c617fb74f3d65',
    'experiments/E15_final_config_validation/code/e15_gpu.py':
        '62dcf6af50116203fae5d8c639e491e7a3b1a34fffe2247875ed3727090e640e',
    'experiments/E17_tgv_linear_weights/code/e17_gpu.py':
        '662573612bdbb87dc62da00dd1624fddec4eb3e49b0e329553e12efbd78da524',
    'experiments/E1_ad_rung_cost/code/e1_wrapper.py':
        'fb5dfc72cc091bbc2a3d6219991ae1ab93a7841d2668dffde14962a5c8fc50d0',
    'experiments/E3_step_size_resolution/code/e3_common.py':
        'd8d2579b4d1e80483e499e77f3d4b950d86e8da24f1da4ebe22f7a1932d077ba',
    'experiments/E4_followups/code/e4_krylov.py':
        'b32395919d7dee2ac8e1b0d4096a9bcc88b0bfbb4fbbc2ccce31934ac4cee73a',
    'experiments/E6_scheme_ml_free/code/e6_core.py':
        '24745d28fc680354fc7e66b12736c190ac06ec0a3a00b814925cee3dc5f4b0da',
    'experiments/E6_scheme_ml_free/code/e6_paths.py':
        '1e5469f2478c5f0022d383b35a125e2a28c165c90d17891ebaddaf38bfe95a11',
    'experiments/E6_scheme_ml_free/code/e6_scheme.py':
        'ac8976a05e2f98341e2851103c1e60cbc11405dabf227530ef9bd589e38321f4',
    'experiments/E6_scheme_ml_free/code/e6_weights.py':
        'da5c2d393389a9f38f6076c5119a022a923068b8aa06e53ef2e354925fcc87c6',
    'experiments/X3_numerics_lane/code/item1_heatpc/x3_heatpc.py':
        '3151edd6f28a0f2089dc71e6e0de1c55f87f0435c17d8a2d6275a65d6dafd15f',
    'experiments/cost_step_count_run_stats/code/e2_common.py':
        '1795083ab489436b73abafa43fff4d459d8ec5bcb9bfc2d01681f7ba911ac325',
    'experiments/cost_step_count_run_stats/code/e2_krylov.py':
        '72d822c3980868f3a8ae64f7130e729d13493a365553d68207f75d05a9f16673',
    'experiments/cost_step_count_run_stats/code/e2_paths.py':
        '09ed2c7799024c48fe825d9a33a97d914fed1eb2de1e70f4a2e44014b2039365',
    'experiments/cost_step_count_run_stats/code/e2_weno_tangent.py':
        '7b17c953f23813653c3fd83d08b85ab80d85f75a64dcb1a95d39a133b01c0799',
    'experiments/cost_step_count_run_stats/code/e2_wrapper.py':
        'a4a8f4699635bd22468bc187c95419f62e5bc8cccf1a3922dd366a9ac5102671',
    'experiments/krylov_builtin_vs_own/code/kb_common.py':
        '357445cdb32100fb39e74f651ed10b8cd13164f8bb8561895f3254d9e29128ba',
    'experiments/krylov_builtin_vs_own/code/kb_paths.py':
        '5f86a3f8d79bc01ba6cef8f8b695f9df3e8b87cd18c577fc8bfde1bf9de61449',
    'experiments/krylov_builtin_vs_own/code/kb_results.py':
        'd8ce73525fbf2c8e54047554d2470cab1b1e5db812e0f6240c088c2a57ee81c8',
    'experiments/krylov_builtin_vs_own/code/m_kb.py':
        'b2bcc7d9ebfa6bf0c7715e6381bc8f31d28b11f784839d113a1a146dff679cc4',
    'experiments/krylov_builtin_vs_own/code/m_tarm.py':
        '248498889613bebc68e96e64b228199f44066e3b031309db295f7292892653d7',
}
#GATE-END


# ------------------------------------------------------------------------------------------------ provenance
def sha256(p):
    with open(p, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def gate_check(si=SI):
    """[(path, want, got or 'missing')] of every GATE file whose deployed bytes differ from 48ad6384"""
    bad = []
    for rel_, want in sorted(GATE.items()):
        p = os.path.join(si, rel_)
        got = sha256(p) if os.path.isfile(p) else 'missing'
        if got != want:
            bad.append((rel_, want, got))
    return bad


def _under(p, d):
    p, d = os.path.normcase(os.path.realpath(p)), os.path.normcase(os.path.realpath(d))
    return p == d or p.startswith(d.rstrip(os.sep) + os.sep)


def imported_files(si=SI):
    """{SI-relative path: sha256} of every module file now imported from inside the SI tree (on ORCD the experiments tree
    of the run lies inside SI), plus {'experiments/<rel>' or absolute path: sha256} of those imported from an experiments
    tree outside SI (the laptop tests)"""
    exp = os.environ.get('S5_EXPERIMENTS') or os.environ.get('INTEGRATORS_EXPERIMENTS')
    out, outside = {}, {}
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if not f or not f.endswith('.py') or not os.path.isfile(f):
            continue
        fs = os.path.realpath(f).replace(os.sep, '/')
        if 'site-packages/' in fs or '/env/' in fs or 'jaxfluids_upstream/' in fs:    # third party (the venv is in SI)
            continue
        if _under(f, si):
            out[os.path.relpath(os.path.realpath(f), os.path.realpath(si)).replace(os.sep, '/')] = sha256(f)
        elif exp and _under(f, exp):
            outside['experiments/' + os.path.relpath(os.path.realpath(f), os.path.realpath(exp)).replace(os.sep, '/')] = \
                sha256(f)
    return dict(sorted(out.items())), dict(sorted(outside.items()))


def import_mismatch():
    """[(key, want, got)] of every IMPORTED module file (wherever it was imported from) that is in GATE with other bytes:
    catches a module loaded from another place than <SI>/<path> (e.g. an experiments tree outside SI)"""
    inside, outside = imported_files()
    return [(k, GATE[k], h) for k, h in sorted(list(inside.items()) + list(outside.items())) if k in GATE and GATE[k] != h]


def provenance(si=SI):
    dc = os.path.join(si, 'DEPLOY_COMMIT.txt')
    head = None
    if os.path.isfile(dc):
        with open(dc) as fh:
            head = fh.readline().strip()
    return dict(base_commit=BASE_COMMIT, driver=os.path.relpath(os.path.abspath(__file__), si).replace(os.sep, '/'),
                driver_sha256=sha256(os.path.abspath(__file__)), deploy_commit_txt=head, si_root=si,
                n_gated=len(GATE), host=socket.gethostname(), slurm_job=os.environ.get('SLURM_JOB_ID'),
                slurm_restarts=os.environ.get('SLURM_RESTART_COUNT'), argv=sys.argv[1:],
                xla_flags=os.environ.get('XLA_FLAGS'), s5_solve_tol_env=os.environ.get('S5_SOLVE_TOL'),
                time=time.strftime('%Y-%m-%dT%H:%M:%S'))


# ------------------------------------------------------------------------------------------------ the verdict (pure)
def rule(e_by_tol):
    """the pre-registered rule on {tol: e_L} (tols 1e-11, 1e-12, 1e-13) -> dict(verdict, e_L, drops, why)"""
    try:
        e = [float(e_by_tol[t]) for t in RULE_TOLS]
    except (KeyError, TypeError, ValueError):
        return dict(verdict='INCONCLUSIVE', why='missing tolerance(s): need %s' % (RULE_TOLS,), e_L=None, drops=None)
    if not all(math.isfinite(x) and x >= 0.0 for x in e):
        return dict(verdict='INCONCLUSIVE', why='non-finite or negative e_L', e_L=e, drops=None)
    drops = [e[0] / e[1] if e[1] > 0 else math.inf, e[1] / e[2] if e[2] > 0 else math.inf]
    if e[2] <= NOISE_MAX and all(d >= DROP_MIN for d in drops):
        v, why = 'NOISE', 'e_L(1e-13) %.3g <= %g and drops %.3gx, %.3gx >= %gx per decade' % (
            e[2], NOISE_MAX, drops[0], drops[1], DROP_MIN)
    elif e[2] >= REAL_MIN:
        v, why = 'REAL ERROR', 'e_L(1e-13) %.3g >= %g' % (e[2], REAL_MIN)
    else:
        v, why = 'INCONCLUSIVE', 'e_L(1e-13) %.3g, drops %.3gx, %.3gx: neither branch' % (e[2], drops[0], drops[1])
    return dict(verdict=v, why=why, e_L=e, drops=drops)


# ------------------------------------------------------------------------------------------------ directions
def direction(name, shape):
    """'white<seed>': np.random.default_rng(seed).standard_normal(shape) (seed 1 = data.fd_one's v); 'energy': a smooth
    low-mode perturbation of the energy row only (rows 0-3 zero)"""
    if name.startswith('white'):
        return np.random.default_rng(int(name[5:])).standard_normal(shape)
    if name == 'energy':
        v = np.zeros(shape)
        n = shape[1:]
        ix = np.meshgrid(*[2.0 * np.pi * np.arange(k) / k for k in n], indexing='ij')
        v[4] = np.cos(ix[0] + 0.3) + np.cos(ix[1] + 0.7) + np.cos(ix[2] + 1.1)
        return v
    raise ValueError(name)


# ------------------------------------------------------------------------------------------------ solves / tolerance
class Tol:
    """sets the shifted-solve tolerance of the run: jaxfluids_heat.SOLVE_TOL (read at call time, jaxfluids_heat.py:206);
    the laptop toy (ml3d.toy3d, own solves) through its .tol"""

    def __init__(self, prob):
        from integrators.rhs import jaxfluids_heat as JH
        self.JH, self.prob = JH, prob
        self.toy = type(prob).__name__ == 'ToyProb3D'
        self.maxit = int(prob.maxit) if self.toy else int(JH.SOLVE_MAXIT)

    def set(self, tol):
        self.JH.SOLVE_TOL = float(tol)
        if self.toy:
            self.prob.tol = float(tol)
        self.tol = float(tol)

    def take(self):
        """the solve records since the last take: n, worst true relative residual, max iterations, n not reaching tol"""
        ss = self.prob.take() if hasattr(self.prob, 'take') else []
        rels = [float(s['rel_true']) for s in ss if s.get('rel_true') is not None]
        its = [int(s.get('vcycles') or 0) for s in ss]
        return dict(n=len(ss), rel_max=max(rels) if rels else None, its_max=max(its) if its else None,
                    n_unreached=sum(1 for r in rels if r > self.tol), n_at_maxit=sum(1 for i in its if i >= self.maxit))


def _merge(a, b):
    if not a:
        return dict(b)
    return dict(n=a['n'] + b['n'], rel_max=max([x for x in (a['rel_max'], b['rel_max']) if x is not None], default=None),
                its_max=max([x for x in (a['its_max'], b['its_max']) if x is not None], default=None),
                n_unreached=a['n_unreached'] + b['n_unreached'], n_at_maxit=a['n_at_maxit'] + b['n_at_maxit'])


# ------------------------------------------------------------------------------------------------ the record
def record_paths(root, split, case, rung, record):
    d = os.path.join(root, RECORD_SET, split, case, 'r%d' % int(rung))
    return d, os.path.join(d, 'meta.json'), os.path.join(d, '%s.npz' % record)


def fd_entry(meta, record):
    """the meta 'fdcheck' entry of the record (data.generate_run: dict(fd_one result, record=j, t_step, k, accepted))"""
    j = int(record.split('_')[1])
    ent = [x for x in (meta.get('fdcheck') or []) if int(x.get('record', -1)) == j and not x.get('skipped')]
    if len(ent) != 1:
        raise SystemExit('== STOP: meta fdcheck has %d completed entries for record %d (need 1): %s' % (
            len(ent), j, [(x.get('record'), x.get('skipped')) for x in meta.get('fdcheck') or []]))
    return ent[0]


class _Found(Exception):
    pass


def rebuild_history(D, M3, sch, rec, C, dt, Nt, t_step):
    """march the case from t0 with the Job 1 scheme (generate_run's march and recorder protocol) until the history S
    of the stored step t_step; returns (S as the float64 ctx dict of HIST_KEYS, the number of steps)"""
    box, n = [None], [0]
    tt = float(t_step)

    def hit(S):
        return abs(float(S['t']) - tt) <= 1e-12 * max(1.0, abs(tt))

    def on_start(S, recs):
        rec.confirm_start(S)
        box[0] = S
        if hit(S):
            raise _Found()

    def on_step(S, srec, u_prev):
        rec.confirm(box[0], S, srec.get('kind') == 'three_step', False, dt)     # keep False: nothing to disk
        n[0] += 1
        box[0] = S
        if hit(S):
            raise _Found()
    T = float(C['t0']) + int(Nt) * dt
    try:
        res = M3.march(sch, C['u0'], C['t0'], dt, T, start='ramp1d', on_start=on_start, on_step=on_step)
    except _Found:
        S = box[0]
        return {k: (float(S[k]) if k == 't' else np.asarray(S[k], dtype=np.float64)) for k in D.HIST_KEYS}, n[0]
    raise SystemExit('== STOP: the march ended (%s at t %.6g) without reaching t_step %.12g' % (
        res.get('status'), float(res.get('t', float('nan'))), tt))


# ------------------------------------------------------------------------------------------------ the FD copy
def fd_cell(D, sch, S, h, u, v, eps_rel):
    """data.fd_one's arithmetic for one direction v and base eps_rel (levels eps, eps/2; Richardson; L-part, total and
    frozen f-part as there), without dA (computed once per tol, before any L is re-formed).  Returns the level arrays."""
    nu, nv = float(sch.p.norm(u)), float(sch.p.norm(v))
    eps, nshr = D._fd_step(sch, u, v, eps_rel * (1.0 + nu) / nv)
    if eps is None:
        return dict(skipped=True, n_shrink=nshr)
    setup, G = sch.hist_ops(S, h)
    lev = {}
    for k, e in (('e', eps), ('e2', eps / 2.0)):
        up, um = u + e * v, u - e * v
        dp = setup(up)
        lp = np.asarray(G(u, dp)[0])
        gp = np.asarray(G(up, dp)[0])
        dm = setup(um)
        lm = np.asarray(G(u, dm)[0])
        gm = np.asarray(G(um, dm)[0])
        d0 = setup(u)
        fp = np.asarray(G(up, d0)[0])
        fm = np.asarray(G(um, d0)[0])
        lev[k] = dict(L=(lp - lm) / (2 * e), tot=(gp - gm) / (2 * e), F=(fp - fm) / (2 * e), lp=lp, lm=lm, e=e)
    R = {q: (4.0 * lev['e2'][q] - lev['e'][q]) / 3.0 for q in ('tot', 'L', 'F')}
    return dict(skipped=False, eps=eps, n_shrink=nshr, eps_rel=eps_rel / D.FD_EPS_SHRINK ** nshr, lev=lev, R=R)


def cell_numbers(D, fx, dA, Af, Az, u, tol):
    """fd_one's reported numbers from the copy's arrays (same formulas, data.fd_one lines 1168-1188 at 48ad6384)"""
    R, lev, eps = fx['R'], fx['lev'], fx['eps']
    rmax = D._rmax
    e_L = rmax(dA, R['L'])
    mRL = max(float(np.max(np.abs(R['L']))), 1e-300)
    L_size = float(np.max(np.abs(R['L'])) / max(float(np.max(np.abs(R['tot']))), 1e-300))
    noise_L = (5.0 / 3.0) * float(tol) * float(np.max(np.abs(np.asarray(u)))) / (eps * mRL)
    return dict(eps=eps, eps_rel=fx['eps_rel'], n_shrink=fx['n_shrink'], e_L=e_L,
                e_L_central=rmax(dA, lev['e2']['L']), e_L_central_eps=rmax(dA, lev['e']['L']),
                richardson_L_change=rmax(lev['e2']['L'], R['L']), L_size=L_size,
                L_size_analytic=float(np.max(np.abs(dA)) / max(float(np.max(np.abs(Af))), 1e-300)),
                e_abs=e_L * L_size, full_vs_fd_rich=rmax(Af, R['tot']), frozen_vs_fd_rich=rmax(Az, R['tot']),
                frozen_fpart_rich=rmax(Az, R['F']), noise_L_model=noise_L, max_abs_RL=mRL,
                num_L=float(np.max(np.abs(np.asarray(dA) - R['L']))))


def floors(fx, ref, dA, dA_ref):
    """measured floors of a cell against the tightest-tol reference cell (same u, v, eps): in units of max|R_L(ref)|"""
    mRL = max(float(np.max(np.abs(ref['R']['L']))), 1e-300)
    dG = 0.0
    for k in ('e', 'e2'):
        for s in ('lp', 'lm'):
            dG = max(dG, float(np.max(np.abs(fx['lev'][k][s] - ref['lev'][k][s]))) / fx['lev'][k]['e'])
    ddA = float(np.max(np.abs(np.asarray(dA) - np.asarray(dA_ref))))
    dRL = float(np.max(np.abs(fx['R']['L'] - ref['R']['L'])))
    return dict(floor_G_over_eps=dG / mRL,                      # max |G_tol - G_ref| / (e max|R_L|), the 4 L-part G's
                floor_FD_L_eps=float(np.max(np.abs(fx['lev']['e']['L'] - ref['lev']['e']['L']))) / mRL,
                floor_FD_L_eps2=float(np.max(np.abs(fx['lev']['e2']['L'] - ref['lev']['e2']['L']))) / mRL,
                floor_RL=dRL / mRL,                             # the FD side of e_L: max |R_L,tol - R_L,ref| / max|R_L,ref|
                floor_dA=ddA / mRL,                             # the dA side of e_L: max |dA_tol - dA_ref| / max|R_L,ref|
                floor_dA_rel=ddA / max(float(np.max(np.abs(np.asarray(dA_ref)))), 1e-300),
                d_num_bound=ddA + dRL)                          # |num_L,tol - num_L,ref| <= this (triangle inequality)


def physics(sch, fields, u, dirs):
    """max |grad T| at the record (periodic central differences), and max |kappa'(T) dT[v]| per direction"""
    import jax
    import jax.numpy as jnp
    out = {}
    try:
        T = fields.temperature(jnp.asarray(u))
        g = 0.0
        for ax in range(3):
            dT = (jnp.roll(T, -1, ax) - jnp.roll(T, 1, ax)) / (2.0 * fields.dx[ax])
            g = max(g, float(jnp.max(jnp.abs(dT))))
        out.update(max_grad_T=g, T_min=float(jnp.min(T)), T_max=float(jnp.max(T)),
                   kappa_max=float(jnp.max(fields.kappa_fn(T))))
        kT = lambda uu: fields.kappa_fn(fields.temperature(uu))         # noqa: E731
        for name, v in dirs.items():
            dk = jax.jvp(kT, (jnp.asarray(u),), (jnp.asarray(v),))[1]
            dT = jax.jvp(fields.temperature, (jnp.asarray(u),), (jnp.asarray(v),))[1]
            out['max_kappa_prime_dT_%s' % name] = float(jnp.max(jnp.abs(dk)))
            out['max_dT_%s' % name] = float(jnp.max(jnp.abs(dT)))
    except Exception as e:                                               # noqa: BLE001 (a report field, never a gate)
        out['error'] = '%s: %s' % (type(e).__name__, str(e)[:200])
    return out


# ------------------------------------------------------------------------------------------------ main
def _wjson(p, obj):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    tmp = p + '.tmp'
    with open(tmp, 'w', newline='\n') as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o), allow_nan=True)
    os.replace(tmp, p)


def _tk(t):
    return '%.0e' % t


def dry_run(a):
    d, mp, rp = record_paths(a.root, a.split, a.case, a.rung, a.record)
    for p in (mp, rp):
        if not os.path.isfile(p):
            print('== STOP %s is missing' % p)
            return 6
    with open(mp) as fh:
        meta = json.load(fh)
    ent = fd_entry(meta, a.record)
    with np.load(rp, allow_pickle=False) as z:
        keys = sorted(z.keys())
        sc = json.loads(str(z['_scalars']))
    miss = [k for k in ('u', 'un', 'dup', '_scalars') if k not in keys]
    if miss:
        print('== STOP %s lacks %s' % (rp, miss))
        return 6
    print('== record %s: keys %s; t_step %.12g k %s accepted %s Lfresh %s kind %s h %.6g' % (
        rp, keys, float(sc['t_step']), sc.get('k'), sc.get('accepted'), sc.get('Lfresh'), sc.get('kind'), float(sc['h'])))
    print('== meta: dt %.6g Nt %s finished %s code_hash %s solve_tol %s; Job 1 fdcheck e_L %.4g L_size %.3g ok %s' % (
        float(meta['dt']), meta.get('Nt'), meta.get('finished'), meta.get('code_hash'), meta.get('solve_tol'),
        float(ent['e_L']), float(ent['L_size']), ent.get('ok')))
    if abs(float(ent['t_step']) - float(sc['t_step'])) > 0.0:
        print('== STOP the meta fdcheck t_step %r is not the record t_step %r' % (ent['t_step'], sc['t_step']))
        return 6
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    n_cells = len(a.tols) * len(a.eps) * (len(a.seeds) + (1 if a.smooth_dir else 0))
    print('== plan: tols %s x eps %s x directions %s = %d cells; verdict cell white%d eps %g; out %s' % (
        a.tols, a.eps, ['white%d' % s for s in a.seeds] + ([a.smooth_dir] if a.smooth_dir else []), n_cells,
        a.verdict_seed, a.verdict_eps, a.out))
    print('== DRY RUN OK')
    return 0


_STATE = {}


def run(a):
    t_start = time.time()
    rs = int(os.environ.get('SLURM_RESTART_COUNT') or 0)
    if os.path.isfile(a.out):                            # a requeued / repeated attempt
        with open(a.out) as fh:
            try:
                prev = json.load(fh)
            except ValueError:
                prev = {}
        if prev.get('status') == 'done':
            print('== %s is already done (restart %d): nothing to do' % (a.out, rs))
            return 0
        kept = '%s.attempt%d.json' % (a.out[:-5] if a.out.endswith('.json') else a.out, rs)
        os.replace(a.out, kept)                          # the previous attempt's partial json is kept, renamed
        print('== previous partial result kept as %s' % kept)
    if rs >= 2:
        _wjson(a.out, dict(provenance=provenance(), status='STOP: restarted %d times without finishing' % rs))
        print('== STOP: restart %d: refusing a third full attempt' % rs)
        return 7
    out = dict(provenance=provenance(), rule=RULE_TEXT, status='started')
    _STATE.update(out=out, path=a.out)
    _wjson(a.out, out)
    os.makedirs(a.work, exist_ok=True)
    import jax
    jax.config.update('jax_enable_x64', True)
    from ml3d.g7 import data as D
    from integrators.scheme import march3 as M3
    assert os.path.realpath(D.__file__) == os.path.realpath(os.path.join(SI, 'ml3d', 'g7', 'data.py')), D.__file__
    assert os.path.realpath(D.sdir(a.root, a.split)) == os.path.realpath(os.path.join(a.root, RECORD_SET, a.split))
    d, mp, rp = record_paths(a.root, a.split, a.case, a.rung, a.record)
    meta = D._rjson(mp)
    ent = fd_entry(meta, a.record)
    r = D.read_row(rp)
    with np.load(rp, allow_pickle=False) as z:
        un_rec = np.array(z['un'])
    if float(ent['t_step']) != float(r['t_step']) or r.get('kind') != 'three':
        raise SystemExit('== STOP the meta fdcheck entry (t_step %r) is not this three-step record (t_step %r, kind %r)'
                         % (ent['t_step'], r['t_step'], r.get('kind')))
    if r.get('Lfresh') is not None and int(r['Lfresh']) != 1:
        raise SystemExit('== STOP record Lfresh %r: its dup was formed with L away from the iterate' % r['Lfresh'])
    out['device'] = str(jax.devices()[0])
    out['record'] = dict(dir=d, record=a.record, t_step=float(r['t_step']), k=r.get('k'), accepted=r.get('accepted'),
                         Lfresh=r.get('Lfresh'), kind=r.get('kind'), h=float(r['h']), rho=r.get('rho'),
                         job1=dict((k, ent.get(k)) for k in ('e_L', 'L_size', 'noise_L', 'e_L_central',
                                                               'richardson_L_change', 'eps_rel', 'n_shrink', 'ok', 'reason', 'rows')),
                         meta=dict((k, meta.get(k)) for k in ('dt', 'Nt', 'n_dt', 'code_hash', 'solve_tol', 'data_rule',
                                                              'finished', 'T_end', 'tau')))
    # ---- 1. the context and the history (Job 1's code path), the setup JSONs written into the work dir (records untouched)
    C = D.make_case(a.case, a.work)
    R = C['plan']['rungs'][int(a.rung)]
    dt = float(R['dt'])
    if abs(dt - float(meta['dt'])) > 1e-15 * dt or int(R['Nt']) != int(meta['Nt']):
        raise SystemExit('== STOP the plan rung (dt %r, Nt %r) is not the record run (dt %r, Nt %r)' % (
            dt, R['Nt'], meta['dt'], meta['Nt']))
    rec = D.Recorder(os.path.join(a.work, 'spool'), C['fields'].g, 'g7', probe=True, parent_dt=dt)
    sch = D.scheme(C['prob'], C['fields'], None, rec, 'g7')
    opts_now = json.loads(json.dumps({k: sch.o[k] for k in sorted(sch.o) if k != 'inloop_record'}, default=D._jd))
    if meta.get('opts') is not None and opts_now != meta['opts']:
        raise SystemExit('== STOP the scheme options differ from the record run: %s' % sorted(
            k for k in set(opts_now) | set(meta['opts']) if opts_now.get(k) != meta['opts'].get(k)))
    tol = Tol(C['prob'])
    tol.set(1e-12)
    t1 = time.time()
    Sc, nsteps = rebuild_history(D, M3, sch, rec, C, dt, int(R['Nt']), r['t_step'])
    un_rel = D._rmax(Sc['u'], un_rec)
    print('== history rebuilt: %d steps to t %.12g in %.0f s; |u_n - un_rec| / |un_rec| = %.3e' % (
        nsteps, Sc['t'], time.time() - t1, un_rel), flush=True)
    xp = sch.p.xp
    S = D._hist(xp, Sc)
    h = float(r['h'])
    u = xp.asarray(r['u'])
    tol.take()
    Phi, dvec, A = sch.pass_map_full(S, h, u)
    d_rel = float(sch.p.norm(dvec - xp.asarray(r['dup']))) / max(float(sch.p.norm(xp.asarray(r['dup']))), 1e-300)
    out['rebuild'] = dict(steps=nsteps, t=Sc['t'], un_rel_max=un_rel, un_bit_identical=bool(un_rel == 0.0), un_tol=UN_TOL,
                          d_recompute_rel=d_rel, d_recompute_rel_job1=r.get('d_recompute_rel'),
                          d_recompute_rel_max=D._rmax(np.asarray(dvec), r['dup']), d_tol=D_TOL, solves=tol.take(),
                          wall_s=time.time() - t1)
    print('== d recompute: |d - dup|_w / |dup|_w = %.3e (max-norm %.3e)' % (d_rel, out['rebuild']['d_recompute_rel_max']),
          flush=True)
    if not (un_rel <= UN_TOL and d_rel <= D_TOL):
        out['status'] = 'STOP: the rebuilt history does not reproduce the record'
        _wjson(a.out, out)
        print('== STOP: rebuild check failed (un %.3e > %g or d %.3e > %g)' % (un_rel, UN_TOL, d_rel, D_TOL))
        return 5
    del Phi, dvec, A
    mm = import_mismatch()                               # every module is imported by now: none may differ from 48ad6384
    if mm:
        out['status'] = 'STOP: imported module(s) differ from 48ad6384: %s' % mm
        _wjson(a.out, out)
        print('== ' + out['status'])
        return 4
    # ---- 2. Job 1's own data.fd_one, unchanged, at 1e-12
    t1 = time.time()
    f1 = D.fd_one(sch, S, h, r['u'])
    out['job1_fd_one_rerun'] = dict(e_L=f1.get('e_L'), L_size=f1.get('L_size'), noise_L=f1.get('noise_L'),
                                    rows=f1.get('rows'), ok=f1.get('ok'), solves=tol.take(), wall_s=time.time() - t1,
                                    stored_e_L=ent['e_L'],
                                    rel_diff_vs_stored=abs(float(f1['e_L']) - float(ent['e_L'])) / float(ent['e_L']))
    print('== data.fd_one rerun at 1e-12: e_L %.6g (Job 1 stored %.6g), L_size %.3g (%.0f s)' % (
        f1['e_L'], ent['e_L'], f1['L_size'], time.time() - t1), flush=True)
    _wjson(a.out, out)
    # ---- 3./4. the sweep.  Phase A: per tol (tightest first = the reference of the measured floors) every dA (right
    # after pass_map_full, before any L is re-formed) and the VERDICT cell; the json then already holds the verdict
    # inputs.  Phase B: every other cell, tightest tol first, within the wall budget.
    names = ['white%d' % s for s in a.seeds] + ([a.smooth_dir] if a.smooth_dir else [])
    dirs = {n: direction(n, np.shape(r['u'])) for n in names}
    out['physics'] = physics(sch, C['fields'], r['u'], dirs)
    print('== physics: %s' % json.dumps(out['physics']), flush=True)
    tols = sorted(set(float(t) for t in a.tols))                 # ascending: tightest first
    ref_tol = tols[0]
    vname, veps = 'white%d' % a.verdict_seed, float(a.verdict_eps)
    ref_cell, dA_all = {}, {}
    cells, dAs = [], []
    table = {}

    def do_dA(tl):
        tol.set(tl)
        t1_ = time.time()
        tol.take()
        Phi_, dvec_, A_ = sch.pass_map_full(S, h, u)
        got = {}
        for n_, v_ in dirs.items():
            vv = xp.asarray(v_)
            Af_ = np.asarray(A_(vv))
            Az_ = np.asarray(A_(vv, dl=False))
            got[n_] = (Af_ - Az_, Af_, Az_)
        sv_ = tol.take()
        dA_all[tl] = got
        for n_ in names:
            dAs.append(dict(tol=tl, direction=n_, floor_dA_rel=D._rmax(got[n_][0], dA_all[ref_tol][n_][0])
                            if tl != ref_tol else 0.0, max_abs_dA=float(np.max(np.abs(got[n_][0]))),
                            max_abs_Af=float(np.max(np.abs(got[n_][1]))), solves=sv_))
        print('== tol %.0e: dA for %d directions (%.0f s, solves %s)' % (tl, len(names), time.time() - t1_, sv_), flush=True)

    def do_cell(tl, n, er):
        tol.set(tl)
        t2 = time.time()
        tol.take()
        row = dict(tol=tl, direction=n, eps_rel_base=float(er))
        dA_, Af_, Az_ = dA_all[tl][n]
        try:
            fx = fd_cell(D, sch, S, h, u, xp.asarray(dirs[n]), float(er))
        except D.NUMERIC_ERRORS as ex:                   # a numerical failure: this cell only, recorded
            fx = dict(skipped=True, n_shrink=None, reason='%s: %s' % (type(ex).__name__, str(ex)[:160]))
        row['solves'] = tol.take()
        if fx['skipped']:
            row.update(skipped=True, n_shrink=fx['n_shrink'], reason=fx.get('reason', 'no admissible FD step'),
                       e_L=float('nan'))
        else:
            row.update(skipped=False, **cell_numbers(D, fx, dA_, Af_, Az_, u, tl))
            key = (n, float(er))
            if tl == ref_tol:
                ref_cell[key] = dict(lev={k: dict(lp=fx['lev'][k]['lp'], lm=fx['lev'][k]['lm'], L=fx['lev'][k]['L'],
                                                  e=fx['lev'][k]['e']) for k in ('e', 'e2')}, R=dict(L=fx['R']['L']),
                                     num_L=row['num_L'])
                row.update(floor_G_over_eps=0.0, floor_RL=0.0, floor_dA=0.0, reference=True)
            elif key in ref_cell:
                fl = floors(fx, ref_cell[key], dA_, dA_all[ref_tol][n][0])
                row.update(fl)
                # the triangle inequality on the e_L numerators: always true mathematically, so a violation can only be
                # an array mix-up in this driver (a bookkeeping check, not independent evidence)
                row['identity_ok'] = bool(abs(row['num_L'] - ref_cell[key]['num_L'])
                                          <= fl['d_num_bound'] * (1 + 1e-12) + 1e-300)
        row['wall_s'] = time.time() - t2
        cells.append(row)
        table.setdefault(_tk(tl), {}).setdefault(n, {})['%g' % er] = row['e_L']
        sv_ = row['solves']
        print('  tol %.0e %-7s eps_rel %-6g e_L %.4g L_size %.3g e_abs %.3g floor_dA %s floor_RL %s solves rel_max '
              '%s unreached %s at_maxit %s (%.0f s)' % (tl, n, er, row['e_L'], row.get('L_size', float('nan')),
                                                        row.get('e_abs', float('nan')), row.get('floor_dA'),
                                                        row.get('floor_RL'), sv_['rel_max'], sv_['n_unreached'],
                                                        sv_['n_at_maxit'], row['wall_s']), flush=True)
        out.update(cells=cells, dA=dAs, table=table)
        _wjson(a.out, out)

    for tl in tols:                                      # phase A
        do_dA(tl)
        do_cell(tl, vname, veps)
    out['status'] = 'running (verdict cells done)'
    _wjson(a.out, out)
    truncated = []
    for tl in tols:                                      # phase B
        for n in names:
            for er in a.eps:
                if n == vname and float(er) == veps:
                    continue
                if time.time() - t_start > a.wall_budget_s:
                    truncated.append([tl, n, float(er)])
                    continue
                do_cell(tl, n, float(er))
        out['status'] = 'running (tol %.0e done)' % tl
        _wjson(a.out, out)
    out['truncated_cells'] = truncated
    if truncated:
        print('== wall budget %.0f s reached: %d cells not run (listed in truncated_cells)' % (a.wall_budget_s,
                                                                                             len(truncated)), flush=True)
    # ---- copy faithfulness: the copy at (1e-12, eps_rel 1e-3, white1) == data.fd_one
    cp = [c for c in cells if c['tol'] == 1e-12 and c['direction'] == 'white1' and c['eps_rel_base'] == 1e-3]
    if cp and not cp[0].get('skipped'):
        diff = abs(cp[0]['e_L'] - float(f1['e_L'])) / max(abs(float(f1['e_L'])), 1e-300)
        out['copy_check'] = dict(copy_e_L=cp[0]['e_L'], fd_one_e_L=f1['e_L'], rel_diff=diff, tol=COPY_TOL,
                                 ok=bool(diff <= COPY_TOL),
                                 L_size_copy=cp[0]['L_size'], L_size_fd_one=f1['L_size'])
    else:
        out['copy_check'] = dict(ok=None, why='the (1e-12, 1e-3, white1) cell was not run')
    # ---- the verdict (pre-registered rule) and the other cells alongside
    def e_of(n, er):
        return {c['tol']: c['e_L'] for c in cells if c['direction'] == n and c['eps_rel_base'] == er}
    vd = rule(e_of(vname, veps))
    others = {'%s eps_rel %g' % (n, er): rule(e_of(n, float(er)))['verdict'] for n in names for er in a.eps
              if not (n == vname and float(er) == veps) and len(e_of(n, float(er))) == len(tols)}
    reached = all(c['solves']['n_unreached'] == 0 for c in cells) and all(x['solves']['n_unreached'] == 0 for x in dAs)
    # the verdict cell's own solves (its three tols + the dA solves of those tols): the rule's premise
    vcells = [c for c in cells if c['direction'] == vname and c['eps_rel_base'] == veps]
    vsolves = {_tk(c['tol']): dict(cell=c['solves'], dA=[x['solves'] for x in dAs if x['tol'] == c['tol']][0])
               for c in vcells}
    v_reached = all(s['cell']['n_unreached'] == 0 and s['dA']['n_unreached'] == 0 for s in vsolves.values())
    ident = all(c.get('identity_ok', True) for c in cells)
    caveats, override = [], None
    if not reached:
        caveats.append('some shifted solves did not reach their tolerance within SOLVE_MAXIT (see cells[].solves)')
    if not v_reached:
        override = 'INCONCLUSIVE'
        caveats.append('the verdict cell has shifted solves that did not reach their tolerance (verdict.cell_solves)')
    if out['copy_check'].get('ok') is not True:
        override = 'UNTRUSTED'
        caveats.append('UNTRUSTED: the parameterised copy is not proven equal to data.fd_one (copy_check)')
    if not ident:
        override = 'UNTRUSTED'
        caveats.append('UNTRUSTED: a triangle-inequality bookkeeping check failed (cells[].identity_ok)')
    if out['job1_fd_one_rerun']['rel_diff_vs_stored'] > 1e-6:
        caveats.append('the data.fd_one rerun differs from Job 1 stored e_L by %.2e relative' %
                       out['job1_fd_one_rerun']['rel_diff_vs_stored'])
    if out['rebuild']['un_rel_max'] != 0.0:
        caveats.append('the rebuilt u_n is not bit-identical to the record (%.2e <= %g)' % (out['rebuild']['un_rel_max'],
                                                                                         UN_TOL))
    out['verdict'] = dict(vd, verdict_raw=vd['verdict'], cell=dict(direction=vname, eps_rel=veps), rule=RULE_TEXT,
                          others=others, all_solves_reached_tol=reached, cell_solves=vsolves,
                          cell_solves_reached_tol=v_reached, identities_ok=ident, caveats=caveats)
    if override:
        out['verdict']['verdict'] = override
    e = vd.get('e_L') or [float('nan')] * 3
    out['verdict_line'] = ('VERDICT: %s (rule outcome %s; white seed %d, eps_rel %g): e_L at 1e-11 / 1e-12 / 1e-13 = '
                           '%.4g / %.4g / %.4g; %s%s' % (out['verdict']['verdict'], vd['verdict'], a.verdict_seed, veps,
                                                         e[0], e[1], e[2], vd['why'],
                                                         ('; CAVEATS: ' + ' | '.join(caveats)) if caveats else ''))
    # ---- provenance at the end: the imported files, the gate re-checked (a redeploy during the run would show here)
    inside, outside = imported_files()
    out['provenance'].update(imported=inside, imported_outside_si=outside,
                             unanchored=sorted(k for k in inside if k not in GATE and not k.startswith(
                                 'experiments/S5_3d/g7port/diag_fdcheck/')),
                             gate_recheck_end=[list(x) for x in gate_check()],
                             import_mismatch_end=[list(x) for x in import_mismatch()], code_hash=D.code_hash(),
                             code_hash_record=meta.get('code_hash'))
    bad_end = out['provenance']['gate_recheck_end'] or out['provenance']['import_mismatch_end']
    if bad_end:
        out['verdict']['caveats'].append('UNTRUSTED: a gated file changed during the run (provenance *_end)')
        out['verdict']['verdict'] = 'UNTRUSTED'
        out['verdict_line'] = 'VERDICT: UNTRUSTED (a gated file changed during the run); was: ' + \
            out['verdict_line'][len('VERDICT: '):]
    out['status'] = 'done'
    out['wall_s'] = time.time() - t_start
    _wjson(a.out, out)
    print('== ' + out['verdict_line'], flush=True)
    print('== others: %s' % json.dumps(others), flush=True)
    print('== wrote %s (%.0f s)' % (a.out, out['wall_s']), flush=True)
    return 4 if bad_end else 0


def parse(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='the records root (Job 1: /orcd/pool/005/sanaamz/S5_3d/g7port/v4/records)')
    ap.add_argument('--split', default='val')
    ap.add_argument('--case', required=True)
    ap.add_argument('--rung', type=int, default=0)
    ap.add_argument('--record', default='r_0')
    ap.add_argument('--tols', type=float, nargs='+', default=list(RULE_TOLS))
    ap.add_argument('--eps', type=float, nargs='+', default=[1e-2, 3e-3, 1e-3, 3e-4, 1e-4])
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--smooth-dir', default='energy', choices=('energy', ''))
    ap.add_argument('--verdict-seed', type=int, default=1)
    ap.add_argument('--verdict-eps', type=float, default=1e-3)
    ap.add_argument('--out', required=True)
    ap.add_argument('--work', required=True, help='scratch dir: setup JSONs of the context, the (empty) recorder spool')
    ap.add_argument('--wall-budget-s', type=float, default=12600.0,
                    help='phase B (non-verdict cells) stops starting cells after this many seconds (4-h job: 3.5 h)')
    ap.add_argument('--dry-run', action='store_true')
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    print('== fdcheck_tgv_r0: SI %s, base commit %s, %d gated files' % (SI, BASE_COMMIT, len(GATE)), flush=True)
    if not GATE:
        print('== STOP the gate table is empty (run stamp_fdcheck.py)')
        return 4
    bad = gate_check()
    for p, want, got in bad:
        print('== STOP %s is %s, not %s (48ad6384)' % (p, got, want))
    if bad:
        return 4
    print('== gate ok: %d files have the 48ad6384 bytes' % len(GATE), flush=True)
    if a.verdict_seed not in a.seeds or a.verdict_eps not in a.eps or not set(RULE_TOLS) <= set(a.tols):
        print('== STOP the verdict cell (white%d, eps %g, tols %s) is not in the sweep' % (a.verdict_seed, a.verdict_eps,
                                                                                         RULE_TOLS))
        return 2
    if a.dry_run:
        return dry_run(a)
    try:
        return run(a)
    except SystemExit as ex:                             # a refusal inside the run: the json says so (never stale)
        msg = str(ex.code)
        print(msg)
        if _STATE.get('out') is not None:
            _STATE['out']['status'] = 'STOP: ' + msg.replace('== STOP', '').strip()
            _wjson(_STATE['path'], _STATE['out'])
        return 6
    finally:                                             # leave the solver global as data.py set it (1e-12)
        js = sys.modules.get('integrators.rhs.jaxfluids_heat')
        if js is not None:
            js.SOLVE_TOL = 1e-12


if __name__ == '__main__':
    sys.exit(main())
