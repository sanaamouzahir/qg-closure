"""ml3d/splits3d.py -- THE single source of truth for what the 3-D nets are trained on, validated on and tested on
(3-D port of HOI ml/training/splits.py).  A SETTING is (case, kappa0, N) with a ladder of rungs M (dt = M dt_RK3); a RUN is
one (setting, rung) = one generating-run window.  Whole runs go to one split (adjacent steps / passes of a run are near-
duplicates); the leak audit (ml3d/leak3d.py) checks that the PHYSICS labels (case, kappa0, N) of train / val / every test
group are pairwise disjoint (test groups may share with each other, never with train / val).

Status: PROPOSED (plan PLAN_3D_JAXFLUIDS_v1 sections 1 and 4.5, decision D2).  Two designs (DESIGNS below; env
ML3D_SPLIT_DESIGN, default 'e31'): 'e31' = the E31 states that run today, 'p3kappa' = the plan's kappa0 sweep.  The case set and roles are the plan's; the
RUNGS below are a proposal (4 per setting, inside each case's E31 ladder, the plan does not fix them) -- Sanaa confirms.
Source of each case:
  e31   an E31 case id the production context builder already knows (e31_run_x4r2_v3.CASES31 / DXA): make_ctx31(case)
  p3    a case folder of experiments/P3_physics_variety/cases/ or P1_hotspots_thermal_wave/cases/ (JAX-Fluids setup JSON);
        NO context builder for these exists yet in the integrators package (plan section 3.2): the generator refuses them
        with that message until one is written
  build a setup that does not exist yet (the 64^3 strong heater: plan section 3.2 '64^3 builds of the two steady heaters')
Groups (one generalisation axis each):
  train     two heaters, hot bump, Taylor-Green / Kelvin-Helmholtz / pressure slab at two kappa0 each, 64^3
  val       the third (middle) kappa0 of Taylor-Green, Kelvin-Helmholtz and the pressure slab, 64^3 (interpolation)
  T_res     128^3: Taylor-Green (3 kappa0), strong and weak heater (resolution; the headline grid, decision D11)
  T_unseen  64^3: isobaric slab (3 kappa0), three hot spots (2 kappa0) (unseen family)
  T_extrap  (empty in v1: a stiffer kappa0 beyond the trained range, optional)"""

P3 = 'P3_physics_variety/cases/'
P1 = 'P1_hotspots_thermal_wave/cases/'

# case -> (family letter, description, {kappa0: source}, proposed rungs, start rule)
CASES = {
    'heater_strong': ('H', 'strong steady Gaussian heater, kappa = 0.216 T^3', {0.216: {'N64': 'build', 'N128': 'e31:H1_128'}},
                      (10, 20, 50, 90), 'half2'),
    'heater_weak': ('H', 'weak steady heater (kappa0 / 100)', {0.00216: {'N64': 'e31:Q1a_64', 'N128': 'e31:Q1a_128'}},
                    (10, 20, 50, 90), 'half2'),
    'hot_bump': ('H', 'hot conduction bump (stiffest heat)', {None: {'N64': 'e31:HOT_64'}}, (50, 100, 200, 500), 'ramp4'),
    'tgv': ('S', 'Taylor-Green vortex, Mach 0.35, temperature contrast 0.5, kappa = kappa0 T^3',
            {0.025: {'N64': 'p3:' + P3 + 'TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6',
                     'N128': 'p3:' + P3 + 'TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6'},
             0.05: {'N64': 'p3:' + P3 + 'TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6',
                    'N128': 'p3:' + P3 + 'TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6'},
             0.1: {'N64': 'p3:' + P3 + 'TGV_M0.35_dT0.5_g1.667_kappa0.1T3_mu1e-6',
                   'N128': 'p3:' + P3 + 'TGV_M0.35_dT0.5_g1.667_kappa0.1T3_mu1e-6'}}, (2, 5, 10, 20), 'half2'),
    'kh': ('S', 'Kelvin-Helmholtz shear layer, dU = 1, hot/cold 4:1',
           {1e-3: {'N64': 'p3:' + P3 + 'KH_dU1_Th4_Tc1_a0.03_g1.667_kappa1e-3T3_mu1e-6'},
            3e-3: {'N64': 'p3:' + P3 + 'KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6'},
            9e-3: {'N64': 'p3:' + P3 + 'KH_dU1_Th4_Tc1_a0.03_g1.667_kappa9e-3T3_mu1e-6'}}, (2, 5, 10, 20), 'half2'),
    'slab_p': ('S', 'planar hot slab with pressure jump',
               {0.216: {'N64': 'p3:' + P3 + 'SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.216T3_mu1e-6'},
                0.648: {'N64': 'p3:' + P3 + 'SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6'},
                1.944: {'N64': 'p3:' + P3 + 'SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa1.944T3_mu1e-6'}}, (1, 2, 5, 10), 'half2'),
    'slab_iso': ('S', 'isobaric planar hot slab',
                 {6e-5: {'N64': 'p3:' + P3 + 'SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-5T3_mu1e-6'},
                  2e-4: {'N64': 'p3:' + P3 + 'SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa2e-4T3_mu1e-6'},
                  6e-4: {'N64': 'p3:' + P3 + 'SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-4T3_mu1e-6'}}, (1, 2, 5, 10), 'half2'),
    'hotspots': ('H', 'three Gaussian hot spots, thermal wave (T_max 10, sigma 0.08)',
                 {4.5e-6: {'N64': 'p1:' + P1 + 'hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7'},
                  4.5e-7: {'N64': 'p1:' + P1 + 'hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7'}},
                 (5, 10, 20, 50), 'half2'),
}

# The E31 cases (runnable today: the production context builder knows them and RK3 references exist on ORCD for every
# 64^3 one, night log 2026-10-22).  ONE state per E31 case (kappa0 = None in the labels: each case is one fixed physical
# setting of its family; the two Taylor-Green and the two Kelvin-Helmholtz states differ in Mach / stiffness).
E31_CASES = {
    'H1': ('H', 'strong steady heater (E31 H1)', {None: {'N64': 'e31:H1_64', 'N128': 'e31:H1_128'}}, (3, 28, 113, 226, 452, 754),
           'half2'),
    'Q1a': ('H', 'weak steady heater (E31 Q1a)', {None: {'N64': 'e31:Q1a_64', 'N128': 'e31:Q1a_128'}}, (3, 17, 67, 134),
            'half2'),
    'HOT': ('H', 'hot conduction bump (E31 HOT)', {None: {'N64': 'e31:HOT_64'}}, (3, 100, 500, 1000, 2000, 2450), 'ramp4'),
    'TGVL': ('S', 'Taylor-Green vortex (E31 TGVL)', {None: {'N64': 'e31:TGVL_64', 'N128': 'e31:TGVL_128'}}, (1, 2, 5, 10, 20, 40),
             'half2'),
    'TGVm': ('S', 'Taylor-Green vortex, largest-Mach state (E31 TGVm)', {None: {'N64': 'e31:TGVm_64'}}, (2, 5, 10, 20),
             'half2'),
    'KHr': ('S', 'Kelvin-Helmholtz, lowest-stiffness state (E31 KHr)', {None: {'N64': 'e31:KHr_64', 'N128': 'e31:KHr_128'}},
            (1, 2, 5, 10, 20, 30), 'half2'),
    'KHm': ('S', 'Kelvin-Helmholtz, largest-Mach state (E31 KHm)', {None: {'N64': 'e31:KHm_64'}}, (2, 5, 10, 20), 'half2'),
    'SLABprm': ('S', 'slab with pressure jump (E31 SLABprm)', {None: {'N64': 'e31:SLABprm_64'}}, (1, 2, 5, 10, 20), 'half2'),
}
CASES.update(E31_CASES)
CASES['toy'] = ('T', 'synthetic 3-D gas test bed (ml3d/toy3d.py), laptop only', {0.05: {'N16': 'toy:'}, 0.1: {'N16': 'toy:'},
                                                                                 0.02: {'N16': 'toy:'}}, (2, 4), 'half2')

CASES['TGV16'] = ('S', 'Taylor-Green on 16^3 (laptop wiring context, experiments/S5_3d/code/ctx16.py)',
                  {None: {'N16': 'ctx16:TGV16'}}, (2, 4), 'half2')
CASES['TGV16k025'] = ('S', 'Taylor-Green kappa0 0.025 on 16^3 (laptop wiring context, ctx16.py + ml3d/laptop.py)',
                      {None: {'N16': 'ctx16:TGV16k025'}}, (2, 4), 'half2')
# SLAB16 (the pressure slab on 16^3) is NOT in the splits: its width-0.05 slab is not resolved at 16^3 and the start fails
# (night log 2026-10-22); its meta.json files are kept as the record (V:\ml3d_tmp\e2e16_ctx16).

# the window of each run: c_end in units of h_RK3 from t0 = the FULL E31 reference window of the case (Sanaa 2026-10-22):
# TGVL 600, KHr 400, SLABprm 400, H1 3393, Q1a 1010, HOT 93000 (Delta t_cond units; configurable by env ML3D_HOT_CEND,
# e.g. 31000, until Sanaa decides).  A data run covers [t0, t0 + c_end h_RK3] in Nt = round(c_end / M) equal steps of
# dt = c_end h_RK3 / Nt (lands exactly on T; the effective M = c_end / Nt is recorded).  Default rungs (CASES above): the plan's
# pre-probe starting points, M ~ 1-3 up through the two-step limits; the stability probe (experiments/S5_3d/s5_probe.slurm)
# sets the top rungs, override with env ML3D_RUNGS.
CEND = {'H1': 3393, 'Q1a': 1010, 'HOT': float(__import__('os').environ.get('ML3D_HOT_CEND', '93000')), 'TGVL': 600,
        'KHr': 400, 'SLABprm': 400, 'TGV16': 24, 'TGV16k025': 24}
SIX = ('H1', 'Q1a', 'HOT', 'TGVL', 'KHr', 'SLABprm')          # Sanaa 2026-10-22: these six, linear weights, 64^3

# (case, kappa0, N[, rungs]) per group.  DESIGN 'e31' (default, runnable now): train on six E31 states, validate on the other
# state of the two families that have two (Taylor-Green, Kelvin-Helmholtz), test on 128^3 and on the unseen families.
# DESIGN 'p3kappa' (the plan's kappa0 sweep, section 1): needs a context builder for the P3 / P1 case folders first.
LAPTOP = {'laptop_train': [('toy', 0.05, 16), ('toy', 0.1, 16)], 'laptop_val': [('toy', 0.02, 16)],
          'laptop16_train': [('TGV16', None, 16)], 'laptop16_val': [('TGV16k025', None, 16)]}
DESIGNS = {
    # DEFAULT (Sanaa 2026-10-22): the six cases, linear weights (upwind-5), 64^3.  Whole CASES held out: train on four, validate
    # on one heater-family and one flow-family case that the training set has siblings of (Q1a: the weak heater, with H1 and
    # HOT in train; KHr: the shear layer, with TGVL and SLABprm in train).  Leak audit: physics labels (case, N) disjoint.
    # Sanaa 2026-10-22 (binding): BOTH heaters held out for validation; train on Taylor-Green, Kelvin-Helmholtz, slab, hot bump.
    'six_case': dict({'train': [('HOT', None, 64), ('TGVL', None, 64), ('KHr', None, 64), ('SLABprm', None, 64)],
                      'val': [('Q1a', None, 64), ('H1', None, 64)], 'T_res': [], 'T_unseen': [], 'T_extrap': []},
                     **LAPTOP),
    # ALTERNATIVE: every case in both splits, whole RUNS split by rung (train: the coarse rung, val: the fine rung of each
    # case).  The two splits share the physics (same initial state, same window, different dt), so this validates the dt
    # generalisation only.  Leak audit at the RUN level: run labels (case, N, M) disjoint (physics overlap by design, reported).
    'six_rung': dict({'train': [(c, None, 64, 'coarse') for c in SIX], 'val': [(c, None, 64, 'fine') for c in SIX],
                      'T_res': [], 'T_unseen': [], 'T_extrap': []}, **LAPTOP),
    'e31': {
        'train': [('H1', None, 64), ('Q1a', None, 64), ('HOT', None, 64), ('TGVL', None, 64), ('KHr', None, 64),
                  ('SLABprm', None, 64)],
        'val': [('TGVm', None, 64), ('KHm', None, 64)],
        'T_res': [('H1', None, 128), ('Q1a', None, 128), ('TGVL', None, 128), ('KHr', None, 128)],
        'T_unseen': [('slab_iso', 6e-5, 64), ('slab_iso', 2e-4, 64), ('slab_iso', 6e-4, 64), ('hotspots', 4.5e-6, 64),
                     ('hotspots', 4.5e-7, 64)],
        'T_extrap': [],
        'laptop_train': [('toy', 0.05, 16), ('toy', 0.1, 16)],
        'laptop_val': [('toy', 0.02, 16)],
        'laptop16_train': [('TGV16', None, 16)],
        'laptop16_val': [('TGV16k025', None, 16)],
    },
    'p3kappa': {
        'train': [('heater_strong', 0.216, 64), ('heater_weak', 0.00216, 64), ('hot_bump', None, 64),
                  ('tgv', 0.025, 64), ('tgv', 0.1, 64), ('kh', 1e-3, 64), ('kh', 9e-3, 64),
                  ('slab_p', 0.216, 64), ('slab_p', 1.944, 64)],
        'val': [('tgv', 0.05, 64), ('kh', 3e-3, 64), ('slab_p', 0.648, 64)],
        'T_res': [('tgv', 0.025, 128), ('tgv', 0.05, 128), ('tgv', 0.1, 128), ('heater_strong', 0.216, 128),
                  ('heater_weak', 0.00216, 128)],
        'T_unseen': [('slab_iso', 6e-5, 64), ('slab_iso', 2e-4, 64), ('slab_iso', 6e-4, 64), ('hotspots', 4.5e-6, 64),
                     ('hotspots', 4.5e-7, 64)],
        'T_extrap': [],
        'laptop_train': [('toy', 0.05, 16), ('toy', 0.1, 16)],
        'laptop_val': [('toy', 0.02, 16)],
        'laptop16_train': [('TGV16', None, 16)],
        'laptop16_val': [('TGV16k025', None, 16)],
    },
}
DESIGN = __import__('os').environ.get('ML3D_SPLIT_DESIGN', 'six_case')
LEAK_LEVEL = {'six_rung': 'run'}.get(DESIGN, 'physics')        # what the leak audit compares (ml3d/leak3d.py)
GROUPS = {k: list(v) for k, v in DESIGNS[DESIGN].items()}
TEST_GROUPS = ('T_res', 'T_unseen', 'T_extrap')
RECORD_TEST_GROUPS = ('T_unseen',)      # 128^3 test runs store a-priori metrics only, no fields (plan section 4.3)


def _k(kappa0):
    return 'na' if kappa0 is None else ('%g' % kappa0)


def physics_label(case, kappa0, N):
    return '%s_k%s_N%d' % (case, _k(kappa0), int(N))


def run_label(case, kappa0, N, M):
    return '%s_M%g' % (physics_label(case, kappa0, N), M)


def rung_overrides(spec=None):
    """rungs per case from env ML3D_RUNGS (or spec): 'H1:1,2,56.5,113,226;TGVL:1,3,5,10,20' -- Sanaa 2026-10-22: the data
    rungs span M ~1-3 up through the two-step limits and BEYOND them; the values come from the stability-probe job"""
    spec = spec if spec is not None else __import__('os').environ.get('ML3D_RUNGS', '')
    out = {}
    for part in [p for p in spec.split(';') if p.strip()]:
        c, _, ms = part.partition(':')
        out[c.strip()] = tuple(float(x) if '.' in x else int(x) for x in ms.split(',') if x.strip())
    return out


def setting(case, kappa0, N, group=None, rung_sel=None):
    fam, desc, srcs, rungs, start = CASES[case]
    rungs = rung_overrides().get(case, rungs)
    if rung_sel == 'coarse':
        rungs = (max(rungs),)
    elif rung_sel == 'fine':
        rungs = (min(rungs),)
    src = srcs[kappa0].get('N%d' % int(N))
    if src is None:
        raise KeyError('no source for %s kappa0=%s N=%d' % (case, kappa0, N))
    kind, _, ref = src.partition(':')
    return dict(case=case, kappa0=kappa0, N=int(N), family=fam, description=desc, source=kind, ref=ref or None,
                rungs=list(rungs), start=start, physics=physics_label(case, kappa0, N), group=group, cend=CEND.get(case))


def settings(split):
    """the settings of a split ('<split>_loop' = the in-loop records of the same settings)"""
    base = split[:-5] if split.endswith('_loop') else split
    if base not in GROUPS:
        raise KeyError('unknown split %r (known: %s)' % (split, sorted(GROUPS)))
    return [setting(g[0], g[1], g[2], base, g[3] if len(g) > 3 else None) for g in GROUPS[base]]


def runs_of(split):
    """(setting, M, run label) of every run of a split"""
    out = []
    for s in settings(split):
        for M in s['rungs']:
            out.append((s, M, run_label(s['case'], s['kappa0'], s['N'], M)))
    return out


def labels(split):
    return {lab for _, _, lab in runs_of(split)}


def physics_labels(split):
    return {s['physics'] for s in settings(split)}


def test_settings():
    return {g: settings(g) for g in TEST_GROUPS}


def size(split):
    return len(runs_of(split))
