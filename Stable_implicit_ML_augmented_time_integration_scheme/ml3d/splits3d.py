"""ml3d/splits3d.py -- THE single source of truth for what the 3-D nets are trained on, validated on and tested on
(3-D port of HOI ml/training/splits.py).  A SETTING is (case, kappa0, N) with a ladder of rungs M (dt = M dt_RK3); a RUN is
one (setting, rung) = one generating-run window.  Whole runs go to one split (adjacent steps / passes of a run are near-
duplicates); the leak audit (ml3d/leak3d.py) checks that the PHYSICS labels (case, kappa0, N) of train / val / every test
group are pairwise disjoint (test groups may share with each other, never with train / val).

Status: PROPOSED (plan PLAN_3D_JAXFLUIDS_v1 sections 1 and 4.5, decision D2).  The case set and roles are the plan's; the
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

# (case, kappa0, N) per group
GROUPS = {
    'train': [('heater_strong', 0.216, 64), ('heater_weak', 0.00216, 64), ('hot_bump', None, 64),
              ('tgv', 0.025, 64), ('tgv', 0.1, 64), ('kh', 1e-3, 64), ('kh', 9e-3, 64),
              ('slab_p', 0.216, 64), ('slab_p', 1.944, 64)],
    'val': [('tgv', 0.05, 64), ('kh', 3e-3, 64), ('slab_p', 0.648, 64)],
    'T_res': [('tgv', 0.025, 128), ('tgv', 0.05, 128), ('tgv', 0.1, 128), ('heater_strong', 0.216, 128),
              ('heater_weak', 0.00216, 128)],
    'T_unseen': [('slab_iso', 6e-5, 64), ('slab_iso', 2e-4, 64), ('slab_iso', 6e-4, 64), ('hotspots', 4.5e-6, 64),
                 ('hotspots', 4.5e-7, 64)],
    'T_extrap': [],
}
TEST_GROUPS = ('T_res', 'T_unseen', 'T_extrap')
RECORD_TEST_GROUPS = ('T_unseen',)      # 128^3 test runs store a-priori metrics only, no fields (plan section 4.3)


def _k(kappa0):
    return 'na' if kappa0 is None else ('%g' % kappa0)


def physics_label(case, kappa0, N):
    return '%s_k%s_N%d' % (case, _k(kappa0), int(N))


def run_label(case, kappa0, N, M):
    return '%s_M%g' % (physics_label(case, kappa0, N), M)


def setting(case, kappa0, N, group=None):
    fam, desc, srcs, rungs, start = CASES[case]
    src = srcs[kappa0].get('N%d' % int(N))
    if src is None:
        raise KeyError('no source for %s kappa0=%s N=%d' % (case, kappa0, N))
    kind, _, ref = src.partition(':')
    return dict(case=case, kappa0=kappa0, N=int(N), family=fam, description=desc, source=kind, ref=ref or None,
                rungs=list(rungs), start=start, physics=physics_label(case, kappa0, N), group=group)


def settings(split):
    """the settings of a split ('<split>_loop' = the in-loop records of the same settings)"""
    base = split[:-5] if split.endswith('_loop') else split
    if base not in GROUPS:
        raise KeyError('unknown split %r (known: %s)' % (split, sorted(GROUPS)))
    return [setting(c, k, N, base) for c, k, N in GROUPS[base]]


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
