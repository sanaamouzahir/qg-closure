"""integrators/registry.py — name -> constructor. The production configurations are FROZEN here (SANAA5-ML, SANAA-ML,
ARK3, ...); a change needs a logged decision in specs/DECISIONS.md. Every entry takes (equation, backend=..., **opts)."""
from .competitors import SSPRK3, BDF2, BDF4, SDIRK3, Enright2, SBDF2, CNAB2, ARK3, ARK3NI, ETDRK4, EAM4, EAB3, EXPRB43, HEM2, ROS3P
from .sanaa import RHEM2, RHEM3

REGISTRY = {
    'SSPRK3': SSPRK3, 'BDF2': BDF2, 'BDF4': BDF4, 'SDIRK3': SDIRK3, 'Enright2': Enright2,
    'SBDF2': SBDF2, 'CNAB2': CNAB2, 'ARK3': ARK3,
    'ARK3-NI': ARK3NI,      # ARS(3,4,3) with Newton on the full stiff term in each implicit stage (18 Oct 18:55)
    'ETDRK4': ETDRK4, 'EAM4': EAM4, 'EAB3': EAB3, 'EXPRB43': EXPRB43, 'HEM2': HEM2,
    'ROS3P': ROS3P,
    # production: functional (Picard) corrections with Newton-Krylov fallback, stopped by the embedded estimate (15 Oct, 20:40)
    'rHEM2-E3': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', rho_first=False, L_at='iterate', first_step='estimate', **kw), 'rHEM2-E5': lambda p, **kw: RHEM2(p, E='deg5', solver='hybrid', **kw),   # production: estimate every step (est_every=2 rejected 16 Oct: +37% error on the Burgers front)
    'rHEM2-E3-est2': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', est_every=2, **kw),
    # ML-assisted variants (ml/ML_PLAN.md): learned error estimate, learned predictor, both
    'SANAA-quartic': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', pred='quartic', rho_first=False, first_step='estimate', **kw),   # action-free O(h^5) predictor, no ML
    'SANAA-Lit': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', L_at='iterate', **kw),       # L refreshed at every functional correction
    # ML variants use L refreshed at the iterate (L_at='iterate'): fewer fallbacks at coarse steps, errors unchanged (16 Oct)
    'SANAA-mlEst': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', est='ml', est_model='estimator_all', rho_first=False, est_check=32, first_step='estimate', **kw),
    'SANAA-mlPred': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', pred='ml', pred_model='tiny2_all', L_at='iterate', rho_first=False, first_step='estimate', **kw),
    'SANAA-mlPredM': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', pred='ml', pred_size='medium', L_at='iterate', **kw),
    'SANAA-mlPredD': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', pred='ml', pred_size='dilated', L_at='iterate', **kw),
    'SANAA-mlD': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', est='ml', pred='ml', pred_size='dilated', L_at='iterate', **kw),
    'SANAA-ml': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', est='ml', pred='ml', L_at='iterate', rho_first=False, est_check=32, first_step='estimate', **kw),
    # SANAA-ML: the reported variant — 66-MAC predictor and estimator trained on the conduction AND Burgers families (benchmarks held out)
    'SANAA-ML': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', est='ml', est_model='estimator_all', pred='ml', pred_model='tiny2_all', L_at='iterate', rho_first=False, est_check=32, first_step='estimate', **kw),
    'SANAA-auto': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', est='ml', est_model='estimator_all', pred='auto', pred_model='tiny2_all', L_at='iterate', rho_first=False, est_check=32, first_step='estimate', **kw),
    # three-step order-5 member (17 Oct, night)
    'rHEM3': lambda p, **kw: RHEM3(p, solver='hybrid', **kw),
    'rHEM3-quintic': lambda p, **kw: RHEM3(p, solver='hybrid', pred='quintic', **kw),
    'rHEM3-newton': lambda p, **kw: RHEM3(p, solver='newton', E1=None, **kw),
    'SANAA5-ML': lambda p, **kw: RHEM3(p, solver='hybrid', est='ml', est_model='estimator3', pred='ml3', pred_model='small_h3', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, **kw),
    'SANAA5-ML-clean': lambda p, **kw: RHEM3(p, solver='hybrid', est='ml', est_model='estimator3_clean', pred='ml3', pred_model='small_h3_clean', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, **kw),
    'SANAA5-VS': lambda p, **kw: RHEM3(p, solver='hybrid', est='ml', est_model='estimator3', pred='ml3', pred_model='small_h3', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, varstep=True, **kw),
    'SANAA5-auto': lambda p, **kw: RHEM3(p, solver='hybrid', est='ml', est_model='estimator3', pred='auto', pred_model='small_h3', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, **kw),
    # the four arms of the ML study (19 Oct): same scheme, theta = 0.2, same options; only the two switches differ
    'SANAA5-num': lambda p, **kw: RHEM3(p, solver='hybrid', pred='quintic', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, **kw),
    'SANAA5-mlPred': lambda p, **kw: RHEM3(p, solver='hybrid', pred='ml3', pred_model='small_h3', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, **kw),
    # ML only: the learned predictor with no rational fallback and no ML-off window (the admissibility guard and the rational first step stay)
    'SANAA5-ML-only': lambda p, **kw: RHEM3(p, solver='hybrid', est='ml', est_model='estimator3', pred='ml3', pred_model='small_h3', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, pred_fallback=False, **kw),
    'SANAA5-mlEst': lambda p, **kw: RHEM3(p, solver='hybrid', est='ml', est_model='estimator3', pred='quintic', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, **kw),
    'SANAA-mlT': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', est='ml', pred='ml', pred_size='tiny', L_at='iterate', rho_first=False, est_check=32, first_step='estimate', **kw),
    'SANAA-mlM': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', est='ml', pred='ml', pred_size='medium', L_at='iterate', **kw),
    'rHEM2-R4': lambda p, **kw: RHEM2(p, E='R4', solver='hybrid', **kw),      # single-real-pole quartic denominator (4 solves of ONE operator per action)
    'abl-newtonKrylov': lambda p, **kw: RHEM2(p, E='deg3', solver='newton', **kw),   # Newton-GMRES corrections, same stop rule
    'abl-staleNm': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', stale_Nm=True, **kw),   # N_{n-1} not re-formed with the current L
    'rHEM2-E3-est4': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', est_every=4, **kw),
    'abl-Eform': lambda p, **kw: RHEM2(p, E='deg3', form='E', L_at='base', solver='newton', **kw),      # the lanes' production form (E-form, L at u_n, Newton-GMRES with E^{-1} preconditioner)
    'abl-Eform-Lpred': lambda p, **kw: RHEM2(p, E='deg3', form='E', solver='newton', **kw),
    'rHEM2-E3-acP': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', fallback_precond='chordJ', **kw),   # fallback preconditioned by the factored x=0 operator of the FULL Jacobian
    'abl-fullNewton': lambda p, **kw: RHEM2(p, E='deg3', E1=None, **kw),
    # cheaper-solver candidates (15 Oct evening): functional iteration instead of Newton-GMRES, hybrid, action-free predictor
    'rHEM2-E3-picard': lambda p, **kw: RHEM2(p, E='deg3', solver='picard', **kw),
    'rHEM2-E3-hybrid': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', **kw),
    'rHEM2-E3-hybrid-freeP': lambda p, **kw: RHEM2(p, E='deg3', solver='hybrid', pred='hermite_u', **kw),
    'rHEM2-E3-freeP': lambda p, **kw: RHEM2(p, E='deg3', pred='hermite_u', **kw),
    # ablations of ours (F7)
    'abl-PC1': lambda p, **kw: RHEM2(p, E='deg3', corrections=1, E1=None, **kw),   # predictor + ONE Newton correction (linearly implicit)
    'abl-PC2': lambda p, **kw: RHEM2(p, E='deg3', corrections=2, E1=None, **kw),
    'abl-NdotOff': lambda p, **kw: RHEM2(p, E='deg3', hermite=False, **kw),
    'abl-LatUn': lambda p, **kw: RHEM2(p, E='deg3', L_at='base', **kw),
    'abl-chord': lambda p, **kw: RHEM2(p, E='deg3', chord=True, **kw),
    'abl-noHess': lambda p, **kw: RHEM2(p, E='deg3', hessian=False, **kw),
    'abl-L0': lambda p, **kw: RHEM2(p, E='deg3', L_scale=0.0, **kw),
    'abl-Lhalf': lambda p, **kw: RHEM2(p, E='deg3', L_scale=0.5, **kw),
}

# New keys (18 Oct, stage 2; specs/DECISIONS.md). Not production entries. Each is the SANAA5-ML-clean option set with only
# the two nets changed: est_model -> models/<est_model>/weights.pkl, pred_model tag -> models/predictor3_<tag>/weights.pkl.
# jaxlegacy: the legacy-data nets trained by the JAX port (D.5.3 regression); v2: the ensemble nets (D.4.2).
REGISTRY['SANAA5-ML-jaxlegacy'] = lambda p, **kw: RHEM3(p, solver='hybrid', est='ml', est_model='estimator3_jaxlegacy', pred='ml3', pred_model='jaxlegacy', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, **kw)
REGISTRY['SANAA5-ML-v2'] = lambda p, **kw: RHEM3(p, solver='hybrid', est='ml', est_model='estimator3_v2', pred='ml3', pred_model='v2', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, **kw)
# SANAA-5 with NO ML (19 Oct, Sanaa R8 lane 4): the SANAA5-ML option set with the two learned components replaced by the
# exact ones (embedded estimate computed, rational predictor); the a-posteriori validation's no-ML twin. (rHEM3 differs: E1 0.1.)
REGISTRY['SANAA5-noML'] = lambda p, **kw: RHEM3(p, solver='hybrid', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, **kw)


PRODUCTION = ('SANAA5-ML', 'SANAA-ML', 'rHEM3', 'rHEM2-E3', 'ARK3', 'ARK3-NI', 'ETDRK4', 'EXPRB43', 'ROS3P', 'SDIRK3', 'BDF4')
FIGURE_SET = ('SANAA5-ML', 'ARK3', 'ARK3-NI', 'ETDRK4', 'EXPRB43', 'ROS3P', 'SDIRK3', 'BDF4', 'SSPRK3')   # the schemes on every figure (PLOT_CONVENTIONS_TEST.md §0)
def make(name, equation, backend=None, **opts):
    from .linear.solvers import KrylovRational
    return REGISTRY[name](equation, backend=backend or KrylovRational, **opts)
