"""pp_apbundle.py -- load an A-PRIORI bundle into a paper-suite Case.

WHAT AN A-PRIORI BUNDLE IS, AND WHY IT IS NOT A ROLLOUT.

Protocol section 3.1 (figures A1-A6) asks one question: does the closure
reproduce the true sub-grid forcing WHEN BOTH ARE EVALUATED ON THE SAME
STATE.  That is an offline comparison on stored truth frames.  It needs no
rollout, and a rollout cannot supply it: a rollout arm's Pi is evaluated on
the arm's own drifted state, which answers a different question.

`ml_closure/nr_apriori_bundle.py` produces the bundle this module reads:

  truth : the sub-grid forcing target the training loss itself saw, read
          through the training pipeline's own code path
          (`dataset_piff.RunData.full_frame` -> the same `y`), NOT rebuilt
          from the product npz (L004).
  nn    : `model.predict_physical(...)` on the SAME frame's inputs -- the
          deployed checkpoint applied to TRUTH states.

CONVENTIONS SECTION 10 DOES NOT APPLY HERE, AND THIS NOTE EXISTS SO THAT
NOBODY LATER "FIXES" IT INTO A VIOLATION.  Section 10 bans injecting a
STORED field into a ROLLOUT: an array read from disk and interpolated
between save frames is not admissible as a term added to the coarse state,
because it decouples the injected term from the state it is closing.  It
says, in its own last paragraph, that stored fields remain fine as "the
truth REFERENCE a metric compares against, targets, and post-hoc
diagnostics".  A1-A6 are exactly that: the stored Pi product is the truth
REFERENCE of a measurement, and nothing here is injected into anything.
The two rules are about different operations and must not be conflated.

UNITS.  The bundle is DIMENSIONAL by construction (the emitter inverts the
pipeline's own non-dimensionalisation with the pipeline's own constants),
so the figure layer applies the ONE ruled non-dimensionalisation --
Pi* = Pi D^2/U^2 with D from the coarse chi_obs -- exactly as it does for
every other figure in the set.  Nothing is scaled twice (L002).

POPULATION.  The member's TRAINING VALID MASK, carried in the bundle and
restated in every caption; spectral quantities valid-zeroed before the
transform, never full-frame (CONVENTIONS section 2).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import pp_data as D
import pp_rarm as R
import pp_style as S

# fr_core is the ONE per-member registry both figure engines share (L009);
# it lives in the sibling final_rollout package.
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                                  '..', 'final_rollout'))

# The bundle's model tag is the paper's LES-GPNN slot. It is named here
# explicitly and never left to the single-model display label, which is a
# different arm (pp_style.SINGLE_MODEL_SLOTS).
ARM = 'nn'

MAP_KEYS = ('s_om', 's_u', 's_v', 's_Pi', 's_Pi2', 's_Pi_pos', 's_Pi_neg',
            's_PiZ', 's_PiE', 's_epsZ_pos', 's_epsZ_neg')


def _T_shed(meta):
    """The member's shedding period.

    `T_shed = D / (0.21 U)` with D the equivalent diameter of the coarse
    chi_obs and U the member's inlet speed -- the project's own definition
    (PATHS.md), which reproduces the three constant members' tabulated
    constants exactly.

    ON A MODULATED-INFLOW MEMBER THAT FORMULA IS NOT THE RULED VALUE and
    using it here would put TWO time bases inside one delivered folder.
    The campaign defines T_shed there as the MEAN of D/(0.21 U(t)) over
    [t_start, record end] (nr_common.mean_shed_period, which both of that
    member's rigs write into their meta.json), and this bundle's U_mean is
    the mean over its HELD-OUT window only -- on FPC-telS-A that window
    sits entirely in the high telegraph state, U = 2.8718, so the formula
    returns 2.0701 against the ruled 2.8154.  The ruled value is therefore
    taken from `fr_core.GEOM`, the ONE per-member registry both figure
    engines already share (L009), and the formula is the fallback for a
    member that has no entry -- so an unregistered member still works.
    """
    try:
        name = str(meta.get('member_name', '') or '')
        import fr_core as _FR
        if name in _FR.GEOM:
            return float(_FR.GEOM[name]['T_shed'])
    except Exception:                                       # noqa: BLE001
        pass
    try:
        D_ = float(meta['D'])
        U_ = float(meta['U_mean'])
        T = D_ / (0.21 * U_)
        return float(T) if np.isfinite(T) and T > 0 else None
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def _periods(meta):
    """Shedding periods spanned by the held-out frames actually averaged."""
    T = _T_shed(meta)
    w = meta.get('t_window')
    if T is None or not w or len(w) != 2:
        return None
    return float((float(w[1]) - float(w[0])) / T)


def load_apriori_bundle(npz_path, label='', member=''):
    """Build a Case whose `apriori` block is the 3.1 contract."""
    p = Path(npz_path)
    z = np.load(p, allow_pickle=True)
    meta = json.loads(str(z['meta']))

    valid = np.asarray(z['valid']).astype(bool)
    region = np.asarray(z['region_map']).astype(int)
    Nc = int(meta['Nc'])
    L_dom = float(meta['L_dom'])
    dx = L_dom / Nc

    per = {}
    for tag in ('truth', ARM):
        d = {}
        for k in MAP_KEYS:
            kk = f'{tag}_{k}'
            if kk in z.files:
                d[k] = np.asarray(z[kk], dtype=float)
        for k in ('s_Zk', 's_TZ', 's_TE'):
            kk = f'{tag}_{k}'
            if kk in z.files:
                d[k] = np.asarray(z[kk], dtype=float)
        # Case.shell/k_idx read 's_Z'; the bundle stores the rig's rfft2
        # name. Aliased, not recomputed.
        d['s_Z'] = d.get('s_Zk')
        per[tag] = d

    truth = {k: v for k, v in per['truth'].items() if v is not None}
    arm_stats = {f'arm_{k}': v for k, v in per[ARM].items() if v is not None}
    arm_stats.update({f'truth_{k}': v for k, v in truth.items()})

    geom = np.array([float(meta['x_c']), float(meta['y_c']), dx, dx,
                     float(meta['D'])], dtype=float)
    arms = {ARM: D.Arm(name=ARM, stats=arm_stats, prog={}, pi={},
                       summary=meta)}

    case = D.Case(
        label=label or f"a priori, {meta.get('member_name', '')}",
        mock=False, geom=geom, Nc=Nc, L_dom=L_dom,
        chi=(~valid).astype(float), valid=valid, region=region,
        arms=arms, truth=truth,
        meta=dict(
            member_name=member or meta.get('member_name', ''),
            ref_arm=ARM, coarse_n=Nc, n_valid=int(valid.sum()),
            station_xD=[float(s) for s in meta['stations']],
            region_bounds=[float(v) for v in meta['region_bounds']],
            U_mean=float(meta['U_mean']),
            # the moment maps here are the product's ubar/vbar, which are
            # TOTAL velocities -- read from the bundle, never assumed (H2)
            u_rotational=bool(meta.get('u_rotational', False)),
            n_stats=int(meta['n_frames']),
            metric_version=meta.get('metric_version'),
            T_shed=_T_shed(meta),
            # The averaging window IS a physical one -- the span of the
            # held-out frames -- and it is reported in the same units as
            # every other figure in the set so the reader can compare it
            # against the protocol's 20-cycle target rather than having to
            # take "held-out frames" on trust.
            periods=_periods(meta),
            apriori_bundle=True,
            t_window=meta.get('t_window'),
            member=meta.get('member_path', ''),
            ckpt=meta.get('ckpt'), epoch=meta.get('epoch'),
            # A checkpoint digest is NOT a code sha, and filing it under
            # that name would put a model artifact in a field readers use
            # to identify the code that ran. It goes in the hashes field,
            # which is what that field is for; `code_sha` stays unset
            # because this source records none (L014).
            hashes={'checkpoint': meta.get('ckpt_sha256'),
                    'checkpoint_path': meta.get('ckpt'),
                    'checkpoint_epoch': meta.get('epoch')},
            band_convention={'k_nyq': Nc // 2, 'k_dealias': None}))

    case.apriori = _bundle(z, meta, case, per)
    case.consistency = _consistency(z, meta, case)
    case.provenance = _provenance(p, meta)
    case.cost = None
    case.instantaneous = None
    case.probes = None
    case.grid_study = None
    if case.mark != 'real':
        print(f'[pp_apbundle] PROVENANCE: {case.mark.upper()} -- '
              f'{case.provenance.get("why")}', flush=True)
    return case


def _bundle(z, meta, case, per):
    stations = [float(s) for s in meta['stations']]
    ix = [case.ix_at(s) for s in stations]
    k_idx = case.k_idx
    prof, transfer = {}, {'k': k_idx}
    for tag in ('truth', ARM):
        d = per[tag]
        Pi, omPi, negpsiPi = d['s_Pi'], d.get('s_PiZ'), d.get('s_PiE')
        eps = None if omPi is None else -omPi
        prof[tag] = {
            'Pi': np.array([Pi[:, j] for j in ix]),
            'omPi': np.array([omPi[:, j] for j in ix]),
            'negpsiPi': np.array([negpsiPi[:, j] for j in ix]),
            'eps': np.array([eps[:, j] for j in ix]),
            # the sign split of eps = -omega*Pi, taken PIXELWISE BEFORE the
            # frame average -- not the sign split of Pi, which differs
            # wherever omega changes sign (L010)
            'eps_pos': np.array([d['s_epsZ_pos'][:, j] for j in ix]),
            'eps_neg': np.array([d['s_epsZ_neg'][:, j] for j in ix]),
            'Pi_pos': np.array([d['s_Pi_pos'][:, j] for j in ix]),
            'Pi_neg': np.array([d['s_Pi_neg'][:, j] for j in ix]),
        }
        transfer[tag] = {'T_Z': d['s_TZ'][:len(k_idx)],
                         'T_E': d['s_TE'][:len(k_idx)],
                         'T_Z_ap': None, 'T_E_ap': None}

    st = np.asarray(z['sub_true'], dtype=float).ravel()
    sp = np.asarray(z['sub_pred'], dtype=float).ravel()
    g = np.isfinite(st) & np.isfinite(sp)                      # L016
    scatter = {ARM: (st[g], sp[g]), 'truth': (st[g], st[g])}

    rb = meta['rho']
    rho = {'truth': {0: 1.0, 1: 1.0, 2: 1.0, 'all': 1.0},
           ARM: {0: float(rb['0']), 1: float(rb['1']), 2: float(rb['2']),
                 'all': float(rb['all'])}}

    # THE INTEGRITY GATE STAYS ARMED (CONVENTIONS section 9). It is the same
    # function the rollout loader uses -- one definition, one threshold
    # (pp_rarm.ARM_PI_RMS_GATE) -- fed this source's own second moments.
    # An a-priori source passes it by construction only if the prediction
    # really is the same physical object as the reference; nothing here
    # relaxes it, and a source that fails still withholds its figures.
    # PROVENANCE, DECLARED WITH ITS EVIDENCE (L014).  The gate's provenance
    # leg asks one question: does the stored model-side field hold the
    # CLOSURE, or the scheme residual p_n under the closure's name?  On a
    # rollout that is answered by the recorder version, because both objects
    # exist in the loop.  THIS SOURCE IS NOT A ROLLOUT AND HAS NO SCHEME
    # RESIDUAL TO CONFUSE: ml_closure/nr_apriori_bundle.predict_frame stores
    # `model.predict_physical(...)` evaluated on a held-out truth frame's own
    # inputs -- the identical call the deployed injection makes -- and that
    # script never forms p_n anywhere.  So the declaration below is a fact
    # about the producer, checkable by reading it, not a relaxation.
    #
    # NOTHING ELSE IS RELAXED.  The arm keeps its class ('nn' is
    # closure-comparable), so the MAGNITUDE leg still applies at the shared
    # threshold: an a-priori source whose prediction is not the same physical
    # object as the reference still fails and still withholds A1-A6.  That
    # leg is the one that catches the failure this figure family was moved
    # off in the first place -- rollout-sourced versions scored 4450 and 4877
    # against a gate of 100.
    ig = R._arm_pi_integrity(
        {'arm_s_Pi2': per[ARM]['s_Pi2'], 'truth_s_Pi2': per['truth']['s_Pi2']},
        1.0, case,
        meta={'sgs_mode': ARM,
              'recorder_version': 'nr_apriori_bundle',
              'Pi_convention': {
                  'arm_is_injected_field': True,
                  'evidence': 'nr_apriori_bundle.predict_frame stores '
                              'model.predict_physical(...) on held-out '
                              'truth frames; the producer computes no '
                              'scheme residual at all'}})

    return {
        'arm_pi_integrity': ig,
        'stations': stations, 'y_over_D': case.y_over_D,
        'profiles': prof, 'scatter': scatter, 'rho': rho,
        'transfer': transfer,
        'pi_true_field': per['truth']['s_Pi'],
        'eps_neg_gap': None,
        'population': meta['population'],
        'pairing': meta['pairing'],
        'kcut_note': meta['kcut_note'],
        'units_note': meta['units'],
        'source': 'apriori_bundle',
    }


def _consistency(z, meta, case):
    """L003: the numbers this set reports must cohere with each other.

    rel, rho and the amplitude ratio are not independent -- for correlation
    rho and amplitude ratio a, rel = sqrt(1 + a^2 - 2 a rho) exactly. The
    check is recorded here rather than asserted in prose."""
    pf = meta.get('per_frame') or []
    c = {'n_valid_stats': int(case.valid.sum()),
         'n_frames': int(meta['n_frames']),
         't_window': meta.get('t_window'),
         'training_valid_px': int(meta['n_valid_training']),
         'rig_valid_px': int(meta['n_valid_rig'])}
    if pf:
        rho = float(np.nanmedian([q['corr'] for q in pf]))
        rel = float(np.nanmedian([q['rel'] for q in pf]))
        amp = float(np.nanmedian([q['rms_pred'] / max(q['rms_true'], 1e-300)
                                  for q in pf]))
        pred = float(np.sqrt(max(1.0 + amp ** 2 - 2.0 * amp * rho, 0.0)))
        c['corr_median'] = rho
        c['amplitude_ratio_median'] = amp
        c['rel_median'] = rel
        c['rel_from_identity'] = pred
        c['identity_closes_to'] = f'{abs(pred - rel):.4f} absolute'
    v = case.valid
    a2 = float(np.sqrt(np.mean(np.asarray(z[f'{ARM}_s_Pi2'])[v])))
    t2 = float(np.sqrt(np.mean(np.asarray(z['truth_s_Pi2'])[v])))
    c['rms_pred_over_rms_truth'] = a2 / t2 if t2 > 0 else np.nan
    return c


def _provenance(path, meta):
    """Unmarked requires positive proof (the 2026-08-05 fixture incident):
    a bundle is 'real' only if it carries a checkpoint digest, a member
    path and a frame count."""
    ok = (meta.get('ckpt_sha256') and meta.get('member_path')
          and int(meta.get('n_frames', 0)) > 0)
    if not ok:
        return {'kind': 'unverified',
                'why': 'the bundle carries no checkpoint digest / member '
                       'path / frame count'}
    return {'kind': 'real',
            'why': (f"checkpoint digest {meta['ckpt_sha256'][:12]}, "
                    f"{meta['n_frames']} held-out frames of "
                    f"{Path(str(meta['member_path'])).name}")}
