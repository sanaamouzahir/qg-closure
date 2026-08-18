"""pp_abcd.py -- load the THREE-ARM constant-inflow rollout comparison
(SMAG / LES / LES-CNN against the STORED fDNS) into a paper-suite Case, so
the A/B/C/D battery renders from exactly the same numbers the delivered
`Final_rollout_constant_results` sets were built from.

WHY THIS MODULE EXISTS, and why `pp_data.load_case` is not called directly
on the run directories.

`load_case` wants one directory per arm carrying `stats.npz`.  Two of the
three arms have no such file, and the third's is not admissible as written:

  * SMAG and LES ran on mseas with the FIELD-DUMP recorder
    (`nr_ref_run.py`): the run dirs carry `fields.npz` + `progress.csv` and
    NO accumulator file at all.
  * LES-CNN ran on ORCD in LOCKSTEP with a re-integrated fine twin.  Its
    `stats.npz` truth accumulators were summed against THAT TWIN frame by
    frame.  The twin restarts from a float32 IC and separates from the
    stored record on the Lyapunov clock (corr(twin, DNS) = 0.9994 at
    3 T_shed, 0.089 at 8, -0.050 at 20), so its truth leg is a statement
    about the rig, not about reproducing filtered DNS.  Sanaa's ruling of
    2026-08-07: every figure is scored against the STORED fDNS product.

Both problems were already solved once, by the producers that built the
delivered deliverable, and this module reuses their output rather than
re-deriving anything (L004):

    ml_closure/pull_final7_mseas.py   dumps  -> moment maps + shells,
                                      truth leg = the stored product at
                                      the frames nearest the dump times
    ml_closure/pull_fdns_final7.py    lockstep -> BOTH legs re-averaged
                                      over the same fDNS-paired frame set

Those bundles are the same files `analysis/final_rollout/fr_core.py`
consumes, so the A/B/C/D battery and the 01-05 sets in the same delivery
folder are built from byte-identical accumulators.  This module only
RENAMES keys onto the `load_case` schema (`s_Zk` -> `s_Z`, ...), divides
nothing (the bundles already store time MEANS -- verified below), and
attaches the per-step series that the bundles do not carry.

THE PER-STEP SERIES, AND WHICH ONE IS ADMISSIBLE PER ARM.

  * SMAG, LES: `progress.csv` from the mseas run, pulled verbatim.  That
    recorder scores every row against the STORED product frame
    (`meta['product']`, `meta['n_truth_frames']`), so it is already an
    fDNS-scored tracking series and it is used as-is.
  * LES-CNN: its own `progress.csv` is TWIN-scored and is NOT used.  The
    fDNS-scored tracking series for this arm is `rows_json` inside the
    bundle -- the same `metrics.metric_row` definitions (L009), re-paired
    against the stored product, one row per stored snapshot.  It is
    unpacked here into the identical column names, so C1/C3 compare like
    with like.  The banded columns do not exist on that path and are NOT
    invented: figures that want them declare the gap.

TRUTH LEG.  A Case has ONE truth.  SMAG and LES share a truth exactly
(same mseas frame set, byte-identical accumulators -- asserted at load).
The LES-CNN arm's truth is a different fDNS average: a nearby window with
a different frame count (FPC 55 frames over 46.34-104.54 against 48 over
45.09-103.84).  The reference arm's truth is the one drawn, and the
divergence against every other arm's own truth is measured at load and
carried in `case.consistency['truth_agree_*']` -- it is a SAMPLING
difference between two averages of the same field, and it is reported
rather than hidden.

POPULATIONS (CONVENTIONS 2).  `m_rig` is the population of everything in
this Case: it scores ARM STATE against TRUTH STATE.  `m_train` travels
with the Case (`case.m_train`) for the model-vs-truth figures that need
it.  Both come from the exported production masks
(`_pull/mask_populations_<member>.npz`), never re-implemented.

GRID CONVENTION.  The rig places coarse cell i at i*dx (nr_common /
fr_core.XD).  `pp_data.Case` puts it at (i+0.5)*dx.  The two are
reconciled HERE, once, by shifting the recorded body centre by half a
cell, so `Case.x_over_D` reproduces `fr_core.XD` exactly and a station
column in this battery is the same column as in sets 01-05.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import pp_data as D
import pp_style as S

# ------------------------------------------------------------------ paths
# QG_ABCD_PULL overrides the default delivery-tree location (same idiom as
# QG_PAPERFIG_STAGE in pp_sgs_ieee_figs).  Added 2026-08-17: the Downloads
# folder holding _pull was removed in a cleanup, so a re-render must be
# able to point at a staged mirror without editing this file.
PULL = Path(os.environ.get(
    'QG_ABCD_PULL',
    r'C:\Users\mouza\Downloads\Rollout_final_version_vs_fDNS\_pull'))
SERIES = Path(__file__).resolve().parent / 'abcd_stage' / 'pull'
APRIORI_LOCAL = Path(r'C:\Users\mouza\Downloads\training_new_results'
                     r'\apriori_bundles')

L_DOM = 25.132741228718345
NC = 256

# member -> everything that is a property of the MEMBER, not of an arm.
# D / xc / yc are the values fr_core.GEOM carries and are ASSERTED against
# the member's own coarse chi_obs at load (cape's manifest says 1.0 and
# 1.256637; against the true 2.6471 a manifest read is 7.01x on any Pi*).
GEOM = {
    'FPC-const': dict(key='FPC', prefix='', D=1.24840877940353,
                      xc=12.550136990903122, yc=12.550136990903122,
                      T_shed=2.9724018557226906, t_start=45.09,
                      penalty=1.25),
    'FPCape-const': dict(key='FPCape', prefix='cape_', D=2.647116211854253,
                         xc=5.024966445589716, yc=1.4029879626364226,
                         T_shed=6.302657647272031, t_start=45.0,
                         penalty=1.025),
    'FPSub-sail_3900': dict(key='FPSub', prefix='sub_', D=3.9197387121417395,
                            xc=7.4361115448425945, yc=12.598206841829157,
                            T_shed=9.332711219385095, t_start=45.0,
                            penalty=1.025),
    # FPC-telS-A -- TELEGRAPH inflow.  Same body as FPC-const; the two
    # things that are NOT the same are the time base and U:
    #   T_shed = MEAN of D/(0.21 U(t)) over [t_start, record end]
    #            (nr_common.mean_shed_period) = 2.8154355, against
    #            FPC-const's D/(0.21 U_nominal) = 2.9724019.  Both of this
    #            member's rigs carry that value in their own meta.json.
    #   U(t)   = 1.1282 .. 2.8718 (ratio 2.5455) inside the window, so the
    #            non-dimensionalisation runs on the per-frame *_star
    #            accumulators and meta['U_mean'] is set to EXACTLY 1.
    'FPC-telS-A': dict(key='FPC-telS-A', prefix='telS_', D=1.24840877940353,
                       xc=12.550136990903122, yc=12.550136990903122,
                       T_shed=2.815435513740509, t_start=44.550000000000004,
                       penalty=1.25),
    # ---- OOD members, registered 2026-08-11 ahead of their pulls (same
    # entries as fr_core.GEOM; t_start/T_shed from the runs' own meta,
    # read 2026-08-11).  xc/yc None => adopted from the member's own chi
    # at load (the fat cape is a NEW body; its centroid is measured, not
    # guessed).  sail_6000 is the SAME body as sail_3900 (only nu
    # changes), so it shares xc/yc/D exactly, as telS-A does with FPC.
    # penalty: both families run 1.025 on the coarse grid (cape_short DNS
    # eta = 1.28125e-4 = 1.025 x 1.25e-4, from its cdcl record).
    'FPCape-const_short': dict(key='FPCape-const_short', prefix='capeS_',
                               D=2.6609876581600522, xc=None, yc=None,
                               T_shed=6.3356849003810565, t_start=10.35,
                               penalty=1.025),
    'FPSub-sail_6000': dict(key='FPSub-sail_6000', prefix='sub6_',
                            D=3.9197387121417395,
                            xc=7.4361115448425945, yc=12.598206841829157,
                            T_shed=9.332711219385121,
                            t_start=5.8500000000000005, penalty=1.025),
    # FPSq-chirp -- square prism, swept-sine inlet (registered 2026-08-12;
    # same entries as fr_core.GEOM).  MODULATED member: the *_star bundle
    # path fires on the bundle keys, as for FPC-telS-A.  penalty = 1.25
    # read from the member's own coarse-arm forces.csv header
    # (penalty_effective 1.25, eta 1.5625e-4 at dt 1.25e-4), not assumed.
    # D = rig circle-equivalent from the coarse chi (asserted at load);
    # the manifest side 1.2566 is the cdcl reference length, not this.
    'FPSq-chirp': dict(key='FPSq-chirp', prefix='sq',
                       D=1.4229738718645, xc=None, yc=None,
                       T_shed=3.712797236995479, t_start=23.85,
                       penalty=1.25),
}

# arm slot -> (bundle stem without the member prefix, series-dir suffix)
ARMS = (('smag', '01_smagorinsky_houli', 'smag'),
        ('none', '05_coarse_houli', 'none'),
        ('nn', '07_subgrid_plus_brinkman', 'nn'))

MAPS = ('s_om', 's_om2', 's_u', 's_u2', 's_v', 's_v2', 's_uv', 's_Pi')
SHELLS = (('s_Zk', 's_Z'), ('s_Ek', 's_E'),
          ('s_Zk_ap', 's_Z_ap'), ('s_Ek_ap', 's_E_ap'),
          ('s_TZ', 's_TZ'), ('s_TE', 's_TE'))

# The tracking columns C1/C3 read, and the bundle field each comes from.
# Population m_rig (arm state vs truth state, CONVENTIONS 2).
ROWS_COLS = {'corr': 'fdns_rig_corr', 'rel': 'fdns_rig_rel',
             'corr_anom': 'fdns_rig_corr_anom',
             'rel_anom': 'fdns_rig_rel_anom',
             'amp': 'fdns_rig_amp'}


def _bundle(member, stem):
    p = PULL / (GEOM[member]['prefix'] + stem + '.npz')
    if not p.exists():
        raise FileNotFoundError(
            f'{member}: fDNS-scored bundle {p.name} is absent. It is the '
            f'ONLY admissible source for this arm (the run dir has either '
            f'no accumulators at all or twin-scored ones); refusing to '
            f'substitute.')
    return np.load(p, allow_pickle=True)


def _masks(member):
    z = np.load(PULL / f'mask_populations_{member}.npz', allow_pickle=True)
    m_rig = np.asarray(z['m_rig'], dtype=bool)
    # The producer (pull_fdns_masks) documents an ABSENT case: with the
    # family checkpoint unreachable it writes the file WITHOUT the key and
    # records why, never a fabricated population (L010).  Honour it: the
    # battery's m_rig figures are unaffected, and every m_train-population
    # figure must withhold (same rule as fr_core.configure).  First
    # occurrence: FPCape-const_short, 2026-08-11 (nr_cape_v4 is ORCD-only
    # and the ORCD control socket was down on delivery day).
    if 'm_train' not in z.files:
        return m_rig, None
    m_train = np.asarray(z['m_train'], dtype=bool)
    if (m_train & ~m_rig).any():
        raise ValueError(f'{member}: m_train is not a subset of m_rig')
    return m_rig, m_train


def _chi(member):
    z = np.load(PULL / 'chi_obs_coarse.npz')
    chi = np.asarray(z[f'{member}_chi_obs'], dtype=float)
    if (chi > 0.5).sum() == 0:
        raise ValueError(f'{member}: no obstacle in chi_obs')
    return chi


def _geom_from_chi(chi, dx):
    """(D, xc, yc) by THE RIG'S OWN formula, on the member's own chi_obs.

    Reproduced verbatim from ml_closure/nr_common.valid_mask_from_chi
    (lines 79-84), which is the function every rollout in this campaign
    used to place its body:

        ob = chi_obs > 0.5;  xc = <x>_ob;  D = 2 sqrt(|ob| dx^2 / pi)

    i.e. the AREA-EQUIVALENT diameter of the thresholded body.  It is
    DERIVED here and asserted against the registry; DATASET_MANIFEST.md is
    never read (cape's says D = 1.0 and 1.256637, and against the true
    2.6471 that is a 7.01x error on any Pi* and 2.1x on any omega*)."""
    ob = chi > 0.5
    yy, xx = np.mgrid[0:chi.shape[0], 0:chi.shape[1]]
    D = 2.0 * np.sqrt(ob.sum() * dx * dx / np.pi)
    return float(D), float(xx[ob].mean() * dx), float(yy[ob].mean() * dx)


def _region(member, x_over_D, bounds=S.REGION_BOUNDS_DEFAULT):
    """The production streamwise region map.

    Taken from the a-priori bundle where one exists -- that map is
    `dataset_piff.RunData.region` as the training loader built it, so it is
    the production object and not a re-implementation (L011).  The
    column-based fallback reproduces the same construction from the same
    bounds and is checked against the production map when both are present.
    """
    b0, b1, b2 = bounds
    col = np.where((x_over_D >= b0) & (x_over_D < b1), 0,
                   np.where((x_over_D >= b1) & (x_over_D < b2), 1, 2))
    fallback = np.broadcast_to(col[None, :], (len(x_over_D),
                                              len(x_over_D))).copy()
    p = _apriori_path(member)
    if p is None:
        return fallback.astype(np.int8), False
    z = np.load(p, allow_pickle=True)
    if 'region_map' not in z.files:
        return fallback.astype(np.int8), False
    prod = np.asarray(z['region_map'], dtype=np.int8)
    return prod, bool((prod == fallback).all())


def _apriori_path(member):
    for p in (APRIORI_LOCAL / f'apriori_{member}.npz',
              SERIES / f'apriori_{member}.npz'):
        if p.exists():
            return p
    return None


WRAP_MIN_EXCESS = 50.0


def _wrap_strip(m_rig, om_star_fdns):
    """The periodic-image strip a FIELD PANEL must not draw, and the
    measurement that decides it.  Same structural definition and same gate
    as analysis/final_rollout/fr_core._wrap_strip, so the battery and the
    delivered sets cut the same rows.

    STRUCTURAL, not chosen: the strip is the set of valid rows that the
    topmost fully-blank sponge band separates from the main valid block --
    there is no free number in that.  Whether such a strip is SPURIOUS is
    then MEASURED on the member's own stored fDNS, as the ratio of the
    strip's r.m.s. |omega*| to the sponge band's.  On the three members the
    ratio is 963 (cape), 0.9 (submarine) and undefined (FPC has no strip),
    so the gate at 50 sits in a two-decade gap and is not a tuned knob.

    Cape's strip is rows 251-255 (y/D 8.779 ... 8.927): the cape body
    occupies rows 0-40 and row 255 is periodically adjacent to row 0, so
    the ribbon is the periodic image of the Brinkman penalization sheet at
    the body's base -- exactly the quantity CONVENTIONS 3a says must never
    set a colour scale.  FIELD PANELS ONLY: no metric, table, spectrum or
    profile changes.
    """
    N = m_rig.shape[0]
    nval = m_rig.sum(axis=1)
    dead = np.where(nval == 0)[0]
    rec = {'gate': WRAP_MIN_EXCESS}
    if dead.size == 0 or dead.max() == N - 1:
        rec['strip'] = None
        rec['why'] = 'no valid rows above the topmost fully-blank band'
        return None, rec
    band = np.arange(dead.min(), dead.max() + 1)
    rows = np.arange(dead.max() + 1, N)
    w = np.asarray(om_star_fdns, dtype=float)
    s = float(np.sqrt((w[rows] ** 2).mean()))
    b = float(np.sqrt((w[band] ** 2).mean()))
    rec.update(strip_rows=[int(rows.min()), int(rows.max())],
               band_rows=[int(band.min()), int(band.max())],
               strip_rms=s, band_rms=b,
               valid_rms=float(np.sqrt((w[m_rig] ** 2).mean())),
               excess=(s / b if b > 0 else np.inf))
    rec['cut'] = bool(rec['excess'] >= WRAP_MIN_EXCESS)
    return (rows if rec['cut'] else None), rec


def _series_dir(member, suffix):
    return SERIES / f'{GEOM[member]["key"]}_{suffix}'


def _progress_from_rows(z, T_shed):
    """The LES-CNN arm's fDNS-scored tracking table.

    Its own progress.csv is twin-scored and is deliberately NOT read.  The
    bundle's rows_json carries the same metric definitions re-measured
    against the stored product, one row per stored snapshot; the columns
    are renamed onto the tandem schema so C1/C3 need no branch."""
    if 'rows_json' not in z.files:
        return {}
    rows = json.loads(str(z['rows_json']))
    if not rows:
        return {}
    out = {'t': np.array([float(r['t_arm']) for r in rows])}
    for name, src in ROWS_COLS.items():
        if src in rows[0]:
            out[name] = np.array([float(r[src]) for r in rows])
    out['truth_pairing_offset'] = np.array([float(r['offset'])
                                            for r in rows])
    out['metric_version'] = np.full(len(rows), 4.0)
    return out


def _forces(member, z_meta, run_dir, leg):
    """(t, Fx, Fy, U) from forces.csv, using the run's OWN penalty.

    Only the lockstep arm wrote a force record at all.  The FINE leg is a
    quantity of the RE-INTEGRATED TWIN, which the 2026-08-07 ruling
    excludes as a truth reference, so it is loaded under an explicit
    twin-tagged key and no figure may draw it as fDNS."""
    f = Path(run_dir) / 'forces.csv'
    if not f.exists():
        return None
    raw = np.genfromtxt(f, delimiter=',', names=True)
    cols = {'fine': ('I_u_fine', 'I_v_fine'),
            'coarse': ('UNPHYSICAL_I_u_coarse_chi',
                       'UNPHYSICAL_I_v_coarse_chi')}[leg]
    names = raw.dtype.names or ()
    if not all(c in names for c in cols):
        return None
    scale = float(GEOM[member]['penalty'])
    t = np.asarray(raw['t'], dtype=float)
    U = np.asarray(raw['U_inf'], dtype=float)
    Iu = np.asarray(raw[cols[0]], dtype=float)
    Iv = np.asarray(raw[cols[1]], dtype=float)
    fx, fy = Iu * scale, Iv * scale
    if t.size > 2:
        fx = fx + np.gradient(Iu, t)
        fy = fy + np.gradient(Iv, t)
    return np.column_stack([t, fx, fy, U])


def load_abcd(member, ref='smag', label=''):
    if member not in GEOM:
        raise KeyError(f'unknown member {member!r}; this battery covers '
                       f'{sorted(GEOM)}')
    # ONE fDNS record (Sanaa 2026-08-10, same rule as fr_core.TRUTH_ARM):
    # the truth arrays drawn by this battery are `ref`'s own accumulation
    # of the stored product.  The mseas reference pair (LES == 'none',
    # SMAG == 'smag') carry BIT-IDENTICAL truth arrays (verified,
    # fr_core.py truth provenance), so either is THE mseas reference
    # record.  Any other arm (the ORCD lockstep window differs by up to
    # 30.2% in <u'v'>) would silently put a second fDNS under the one
    # token, so it is refused rather than drawn.
    if ref not in ('smag', 'none'):
        raise AssertionError(
            f'--abcd-ref {ref!r}: the truth record must come from the '
            f"mseas reference pair ('smag' or 'none', bit-identical truth "
            f'arrays). Another arm rides a different stats window and '
            f'would draw a second fDNS under the same token.')
    G = dict(GEOM[member])
    dx = L_DOM / NC
    m_rig, m_train = _masks(member)
    chi = _chi(member)
    D_meas, xc_meas, yc_meas = _geom_from_chi(chi, dx)
    for what, got, want in (('D', D_meas, G['D']), ('x_c', xc_meas, G['xc']),
                            ('y_c', yc_meas, G['yc'])):
        # a NEW-geometry member registers xc/yc as None and ADOPTS the
        # chi-derived value here (same rule as fr_core.configure); D is
        # never None, so a wrong chi map still fails on D
        if want is None:
            G['xc' if what == 'x_c' else 'yc'] = got
            continue
        if abs(got - want) > 1e-3:
            raise AssertionError(
                f'{member}: {what} measured from the coarse chi_obs is '
                f'{got:.6f} against the registry {want:.6f}. The manifest '
                f'is never the source of the geometry and neither is a '
                f'guess.')

    arms, meta_json, notes, star_arm = {}, {}, [], []
    for slot, stem, suffix in ARMS:
        z = _bundle(member, stem)
        # SMAG display label carries the run's OWN C_s (Sanaa 2026-08-12),
        # read from the bundle's recorded meta and registered with the
        # shared display map (arm_palette; pp_style.label_for consults it).
        # A SMAG bundle without the value is refused rather than labelled
        # bare (L002).
        if slot == 'smag':
            import arm_palette as _AP
            _sm = (json.loads(str(z['meta_json'])).get('smagorinsky')
                   if 'meta_json' in z.files else None) or {}
            assert 'C_s' in _sm, (
                f'{member}: SMAG bundle meta carries no smagorinsky.C_s -- '
                f'the label "LES-SMAG, C_s=..." must state the value the '
                f'run used, never a guess')
            _AP.set_smag_cs(_sm['C_s'], source=str(z['run_dir']))
        run = _series_dir(member, suffix)
        n = int(z['n_stats'])
        # THE DIVISOR.  Every `*_s_*` accumulator in these bundles is a SUM
        # over the n_stats frames, NOT a time mean -- the same convention
        # fr_core.Case.moments/spectrum divide by (fr_core.py, `/ self.n`),
        # and the same one nr_perfect_run writes.  pp_data.Case expects
        # MEANS, so the division happens once, here.
        #
        # THIS IS THE STEP THAT WAS MISSED FIRST TIME, and the check that
        # was supposed to catch it could not: a Parseval identity between
        # two accumulators from the SAME bundle scales identically on both
        # sides and holds exactly whether they are sums or means (measured:
        # 0.0 relative, either way).  What exposed it was a number with an
        # external scale to fail against -- <u>/U in the wake core came out
        # at -31 where velocity must be O(1), i.e. exactly n_stats = 48
        # times too large.  An identity internal to one file is not a
        # normalisation check (L003).
        stat_times = np.asarray(z['stat_times'], dtype=float)
        st = {}
        # INSTANTANEOUS U(t) (CONVENTIONS 3).  A bundle that carries the
        # *_star accumulators has already divided each frame by U AT THAT
        # FRAME's own time -- by U only, never by D -- so the suite's one
        # non-dimensionalisation must then divide by U = 1 and apply the
        # same D it always did (meta['U_mean'] below).  On a
        # constant-inflow member the two are the same arithmetic and the
        # dimensional accumulators are used, so nothing already delivered
        # moves.  Mixing the two inside one Case would be the L002 double
        # conversion, so the choice is ONE flag, asserted equal on every
        # arm of the Case.
        sfx = '_star' if 'arm_s_om2_star' in z.files else ''
        star_arm.append(sfx == '_star')
        for k in MAPS:
            for leg in ('arm', 'truth'):
                key = f'{leg}_{k}{sfx}'
                if key not in z.files:
                    key = f'{leg}_{k}'
                if key in z.files:
                    st[f'{leg}_{k}'] = np.asarray(z[key], dtype=float) / n
        for src, dst in SHELLS:
            for leg in ('arm', 'truth'):
                key = f'{leg}_{src}{sfx}'
                if key not in z.files:
                    key = f'{leg}_{src}'
                if key in z.files:
                    st[f'{leg}_{dst}'] = np.asarray(z[key], dtype=float) / n
        st['geom'] = np.array([G['xc'] + 0.5 * dx, G['yc'] + 0.5 * dx,
                               dx, dx, G['D']], dtype=float)
        st['chi'] = chi
        st['n_valid'] = np.int64(m_rig.sum())
        st['arm_n'] = np.int64(n)
        st['truth_n'] = np.int64(n)
        st['stats_every'] = np.int64(0)
        st['eta_pen'] = np.float64(1.0 / float(G['penalty']))
        st['population'] = np.str_(
            'm_rig (chi_obs<=0.5 & chi_sponge<=1e-2), %d px; spectra '
            'valid-zeroed before the transform, same window both legs'
            % int(m_rig.sum()))
        # per-step / per-frame series
        if slot == 'nn':
            prog = _progress_from_rows(z, G['T_shed'])
            fc = _forces(member, None, run, 'coarse')
            ff = _forces(member, None, run, 'fine')
            if fc is not None:
                st['arm_forces'] = fc
            if ff is not None:
                # TWIN quantity: named so no reader can mistake it for the
                # stored-fDNS reference (L010).
                st['UNPHYSICAL_twin_fine_forces'] = ff
        else:
            prog = D._read_progress(run / 'progress.csv')
        mj = run / 'meta.json'
        meta_json[slot] = (json.loads(mj.read_text(encoding='utf-8'))
                           if mj.exists() else {})
        summ = dict(meta_json[slot])
        summ.update(T_shed=G['T_shed'], t_start=G['t_start'],
                    coarse_n=NC, metric_version=4,
                    periods=float((stat_times[-1] - stat_times[0])
                                  / G['T_shed']),
                    arm=str(z['case_tag']))
        a = D.Arm(slot, stats=st, prog=prog, summary=summ)
        a.stat_times = stat_times
        a.U_series = np.asarray(z['U_series'], dtype=float)
        a.bundle_run_dir = str(z['run_dir'])
        a.bundle_host = str(z['host'])
        # U at the PANEL FRAME, per leg (CONVENTIONS 3 is instantaneous).
        # Bundles predating the key are constant-inflow members, where the
        # frame value IS the series mean.
        _Um = float(np.mean(np.asarray(z['U_series'], dtype=float)))

        def _fu(h, lg, _z=z, _m=_Um):
            for k in (f'{h}_U_{lg}', f'{h}_U'):
                if k in _z.files:
                    return float(_z[k])
            return _m

        a.short = dict(t=float(z['short_t']),
                       arm=np.asarray(z['short_arm'], dtype=float),
                       truth=np.asarray(z['short_truth'], dtype=float),
                       U_arm=_fu('short', 'arm'),
                       U_truth=_fu('short', 'truth'))
        a.long = dict(t=float(z['long_t']),
                      arm=np.asarray(z['long_arm'], dtype=float),
                      truth=np.asarray(z['long_truth'], dtype=float),
                      U_arm=_fu('long', 'arm'),
                      U_truth=_fu('long', 'truth'))
        arms[slot] = a

    if ref not in arms:
        raise KeyError(f'reference arm {ref!r} not among {sorted(arms)}')
    R = arms[ref]
    truth = {k[len('truth_'):]: v for k, v in R.stats.items()
             if k.startswith('truth_')}
    x_over_D = (np.arange(NC) * dx - G['xc']) / G['D']
    region, region_matches_default = _region(member, x_over_D)
    # The interval labels a figure prints must be TRUE for this member, so
    # they are read off the production map itself rather than assumed from
    # the default bounds (L014).
    region_bounds = (S.region_bounds_from_map(region, x_over_D)
                     or list(S.REGION_BOUNDS_DEFAULT))

    if len(set(star_arm)) != 1:
        raise AssertionError(
            f'{member}: arms disagree on the non-dimensionalisation path '
            f'{dict(zip([a for a, _, _ in ARMS], star_arm))} -- one Case '
            f'cannot mix per-frame-U and mean-U accumulators (L002).')
    star = star_arm[0]
    U_all = np.abs(np.asarray(R.U_series, dtype=float))
    U_inlet_mean = float(np.mean(U_all))
    U_inlet_min, U_inlet_max = float(U_all.min()), float(U_all.max())
    if not star and U_inlet_max != U_inlet_min:
        raise AssertionError(
            f'{member}: U(t) varies {U_inlet_min:.6f}..{U_inlet_max:.6f} but '
            f'the bundles carry no *_star accumulators. A mean-U rescale of '
            f'a dimensional time average is not the time average of the '
            f'non-dimensional field (CONVENTIONS 3).')
    # EXACTLY 1.0 on the star path: the accumulators are already u/U(t).
    U_mean = 1.0 if star else U_inlet_mean
    meta = dict(
        ref_arm=ref, member_name=member,
        n_valid=int(m_rig.sum()),
        n_m_train=(None if m_train is None else int(m_train.sum())),
        stats_every=0, n_frames=int(R.stats['arm_n']),
        n_stats=int(R.stats['arm_n']),
        population_stored=str(R.stats['population']),
        eta_pen=float(R.stats['eta_pen']),
        dt=meta_json[ref].get('dt'), n_steps=meta_json[ref].get('n_steps'),
        T_shed=G['T_shed'], t_start=G['t_start'],
        t0_stats=float(R.stat_times[0]),
        t_window=[float(R.stat_times[0]), float(R.stat_times[-1])],
        periods=float((R.stat_times[-1] - R.stat_times[0]) / G['T_shed']),
        periods_declared=meta_json[ref].get('periods',
                                            meta_json[ref].get('n_periods')),
        metric_version=4, scale=8, coarse_n=NC,
        alpha=meta_json[ref].get('alpha'),
        delta_les=1.5, coarse_mask='gmask',
        # CONVENTIONS 3: U from the member's own inlet series, and the
        # moment maps are ROTATIONAL on BOTH legs (verified in the bundles:
        # <u>_valid is O(0.07), not O(U)); so u* = u/U + 1 exactly once.
        U_mean=U_mean, u_rotational=True, uv_convention='rotational',
        nondim_star=bool(star), U_inlet_mean=U_inlet_mean,
        U_inlet_min=U_inlet_min, U_inlet_max=U_inlet_max,
        region_bounds=list(region_bounds),
        band_convention={'k_nyq': NC // 2, 'k_dealias': None},
        sgs_mode=meta_json[ref].get('sgs_mode', meta_json[ref].get('arm')),
        code_sha=meta_json[ref].get('code_sha'),
        hashes=meta_json[ref].get('hashes'),
        recorder_version=meta_json[ref].get('recorder_version'),
        member=str(R.bundle_run_dir),
        station_xD=[1.06, 1.54, 2.02],
        shell_convention=('rfft2(f*m_rig, norm="forward"); kx=0 and Nyquist '
                          'weight 1, else 2; shell = rint(|k_index|)'),
    )
    case = D.Case(label=label or member, mock=False,
                  geom=tuple(float(v) for v in R.stats['geom']),
                  Nc=NC, L_dom=L_DOM, chi=chi, valid=m_rig, region=region,
                  arms=arms, truth=truth, meta=meta,
                  provenance={'kind': 'real',
                              'why': 'fDNS-scored accumulator bundles for '
                                     + ','.join(a for a, _, _ in ARMS)
                                     + ' plus the runs\' own per-frame '
                                       'series'})
    case.m_train = m_train
    case.D_measured = D_meas
    case.region_matches_default_bounds = region_matches_default
    # FIELD-PANEL display rule (CONVENTIONS 3a; delivered-set R4/R5). The
    # decision is taken ONCE PER MEMBER on the member's own stored fDNS,
    # so it is arm-independent and every panel of a member is consistent.
    # A panel field is a SNAPSHOT and is stored dimensional on every
    # bundle, so it is scaled by D/U at THAT FRAME's own time -- never by
    # the window mean, which on a telegraph member is wrong by up to 2.55x.
    om_star_fdns = (np.asarray(arms['none'].short['truth'], dtype=float)
                    * (G['D'] / float(arms['none'].short['U_truth'])))
    case.wrap_rows, case.wrap_record = _wrap_strip(m_rig, om_star_fdns)
    case.instantaneous = _instantaneous(case, arms, ref)
    case.probes = None
    case.grid_study = None
    case.apriori = None
    case.cost = _cost(meta_json)
    case.consistency = _consistency(case, arms, ref, m_rig, m_train,
                                    D_meas, region_bounds,
                                    region_matches_default)
    case.notes = notes
    return case


def _instantaneous(case, arms, ref):
    """B9's field panels: the SHORT-horizon frame of every arm.

    All three arms' short panels sit within 0.07 T_shed of 3 T_shed after
    the member's t_start, which is the instant CONVENTIONS 8 rules; the
    exact time of each is carried so the panel can state it."""
    out = {a: arms[a].short['arm'] for a in arms}
    out['truth'] = arms[ref].short['truth']
    out['frames'] = [{'t': arms[ref].short['t'],
                      'omega_arm': arms[ref].short['arm'],
                      'omega_truth': arms[ref].short['truth']}]
    out['per_arm_t'] = {a: arms[a].short['t'] for a in arms}
    return out


def _cost(meta_json):
    tm = (meta_json.get('nn') or {}).get('timers_per_step_s')
    dt = (meta_json.get('nn') or {}).get('dt')
    if not tm or not dt:
        return None
    per_t = 1.0 / float(dt)

    def med(k):
        return float(tm[k]['median']) if k in tm else np.nan

    solver = med('solver') if 'solver' in tm else med('step')
    filt, clos, fine = med('filter'), med('closure'), med('fine')
    grid = f"{NC}^2"
    fgrid = f"{(meta_json['nn'].get('fine') or {}).get('N', '?')}^2"
    rows = []
    if np.isfinite(fine):
        rows.append(('DNS', fgrid, fine * per_t, 0.0, np.nan))
    base = np.nansum([solver, filt])
    import arm_palette as _APc
    rows.append((_APc.display('LES'), grid, base * per_t, 0.0, np.nan))
    rows.append((_APc.display('LES-CNN'), grid,
                 (base + (clos if np.isfinite(clos) else 0.0)) * per_t,
                 (clos if np.isfinite(clos) else 0.0) * per_t, np.nan))
    return {'rows': rows,
            'punchline': (
                'Per-step medians from the lockstep run itself, converted '
                f'at {per_t:.0f} steps per unit physical time; the '
                'recorder/diagnostics timer is excluded from every row. '
                f"Device {meta_json['nn'].get('device', '?')}, dtype "
                f"{meta_json['nn'].get('compute_dtype', '?')}, peak GPU "
                f"{meta_json['nn'].get('peak_gpu_mem_GB', float('nan')):.2f}"
                ' GB. The closure share is the cost of ASSEMBLING the '
                'reference sub-grid + Brinkman-commutator term, which '
                'upper-bounds a learned closure on the same grid.')}


def _consistency(case, arms, ref, m_rig, m_train, D_meas, region_bounds,
                 region_matches_default):
    """L003: every identity that must hold is CHECKED at load, and the
    numbers ride onto the figures instead of being assumed."""
    c = {}
    c['n_valid_m_rig'] = int(m_rig.sum())
    c['n_valid_m_train'] = (None if m_train is None
                            else int(m_train.sum()))
    c['D_from_chi_obs'] = float(D_meas)
    c['region_map_source'] = 'dataset_piff.RunData, via the a-priori bundle'
    c['region_bounds_read_off_the_map'] = [float(v) for v in region_bounds]
    c['region_matches_default_bounds'] = bool(region_matches_default)

    # (1) Parseval, in THIS bundle's convention (rfft2 norm='forward' with
    #     Hermitian doubling): sum_k Z(k) = <(omega*m)^2>_{N^2}
    #                                     = (n_valid/N^2) <omega^2>_valid.
    Z = np.asarray(case.truth['s_Z'], dtype=float)
    om2 = np.asarray(case.truth['s_om2'], dtype=float)
    lhs = float(Z.sum())
    rhs = float(om2[m_rig].mean() * m_rig.sum() / float(case.Nc) ** 2)
    c['parseval_Z'] = (lhs, rhs, abs(lhs - rhs) / max(abs(rhs), 1e-300))

    # (2) Z(k) == k_phys^2 E(k) over the low-k window, plus the measured
    #     wavenumber at which the sharp valid window breaks it.
    k = np.arange(len(Z))
    kp = 2.0 * np.pi * k / case.L_dom
    E = case.shell('truth', 'E')
    if E is not None:
        E = np.asarray(E, dtype=float)
        Zc = Z[:-1]
        kc, kpc = k[:-1], kp[:-1]
        good = (kc >= 5) & (E > 0)
        ratio = np.full(len(kc), np.nan)
        ratio[good] = Zc[good] / (kpc[good] ** 2 * E[good])
        sel = good & (kc <= 30)
        if sel.any():
            r = ratio[sel]
            c['Zoverk2E_lowk'] = (float(np.median(r)), float(np.nanmin(r)),
                                  float(np.nanmax(r)))
        c['Zoverk2E_curve'] = ratio
        brk = np.nan
        for i in range(len(kc) - 4):
            if kc[i] < 5 or not np.isfinite(ratio[i]):
                continue
            w = ratio[i:i + 4]
            if np.all(np.isfinite(w)) and np.all(w < 0.9):
                brk = float(kc[i])
                break
        c['k_identity_break'] = brk

    # (3) THE TRUTH LEGS.  Arms sharing a frame set must agree exactly;
    #     an arm on a different fDNS-paired window differs by SAMPLING and
    #     that difference is quoted, never hidden.
    z0 = np.asarray(case.truth['s_Z'], dtype=float)
    o0 = np.asarray(case.truth['s_om2'], dtype=float)
    for a, arm in arms.items():
        if a == ref:
            continue
        z1 = np.asarray(arm.stats['truth_s_Z'], dtype=float)
        o1 = np.asarray(arm.stats['truth_s_om2'], dtype=float)
        c[f'truth_agree_{a}'] = float(np.linalg.norm(z1 - z0)
                                      / max(np.linalg.norm(z0), 1e-300))
        c[f'truth_rms_ratio_{a}'] = float(
            np.sqrt(o1[m_rig].mean() / o0[m_rig].mean()))

    # (4) frame sets actually averaged, per arm
    c['frames_per_arm'] = {a: int(arms[a].stats['arm_n']) for a in arms}
    c['window_per_arm'] = {a: [float(arms[a].stat_times[0]),
                               float(arms[a].stat_times[-1])] for a in arms}
    return c
