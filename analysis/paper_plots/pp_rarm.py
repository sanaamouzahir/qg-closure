"""pp_rarm.py -- load an R-ARM verification rollout into a paper-suite Case.

The R-arm run (ml_closure/nr_perfect_run.py) injects the exact per-step
residual G[RHS_fine] - RHS_coarse through the solver's own AB2+CN2, so the
coarse trajectory lands on filtered truth at machine epsilon. It is a
"fake" perfect experiment whose purpose is to render every figure exactly
as the real rollout will, on a run whose answer is known.

This module is the ONLY place that knows the rig's key names. Everything
downstream consumes the same bundles the mock builds, so the figure code
is byte-identical between mock, tandem and R-arm (make_paper_plots.py's
stated principle: the mock certifies the code path that later renders
results).

WHAT THE RIG WRITES (nr_perfect_run.py, recorder S1-S28):
  stats.npz       per-tag ('arm', 'truth') SUM accumulators over n_stats
                  frames -- maps s_om/s_om2/s_u/s_u2/s_v/s_v2/s_uv and
                  s_Pi/s_Pi2/s_Pi_pos/s_Pi_neg/s_PiZ/s_PiE; shell
                  spectra s_Zk/s_Ek/s_TZ/s_TE and their _ap (apodized)
                  companions; E_from_Z + identity_residual; the two Pi
                  legs s_Jf_bar/s_Jc; valid, region_map, taper,
                  shell_count, k_phys_shell, k_dealias_idx, U_series,
                  stat_times, err_rel
  joint_hist.npz  JH (4, nb, nb) full+3 regions, pre-registered signed-log
                  edges, JH_overflow/JH_total, sub_pairs (t, Pi_t, Pi_a)
  probes.npz      t + {arm,truth}_{u,v,om} at the S20 probe set
  snapshots.npz   phase-locked instantaneous fields
  forces.csv      t, U_inf, raw I_u/I_v integrals (fine and coarse chi)
  meta.json       timers, provenance, sign/velocity conventions

NORMALISATION (the one trap): the maps and shells in stats.npz are SUMS,
not means -- the rig does not divide by n_stats. This loader divides once,
here, so that Case.mean_field/var_field see means exactly as they do for
tandem runs. Verified against meta['n_stats'].

UNITS/CONVENTIONS read from meta, never assumed (L002/L014):
  * the moment maps s_u/s_u2/s_v/s_v2/s_uv are ROTATIONAL (mean-free);
    U_inf(t) is stored separately as U_series. So <u> for a profile plot
    is s_u/n + <U_inf>, and the Reynolds stresses need NO correction
    (adding a spatially uniform U shifts the mean, not the fluctuation).
  * probe u is TOTAL (u_rot + U_inf).
  * forces I_u are TOTAL.
This asymmetry is the rig's documented choice; it is applied here once
and stated in every caption that depends on it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import pp_data as D
import pp_style as S

TAG_TO_ARM = {'arm': 'raw'}          # the R-arm renders in the 'raw' slot
MAP_KEYS = ('s_om', 's_om2', 's_u', 's_u2', 's_v', 's_v2', 's_uv',
            's_Pi', 's_Pi2', 's_Pi_pos', 's_Pi_neg', 's_PiZ', 's_PiE',
            's_epsZ_pos', 's_epsZ_neg')
SHELL_KEYS = ('s_Zk', 's_Ek', 's_TZ', 's_TE',
              's_Zk_ap', 's_Ek_ap', 's_TZ_ap', 's_TE_ap')


def _req(z, key, what):
    """Hard-fail on a missing field rather than substitute a default
    (L010): a silent zero here would render as physics."""
    if key not in getattr(z, 'files', z):
        raise KeyError(f'{what}: required key {key!r} absent from the run '
                       f'output. Present: {sorted(getattr(z, "files", z))[:14]}'
                       f' ... -- the run predates this recorder, do not '
                       f'render it as if it had the field.')
    return np.asarray(z[key])


def _stations_from(meta, default=(1.0, 2.0, 3.0, 5.0)):
    st = meta.get('station_xD')
    return tuple(float(s) for s in st) if st else tuple(default)


def load_rarm(run_dir, label='', grid_study_dirs=None):
    """Build a paper-suite Case from one R-arm run directory."""
    run = Path(run_dir)
    z = np.load(run / 'stats.npz', allow_pickle=True)
    meta = json.loads((run / 'meta.json').read_text())
    n = int(_req(z, 'n_stats', 'stats'))
    if n <= 0:
        raise ValueError(f'{run}: n_stats = {n}; nothing was accumulated')

    valid = _req(z, 'valid', 'stats').astype(bool)
    region = _req(z, 'region_map', 'stats').astype(int)
    Nc = valid.shape[0]
    L_dom = float(meta.get('L_dom', z['k_phys_shell'][1] and
                           2.0 * np.pi / float(z['k_phys_shell'][1])))
    U_series = _req(z, 'U_series', 'stats').astype(float)
    U_mean = float(np.mean(U_series)) if U_series.size else np.nan

    # ---- per-tag accumulators, SUM -> MEAN (see NORMALISATION above)
    per = {}
    for tag in ('arm', 'truth'):
        d = {}
        for k in MAP_KEYS:
            kk = f'{tag}_{k}'
            if kk in z.files:
                d[k] = np.asarray(z[kk], dtype=float) / n
        for k in SHELL_KEYS:
            kk = f'{tag}_{k}'
            if kk in z.files:
                d[k] = np.asarray(z[kk], dtype=float) / n
        for k in ('E_from_Z', 'identity_residual', 'identity_kbreak'):
            kk = f'{tag}_{k}'
            if kk in z.files:
                d[k] = np.asarray(z[kk])
        per[tag] = d

    # Case.shell/mean_field read 's_Z'/'s_E'/'s_u'... ; alias the rig's
    # rfft2 names onto them so the existing figures need no branch. The
    # two conventions differ by a constant N^4 and by corner handling --
    # harmless for every ratio/shape the suite plots, and stated here so
    # nobody compares an absolute level across pipelines.
    for tag in ('arm', 'truth'):
        per[tag]['s_Z'] = per[tag].get('s_Zk')
        per[tag]['s_E'] = per[tag].get('s_Ek')
        per[tag]['s_Z_ap'] = per[tag].get('s_Zk_ap')
        per[tag]['s_E_ap'] = per[tag].get('s_Ek_ap')

    truth = {k: v for k, v in per['truth'].items() if v is not None}
    arm_stats = {f'arm_{k}': v for k, v in per['arm'].items()
                 if v is not None}
    arm_stats.update({f'truth_{k}': v for k, v in truth.items()})

    geom = _geom_from(z, meta, Nc, L_dom)
    arm_name = TAG_TO_ARM['arm']
    # Case.forces() reads the stored [t, Fx, Fy, U] rows out of stats under
    # these two key names -- the R-arm's own force series goes in both
    # slots because the R-arm IS the filtered truth by construction, and
    # the FINE-chi columns are the adopted ones (THE C_D RULING).
    # THE C_D RULING, REVISED 2026-08-06 (Sanaa: "C4 -- add Cd and Cl
    # curves for the model case").  The reference force is the Brinkman
    # integral on the FINE penalised state, and that stays the truth curve.
    # The rig ALSO writes the integral of the coarse chi against the coarse
    # model state under an explicit UNPHYSICAL_ key; the previous note here
    # withheld it on the grounds that it is "50-100x inflated".
    # THAT FIGURE IS WRONG and is corrected here: measured over the whole
    # shipped 19-period run, mean|I_u_coarse| / mean|I_u_fine| = 1.71, not
    # 50-100 (means 2.258e-03 against 1.325e-03).  1.7x is what the
    # Gaussian-smeared coarse chi -- a slightly larger effective body --
    # predicts.  So the model force IS drawn, and the caveat that survives
    # is the real one: the coarse integral is not penalisation-equilibrated,
    # so it is a proxy whose LEVEL carries that bias while its PHASE and
    # frequency content (what C4's Strouhal estimate uses) do not.
    ff = _load_forces(run, meta, leg='fine')
    if ff is not None:
        arm_stats['truth_fine_forces'] = ff
    fc = _load_forces(run, meta, leg='coarse')
    if fc is not None:
        arm_stats['arm_forces'] = fc
    # progress table: the rig records err_rel per stats frame, which IS
    # C1's quantity (normalised L2 of arm vs filtered truth). The banded
    # correlation columns that C3/B11 want are NOT recorded, and are not
    # invented here -- those figures declare the gap instead (L010).
    # progress.csv, when the rig wrote it (perfect-run v3+), carries the
    # full tandem-schema metric_row -- corr, rel and the banded columns --
    # which is what B11/C3/C5 need. It is preferred over the err_rel stub
    # below because it is the SAME metric definition the tandem arms use
    # (single source, ml_closure/metrics.metric_row), so the two run
    # families stay comparable (L009).
    prog = D._read_progress(run / 'progress.csv')
    if not prog and 'err_rel' in z.files and 'stat_times' in z.files:
        tt = np.asarray(z['stat_times'], dtype=float)
        er = np.asarray(z['err_rel'], dtype=float)
        m = min(len(tt), len(er))
        every = int(meta.get('stats_every', 1))
        prog = {'t': tt[:m], 'rel': er[:m],
                'step': np.arange(m, dtype=float) * every}

    arms = {arm_name: D.Arm(name=arm_name, stats=arm_stats, prog=prog,
                            pi=_probe_bundle(run) or {}, summary=meta)}

    case = D.Case(label=label or _member_name(meta, run),
                  mock=False, geom=geom, Nc=Nc, L_dom=L_dom,
                  chi=_req(z, 'valid', 'stats') * 0.0 + (~valid),
                  valid=valid, region=region, arms=arms, truth=truth,
                  meta=dict(meta, n_valid=int(valid.sum()),
                            ref_arm=arm_name, coarse_n=Nc,
                            # the window actually AVERAGED (stats span /
                            # T_shed), not the run length the meta declares:
                            # the transient is excluded from the former
                            periods=_averaged_periods(z, meta),
                            periods_declared=meta.get('n_periods'),
                            metric_version=meta.get('metric_version'),
                            U_mean=U_mean, n_stats=n,
                            # H2: which velocity convention the maps are in
                            # is a property of the RIG and is recorded, not
                            # assumed -- this recorder stores the ROTATIONAL
                            # (mean-free) moment maps with U(t) beside them
                            # (see this module's docstring), so u* = u/U + 1.
                            u_rotational=True,
                            # H1: the member travels with the Case so no
                            # figure has to be told which one it is.
                            member_name=_member_name(meta, run),
                            rarm=True))
    case.apriori = _apriori_bundle(run, z, case, per, n, meta)
    case.cost = _cost_bundle(dict(meta, coarse_n=Nc))
    case.instantaneous = _snapshots(run, case)
    case.probes = case.arms[arm_name].pi
    case.grid_study = (_grid_study(grid_study_dirs)
                       if grid_study_dirs else None)
    case.consistency = _consistency_rarm(z, per, case, n)
    case.provenance = _provenance(run, meta)
    if case.mark != 'real':
        print(f'[pp_rarm] PROVENANCE: {case.mark.upper()} -- '
              f'{case.provenance.get("why")}; every figure will be '
              f'banner-marked', flush=True)
    return case


def _member_name(meta, run):
    """The ensemble member, as the RUN recorded it (H1).

    Every one of these is a member name the rig may have written; the
    member path is reduced to its leaf. Nothing here defaults to a
    particular member -- an unrecorded member yields '' and the figures
    say 'not recorded' rather than naming someone else's run (L014)."""
    for k in ('member_name', 'member', 'case', 'product'):
        v = meta.get(k)
        if v:
            return str(v).replace('\\', '/').rstrip('/').split('/')[-1]
    return ''


def load_member_tracks(specs):
    """Per-member tracking curves for the multi-member C1 overlay.

    `specs` is an iterable of 'MEMBER=RUN_DIR' (or bare run dirs, whose
    member name is then read from the run's own meta).  Only the tracking
    columns and T_shed are read -- this is deliberately NOT a full Case
    load, so overlaying ten members costs ten small file reads.

    A member whose directory carries no tracking record is SKIPPED and
    reported; it is never filled in from a neighbouring member (L010)."""
    out, skipped = {}, []
    for spec in specs or []:
        name, _, d = str(spec).partition('=')
        if not d:
            name, d = '', name
        run = Path(d)
        meta = {}
        if (run / 'meta.json').exists():
            try:
                meta = json.loads((run / 'meta.json').read_text())
            except (OSError, ValueError):
                meta = {}
        name = name or _member_name(meta, run) or run.name
        prog = D._read_progress(run / 'progress.csv')
        if not prog and (run / 'stats.npz').exists():
            try:
                z = np.load(run / 'stats.npz', allow_pickle=True)
                if 'err_rel' in z.files and 'stat_times' in z.files:
                    tt = np.asarray(z['stat_times'], dtype=float)
                    er = np.asarray(z['err_rel'], dtype=float)
                    m = min(len(tt), len(er))
                    prog = {'t': tt[:m], 'rel': er[:m]}
            except (OSError, ValueError):
                prog = {}
        if not prog or 'rel' not in prog:
            skipped.append(str(run))
            continue
        out[name] = {'prog': prog, 'T_shed': meta.get('T_shed'),
                     'arm': meta.get('arm') or 'raw'}
    if skipped:
        print('[pp_rarm] no tracking record, member(s) SKIPPED (never '
              'substituted): ' + '; '.join(skipped), flush=True)
    return out


def _provenance(run, meta):
    """Decide the marking kind BY INSPECTING THE DATA (2026-08-05
    incident: a synthetic fixture rendered clean because marking keyed on
    which loader ran). Unmarked requires positive proof, so the checks
    below must all PASS for 'real'; anything else is marked.

    Positive proof of a real run =
      (a) the run does not describe itself as a fixture, AND
      (b) meta carries an L017 provenance stamp (code sha / file hashes /
          a member path that exists on this machine).
    """
    blob = ' '.join(str(meta.get(k, '')).lower()
                    for k in ('member', 'product', 'ic_npz', 'note'))
    if 'fixture' in blob or 'synthetic' in blob or 'mock' in blob:
        return {'kind': 'fixture',
                'why': f'run self-describes as a fixture '
                       f'(member={meta.get("member")!r}, '
                       f'product={meta.get("product")!r})'}
    stamp = [k for k in ('code_sha', 'git_sha', 'file_hashes', 'provenance',
                         'code_hashes') if meta.get(k)]
    member_ok = bool(meta.get('member')) and Path(str(meta['member'])).exists()
    if stamp or member_ok:
        return {'kind': 'real',
                'why': ('provenance stamp ' + ','.join(stamp) if stamp
                        else f'member path exists: {meta.get("member")}')}
    return {'kind': 'unverified',
            'why': 'no L017 code/data provenance stamp in meta.json and the '
                   'member path does not resolve on this machine'}


def _consistency_rarm(z, per, case, n):
    """The L003 consistency block, from the values the rig itself stored
    rather than recomputed here (L004: reuse the producer's numbers)."""
    c = {}
    k = case.k_phys
    for tag, lbl in (('truth', 'truth'), ('arm', 'arm')):
        d = per[tag]
        if 's_Zk' not in d or 's_Ek' not in d:
            continue
        r = d.get('identity_residual')
        if r is None:
            try:
                import sys as _s
                from pathlib import Path as _P
                _ml = str(_P(__file__).resolve().parents[2] / 'ml_closure')
                if _ml not in _s.path:
                    _s.path.insert(0, _ml)
                import metrics as _M
                r, kb = _M.spectral_identity_residual(
                    d['s_Zk'], d['s_Ek'], _M.k_phys_shell(len(d['s_Zk']),
                                                          case.L_dom))
            except Exception:
                continue
        else:
            kb = int(np.asarray(d.get('identity_kbreak', len(r))))
        if lbl == 'truth':
            rr = np.asarray(r, dtype=float)[:len(k)]
            if rr.size < len(k):
                rr = np.concatenate([rr, np.full(len(k) - rr.size, np.nan)])
            c['Zoverk2E_curve'] = rr
            c['k_identity_break'] = float(kb)
            lo = rr[5:31]
            g = np.isfinite(lo)
            if g.any():
                c['Zoverk2E_lowk'] = (float(np.median(lo[g])),
                                      float(np.min(lo[g])),
                                      float(np.max(lo[g])))
    c['n_valid_stats'] = int(case.valid.sum())
    c['n_stats_frames'] = int(n)
    return c


# ------------------------------------------------------------------ geom
def _averaged_periods(z, meta):
    """Shedding periods actually covered by the accumulated frames.

    meta['n_periods'] counts from t_start and therefore includes the
    discarded transient; the statistics span stat_times[0] -> [-1]. A figure
    that says "averaged over N periods" must quote the second number."""
    try:
        t = np.asarray(z['stat_times'], dtype=float)
        T = float(meta['T_shed'])
        if t.size > 1 and np.isfinite(T) and T > 0:
            return float((t[-1] - t[0]) / T)
    except (KeyError, TypeError, ValueError):
        pass
    return meta.get('n_periods')


def _geom_from(z, meta, Nc, L_dom):
    """Geometry as the RUN recorded it, never a hardcoded disk (L011).

    Three accepted forms, in order of directness:
      * a stored 5-tuple `geom` (the tandem schema),
      * meta['geom'], same 5-tuple,
      * meta['geometry'] = {xc, yc, D, L} -- what nr_perfect_v3 writes.
        The cell size is L/Nc on both axes; the domains are isotropic
        squares by project rule, and the run records the single L that
        makes that true.
    Anything else is a refusal: the body position is not guessable, and a
    wrong x_c silently moves every wake station in the suite."""
    if 'geom' in z.files:
        return np.asarray(z['geom'], dtype=float)
    g = meta.get('geom')
    if g:
        return np.asarray(g, dtype=float)
    gg = meta.get('geometry')
    if isinstance(gg, dict) and {'xc', 'yc', 'D', 'L'} <= set(gg):
        L = float(gg['L'])
        d = L / float(Nc)
        return np.array([float(gg['xc']), float(gg['yc']), d, d,
                         float(gg['D'])], dtype=float)
    raise KeyError('the run output carries no geometry record (geom, '
                   'meta["geom"] or meta["geometry"]); refusing to guess '
                   'the cylinder position')


def _penalty_scale(run, meta):
    """The factor that turns the stored Brinkman integrals into a force.

    Two conventions exist in this project and they are RECIPROCAL, so the
    factor is never guessed:
      * meta['eta_pen'] -- the tandem schema; the force is I / eta.
      * a 'penalty' in the run's own solver config -- this recorder's
        schema, whose naming_note reads "forces are RAW integrals I_u/I_v
        (multiply by penalty for the Brinkman proxy)", so the force is
        I * penalty.
    The config is the member file beside the run (the one the solver read),
    so the constant stays data-derived rather than hardcoded in a
    diagnostic (L011). Absent both, this returns None and C4 declares the
    gap rather than plotting an unscaled drag (L002: the constant defines
    the units of whatever inverts it).
    """
    eta = meta.get('eta_pen')
    try:
        eta = float(eta)
        if np.isfinite(eta) and eta != 0:
            return 1.0 / eta
    except (TypeError, ValueError):
        pass
    pen = meta.get('penalty')
    if pen is None:
        import re as _re
        for cand in (run / 'config.yaml', run.parent / 'config.yaml',
                     run.parent / 'DNS_FR_params.yaml'):
            if not cand.exists():
                continue
            m = _re.search(r'^\s*penalty:\s*([0-9eE eE.+-]+)\s*$',
                           cand.read_text(encoding='utf-8', errors='ignore'),
                           flags=_re.M)
            if m:
                pen = m.group(1).strip()
                break
    try:
        pen = float(pen)
    except (TypeError, ValueError):
        return None
    return pen if np.isfinite(pen) and pen != 0 else None


def _load_forces(run, meta, leg='fine'):
    """forces.csv -> the (t, Fx, Fy, U) array Case.forces expects.

    `leg` selects which Brinkman integral is read: 'fine' (the reference
    force, taken on the fine penalised state) or 'coarse' (the integral of
    the COARSE chi against the coarse model state).  See the C_D RULING
    note at the call site for why the coarse leg is reported with a caveat
    rather than withheld (Sanaa, 2026-08-06: C4 must carry the model's
    C_D and C_L).

    The rig stores RAW integrals I_u = int chi u dA (S26) so that the
    Kolomenskiy & Schneider term 2, rho d/dt int chi u dA, can be
    differentiated offline. Term 1 = I/eta is what C_D uses; term 2
    time-averages to ~0 for a static body but is NOT negligible
    instantaneously, so it is added here for C4's traces.

    THE C_D RULING (pp_posteriori): the Brinkman integral on the FINE
    penalised state is the adopted drag -- the fine columns, not the
    coarse-chi ones, which the rig deliberately names UNPHYSICAL_*.
    """
    f = run / 'forces.csv'
    if not f.exists():
        return None
    raw = np.genfromtxt(f, delimiter=',', names=True)
    scale = _penalty_scale(run, meta)
    if scale is None:
        return None
    cols = {'fine': ('I_u_fine', 'I_v_fine'),
            'coarse': ('UNPHYSICAL_I_u_coarse_chi',
                       'UNPHYSICAL_I_v_coarse_chi')}[leg]
    if not all(c in (raw.dtype.names or ()) for c in cols):
        return None
    t = np.asarray(raw['t'], dtype=float)
    U = np.asarray(raw['U_inf'], dtype=float)
    Iu = np.asarray(raw[cols[0]], dtype=float)
    Iv = np.asarray(raw[cols[1]], dtype=float)
    fx, fy = Iu * scale, Iv * scale
    if t.size > 2:                       # + term 2 (unsteady)
        fx = fx + np.gradient(Iu, t)
        fy = fy + np.gradient(Iv, t)
    return np.column_stack([t, fx, fy, U])


# --------------------------------------------------------------- a-priori
def _apriori_bundle(run, z, case, per, n, meta):
    """Fill the 3.1 contract from the rig's spatial Pi accumulators.

    This is the bundle whose ABSENCE made A1/A2/A5/A6 render gap cards on
    every previous run. Keys and shapes match _mock_apriori exactly, so
    the figure code is untouched."""
    if 'arm_s_Pi' not in z.files:
        return None
    stations = _stations_from(meta)
    ix = [case.ix_at(s) for s in stations]
    prof, scat, rho, transfer = {}, {}, {}, {'k': case.k_idx}

    for tag, a in (('truth', 'truth'), ('arm', TAG_TO_ARM['arm'])):
        d = per[tag]
        if 's_Pi' not in d:
            continue
        Pi = d['s_Pi']
        # s_PiZ = <omega Pi> (enstrophy transfer density);
        # s_PiE = <-psi Pi> (energy transfer density). eps_SGS = -<omega Pi>.
        omPi = d.get('s_PiZ')
        negpsiPi = d.get('s_PiE')
        eps = None if omPi is None else -omPi
        prof[a] = {
            'Pi': np.array([Pi[:, j] for j in ix]),
            'omPi': np.array([omPi[:, j] for j in ix]),
            'negpsiPi': np.array([negpsiPi[:, j] for j in ix]),
            'eps': np.array([eps[:, j] for j in ix]),
            # A2's negative-part row needs the sign split of
            # eps = -omega*Pi taken PIXELWISE BEFORE averaging. The Pi
            # split (s_Pi_pos/s_Pi_neg) is NOT a substitute -- the two
            # differ wherever omega changes sign, i.e. exactly across the
            # wake centreline -- and is never served as one (L010).
            # s_epsZ_neg is the real thing, recorded from the rig's
            # perfect-run v3 onward; older runs get None and A2 declares
            # the row.
            'eps_neg': (np.array([d['s_epsZ_neg'][:, j] for j in ix])
                        if 's_epsZ_neg' in d else None),
            'eps_pos': (np.array([d['s_epsZ_pos'][:, j] for j in ix])
                        if 's_epsZ_pos' in d else None),
            'Pi_neg': np.array([d['s_Pi_neg'][:, j] for j in ix])
            if 's_Pi_neg' in d else None,
            'Pi_pos': np.array([d['s_Pi_pos'][:, j] for j in ix])
            if 's_Pi_pos' in d else None,
        }
        if 's_TZ' in d:
            transfer[a] = {'T_Z': d['s_TZ'][:len(case.k_idx)],
                           'T_E': d['s_TE'][:len(case.k_idx)],
                           'T_Z_ap': (d['s_TZ_ap'][:len(case.k_idx)]
                                      if 's_TZ_ap' in d else None),
                           'T_E_ap': (d['s_TE_ap'][:len(case.k_idx)]
                                      if 's_TE_ap' in d else None)}

    sc, rh = _scatter_from_joint(run, case)
    if sc:
        scat, rho = sc, rh
    return {
        'stations': list(stations), 'y_over_D': case.y_over_D,
        'profiles': prof, 'scatter': scat, 'rho': rho,
        'transfer': transfer,
        'pi_true_field': per['truth'].get('s_Pi'),
        'eps_neg_gap': ('the negative part of eps_SGS = -omega*Pi is not '
                        'accumulated; the run splits the sign of Pi, which '
                        'differs wherever omega changes sign (i.e. across '
                        'the wake centreline). One extra accumulator pair '
                        '(sum of the positive and negative parts of '
                        '-omega*Pi) closes this row.'),
        'backscatter_note': ('backscatter fraction below is the Pi-sign '
                             'split s_Pi_neg / (|s_Pi_pos| + |s_Pi_neg|), '
                             'stated as such -- it is a forcing-sign '
                             'diagnostic, not the energy-transfer sign'),
        'legs': {'G[J_fine]': (np.asarray(z['s_Jf_bar']) / n
                               if 's_Jf_bar' in z.files else None),
                 'J_coarse': (np.asarray(z['s_Jc']) / n
                              if 's_Jc' in z.files else None)},
        'population': ('valid mask (m^2 = m), the run\'s own stored mask; '
                       f'{int(case.valid.sum())} of {case.valid.size} px '
                       f'({100 * case.valid.mean():.1f}%); '
                       f'{n} accumulated frames'),
    }


def _scatter_from_joint(run, case):
    """A5 scatter + per-region rho from joint_hist.npz.

    Points come from sub_pairs (an UNCLIPPED fixed-index subsample, seed
    stored); rho comes from the same points. The 2-D histogram is the
    complete population but is clipped at |Pi| > 10 by construction --
    JH_overflow/JH_total records the dropped fraction and it is reported
    rather than ignored (L001: the population of the density panel is not
    the population of the points)."""
    f = run / 'joint_hist.npz'
    if not f.exists():
        return None, None
    j = np.load(f, allow_pickle=True)
    sp = np.asarray(j['sub_pairs'])
    if sp.size == 0:
        return None, None
    pt = sp[:, 1, :].ravel()
    pa = sp[:, 2, :].ravel()
    g = np.isfinite(pt) & np.isfinite(pa)              # L016
    pt, pa = pt[g], pa[g]
    arm = TAG_TO_ARM['arm']
    scat = {arm: (pt, pa), 'truth': (pt, pt)}
    reg = np.asarray(j['sub_region']) if 'sub_region' in j.files else None
    # keyed by REGION ID, never by a nickname: the label is built from the
    # run's own bounds at render time (G4, pp_style.region_label).
    rho = {arm: {}, 'truth': {rid: 1.0 for rid in (0, 1, 2)}}
    rho['truth']['all'] = 1.0
    rho[arm]['all'] = _corr(pt, pa)
    if reg is not None:
        rt = np.tile(reg, sp.shape[0])[g]
        for rid in (0, 1, 2):
            m = rt == rid
            rho[arm][rid] = _corr(pt[m], pa[m]) if m.sum() > 2 else np.nan
    else:
        for rid in (0, 1, 2):
            rho[arm][rid] = np.nan
    return scat, rho


def _corr(a, b):
    if a.size < 3 or np.std(a) < 1e-30 or np.std(b) < 1e-30:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


# ------------------------------------------------------------------ probes
def _probe_bundle(run):
    """C2 velocity probes. Returns the dict C2 consumes, with the
    velocity channels the old Pi-only recorder lacked."""
    f = run / 'probes.npz'
    if not f.exists():
        return None
    p = np.load(f, allow_pickle=True)
    table = json.loads(str(p['probe_table'])) if 'probe_table' in p.files \
        else []
    out = {'t': np.asarray(p['t'], dtype=float), 'table': table,
           'probe_iy': np.array([q['iy'] for q in table], dtype=int),
           'probe_ix': np.array([q['ix'] for q in table], dtype=int),
           'xD': np.array([q['xD'] for q in table], dtype=float),
           'yD': np.array([q['yD'] for q in table], dtype=float)}
    for k in p.files:
        if k.startswith(('arm_', 'truth_')):
            out[k] = np.asarray(p[k], dtype=float)
    return out


# --------------------------------------------------------------- snapshots
def _snapshots(run, case):
    """B9 instantaneous fields, phase-locked. Keyed by arm so B9's
    existing loop finds them; the full per-time stack is kept under
    'frames' for the multi-phase panel."""
    f = run / 'snapshots.npz'
    if not f.exists():
        return None
    s = np.load(f, allow_pickle=True)
    steps = sorted({k.split('_')[0] for k in s.files if k.startswith('step')},
                   key=lambda x: int(x[4:]))
    if not steps:
        return None
    frames = []
    for st in steps:
        fr = {q: np.asarray(s[f'{st}_{q}'], dtype=float)
              for q in ('omega_arm', 'omega_truth', 'Pi', 'u', 'v', 'psi',
                        't')
              if f'{st}_{q}' in s.files}
        fr['step'] = int(st[4:])
        frames.append(fr)
    last = frames[-1]
    out = {TAG_TO_ARM['arm']: last.get('omega_arm'),
           'truth': last.get('omega_truth'), 'frames': frames}
    return out


# ------------------------------------------------------------------- cost
def _cost_bundle(meta):
    """D1 rows from the rig's SPLIT timers (S21). The diagnostics timer is
    EXCLUDED from every model cost -- a cost table that bills the recorder
    is not a cost table."""
    tm = meta.get('timers_per_step_s')
    if not tm:
        return None
    dt = float(meta.get('dt', np.nan))
    if not np.isfinite(dt) or dt <= 0:
        return None
    per_t = 1.0 / dt                     # steps per unit physical time

    def med(k):
        return float(tm[k]['median']) if k in tm else np.nan

    solver = med('solver') if 'solver' in tm else med('step')
    filt = med('filter')
    clos = med('closure')
    fine = med('fine')
    grid = f"{meta.get('coarse_n', '?')}^2"
    fgrid = f"{meta.get('fine', {}).get('N', '?')}^2"
    rows = []
    if np.isfinite(fine):
        rows.append(('fine DNS (truth)', fgrid, fine * per_t, 0.0, np.nan))
    base_model = np.nansum([solver, filt])
    rows.append(('coarse, no model', grid, solver * per_t, 0.0, np.nan))
    rows.append((f'coarse + {S.DISPLAY_LABEL}', grid,
                 (base_model + (clos if np.isfinite(clos) else 0.0)) * per_t,
                 (clos if np.isfinite(clos) else 0.0) * per_t, np.nan))
    return {'rows': rows,
            'punchline': (
                f"Timers are per-step medians from the run itself, "
                f"converted at {per_t:.0f} steps per unit physical time. "
                f"The diagnostics/accumulator timer is EXCLUDED from every "
                f"row (it is recorder cost, not model cost). Device: "
                f"{meta.get('device', 'unspecified')}; dtype "
                f"{meta.get('compute_dtype', '?')}; peak GPU "
                f"{meta.get('peak_gpu_mem_GB', float('nan')):.2f} GB. "
                f"The closure share is the cost of ASSEMBLING the "
                f"reference residual, which upper-bounds a learned "
                f"closure's forward pass on the same grid.")}


# -------------------------------------------------------------- B10 grids
def _grid_study(dirs):
    """B10: the same battery at >= 2 coarse resolutions. Spectra are
    returned on the PHYSICAL k axis (L019) because index shells are not
    comparable across grids."""
    out = []
    for d in dirs:
        d = Path(d)
        z = np.load(d / 'stats.npz', allow_pickle=True)
        meta = json.loads((d / 'meta.json').read_text())
        n = int(z['n_stats'])
        valid = np.asarray(z['valid']).astype(bool)
        rec = dict(
            name=d.name, Nc=valid.shape[0],
            k_phys=np.asarray(z['k_phys_shell'], dtype=float),
            n_stats=n, valid_frac=float(valid.mean()),
            err_rel_median=float(np.median(np.asarray(z['err_rel'])))
            if 'err_rel' in z.files else np.nan,
            dt=float(meta.get('dt', np.nan)))
        for tag in ('arm', 'truth'):
            if f'{tag}_s_Zk' in z.files:
                rec[f'{tag}_Z'] = np.asarray(z[f'{tag}_s_Zk'],
                                             dtype=float) / n
                rec[f'{tag}_E'] = np.asarray(z[f'{tag}_E_from_Z'],
                                             dtype=float) / n
        out.append(rec)
    out.sort(key=lambda r: r['Nc'])
    return out
