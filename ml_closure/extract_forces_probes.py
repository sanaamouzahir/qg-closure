"""extract_forces_probes.py -- C2 / C4 quantities FROM THE STORED FIELDS.

Sanaa order 2026-08-07: the missing force and probe records are not a
limitation to declare; they are extracted from what is on disk.  Four legs,
ONE definition, and every comparison is against the TRUE STORED fDNS
product -- never a twin, never a rollout's own truth channel.

WHAT IS COMPUTED
----------------
Per frame of a stored field record:

    I_u(t) = SUM chi_obs_bar * u_total * dA        (chi-weighted body integral)
    I_v(t) = SUM chi_obs_bar * v       * dA

    F      = force_extraction.force_series(t, I_u, I_v, eta)
             = (rho/eta) * I  +  rho * dI/dt            [Kolomenskiy &
               Schneider 2009; term 2 is COMPUTED, never assumed small]
    C_D,C_L= force_extraction.coefficients(F, U_of_t, D)
             = 2 F / (rho U(t)^2 D)                     [2D: D, not D^2]

    probe u,v = the stored field sampled at the rig's own probe cells.

L009 -- ONE IMPLEMENTATION.  force_series / coefficients / body_integrals /
f3_sanity / spectrum_peak are IMPORTED from force_extraction.py, the
module that already rules this metric (ORDER F).  Nothing here re-derives a
force.  This file only READS stored fields and hands the integrals over.

L011 -- every physical parameter is read from the artifact that produced
the data: eta = penalty * dt from the member's config.yaml and the ARM's
own meta.json; chi_obs_bar / chi_sponge_bar from the stored product;
D and x_c from nr_common.valid_mask_from_chi (the rig's own formula, which
in turn asserts against refilter_specg.build_valid_mask); the probe cells
from the lockstep rig's own meta.json probe table.  No hardcoded constant.

POPULATION (CONVENTIONS 2, stated because it is NOT one of the two named
masks and cannot be).  The force is an integral OVER THE BODY.  m_rig and
m_train both EXCLUDE the body by construction, so neither is the population
of a force: the population is the full frame with the chi_obs_bar weight,
i.e. every cell where the penalization acts.  That is stated on every
output row.  Probes are single cells and each is asserted to lie INSIDE
m_rig (arm state vs truth state, CONVENTIONS 2 row 2).

THE BODY DEFINITION IS THE SAME ON ALL FOUR LEGS.  fDNS truth, SMAG, LES
and LES-CNN are all 256^2 fields integrated against the SAME stored
chi_obs_bar with the SAME eta, so the comparison is like-for-like.  This is
the coarse-chi Brinkman integral.  The lockstep rig marks its own coarse
column UNPHYSICAL_ (L010) because a FINE column exists beside it there and
is the better object; here no fine state exists for the mseas arms, and a
coarse-vs-fine mixture would be the real defect.  The absolute level of the
coarse-chi definition is therefore CALIBRATED, not assumed, against the
fine solver's own solve-time record (scalars.npz) -- see check V1.

TEMPORAL RESOLUTION IS A GATE, NOT A FOOTNOTE.  C_L oscillates at f_s and
C_D at 2 f_s.  A record stored every dt_rec resolves C_D only if
T_shed / dt_rec >= MIN_SAMPLES_PER_SHED.  Legs that fail are written out
with resolved_CD/resolved_CL False and NO spectral scalar is computed for
them; the time-mean is still reported (aliasing of a zero-mean oscillation
does not bias a long-window mean) and labelled as such.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# L009: the force metric has ONE implementation and this is it.
from force_extraction import (body_integrals, force_series, coefficients,
                              spectrum_peak, f3_sanity)          # noqa: E402
from nr_common import valid_mask_from_chi, load_inlet_table      # noqa: E402

# a C_D period is T_shed/2; 4 samples across it is the floor below which
# the series is aliased rather than merely coarse.
MIN_SAMPLES_PER_SHED = 8.0          # -> >= 4 per C_D period


def _num(z, k):
    """L022: npz values may be metadata strings; never cast blindly."""
    a = z[k]
    if a.dtype.kind in ('U', 'S', 'O'):
        return None
    return np.asarray(a, np.float64)


def eta_of(config_yaml, dt):
    """eta = penalty * dt.  penalty from the member's config (the solver's
    own parameter), dt from the RECORD's own meta -- L011, no default."""
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(config_yaml)
    pen = float(cfg.qg.pde.penalty)
    return pen * float(dt), {'penalty': pen, 'dt': float(dt)}


def probe_table(meta_json):
    """The rig's OWN probe cells, read from the lockstep arm's meta.json
    (L011: parameters come from the artifact, never re-derived)."""
    m = json.loads(Path(meta_json).read_text())
    pr = m['probes']
    if isinstance(pr, str):
        pr = json.loads(pr)
    return [dict(xD=float(p['xD']), yD=float(p['yD']),
                 iy=int(p['iy']), ix=int(p['ix'])) for p in pr]


def leg_from_frames(times, u_tot, v, chi, dA, probes):
    """One leg: body integrals + probe samples over a stack of frames.

    u_tot must ALREADY be the total streamwise velocity (rotational + U):
    the caller owns that conversion because the two records differ
    (product ubar is TOTAL, fields.npz u is ROTATIONAL + U_inf column)."""
    Iu, Iv = [], []
    for i in range(len(times)):
        a, b = body_integrals(u_tot[i], v[i], chi, dA)
        Iu.append(a)
        Iv.append(b)
    pu = np.array([[u_tot[i][p['iy'], p['ix']] for p in probes]
                   for i in range(len(times))], np.float64)
    pv = np.array([[v[i][p['iy'], p['ix']] for p in probes]
                   for i in range(len(times))], np.float64)
    return np.array(Iu), np.array(Iv), pu, pv


def resolution(times, T_shed):
    dtr = float(np.median(np.diff(times))) if len(times) > 2 else np.inf
    sps = T_shed / dtr if dtr > 0 else 0.0
    return dict(dt_record=dtr, samples_per_T_shed=float(sps),
                resolved_CL=bool(sps >= MIN_SAMPLES_PER_SHED / 2.0),
                resolved_CD=bool(sps >= MIN_SAMPLES_PER_SHED),
                min_samples_per_T_shed=MIN_SAMPLES_PER_SHED)


# --------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True)
    ap.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    ap.add_argument('--probe-meta', required=True,
                    help="lockstep arm meta.json -- the probe table's source")
    ap.add_argument('--arm', action='append', default=[],
                    help='TOKEN=<run dir> (repeatable), e.g. SMAG=/.../NR_...')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ref-D', type=float, default=None,
                    help='coefficient reference-length override (square '
                         'prism: the manifest side). Default keeps the '
                         'chi-derived equivalent D byte-identically.')
    ap.add_argument('--ref-D-source', default='',
                    help='provenance of --ref-D, recorded in the json')
    ap.add_argument('--t-shed', type=float, default=None,
                    help='the ruled T_shed of this member. DEFAULT is '
                         'D/(0.21 U(t_0)), which is only the ruled value on '
                         'a CONSTANT-inflow member: on a modulated one the '
                         'campaign defines T_shed as the MEAN of '
                         'D/(0.21 U(t)) over [t_start, record end] '
                         '(nr_common.mean_shed_period), e.g. 2.8154355 on '
                         'FPC-telS-A against 2.9724019 from U(0) = 2. Pass '
                         'it so this output shares a time base with every '
                         'other figure of the member (L009).')
    args = ap.parse_args()

    member = Path(args.member)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {'member': member.name, 'product': args.product,
           'population': ('FORCES: full frame, chi_obs_bar weight (the body '
                          'is OUTSIDE m_rig and m_train by construction, so '
                          'neither is the population of a body integral). '
                          'PROBES: single cells, each asserted inside m_rig.'),
           'definition': ('I = SUM chi_obs_bar * u_total * dA; '
                          'F = I/eta + dI/dt; C = 2F/(rho U(t)^2 D); '
                          'rho = 1; eta = penalty*dt; D from chi_obs_bar'),
           'code': 'force_extraction.force_series/coefficients (imported)'}

    # ---- geometry + masks from the STORED PRODUCT (the rig's own formula)
    z = np.load(member / args.product)
    chi = np.squeeze(np.asarray(z['chi_obs_bar'], np.float64))
    chi_sp = np.squeeze(np.asarray(z['chi_sponge_bar'], np.float64))
    t_prod = np.asarray(z['times'], np.float64)
    from omegaconf import OmegaConf
    cfg0 = OmegaConf.load(member / 'config.yaml')
    L = float(cfg0.qg.grid.Lx)
    N = chi.shape[-1]
    valid, xc, D_chi = valid_mask_from_chi(chi, chi_sp, L)
    # coefficient reference length: chi circle-equivalent by default; a
    # non-circular body passes its manifest-certified frontal length
    # (square prism: mask.side) -- SAME override on every extractor (L009).
    D = float(args.ref_D) if args.ref_D else D_chi
    dA = (L / N) ** 2
    t_tab, U_tab = load_inlet_table(member)
    U_of = lambda tt: float(np.interp(float(tt), t_tab, U_tab))   # noqa: E731
    T_shed = (float(args.t_shed) if args.t_shed else
              D / (0.21 * U_of(t_tab[0] if t_tab.size else 0.0)))
    rec['ref_D_override'] = (None if not args.ref_D else float(args.ref_D))
    rec['ref_D_source'] = args.ref_D_source or None
    rec['geometry'] = dict(D=D, D_chi_equivalent=D_chi,
                           xc=xc, L=L, N=N, dA=dA, T_shed=T_shed,
                           chi_body_px=int((chi > 0.5).sum()),
                           chi_support_px=int((chi > 0.01).sum()),
                           chi_integral=float(chi.sum() * dA),
                           m_rig_px=int(valid.sum()))
    print(f"[geom] D={D:.6f} xc={xc:.4f} T_shed={T_shed:.5f} "
          f"m_rig={int(valid.sum())} px", flush=True)

    probes = probe_table(args.probe_meta)
    inside = [bool(valid[p['iy'], p['ix']]) for p in probes]
    assert all(inside), (f'probe cell(s) outside m_rig: '
                         f'{[p for p, i in zip(probes, inside) if not i]}')
    rec['probes'] = probes
    rec['probes_all_inside_m_rig'] = True

    data = {'probe_xD': np.array([p['xD'] for p in probes]),
            'probe_yD': np.array([p['yD'] for p in probes]),
            'probe_iy': np.array([p['iy'] for p in probes]),
            'probe_ix': np.array([p['ix'] for p in probes])}

    # ---- LEG 1: the stored fDNS product = THE TRUTH LEG -----------------
    # velocity convention: the shipped ubar is TOTAL (domain mean == U);
    # measured here rather than assumed.
    # the product stores (1, T, N, N) -- the LEADING axis is the singleton
    # (nr_common reads omega_bar[0]); squeeze it exactly as the rig does.
    ub = np.asarray(z['ubar'], np.float64)
    vb = np.asarray(z['vbar'], np.float64)
    if ub.ndim == 4:
        assert ub.shape[0] == 1, f'unexpected ubar shape {ub.shape}'
        ub, vb = ub[0], vb[0]
    assert ub.shape[0] == t_prod.size, (
        f'ubar has {ub.shape[0]} frames against {t_prod.size} times')
    dom_u = float(ub[len(ub) // 2].mean())
    U_mid = U_of(t_prod[len(t_prod) // 2])
    rec['product_velocity_total'] = bool(abs(dom_u - U_mid) < 0.05 * U_mid)
    rec['product_domain_mean_u'] = dom_u
    print(f"[fDNS] domain-mean ubar = {dom_u:.6f} vs U = {U_mid:.4f} "
          f"-> TOTAL={rec['product_velocity_total']}", flush=True)
    assert rec['product_velocity_total'], \
        'product ubar is not TOTAL; the +U conversion would be wrong'

    # eta for the truth leg: the SAME coarse eta every arm uses, so all
    # four legs share one contract (see module docstring).
    arms = [a.split('=', 1) for a in args.arm]
    dt_arm = None
    for _tok, d in arms:
        mj = Path(d) / 'meta.json'
        if mj.exists():
            dt_arm = float(json.loads(mj.read_text())['dt'])
            break
    assert dt_arm is not None, 'no arm meta.json -> no dt -> no eta (L011)'
    eta, eta_prov = eta_of(member / 'config.yaml', dt_arm)
    eta_prov['dt_source'] = 'arm meta.json (all legs share one eta)'
    rec['eta'] = eta
    rec['eta_provenance'] = eta_prov
    print(f"[eta] {eta:.6e}  {eta_prov}", flush=True)

    Iu, Iv, pu, pv = leg_from_frames(t_prod, ub, vb, chi, dA, probes)
    F = force_series(t_prod, Iu, Iv, eta)
    C = coefficients(F, U_of, D)
    res = resolution(t_prod, T_shed)
    for k, v in dict(t=t_prod, Iu=Iu, Iv=Iv, Fx=F['Fx'], Fy=F['Fy'],
                     t2x=F['term2_x'], t2y=F['term2_y'],
                     Cd=C['Cd'], Cl=C['Cl'], U=C['U'],
                     pu=pu, pv=pv).items():
        data[f'fDNS_{k}'] = v
    rec['fDNS'] = dict(resolution=res, n_frames=int(t_prod.size),
                       t0=float(t_prod[0]), t1=float(t_prod[-1]),
                       term2_over_term1=float(
                           np.median(np.hypot(F['term2_x'], F['term2_y']))
                           / max(np.median(np.hypot(F['term1_x'],
                                                    F['term1_y'])), 1e-300)))
    print(f"[fDNS] {t_prod.size} frames, {res['samples_per_T_shed']:.2f} "
          f"samples/T_shed, term2/term1 = "
          f"{rec['fDNS']['term2_over_term1']:.3e}", flush=True)

    # ---- LEGS 2..N: the rollout arms ------------------------------------
    for tok, d in arms:
        d = Path(d)
        fz = np.load(d / 'fields.npz')
        ta = np.asarray(fz['t'], np.float64)
        Ua = np.asarray(fz['U_inf'], np.float64)
        # fields.npz u,v are ROTATIONAL (fieldrec docstring); total u = u+U
        ua = np.asarray(fz['u'], np.float64) + Ua[:, None, None]
        va = np.asarray(fz['v'], np.float64)
        chi_a = np.squeeze(np.asarray(fz['chi_obs'], np.float64))
        # L008: the arm's own stored chi against the product's -- two
        # independent producers, so this can actually fail.
        dchi = float(np.abs(chi_a - chi).max())
        assert dchi < 1e-6, f'{tok}: arm chi_obs != product chi_obs_bar ({dchi:.3e})'
        Iu, Iv, pu, pv = leg_from_frames(ta, ua, va, chi, dA, probes)
        F = force_series(ta, Iu, Iv, eta)
        C = coefficients(F, U_of, D)
        res = resolution(ta, T_shed)
        for k, v in dict(t=ta, Iu=Iu, Iv=Iv, Fx=F['Fx'], Fy=F['Fy'],
                         Cd=C['Cd'], Cl=C['Cl'], U=C['U'],
                         pu=pu, pv=pv).items():
            data[f'{tok}_{k}'] = v
        rec[tok] = dict(run_dir=str(d), resolution=res,
                        n_frames=int(ta.size), t0=float(ta[0]),
                        t1=float(ta[-1]), chi_max_abs_diff=dchi)
        print(f"[{tok}] {ta.size} frames, {res['samples_per_T_shed']:.2f} "
              f"samples/T_shed, resolved C_D={res['resolved_CD']}", flush=True)

    # ---- CHECK V1: against the fine solver's OWN solve-time record ------
    # scalars.npz is written by the DNS run itself, at dt*scalar_rate, with
    # the FINE chi and the fine eta.  It is a genuinely independent producer
    # (L008) and it carries an EXTERNAL scale (a drag coefficient is O(1)),
    # which is the only kind of check that can catch a normalisation error
    # (L003, the divisor lesson).
    sp = member / 'scalars.npz'
    if sp.exists():
        zs = np.load(sp, allow_pickle=True)
        meta_s = json.loads(str(zs['meta']))
        ts = _num(zs, 't')
        cd_dns = _num(zs, 'Cd_inst').ravel()
        cl_dns = _num(zs, 'Cl_inst').ravel()
        data['DNS_t'] = ts
        # NOT `DNS_Cd`/`DNS_Cl` (renamed 2026-08-10).  `Cd_inst`/`Cl_inst`
        # are normalised by the solver's `qg.diag.length`, which is NOT this
        # body's D on two of the six members -- 1.0 against 2.6471 on the
        # cape and 1.2566 against 3.9197 on the submarine, i.e. the stored
        # coefficient is 2.65x and 3.12x too large there.  It shipped under
        # an authoritative name that every consumer here deliberately
        # avoided, which is a trap for the next reader rather than a
        # safeguard (L010/L002: the fitted constant defines the units of
        # whatever inverts it).  The name now states its own normaliser, and
        # the length it used travels with it.
        data['SOLVERLENGTH_Cd'] = cd_dns
        data['SOLVERLENGTH_Cl'] = cl_dns
        data['SOLVERLENGTH_length'] = np.asarray(
            [float(meta_s.get('length', np.nan))], np.float64)
        data['SOLVERLENGTH_D_ruled'] = np.asarray([float(D)], np.float64)
        # the DIMENSIONAL force is correct and keeps its name
        data['DNS_Fx'] = _num(zs, 'Fx').ravel()
        data['DNS_Fy'] = _num(zs, 'Fy').ravel()
        if 'probe_u' in zs.files:
            data['DNS_probe_u'] = _num(zs, 'probe_u').squeeze()
            data['DNS_probe_v'] = _num(zs, 'probe_v').squeeze()
            data['DNS_probe_xy'] = np.asarray(
                meta_s.get('probes_xy_requested', []), np.float64)
        # window: developed flow, common to both records
        t0 = max(float(t_prod[0]), 45.0)
        t1 = min(float(t_prod[-1]), float(ts[-1]))
        mS = (ts >= t0) & (ts <= t1)
        mP = (data['fDNS_t'] >= t0) & (data['fDNS_t'] <= t1)
        v1 = dict(
            dns_eta=meta_s.get('eta'), dns_length=meta_s.get('length'),
            dns_force_formula=meta_s.get('force'),
            window=[t0, t1],
            dns_Cd_mean=float(cd_dns[mS].mean()),
            dns_Cl_rms=float(np.sqrt(((cl_dns[mS]
                                       - cl_dns[mS].mean()) ** 2).mean())),
            fdns_Cd_mean=float(data['fDNS_Cd'][mP].mean()),
            fdns_Cl_rms=float(np.sqrt(((data['fDNS_Cl'][mP]
                                        - data['fDNS_Cl'][mP].mean())
                                       ** 2).mean())),
            dns_samples_per_T_shed=float(
                T_shed / np.median(np.diff(ts))))
        # NO fDNS-OVER-DNS RATIO IS FORMED OR RECORDED (Sanaa, 2026-08-10):
        # "never look at ratios with fDNS; look at ratios with DNS or with
        # true coarse". The filtered truth's coarse-chi body integral is not
        # a drag -- filtering does not commute with the product across a
        # penalised body -- so a ratio against it measures the filter, not
        # the closure, and the two ratios that used to live here
        # (Cd_ratio_fdns_over_dns, Cl_rms_ratio) are REMOVED rather than
        # left recorded for someone to quote.
        v1['ratios_against_fdns'] = (
            'DELIBERATELY ABSENT -- Sanaa ruling 2026-08-10. Each arm uses '
            'its own Brinkman; reference legs are DNS (fine grid, fine chi, '
            'fine eta) and the coarse Hou-Li arm. See '
            'ml_closure/nr_force_extract.py, which is where C_D/C_L now '
            'come from.')
        v1['D_convention_factor'] = (float(meta_s.get('length', np.nan)) / D)
        # F3 on the DNS record: 400 samples/time-unit, the definitive test
        fL, _, _ = spectrum_peak(cl_dns[mS], ts[mS])
        fD, _, _ = spectrum_peak(cd_dns[mS], ts[mS])
        v1['dns_f_ratio_Cd_over_Cl'] = float(fD / fL) if fL > 0 else np.nan
        v1['dns_shed_period_over_T_shed_formula'] = (
            float((1.0 / fL) / T_shed) if fL > 0 else np.nan)
        rec['V1_vs_DNS_solvetime_record'] = v1
        print(f"[V1] DNS Cd mean {v1['dns_Cd_mean']:.4f}; fDNS coarse-chi "
              f"body integral {v1['fdns_Cd_mean']:.4f} (a DIFFERENT object, "
              f"not a drag -- no ratio between the two is formed); "
              f"f_Cd/f_Cl = {v1['dns_f_ratio_Cd_over_Cl']:.3f}", flush=True)
    else:
        rec['V1_vs_DNS_solvetime_record'] = (
            'NOT AVAILABLE: this member has no scalars.npz (the fine run '
            'wrote none). No substitute is used.')
        print('[V1] no scalars.npz for this member', flush=True)

    # ---- CHECK V2: physics sanity on the truth leg ----------------------
    # f(C_L) = f_s and f(C_D) = 2 f_s.  Computed ONLY where the record
    # resolves them; the number is used internally and never printed on a
    # canvas (Strouhal is banned).
    if rec['fDNS']['resolution']['resolved_CD']:
        m = data['fDNS_t'] >= max(float(t_prod[0]), 45.0)
        ver = f3_sanity({'Cd': data['fDNS_Cd'][m], 'Cl': data['fDNS_Cl'][m],
                         't': data['fDNS_t'][m]})
        rec['V2_shedding_ratio_fDNS'] = ver
        print(f"[V2] fDNS f_Cd/f_Cl = {ver['ratio']:.3f} "
              f"-> {'PASS' if ver['pass_2to1'] else 'FAIL'}", flush=True)
    else:
        rec['V2_shedding_ratio_fDNS'] = 'record does not resolve 2 f_s'

    # ---- CHECK V3: lockstep forces.csv, if it was staged next to us -----
    # its I_u_fine is the FINE TWIN's integral (different grid, different
    # chi), so this is a CROSS-DEFINITION check with a known offset, not an
    # equality test; the number is reported, never asserted.
    fc = Path(args.probe_meta).with_name('forces.csv')
    if fc.exists():
        rows = list(csv.DictReader(open(fc)))
        cols = rows[0].keys() if rows else []
        tl = np.array([float(r['t']) for r in rows])
        key_a = next((k for k in cols if 'coarse_chi' in k and '_u' in k), None)
        key_f = next((k for k in cols if k == 'I_u_fine'), None)
        v3 = {'lockstep_forces_csv': str(fc), 'n_rows': len(rows),
              'columns': list(cols)}
        if key_a:
            Ia = np.array([float(r[key_a]) for r in rows])
            # L010/L027: this column is the PENALISATION integral on the
            # UNPENALISED sgs_brink state -- a force that arm never feels
            # (83x). It is retained as evidence only, and it must carry the
            # UNPHYSICAL_ marker its producer gave it: storing it under a
            # clean arm token would put the known-wrong number one .npz
            # read away from a force axis.  The arm's REAL force is the
            # total applied body force in nr_force_extract.py.
            data['UNPHYSICAL_LES-CNN_t'] = tl
            data['UNPHYSICAL_LES-CNN_Iu'] = Ia
            data['UNPHYSICAL_LES-CNN_Iv'] = np.array(
                [float(r[key_a.replace('_u', '_v')]) for r in rows])
            data['UNPHYSICAL_LES-CNN_U'] = np.array(
                [float(r['U_inf']) for r in rows])
            v3['arm_coarse_chi_column'] = key_a
            v3['arm_coarse_chi_column_stored_as'] = (
                'UNPHYSICAL_LES-CNN_* -- penalisation integral on the '
                'unpenalised sgs_brink state; evidence only, never a force '
                '(L010/L027)')
            v3['resolution'] = resolution(tl, T_shed)
        if key_f:
            If = np.array([float(r[key_f]) for r in rows])
            data['TWIN_t'] = tl
            data['TWIN_Iu_fine'] = If
            # compare the two body-integral definitions on the overlap
            Ip = np.interp(tl, data['fDNS_t'], data['fDNS_Iu'])
            e = tl <= tl[0] + 3.0 * T_shed        # twin ~ truth early only
            v3['Iu_fine_over_Iu_coarse_chi_first3Tshed'] = float(
                np.median(If[e] / np.where(np.abs(Ip[e]) > 1e-300,
                                           Ip[e], np.nan)))
            v3['note'] = ('twin decorrelates from the stored product with '
                          'time (corr 0.9994 at 3 T_shed, 0.089 at 8), so '
                          'the ratio is quoted on the first 3 T_shed only')
        rec['V3_vs_lockstep_forces_csv'] = v3
        print(f"[V3] {v3}", flush=True)

    # L016: no NaN ships looking normal.
    bad = [k for k, v in data.items()
           if np.asarray(v).dtype.kind == 'f'
           and not np.isfinite(np.asarray(v)).all()]
    rec['nonfinite_arrays'] = bad
    if bad:
        print(f"[WARN] non-finite entries in {bad}", flush=True)

    np.savez_compressed(out / f'forces_probes_{member.name}.npz', **data)
    (out / f'forces_probes_{member.name}.json').write_text(
        json.dumps(rec, indent=1, default=float))
    print(f"[done] wrote {out}/forces_probes_{member.name}.npz + .json",
          flush=True)


if __name__ == '__main__':
    main()
