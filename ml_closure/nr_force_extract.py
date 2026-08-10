"""nr_force_extract.py -- C_D(t), C_L(t) per arm, EACH ON ITS OWN BRINKMAN.

Sanaa's ruling, 2026-08-10, is the whole design of this file:

    "never look at ratios with fDNS; look at ratios with DNS or with true
     coarse (coarse with Hou-Li). Coarse gets its own Brinkman, DNS gets
     its own Brinkman, LES-CNN gets the coarse Brinkman."

So every leg here is a genuine drag coefficient FOR ITS OWN DISCRETISATION:

    leg       field                     chi                eta
    DNS       fine 2048^2 DNS.npy       fine chi           fine penalty*dt
    LES       coarse arm, no closure    coarse chi_obs_bar coarse penalty*dt
    SMAG      coarse arm, Smagorinsky   coarse chi_obs_bar coarse penalty*dt
    LES-CNN   coarse arm, NN closure    coarse chi_obs_bar coarse penalty*dt

and the ONE quantity that is NOT built, is not written and must not be
reintroduced is the body integral of the FILTERED TRUTH against the coarse
chi.  Filtering across a penalised body does not commute with the product,
and Sanaa has already ruled that comparison out (it is why the body is
zeroed on every field panel).  No ratio against it is formed or recorded.

NORMALISATION -- IDENTICAL ON EVERY LEG (this was audited, 2026-08-10, and
found already correct; the audit is recorded because the question was asked):

    F     = I/eta + dI/dt         (Kolomenskiy & Schneider; term 2 COMPUTED)
    C_D   = 2 F_x / (rho U(t)^2 D),  C_L = 2 F_y / (rho U(t)^2 D),  rho = 1
    U(t)  = INSTANTANEOUS inflow, on EVERY leg, from the member's own inlet
            table.  Measured, not assumed: each arm's stored U_inf matches
            that table to 0.0e0 on every member checked.
    D     = the CONVENTIONS 3 half-height diameter from the coarse chi_obs,
            THE SAME scalar on every leg.
    eta   = read from the producing record itself -- the accumulator writes
            its own effective penalty*dt into forces.csv, because
            nr_common.CoarseRollout may rescale penalty by dt_divisor and a
            reader who rebuilds penalty*dt from the member config would then
            get it wrong (L002/L011).

WHAT IS NOT USED, AND IS RENAMED WHERE IT IS STORED.  `scalars.npz` carries
`Cd_inst`/`Cl_inst` normalised by `qg.diag.length`, which is NOT the body D
on two of the six members (1.0 vs 2.6471 on the cape, 1.2566 vs 3.9197 on
the submarine) -- 2.65x and 3.12x too large.  Only the DIMENSIONAL Fx/Fy of
that record are ever read.  Anything this module writes that came from that
column is named `SOLVERLENGTH_Cd`, never `DNS_Cd`, so the next reader cannot
pick it up under an authoritative name.

THE RESTART-IC SAMPLE.  Row 0 of an arm's forces.csv is the state the arm
was RESTARTED FROM, before its own Brinkman penalisation has acted: its body
integral runs 72-123x the record median and it is bit-identical between the
no-model and Smagorinsky arms, which is only possible because neither
closure has touched it yet.  It is EXCLUDED HERE, BEFORE the dI/dt finite
difference -- excluding it afterwards (as the first version of the C4 panel
did) leaves the SECOND sample poisoned through the centred difference, which
on the submarine is a 10% error in F_x and on the record mean was a 12.9x
one.  The exclusion is measured, never unconditional, and both the test and
its outcome are written into the output record.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from force_extraction import force_series, coefficients        # noqa: E402
from nr_common import valid_mask_from_chi, load_inlet_table     # noqa: E402
from nr_force_acc import read_forces_csv                        # noqa: E402

IC_EXCESS_GATE = 10.0        # row 0 is dropped only if MEASURED anomalous


def leg_from_accumulator(path, D, U_of):
    """One coarse arm leg from its dense forces.csv."""
    meta, c = read_forces_csv(path)
    eta = float(meta['eta'])
    t, Iu, Iv = c['t'], c['I_u'], c['I_v']
    med = float(np.median(np.abs(Iu[1:])))
    excess = float(abs(Iu[0]) / med) if med > 0 else float('inf')
    drop = bool(excess > IC_EXCESS_GATE)
    k = 1 if drop else 0
    F = force_series(t[k:], Iu[k:], Iv[k:], eta)
    C = coefficients(F, U_of, D)
    rec = dict(source=str(path), eta=eta, n_samples=int(t.size - k),
               dt_record=float(np.median(np.diff(t[k:]))),
               t0=float(t[k]), t1=float(t[-1]),
               restart_ic_excess_over_median=excess,
               restart_ic_dropped=drop, restart_ic_gate=IC_EXCESS_GATE,
               restart_ic_dropped_before_dIdt=True,
               term2_over_term1=float(
                   np.median(np.hypot(F['term2_x'], F['term2_y']))
                   / max(np.median(np.hypot(F['term1_x'],
                                            F['term1_y'])), 1e-300)),
               accumulator_meta=meta)
    return dict(t=F['t'], Cd=C['Cd'], Cl=C['Cl'], U=C['U'],
                Fx=F['Fx'], Fy=F['Fy'], Iu=Iu[k:], Iv=Iv[k:]), rec


def leg_from_lockstep(path, eta, D, U_of):
    """LES-CNN leg: the lockstep rig's own COARSE-chi body integral.

    Its `I_u_fine` twin column is NOT read: that is the rig's re-integrated
    fine twin, which separates from the recorded trajectory on the Lyapunov
    clock and is not this member's DNS.
    """
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None, {'why': 'empty lockstep forces.csv'}
    cols = rows[0].keys()
    ku = next((k for k in cols if 'coarse_chi' in k and k.endswith('_u')), None)
    if ku is None:
        return None, {'why': 'no coarse_chi column', 'columns': list(cols)}
    kv = ku[:-2] + '_v'
    t = np.array([float(r['t']) for r in rows])
    Iu = np.array([float(r[ku]) for r in rows])
    Iv = np.array([float(r[kv]) for r in rows])
    F = force_series(t, Iu, Iv, eta)
    C = coefficients(F, U_of, D)
    return (dict(t=F['t'], Cd=C['Cd'], Cl=C['Cl'], U=C['U'],
                 Fx=F['Fx'], Fy=F['Fy'], Iu=Iu, Iv=Iv),
            dict(source=str(path), coarse_chi_column=ku, eta=eta,
                 n_samples=int(t.size), t0=float(t[0]), t1=float(t[-1]),
                 dt_record=float(np.median(np.diff(t))),
                 chi='coarse chi_obs_bar (Sanaa 2026-08-10: LES-CNN gets '
                     'the coarse Brinkman)'))


def reproduction_check(orig_dir, dense_dir):
    """The dense re-run must reproduce the original on the save points they
    share.  Both carry save_every=5000, so the shared points are ALL of the
    original's field dumps.  A disagreement here is a reproducibility
    problem larger than any plot and is reported as a hard FAIL.
    """
    po, pd = Path(orig_dir) / 'fields.npz', Path(dense_dir) / 'fields.npz'
    if not (po.exists() and pd.exists()):
        return {'checked': False, 'why': 'a fields.npz is missing'}
    zo, zd = np.load(po), np.load(pd)
    to, td = np.asarray(zo['t'], float), np.asarray(zd['t'], float)
    # match on STEP index, the unambiguous key
    so, sd = np.asarray(zo['step']), np.asarray(zd['step'])
    common = np.intersect1d(so, sd)
    out = {'checked': True, 'n_common_dumps': int(common.size),
           'n_orig': int(so.size), 'n_dense': int(sd.size)}
    if common.size == 0:
        out.update(pass_=False, why='no shared save points')
        return out
    io = np.searchsorted(so, common); idn = np.searchsorted(sd, common)
    out['max_dt_at_common'] = float(np.abs(to[io] - td[idn]).max())
    worst = 0.0
    for k in ('omega', 'u', 'v', 'psi'):
        if k not in zo.files or k not in zd.files:
            continue
        a = np.asarray(zo[k], np.float64)[io]
        b = np.asarray(zd[k], np.float64)[idn]
        den = max(float(np.abs(a).max()), 1e-300)
        r = float(np.abs(a - b).max() / den)
        out[f'max_rel_diff_{k}'] = r
        worst = max(worst, r)
    out['max_rel_diff'] = worst
    # float32 storage + non-deterministic cuFFT reduction order: exact bit
    # equality is not the right bar. 1e-5 is ~100x the float32 eps floor and
    # ~1e10 below a dropped-Hou-Li / different-IC failure, which shows up as
    # an O(1) difference.
    out['tolerance'] = 1e-5
    out['pass_'] = bool(worst < 1e-5)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True, help='member directory')
    ap.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    ap.add_argument('--arm', action='append', default=[],
                    help='TOKEN=<dense arm dir>[:<original arm dir>]')
    ap.add_argument('--lockstep-forces', default=None,
                    help='LES-CNN lockstep forces.csv (coarse-chi column)')
    ap.add_argument('--dns-forces', default=None,
                    help='forces_dns_<member>.npz from extract_forces_dns.py')
    ap.add_argument('--t-shed', type=float, default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    member = Path(a.member)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    z = np.load(member / a.product)
    chi = np.squeeze(np.asarray(z['chi_obs_bar'], np.float64))
    chi_sp = np.squeeze(np.asarray(z['chi_sponge_bar'], np.float64))
    from omegaconf import OmegaConf
    L = float(OmegaConf.load(member / 'config.yaml').qg.grid.Lx)
    _valid, xc, D = valid_mask_from_chi(chi, chi_sp, L)
    t_tab, U_tab = load_inlet_table(member)

    def U_of(tt):
        return float(np.interp(float(tt), t_tab, U_tab))

    rec = {'member': member.name, 'D': D, 'xc': xc, 'L': L,
           'T_shed': a.t_shed,
           'ruling_2026_08_10': (
               'EACH ARM USES ITS OWN BRINKMAN. Reference legs are DNS '
               '(fine grid, fine chi, fine eta) and the coarse Hou-Li arm. '
               'NO ratio is formed against the filtered truth body '
               'integral and none is recorded.'),
           'normalisation': ('C = 2F/(rho U(t)^2 D), rho=1, D from the '
                             'coarse chi_obs (same on every leg), U(t) '
                             'INSTANTANEOUS from the member inlet table on '
                             'every leg'),
           'legs': {}, 'reproduction': {}}
    data = {}
    eta_coarse = None

    for spec in a.arm:
        tok, path = spec.split('=', 1)
        dense, orig = (path.split(':', 1) + [None])[:2]
        leg, lrec = leg_from_accumulator(Path(dense) / 'forces.csv', D, U_of)
        eta_coarse = lrec['eta']
        for k, v in leg.items():
            data[f'{tok}_{k}'] = v
        rec['legs'][tok] = lrec
        if orig:
            rec['reproduction'][tok] = reproduction_check(orig, dense)

    if a.lockstep_forces and Path(a.lockstep_forces).exists():
        assert eta_coarse is not None, 'need a coarse arm for the coarse eta'
        leg, lrec = leg_from_lockstep(Path(a.lockstep_forces), eta_coarse,
                                      D, U_of)
        if leg is not None:
            for k, v in leg.items():
                data[f'LES-CNN_{k}'] = v
        rec['legs']['LES-CNN'] = lrec

    if a.dns_forces and Path(a.dns_forces).exists():
        zf = np.load(a.dns_forces, allow_pickle=True)
        for k in ('t', 'Cd', 'Cl', 'U', 'Fx', 'Fy'):
            key = f'DNSfield_{k}'
            if key in zf.files:
                data[f'DNS_{k}'] = np.asarray(zf[key], np.float64)
        rf = json.load(open(str(a.dns_forces).replace('.npz', '.json')))
        rec['legs']['DNS'] = {
            'source': a.dns_forces, 'eta': rf.get('eta'),
            'eta_provenance': rf.get('eta_provenance'),
            'chi': rf.get('chi_source'),
            'validated_vs_solver_inloop': rf.get('V_vs_solver_inloop_record'),
            'n_samples': int(data['DNS_t'].size),
            'dt_record': float(np.median(np.diff(data['DNS_t']))),
            't0': float(data['DNS_t'][0]), 't1': float(data['DNS_t'][-1])}

    # cadence gate, per leg, against the ruled T_shed
    if a.t_shed:
        for tok, r in rec['legs'].items():
            if 'dt_record' in r and r['dt_record']:
                sps = a.t_shed / r['dt_record']
                r['samples_per_T_shed'] = float(sps)
                r['resolves_CL'] = bool(sps >= 4.0)
                r['resolves_CD'] = bool(sps >= 8.0)

    # L016: nothing non-finite ships looking normal
    bad = [k for k, v in data.items() if not np.isfinite(v).all()]
    rec['nonfinite_arrays'] = bad

    for tok in rec['legs']:
        kc = f'{tok}_Cd'
        if kc in data:
            cd, cl = data[kc], data[f'{tok}_Cl']
            rec['legs'][tok].update(
                Cd_mean=float(cd.mean()), Cd_rms_fluct=float(cd.std()),
                Cl_mean=float(cl.mean()), Cl_rms_fluct=float(cl.std()))

    if 'DNS' in rec['legs'] and 'Cd_mean' in rec['legs']['DNS']:
        b = rec['legs']['DNS']['Cd_mean']
        rec['Cd_mean_over_DNS'] = {
            tok: (r['Cd_mean'] / b) for tok, r in rec['legs'].items()
            if 'Cd_mean' in r and b}
    if 'LES' in rec['legs'] and 'Cd_mean' in rec['legs'].get('LES', {}):
        b = rec['legs']['LES']['Cd_mean']
        rec['Cd_mean_over_coarse_houli_LES'] = {
            tok: (r['Cd_mean'] / b) for tok, r in rec['legs'].items()
            if 'Cd_mean' in r and b}

    np.savez_compressed(out / f'cdcl_{member.name}.npz', **data)
    (out / f'cdcl_{member.name}.json').write_text(
        json.dumps(rec, indent=1, default=float))
    print(json.dumps({k: v for k, v in rec.items() if k != 'legs'},
                     indent=1, default=float))
    for tok, r in rec['legs'].items():
        print(f"[{tok}] n={r.get('n_samples')} dt={r.get('dt_record')} "
              f"s/Tshed={r.get('samples_per_T_shed')} "
              f"<Cd>={r.get('Cd_mean')} <Cl>={r.get('Cl_mean')}", flush=True)
    for tok, r in rec['reproduction'].items():
        print(f"[repro {tok}] {r}", flush=True)


if __name__ == '__main__':
    main()
