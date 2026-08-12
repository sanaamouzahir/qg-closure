"""nr_force_extract.py -- C_D(t), C_L(t) per arm, EACH ON ITS OWN BRINKMAN.

Sanaa's ruling, 2026-08-10, is the whole design of this file:

    "never look at ratios with fDNS; look at ratios with DNS or with true
     coarse (coarse with Hou-Li). Coarse gets its own Brinkman, DNS gets
     its own Brinkman, LES-CNN gets the coarse Brinkman."

So every leg here is a genuine drag coefficient FOR ITS OWN DISCRETISATION:

    leg       body force actually applied by that arm
    DNS       fine Brinkman patch on the fine 2048^2 state, fine chi/eta
    LES       coarse Brinkman patch on its own DAMPED coarse state
    SMAG      coarse Brinkman patch on its own DAMPED coarse state
    LES-CNN   TOTAL applied force = coarse patch + injected commutator

The LES-CNN row is the one that needed care and it is Sanaa's own
resolution.  That arm injects the Brinkman COMMUTATOR as its closure, so
its body velocity is never damped -- it tracks the filtered truth.  Running
the coarse PENALISATION formula on that unpenalised state measures a force
the arm never experiences (83.1x too large; the rig stores it as
UNPHYSICAL_I_u_coarse_chi for exactly this reason).  The drag is the TOTAL
force applied, which by construction is the filtered fine Brinkman force;
the filter preserves k=0 (MEASURED at 1.0 to 2.5e-9 on all three
geometries), so that equals the fine Brinkman force and the leg is directly
comparable to DNS.  Measured ratio LES-CNN/DNS on the common window (see
settle_window): 1.012 FPC-const, 1.056 cape, 1.084 submarine 3900, 0.952
telS-A -- within 9% on every member, which is the arm's error rather than a
body-treatment artefact.  Those supersede an earlier 1.011/1.062/1.071/0.957,
which took the LES-CNN mean over that leg's own shorter record while the DNS
mean ran over the penalised arms' window: two populations, up to 2.9% wrong.
A 1-shedding-period block jackknife puts the sampling error on these ratios
at 2.3-6.2%, so they are not meaningful past the second digit.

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


def leg_from_lockstep_total(path, eta, D, U_of, T_shed=None):
    """LES-CNN leg: the TOTAL body force the arm actually applies.

    Sanaa, 2026-08-10, and this is the whole reason the leg works.  The
    stored `UNPHYSICAL_I_u_coarse_chi` column is the coarse PENALISATION
    integral evaluated on a state that is NOT penalised: this arm injects
    the Brinkman COMMUTATOR as its closure, so its body velocity is never
    damped -- it tracks the filtered truth.  Putting an undamped state
    through the penalisation formula measures a force the arm never
    experiences, which is the 83.1x, and is why the rig stores it under
    UNPHYSICAL.

    The drag is the total applied body force: coarse patch PLUS injected
    commutator.  By construction that sum is the FILTERED fine Brinkman
    force, and the filter preserves k = 0, so its integral equals the FINE
    Brinkman force -- the column the rig stores as `I_u_fine`.

    k = 0 PRESERVATION IS MEASURED, NOT ASSUMED (it is the step the whole
    comparison rests on).  On the campaign's own products, INT chi_obs_bar
    against INT chi_fine:
        FPC-const        1.239724475567 / 1.239724478604 = 0.999999997550
        FPCape-const     5.463326632588 / 5.463326624459 = 1.000000001488
        FPSub-sail_3900  11.96819048649 / 11.96819048094 = 1.000000000464
    i.e. equal to 2.5e-9, which is the float32 storage floor and not an
    approximation in the filter.  So the total filtered force IS the total
    fine force and this leg is directly comparable to `DNS`.

    ONE CAVEAT THAT MUST TRAVEL WITH THE TRACE.  `I_u_fine` is the rig's
    RE-INTEGRATED fine twin, not the recorded DNS trajectory, and the two
    separate on the Lyapunov clock (corr 0.9994 at 3 T_shed, 0.089 at 8).
    Means, r.m.s. and the DNS ratio are therefore sound; the instantaneous
    curve is a different realisation of the same flow after a few periods
    and is not phase-locked to the DNS curve beside it.
    """
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None, {'why': 'empty lockstep forces.csv'}
    cols = list(rows[0].keys())
    if 'I_u_fine' not in cols or 'I_v_fine' not in cols:
        return None, {'why': 'no I_u_fine/I_v_fine column', 'columns': cols}
    t = np.array([float(r['t']) for r in rows])
    Iu = np.array([float(r['I_u_fine']) for r in rows])
    Iv = np.array([float(r['I_v_fine']) for r in rows])
    F = force_series(t, Iu, Iv, eta)
    C = coefficients(F, U_of, D)
    rec = dict(source=str(path), eta=eta,
               definition=('TOTAL applied body force = coarse Brinkman patch '
                           '+ injected commutator = filtered fine Brinkman '
                           'force = fine Brinkman force (k=0 preserved)'),
               k0_preservation='INT G[chi]/INT chi = 1.0 to 2.5e-9, measured',
               column='I_u_fine / I_v_fine',
               unphysical_column_NOT_used=(
                   'UNPHYSICAL_I_*_coarse_chi -- the penalisation integral '
                   'on an unpenalised state; 83.1x too large and a force '
                   'this arm never experiences'),
               twin_caveat=('this is the rig re-integrated fine twin, which '
                            'separates from the recorded DNS on the Lyapunov '
                            'clock: means/rms/ratios are sound, the '
                            'instantaneous curve is a different realisation'),
               n_samples=int(t.size), t0=float(t[0]), t1=float(t[-1]),
               dt_record=float(np.median(np.diff(t))))
    if T_shed:
        rec['samples_per_T_shed'] = float(T_shed / rec['dt_record'])
    return (dict(t=F['t'], Cd=C['Cd'], Cl=C['Cl'], U=C['U'],
                 Fx=F['Fx'], Fy=F['Fy'], Iu=Iu, Iv=Iv), rec)


def leg_from_lockstep(path, eta, D, U_of):
    """SUPERSEDED coarse-chi reading; kept only for the diagnostic ratio.

    Its `I_u_fine` twin column is NOT read: that is the rig's re-integrated
    fine twin, which separates from the recorded trajectory on the Lyapunov
    clock and is not this member's DNS.

    READ THE RIG'S OWN LABEL.  The column is named
    `UNPHYSICAL_I_u_coarse_chi` BY THE RIG, and the prefix is earned: this
    arm injects the Brinkman commutator as part of its closure instead of
    being penalised against chi_obs_bar the way the `LES` and `SMAG`
    reference arms are.  Its body integral therefore tracks the FILTERED
    TRUTH's (~0.166 on FPC-const) rather than a penalised coarse arm's
    (~0.0027) -- roughly 60-80x apart, and the larger of the two is exactly
    the filtered-truth object Sanaa ruled out looking at.  So the series is
    READ and RECORDED with that ratio measured, and the caller is told
    `same_object_as_penalised_arms=False`; whether it may share a C_D axis
    is not this function's call to make silently.
    """
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None, {'why': 'empty lockstep forces.csv'}
    cols = list(rows[0].keys())
    ku = next((k for k in cols if 'coarse_chi' in k and '_I_u' in k), None)
    if ku is None:
        ku = next((k for k in cols if 'coarse_chi' in k and '_u' in k), None)
    if ku is None:
        return None, {'why': 'no coarse_chi column', 'columns': cols}
    kv = ku.replace('_I_u', '_I_v') if '_I_u' in ku else ku.replace('_u', '_v')
    if kv not in cols:
        return None, {'why': 'no matching v column', 'u_column': ku,
                      'columns': cols}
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
                 median_abs_Iu=float(np.median(np.abs(Iu))),
                 rig_label_unphysical=bool('UNPHYSICAL' in ku),
                 chi='coarse chi_obs_bar'))


def leg_from_dns_scalars(path, D, U_of):
    """DNS leg at the FINE SOLVER'S OWN in-loop cadence.

    `scalars.npz` is written by the DNS run itself every `scalar_rate` steps
    -- ~1200 samples per shedding period against the ~11 the stored FIELD
    record supports.  Only its DIMENSIONAL `Fx`/`Fy` are read.  Its
    `Cd_inst`/`Cl_inst` are NOT read and never will be: those normalise by
    `qg.diag.length`, which is not the body D on the cape (1.0 against
    2.6471) or the submarine (1.2566 against 3.9197).  The normalisation
    applied here is this module's own, identical to every other leg
    (L002: the fitted constant defines the units of whatever inverts it).

    The record carries F = I/eta only -- no dI/dt term.  That term was
    MEASURED on the field-derived DNS leg of these same members at
    4.9e-5 to 1.3e-4 of term 1, so dropping it is below every other error
    here; it is stated rather than assumed, and the value travels out.
    """
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z['meta']))
    t = np.asarray(z['t'], np.float64).ravel()
    Fx = np.asarray(z['Fx'], np.float64).reshape(t.size, -1)[:, 0]
    Fy = np.asarray(z['Fy'], np.float64).reshape(t.size, -1)[:, 0]
    # THE one shared normalisation path (force_extraction.coefficients,
    # L009/L002): the in-loop recorder already carries dimensional F, so
    # only F2 applies -- but it applies through the same imported function
    # every other leg uses, never as a second inline copy of 2F/(U^2 D).
    co = coefficients({'t': t, 'Fx': Fx, 'Fy': Fy}, U_of, D)
    U = co['U']
    Uin = np.asarray(z['U_inlet'], np.float64).reshape(t.size, -1)[:, 0]
    return (dict(t=t, Cd=co['Cd'], Cl=co['Cl'], U=U,
                 Fx=Fx, Fy=Fy),
            dict(source=str(path), eta=meta.get('eta'),
                 chi='FINE chi as the solver applied it (in-loop recorder)',
                 n_samples=int(t.size), t0=float(t[0]), t1=float(t[-1]),
                 dt_record=float(np.median(np.diff(t))),
                 force_formula=meta.get('force'),
                 term2_omitted=True,
                 term2_over_term1_measured_on_field_leg='4.9e-5 .. 1.3e-4',
                 solver_length_NOT_used=meta.get('length'),
                 D_used=D,
                 U_table_vs_recorded_U_inlet_max_abs=float(
                     np.abs(U - Uin).max()),
                 normalisation='THIS module: C = 2F/(rho U(t)^2 D), rho=1'))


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


def accumulator_vs_original_fields(orig_dir, forces_csv, chi, dA):
    """Cross-host reproduction gate, without moving a single field file.

    An arm re-run on ORCD has no `fields.npz` beside the mseas original to
    diff against, and relaying half a gigabyte of fields between two hosts
    to check a force record would cost more than the run.  It is not
    needed: the ORIGINAL arm's stored fields already contain the body
    integral, so the accumulator's I_u can be checked against the integral
    recomputed from those fields AT THE TIMES THE TWO RECORDS SHARE.  That
    is a stronger statement than the field diff anyway -- it tests the
    accumulated quantity itself rather than the state it came from.

    THE TOLERANCE IS CALIBRATED, NOT GUESSED, and the first guess was wrong.
    I set it at 2e-6 reasoning from float32 epsilon and it FAILED a pair I
    already knew to be bit-identical -- which is the gate telling me my
    number was wrong, not the data.  The body integral is a cancelling sum
    (u inside the body is a small residual of large opposing terms), so
    float32 STORAGE noise is amplified far above 1.2e-7.  Measured on seven
    same-host pairs whose fields diff at exactly 0.0:

        FPC-const none / smag        4.70e-06 / 6.49e-06
        FPC-telS-A none / smag       2.60e-04 / 2.30e-05
        FPCape-const none            2.77e-06
        FPSub-sail_3900 none         1.21e-04
        FPCape-const_short none      1.38e-05

    i.e. the floor reaches 2.6e-4.  The gate is set at 1e-3, ~4x the worst
    observed floor and still ~3 decades below the O(1) difference a wrong
    IC or a dropped Hou-Li would produce.  (For scale: the ORCD cross-host
    probe scores 4.70e-06 here, better than three of the same-host pairs --
    the spread is storage noise, not trajectory difference.)
    """
    zf = np.load(Path(orig_dir) / 'fields.npz')
    to = np.asarray(zf['t'], np.float64)
    U = np.asarray(zf['U_inf'], np.float64)
    u = np.asarray(zf['u'], np.float64) + U[:, None, None]
    _meta, c = read_forces_csv(forces_csv)
    ta, Ia = c['t'], c['I_u']
    out = {'checked': True, 'n_orig_dumps': int(to.size),
           'n_acc_samples': int(ta.size),
           'method': ('accumulator I_u vs the body integral recomputed from '
                      "the ORIGINAL arm's stored fields at shared times"),
           'tolerance': 1e-3,
           'tolerance_is': ('CALIBRATED on 7 same-host bit-identical pairs, '
                            'whose float32-storage floor reaches 2.6e-4; '
                            'gate set ~4x above that')}
    rows = []
    for i, t in enumerate(to):
        j = int(np.argmin(np.abs(ta - t)))
        if abs(ta[j] - t) > 1e-9:
            continue
        rows.append((float((chi * u[i]).sum()) * dA, Ia[j]))
    if not rows:
        out.update(pass_=False, why='no shared times')
        return out
    a = np.array([r[0] for r in rows]); b = np.array([r[1] for r in rows])
    rel = np.abs(a - b) / np.maximum(np.abs(a), 1e-300)
    out.update(n_common=len(rows), max_rel_diff=float(rel.max()),
               median_rel_diff=float(np.median(rel)),
               pass_=bool(rel.max() < 1e-3))
    return out


# The window rule and the scalars computed on it live in ONE place --
# nr_force_window -- because they were previously written twice, in this
# module and in analysis/force_traces/ft_cdcl.py, and the two copies
# disagreed about whether the LES-CNN leg bounds the window.  The figure
# module imports the same functions.
from nr_force_window import (settle_window, leg_stats,               # noqa: E402,F401
                             finalize_window_stats, finalize_ratios,
                             block_jackknife_ratio_se, WINDOW_RULE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True, help='member directory')
    ap.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    ap.add_argument('--arm', action='append', default=[],
                    help='TOKEN=<dense arm dir>[:<original arm dir>]')
    ap.add_argument('--lockstep-forces', default=None,
                    help='LES-CNN lockstep forces.csv (coarse-chi column)')
    ap.add_argument('--dns-forces', default=None,
                    help='forces_dns_<member>.npz from extract_forces_dns.py '
                         '(the fine FIELD leg -- cross-check)')
    ap.add_argument('--dns-scalars', default=None,
                    help="the member's scalars.npz -- the fine solver's own "
                         'in-loop force recorder, ~100x denser. DIMENSIONAL '
                         'Fx/Fy only; its Cd_inst is never read.')
    ap.add_argument('--t-shed', type=float, default=None)
    ap.add_argument('--ref-D', type=float, default=None,
                    help='drag/lift REFERENCE LENGTH override.  Default '
                         '(None) keeps the chi-derived circle-equivalent D '
                         'byte-identically for every delivered member.  For '
                         'a non-circular body the coefficient normalisation '
                         'is the FRONTAL length the manifest certifies '
                         '(square prism: mask.side), not the equivalent '
                         'diameter -- pass it here WITH --ref-D-source.  '
                         'Applied to C_D/C_L on EVERY leg alike (ratios '
                         'between legs are unchanged by construction).')
    ap.add_argument('--ref-D-source', default='',
                    help='provenance of --ref-D (e.g. the manifest line), '
                         'recorded in the output json')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    member = Path(a.member)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    z = np.load(member / a.product)
    chi = np.squeeze(np.asarray(z['chi_obs_bar'], np.float64))
    chi_sp = np.squeeze(np.asarray(z['chi_sponge_bar'], np.float64))
    from omegaconf import OmegaConf
    L = float(OmegaConf.load(member / 'config.yaml').qg.grid.Lx)
    _valid, xc, D_chi = valid_mask_from_chi(chi, chi_sp, L)
    D = float(a.ref_D) if a.ref_D else D_chi
    dA = (L / chi.shape[-1]) ** 2      # cell area, for the fields-free gate
    t_tab, U_tab = load_inlet_table(member)

    def U_of(tt):
        return float(np.interp(float(tt), t_tab, U_tab))

    rec = {'member': member.name, 'D': D, 'D_chi_equivalent': D_chi,
           'ref_D_override': (None if not a.ref_D else float(a.ref_D)),
           'ref_D_source': a.ref_D_source or None,
           'xc': xc, 'L': L,
           'T_shed': a.t_shed,
           'ruling_2026_08_10': (
               'EACH ARM USES ITS OWN BRINKMAN. Reference legs are DNS '
               '(fine grid, fine chi, fine eta) and the coarse Hou-Li arm. '
               'NO ratio is formed against the filtered truth body '
               'integral and none is recorded.'),
           'normalisation': ('C = 2F/(rho U(t)^2 D), rho=1, D = the '
                             'REFERENCE LENGTH stated in this record (the '
                             'coarse-chi circle-equivalent unless '
                             'ref_D_override is set, e.g. the manifest side '
                             'for a square prism), the SAME scalar on every '
                             'leg; U(t) INSTANTANEOUS from the member inlet '
                             'table on every leg'),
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
        if orig and (Path(orig).resolve() == Path(dense).resolve()):
            # ONE run wrote both the dense accumulator and the field dumps
            # (the FPSq arms): a field-vs-field diff of a file against
            # itself is vacuous, so the meaningful gate is the accumulated
            # quantity against the body integral recomputed from the same
            # run's stored fields -- the stronger statement anyway.
            r = accumulator_vs_original_fields(
                orig, Path(dense) / 'forces.csv', chi, dA)
            r['note'] = ('dense accumulator and field dumps come from the '
                         'SAME run dir; the fields-free gate is the only '
                         'non-vacuous reproduction check')
            rec['reproduction'][tok] = r
        elif orig:
            r = reproduction_check(orig, dense)
            if not r.get('checked'):
                # the dense arm ran on the other host and its fields were
                # not relayed; check the accumulated quantity itself
                r = accumulator_vs_original_fields(
                    orig, Path(dense) / 'forces.csv', chi, dA)
                r['note'] = ('dense arm has no local fields.npz (ran on the '
                             'other host); the fields-free gate was used')
            rec['reproduction'][tok] = r

    if a.lockstep_forces and Path(a.lockstep_forces).exists():
        assert eta_coarse is not None, 'need a coarse arm for the eta'
        # the arm's dt equals the fine dt on every member of this campaign,
        # so one eta serves; it is still read from the coarse accumulator
        # rather than rebuilt from a config (L011).
        leg, lrec = leg_from_lockstep_total(Path(a.lockstep_forces),
                                            eta_coarse, D, U_of, a.t_shed)
        if leg is not None:
            for k, v in leg.items():
                data[f'LES-CNN_{k}'] = v
            # the superseded reading, kept ONLY as the recorded evidence for
            # why it is superseded -- never as a drawable series
            bad, brec = leg_from_lockstep(Path(a.lockstep_forces),
                                          eta_coarse, D, U_of)
            if bad is not None:
                lrec['superseded_coarse_chi_reading'] = {
                    'Cd_mean': float(bad['Cd'].mean()),
                    'why_not_used': ('penalisation formula on an unpenalised '
                                     'state; a force the arm never feels')}
        rec['legs']['LES-CNN'] = lrec
    else:
        # SAY WHICH AND WHY -- never silently drop a leg (Sanaa 2026-08-10).
        rec['LES-CNN_absent_because'] = (
            'no lockstep force record exists for this member yet, so the '
            'TOTAL applied body force (coarse patch + injected commutator) '
            'cannot be formed. The LES-CNN arms for the two OOD members are '
            'the runs still in flight (sub6LESCNN on mseas; the cape one '
            'queued behind it). Nothing is substituted for the leg and the '
            'other three are drawn as they stand.')
        print('[LES-CNN] ABSENT: ' + rec['LES-CNN_absent_because'], flush=True)

    # ---- the DNS leg ----------------------------------------------------
    # Two producers exist and BOTH are used: the stored fine FIELD record
    # (validated end to end, but only ~11-21 samples per shedding period)
    # and the solver's own in-loop recorder (~1200 per period).  The dense
    # one is drawn; the field one is the cross-check that licenses it, and
    # the agreement between two independent producers is measured here
    # rather than inherited (L008).
    field_leg = None
    if a.dns_forces and Path(a.dns_forces).exists():
        zf = np.load(a.dns_forces, allow_pickle=True)
        field_leg = {k: np.asarray(zf[f'DNSfield_{k}'], np.float64)
                     for k in ('t', 'Cd', 'Cl') if f'DNSfield_{k}' in zf.files}
        rf = json.load(open(str(a.dns_forces).replace('.npz', '.json')))
        rec['DNS_field_leg'] = {
            'source': a.dns_forces, 'eta': rf.get('eta'),
            'chi': rf.get('chi_source'),
            'validated_vs_solver_inloop': rf.get('V_vs_solver_inloop_record'),
            'n_samples': int(field_leg['t'].size),
            'dt_record': float(np.median(np.diff(field_leg['t']))),
            'role': ('cross-check only; the DRAWN DNS leg is the in-loop '
                     'record, which is ~100x denser')}

    if a.dns_scalars and Path(a.dns_scalars).exists():
        leg, lrec = leg_from_dns_scalars(Path(a.dns_scalars), D, U_of)
        for k, v in leg.items():
            data[f'DNS_{k}'] = v
        if field_leg:
            lo = max(leg['t'][0], field_leg['t'][0])
            hi = min(leg['t'][-1], field_leg['t'][-1])
            mf = (field_leg['t'] >= lo) & (field_leg['t'] <= hi)
            ip = np.interp(field_leg['t'][mf], leg['t'], leg['Cd'])
            ref = field_leg['Cd'][mf]
            lrec['vs_field_leg'] = {
                'n_compared': int(mf.sum()),
                'mean_ratio_inloop_over_field': float(
                    ip.mean() / ref.mean()) if ref.mean() else None,
                'corr': float(np.corrcoef(ip, ref)[0, 1]),
                'rel_L2': float(np.linalg.norm(ip - ref)
                                / max(np.linalg.norm(ref), 1e-300)),
                'note': ('two independent producers of the same quantity: '
                         'the in-loop recorder from the live state and the '
                         'stored fine field. They must agree.')}
        rec['legs']['DNS'] = lrec
    elif field_leg:
        for k, v in field_leg.items():
            data[f'DNS_{k}'] = v
        rec['legs']['DNS'] = dict(rec.pop('DNS_field_leg'),
                                  role='DRAWN (no in-loop record available)')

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

    # ---- COMMON WINDOW (L001: one population for every leg) -------------
    finalize_window_stats(rec, data, a.t_shed)

    # ---- IS THE LES-CNN LEG THE SAME OBJECT AS THE PENALISED ARMS? ------
    # Measured, not assumed, and it decides whether it may share the axis.
    ln = rec['legs'].get('LES-CNN')
    if ln and 'definition' in ln:
        # the TOTAL-applied-force reading IS a drag on the same footing as
        # DNS (k=0 preserved, measured), so it belongs in the ratio tables.
        ln['same_object_as_penalised_arms'] = True
        ln['comparability_note'] = (
            'PASS: total applied body force (coarse patch + injected '
            'commutator) = filtered fine Brinkman force = fine Brinkman '
            'force, since the filter preserves k=0 to 2.5e-9. Directly '
            'comparable to DNS; the ratio to DNS is the arm error.')
        rec['LES-CNN_on_Cd_axis'] = True
    elif ln and 'median_abs_Iu' in ln and 'LES_Iu' in data:
        ref = float(np.median(np.abs(data['LES_Iu'])))
        r = ln['median_abs_Iu'] / max(ref, 1e-300)
        ln['median_abs_Iu_over_LES_arm'] = r
        ln['same_object_as_penalised_arms'] = bool(0.2 < r < 5.0)
        ln['comparability_note'] = (
            'PASS: within a factor 5 of the penalised coarse arms, so the '
            'same coarse-Brinkman object and it shares the C_D axis.'
            if ln['same_object_as_penalised_arms'] else
            f'BLOCKED: its coarse-chi body integral is {r:.1f}x the '
            'penalised coarse arms\'. This arm injects the Brinkman '
            'commutator as its closure rather than being penalised against '
            'chi_obs_bar, so its body integral tracks the FILTERED TRUTH -- '
            'the very object the 2026-08-10 ruling excludes. It is recorded '
            'and NOT drawn on the C_D axis; drawing it there would put '
            'three definitions under one name.')
        rec['LES-CNN_on_Cd_axis'] = ln['same_object_as_penalised_arms']

    finalize_ratios(rec)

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
