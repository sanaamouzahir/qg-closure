"""C2 (probe time series) and C4 (force record) from the STORED fields.

Sanaa order 2026-08-07: the two gaps are closed by EXTRACTION, not by a
rerun.  `ml_closure/extract_forces_probes.py` does the extraction on the
cluster; this module only draws what it produced.  Every comparison is
against the TRUE STORED fDNS product -- never a twin, never a rollout's own
truth channel (the lockstep `probes.npz` truth_* channels and its
`progress.csv` are twin-paired and are not carried into this file at all).

WHAT SURVIVED THE PROOF-CHECK, AND WHAT DID NOT
-----------------------------------------------
C2 SURVIVES.  A probe is a point sample of the resolved field inside
`m_rig`; the stored product carries it exactly, and every arm carries the
same cell.  Validated against the fine solver's OWN in-loop probe recorder
(`<MEMBER>/scalars.npz`, a genuinely different producer, L008): at
x/D = 1, 2, 3 on the FPC centreline the fDNS-extracted probe agrees with
the DNS record at corr 0.994 / 0.995 / 0.998 in u and 0.995 / 0.993 /
0.997 in v, means to 1-5%, and the fDNS r.m.s. sits 2-9% BELOW the DNS
r.m.s. -- the sign the filter must produce, and the same sign set 03 finds
in the profile variances.

C4 NOW SHIPS TWO LEGS, ONE PER FIELD (Sanaa order 2026-08-07: "compute the
force integrals on the DNS itself -- the unfiltered fine field -- and KEEP
BOTH PLOTS").

    DNS   the body integral of the UNFILTERED fine 2048^2 field
          (`<MEMBER>/DNS.npy`) against the FINE chi the DNS run stored in
          `DNS_FR.npz`, divided by the fine eta = penalty*dt.  Produced by
          `ml_closure/extract_forces_dns.py`, which IMPORTS
          force_extraction.force_series/coefficients (L009) and reads every
          physical parameter from the member's own config/meta (L011).
          VALIDATED against the fine solver's own in-loop force recorder --
          a genuinely different producer, from the live state rather than
          the stored fields (L008):

              member            corr(F_x)   corr(F_y)   rel L2(F_x)  <C_D>
              FPC-const         0.9999997   0.9999998   1.52e-4      1.6976 vs 1.6974
              FPCape-const      1.0000000   1.0000000   3.61e-5      8.0805 vs 8.1305
              FPSub-sail_3900   1.0000000   1.0000000   5.53e-5      0.2710 vs 0.2696

          Frame registration was MEASURED, not assumed (`DNS.npy` carries
          one more frame than the times array): offset 0 wins at 1.0000
          against 0.74 / 0.76 / 0.11 at +-1 frame.

    fDNS  the body integral of the FILTERED product against the coarse
          `chi_obs_bar`, divided by the coarse eta -- what
          `extract_forces_probes.py` produces.

BOTH ARE REAL AND THEY ARE DIFFERENT OBJECTS, which is why they are drawn
on separate axes under separate tokens and never averaged, ratioed or
served under one name (L010).  The penalization force is a BODY-SURFACE quantity:
    F = (1/eta) INT chi u dA,
and the filter does not commute with the product, so
    INT chi_bar u_bar dA  !=  INT G[chi u] dA = INT chi u dA.
MEASURED on the stored trajectories with the SAME ruled D on both legs
(2026-08-07), the coarse-chi integral overstates the fine one by
127.1x (FPC), 41.5x (cape), 2165x (submarine): inside the
blurred body the FILTERED velocity is 6.8% / 2.1% / 2.5% of U, while the
fine velocity there is the tiny penetration the penalization leaves.  And
the coarse ARMS do not even share that number with the filtered truth --
they are actively penalized against chi_bar, so their body integral is
33x SMALLER than the filtered truth's (FPC: 5.03e-3 SMAG, 5.16e-3 LES
against 1.684e-1 fDNS), while the lockstep `sgs_brink` arm, which injects
the exact Brinkman commutator, reproduces it to 0.04%.  So the coarse
body integral is a diagnostic OF THE BRINKMAN CLOSURE, not a drag: three
arms, three definitions, one name.  Serving it as `C_D` would be exactly
the L010 booby trap the lockstep rig avoids with its UNPHYSICAL_ prefix.

No ARM force is drawn and none can be, and that is a measurement rather
than a gap: the coarse state does not carry the sub-filter body
information the force is made of.

BEWARE THE NUMBERS THIS REPLACES.  The 2026-08-07 record quoted the
overstatement as 128x / 15.6x / 697x.  Those cape and submarine figures
were formed against the STORED `Cd_inst`, which is normalised by a
`length` that is not those bodies' D (1.0 and 1.2566 against 2.6471 and
3.9197), so they are the true ratios divided by 2.647 and 3.119.  Check:
41.5 / 2.647 = 15.7 and 2165 / 3.119 = 694, i.e. the old pair reproduces
exactly under that factor and FPC's 128 was right only because its own
length/D is 1.0066.  The ratios above are on DIMENSIONAL force with the
ruled D on both legs and supersede them (L002).

C_D / C_L DEFINITION AND NORMALISATION (stated because both were wrong in
one of the stored records):
    F_x, F_y  = the Brinkman body integral of the field the leg names,
                F = I/eta + dI/dt with I = SUM chi u_total dA -- on the
                FINE chi and fine eta for `DNS`, on chi_obs_bar and the
                coarse eta for `fDNS`.  eta = penalty * dt, read from the
                producing run's own config/meta, never a literal.
    C_D = 2 F_x / (rho U(t)^2 D),  C_L = 2 F_y / (rho U(t)^2 D),  rho = 1.
    D   = the CONVENTIONS 3 half-height diameter from the coarse chi_obs,
          THE SAME on both legs, so their ratio is the filter-commutator
          effect alone.  (The fine chi's own diameter is measured and
          reported beside it: 1.00491 / 0.99677 / 0.99561 times the ruled
          D -- under 0.5% on all three, so the choice moves nothing.)
`scalars.npz` also stores `Cd_inst`, and it is NOT used: that column
normalises by a stored `length` of 1.256637 (FPC), 1.0 (cape) and 1.2566
(submarine) -- the last two are not those bodies' D at all (2.6471 and
3.9197), so the stored coefficient is 2.65x and 3.12x too large on cape
and the submarine.  Only the DIMENSIONAL Fx/Fy are read (L002: the fitted
constant defines the units of whatever inverts it).

PHYSICS SANITY (the F3 certificate, internal -- no shedding number is
printed on any canvas).  The naive form of the test, "argmax P(C_D) is at
twice argmax P(C_L)", FAILS here and the failure is the TEST's, not the
extraction's: this wake is 2D at Re ~ 3900 and chaotic, and only 9.6% of
the drag fluctuation power sits in the 2 f_s band against 44.5% at f_s and
below.  The robust form passes decisively on FPC-const:
    f(C_L^2) / f(C_L)      = 1.938   (the lift ENVELOPE is at 2 f_s)
    corr(C_D, C_L^2)       = 0.609, maximised at lag 0.05 t.u. = 1% of a
                             period -- the drag IS driven by the lift
                             magnitude, i.e. at twice the lift frequency.
Recorded alongside, AFTER a reconciliation (L003 -- two of our own numbers
disagreed by 16% and that is a STOP, never a finding).  The shedding period
of the RECORDED DNS trajectory on FPC-const is

    T_s = 4.69 t.u.  (argmax of the Hanning periodogram; +-1 frequency bin
                      over the 75 t.u. window is [4.41, 5.00]; half-power
                      band [4.41, 5.36])
        = 1.58 x the defined T_shed = D/(0.21 U) = 2.9724

and it is confirmed by FOUR independent signals of that trajectory: the
in-loop C_L (4.687), the in-loop probe v at five wake cells (4.687-5.000),
the stored fDNS product's probe v at x/D = 1, 2, 3, 5 (4.691 at all four,
a different producer at 1/100 the cadence) and the fDNS coarse-chi C_L
(5.004).  The competing 4.03 is NOT this trajectory: it is the LOCKSTEP
RIG's re-integrated fine twin and the coarse arm slaved to it (twin
I_v_fine 4.034, arm coarse-chi I_v 4.034, arm probe v 4.038 -- one
consistent family over its own 56.5 t.u. window), and the twin separates
from the recorded DNS on the Lyapunov clock.  A window control settles it:
the DNS record restricted to the twin's own window still gives 4.850.
T_shed is a defined non-dimensionalisation, not a claim about the flow, so
nothing moves -- but "20 T_shed" is 12.7 real shedding cycles of the
recorded DNS and that belongs in the record.

POPULATION.  Probes: single cells, every one asserted inside `m_rig` at
extraction time (CONVENTIONS 2, arm state vs truth state).  Forces: the
full frame with the chi weight -- a body integral has no other population,
since `m_rig` and `m_train` both exclude the body by construction.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'final_rollout'))
import fr_core as C                                            # noqa: E402

# a leg is drawn as a LINE only if its stored cadence resolves the
# oscillation; below that it is drawn as the MARKERS it actually is, so a
# canvas can never imply a resolved trace it does not have.
LINE_MIN_SAMPLES_PER_TS = 8.0
# A coarse arm's first stored frame is the restart IC (body not yet
# penalised). Dropped from the force legs when its body integral exceeds
# this multiple of the record median -- measured, never assumed.
IC_FRAME_EXCESS = 10.0
# DRAW THE COARSE ARMS' BODY INTEGRAL ON C4?  Default OFF, and the default
# is a ruling, not a preference.  This module's own header records the
# measurement that settled it: the coarse arms are actively penalised
# against chi_bar, so their body integral is ~33x SMALLER than the filtered
# truth's (FPC: 5.03e-3 SMAG / 5.16e-3 LES against 1.684e-1 fDNS).  It is a
# diagnostic OF THE BRINKMAN CLOSURE, not a drag, and putting it on a force
# axis under an arm token is the L010 trap -- three arms, three definitions,
# one name.  Sanaa's 2026-08-10 request for continuous coarse Cd/Cl curves
# is in direct conflict with that ruling, so the capability is built and
# LEFT OFF pending her word rather than resolved here.
DRAW_ARM_FORCE_LEGS = False

KEY = {'FPC-const': 'FPC', 'FPCape-const': 'FPCape',
       'FPSub-sail_3900': 'FPSub',
       # the OOD members are delivered under their full member name
       'FPC-telS-A': 'FPC-telS-A',
       'FPCape-const_short': 'FPCape-const_short',
       'FPSub-sail_6000': 'FPSub-sail_6000',
       'FPSq-chirp': 'FPSq-chirp'}
# which probes to draw: centreline stations plus one off-axis pair
WANT = ((1.0, 0.0), (3.0, 0.0), (1.0, 1.0))


def _load(member, stage):
    z = np.load(os.path.join(stage, 'forces_probes_%s.npz' % member),
                allow_pickle=True)
    r = json.load(open(os.path.join(stage,
                                    'forces_probes_%s.json' % member)))
    p = os.path.join(stage, 'probe_arm_%s.npz' % member)
    a = np.load(p, allow_pickle=True) if os.path.exists(p) else None
    return z, r, a


def _legs(z, rec, arm_npz):
    """(token, t, pu, pv, samples_per_T_shed) for every leg that exists."""
    Ts = rec['geometry']['T_shed']
    out = []
    for tok in ('fDNS', 'SMAG', 'LES'):
        if '%s_t' % tok not in z.files:
            continue
        t = z['%s_t' % tok]
        sps = Ts / float(np.median(np.diff(t)))
        out.append((tok, t, z['%s_pu' % tok], z['%s_pv' % tok], sps))
    if arm_npz is not None:
        t = np.asarray(arm_npz['t'], float)
        out.append(('LES-CNN', t, np.asarray(arm_npz['arm_u'], float),
                    np.asarray(arm_npz['arm_v'], float),
                    Ts / float(np.median(np.diff(t)))))
    return out


def c2(member, stage, out):
    z, rec, arm = _load(member, stage)
    Ts = rec['geometry']['T_shed']
    t0 = C.G['t_start']
    xD = np.asarray(z['probe_xD'], float)
    yD = np.asarray(z['probe_yD'], float)
    idx = [int(np.argmin(np.abs(xD - a) + np.abs(yD - b))) for a, b in WANT]
    legs = _legs(z, rec, arm)
    # LES-CNN's probe table is the SAME table (it is the table's source);
    # assert it rather than trust it (L008)
    if arm is not None:
        pt = json.loads(str(arm['probe_table']))
        assert [(p['xD'], p['yD']) for p in pt] == list(zip(xD, yD)), \
            'lockstep probe table differs from the extraction table'

    rows = []
    fig, ax = plt.subplots(len(idx), 2, figsize=(13.4, 3.1 * len(idx)),
                           sharex=True)
    ax = np.atleast_2d(ax)
    for ri, pi in enumerate(idx):
        for ci, (comp, arr_i) in enumerate((('u', 2), ('v', 3))):
            b = ax[ri, ci]
            for tok, t, pu, pv, sps in legs:
                v = (pu if comp == 'u' else pv)[:, pi]
                U = float(np.mean(z['fDNS_U']))
                x = (t - t0) / Ts
                m = (x >= 0) & (x <= 6.0)
                if m.sum() < 2:
                    continue
                if sps >= LINE_MIN_SAMPLES_PER_TS:
                    b.plot(x[m], v[m] / U, color=C.COL[tok], lw=C.LW[tok],
                           ls=C.LS[tok], label=(C.DISP(tok) if ri == 0 and ci == 0
                                                else None))
                else:
                    b.plot(x[m], v[m] / U, 'o', ms=3.0, mfc='none',
                           mec=C.COL[tok],
                           label=(C.DISP(tok) if ri == 0 and ci == 0 else None))
                rows.append(dict(member=member, probe_xD=float(xD[pi]),
                                 probe_yD=float(yD[pi]), token=tok,
                                 component=comp,
                                 samples_per_T_shed=float(sps),
                                 drawn_as=('line' if sps >=
                                           LINE_MIN_SAMPLES_PER_TS
                                           else 'markers'),
                                 mean=float(np.mean(v / U)),
                                 rms_fluct=float(np.std(v / U))))
            b.set_ylabel(r'$%s/U$' % comp)
            # EVERY panel names its own probe: a title on the top row only
            # leaves rows 2 and 3 unidentifiable, which is what the first
            # render showed.  (Found by reading the canvas.)
            b.set_title(r'$(x-x_c)/D_{\chi}=%s$,  $(y-y_c)/D_{\chi}=%s$'
                        % (C.NUM(xD[pi]), C.NUM(yD[pi])),
                        fontsize=11)
            if ri == len(idx) - 1:
                b.set_xlabel(r'$(t-t_0)/T_{\mathrm{shed}}$')
            b.grid(alpha=0.22)
    ax[0, 0].legend(fontsize=9, ncol=4)
    fig.tight_layout()
    C.save(fig, os.path.join(out, 'C2_probe_timeseries.png'))
    return rows


def _leg_stats(t, Cd, Cl, Ts):
    clf = Cl - Cl.mean()
    return dict(window=[float(t[0]), float(t[-1])],
                n=int(t.size),
                samples_per_T_shed=float(Ts / np.median(np.diff(t))),
                Cd_mean=float(Cd.mean()), Cd_rms_fluct=float(np.std(Cd)),
                Cl_mean=float(Cl.mean()),
                Cl_rms_fluct=float(np.sqrt((clf ** 2).mean())))


def _force_legs(member, stage, z, rec):
    """The two force legs, each labelled with THE FIELD IT CAME FROM.

    `DNS`  -- the body integral of the UNFILTERED fine 2048^2 field
              (`DNS.npy`) against the FINE chi the DNS run stored, divided
              by the fine `eta = penalty*dt`.  Produced by
              `ml_closure/extract_forces_dns.py` (same imported
              force_extraction routines, L009) and VALIDATED against the
              fine solver's own in-loop recorder: corr 0.9999997 / 1.0000000
              / 1.0000000 in F_x and F_y, mean ratio 1.000001, relative L2
              1.5e-4 / 3.6e-5 / 5.5e-5, frame registration measured at
              offset 0 against neighbours 0.74 / 0.76 / 0.11.

    `fDNS` -- the body integral of the FILTERED product against the coarse
              `chi_obs_bar`, divided by the coarse eta.  This is the
              quantity `extract_forces_probes.py` produces and it is a
              DIFFERENT OBJECT, not a worse estimate of the same one: the
              filter does not commute with the product, so
              INT chi_bar u_bar dA != INT chi u dA, measured at 128x /
              15.6x / 697x.  It is kept because Sanaa asked for both and
              because it is the only body integral a coarse field can
              form -- but it is never called `C_D` of the DNS.

    Both are normalised with the SAME ruled D (CONVENTIONS 3, half-height
    diameter from the coarse chi_obs) and the same instantaneous U(t), so
    the ratio between them is the filter-commutator effect alone.
    """
    Ts = rec['geometry']['T_shed']
    D = rec['geometry']['D']
    legs = []
    p = os.path.join(stage, 'forces_dns_%s.npz' % member)
    if os.path.exists(p):
        zf = np.load(p, allow_pickle=True)
        rf = json.load(open(os.path.join(stage,
                                         'forces_dns_%s.json' % member)))
        t = np.asarray(zf['DNSfield_t'], float)
        m = t >= C.G['t_start']
        legs.append((C.DNS, t[m], np.asarray(zf['DNSfield_Cd'], float)[m],
                     np.asarray(zf['DNSfield_Cl'], float)[m], rf))
    t = np.asarray(z['fDNS_t'], float)
    m = t >= C.G['t_start']
    legs.append((C.TRUTH, t[m], np.asarray(z['fDNS_Cd'], float)[m],
                 np.asarray(z['fDNS_Cl'], float)[m], None))
    # THE COARSE ARMS (Sanaa, 2026-08-10).  They were absent from C4
    # entirely -- only the two truth-side legs were drawn -- so there was no
    # arm force curve to read at all.  They are the SAME object as the fDNS
    # leg (coarse chi_obs_bar, coarse eta, same ruled D, same instantaneous
    # U(t)), so they share its ordinate expression and never the name C_D.
    #
    # DRAWN AS CONTINUOUS LINES, ALWAYS.  Their record is the frame cadence
    # -- 2.4 samples per T_shed on FPC-const, 4.5 on telS-A, 10.1 on cape,
    # 14.9 on the submarine -- and the C2 probe panels switch to open
    # markers below 8 samples per T_shed.  That rule is NOT applied here:
    # the project's plot law is colour and dash only, never markers, and a
    # scatter of open circles is exactly the unreadable form Sanaa rejected.
    # The sparseness is real and is recorded per leg as
    # `samples_per_T_shed`, on the record rather than as dots on a canvas.
    for tok in (('LES', 'SMAG') if DRAW_ARM_FORCE_LEGS else ()):
        if '%s_Cd' % tok not in z.files:
            continue
        ta = np.asarray(z['%s_t' % tok], float)
        ma = ta >= C.G['t_start']
        if ma.sum() < 2:
            continue
        ca = np.asarray(z['%s_Cd' % tok], float)[ma]
        la = np.asarray(z['%s_Cl' % tok], float)[ma]
        ia = np.asarray(z['%s_Iu' % tok], float)[ma]
        ta = ta[ma]
        # THE RESTART IC FRAME IS NOT A SOLUTION SAMPLE.  The first stored
        # frame of a coarse arm is the state it was restarted from, before
        # the Brinkman penalisation has damped the body: its body integral
        # is 72-123x the median of the rest, and it is BIT-IDENTICAL between
        # the LES and SMAG arms, which is only possible if neither closure
        # has acted on it yet.  Left in, it sets the y-scale of the whole
        # panel and flattens the real signal to a line -- exactly the
        # unreadable form this figure exists to fix.
        #
        # It is dropped only when it is MEASURED to be anomalous, never
        # unconditionally, and the measurement is recorded.
        drop = 0
        if len(ia) > 3:
            med = float(np.median(np.abs(ia[1:])))
            if med > 0 and abs(ia[0]) > IC_FRAME_EXCESS * med:
                drop = 1
        legs.append((tok, ta[drop:], ca[drop:], la[drop:],
                     {'ic_frame_dropped': bool(drop),
                      'ic_frame_excess_over_median': (
                          float(abs(ia[0]) / np.median(np.abs(ia[1:])))
                          if len(ia) > 3 and np.median(np.abs(ia[1:])) > 0
                          else None),
                      'gate': IC_FRAME_EXCESS}))
    return Ts, D, legs


def _draw_force(axcol, x, Cd, Cl, tok):
    # THE NAME `C_D` IS RESERVED FOR THE DRAG (L010).  The `DNS` leg is a
    # drag coefficient and is labelled as one.  The `fDNS` leg is the
    # coarse-chi Brinkman body integral put through the same
    # normalisation, and it is NOT a drag -- the filter does not commute
    # with the product -- so its ordinate carries the EXPRESSION instead of
    # the name.  Both are mathtext; neither is prose; and a reader cannot
    # take 2.2e2 for a drag coefficient.
    if tok == C.DNS:
        labs = (r'$C_D$', r'$C_L$')
    else:
        labs = (r'$2F_x/(U^{2}D_{\chi})$', r'$2F_y/(U^{2}D_{\chi})$')
    for b, y, lab in ((axcol[0], Cd, labs[0]), (axcol[1], Cl, labs[1])):
        # colour and dash carry the arm identity -- never a marker
        b.plot(x, y, color=C.COL[tok], lw=C.LW.get(tok, 1.0),
               ls=C.LS.get(tok, '-'), label=C.DISP(tok))
        b.axhline(float(np.mean(y)), color='#888888', lw=0.9, ls='--')
        b.set_ylabel(lab)
        b.grid(alpha=0.22)
    axcol[0].legend(fontsize=9)
    axcol[1].set_xlabel(r'$(t-t_0)/T_{\mathrm{shed}}$')


def c4(member, stage, out):
    """The force record on BOTH fields, each unmistakably labelled.

    Sanaa order 2026-08-07: form the force integrals on the DNS itself and
    KEEP BOTH PLOTS.  Three files ship:
        C4_forces_DNS.png   the unfiltered fine field
        C4_forces_fDNS.png  the filtered product
        C4_forces.png       the two side by side, INDEPENDENT y scales
    Independent scales are mandatory, not cosmetic: the two differ by
    128x / 15.6x / 697x and a shared axis would render one of them flat.
    """
    z, rec, _ = _load(member, stage)
    if 'fDNS_Cd' not in z.files:
        return {'drawn': False, 'why': '%s has no force record' % member}
    Ts, D, legs = _force_legs(member, stage, z, rec)
    outrec = {'drawn': True, 'D_used': D, 'legs': {},
              'normalisation': ('C = 2 F / (rho U(t)^2 D), rho = 1, D = the '
                                'CONVENTIONS 3 half-height diameter from '
                                'the COARSE chi_obs, U(t) instantaneous '
                                'from the member inlet table; the SAME D '
                                'and U on both legs'),
              'stored_Cd_inst_not_used_because': (
                  'its `length` normaliser is not this body D (1.0 on cape, '
                  '1.2566 on the submarine)')}

    for tok, t, Cd, Cl, rf in legs:
        assert np.isfinite(Cd).all() and np.isfinite(Cl).all()      # L016
        fig, ax = plt.subplots(2, 1, figsize=(11.0, 6.4), sharex=True)
        _draw_force(ax, (t - C.G['t_start']) / Ts, Cd, Cl, tok)
        fig.tight_layout()
        C.save(fig, os.path.join(out, 'C4_forces_%s.png' % tok))
        st = _leg_stats(t, Cd, Cl, Ts)
        st['field'] = (
            'UNFILTERED fine 2048^2 DNS.npy, FINE chi, fine eta'
            if tok == C.DNS else
            'FILTERED product 256^2, coarse chi_obs_bar, coarse eta'
            if tok == C.TRUTH else
            # the arms are their OWN solution, not the stored product
            'ARM solution 256^2, coarse chi_obs_bar, coarse eta')
        # the record carries the sparseness the canvas no longer shows
        st['samples_per_T_shed'] = float(
            Ts / np.median(np.diff(t))) if len(t) > 2 else float('nan')
        st['drawn_as'] = 'line (colour and dash only; never markers)'
        if rf is not None and 'ic_frame_dropped' in rf:
            st.update(rf)
        elif rf is not None:
            st['validation_vs_solver_inloop'] = rf['V_vs_solver_inloop_record']
            st['fine_chi'] = rf['chi_source']
            st['eta'] = rf['eta']
            st['eta_provenance'] = rf['eta_provenance']
            st['D_fine_over_D_ruled'] = rf['geometry']['D_fine_over_D_ruled']
            st['term2_over_term1'] = rf['term2_over_term1']
        outrec['legs'][tok] = st

    # the pair, side by side, independent y scales
    fig, ax = plt.subplots(2, len(legs), figsize=(6.6 * len(legs), 6.4),
                           sharex=True, squeeze=False)
    for j, (tok, t, Cd, Cl, _rf) in enumerate(legs):
        _draw_force(ax[:, j], (t - C.G['t_start']) / Ts, Cd, Cl, tok)
    fig.tight_layout()
    C.save(fig, os.path.join(out, 'C4_forces.png'))

    if C.DNS in outrec['legs'] and C.TRUTH in outrec['legs']:
        # L027 / Sanaa 2026-08-10: NEVER form a ratio against the filtered
        # truth's body integral -- that quantity is not a drag (the filter
        # does not commute with the product across a penalised body), and
        # ratios of it against DNS are exactly the 127x/41.5x/2165x
        # figures that were once mis-read as a normalisation bug.  The
        # `fDNS_over_DNS_Cd_mean` number that used to be recorded here is
        # REMOVED rather than left for someone to quote; the two legs stay
        # drawn on their own axes under their own tokens.
        outrec['ratios_against_fdns'] = (
            'DELIBERATELY ABSENT (L027, Sanaa 2026-08-10): the filtered '
            "truth's coarse-chi body integral is a different object from a "
            'drag; no ratio is formed against it. Force ratios live in '
            'ml_closure/nr_force_extract.py against DNS or the coarse '
            'Hou-Li arm.')
        outrec['why_they_differ'] = (
            'the filter does not commute with the product: '
            'INT chi_bar u_bar dA != INT G[chi u] dA = INT chi u dA. '
            'Both legs are real; they are different objects, and each is '
            'drawn on its own axes under the token of the field it came '
            'from (L010).')
    return outrec


# ------------------------------------------------------------------ B8
def b8(member, stage, out):
    """B8 -- the realised SGS transfer budget, TRUTH side, from the stored
    product's own `pi_ff` (no twin, no rerun; one data pass).

    Population `m_train`: these are MODEL-vs-TRUTH quantities, so
    CONVENTIONS 2 row 1 applies.  The fields are valid-zeroed BEFORE the
    transform, the same window on both legs (L013).  Signed quantities are
    drawn on a LINEAR y axis (CONVENTIONS 11) -- the sign is the physics.
    """
    p = os.path.join(stage, 'pi_cospectra_%s.npz' % member)
    if not os.path.exists(p):
        return {'drawn': False, 'why': 'no pi_cospectra_%s.npz' % member}
    z = np.load(p, allow_pickle=True)
    r = json.load(open(os.path.join(stage,
                                    'pi_cospectra_%s.json' % member)))
    Ts = r['geometry']['T_shed']
    t = np.asarray(z['truth_t'], float)
    m = t >= C.G['t_start']
    x = (t[m] - C.G['t_start']) / Ts
    rows = [(np.asarray(z['truth_rmsPi_star'], float)[m],
             r'$\left[\langle \Pi^{2}\rangle\right]^{1/2}$'),
            (np.asarray(z['truth_omPi_star'], float)[m],
             r'$\langle \bar\omega\,\Pi\rangle$'),
            (np.asarray(z['truth_negpsiPi_star'], float)[m],
             r'$-\langle \bar\psi\,\Pi\rangle$')]
    fig, ax = plt.subplots(1, 3, figsize=(15.0, 4.3))
    for b, (y, lab) in zip(ax, rows):
        b.axhline(0.0, color='#888888', lw=0.9)
        b.plot(x, y, color=C.COL[C.TRUTH], lw=1.6, label=C.DISP(C.TRUTH))
        b.set_xlabel(r'$(t-t_0)/T_{\mathrm{shed}}$')
        b.set_ylabel(lab)
        b.grid(alpha=0.22)
    ax[0].legend(fontsize=9)
    fig.tight_layout()
    C.save(fig, os.path.join(out, 'B8_sgs_transfer_budget_consistency.png'))

    # the co-spectra, time-averaged over the same window
    k = np.asarray(z['k_index'], float)
    TZ = np.asarray(z['truth_TZ'], float)[m].mean(axis=0)
    TE = np.asarray(z['truth_TE'], float)[m].mean(axis=0)
    fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.4))
    for b, y, lab in ((ax[0], TZ,
                       r'$T_Z(k)=\sum_{|k|}\mathrm{Re}\,'
                       r'\overline{\mathcal{F}\{\bar\omega\}}\,'
                       r'\mathcal{F}\{\Pi\}$'),
                      (ax[1], TE,
                       r'$T_E(k)=\sum_{|k|}\mathrm{Re}\,'
                       r'\overline{\mathcal{F}\{-\bar\psi\}}\,'
                       r'\mathcal{F}\{\Pi\}$')):
        b.axhline(0.0, color='#888888', lw=0.9)
        b.plot(k, y, color=C.COL[C.TRUTH], lw=1.6, label=C.DISP(C.TRUTH))
        b.set_xscale('symlog', linthresh=4.0)
        b.set_xlabel(r'$k$')
        b.set_ylabel(lab, fontsize=10.0)
        b.grid(alpha=0.22)
    ax[0].legend(fontsize=9)
    fig.tight_layout()
    C.save(fig, os.path.join(out, 'B8_pi_cospectra.png'))

    # L024: x is TIME in T_shed units; the recorded at-3-T_shed sample goes
    # through the tolerance-guarded selector (fr_core.HORIZON_TOL_TS, the
    # same horizon tolerance the field panels use).
    import sys as _sys
    from pathlib import Path as _P
    _ml = str(_P(__file__).resolve().parents[2] / 'ml_closure')
    if _ml not in _sys.path:
        _sys.path.insert(0, _ml)
    import metrics as _M
    j, _, _ = _M.nearest_frame(x, 3.0, tol=C.HORIZON_TOL_TS,
                               where='pp_c2c4 B8 at_3Tshed')
    return {'drawn': True, 'leg': C.TRUTH,
            'population': r['population_primary'],
            'm_train_px': r['m_train_px'], 'm_rig_px': r['m_rig_px'],
            'window': [float(t[m][0]), float(t[m][-1])],
            'n_frames': int(m.sum()),
            'parseval_TZ_rel': r['parseval_TZ']['rel'],
            'parseval_TE_rel': r['parseval_TE']['rel'],
            'mean_rmsPi_star': float(rows[0][0].mean()),
            'mean_omPi_star': float(rows[1][0].mean()),
            'mean_negpsiPi_star': float(rows[2][0].mean()),
            'at_3Tshed': {lab: float(y[j]) for y, lab in rows},
            'TZ_ksum': float(TZ.sum()), 'TE_ksum': float(TE.sum())}


def build(member, stage, root):
    C.configure(member)
    C.style()
    # register the member's OWN C_s for the SMAG display label (Sanaa
    # 2026-08-12; L002): read from the SMAG bundle's recorded run meta,
    # the same source fr_core.Case uses.  This module runs as its own
    # process (deliver_set06 subprocess), so the registration cannot be
    # inherited from another loader.
    import arm_palette as _AP
    _z = np.load(C.bundle('SMAG'), allow_pickle=True)
    _sm = (json.loads(str(_z['meta_json'])).get('smagorinsky') or {})
    assert 'C_s' in _sm, ('%s: SMAG bundle meta carries no smagorinsky.C_s'
                          % member)
    _AP.set_smag_cs(_sm['C_s'], source=str(_z['run_dir']))
    out = os.path.join(root, KEY[member], '06_ABCD_battery')
    return {'member': member,
            'C2': c2(member, stage, out),
            'C4': c4(member, stage, out),
            'B8': b8(member, stage, out)}


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--root',
                    default=r'C:\Users\mouza\Downloads'
                            r'\Final_rollout_constant_results')
    ap.add_argument('--member', nargs='*',
                    default=list(KEY))
    a = ap.parse_args()
    print(json.dumps([build(m, a.stage, a.root) for m in a.member],
                     indent=1, default=float))
