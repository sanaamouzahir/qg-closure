"""Build the final rollout deliverable for one geometry.

    python make_final_rollout.py --member FPC-const

Writes PNGs -- and ONLY PNGs -- under
    C:\\Users\\mouza\\Downloads\\Final_rollout_constant_results\\<key>\\
and returns the whole provenance record as JSON on stdout, which the
caller folds into docs/FINAL_ROLLOUT_PROVENANCE.md.  Nothing but .png
ever reaches the delivery folder: the record is mandatory, its LOCATION
is the thing Sanaa changed.
"""
import argparse
import json
import os
import shutil
import time
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fr_core as C                                            # noqa: E402
import fr_dns as DNSSET                                        # noqa: E402
import fr_fields as FLD                                        # noqa: E402
import fr_sets as S                                            # noqa: E402

OUT_ROOT = r'C:\Users\mouza\Downloads\Final_rollout_constant_results'

SETS = ('01_SMAG', '02_LES', '03_fDNS_vs_DNS', '04_LES-CNN', '05_COMBINED',
        'fieldplots')


def _arm_set(token, out, companions=()):
    """One experiment set: the arm, plus whichever companions its plot
    plan carries.  SMAG carries LES because the no-closure baseline is
    the number that decides whether a closure earned its cost; LES
    carries nothing, it IS the baseline."""
    case = C.Case(token)
    cases = [case] + [C.Case(t) for t in companions]
    rec = {'arms': [c.token for c in cases],
           'runs': {c.token: c.run_dir for c in cases},
           'hosts': {c.token: c.host for c in cases},
           'sgs_mode': {c.token: c.sgs_mode for c in cases},
           'n_stats': {c.token: c.n for c in cases},
           'window': {c.token: [c.t0, c.t1] for c in cases},
           'figures': {}}
    f = rec['figures']
    for v in C.G['vlim_short']:
        nm = 'fields_3Tshed_range%g.png' % v
        f['fields_3Tshed_range%g' % v] = S.fields(case, out, 'short', v, nm)
    if case.has_long():
        h = C.itshed(case.field_t('long'))
        for v in C.G['vlim_long']:
            nm = 'fields_%dTshed_range%g.png' % (h, v)
            f['fields_%dTshed_range%g' % (h, v)] = S.fields(
                case, out, 'long', v, nm)
    # BOTH profile layouts ship (Sanaa 2026-08-07): all stations on one
    # axes, and one subplot per station with the arms drawn together.
    f['profiles'] = S.profiles(cases, out)
    f['profiles_by_station'] = S.profiles_by_station(cases, out)
    # Sanaa 2026-08-07(a): the same two layouts on the FULL FRAME, body and
    # sponge shaded and named rather than removed.  Both populations ship;
    # the m_rig files keep their delivered names.
    S.profiles(cases, out, pop='full')
    S.profiles_by_station(cases, out, pop='full')
    f['spectra'] = S.spectra(cases, out)
    f['colrms'] = S.col_rms(cases, out)
    f['error_spectra_3Tshed'] = S.error_spectra(
        cases, out, 'short', 'error_spectra_3Tshed.png')
    if case.has_long():
        h = C.itshed(case.field_t('long'))
        f['error_spectra_%dTshed' % h] = S.error_spectra(
            cases, out, 'long', 'error_spectra_%dTshed.png' % h)
    tr = S.transfer(case, out, 'short', 'transfer_TZ_3Tshed.png')
    if tr is not None:
        f['transfer_TZ_3Tshed'] = tr
    return rec


def _reset(d):
    """Delete a set directory and WAIT until the entry is really gone.

    On Windows `rmtree` only marks the directory for deletion; the entry
    lingers while any handle is open, `makedirs(exist_ok=True)` then
    reports success on it and the next `open()` inside raises ENOENT.
    That silently emptied four delivered sets on 2026-08-07, so the
    deletion is now confirmed before anything is written."""
    if not os.path.isdir(d):
        return
    shutil.rmtree(d, ignore_errors=True)
    for _ in range(50):
        if not os.path.exists(d):
            return
        time.sleep(0.1)
        shutil.rmtree(d, ignore_errors=True)
    raise OSError('could not clear %s' % d)


def main(member, only=None, out_root=None):
    """`only` names the sets to (re)build; None means the whole tree.

    A partial build clears ONLY the subdirectories it is about to write,
    never the root -- rebuilding one set must not delete four delivered
    ones.  The PNG-only delivery check still walks the whole tree either
    way, so a stray file anywhere is caught by any run.
    """
    want = set(only) if only else set(SETS)
    bad = want - set(SETS)
    assert not bad, 'unknown set(s) %s; known: %s' % (sorted(bad), SETS)
    g = C.configure(member)
    C.style()
    root = os.path.join(out_root or OUT_ROOT, g['key'])
    if only:
        for s in sorted(want):
            _reset(os.path.join(root, s))
    elif os.path.isdir(root):
        _reset(root)
    os.makedirs(root, exist_ok=True)
    rec = {'member': member, 'geometry': {k: v for k, v in g.items()},
           'sets_built': sorted(want),
           'partial_build': bool(only),
           'populations': {'m_rig': int(C.M_RIG.sum()),
                           # None = the mask producer's documented absent
                           # case (checkpoint unreachable); the reason is
                           # in geometry.m_train_absent and every m_train
                           # figure is withheld with the gap recorded.
                           'm_train': (None if C.M_TRAIN is None
                                       else int(C.M_TRAIN.sum()))},
           # CONVENTIONS 1b: the profile population is off the canvas, so
           # it lives here -- per station, with the measured fluid extent
           # that says whether a curve ends at the grid or at a mask.
           'profile_population': C.profile_provenance(),
           'sets': {}, 'gaps': []}

    if '01_SMAG' in want:
        rec['sets']['01_SMAG'] = _arm_set(
            'SMAG', os.path.join(root, '01_SMAG'), companions=('LES',))
    if '02_LES' in want:
        rec['sets']['02_LES'] = _arm_set('LES', os.path.join(root, '02_LES'))
    if '04_LES-CNN' in want:
        rec['sets']['04_LES-CNN'] = _arm_set(
            'LES-CNN', os.path.join(root, '04_LES-CNN'), companions=('LES',))

    if '03_fDNS_vs_DNS' in want:
        if DNSSET.available(member):
            rec['sets']['03_fDNS_vs_DNS'] = DNSSET.build(
                os.path.join(root, '03_fDNS_vs_DNS'))
        else:
            rec['gaps'].append(
                '03_fDNS_vs_DNS: no fine 2048^2 column staging exists for '
                '%s, so this set is not buildable. No substitute is drawn.'
                % member)

    if 'fieldplots' in want:
        rec['sets']['fieldplots'] = FLD.build(os.path.join(root,
                                                           'fieldplots'))
    rec['wrap_strip'] = C.WRAP_REC
    # DISPLAY ONLY -- the upstream reflection band on FPC-telS-A.  Recorded
    # here because CONVENTIONS 1b keeps it off the canvas, and because a
    # display mask that is not written down reads as missing flow.
    rec['reflection_display_mask'] = C.REFLECT_REC
    # The feature Sanaa saw UNDER the cylinder: located, measured, and
    # deliberately NOT zeroed.  Recorded on the same footing as the masks
    # that ARE applied, because a decision not to mask has to be auditable
    # too -- otherwise "no entry" and "we never looked" read the same.
    rec['subbody_feature'] = C.SUBBODY_REC
    # DISPLAY ONLY -- the wall band on a wall-mounted body (cape).  This one
    # is COSMETIC CONTAINMENT OF A KNOWN ARM DEFECT, not a fix: the delivered
    # metrics of this member are scored on m_rig, which still contains those
    # rows, so every cape rho / eps / amplitude in this record contains the
    # defect.  The sensitivity is recorded beside it.
    rec['wall_band_display_mask'] = C.WALL_REC
    # A wall-mounted member must never be DELIVERED with the band drawn
    # while the sgs_brink defect stands.  The rule is derived from the
    # member's own chi map, so `FPCape-const_short` -- the OOD counterpart
    # running the SAME sgs_brink arm (mseas 1851165, NR_SGSBRINK_33P) --
    # trips this the moment it is registered, with no edit here.
    assert not (C.WALL_ROWS is not None and not C.WALL_DISPLAY_MASK), (
        '%s has a wall-mounted body but WALL_DISPLAY_MASK is off; the '
        'sgs_brink wall sheet would be delivered drawn' % member)

    # ------------------------------------------------------- combined
    if '05_COMBINED' not in want:
        return _finish(rec, root)
    out = os.path.join(root, '05_COMBINED')
    cases = [C.Case(t) for t in ('LES', 'SMAG', 'LES-CNN')]
    cb = {'arms': [c.token for c in cases], 'figures': {},
          # WHICH fDNS record is drawn, and what the undrawn rig's window
          # would have given -- one curve on the canvas, both on the record
          'truth': C.truth_provenance(cases)}
    cb['figures']['profiles'] = S.profiles(cases, out)
    cb['figures']['profiles_by_station'] = S.profiles_by_station(cases, out)
    S.profiles(cases, out, pop='full')
    S.profiles_by_station(cases, out, pop='full')
    cb['figures']['spectra'] = S.spectra(cases, out)
    cb['figures']['colrms'] = S.col_rms(cases, out)
    cb['figures']['error_spectra_3Tshed'] = S.error_spectra(
        cases, out, 'short', 'error_spectra_3Tshed.png')
    for v in C.G['vlim_short']:
        cb['figures']['fields_3Tshed_range%g' % v] = S.fields_row(
            cases, out, 'short', v, 'fields_3Tshed_range%g.png' % v)
    # the long horizon differs between arms on some members, so the row is
    # drawn only from the arms that actually share the frame; which ones
    # did is recorded rather than assumed
    long_ok = [c for c in cases if c.has_long()]
    if long_ok:
        h = C.itshed(long_ok[0].field_t('long'))
        for v in C.G['vlim_long']:
            cb['figures']['fields_%dTshed_range%g' % (h, v)] = S.fields_row(
                long_ok, out, 'long', v,
                'fields_%dTshed_range%g.png' % (h, v))
        cb['figures']['error_spectra_%dTshed' % h] = S.error_spectra(
            long_ok, out, 'long', 'error_spectra_%dTshed.png' % h)
    rec['sets']['05_COMBINED'] = cb
    return _finish(rec, root)


def _favorites(rec, root):
    """`favorite_plots/` for THIS case, built as part of the delivery.

    Sanaa's standing rule of 2026-08-10: EVERY case gets this folder, in
    the layout and naming of her own curation, and it is built by default
    rather than reapplied by hand.  So it lives on the delivery path here
    instead of in a separate script anyone can forget to run.

    It is a pure COPY step over figures this build already wrote, so the
    folder can never disagree with the set it came from.  A partial build
    (`--only`) will legitimately be missing sources; that is reported into
    the record, never raised -- refusing to finish a partial build because
    a favourite is absent would be worse than saying so.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', 'paper_plots'))
    import make_favorite_plots as FAV                          # noqa: E402
    case = os.path.basename(root)
    try:
        dst, copied, missing, second = FAV.build_fpc_cst(
            case, os.path.dirname(root),
            # a member without a ruled VLIM entry ships the CONVENTIONS 3a
            # ~1% pick fr_core measured on its own stored fDNS (vlim_pick
            # is set only on such members)
            vlim=C.G.get('vlim_pick'))
    except Exception as e:                    # never fail the delivery on it
        rec['favorite_plots'] = dict(built=False, error=repr(e))
        return
    rec['favorite_plots'] = dict(
        built=True, layout='Fpc_cst', path=dst, n=len(copied),
        copied=copied, missing=missing,
        second_order_slots=second,
        rule='priori/ + posteriori/{,field_plots,mean_stats}; her filenames '
             'verbatim including the A_posterioi_/A_posterioir_ spellings; a '
             'missing source leaves the slot ABSENT, never substituted from '
             'another member; field-row range is the CONVENTIONS 3a ~1% pick '
             'for that member, recorded per copy.')


def _finish(rec, root):
    """Delivery check, then the provenance record on stdout."""
    _favorites(rec, root)
    bad = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if not fn.lower().endswith('.png'):
                bad.append(os.path.join(dirpath, fn))
    assert not bad, 'NON-PNG IN THE DELIVERY FOLDER: %s' % bad
    rec['png_count'] = sum(len(f) for _, _, f in os.walk(root))
    print(json.dumps(rec, indent=1, default=float))
    return rec


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True)
    ap.add_argument('--only', nargs='*', default=None,
                    help='rebuild only these sets (default: the whole tree)')
    ap.add_argument('--out', default=None,
                    help='delivery ROOT (the member key is appended). '
                         'Default is the constant-member folder; the OOD '
                         'members go to '
                         'Final_rollout_constant_results_OOD_cases.')
    a = ap.parse_args()
    main(a.member, only=a.only, out_root=a.out)
