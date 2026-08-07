"""nr_ref_compare.py -- matched-time comparison of coarse reference runs.

Reads the run dirs' own fields.npz (Z_valid, E_valid at the field-dump
cadence) and progress.csv (corr / rel vs the stored truth frame) and
prints them on the COMMON time axis, so grid-scale-sink conventions are
compared like-for-like.

L018 gate: a run whose status.json is not PASS is reported and SKIPPED --
never plotted or tabulated from possibly-poisoned fields.
Population: whatever each run recorded, which is the rig valid mask for
all of them (asserted equal across runs before anything is compared).

Usage: nr_ref_compare.py --member <dir> --runs NAME=DIR [NAME=DIR ...]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--member', required=True)
    p.add_argument('--runs', nargs='+', required=True,
                   help='LABEL=subdir pairs')
    p.add_argument('--n-rows', type=int, default=12)
    p.add_argument('--out', default=None)
    return p.parse_args()


def main():
    args = parse_args()
    member = Path(args.member)
    runs, skipped = {}, {}
    for spec in args.runs:
        label, sub = spec.split('=', 1)
        d = member / sub
        st = json.loads((d / 'status.json').read_text())
        if st['gate'] != 'PASS':
            skipped[label] = st['gate']
            continue
        z = np.load(d / 'fields.npz', allow_pickle=True)
        rows = list(csv.DictReader(open(d / 'progress.csv')))
        runs[label] = dict(
            t=np.asarray(z['t'], float), Zv=np.asarray(z['Z_valid'], float),
            Ev=np.asarray(z['E_valid'], float), valid=np.asarray(z['valid']),
            meta=json.loads((d / 'meta.json').read_text()),
            ct=np.asarray([float(r['t']) for r in rows]),
            corr=np.asarray([float(r['corr']) for r in rows]),
            rel=np.asarray([float(r['rel']) for r in rows]),
            zb=np.asarray([float(r['zb_k240_nyq']) for r in rows]))
    assert runs, 'no run passed the L018 gate'
    labels = list(runs)
    ref = runs[labels[0]]
    for L in labels[1:]:
        assert np.array_equal(runs[L]['valid'], ref['valid']), (
            f'{L} has a different valid population -- refusing to compare')
        assert abs(runs[L]['meta']['t_start'] - ref['meta']['t_start']) < 1e-9, \
            f'{L} starts at a different t_start -- not comparable'
    print(f'member={member.name}  t_start={ref["meta"]["t_start"]}  '
          f'valid_px={int(ref["valid"].sum())}  arms={labels}')
    for L in labels:
        m = runs[L]['meta']
        print(f'  {L:16s} jac_dealias={m.get("jacobian_dealiased")} '
              f'houli={bool(m.get("houli"))} periods={m["periods"]} '
              f'Z_valid(0)={runs[L]["Zv"][0]:.4g} '
              f'Z_valid(end)={runs[L]["Zv"][-1]:.4g}')
    if skipped:
        print(f'  SKIPPED (L018 gate not PASS): {skipped}')

    tt = ref['t']
    for L in labels[1:]:
        n = min(len(tt), len(runs[L]['t']))
        assert np.allclose(tt[:n], runs[L]['t'][:n], atol=1e-9), \
            f'{L} field-dump times differ'
    idx = np.linspace(0, len(tt) - 1, args.n_rows).astype(int)
    hdr = f'{"t":>8s} ' + ' '.join(f'{"Zv_" + L:>14s}' for L in labels)
    print('\nZ_valid (valid-mask mean omega^2) at matched dump times')
    print(hdr)
    for i in idx:
        print(f'{tt[i]:8.2f} ' + ' '.join(
            f'{runs[L]["Zv"][i]:14.4g}' if i < len(runs[L]['Zv']) else
            f'{"-":>14s}' for L in labels))

    ct = ref['ct']
    jdx = np.linspace(0, len(ct) - 1, args.n_rows).astype(int)
    print('\ncorr vs stored truth (rel in parentheses) at matched frames')
    print(f'{"t":>8s} ' + ' '.join(f'{L:>22s}' for L in labels))
    for j in jdx:
        cells = []
        for L in labels:
            if j < len(runs[L]['corr']):
                cells.append(f'{runs[L]["corr"][j]:9.4f} '
                             f'({runs[L]["rel"][j]:10.4g})')
            else:
                cells.append(f'{"-":>22s}')
        print(f'{ct[j]:8.2f} ' + ' '.join(cells))

    print('\nzb_k240_nyq (top-band enstrophy ratio arm/truth)')
    print(f'{"t":>8s} ' + ' '.join(f'{L:>14s}' for L in labels))
    for j in jdx:
        print(f'{ct[j]:8.2f} ' + ' '.join(
            f'{runs[L]["zb"][j]:14.4g}' if j < len(runs[L]['zb'])
            else f'{"-":>14s}' for L in labels))

    if args.out:
        summary = {L: dict(
            jacobian_dealiased=runs[L]['meta'].get('jacobian_dealiased'),
            houli=bool(runs[L]['meta'].get('houli')),
            t=list(map(float, runs[L]['t'])),
            Z_valid=list(map(float, runs[L]['Zv'])),
            corr_t=list(map(float, runs[L]['ct'])),
            corr=list(map(float, runs[L]['corr'])),
            rel=list(map(float, runs[L]['rel']))) for L in labels}
        Path(args.out).write_text(json.dumps(
            dict(member=member.name, t_start=ref['meta']['t_start'],
                 valid_px=int(ref['valid'].sum()), skipped=skipped,
                 arms=summary), indent=1))
        print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
