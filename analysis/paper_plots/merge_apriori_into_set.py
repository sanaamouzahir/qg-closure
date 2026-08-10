"""merge_apriori_into_set.py -- fold a rendered A-PRIORI set into a figure
folder whose other figures come from a rollout.

WHY THIS TOOL EXISTS.  The A battery (protocol 3.1) and the B/C/D batteries
(3.2-3.4) answer different questions and are therefore produced from
different sources: A1-A6 need the closure and the reference evaluated on the
SAME state (an offline evaluation on held-out truth frames), while B/C/D need
a trajectory.  One `make_paper_plots` invocation cannot produce both, and
running it twice into the same folder would have the second run overwrite the
first's `_manifest.csv`, `README_POPULATIONS.md` and `SOURCE_RECORD.json`.

So the A set is rendered on its own and merged here: the figures are copied,
the manifest rows are replaced BY PROTOCOL FUNCTION (never appended blindly,
so a rerun is idempotent), and the a-priori source record is written beside
the rollout one rather than over it.  Every merged row keeps the identifier
columns of the source it actually came from, so the folder never claims one
provenance for two different measurements.

    python merge_apriori_into_set.py --staged <dir> --target <dir> \
        --note "one line for README_POPULATIONS"
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import pp_style as S


def read_manifest(p):
    with open(p, newline='', encoding='utf-8') as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames), list(rd)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--staged', required=True)
    ap.add_argument('--target', required=True)
    ap.add_argument('--note', default='')
    args = ap.parse_args(argv)

    staged, target = Path(args.staged), Path(args.target)
    if not (staged / '_manifest.csv').exists():
        raise SystemExit(f'{staged}: no _manifest.csv -- nothing to merge')
    target.mkdir(parents=True, exist_ok=True)

    sfields, srows = read_manifest(staged / '_manifest.csv')
    copied = []
    for r in srows:
        for col in ('figure', 'vector figure'):
            nm = (r.get(col) or '').strip()
            if nm and (staged / nm).exists():
                shutil.copy2(staged / nm, target / nm)
                copied.append(nm)

    tman = target / '_manifest.csv'
    if tman.exists():
        tfields, trows = read_manifest(tman)
        if tfields != sfields:
            raise SystemExit('manifest columns differ between the staged set '
                             'and the target set; refusing to merge two '
                             'different schemas into one table')
        by_fn = {r['function']: i for i, r in enumerate(trows)}
        for r in srows:
            k = r['function']
            if k in by_fn:
                trows[by_fn[k]] = r
            else:
                trows.append(r)
    else:
        tfields, trows = sfields, list(srows)
    with open(tman, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=tfields)
        w.writeheader()
        for r in trows:
            w.writerow(r)

    src = json.loads((staged / 'SOURCE_RECORD.json').read_text('utf-8'))
    src['applies_to'] = sorted({r['function'] for r in srows})
    (target / 'SOURCE_RECORD_APRIORI.json').write_text(
        json.dumps(src, indent=2, sort_keys=True), encoding='utf-8')

    # README_POPULATIONS: replace the a-priori block if one is already there,
    # so repeated merges do not stack copies of it.
    rp = target / 'README_POPULATIONS.md'
    marker = '\n## A PRIORI SET (figures A1-A6) -- separate source\n'
    block = [marker]
    if args.note:
        block.append(args.note.strip() + '\n')
    block.append(f"\nsource record: `SOURCE_RECORD_APRIORI.json`\n\n")
    sr = (staged / 'README_POPULATIONS.md').read_text('utf-8')
    keep = sr.split('## fig_A1', 1)
    block.append('## fig_A1' + keep[1] if len(keep) > 1 else sr)
    txt = rp.read_text('utf-8') if rp.exists() else ''
    txt = txt.split(marker)[0] + ''.join(block)
    rp.write_text(txt, encoding='utf-8')

    hits = []
    for p in sorted(target.glob('*')):
        if p.suffix.lower() not in ('.md', '.csv', '.json'):
            continue
        # SOURCE_RECORD*: identifier fields (paths, shas, digests) by
        # design. SIDECAR.md: the review companion, which exists precisely
        # to discuss which run and which closure produced what, in the
        # project's own vocabulary -- it is not reader-facing figure text
        # and the driver never scanned it either.
        if p.name in ('SOURCE_RECORD.json', 'SOURCE_RECORD_APRIORI.json',
                      'SIDECAR.md'):
            continue
        if p.suffix.lower() == '.csv':
            _f, rows = read_manifest(p)
            for row in rows:
                for k, v in row.items():
                    if k in ('source_directory', 'source_uri',
                             'source_host_path', 'code_sha',
                             'input_digests'):
                        continue
                    for t in S.banned_terms(v):
                        hits.append((p.name, k, t))
            continue
        for i, line in enumerate(p.read_text('utf-8').splitlines(), 1):
            for t in S.banned_terms(line):
                hits.append((p.name, f'line {i}', t))
    if hits:
        print('[H6] BANNED VOCABULARY AFTER MERGE:')
        for a, b, c in hits[:40]:
            print(f'    {a}: {c!r} in {b}')
    else:
        print('[H6] merged sidecars clean')
    print(f'[merge] {len(copied)} files copied, '
          f'{len(srows)} manifest rows merged into {target}')
    return 1 if hits else 0


if __name__ == '__main__':
    sys.exit(main())
