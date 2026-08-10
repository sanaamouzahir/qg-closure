"""make_paper_plots.py -- render the whole paper evaluation suite.

Run FROM this directory (flat sibling imports, repo rule 2).

    # Phase 1: conventions demo on synthetic fields
    python make_paper_plots.py --mock --out "C:/Users/mouza/Downloads/Plots_for_paper"

    # Phase 2: THE R-ARM VERIFICATION ROLLOUT -- one command, whole suite
    python make_paper_plots.py         --rarm  /path/to/<member>/NR_perfect_long         --rarm-grid /path/to/<member>/NR_perfect_128         --rarm-grid /path/to/<member>/NR_perfect_512         --label "R-arm verification, FPC-const, 256^2"         --out "C:/Users/mouza/Downloads/Plots_for_paper_R_arm"

    (--rarm-grid is optional and only feeds B10; with none given B10
    renders its gap card.  Everything else needs only --rarm.)

    # Phase 2b: the older tandem multi-arm layout
    python make_paper_plots.py \
        --arm raw=/path/e4_fpc_const_raw \
        --arm none=/path/e4_fpc_const_none \
        --arm twin=/path/e4_twin_fpc_const \
        --arm twin_coarse=/path/e4_coarse_twin_fpc_const \
        --mask /path/valid_region_fpc_const.npz \
        --ref-arm raw --label "e4 FPC-const true-closure (raw)" \
        --out "C:/Users/mouza/Downloads/Plots_for_paper_true_closure_injected"

    # ANY ENSEMBLE MEMBER (H1, Sanaa 2026-08-06). --member names it; the
    # geometry, stations, domain size, U and D all come from the run, so
    # the same command serves FPC-const, FPC-ou, FPCape-*, FPSub-* ...
    python make_paper_plots.py --rarm /path/FPC-ou/NR_perfect_long \
        --member FPC-ou --out /path/Plots_FPC_ou

    # C1 overlays one curve per member; extra members are tracking-only
    # reads (progress.csv or stat_times/err_rel), so this is cheap.
    python make_paper_plots.py --rarm /path/FPC-const/NR_perfect_long \
        --member FPC-const \
        --member-run FPC-ou=/path/FPC-ou/NR_perfect_long \
        --member-run FPC-ramp=/path/FPC-ramp/NR_perfect_long \
        --out /path/Plots_ensemble

Every figure is produced by the SAME function in both modes; the only
difference is where the Case comes from.  That is the point of the mock: it
certifies the code path that later renders results.

Conventions live in pp_style.py and nowhere else: G1-G7 (2026-08-05) and
H1-H5 (2026-08-06).  A figure that needs a new convention adds it THERE.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import traceback
from pathlib import Path

import pp_style as S
import pp_data as D
import pp_apriori as A
import pp_posteriori as B
import pp_timeresolved as C
import pp_practicality as P

SUITE = [
    ('3.1 bullet 1  closure-term profiles at wake stations', A.fig_A1),
    ('3.1 bullet 2  SGS dissipation + backscatter profiles', A.fig_A2),
    ('3.1 bullet 3  shear-layer sign diagnostic', A.fig_A3),
    ('3.1 bullet 4  a-priori correlation table', A.fig_A4),
    ('3.1 bullet 5  predicted-vs-true 1:1 scatter', A.fig_A5),
    ('3.1 bullet 6  transfer spectra T_Z, T_E + lobe ratios', A.fig_A6),
    ('3.1 bullet 7  robustness to input noise', A.fig_A7),
    ('3.1 bullet 8  overfitting check', A.fig_A8),
    ('3.2 bullet 1  master statistics table', B.fig_B1),
    ('3.2 bullet 2  mean streamwise-velocity profiles', B.fig_B2),
    ('3.2 bullet 2b mean streamwise-velocity, all stations on one axes',
     B.fig_B2s),
    ('3.2 bullet 3  rms velocity fluctuation profiles', B.fig_B3),
    ('3.2 bullet 3b velocity fluctuation, all stations on one axes',
     B.fig_B3s),
    ('3.2 bullet 4  resolved Reynolds-stress profiles', B.fig_B4),
    ('3.2 bullet 4b Reynolds stress, all stations on one axes', B.fig_B4s),
    ('3.2 bullet 5  1:1 scatter of time-averaged fields', B.fig_B5),
    ('3.2 bullet 5b 1:1 scatter, single model, quantity on both axes',
     B.fig_B5m),
    ('3.2 bullet 6  l1-error maps + integrated error', B.fig_B6),
    ('3.2 bullet 7  energy and enstrophy spectra', B.fig_B7),
    ('3.2 bullet 8  a-posteriori SGS-term consistency', B.fig_B8),
    ('3.2 bullet 9  instantaneous vorticity contours', B.fig_B9),
    ('3.2 bullet 10 grid-resolution study', B.fig_B10),
    ('3.2 bullet 11 stability / clipping / band report', B.fig_B11),
    ('3.2 bullet 11b band enstrophy ratio, one panel per band',
     B.fig_B11b),
    ('3.3 bullet 1  normalised L2(t) + twin overlay', C.fig_C1),
    ('3.3 bullet 2  single-probe time series', C.fig_C2),
    ('3.3 bullet 3  corr(t) full-band / banded / anomaly', C.fig_C3),
    ('3.3 bullet 3b corr(t) full band, one axes, every model', C.fig_C3a),
    ('3.3 bullet 4  C_D(t), C_L(t), Strouhal', C.fig_C4),
    ('3.3 bullet 5  pre-registered expectation register', C.fig_C5),
    ('3.4 bullet 1  cost table', P.fig_D1),
    ('3.4 bullet 3  generalisation protocol matrix', P.fig_D2),
]


def source_record(case, args):
    """The literal, machine-checkable identity of the data behind this set.

    The canvas carries a paper-facing display label (pp_style.DISPLAY_LABEL);
    traceability lives HERE, in identifier fields: the run directory as it
    exists on disk, the host path it was produced at, the averaged window,
    the recorded code sha and the digests of every file read. These are
    identifiers, not descriptive language."""
    meta = dict(getattr(case, 'meta', {}) or {})
    run = Path(args.rarm) if args.rarm else None
    digests = {}

    def _sha(p):
        h = hashlib.sha256()
        with open(p, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b''):
                h.update(chunk)
        return h.hexdigest()

    if run and run.is_dir():
        for p in sorted(run.iterdir()):
            if p.is_file() and p.stat().st_size < 2e9:
                digests[p.name] = _sha(p)
    if args.apriori_bundle:
        b = Path(args.apriori_bundle)
        digests[b.name] = _sha(b)
    t0 = meta.get('t0_stats')
    T = meta.get('T_shed')
    n = meta.get('n_stats')
    every = meta.get('stats_every')
    dt = meta.get('dt')
    t_end = (float(t0) + (float(n) - 1) * float(every) * float(dt)
             if None not in (t0, n, every, dt) else None)
    tw = meta.get('t_window')
    window = (f'{tw[0]} to {tw[1]}' if tw and len(tw) == 2
              else (f'{t0} to {t_end}' if t_end is not None else ''))
    return {
        # Record the single-model display name ONLY when a caller set one.
        # Emitting the module default here made a figure set that never
        # used the single-model slot look as though it carried that
        # closure -- the same trap the slot itself now refuses (L014).
        'display_label': (S.DISPLAY_LABEL if S._DISPLAY_LABEL_SET else None),
        'model_labels': sorted({S.label_for(a)
                                for a in getattr(case, 'arms', {})}),
        'member': S.member_of(case) or args.member,
        'source_directory': ((args.source_uri or '').rstrip('/').split('/')[-1]
                             or (run.name if run else '')
                             or (Path(args.apriori_bundle).name
                                 if args.apriori_bundle else '')),
        'source_uri': args.source_uri,
        'source_host_path': str(meta.get('member', '')),
        'local_staged_path': str(run) if run else str(args.apriori_bundle
                                                     or ''),
        'shedding_periods_averaged': meta.get('periods'),
        'shedding_periods_declared': meta.get('periods_declared'),
        'time_window': window,
        't_start_run': meta.get('t_start'),
        'T_shed': T, 'dt': dt, 'n_steps': meta.get('n_steps'),
        'n_stats_frames': n, 'stats_every': every,
        'coarse_grid': case.Nc, 'domain_L': case.L_dom,
        'recorder_version': meta.get('recorder_version'),
        'metric_version': meta.get('metric_version'),
        # WHICH CLOSURE THE RUN ACTUALLY INJECTED (added 2026-08-07).
        # The rig writes it as meta['sgs_mode']; runs produced before that
        # field existed record null here, and null means UNRECORDED, never
        # "the default" -- a figure set built on such a run has to have its
        # arm established from the job that produced it and stated in the
        # sidecar. Do not infer it from code_sha: that field carried the
        # launcher's default string, which happened to be a mode name too.
        'closure_arm_recorded': meta.get('sgs_mode'),
        'code_sha': meta.get('code_sha'),
        'source_code_hashes': meta.get('hashes'),
        'input_digests': json.dumps(digests, sort_keys=True),
    }


def scrub_sidecars(out, exempt_fields=()):
    """H6 machine check on everything the driver writes.

    Identifier fields listed in `exempt_fields` (a source path, a recorded
    sha, a digest) are provenance and are skipped BY NAME -- never by
    weakening the pattern. Returns a list of (file, context, term)."""
    hits = []
    for p in sorted(Path(out).glob('*')):
        if p.suffix.lower() not in ('.md', '.csv', '.json', '.txt'):
            continue
        if p.suffix.lower() == '.csv':
            with open(p, newline='', encoding='utf-8') as f:
                rd = csv.DictReader(f)
                for row in rd:
                    for k, v in row.items():
                        if k in exempt_fields:
                            continue
                        for t in S.banned_terms(v):
                            hits.append((p.name, f'{k}: {str(v)[:70]}', t))
            continue
        if p.suffix.lower() == '.json':
            obj = json.loads(p.read_text(encoding='utf-8'))
            for k, v in (obj.items() if isinstance(obj, dict) else []):
                if k in exempt_fields:
                    continue
                for t in S.banned_terms(json.dumps(v)):
                    hits.append((p.name, f'{k}: {str(v)[:70]}', t))
            continue
        for i, line in enumerate(p.read_text(encoding='utf-8').splitlines(), 1):
            for t in S.banned_terms(line):
                hits.append((p.name, f'line {i}: {line[:70]}', t))
    return hits


# Identifier fields exempt from the H6 vocabulary scrub: each is a literal
# path, sha or digest recorded for traceability, never descriptive language.
EXEMPT_FIELDS = ('source_directory', 'source_uri', 'source_host_path',
                 'local_staged_path', 'code_sha', 'input_digests',
                 'source_code_hashes', 'recorder_version',
                 'closure_arm_recorded')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mock', action='store_true',
                    help='render the suite on synthetic fields')
    ap.add_argument('--mock-n', type=int, default=256)
    ap.add_argument('--arm', action='append', default=[],
                    metavar='NAME=DIR',
                    help='repeatable: arm name = run directory')
    ap.add_argument('--mask', default=None,
                    help='npz with the PRODUCTION valid/region masks')
    ap.add_argument('--rarm', default=None, metavar='RUN_DIR',
                    help='R-ARM verification rollout directory '
                         '(nr_perfect_run.py output: stats.npz, '
                         'joint_hist.npz, probes.npz, snapshots.npz, '
                         'forces.csv, meta.json). Renders the WHOLE suite '
                         'including A1/A2/A5/A6/B4/B9/B10/C2/D1.')
    ap.add_argument('--apriori-bundle', default=None, metavar='BUNDLE_NPZ',
                    help='a-priori bundle (ml_closure/nr_apriori_bundle.py '
                         'output): the deployed checkpoint evaluated on '
                         'HELD-OUT TRUTH frames against the training '
                         "pipeline's own target. Renders the 3.1 battery "
                         '(A1-A6). No rollout is involved -- a rollout arm '
                         'cannot supply an a-priori comparison.')
    ap.add_argument('--rarm-grid', action='append', default=[],
                    metavar='RUN_DIR',
                    help='repeatable: additional coarse-resolution R-arm '
                         'runs for the B10 grid study (physical-k overlay)')
    ap.add_argument('--ref-arm', default='raw')
    ap.add_argument('--label', default='',
                    help='free-text case label; recorded, never drawn')
    # H6: THE display label -- the single name under which this run's
    # closure appears in every title, legend, model-subplot label and table
    # row. Defined once (pp_style.DISPLAY_LABEL) and overridable here.
    # NO DEFAULT (2026-08-07). A default here is what let a run be captioned
    # under a closure it did not inject: argparse filled the field, the style
    # module accepted it, and nothing anywhere could tell "the caller said so"
    # from "nobody said anything". A run that carries a single-model arm must
    # now name it, or pp_style raises. Runs whose arms are the four named
    # paper ones never touch this.
    ap.add_argument('--display-label', default='',
                    help="name shown on the figures for this run's closure "
                         '(REQUIRED for a run carrying a single-model arm, '
                         'e.g. --display-label "LES-SGS"; the four named '
                         'paper arms do not need it)')
    # H1 (Sanaa 2026-08-06): EVERY script takes ANY ensemble member. The
    # member is a NAME carried onto the figures and into the manifest --
    # no code path branches on it, and none of the geometry, stations,
    # domain size or scaling constants is hard-coded to a particular one.
    ap.add_argument('--member', default='',
                    help='ensemble member name for this case (e.g. FPC-const, '
                         'FPC-ou, FPCape-const, FPSub-...). Read from the '
                         "run's own meta when omitted.")
    ap.add_argument('--member-run', action='append', default=[],
                    metavar='MEMBER=RUN_DIR',
                    help='repeatable: additional members, overlaid as one '
                         'curve each on the C1 tracking figure. Bare RUN_DIR '
                         'is accepted and the name is read from the run.')
    ap.add_argument('--stations', default='',
                    help='comma-separated x/D wake stations for the profile '
                         'figures; default = the reference-paper stations '
                         'the run itself records.')
    ap.add_argument('--L-dom', type=float, default=None,
                    help='domain size; default 8*pi')
    ap.add_argument('--source-uri', default='',
                    help='the run directory as it exists on the machine that '
                         'produced it (recorded verbatim as an identifier '
                         'for traceability; never drawn on a figure)')
    ap.add_argument('--dns-fdns', default=None, metavar='STAGED_NPZ',
                    help='staged DNS/fDNS moment file: renders the '
                         'mean-statistics figures with the unfiltered fine '
                         'field beside the filtered one, each on its own '
                         'grid.')
    ap.add_argument('--abcd', default=None, metavar='MEMBER',
                    help='the three-arm constant-inflow comparison for one '
                         'member (SMAG / LES / LES-CNN against the STORED '
                         'fDNS), assembled by pp_abcd.load_abcd from the '
                         'fDNS-scored accumulator bundles plus each run\'s '
                         'own per-frame series. Renders the B/C/D battery; '
                         'A1-A6 come from --apriori-bundle and are merged.')
    ap.add_argument('--abcd-ref', default='smag',
                    help='which arm supplies the drawn fDNS average for an '
                         '--abcd case (the arms do not share a frame set; '
                         'the divergence is measured and recorded)')
    ap.add_argument('--only', default='',
                    help='comma-separated figure codes to render (e.g. '
                         'B2,B3,B4); everything else is left out of the set')
    ap.add_argument('--skip', default='',
                    help='comma-separated figure codes to leave out of this '
                         'set (e.g. C5,D2 -- protocol bookkeeping rather '
                         'than results)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)

    S.apply_style()
    # The mock carries a synthetic single-model arm and is banner-marked as
    # a fixture on every page, so naming it is not a provenance claim -- it
    # gets a neutral name rather than a real closure's, and rather than the
    # exception a real run now gets for staying silent.
    if args.mock and not args.display_label:
        args.display_label = 'closure (illustrative)'
    S.set_display_label(args.display_label)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.mock:
        case = D.make_mock_case(N=args.mock_n)
    elif args.abcd:
        import pp_abcd as AB3
        case = AB3.load_abcd(args.abcd, ref=args.abcd_ref, label=args.label)
    elif args.dns_fdns:
        import pp_dnsfdns as DF
        case = DF.load_dns_fdns(args.dns_fdns, label=args.label,
                                member=args.member)
    elif args.apriori_bundle:
        import pp_apbundle as AB
        case = AB.load_apriori_bundle(args.apriori_bundle, label=args.label,
                                      member=args.member)
    elif args.rarm:
        import pp_rarm as R
        case = R.load_rarm(args.rarm, label=args.label,
                           grid_study_dirs=(args.rarm_grid or None))
    else:
        if not args.arm:
            ap.error('give --mock, --rarm RUN_DIR, or --arm NAME=DIR')
        dirs = {}
        for spec in args.arm:
            if '=' not in spec:
                ap.error(f'--arm expects NAME=DIR, got {spec!r}')
            k, v = spec.split('=', 1)
            dirs[k.strip()] = v.strip()
        kw = {}
        if args.L_dom:
            kw['L_dom'] = args.L_dom
        case = D.load_case(dirs, mask_npz=args.mask, label=args.label,
                           ref_arm=args.ref_arm, member=args.member, **kw)

    # H1: an explicit --member always wins over whatever the run recorded,
    # so a run staged under a scratch name can still be labelled correctly.
    if args.member:
        case.meta['member_name'] = args.member
    if args.stations:
        case.meta['station_xD'] = [float(s) for s in
                                   args.stations.replace(' ', '').split(',')
                                   if s]
    if args.member_run:
        import pp_rarm as R
        case.member_tracks = R.load_member_tracks(args.member_run)

    print(f'[paper_plots] case: {case.label}  mock={case.mock}  '
          f'member={S.member_of(case) or "(not recorded)"}  '
          f'N={case.Nc}  arms={list(case.arms)}')
    for k, v in case.consistency.items():
        print(f'[consistency] {k}: {v}')

    skip = {s.strip().upper() for s in args.skip.split(',') if s.strip()}
    only = {s.strip().upper() for s in args.only.split(',') if s.strip()}
    manifest = []
    for item, fn in SUITE:
        code = fn.__name__.replace('fig_', '').upper()
        if only and code not in only:
            continue
        if code in skip:
            manifest.append((item, fn.__name__, '', 'EXCLUDED FROM THIS SET'))
            continue
        try:
            p = fn(case, out)
            manifest.append((item, fn.__name__,
                             Path(p).name if p else '(skipped)', 'ok'))
        except S.GapCard as gap:
            # H7: an unsupported protocol item produces no file. What is
            # missing, and what would supply it, is recorded here.
            print(f'[paper_plots] {fn.__name__}: not supported by this run '
                  f'-- {gap.missing}')
            manifest.append((item, fn.__name__, '',
                             f'NOT SUPPORTED BY THIS RUN: {gap.missing} '
                             f'| would be supplied by: {gap.supplied_by}'))
        except Exception as exc:                      # noqa: BLE001
            traceback.print_exc()
            manifest.append((item, fn.__name__, '', f'FAILED: {exc}'))
    # The population statement L001 demands no longer sits on the canvas
    # (Sanaa 2026-08-05, G2). It is recorded per figure by pp_style.save and
    # written out HERE, so the suite still states, for every figure, the
    # pixel population every quantity in it was computed on.
    # ---- machine-readable source record (paper-facing names on the canvas,
    # literal identifiers here).  The fields below are IDENTIFIERS -- a path,
    # a recorded sha, a file digest -- not descriptions; they are the only
    # place raw run naming is allowed to appear (H6 carve-out, stated).
    src = source_record(case, args)
    with open(out / 'SOURCE_RECORD.json', 'w', encoding='utf-8') as f:
        json.dump(src, f, indent=2, sort_keys=True)

    by_fig = {r['figure']: r for r in S.RECORDS}
    with open(out / '_manifest.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['protocol item', 'function', 'figure', 'vector figure',
                    'status', 'member', 'population', 'data provenance',
                    'run provenance', 'notes (recorded, not drawn)',
                    'caption (recorded, not drawn)',
                    # --- literal source identifiers (H6 carve-out) ---
                    'source_directory', 'source_uri', 'source_host_path',
                    'shedding_periods_averaged', 'time_window',
                    'code_sha', 'input_digests'])
        for item, fn, figname, status in manifest:
            r = by_fig.get(figname, {})
            w.writerow([item, fn, figname, r.get('vector', ''), status,
                        r.get('member', ''),
                        r.get('population', ''), r.get('data_provenance', ''),
                        r.get('run_provenance', ''),
                        r.get('on_canvas_notes', ''),
                        r.get('caption_recorded_not_drawn', ''),
                        src['source_directory'], src['source_uri'],
                        src['source_host_path'],
                        src['shedding_periods_averaged'], src['time_window'],
                        src['code_sha'], src['input_digests']])
    # G6: the figures speak paper notation only; this is the one place the
    # symbols are tied back to the code keys they came from.
    with open(out / 'NOTATION.md', 'w', encoding='utf-8') as f:
        f.write('# Notation used by this figure set\n\n')
        f.write('Every symbol on every figure is defined here. The third '
                'column is internal traceability only -- it never appears '
                'on a figure (Sanaa, 2026-08-05).\n\n')
        f.write('| symbol | meaning | recorded quantity |\n')
        f.write('|---|---|---|\n')
        for symb, meaning, key in S.notation_table():
            f.write(f'| {symb} | {meaning} | `{key}` |\n')
        f.write(f'\nModel labels: fDNS (filtered DNS reference), '
                f'LES (no model), SMAG, LES-CNN. A run carrying a '
                f'single closure field is shown under one display label, '
                f'which the caller must name explicitly (here: '
                f'{S.DISPLAY_LABEL if S._DISPLAY_LABEL_SET else "not used by "
                                                                "this set"}); '
                f'the run it came from is identified in SOURCE_RECORD.json '
                f'and in the identifier columns of _manifest.csv.\n')
    with open(out / 'README_POPULATIONS.md', 'w', encoding='utf-8') as f:
        f.write('# Populations and captions for this figure set\n\n')
        f.write(f'case: {case.label}\n\n')
        f.write(f'member: {S.member_of(case) or "NOT RECORDED BY THIS RUN"}\n\n')
        f.write(f'{S.ND_STATEMENT}\n\n')
        f.write('Sanaa\'s 2026-08-06 canvas rule (H4) removed the last '
                'on-canvas text -- the "each panel: ..." blurb and the '
                'averaging bullet. Both are recorded below and in the PNG '
                'metadata; the LaTeX caption is written from them.\n\n')
        f.write('Sanaa\'s 2026-08-05 canvas rule (G2) removed the population '
                'block and the caption from the figures themselves. Lesson '
                'L001 still requires every quantity to state the pixel '
                'population it was computed on, so the statement lives here '
                'and in each PNG\'s metadata (`Population`, `Description`).\n\n')
        f.write('## consistency checks (recorded, not drawn)\n\n')
        f.write('Identity and provenance checks the suite ran on this case. '
                'The physics identities appear on figure B7 in paper '
                'notation; the plumbing counts live here (G6).\n\n')
        for k, v in case.consistency.items():
            f.write(f'- `{k}`: {v}\n')
        f.write('\n')
        for item, fn, figname, status in manifest:
            r = by_fig.get(figname)
            if not r:
                continue
            f.write(f'## {figname}\n\n- protocol item: {item}\n'
                    f'- member: {r.get("member") or "not recorded"}\n'
                    f'- population: {r["population"]}\n'
                    f'- data provenance: {r["data_provenance"]}\n'
                    f'- run: {r.get("run_provenance", "")}\n'
                    f'- on-canvas notes: {r["on_canvas_notes"] or "(none)"}\n'
                    f'- caption (recorded, not drawn): '
                    f'{r["caption_recorded_not_drawn"] or "(none)"}\n\n')
    hits = scrub_sidecars(out, EXEMPT_FIELDS)
    if hits:
        print('[H6] BANNED VOCABULARY IN SIDECARS:')
        for fn, ctx, term in hits:
            print(f'    {fn}: {term!r} in {ctx}')
    else:
        print('[H6] sidecar vocabulary scrub clean '
              f'(identifier fields exempt: {", ".join(EXEMPT_FIELDS)})')
    nbad = sum(1 for r in manifest if r[3] != 'ok')
    print(f'[paper_plots] {len(manifest) - nbad}/{len(manifest)} figures '
          f'written to {out}')
    return 1 if (nbad or hits) else 0


if __name__ == '__main__':
    sys.exit(main())
