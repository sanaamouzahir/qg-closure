"""hl_post.py -- after the hermLOCKED 1-D campaign (Sanaa's rulings, later the evening of 18 Nov, items 4 and 6). Reads only the
campaign's own record files; runs no scheme.  hl_job.py calls it at the end of the campaign; it also runs alone:

    python hl_post.py --out <campaign output folder> --before <expected/before_42.csv>

(4) EXACT P* per series, from the records (pieces.csv costs, runs.csv): per run with a fallback,
      C_fb   = sum of pieces.csv cost of the run (every depth) / steps_fell_back
      c_pass = (C - C_pieces) / (passes_accepted_full + passes_rejected_attempts)
      P*     = C_fb / c_pass;  P*_passes = passes_pieces / steps_fell_back (cross-check)
    the same definition as the stored-record bounds of gate G1 (GATE1_1D.md Section 4), now exact.
    B rule per series: floor(median P*) - 1.  Check: sum of pieces.csv cost = runs.csv C_pieces (relative 1e-9).
(6) before / after for the 42 stored runs that can hold accepted full steps above 20 passes (over20_per_run.csv): before = the
    stored run (expected/before_42.csv); after = the same (setting, N_t) in each series: status, exit rejects, fallbacks, C, errors.
Writes into --out: pstar_exact_per_run.csv, pstar_exact_by_series.csv, before_after_42.csv, POST_SUMMARY.md."""
import os, sys, csv, json, math, argparse

SERIES_DIRS = ('ptol1e-7_B19', 'ptol3e-10_B19', 'ptol1e-7_B13', 'ptol3e-10_B13')


def rcsv(p):
    with open(p, newline='') as fh: return list(csv.DictReader(fh))


def f(v):
    try: return float(v)
    except (TypeError, ValueError): return float('nan')


def pct(v, q):
    v = sorted(v); n = len(v)
    if not n: return float('nan')
    x = (n - 1) * q; i = int(math.floor(x)); j = min(i + 1, n - 1)
    return v[i] + (v[j] - v[i]) * (x - i)


def pstar_series(sdir, series):
    rows = rcsv(os.path.join(sdir, 'runs.csv')) if os.path.isfile(os.path.join(sdir, 'runs.csv')) else []
    out = []
    for r in rows:
        fb = int(f(r['steps_fell_back']) or 0)
        if fb <= 0 or r['status'] != 'completed': continue
        rd = run_folder(sdir, r)
        pcs = rcsv(os.path.join(rd, 'pieces.csv')) if rd and os.path.isfile(os.path.join(rd, 'pieces.csv')) else None
        C, Cp = f(r['C']), f(r['C_pieces'])
        npass = int(f(r['passes_accepted_full'])) + int(f(r['passes_rejected_attempts']))
        sum_pc = sum(f(p['cost']) for p in pcs) if pcs is not None else float('nan')
        ok = pcs is not None and abs(sum_pc - Cp) <= 1e-9 * max(1.0, abs(Cp))
        Cfb = sum_pc / fb; cpass = (C - sum_pc) / npass if npass else float('nan')
        out.append(dict(series=series, run=r['run'], case_code=r['case_code'], N=r['N'], q_k=r['q_k'], fallbacks=fb, pieces=len(pcs or []),
                        passes_full=npass, passes_pieces=r['passes_pieces'], C=C, C_pieces_from_pieces_csv=sum_pc, C_pieces_runs_csv=Cp,
                        pieces_sum_matches=ok, C_fb=Cfb, c_pass=cpass, Pstar=(Cfb / cpass if cpass and cpass > 0 else float('nan')),
                        Pstar_passes=int(f(r['passes_pieces'])) / fb))
    return out


def run_folder(sdir, r):
    d = os.path.join(sdir, 'runs', r['case_code'])
    if not os.path.isdir(d): return None
    for x in os.listdir(d):
        if x.startswith(f"Nt{int(f(r['N'])):05d}__"): return os.path.join(d, x)
    return None


def summary(rows, series):
    v = [x['Pstar'] for x in rows if math.isfinite(x['Pstar'])]; vp = [x['Pstar_passes'] for x in rows]
    med = pct(v, 0.5)
    return dict(series=series, runs_with_fallback=len(rows), Pstar_median=med, Pstar_q1=pct(v, 0.25), Pstar_q3=pct(v, 0.75),
                Pstar_min=(min(v) if v else float('nan')), Pstar_max=(max(v) if v else float('nan')),
                B_rule=(math.floor(med) - 1 if math.isfinite(med) else ''), Pstar_passes_median=pct(vp, 0.5),
                pieces_sum_check=('all match' if all(x['pieces_sum_matches'] for x in rows) else 'MISMATCH'))


def before_after(out_root, before_csv):
    bef = rcsv(before_csv); rows = []
    runs = {s: {(r['case_code'], int(f(r['N']))): r for r in (rcsv(os.path.join(out_root, s, 'runs.csv')) if os.path.isfile(os.path.join(out_root, s, 'runs.csv')) else [])}
            for s in SERIES_DIRS}
    for b in bef:
        key = (b['case_id'], int(b['Nt']))
        row = dict(case_id=b['case_id'], case_words=b.get('case_words', ''), Nt=b['Nt'], job=b['job'], over20_lo=b['over20_lo'], over20_hi=b['over20_hi'],
                   before_status=b['status'], before_exit_rejects=0, before_fallbacks=b['fallbacks'], before_C=b['C'],
                   before_err_rel_l2=b['err_rel_l2'], before_err_rel_linf=b['err_rel_linf'])
        for s in SERIES_DIRS:
            a = runs[s].get(key)
            for k, src in (('status', 'status'), ('exit_rejects', 'exit_rejects'), ('fallbacks', 'steps_fell_back'), ('C', 'C'),
                           ('err_rel_l2', 'err_rel_l2'), ('err_rel_linf', 'err_rel_linf')):
                row[f'{s}__{k}'] = (a[src] if a else 'not run')
        rows.append(row)
    return rows


def wcsv(p, rows):
    if not rows: open(p, 'w').close(); return
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--before', required=True)
    a = ap.parse_args(argv)
    per = []; summ = []
    for s in SERIES_DIRS:
        rows = pstar_series(os.path.join(a.out, s), s); per += rows; summ.append(summary(rows, s))
    wcsv(os.path.join(a.out, 'pstar_exact_per_run.csv'), per)
    wcsv(os.path.join(a.out, 'pstar_exact_by_series.csv'), summ)
    ba = before_after(a.out, a.before)
    wcsv(os.path.join(a.out, 'before_after_42.csv'), ba)
    md = ['# hermLOCKED 1-D campaign: exact P* per series and the B rule', '',
          'P* = C_fb / c_pass with C_fb = pieces.csv cost / fallbacks and c_pass = (C - C_pieces) / full-step passes; B rule = floor(median P*) - 1.', '',
          '| series | runs with a fallback | P* median (quartiles; min-max) | B rule | P* in passes, median | pieces.csv sum = C_pieces |', '|---|---|---|---|---|---|']
    for x in summ:
        md.append(f"| {x['series']} | {x['runs_with_fallback']} | {x['Pstar_median']:.2f} ({x['Pstar_q1']:.2f}-{x['Pstar_q3']:.2f}; "
                  f"{x['Pstar_min']:.2f}-{x['Pstar_max']:.2f}) | {x['B_rule']} | {x['Pstar_passes_median']:.2f} | {x['pieces_sum_check']} |")
    md += ['', f'Before / after for the {len(ba)} stored runs that can hold accepted full steps above 20 passes: before_after_42.csv '
           '(before = the stored run; after = each series).', '']
    with open(os.path.join(a.out, 'POST_SUMMARY.md'), 'w') as fh: fh.write('\n'.join(md) + '\n')
    print('\n'.join(md))
    return 0 if all(x['pieces_sum_check'] == 'all match' for x in summ if x['runs_with_fallback']) else 1


if __name__ == '__main__':
    sys.exit(main())
