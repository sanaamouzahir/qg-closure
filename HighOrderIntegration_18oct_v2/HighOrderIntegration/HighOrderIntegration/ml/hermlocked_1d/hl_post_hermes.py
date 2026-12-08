"""hl_post_hermes.py -- after the HERMES-on-the-lock job (ruling 8): HERMES against HERM per series, recost basis. Reads only record
files; runs no scheme.  hl_job.py calls it at the end; it also runs alone:
    python hl_post_hermes.py --out <job output folder> --herm-v3 <expected/herm_v3_recost.csv>

HERM side: the 18 existing cells from the HERM-lock campaign v3 (job 1906830), priced on the recost basis (expected/herm_v3_recost.csv,
column C_recost, from the recost lane's identity-checked re-pricer); the 8 new cells from this job's own HERM runs (<series>/herm).
HERMES side: this job (<series>/hermes), C on the recost tables with the 1-D net timed on the recost package (column C).
Per series it writes:
  same_dt.csv        per (cell, N): both statuses, errors (l2, max), costs, cost ratio HERMES / HERM, error ratio, fallbacks, net share
  equal_error.csv    per HERMES run: HERM's cost at the HERMES error, read on HERM's Pareto lower envelope (all completed HERM runs of
                     the cell; log-log between envelope points; never extrapolated). Outside the envelope's error range: 'no overlap',
                     with the bound from the cheapest HERM run that meets the error (ratio >= x) or 'not reached'
  fixed_targets.csv  per (cell, target error): each arm's cost read on its own lower envelope, and the ratio (targets 1e-3 .. 1e-9)
and SUMMARY_HERMES_vs_HERM.md (per series: cells, median ratios, verdict counts)."""
import os, sys, csv, math, argparse, json

SERIES = ('ptol1e-7_B19', 'ptol3e-10_B19', 'ptol1e-7_B13', 'ptol3e-10_B13')
TARGETS = (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7, 3e-8, 1e-8, 3e-9, 1e-9)


def rcsv(p):
    with open(p, newline='') as fh: return list(csv.DictReader(fh))


def f(v):
    try: x = float(v); return x
    except (TypeError, ValueError): return float('nan')


def envelope(pts):
    """Pareto lower envelope of [(err, cost)] (finite, > 0): sorted by error, each point strictly cheaper than every more accurate one"""
    pts = sorted((e, c) for e, c in pts if math.isfinite(e) and math.isfinite(c) and e > 0 and c > 0)
    env = []
    for e, c in pts:            # increasing error: keep a point when it is cheaper than every point with smaller error
        if not env or c < env[-1][1]: env.append((e, c))
    return env


def cost_at(env, e):
    """(value, kind): cost of the envelope at error e, log-log between points; ('', 'no overlap') outside"""
    if not env: return float('nan'), 'no HERM run'
    if e < env[0][0] or e > env[-1][0]: return float('nan'), 'no overlap'
    for (e0, c0), (e1, c1) in zip(env, env[1:]):
        if e0 <= e <= e1:
            if e1 == e0: return min(c0, c1), 'interpolated'
            t = (math.log(e) - math.log(e0)) / (math.log(e1) - math.log(e0))
            return math.exp(math.log(c0) + t * (math.log(c1) - math.log(c0))), 'interpolated'
    return env[0][1], 'on a point'


def bound(pts, e):
    """cheapest completed HERM run with error <= e (an upper bound on HERM's cost at e), or None"""
    ok = [c for ee, c in pts if math.isfinite(ee) and ee <= e and math.isfinite(c)]
    return min(ok) if ok else None


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--herm-v3', required=True)
    a = ap.parse_args(argv)
    v3 = rcsv(a.herm_v3); md = ['# HERMES on the lock against HERM, recost basis (ruling 8)', '']
    for s in SERIES:
        hp = os.path.join(a.out, s, 'hermes', 'runs.csv'); mp = os.path.join(a.out, s, 'herm', 'runs.csv')
        if not os.path.isfile(hp): md.append(f'- {s}: no HERMES runs.csv'); continue
        hermes = rcsv(hp); herm_new = rcsv(mp) if os.path.isfile(mp) else []
        herm = {}
        for r in v3:
            if r['series'] == s: herm.setdefault(r['case_code'], {})[int(f(r['N']))] = dict(status=r['status'], C=f(r['C_recost']),
                                                                                              e2=f(r['err_rel_l2']), ei=f(r['err_rel_linf']), fb=r['steps_fell_back'], src='v3 job 1906830, recost')
        for r in herm_new:
            herm.setdefault(r['case_code'], {})[int(f(r['N']))] = dict(status=r['status'], C=f(r['C']), e2=f(r['err_rel_l2']), ei=f(r['err_rel_linf']),
                                                                       fb=r['steps_fell_back'], src='this job, recost')
        hm = {}
        for r in hermes: hm.setdefault(r['case_code'], {})[int(f(r['N']))] = r
        same, eq, fx = [], [], []
        for cc in sorted(hm):
            H = herm.get(cc, {}); pts_h = [(v['e2'], v['C']) for v in H.values() if v['status'] == 'completed']; env_h = envelope(pts_h)
            pts_m = [(f(r['err_rel_l2']), f(r['C'])) for r in hm[cc].values() if r['status'] == 'completed']; env_m = envelope(pts_m)
            for N in sorted(hm[cc]):
                r = hm[cc][N]; h = H.get(N)
                Cm, em = f(r['C']), f(r['err_rel_l2'])
                same.append(dict(series=s, case_code=cc, N=N, hermes_status=r['status'], herm_status=(h or {}).get('status', 'not run'),
                                 hermes_C=Cm, herm_C=(h or {}).get('C', ''), ratio_C=(Cm / h['C'] if h and h['C'] else ''),
                                 hermes_err_l2=em, herm_err_l2=(h or {}).get('e2', ''), ratio_err_l2=(em / h['e2'] if h and h['e2'] else ''),
                                 hermes_err_linf=r['err_rel_linf'], herm_err_linf=(h or {}).get('ei', ''),
                                 hermes_fallbacks=r['steps_fell_back'], herm_fallbacks=(h or {}).get('fb', ''),
                                 hermes_net_calls=r.get('net_calls', ''), hermes_C_net=r.get('C_net', ''),
                                 net_share=(f(r.get('C_net')) / Cm if Cm else ''), hermes_C_net_stored_timed=r.get('C_net_stored_timed', ''),
                                 herm_source=(h or {}).get('src', '')))
                if r['status'] != 'completed' or not math.isfinite(em): continue
                c, kind = cost_at(env_h, em)
                b = bound(pts_h, em) if kind != 'interpolated' else None
                eq.append(dict(series=s, case_code=cc, N=N, hermes_err_l2=em, hermes_C=Cm, herm_C_at_equal_error=c, kind=kind,
                               ratio=(Cm / c if math.isfinite(c) and c else ''), herm_bound_C=(b if b is not None else ''),
                               ratio_bound=('>= %.4g' % (Cm / b) if b else ('not reached' if kind == 'no overlap' else ''))))
            for T in TARGETS:
                cm, km = cost_at(env_m, T); ch, kh = cost_at(env_h, T)
                fx.append(dict(series=s, case_code=cc, target=T, hermes_C=(cm if math.isfinite(cm) else ''), hermes_kind=km,
                               herm_C=(ch if math.isfinite(ch) else ''), herm_kind=kh,
                               ratio=(cm / ch if math.isfinite(cm) and math.isfinite(ch) and ch else '')))
        sd = os.path.join(a.out, s)
        for name, rows in (('same_dt.csv', same), ('equal_error.csv', eq), ('fixed_targets.csv', fx)):
            if rows:
                with open(os.path.join(sd, name), 'w', newline='') as fh:
                    w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        rr = sorted(x['ratio_C'] for x in same if isinstance(x['ratio_C'], float)); re_ = sorted(x['ratio'] for x in eq if isinstance(x['ratio'], float))
        med = lambda v: v[len(v) // 2] if v else float('nan')
        md += [f'## {s}', '', f'- cells {len(hm)}, HERMES runs {len(hermes)}, HERM runs paired {sum(1 for x in same if x["herm_status"] != "not run")}',
               f'- same dt: median cost ratio HERMES / HERM {med(rr):.3f} over {len(rr)} pairs; cheaper (< 0.98) {sum(v < 0.98 for v in rr)}, '
               f'tie {sum(0.98 <= v <= 1.02 for v in rr)}, dearer {sum(v > 1.02 for v in rr)}',
               f'- equal error (HERM envelope, interpolated only): median ratio {med(re_):.3f} over {len(re_)} runs; no overlap '
               f'{sum(1 for x in eq if x["kind"] == "no overlap")}', '']
    with open(os.path.join(a.out, 'SUMMARY_HERMES_vs_HERM.md'), 'w') as fh: fh.write('\n'.join(md) + '\n')
    print('\n'.join(md))
    return 0


if __name__ == '__main__':
    sys.exit(main())
