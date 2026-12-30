"""st3_calibrate.py -- LAPTOP calibration of the v3 wall estimate (no mseas run): for each of the four cases at M 256 and the cell's
HERM ladder rungs NCAL (the median rung and the largest rung), the wall of every HERM variant (plain advance, the production
builder) divided by the wall of the new HERM(3,1) (HERM31new) at the same N; the ratio per (case, variant) = the mean over the rungs.
Also records each run's error, steps, fallbacks, passes and start wall, as the first look at the members on the 1-D cases.

  python -B -s st3_calibrate.py OUTDIR      writes OUTDIR/calibration_runs.csv and OUTDIR/estimate_calibration_v3.json
One process, runs one after another (laptop memory rule)."""
import os, sys, json, time, csv

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import st3_plan as P3   # noqa: E402


def main(argv):
    out = os.path.abspath(argv[1]); os.makedirs(out, exist_ok=True)
    import s8_verify as V
    V._pkgpaths()
    import s8_identity as I, s8_herm31new as S, s8_hermrp as RP, hermes_core as CO
    from HighOrderIntegration.benchmark import protocols as PR
    import hermes_cases as HC
    I.M = 256
    rows = []; ratio = {}
    keys = argv[2].split(',') if len(argv) > 2 and argv[2] else None
    prev = os.path.join(out, 'calibration_log_rows.jsonl')
    if keys and os.path.isfile(prev):              # resume: keep the rows of the other cases from the earlier pass (same code)
        for line in open(prev):
            r = json.loads(line)
            if r['case'] not in keys:
                rows.append(r); ratio.setdefault(r['case'], {}).setdefault(r['variant'], []).append(r['ratio_to_HERM31new'])
    for c in [c for c in P3.cells() if c['M'] == 256 and (not keys or c['key'] in keys)]:
        key = c['key']; Ns = P3.herm_N(c); ncal = sorted({Ns[len(Ns) // 2], Ns[-1]})
        eq = HC.make_eq(c['case'])                 # the plan's own case dict (M 256, T_f): covers F9, which s8_identity.PART1 lacks
        for N in ncal:
            base = None
            for (m, r) in P3.variants():
                lab = P3.label(m, r)
                if lab == 'HERM31new': s, _ = S.build_scheme(eq, piece_tol=False, budget=19, piece_exit=True)
                else: s, _ = RP.build_scheme(eq, member=m, rules=r, piece_tol=False, budget=19)
                t0 = time.perf_counter(); fail = ''
                try: u = s.advance(eq.u0(), eq.T / N, eq.T, start=PR.START)
                except Exception as e: u = None; fail = f'{type(e).__name__}: {str(e)[:120]}'
                w = time.perf_counter() - t0
                e2 = None
                if u is not None:
                    try: e2 = float(CO.errors(eq, u)[0])
                    except Exception as ex: fail = fail or f'error eval: {ex}'
                st = getattr(s, 's8_start', None) or {}
                if lab == 'HERM31new': base = w
                row = dict(case=key, M=256, N=N, variant=lab, member=m, rules=r, wall_s=w, ratio_to_HERM31new=w / base if base else None,
                           err_l2=e2, fail=fail, steps=int(s.c.nsteps), fallbacks=int(s.c.nsubfb), passes=int(s.c.nnewton),
                           start_wall_s=st.get('wall_s'), start_sub_steps=st.get('sub_steps'))
                rows.append(row); print(json.dumps(row), flush=True)
                with open(prev, 'a') as fh: fh.write(json.dumps(row) + '\n')
                ratio.setdefault(key, {}).setdefault(lab, []).append(row['ratio_to_HERM31new'])
    with open(os.path.join(out, 'calibration_runs.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    hr = {k: {l: (sum(v) / len(v) if v and all(x is not None for x in v) else None) for l, v in d.items()} for k, d in ratio.items()}
    doc = dict(herm_ratio=hr, basis='laptop wall of the variant / wall of HERM31new, same case, M 256, same N (mean over the median and '
               'largest HERM ladder rung); plain advance (no records); one process, sequential', rows=len(rows),
               utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    with open(os.path.join(out, 'estimate_calibration_v3.json'), 'w', newline='\n') as fh: json.dump(doc, fh, indent=1)
    print(json.dumps(hr, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
