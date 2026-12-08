"""Step A0 of the HERM step probe: section-3 table from EXISTING census records (no new run).

usage: python sp_a0.py <fetch_dir> <out_dir>
  fetch_dir holds (read-only copies, fetched from ORCD):
    rec1d_2/job/census_runs/<case>__M<M>/N<N>/{steps,solves}.csv,row.json     (1-D, job 31545391)
    tg2_A_train/census_joined/<case>/N<N>/plain/{steps,solves}.csv          (2-D, tg2_A_train)
    aprime3d/<case>/N<N>/plain/{steps,solves}.csv,hl_records,errors.csv      (3-D, stage A' 30083312)
"""
import csv, glob, json, os, sys
import sp_stats

# the present training ladders (spec section 5, Part A)
PRESENT = {
    'F3_sindecay_n0': dict(d=1, name='Viscous Burgers, sine start, n = 0', law='kappa0 u^n', k0=0.15, T=1.0, num=1.0,
                           N=[12, 16, 24, 32, 48]),
    'F3_sindecay_n1': dict(d=1, name='Viscous Burgers, sine start, n = 1', law='kappa0 u^n', k0=0.15, T=1.0, num=1.0,
                           N=[12, 16]),
    'F4_pert_k0p04_n1': dict(d=1, name='Bistable Burgers, perturbation start, n = 1', law='kappa0 u^n', k0=0.04,
                             T=5.0, num=5.0, N=[48, 64, 80, 96, 128, 160, 192]),
    'F4_two_front': dict(d=1, name='Bistable Burgers, two-front start, n = 1', law='kappa0 u^n', k0=0.05, T=2.0,
                         num=2.0, N=[48, 64, 80, 96]),
    'F6_n3': dict(d=1, name='Advection-diffusion, n = 3', law='kappa0 u^n', k0=0.1, T=1.0, num=1.0,
                  N=[12, 16, 24, 32]),
    'TG2k0p2_64': dict(d=2, name='Taylor-Green 2-D, training setup', law='kappa0 T^3', k0=0.2, T=0.816, num=0.816,
                       N=[123, 130, 138, 147, 156, 165, 175, 184]),
    'TG2k0p317_64': dict(d=2, name='Taylor-Green 2-D, training setup', law='kappa0 T^3', k0=0.317, T=0.816,
                         num=0.816, N=[123, 130, 138, 147, 156, 165, 175, 184, 200]),
    'TG2k0p8_64': dict(d=2, name='Taylor-Green 2-D, training setup', law='kappa0 T^3', k0=0.8, T=0.816, num=0.816,
                       N=[123, 130, 138, 147, 156, 165, 175, 184]),
    'TGVL_64': dict(d=3, name='Taylor-Green 3-D, training setup', law='kappa0 T^3', k0=0.05, T=0.816, num=0.816,
                    N=[123, 126, 130, 134, 138, 142, 147, 156, 165, 175, 184, 200, 220]),
    'TGVk0p1_64': dict(d=3, name='Taylor-Green 3-D, training setup', law='kappa0 T^3', k0=0.1, T=0.816, num=0.816,
                       N=[123, 130, 138, 142, 147, 151, 156, 165, 175, 184, 200, 220]),
    'TGVk0p2_64': dict(d=3, name='Taylor-Green 3-D, training setup', law='kappa0 T^3', k0=0.2, T=0.816, num=0.816,
                       N=[123, 130, 138, 147, 156, 165, 175, 184, 200, 220]),
    'TGVk0p8_64': dict(d=3, name='Taylor-Green 3-D, training setup', law='kappa0 T^3', k0=0.8, T=0.816, num=0.816,
                       N=[123, 130, 138, 147, 156, 165, 175, 184, 200, 220, 260]),
}
SRC = {1: 'rec1d census, job 31545391 (big1/rec1d_2)', 2: 'tg2 census, big1/tg2_A_train (census_joined, plain)',
       3: "stage A' census, job 30083312 (inloop1/benign_v1/aprime_1, herm_lock6)"}


def _present(P, N):
    # 1-D: the listed N; 2-D / 3-D: every census rung in the spec's range (123 .. top)
    if P['d'] == 1:
        return N in P['N']
    return P['N'][0] <= N <= P['N'][-1]


def rows(fetch):
    out = []
    for d in sorted(glob.glob(os.path.join(fetch, 'rec1d_2/job/census_runs/*/N*'))):
        cm = os.path.basename(os.path.dirname(d))
        case, M = cm.split('__M')
        if case not in PRESENT:
            continue
        N = int(os.path.basename(d)[1:])
        r = sp_stats.stats_c1d(d)
        out.append((case, 'M%s' % M, N, r))
    for d in sorted(glob.glob(os.path.join(fetch, 'tg2_A_train/census_joined/*/N*/plain'))):
        case = d.replace('\\', '/').split('/')[-3]
        N = int(d.replace('\\', '/').split('/')[-2][1:])
        out.append((case, '64x64 (x5 slab)', N, sp_stats.stats_bn(d)))
    for d in sorted(glob.glob(os.path.join(fetch, 'aprime3d/*/N*/plain'))):
        case = d.replace('\\', '/').split('/')[-3]
        N = int(d.replace('\\', '/').split('/')[-2][1:])
        r = sp_stats.stats_bn(d)
        e = os.path.join(d, 'errors.csv')
        if os.path.exists(e):
            ee = list(csv.DictReader(open(e)))
            if ee:
                r['err_vs_stored_RK3_ref_rel_l2'] = float(ee[-1]['rel_l2'])
                r['err_vs_stored_RK3_ref_scheme'] = float(ee[-1]['scheme_norm'])
        out.append((case, '64^3', N, r))
    return out


def main(fetch, outd):
    os.makedirs(outd, exist_ok=True)
    allrows = []
    for case, grid, N, r in rows(fetch):
        P = PRESENT[case]
        row = dict(dim=P['d'], case=case, case_name=P['name'], law=P['law'], kappa0=P['k0'], grid=grid, N=N,
                   dt=P['num'] / N, span=P['T'], present_ladder=_present(P, N), exit_rule='ON (B = 19)',
                   source=SRC[P['d']], D_stiffness='pending (job 1 computes with the solver operator)',
                   CFL='pending (job 1, start state)')
        row.update(r)
        allrows.append(row)
    keys = []
    for r in allrows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(outd, 'A0_existing_records.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in allrows:
            w.writerow(r)
    json.dump(allrows, open(os.path.join(outd, 'A0_existing_records.json'), 'w'), indent=1)
    return allrows


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
