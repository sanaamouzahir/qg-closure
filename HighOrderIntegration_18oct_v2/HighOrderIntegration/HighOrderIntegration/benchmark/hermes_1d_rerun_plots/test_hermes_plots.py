"""test_hermes_plots.py -- seconds-long check of hermes_plots.py on a SYNTHETIC per-case JSON (schema hermes_1d_rerun_v1).
No simulation. Every artefact goes to a temporary folder that is deleted at the end.  python test_hermes_plots.py  (or pytest)"""
import os, sys, json, math, shutil, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hermes_plots as HP


def synth_row(scheme, Nt, T, h, M, rng_off, order, c0, stable=True, rejected=False, fb=0, cap=0, q=None):
    dt = T / Nt; e = 0.3 * dt ** order * (M / 256) ** 0.1
    comps = {'main': 0.4, 'pass': 0.35, 'einv': 0.15, 'est': 0.1} if scheme == HP.HERMES else {'main': 1.0}
    cost = c0 * Nt * (1 + rng_off)
    r = dict(scheme=scheme, Nt=Nt, dt=dt, dt_over_h_rk3=dt / h, err_T_rel_l2=e if stable else None,
             err_T_rel_linf=3 * e if stable else None, cost_feq=cost, cost_components_feq={k: v * cost for k, v in comps.items()},
             bookkeeping_excluded_feq=0.02 * cost, wall_s=1e-4 * cost, status='ok' if stable and not rejected else ('rejected_regime' if stable else 'unstable'),
             stable=stable, rejected_regime=rejected, T=T,
             start_span_steps=(3 if scheme in (HP.HERMES, 'BDF4') else 1) if stable else None,   # as hermes_core.run_one records it
             counts=dict(steps_main=Nt, passes_total=6 * Nt + 4, passes_start=4, substep_fallbacks=fb, pass_cap_rejects=cap,
                         rate_gt1_rejects=0, f_evals=20 * Nt, einv_solves=6 * Nt))
    if scheme == HP.HERMES: r.update(q_map=q, max_halving_depth=1 if fb else 0)
    return r


def synth_case(stem, M, group='test_group_1'):
    T, h = 0.5, 0.004
    rows = []
    for i, Nt in enumerate((8, 16, 32, 64, 128)):
        rows.append(synth_row(HP.HERMES, Nt, T, h, M, 0.01 * i, 2.0, 30.0, fb=2 if Nt == 8 else 0, cap=1 if Nt == 8 else 0,
                              rejected=(Nt == 16 and M == 512), q=0.9 - 0.15 * i))
    for k, c in enumerate(HP.COMPARATORS):
        for Nt in (8, 16, 32, 64, 128, 256):
            rows.append(synth_row(c, Nt, T, h, M, 0.0, 3.0 if k % 2 else 2.0, 20.0 + 5 * k, stable=not (Nt == 8 and k == 0)))
    return dict(schema=HP.SCHEMA, case=dict(case_stem=stem, M_grid=M, test_group=group, family='F1', setting='{"A": 1.5}',
                title_tex=r'$u_t+(\frac{1}{2}u^2)_x=\nu u_{xx},\ \nu=0.01,\ M=%d$' % M, title_tex_all_M=r'$u_t+(\frac{1}{2}u^2)_x=\nu u_{xx},\ \nu=0.01$',
                T=T, h_rk3=h, scheme_rules='g7_20261024', cost_convention='counts_x_unit_prices_v1', job_id='synthetic',
                unit_prices={'f': 1.0}), rows=rows)


def test_all_kinds(tmp=None, keep=False):
    tmp = tmp or tempfile.mkdtemp(prefix='hermes_plots_test_')
    try:
        jd = os.path.join(tmp, 'json'); os.makedirs(jd)
        for stem in ('burgers_synthetic',):
            for M in (256, 512):
                with open(os.path.join(jd, f'{stem}__M{M}.json'), 'w') as fh: json.dump(synth_case(stem, M), fh)
        out = os.path.join(tmp, 'plots')
        rc, o = HP.run([jd], out, 'l2', (1e-3, 1e-4), echo=lambda s: None)
        assert rc == 0, (rc, o.bad)
        for k in HP.KINDS: assert o.png[k] > 0, f'{k}: 0 PNG'
        assert o.png['cost_vs_M_at_equal_error_vs_comparators'] == 2, o.png      # 1 stem x 2 eps
        for k in HP.KINDS:
            cap = open(os.path.join(out, k, HP.SUB, 'captions.txt'), encoding='utf-8').read()
            assert not HP.FORBIDDEN.search(cap), k
        assert all(p.endswith('.png') for _, p in o.files)
        # refusals: existing out folder, unknown scheme, forbidden word on a canvas
        rc2 = HP.main(['--json', jd, '--out', out]); assert rc2 == 2
        bad = synth_case('x', 256); bad['rows'][0]['scheme'] = 'plain_picard'
        with open(os.path.join(tmp, 'bad.json'), 'w') as fh: json.dump(bad, fh)
        assert HP.main(['--json', os.path.join(tmp, 'bad.json'), '--out', os.path.join(tmp, 'p2')]) == 2
        bad = synth_case('x', 256); bad['case']['title_tex'] = 'plain Picard'
        with open(os.path.join(tmp, 'bad2.json'), 'w') as fh: json.dump(bad, fh)
        o3 = HP.Out(os.path.join(tmp, 'p3')); HP.kind_cost_vs_error(o3, HP.load([os.path.join(tmp, 'bad2.json')])[0], 'l2')
        assert o3.bad and not o3.files              # refused, nothing written
        # interpolation = evaluate._cost_at on a 2-point ladder (log-log midpoint), never extrapolated
        rs = [dict(stable=True, rejected_regime=False, err_T_rel_l2=1e-2, cost_feq=100.0),
              dict(stable=True, rejected_regime=False, err_T_rel_l2=1e-4, cost_feq=10000.0)]
        assert abs(HP.cost_at(rs, 1e-3, 'l2') - 1000.0) < 1e-6 and math.isnan(HP.cost_at(rs, 1e-5, 'l2'))
    finally:
        if not keep: shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    test_all_kinds(sys.argv[1] if len(sys.argv) > 1 else None); print('test_hermes_plots: OK')
