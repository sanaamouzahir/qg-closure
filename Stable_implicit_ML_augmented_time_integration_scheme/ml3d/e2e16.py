"""ml3d/e2e16.py -- the tiny 16^3 end-to-end wiring run (laptop JAX CPU): generate -> train -> nets in the loop -> evaluate.
Proves every piece is connected; the numbers are NOT results (16^3, a few steps, 2-3 epochs).

  1 data       ml3d.v3.data.generate_run on the training and validation settings (default: the real JAX-Fluids 16^3
               contexts TGV16 (train) / SLAB16 (val) of experiments/S5_3d/code/ctx16.py; --toy: the synthetic gas of
               ml3d/toy3d.py), 2 rungs each, a few steps, every pass loop run to its fixed point, FULL fields, every step saved
  2 train      N_2 (pass net), N_3 (estimator), P_1 (predictor), 2-3 epochs each (v3 / v2 trainers, unchanged code)
  3 in-loop    data: the training settings again with N_2 in the pass loop -> '<split>_loop' (the in-loop data option)
  4 evaluate   a-priori tables on the validation split (band table, e_ML / e_sharp, predictor gain), and the in-loop table:
               base / N_2 / N_3 / P_1 / all arms on one validation run, err_vs_base, passes per step, counts
  python -B -m ml3d.e2e16 --out DIR [--toy] [--steps 4] [--epochs 3]
Output (the save tree of V:/PLAN_3D_SAVE_TREE.md under DIR): DIR/data/training_data_20261022, DIR/models/nets_20261022,
DIR/results/{apriori,inloop}_20261022, DIR/E2E_SUMMARY.md."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(HERE)
if SI not in sys.path:
    sys.path.insert(0, SI)


def main(out, toy=False, steps=4, epochs=3, rungs=None, log=sys.stdout):
    import jax
    jax.config.update('jax_enable_x64', True)
    from ml3d import fit3d, laptop, models3d, splits3d
    from ml3d.v3 import data as D
    from ml3d.v3 import evaluate as E
    from ml3d.v3 import train as T
    from ml3d.v2 import train_est, train_pred
    fit3d.deterministic_env()
    tr, va = ('laptop_train', 'laptop_val') if toy else ('laptop16_train', 'laptop16_val')
    fac = laptop.toy_factory if toy else laptop.ctx16_factory
    # the save tree of V:/PLAN_3D_SAVE_TREE.md under out (= the pool root)
    root = os.path.join(out, 'data', 'training_data_20261022')
    models = os.path.join(out, 'models', 'nets_20261022')
    ev = os.path.join(out, 'results', 'apriori_20261022')
    evl = os.path.join(out, 'results', 'inloop_20261022')
    t_all = time.time()
    summ = dict(toy=toy, steps=steps, epochs=epochs, splits=[tr, va], stages={})

    def runs(split):
        R = splits3d.runs_of(split)
        return [(s, M) for s, M, _ in R if rungs is None or M in rungs]
    # 1 data (one process per (setting, rung): ml3d/ctxguard.py)
    t1 = time.time()
    prob_name = 'toy' if toy else 'ctx16'
    gk = dict(max_steps=steps, save_spacing='even:1000')
    st = []
    for split in (tr, va):
        for d, rc in D.generate(split, root, problem=prob_name, isolate=True, **gk):
            st.append((split, d, rc))
    summ['stages']['data'] = dict(wall_s=time.time() - t1, runs=st, counts={sp: D.count(sp, root) for sp in (tr, va)})
    print('== data:', summ['stages']['data']['counts'], file=log, flush=True)
    # 2 train
    t1 = time.time()
    kw = dict(train_split=tr, val_split=va, device='cpu', log=log)
    n2, m2 = T.train_n2('n2_e2e', root, models, arch='dil2t', variant='sep', per_run=None, kmax=None, epochs=epochs,
                        rate_weight=True, **kw)
    n3, m3 = T.train_n3('n3_e2e', root, models, per_run=None, epochs=epochs, **kw)
    e2, me2 = train_est.main('est2_e2e', root, models, per_run=None, epochs=epochs, **kw)
    p1, mp1 = train_pred.main('p1_e2e', root, models, arch='small', variant='full', epochs=epochs, **kw)
    summ['stages']['train'] = dict(wall_s=time.time() - t1, N2=dict(best_val=m2['best_val'], n_train=m2['data']['n_train'],
                                                                     n_val=m2['data']['n_val'], macs=m2['macs_per_point']),
                                   N3=dict(best_val=m3['best_val'], n_train=m3['data']['n_train']),
                                   v2_est=dict(best_val=me2['best_val']),
                                   P1=dict(best_val=mp1['best_val'], n_train=mp1['data']['n_train'],
                                           macs=mp1['macs_per_point']))
    print('== train:', summ['stages']['train'], file=log, flush=True)
    nets = {k: models3d.load_net(os.path.join(models, n)) for k, n in (('N2', 'n2_e2e'), ('N3', 'n3_e2e'), ('P1', 'p1_e2e'))}
    # 3 in-loop data (the first training run again with N_2 in the pass loop; its own process)
    t1 = time.time()
    s0, M0 = runs(tr)[0]
    out3 = D.generate(tr, root, net='n2_e2e', models=models, problem=prob_name, isolate=True, limit=1, **gk)
    summ['stages']['inloop_data'] = dict(wall_s=time.time() - t1, run=out3, counts=D.count(tr + '_loop', root))
    print('== in-loop data:', summ['stages']['inloop_data'], file=log, flush=True)
    # 3b the in-loop retrained pass net (base + '<split>_loop' records: the 1-D NEloop model)
    n2l, m2l = T.train_n2('n2_e2e_loop', root, models, arch='dil2t', variant='sep', per_run=None, kmax=None, epochs=epochs,
                          rate_weight=True, loop=True, **kw)
    assert m2l['data']['loop'] is True
    summ['stages']['train_loop'] = dict(N2loop=dict(best_val=m2l['best_val'], n_train=m2l['data']['n_train']))
    # 4 evaluate
    t1 = time.time()
    a2 = E.apriori_n2(nets['N2'], va, root)
    a3 = E.apriori_n3(nets['N3'], va, root)
    ap = E.apriori_p1(nets['P1'], va, root)
    files = (E.write_tree(ev, 'apriori_N2_' + va, a2, E.N2_COLS, 'Pass net, a priori (validation)', E._apriori_key)
             + E.write_tree(ev, 'apriori_N3_' + va, a3, E.N3_COLS, 'Estimator net, a priori (validation)', E._apriori_key)
             + E.write_tree(ev, 'apriori_P1_' + va, ap, E.P1_COLS, 'Predictor net, a priori (validation)', E._apriori_key))
    sv, Mv = runs(va)[0]
    loop = [r for r in E.inloop_isolated(va, models, {'N2': 'n2_e2e', 'N3': 'n3_e2e', 'P1': 'p1_e2e', 'N2loop': 'n2_e2e_loop'}, evl,
                                          problem=prob_name, max_steps=steps, rungs=[Mv])]
    files += E.write_tree(evl, 'inloop_' + va, loop, E.LOOP_COLS, 'Nets in the loop vs the scheme without nets (validation)',
                          E._inloop_key)
    summ['stages']['evaluate'] = dict(wall_s=time.time() - t1, files=files,
                                      inloop=[{k: r.get(k) for k in E.LOOP_COLS} for r in loop])
    for r in loop:                                        # every arm row names the manifests it loaded
        if r.get('arm') == 'N2loop':
            assert r['net_manifests']['N2loop']['name'] == 'n2_e2e_loop' and r['net_manifests']['N2loop']['loop'], r
    # 5 the in-loop arm as an S5-style row (16^3 JAX-Fluids only): its row names the loop model; a base model is refused
    if not toy:
        from ml3d.v3 import arms as A
        try:
            A.check_net_role('N2loop', nets['N2'].meta)
            raise AssertionError('the in-loop arm accepted a base pass net')
        except ValueError:
            pass
        import subprocess
        aout = evl
        subprocess.run([sys.executable, '-B', '-m', 'ml3d.v3.arms', 'run', '--case', 'TGV16', '--arms', 'rhem3_N2loop',
                        '--models', models, '--n2loop', 'n2_e2e_loop', '--out', aout, '--M', '4', '--repeats', '0'],
                       cwd=SI, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), check=True)
        res = json.load(open(A.row_path(aout, 'rhem3_N2loop', 'TGV16')))
        man = res['rows'][0]['net_manifests']['N2loop']
        assert man['name'] == 'n2_e2e_loop' and man['loop'] is True, man
        summ['stages']['arms_loop'] = dict(row_status=res['rows'][0].get('status'), err_T=res['rows'][0].get('err_T'),
                                           manifest=man)
        print('== in-loop arm row:', summ['stages']['arms_loop'], file=log, flush=True)
    summ['wall_s'] = time.time() - t_all
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'E2E_SUMMARY.json'), 'w') as fh:
        json.dump(summ, fh, indent=1, default=str)
    with open(os.path.join(out, 'E2E_SUMMARY.md'), 'w', encoding='utf-8') as fh:
        fh.write('# 16^3 end-to-end wiring run (%s)\n\nNot results: tiny grid, few steps, 2-3 epochs.\n\n' %
                 ('synthetic gas' if toy else 'JAX-Fluids 16^3 contexts'))
        for f in files:
            fh.write(open(f, encoding='utf-8').read() + '\n')
    print('== done in %.0f s; %s' % (summ['wall_s'], os.path.join(out, 'E2E_SUMMARY.md')), file=log, flush=True)
    return summ


if __name__ == '__main__':
    a = sys.argv[1:]

    def opt(k, d, f=str):
        return f(a[a.index(k) + 1]) if k in a else d
    rg = opt('--rungs', None)
    main(opt('--out', None) or sys.exit('--out required'), toy='--toy' in a, steps=opt('--steps', 4, int),
         epochs=opt('--epochs', 3, int), rungs=[float(x) if '.' in x else int(x) for x in rg.split(',')] if rg else None)
