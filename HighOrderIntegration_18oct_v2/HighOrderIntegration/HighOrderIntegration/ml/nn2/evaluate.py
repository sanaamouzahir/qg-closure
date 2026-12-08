"""ml/nn2/evaluate.py — epsilon of a trained NN2 on any record source, by q band / family / error mode / history,
and the side-by-side of several models (design A vs B, sampled vs in-loop) on the same records.

  python -m HighOrderIntegration.ml.nn2.evaluate <model> [<model2> ...] --records sampled:val --shards DIR [--workers W]   (streaming, bounded RAM)
  python -m HighOrderIntegration.ml.nn2.evaluate <model> [<model2> ...] --records sampled:val[,inloop:<arm>:val] [--families F3,F4]
                                                 [--sampled-root DIR] [--inloop-root DIR] [--out-dir DIR] [--model-out <model>=<DIR> ...]
Prints one table per model and a comparison table (median epsilon per q band). Writes <out-dir>/<models>.json (default
results/nn2_eval). The records' velocity_convention must be the model's (else refused). Pure numpy, CPU."""
import sys, os, json, numpy as np
from ... import paths
from . import train as T, features as F

load_model = T.load_model          # one checked loader (train.load_model), also used by the scheme (rhem3 nn2 branch)

def evaluate(name, records_spec, families=None, sampled_root=None, inloop_root=None):
    net, meta = load_model(name); recs = T.load_sources(records_spec, families, sampled_root, inloop_root)
    if not recs: raise SystemExit(f'no records for {records_spec}')
    if T.record_convention(recs, records_spec) != meta['velocity_convention']: raise SystemExit(f'{name}: records velocity_convention differs from the model velocity_convention {meta["velocity_convention"]!r}')
    X, Y, W, M = T.build(recs, meta['design'], meta['global_ch']); G = T.group_by_n(X, Y, W, M)
    return T.eps_tables(net, G), meta

def main(models, records_spec, families=None, sampled_root=None, inloop_root=None, out_dir=None, model_dirs=None, shards=None, workers=1):
    """model_dirs {model: dir}: each model's evaluation tables (csv + json) and the side-by-side comparison go into its own dir.
    shards DIR: the validation split of the memory-mapped shards (stream.evaluate_models, bounded RAM; records_spec is then a label)"""
    out = {}; S = None
    if shards:
        from . import stream
        S = stream.evaluate_models(models, shards, workers)
    for m in models:
        tab, meta = S[m] if S else evaluate(m, records_spec, families, sampled_root, inloop_root); out[m] = dict(meta=dict(design=meta['design'], global_ch=meta['global_ch'], macs=meta['macs_per_point']), tables=tab)
        print(f"\n{m}  (design {meta['design']}, global_ch {meta['global_ch']}, {meta['macs_per_point']} MAC/cell)  n = {tab['overall']['n']}  median eps {tab['overall']['median']:.3f}  p90 {tab['overall']['p90']:.3f}")
        for sec in ('by_q_band', 'by_family', 'by_mode', 'by_history'):
            print(f"  {sec}: " + '  '.join(f"{k}: {v['median']:.3f} (n {v['n']})" for k, v in tab[sec].items()))
    if len(models) > 1:
        bands = sorted({k for m in out for k in out[m]['tables']['by_q_band']})
        print('\nmedian epsilon per q band'); print('  model'.ljust(34) + ''.join(b.rjust(14) for b in bands))
        for m in models: print(f"  {m:32s}" + ''.join(f"{out[m]['tables']['by_q_band'].get(b, {}).get('median', float('nan')):14.3f}" for b in bands))
    from . import report
    for m, dm in (model_dirs or {}).items():
        for fp in report.write_evaluation(dm, m, out[m]['tables'], records_spec) + (report.write_comparison(dm, out, records_spec) if len(models) > 1 else []): print('wrote', fp)
    if out_dir or not model_dirs:
        d = out_dir or os.path.join(paths.RESULTS, 'nn2_eval'); os.makedirs(d, exist_ok=True)
        fp = os.path.join(d, '__'.join(models) + '.json'); json.dump(out, open(fp, 'w'), indent=1); print('wrote', fp)
    return out

if __name__ == '__main__':
    a = sys.argv[1:]; i = a.index('--records'); models = a[:i]; spec = a[i + 1]
    opt = lambda k: a[a.index(k) + 1] if k in a else None
    fam = opt('--families').split(',') if '--families' in a else None
    md = dict(a[i + 1].split('=', 1) for i, k in enumerate(a) if k == '--model-out')     # --model-out <model>=<dir> (repeatable)
    main(models, spec, fam, opt('--sampled-root'), opt('--inloop-root'), opt('--out-dir'), md or None, opt('--shards'), int(opt('--workers') or 1))
