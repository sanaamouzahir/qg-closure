"""ml3d/v3/arms.py -- the ML arms of the three-step scheme run exactly like the S5 comparator rows (experiments/S5_3d/code/
s5_run.py, imported read-only): the same case object (E31 64^3 context or the 16^3 wiring context, the same RK3
reference), the same cell() measurement (one cold run that compiles and observes the errors at every reference point,
then `repeats` timed runs, wall = median, compile = cold - wall, ledger identical over repeats), the same row schema and
the same output file <case>__<arm>.json -- so s5_run.py `table` and ml3d/perf3d.py read comparators and ML arms alike.

Arms (the scheme rhem3 with nets; nets from <models>/<name>):
  rhem3_N2   the pass-correction net in the pass loop        rhem3_N3   the learned estimate (est='ml')
  rhem3_P1   the learned predictor (pred='ml3')              rhem3_all  the three together
  rhem3_N2loop  the IN-LOOP retrained pass net (the 1-D NEloop arm; Sanaa 2026-10-22): --n2loop NAME must be a model trained
                on base + '<split>_loop' records (manifest data.loop true); a base model there is REFUSED (check_net_role)
  rhem3_N2N3    pass net (out-of-loop training) + learned estimate     (1-D 'SANAA + NN2 + NN3 (out-of-loop training)')
  rhem3_N2loopN3  in-loop retrained pass net + learned estimate        (1-D 'SANAA + NN2 + NN3 (in-loop training)')
  MAIN_ARMS = rhem3_N3, rhem3_N2N3, rhem3_N2loopN3 (the three ML variants of the performance plots)
Every row records the manifest each arm loaded (row['net_manifests']: kind -> name, loop flag, features version).
One process per case (the case context's compiled kernels are per process: ml3d/ctxguard.py).

  python -B -m ml3d.v3.arms run --case TGVL_64 --arms rhem3_N2,rhem3_all --models DIR --n2 NAME --n3 NAME --p1 NAME
                                [--n2loop NAME] --out DIR [--M 10,5] [--cend 200] [--repeats 3] [--force]
Resume-safe: an arm whose <case>__<arm>.json is complete (wall_total_s written, every row finished) is skipped unless --force."""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
S5CODE = os.path.join(SI, 'experiments', 'S5_3d', 'code')
for _d in (SI, S5CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

ARM_KW = {'rhem3_N2': ('N2',), 'rhem3_N3': ('N3',), 'rhem3_P1': ('P1',), 'rhem3_all': ('N2', 'N3', 'P1'),
          'rhem3_N2loop': ('N2loop',),
          # the 1-D v3 arm set (Sanaa 2026-10-22): SANAA + NN3, SANAA + NN2 + NN3 out-of-loop / in-loop training
          'rhem3_N2N3': ('N2', 'N3'), 'rhem3_N2loopN3': ('N2loop', 'N3')}
MAIN_ARMS = ('rhem3_N3', 'rhem3_N2N3', 'rhem3_N2loopN3')


def check_net_role(slot, meta):
    """the in-loop arm loads the IN-LOOP retrained pass net (manifest data.loop true), the base arms a base one"""
    loop = bool((meta.get('data') or {}).get('loop'))
    if slot == 'N2loop' and not (meta.get('kind') == 'N2' and loop):
        raise ValueError('the in-loop arm needs the in-loop retrained pass net (kind N2, data.loop true); %r is kind %s, '
                         'loop %s' % (meta.get('name'), meta.get('kind'), loop))
    if slot == 'N2' and loop:
        raise ValueError('the base pass-net arm loaded an in-loop model %r (use rhem3_N2loop / --n2loop)' % meta.get('name'))
    want = {'N2': 'N2', 'N2loop': 'N2', 'N3': 'N3', 'P1': 'P1'}[slot]
    if meta.get('kind') != want:
        raise ValueError('slot %s needs a %s net, %r is %s' % (slot, want, meta.get('name'), meta.get('kind')))


def manifest_of(n):
    m = n.meta
    return dict(name=m.get('name'), kind=m.get('kind'), loop=bool((m.get('data') or {}).get('loop')),
                features_version=m.get('features_version'), arch=m.get('arch'), variant=m.get('variant'))


def _opts(fields, nets, arm):
    kw = dict(fields=fields)
    for k in ARM_KW[arm]:
        n = nets.get(k)
        if n is None:
            raise ValueError('arm %s needs the %s net' % (arm, k))
        check_net_role(k, n.meta)
        if k in ('N2', 'N2loop'):
            kw['pass_net'] = n
        elif k == 'N3':
            kw.update(est_net=n, est='ml')
        else:
            kw.update(pred_net=n, pred='ml3')
    return kw


def _complete(path):
    try:
        res = json.load(open(path))
    except (OSError, ValueError):
        return False
    return 'wall_total_s' in res and res.get('rows') and all('status' in r for r in res['rows'])


def run(case_name, arms, models, names, out, M=None, cend=None, repeats=3, force=False):
    import s5_run as S5
    from ml3d import ctxguard, models3d
    from ml3d.fields3d import Fields
    os.makedirs(out, exist_ok=True)
    t0w = time.perf_counter()
    case = S5.Case(case_name)
    ctxguard.fresh_context_caches(case.cx.ops)
    fields = Fields.from_context(case.cx, case.prob.w)
    nets = {k: models3d.load_net(os.path.join(models, v)) for k, v in names.items() if v}
    if cend:
        case.spec = dict(case.spec, cend=float(cend))
    Ms = M or case.spec['M']
    import jax
    for arm in arms:
        fout = row_path(out, arm, case_name)
        if not force and _complete(fout):
            print('== %s %s: complete, skipped (resume)' % (case_name, arm), flush=True)
            continue
        opts = _opts(fields, nets, arm)
        from ml3d import schemeopts
        base, start1d, newton_mode = schemeopts.base_opts()   # ruling (4): the 1-D data-lane rules in every arm
        opts = dict(base, **opts)
        if start1d:
            case.spec = dict(case.spec, start=start1d)
        man = {k: manifest_of(nets[k]) for k in ARM_KW[arm]}
        S5.RUNNERS[arm] = (lambda c, m, obs=None, _o=opts: S5.run_rhem3(c, m, obs=obs, opts=dict(_o, start=c.spec['start'])))
        res = dict(case=case_name, scheme=arm, rows=[], job=os.environ.get('SLURM_JOB_ID'),
                   node=os.environ.get('SLURMD_NODENAME'), info=case.info, gpu=str(jax.devices()[0].device_kind),
                   jax=jax.__version__, x64=bool(jax.config.read('jax_enable_x64')), name=case.spec['name'],
                   net_manifests=man)
        for m in Ms:
            try:
                row = S5.cell(case, arm, m, repeats)
            except Exception as ex:                          # noqa: BLE001  one rung's failure is a row
                row = dict(case=case_name, scheme=arm, M=m, status='error:%s' % type(ex).__name__, error=str(ex)[:2000],
                           traceback=traceback.format_exc()[-4000:])
            row['net_manifests'] = man
            row['scheme_opts'] = {k: v for k, v in opts.items() if k != 'fields' and not hasattr(v, 'infer')}
            row['newton_mode'] = newton_mode
            row['counters_1d'] = schemeopts.counters_1d(row.get('counters'))
            res['rows'].append(row)
            print('== %s %s x%s: %s  err_T %s  f %s  wall %s' % (case_name, arm, m, row.get('status'), row.get('err_T'),
                                                                  row.get('f_count'), row.get('wall_s')), flush=True)
            _dump(S5.jsonable(res), fout)
        S5.orders(res['rows'])
        ctxguard.assert_caches_current(case.cx.ops)
        res['wall_total_s'] = time.perf_counter() - t0w
        _dump(S5.jsonable(res), fout)
        _md(res, fout)
    return 0


def row_path(out, arm, case_name):
    """V:/PLAN_3D_SAVE_TREE.md: <out = results/inloop_20261022>/<arm>/<case>/json/<case>__<arm>.json (+ md/<case>__<arm>.md)"""
    d = os.path.join(out, arm, case_name, 'json')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, '%s__%s.json' % (case_name, arm))


MD_COLS = ('M', 'status', 'err_T', 'f_count', 'wall_s', 'Cmeas', 'steps', 'passes_mean', 'halvings')


def _md(res, fout):
    d = os.path.join(os.path.dirname(os.path.dirname(fout)), 'md')
    os.makedirs(d, exist_ok=True)
    L = ['### %s, arm %s (nets: %s)' % (res.get('name') or res.get('case'), res.get('scheme'),
                                       ', '.join('%s=%s' % (k, (v or {}).get('name')) for k, v in
                                                 (res.get('net_manifests') or {}).items())), '',
         '| ' + ' | '.join(MD_COLS) + ' |', '|' + '---|' * len(MD_COLS)]
    for r in res.get('rows', []):
        L.append('| ' + ' | '.join(('%.3g' % r[c]) if isinstance(r.get(c), float) else str(r.get(c, '-')) for c in MD_COLS)
                 + ' |')
    tmp = os.path.join(d, os.path.basename(fout)[:-5] + '.md.tmp')
    with open(tmp, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(L) + '\n')
    os.replace(tmp, tmp[:-4])


def _dump(obj, path):
    """atomic: write path.tmp then replace (a killed job never leaves a half-written row file)"""
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a or a[0] in ('-h', '--help') or '--help' in a:
        print(__doc__)
        sys.exit(0)

    def opt(k, d, f=str):
        return f(a[a.index(k) + 1]) if k in a else d
    if not a or a[0] != 'run':
        raise SystemExit(__doc__)
    Mv = opt('--M', None)
    sys.exit(run(opt('--case', None), opt('--arms', 'rhem3_all').split(','), opt('--models', os.environ.get('ML3D_MODELS')),
                 {k: opt('--' + k.lower(), None) for k in ('N2', 'N3', 'P1', 'N2loop')}, opt('--out', None),
                 M=[float(x) if '.' in x else int(x) for x in Mv.split(',')] if Mv else None, cend=opt('--cend', None),
                 repeats=opt('--repeats', 3, int), force='--force' in a))
