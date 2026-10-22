"""ml3d/v3/evaluate.py -- evaluation of the 3-D nets: the A-PRIORI tables (on the records of a split) and the IN-LOOP runs
(the nets inside the three-step scheme against the scheme without nets), per (case, N, rung) -- one row per run, never
pooled (an 'all' row appears only after the full table, as a footnote line).  The 3-D counterpart of the a-priori and
in-loop parts of HOI ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/evaluate.py (+ the band table of its train.py, the
estimator ratio and the predictor gain of the v2 validation).

A-priori (records of data.py, models of train.py):
  N_2   per run: crops, explained variance of the target 1 - |y - net|^2 / |y|^2 (all, and per contraction-rate band
        0-0.01, 0.01-0.1, 0.1-0.4, 0.4-1 -- the band table), and the a-priori Newton gain
        G = |(u + dup + s net - u*) / s|_2 / |(u + dup - u*) / s|_2 (median, max) over the crops, in the target's per-field
        units s: < 1 means the corrected pass is closer to the fixed point than the plain Picard pass
  N_3   per run: e_ML / e_sharp with e_ML = e_bound 10^min(0, net(z)) (min, median, max, share in [0.5, 1]); e_ML <= e_bound
        by construction (checked)
  P_1   per run (the steps with fields): predictor gain |u_P - u1|_w / |u_Q - u1|_w (median, max, share < 1), u_Q the quintic,
        and the same against the scheme's own recorded predictor uP (the rational predictor of the generating run)
In-loop (a problem factory (setting, M) -> make_problem tuple; ORCD: data.make_problem; laptop: the 16^3 context or
ml3d/toy3d.py): for every (setting, rung) the base scheme and each arm run from the same state over the same window
(march3, the production restart rule); per row: status, accepted three-step steps, passes per step (mean, max), f and J v
counts, real / complex solves, net calls, predictor fallbacks, wall, and err_vs_base = |u_arm(T) - u_base(T)|_w /
|u_base(T)|_w (the arm against the scheme without nets; the RK3-reference error at T is the ORCD job's, not this table's).
Arms: 'base' (no net), 'N2' (pass net), 'N3' (est='ml'), 'P1' (pred='ml3'), 'all' (the three).

  python -B -m ml3d.v3.evaluate apriori <split> --root DATA --models MODELS [--n2 NAME] [--n3 NAME] [--p1 NAME] --out DIR
  python -B -m ml3d.v3.evaluate inloop <split> --models MODELS [--n2 ..] [--n3 ..] [--p1 ..] --out DIR [--cases ..]
        [--max-steps 20] [--problem e31|ctx16|toy] [--arms base,N2,N3,P1,all]   (one process per (setting, rung))"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)

from ml3d import features3d as F  # noqa: E402
from ml3d import io3d, splits3d  # noqa: E402

BANDS = ((0.0, 1e-2), (1e-2, 1e-1), (1e-1, 0.4), (0.4, 1.0))


def _stats(v):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    if not len(v):
        return dict(n=0, min=None, median=None, max=None)
    return dict(n=int(len(v)), min=float(v.min()), median=float(np.median(v)), max=float(v.max()))


def _load(models, name):
    if not name:
        return None
    from ml3d import models3d
    return models3d.load_net(os.path.join(models, name))


def _run_dirs(split, root, cases=None):
    for case, lab, d, m in io3d.runs(root, split, cases) or []:
        if m.get('finished'):
            yield case, lab, d, m


# ------------------------------------------------------------------------------------------------ a priori
def apriori_n2(net, split, root, cases=None, per_run=None, kmax=None, seed=0):
    from ml3d.v3 import train as T
    consts = tuple(np.asarray(c) for c in net.meta['consts'])
    rows = []
    for case, lab, d, m in _run_dirs(split, root, cases):
        R = T.load_passes(split, root, [case], None, per_run, kmax, seed)
        R = [r for r in R if r['label'] == lab]
        X, C, Y, Q, _ = T.build_n2(R, consts, kmax)
        if not X:
            rows.append(dict(case=case, label=lab, N=m['setting'].get('N'), rung=m.get('rung'), crops=0))
            continue
        P = T._predict(net, X, C)
        res = np.array([float(np.mean((p - y) ** 2)) for p, y in zip(P, Y)])
        tot = np.array([float(np.mean(np.asarray(y, dtype=np.float64) ** 2)) for y in Y])
        row = dict(case=case, label=lab, N=m['setting'].get('N'), rung=m.get('rung'), crops=len(X),
                   ev_all=float(1 - res.mean() / tot.mean()) if tot.mean() > 0 else None)
        for lo, hi in BANDS:
            sel = (Q >= lo) & (Q < hi)
            row['ev_q[%g,%g)' % (lo, hi)] = (float(1 - res[sel].mean() / tot[sel].mean())
                                              if sel.sum() and tot[sel].mean() > 0 else None)
            row['n_q[%g,%g)' % (lo, hi)] = int(sel.sum())
        # Newton gain in units of s: |y - net| / |y| per crop, y = (u* - u - dup)/s  ->  |u + dup + s net - u*| / |u + dup - u*|
        g = [float(np.sqrt(np.sum((p - y) ** 2) / max(np.sum(np.asarray(y, dtype=np.float64) ** 2), 1e-300)))
             for p, y in zip(P, Y)]
        st = _stats(g)
        row.update(gain_median=st['median'], gain_max=st['max'], share_gain_lt1=float(np.mean(np.array(g) < 1.0)))
        rows.append(row)
    return rows


def apriori_n3(net, split, root, cases=None):
    from ml3d.v3 import train as T
    mu, sd = np.asarray(net.meta['mu']), np.asarray(net.meta['sd'])
    rows = []
    for case, lab, d, m in _run_dirs(split, root, cases):
        for mm, S, _ in T.load_steps(split, root, [case]):
            if mm['label'] != lab:
                continue
            ratios, viol = [], 0
            for i in range(len(S['h'])):
                es, f = float(S['e_sharp'][i]), np.asarray(S['feats'][i], dtype=float)
                if not (np.isfinite(es) and es > 0 and np.all(np.isfinite(f))):
                    continue
                eb = 10 ** f[0]
                e_ml = eb * 10 ** min(0.0, float(net.infer((f - mu) / sd)))
                viol += int(e_ml > eb * (1 + 1e-12))
                ratios.append(e_ml / es)
            st = _stats(ratios)
            r = np.array(ratios)
            rows.append(dict(case=case, label=lab, N=m['setting'].get('N'), rung=m.get('rung'), steps=st['n'],
                             ratio_min=st['min'], ratio_median=st['median'], ratio_max=st['max'],
                             share_in_0p5_1=float(np.mean((r >= 0.5) & (r <= 1.0))) if len(r) else None,
                             bound_violations=viol))
    return rows


def apriori_p1(net, split, root, cases=None):
    from ml3d.v3 import train as T
    import jax.numpy as jnp
    rows = []
    for case, lab, d, m in _run_dirs(split, root, cases):
        wl = (m.get('fields') or {}).get('w')
        w = None if wl is None else np.asarray(wl, dtype=np.float64).reshape((-1, 1, 1, 1))
        for mm, S, fl in T.load_steps(split, root, [case], with_fields=True):
            if mm['label'] != lab:
                continue
            gq, gr = [], []
            for i, f in enumerate(fl):
                if f is None:
                    continue
                g = {k: np.asarray(v, dtype=np.float64) for k, v in f.items()}
                h, dx = float(S['h'][i]), tuple(S['dx'][i])
                z = np.zeros_like(g['d_uq'])                 # states relative to u_n (stored float64-formed differences)
                x, c, sQ = F.pred_channels3(g['d_uq'], g['d_um'], z, g['fq'], g['fm'], g['fn'], h, g['kappa'],
                                            g.get('vel'), dx, consts=net.meta.get('consts'), xp=np)
                uQ = F.quintic_u(g['d_uq'], g['d_um'], z, g['fq'], g['fm'], g['fn'], h)
                y = np.asarray(net.apply_batch(net.params, jnp.asarray(x[None], jnp.float32),
                                               jnp.asarray(c[None], jnp.float32))[0], dtype=np.float64)
                uP = uQ + sQ[:, None, None, None] * y
                den = float(F.wnorm(uQ - g['d_u1'], w))
                gq.append(float(F.wnorm(uP - g['d_u1'], w)) / max(den, 1e-300))
                gr.append(float(F.wnorm(uP - g['d_u1'], w)) / max(float(F.wnorm(g['d_uP'] - g['d_u1'], w)), 1e-300))
            a, b = _stats(gq), _stats(gr)
            rows.append(dict(case=case, label=lab, N=m['setting'].get('N'), rung=m.get('rung'), steps=a['n'],
                             gain_vs_quintic_median=a['median'], gain_vs_quintic_max=a['max'],
                             share_better_than_quintic=float(np.mean(np.array(gq) < 1.0)) if gq else None,
                             gain_vs_recorded_median=b['median'], gain_vs_recorded_max=b['max']))
    return rows


# ------------------------------------------------------------------------------------------------ in loop
ARMS = ('base', 'N2', 'N3', 'P1', 'all', 'N2loop', 'N2N3', 'N2loopN3')
ARM_SLOTS = {'base': (), 'N2': ('N2',), 'N3': ('N3',), 'P1': ('P1',), 'all': ('N2', 'N3', 'P1'), 'N2loop': ('N2loop',),
             'N2N3': ('N2', 'N3'), 'N2loopN3': ('N2loop', 'N3')}


def _arm_kw(arm, nets):
    """the RHEM3 options of an arm; every net checked for its role (ml3d/v3/arms.check_net_role: the 'N2loop' arm needs the
    in-loop retrained pass net, the 'N2' arm a base one)"""
    from ml3d.v3.arms import check_net_role
    for k in ARM_SLOTS[arm]:
        if nets.get(k) is not None:
            check_net_role(k, nets[k].meta)
    if any(nets.get(k) is None for k in ARM_SLOTS[arm]):  # an arm runs only with every net it names
        return {}
    kw = {}
    for k in ARM_SLOTS[arm]:
        if k in ('N2', 'N2loop'):
            kw['pass_net'] = nets[k]
        elif k == 'N3':
            kw.update(est_net=nets[k], est='ml')
        else:
            kw.update(pred_net=nets[k], pred='ml3')
    return kw


def run_arm(prob, fields, u0, t0, dt, t_end, rule, arm, nets, scheme_opts=None):
    from integrators.scheme import march3, rhem3
    kw = _arm_kw(arm, nets)
    if arm != 'base' and not kw:
        return None
    from ml3d import schemeopts
    base, start1d, newton_mode = schemeopts.base_opts()   # ruling (4): the 1-D data-lane rules in every arm
    so = dict(base, **(scheme_opts or {}))
    rule = start1d or rule
    sch = rhem3.RHEM3(prob, fields=fields, start=rule, **so, **kw)
    t1 = time.perf_counter()
    res = march3.march(sch, u0, t0, dt, t_end, start=rule)
    wall = time.perf_counter() - t1
    if hasattr(prob, 'ops'):
        from ml3d import ctxguard
        ctxguard.assert_caches_current(prob.ops)
    three = [r for r in res['records'] if r.get('kind') == 'three_step' and r.get('status') == 'accepted']
    macro = [r for r in res['records'] if r.get('status') == 'accepted'
             and r.get('kind') in ('three_step', 'three_step_substep_fallback')]   # the post-start macro steps
    np_ = [r.get('npass') or 0 for r in three]
    tot = sch.led.totals_by_key()
    c = sch.cnt.d
    from ml3d.v3.arms import manifest_of
    from ml3d.v3 import data as D
    man = {k: manifest_of(nets[k]) for k in ARM_SLOTS[arm] if nets.get(k) is not None}
    return dict(arm=arm, net_manifests=man, scheme_opts=so, newton_mode=newton_mode, start=rule,
                counters_1d=schemeopts.counters_1d(dict(sch.cnt.d)), status=res['status'], u=res['u'], t=res['t'], steps=len(three),
                passes_mean=float(np.mean(np_)) if np_ else None, passes_max=int(max(np_)) if np_ else None,
                n_f=c.get('n_f'), n_J=c.get('n_J'), solves_r=tot.get('solve_r', 0), solves_c=tot.get('solve_c', 0),
                n_NN=c.get('n_NN', 0), n_predfb=c.get('n_predfb', 0), halvings=len(res['halvings']), wall_s=wall,
                nsteps=len(macro), nsubfb=c.get('n_subfb', 0), fail_reason=res.get('fail_reason'),
                rejected_regime=D.rejected_regime(c.get('n_subfb', 0), len(macro)))


def inloop(settings_runs, factory, nets, arms=ARMS, scheme_opts=None, max_steps=20):
    """settings_runs: [(setting, M)]; factory(setting, M, max_steps) -> make_problem tuple.  Returns rows (one per
    (setting, M, arm))."""
    rows = []
    for s, M in settings_runs:
        prob, fields, u0, t0, dt, t_end, rule, info = factory(s, M, max_steps)
        lab = splits3d.run_label(s['case'], s['kappa0'], s['N'], M)
        if 'not_run' in info:
            rows.append(dict(case=s['case'], label=lab, N=s['N'], rung=M, arm='base', status=info['not_run']))
            continue
        base = None
        for arm in arms:
            r = run_arm(prob, fields, u0, t0, dt, t_end, rule, arm, nets, scheme_opts)
            if r is None:
                continue
            if arm == 'base':
                base = r
            u = r.pop('u')
            if base is not None and r['status'] in ('ok', 'ok_halved') and abs(r['t'] - base['t']) <= 1e-12 * abs(base['t']):
                ub = base['u'] if arm != 'base' else u
                r['err_vs_base'] = float(prob.norm(u - ub)) / max(float(prob.norm(ub)), 1e-300)
            else:
                r['err_vs_base'] = None
            if arm == 'base':
                base['u'] = u
            rows.append(dict(case=s['case'], label=lab, N=s['N'], rung=M, dt=float(dt), **r))
    return rows


def inloop_isolated(split, models, names, out, problem='e31', cases=None, max_steps=20, arms=ARMS, timeout_s=None,
                    rungs=None):
    """the in-loop table with ONE process per (setting, rung) (`python -B -m ml3d.v3.evaluate inloop-one ...`; see
    ml3d/ctxguard.py); names = {'N2': model name, 'N3': .., 'P1': ..}; returns the rows of every run"""
    import subprocess
    os.makedirs(out, exist_ok=True)
    rows = []
    for s, M, lab in splits3d.runs_of(split):
        if (cases and s['case'] not in cases) or (rungs and M not in rungs):
            continue
        f = os.path.join(out, RESUME_DIR, 'inloop_one_%s.json' % lab)
        if os.path.exists(f):                             # resume: this run's rows are complete (written atomically)
            rows += json.load(open(f))
            continue
        cmd = [sys.executable, '-B', '-m', 'ml3d.v3.evaluate', 'inloop-one', split, '--label', lab, '--problem', problem,
               '--out', out, '--max-steps', str(max_steps), '--arms', ','.join(arms)]
        if models:
            cmd += ['--models', models]
        for k, v in (names or {}).items():
            if v:
                cmd += ['--' + k.lower(), v]
        try:
            rc = subprocess.run(cmd, cwd=SI, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
        if os.path.exists(f):
            rows += json.load(open(f))
        else:
            rows.append(dict(case=s['case'], label=lab, N=s['N'], rung=M, arm='-', status='process exit %s' % rc))
    return rows


# ------------------------------------------------------------------------------------------------ tables
def md_table(rows, cols, title=None):
    out = []
    if title:
        out.append('### ' + title)
        out.append('')
    out.append('| ' + ' | '.join(cols) + ' |')
    out.append('|' + '---|' * len(cols))
    for r in rows:
        out.append('| ' + ' | '.join(_fmt(r.get(c)) for c in cols) + ' |')
    return '\n'.join(out) + '\n'


def _fmt(v):
    if v is None:
        return '-'
    if isinstance(v, float):
        return '%.3g' % v
    return str(v)


def _atomic(path, text):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(text)
    os.replace(tmp, path)


def write_tree(out, name, rows, cols, title, keys):
    """the save tree of V:/PLAN_3D_SAVE_TREE.md: one json + md per group of rows, in out/<k1>/<k2>/{json,md}/<name>.{json,md};
    keys = a function row -> (k1, k2) (a-priori: (case, 'N<size>'); in-loop: (arm, case)); returns the md paths"""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(str(k) for k in keys(r)), []).append(r)
    paths = []
    for g, rs in sorted(groups.items()):
        d = os.path.join(out, *g)
        os.makedirs(os.path.join(d, 'json'), exist_ok=True)
        os.makedirs(os.path.join(d, 'md'), exist_ok=True)
        _atomic(os.path.join(d, 'json', name + '.json'), json.dumps(rs, indent=1, default=str))
        _atomic(os.path.join(d, 'md', name + '.md'), md_table(rs, cols, '%s (%s)' % (title, ', '.join(g))))
        paths.append(os.path.join(d, 'md', name + '.md'))
    return paths


def _apriori_key(r):
    return (r.get('case'), 'N%s' % r.get('N'))


def _inloop_key(r):
    return (r.get('arm'), r.get('case'))


RESUME_DIR = '_runs'      # out/_runs/inloop_one_<run label>.json: the per-run resume files of the in-loop table


def write(out, name, rows, cols, title):
    """json + md of a table, each written atomically (a killed job never leaves a half-written table)"""
    os.makedirs(out, exist_ok=True)
    _atomic(os.path.join(out, name + '.json'), json.dumps(rows, indent=1, default=str))
    _atomic(os.path.join(out, name + '.md'), md_table(rows, cols, title))
    return os.path.join(out, name + '.md')


N2_COLS = ['case', 'N', 'rung', 'crops', 'ev_all'] + ['ev_q[%g,%g)' % b for b in BANDS] + ['gain_median', 'gain_max',
                                                                                            'share_gain_lt1']
N3_COLS = ['case', 'N', 'rung', 'steps', 'ratio_min', 'ratio_median', 'ratio_max', 'share_in_0p5_1', 'bound_violations']
P1_COLS = ['case', 'N', 'rung', 'steps', 'gain_vs_quintic_median', 'gain_vs_quintic_max', 'share_better_than_quintic',
           'gain_vs_recorded_median']
LOOP_COLS = ['case', 'N', 'rung', 'arm', 'status', 'steps', 'passes_mean', 'passes_max', 'n_f', 'n_J', 'solves_r',
             'solves_c', 'n_NN', 'n_predfb', 'nsubfb', 'rejected_regime', 'halvings', 'err_vs_base', 'wall_s', 'fail_reason']


def _cli(a):
    if not a or a[0] in ('-h', '--help') or '--help' in a:
        print(__doc__)
        raise SystemExit(0)
    cmd, split = a[0], a[1]

    def opt(k, d, f=str):
        return f(a[a.index(k) + 1]) if k in a else d
    models = opt('--models', os.environ.get('ML3D_MODELS'))
    out = opt('--out', None)
    if not out:
        raise SystemExit('--out is required')
    nets = {k: _load(models, opt('--' + k.lower(), None)) for k in ('N2', 'N3', 'P1', 'N2loop')}
    cs = opt('--cases', None)
    cs = cs.split(',') if cs else None
    if cmd == 'apriori':
        root = opt('--root', os.environ.get('ML3D_DATA'))
        tag = '_' + opt('--tag', '') if opt('--tag', '') else ''
        if nets['N2']:
            print('\n'.join(write_tree(out, 'apriori_N2%s_%s' % (tag, split), apriori_n2(nets['N2'], split, root, cs), N2_COLS,
                                        'Pass net %s, a priori, split %s' % (nets['N2'].meta.get('name'), split), _apriori_key)))
        if nets['N3']:
            print('\n'.join(write_tree(out, 'apriori_N3%s_%s' % (tag, split), apriori_n3(nets['N3'], split, root, cs), N3_COLS,
                                        'Estimator net %s, a priori, split %s' % (nets['N3'].meta.get('name'), split),
                                        _apriori_key)))
        if nets['P1']:
            print('\n'.join(write_tree(out, 'apriori_P1%s_%s' % (tag, split), apriori_p1(nets['P1'], split, root, cs), P1_COLS,
                                        'Predictor net %s, a priori, split %s' % (nets['P1'].meta.get('name'), split),
                                        _apriori_key)))
    elif cmd == 'inloop':                                 # one process per (setting, rung)
        rows = inloop_isolated(split, models, {k: opt('--' + k.lower(), None) for k in ('N2', 'N3', 'P1', 'N2loop')}, out,
                               problem=opt('--problem', 'e31'), cases=cs, max_steps=opt('--max-steps', 20, int),
                               arms=tuple(opt('--arms', ','.join(ARMS)).split(',')))
        print('\n'.join(write_tree(out, 'inloop_' + split, rows, LOOP_COLS,
                                    'Nets in the loop vs the scheme without nets, split ' + split, _inloop_key)))
    elif cmd == 'inloop-one':                             # one run in THIS process (spawned by inloop)
        from ml3d.v3 import data as D
        lab = opt('--label', None)
        R = [(s, M) for s, M, l2 in splits3d.runs_of(split) if l2 == lab]
        if not R:
            raise SystemExit('inloop-one: no run %r in split %s' % (lab, split))
        rows = inloop(R, D.factory(opt('--problem', 'e31')), {k: v for k, v in nets.items() if v is not None},
                      arms=tuple(opt('--arms', ','.join(ARMS)).split(',')), max_steps=opt('--max-steps', 20, int))
        os.makedirs(os.path.join(out, RESUME_DIR), exist_ok=True)
        _atomic(os.path.join(out, RESUME_DIR, 'inloop_one_%s.json' % lab), json.dumps(rows, indent=1, default=str))
    else:
        raise SystemExit('commands: apriori | inloop | inloop-one')


if __name__ == '__main__':
    _cli(sys.argv[1:])
