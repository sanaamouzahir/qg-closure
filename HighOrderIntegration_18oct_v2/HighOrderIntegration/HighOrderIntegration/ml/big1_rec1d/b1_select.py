"""b1_select.py -- census rows and the section-7 selection for d = 1 with THE SAME CODE as 3-D (read-only S5 tree):
  bn_census.read_solver_dir   per-step rows (class, class_alt17, gate-open ks, rates, d_over_floor, third) from the 3-D solver format
                              (b1_rec.write_census_run writes solves.csv / steps.csv / row.json in that format)
  v2_stageb.class_v2          class_v2 (alt17 + ruling 17: exit-rule rejects -> L / E), index and count readings
  v2_stageb.derived_config    eligible += E, E quota
  bn_select.select_steps      the steps (quotas, thirds, seeds, round-robin, 'add rungs' flags)
  bn_select.netoff_passes     the passes (first gate-open + one seeded random, >= 2 floors)
The S5 modules are imported from --s5-tree (experiments/S5_3d of a cleared commit); sys.path is restored after the import.

1-D mapping of the 3-D columns (documented, no other change):
  case      = the configuration (setting x M), e.g. F1_n1__M512; pooled over its rungs (the 3-D case was pooled over rungs too)
  flow      = '1D'; kappa0 = the setting's kappa0; split = FIT (training rows of 5.1) | SELECT (validation rows of 5.2)
  n         = 0-based full-step index after the start (3-D: len(rec.steps) at the step's start)
  reason    = theta | floor (accepted: theta test | threshold 3e-10 nu) | rate_gt1 | pass_cap | pass_budget (exit rule, B = 19) |
              non_finite | inadmissible_state (accepted corrections refused by the accept guard -> fallback) | other
  nu        = 1 + |u_P| (the attempt's own; floor = 3e-10 nu, the 1-D threshold); rates = |d_k| / |d_(k-1)| (no net: q_Phi)
  ch19..25  = 3-D scalar channels: empty in 1-D
QUOTAS (section 7 rule for d = 1; lead's proposal, every value configurable): FIT per case M 150 / S 200 / L 150 / E 150;
SELECT tail 17 per class per FIT case; SELECT case 100 per class.  bn_select computes the tail quota as tail_netoff / nFIT /
n_classes and the select-case quota as select_case_netoff / n_classes, so the config holds tail_netoff = 17 x 4 x nFIT and
select_case_netoff = 100 x 4 (the per-class values are what the brief fixes; the totals follow).
PIECES (1-D only; not in the class quotas): for a selected step whose first full attempt was rejected (L / E), every fallback piece
(rhem2 one-step solve, every halving depth) gets its own gate: k >= 2, 0.4 < q_k <= 2.5 (q_k = |d_k| / |d_(k-1)| of the piece),
not the pass the piece stopped on (accepted piece), |d_k| >= 2 x the piece floor (piece floor = piece tolerance 1e-7 x nu_piece,
nu_piece = 1 + |u_0 of the piece's pass 0| -- the piece's own accept test); picks first + one seeded random per piece."""
import copy
import hashlib
import json
import os
import random
import sys

S5_MODS = None
QUOTA_DEFAULT = dict(fit=dict(M=150, S=200, L=150, E=150), tail_per_class=17, select_case_per_class=100)
PIECE_SEED_TAG = 'netoff_piece'


def s5(tree):
    """(bn_census, bn_classes, bn_select, v2_stageb, n2d3_core, n2d3_names) of the S5 tree (experiments/S5_3d)"""
    global S5_MODS
    if S5_MODS is not None:
        return S5_MODS
    tree = os.path.abspath(tree)
    keep = list(sys.path)
    try:
        for d in (os.path.join(tree, 'nn2_inloop1', 'benign_v1'), os.path.join(tree, 'v2_trainer_20261122'),
                  os.path.join(tree, 'nn2_data_v3', 'code')):
            if not os.path.isdir(d):
                raise SystemExit('b1_select: S5 tree has no %s' % d)
            sys.path.insert(0, d)
        import bn_census as BN
        import bn_classes as BC
        import bn_select as BS
        import v2_stageb as VS
        import n2d3_core as NK
        import n2d3_names as NM
    finally:
        sys.path[:] = keep
    for m in (BN, BC, BS, VS, NK, NM):
        if not os.path.abspath(m.__file__).startswith(tree):
            raise SystemExit('b1_select: %s imported from %s, not the S5 tree %s' % (m.__name__, m.__file__, tree))
    S5_MODS = (BN, BC, BS, VS, NK, NM)
    return S5_MODS


def config(tree, fit_cases, quota=None):
    """the S5 selection config (nn2_inloop1/benign_v1/bn_config_v2.json) with the 1-D split and quotas -> (cfg, derived cfg)"""
    BN, BC, BS, VS, NK, NM = s5(tree)
    p = os.path.join(tree, 'nn2_inloop1', 'benign_v1', 'bn_config_v2.json')
    raw = open(p, 'rb').read()
    cfg = json.loads(raw)
    q = copy.deepcopy(QUOTA_DEFAULT)
    if quota:
        for k, v in quota.items():
            if isinstance(v, dict):
                q[k].update(v)
            else:
                q[k] = v
    el = list(cfg['classes_alt17']['eligible']) + ['E']
    cfg['split'] = dict(FIT={'1D': list(fit_cases)}, SELECT={'1D': []}, TEST={'1D': []}, select_tail_frac=cfg['split']['select_tail_frac'])
    cfg['quotas']['fit_per_case_per_round'] = {k: int(q['fit'][k]) for k in ('M', 'S', 'L')}
    cfg['quotas']['select']['tail_netoff'] = int(q['tail_per_class']) * len(el) * len(fit_cases)
    cfg['quotas']['select']['select_case_netoff'] = int(q['select_case_per_class']) * len(el)
    cfg['b1_rec1d'] = dict(source=p, source_sha256=hashlib.sha256(raw).hexdigest(), quota_per_class=q, d=1,
                           note='1-D split / quotas only; classes, gate, stage_b, stage_c as in the 3-D config')
    dc = VS.derived_config(cfg)
    dc['quotas']['fit_per_case_per_round']['E'] = int(q['fit']['E'])        # derived_config sets E = 150 (E_QUOTA); configurable here
    return cfg, dc


def census_case(tree, cfg, run_dirs, case, kappa0, split):
    """per-step census rows of one configuration from its runs' solver folders {rung: dir} (bn_census.tables' row expression)"""
    BN, BC, BS, VS, NK, NM = s5(tree)
    cc, g = cfg['classes'], cfg['gate']
    rows = []
    for rung in sorted(run_dirs):
        st, dt, N, win = BN.read_solver_dir(run_dirs[rung], cc, g, cfg.get('classes_alt17'))
        base = dict(case=case, flow='1D', kappa0=kappa0, split=split, rung=rung)
        for s in st:
            rows.append(dict(base, dt=dt, n=s['n'], t_mid=BN.fmt(s['t_mid'], 10), third=s['third'], **{'class': s['cls']},
                             class_alt17=s['cls_alt'], passes=s['passes'], reject_pass=s['reject_pass'], reason=s['reason'],
                             late_rate=BN.fmt(s['late_rate']), max_rate_from2=BN.fmt(s['max_rate_from2']), w_kind=s['w_kind'],
                             gate_open_passes_G1_G5=len(s['gate_ks']), gate_open_ks=json.dumps(s['gate_ks']),
                             rates=json.dumps([None if r is None else round(r, 6) for r in s['rates']]),
                             d_over_floor=json.dumps([None if r is None else float('%.6g' % r) for r in s['d_over_floor']]),
                             ch19_25_gate_open=json.dumps(s['sc'])))
    return rows


def classes(tree, cfg, rows):
    BN, BC, BS, VS, NK, NM = s5(tree)
    for r in rows:
        r['class_v2'] = VS.class_v2(r, cfg, 'index')
        r['class_count_k1'] = VS.class_v2(r, cfg, 'count')
    return rows


def select(tree, dc, rows):
    """(selected steps, selected passes, flags) through bn_select on class_v2 (v2_stageb.select's calls)"""
    BN, BC, BS, VS, NK, NM = s5(tree)
    sel, flags = BS.select_steps(dc, rows, 'class_v2')
    ps = BS.netoff_passes(dc, sel, rows)
    return sel, ps, flags


def part_of(sel_row):
    if sel_row['split'] == 'FIT':
        return 'FIT'
    return 'SELECT_case' if int(sel_row['select_case']) else 'SELECT_tail'


def piece_picks(tree, dc, case, rung, n, piece, piece_tol):
    """the gate of section 7 on one fallback piece (module docstring) -> [(k, 'first' | 'random', q_k, d_over_floor)]"""
    BN, BC, BS, VS, NK, NM = s5(tree)
    g = dc['gate']
    k1, lo, hi = int(g['G1_k_min']), float(g['G3_q_lower']), float(g['G4_q_upper'])
    mind = float(dc['stage_c']['min_d_over_floor'])
    seed = int(dc['stage_b']['seed'])
    ps = piece['passes']
    if not ps:
        return []
    nu = 1.0 + float(__import__('numpy').linalg.norm(ps[0]['u']))
    fl = float(piece_tol) * nu
    last = len(ps) - 1
    cand = []
    for j, p in enumerate(ps):
        k = int(p['k'])
        q = (p['nd'] / ps[j - 1]['nd']) if (j > 0 and ps[j - 1]['nd'] > 0) else None
        if k < k1 or q is None or not (lo < q <= hi):
            continue
        if piece['outcome'] == 'accepted' and j == last:
            continue
        if p['nd'] < mind * fl:
            continue
        cand.append((k, q, p['nd'] / fl))
    if not cand:
        return []
    out = [(cand[0][0], 'first', cand[0][1], cand[0][2])]
    rest = cand[1:]
    if rest and int(dc['stage_c']['netoff_max_per_step']) > 1:
        rng = random.Random(BS.sub_seed(seed, PIECE_SEED_TAG, case, rung, n, piece['pid']))
        k, q, dof = rng.choice(rest)
        out.append((k, 'random', q, dof))
    return out
