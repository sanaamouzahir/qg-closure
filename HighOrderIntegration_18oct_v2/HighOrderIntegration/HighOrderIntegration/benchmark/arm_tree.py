"""benchmark/arm_tree.py -- the HOI output tree (Sanaa, OUTPUT_TREE_SPEC 23 Oct 2026, version 2 as approved) and THE ONE TABLE
arm key -> arm folder name (ARMS below). No matplotlib, no metric: paths and names only.

Tree (v2.3): R/<type>/<MODEL>/<campaign>[/<equation>]/<arm>/<run>/..., the same in png, csv, json and log (log: the job's
folder job_<id> under the campaign). Below, <campaign> stands for <MODEL>/<campaign>[/<equation>] (campaign_path).
Every folder name says in words what it holds (no 'cost_v1', 'compare_*', 'fig_*', no version codes). R = the testing dir:
  R/png/<campaign>/<arm folder>/README.txt                                   the arm's formula in words
  R/png/<campaign>/<arm folder>/<run>/<plot kind>/<group>/<setting>.png       plots of that arm only
  R/csv/<campaign>/<arm folder>/<run>/*.csv                                   that arm's rows + per-cell tables
  R/csv/<campaign>/all_arms_side_by_side/<run>/*.csv                          cross-arm (and comparator) tables, no plots
  R/json/<campaign>/<arm folder>/<run>/{run_identity.json, outputs_<job>.json}
  R/log/<campaign>/job_<id>/*.log                                             ends with the path list + PNG counts
<run> = run_<YYYY-MM-DD>_<HHMM>_rules_<scheme-rules tag> (UTC), ALWAYS present; arm_plots refuses to write into an existing
run folder (a later job never overwrites an earlier one).
Plot kinds (KIND_FOLDERS): every arm, base included: cost_vs_error_vs_comparators, cost_vs_M_at_equal_error_vs_comparators,
order_of_accuracy_vs_comparators, largest_stable_step_vs_comparators (canvas = this arm + base + comparators; the base arm's
own canvas = base + comparators). ML arms also: cost_vs_error_vs_base, passes_per_step_vs_base, fallbacks_vs_base, cost_breakdown
(this arm + base only) and net_calls_per_step (this arm only: the base arm calls no net).
<group> (GROUP_WORDS, from ml/training/splits.py test_settings): T1 = test group 1 (families F1 F2 F3 F4 F6 at test parameters,
M 128 / 256), T5 = test group 5 (family F5), <g>hiM = the same physics at M 512 / 1024 / 2048 (splits.HIM_M):
test_group_1_M256, test_group_1_high_resolution_M512 ..., test_group_5_M256, test_group_5_high_resolution_M512 ...;
a plot against M (cost vs M at equal error) spans every M of a group: <group words>_all_resolutions.

  python -m HighOrderIntegration.benchmark.arm_tree --table
  python -m HighOrderIntegration.benchmark.arm_tree --specs                       # the full-T --arms string (exit 3: placeholders)
  python -m HighOrderIntegration.benchmark.arm_tree --check 'k=spec;k2=spec'     # exit 2 if a key is not in the table / placeholder
  python -m HighOrderIntegration.benchmark.arm_tree --plan --root R --job-id J --run-date D [--run-time HHMM] --rules TAG [--arms k1,k2]
"""
import os, re, sys, argparse

# spec v2.3 (Sanaa, 23 Oct): R/<type>/<MODEL>/<campaign>[/<equation>]/<arm>/<run>/... -- identical in png, csv, json AND log.
# The MODEL folder, then ONE folder per zip / campaign: the main job = MAIN_CAMPAIGN; the unseen-equations lane =
# GENERALISATION_CAMPAIGN with an <equation> level (campaign_path(GENERALISATION_CAMPAIGN, '<equation>')).
MODEL = 'Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only'
MAIN_CAMPAIGN = 'full_T_test_groups_1_and_5'
GENERALISATION_CAMPAIGN = 'NN2_generalisation_high_q_test_cases'


def campaign_path(campaign=MAIN_CAMPAIGN, equation=None, model=MODEL):
    """the relative campaign path every path helper takes: <model>/<campaign>[/<equation>] (each a plain name)"""
    parts = [model, campaign] + ([equation] if equation else [])
    for x in parts:
        if not re.match(r'^[A-Za-z0-9]+(_[A-Za-z0-9]+)*$', str(x)): raise TreeError(f'campaign level {x!r} is not a plain name')
    return os.path.join(*parts)


CAMPAIGN_NN2ONLY = os.path.join(MODEL, MAIN_CAMPAIGN)       # the default campaign path (main job)
# 25 Oct: the MODEL folder of the NN2 nets retrained on the trajectory-independent sampled records (ml/nn2, designs A / B, job of
# HOI_nn2_training_20261024: models nn2_A_sampled_w4 / nn2_B_sampled_w4, offline training, never in the loop). Its main campaign
# reuses MAIN_CAMPAIGN (the same 234 full-T cells of test groups 1 and 5) under rules g7_20261024.
MODEL_NN2_RETRAINED = 'Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2retrained_sampled'
TYPES = ('png', 'csv', 'json', 'log')
ALL_ARMS = 'all_arms_side_by_side'
BASE = 'base'
KIND_FOLDERS = {      # kind -> (folder, who is drawn); ml_only: not drawn for the base arm
    'cost_vs_error_vs_comparators': ('arm + base + comparators', False),
    'cost_vs_M_at_equal_error_vs_comparators': ('arm + base + comparators (ratios arm / comparator and base / comparator)', False),
    'order_of_accuracy_vs_comparators': ('arm + base + comparators', False),
    'largest_stable_step_vs_comparators': ('arm + base + comparators', False),
    'cost_vs_error_vs_base': ('arm + base', True),
    'passes_per_step_vs_base': ('arm + base', True),
    'net_calls_per_step': ('arm', True),
    'fallbacks_vs_base': ('arm + base', True),
    'cost_breakdown': ('arm + base', True),
}
PLOT_KINDS = tuple(KIND_FOLDERS)
GROUP_WORDS = {'T1': 'test_group_1', 'T5': 'test_group_5'}
TABLE_WORDS = {'rows': 'runs', 'cells': 'error_and_cost_per_run', 'order': 'order_of_accuracy',
               'stability_limits': 'largest_stable_step', 'equal_error': 'cost_ratio_at_equal_error'}
_N2 = 'rHEM3-base:pass_net=n2_v3'; _N2L = 'rHEM3-base:pass_net=n2_v3_loop1'
_NA = 'rHEM3-base:pass_net=nn2_A_sampled_w4'; _NB = 'rHEM3-base:pass_net=nn2_B_sampled_w4'     # 25 Oct: the retrained NN2 nets

def _a(folder, formula, reference, spec, label=None, hue=None, net=True, in_job=True):
    return dict(folder=folder, formula=formula, reference=reference, spec=spec, label=label, hue=hue, net=net, in_job=in_job)

# the canvas title of each arm (first title line of every plot in its folder; Sanaa, 23 Oct): plain English + formula
TITLES = {
    'base': r'Picard, no net (base)',
    'N2': r'Offline net, old stop rule',
    'N2loop': r'In-loop net, old stop rule',
    'N2_Drate': r'Offline net, stop on $|D_k|$',
    'N2loop_Drate': r'In-loop net, stop on $|D_k|$',
    'N2loop_trust_charge': r'In-loop net, trust-weighted $|c_k|$ charge',
    'N2loop_drate_dc': r'In-loop net, stop on $|D_k|$ + change-in-correction charge',
    'N2loop_eps_phi': r'In-loop net, $\tilde\varepsilon$-weighted $\Phi$ bound',
    'N2loop_Drate_gate20': r'In-loop net, stop on $|D_k|$, gate $q>0.2$',
    'NN2A_Drate_gate20': r'Design A net (offline, sampled points), stop on $|D_k|$, gate $q>0.2$',
    'NN2A_Drate': r'Design A net (offline, sampled points), stop on $|D_k|$',
    'NN2B_Drate_gate20': r'Design B net (offline, sampled points + secant), stop on $|D_k|$, gate $q>0.2$',
    'NN2B_Drate': r'Design B net (offline, sampled points + secant), stop on $|D_k|$',
}

# ------------------------------------------------------------------------------------------------ THE table (edit here only)
# Sanaa's final list, 23 Oct: these 9 arms (gate only at q = 0.2; the eps-weighted Phi bound added later the same day). spec None = placeholder (its rhem3 option is not decided / not in the bundle).
ARMS = {
    'base': _a('base_picard_no_net',
               'Plain Picard: u_{k+1} = Phi(u_k) = u_k + d_k. Stop when q/(1-q) |d_k| <= theta e_prev, q = |d_k|/|d_{k-1}|. '
               'Floor |d_k| <= tol (1 + |u|). No net.', None, 'rHEM3-base', net=False),
    'N2': _a('offline_net_old_stop',
             'Offline-trained net adds c_k each pass: u_{k+1} = Phi(u_k) + c_k. Stop when q_Phi/(1-q_Phi) |d_k| + |c_k| <= theta e_prev.',
             'base', _N2),
    'N2loop': _a('inloop_net_old_stop', 'Same as the offline-net arm, but the net is the in-loop-trained one.', 'N2', _N2L),
    'N2_Drate': _a('offline_net_Dk_stop',
                   'Offline net; stop on the applied update: q_D/(1-q_D) |D_k| <= theta e_prev, D_k = d_k + c_k, q_D = |D_k|/|D_{k-1}|.',
                   'N2', _N2 + ',pass_stop=corrected_rate'),
    'N2loop_Drate': _a('inloop_net_Dk_stop', 'In-loop net with the D_k stop rule q_D/(1-q_D) |D_k| <= theta e_prev.', 'N2loop',
                       _N2L + ',pass_stop=corrected_rate'),
    'N2loop_trust_charge': _a('inloop_net_trust_weighted_ck_charge',
                              'In-loop net; stop when EITHER the old bound q_Phi/(1-q_Phi) |d_k| + |c_k| OR '
                              'fac(q~)|D_k| + alpha_k |c_k| is <= theta e_prev, alpha_k = min(1, (|d_k|/|d_{k-1}|)/q_Phi) (the measured '
                              'trust in the net), q~ = max(q_D, q_Phi) on passes k <= 2, else q_D.', 'N2loop', _N2L + ',pass_stop=trust_charge',
                              label=r'SANAA + NN2 (in-loop training), trust-weighted $|c_k|$ charge', hue='#bc4749'),
    'N2loop_drate_dc': _a('inloop_net_change_in_correction_charge',
                          'In-loop net; stop when q_D/(1-q_D) |D_k| + 0.5 | |c_k| - |c_{k-1}| | <= theta e_prev (the D_k rule plus a '
                          'charge on the change of the net correction).', 'N2loop_Drate', _N2L + ',pass_stop=drate_dc',
                          label=r'SANAA + NN2 (in-loop training), $\hat\Phi$ rate + change-in-correction charge', hue='#6a4c93'),
    'N2loop_eps_phi': _a('inloop_net_eps_weighted_phi_bound',
                         'In-loop net; stop when eps~ q/(1-q) |d_k| <= theta e_prev, eps~ = min(1, the larger of the net error '
                         'ratios read off the next residual over the last two passes) (the plain-Phi Banach bound weighted by the '
                         'measured net error; option pass_stop=eps_phi_bound).', 'N2loop', None,
                         label=r'SANAA + NN2 (in-loop training), $\tilde\varepsilon$-weighted $\Phi$ bound', hue='#ff006e', in_job=False),   # Sanaa 23 Oct: not in these zips (kept in the table)
    'N2loop_Drate_gate20': _a('inloop_net_Dk_stop_gate_q0p2',
                              'In-loop net, D_k stop rule, net called only when the latest Phi rate q_Phi > 0.20 (a gated-off pass is plain Picard).', 'N2loop_Drate',
                              _N2L + ',pass_stop=corrected_rate,pass_gate=0.2',
                              label=r'SANAA + NN2 (in-loop training), stop on $\hat\Phi$ rate, NN2 gated at $q_\Phi>0.2$', hue='#8ab17d'),
    # 25 Oct: the retrained NN2 nets (ml/nn2; OFFLINE training on trajectory-independent sampled points u = u* - e, never in the
    # loop; models D/models/nn2_A_sampled_w4 and nn2_B_sampled_w4). Not in the g6 job lists (in_job False): they run in the
    # retrained-net campaign only (scripts/submit_nn2_retrained_fullT_g7.sh, RETRAINED_JOB_KEYS below).
    'NN2A_Drate_gate20': _a('offline_sampled_design_A_net_Dk_stop_gate_q0p2',
                            'Design A net (fixed map: inputs are the point u_k only, no history), trained offline on sampled points '
                            'u = u* - e; u_{k+1} = Phi(u_k) + c_k; stop when q_D/(1-q_D) |D_k| <= theta e_prev, D_k = d_k + c_k, '
                            'q_D = |D_k|/|D_{k-1}|; the net is called only when the latest Phi rate q_Phi > 0.20 (a gated-off pass is '
                            'plain Picard).', 'N2loop_Drate_gate20', _NA + ',pass_stop=corrected_rate,pass_gate=0.2',
                            label=r'SANAA + NN2 design A (sampled offline training), stop on $\hat\Phi$ rate, NN2 gated at $q_\Phi>0.2$',
                            hue='#e85d04', in_job=False),
    'NN2A_Drate': _a('offline_sampled_design_A_net_Dk_stop',
                     'Design A net (fixed map), trained offline on sampled points; stop when q_D/(1-q_D) |D_k| <= theta e_prev '
                     '(no gate: the net runs on every pass the plain-Phi test does not stop).', 'NN2A_Drate_gate20',
                     _NA + ',pass_stop=corrected_rate',
                     label=r'SANAA + NN2 design A (sampled offline training), stop on $\hat\Phi$ rate', hue='#f48c06', in_job=False),
    'NN2B_Drate_gate20': _a('offline_sampled_design_B_net_Dk_stop_gate_q0p2',
                            'Design B net (design A inputs + the secant of the previous applied update: D_{k-1}/s, '
                            '(d_k - d_{k-1} + D_{k-1})/s, has_history), trained offline on sampled points; same D_k stop rule and gate '
                            'q_Phi > 0.20 as the design A arm. Path dependent: the D_k rate is not a fixed-map rate for this net.',
                            'NN2A_Drate_gate20', _NB + ',pass_stop=corrected_rate,pass_gate=0.2',
                            label=r'SANAA + NN2 design B (sampled offline training), stop on $\hat\Phi$ rate, NN2 gated at $q_\Phi>0.2$',
                            hue='#3a0ca3', in_job=False),
    'NN2B_Drate': _a('offline_sampled_design_B_net_Dk_stop',
                     'Design B net, trained offline on sampled points; D_k stop rule, no gate.', 'NN2B_Drate_gate20',
                     _NB + ',pass_stop=corrected_rate',
                     label=r'SANAA + NN2 design B (sampled offline training), stop on $\hat\Phi$ rate', hue='#4895ef', in_job=False),
}
# the retrained-net campaign (25 Oct, adopted baseline of 24 Oct + the two new nets): base, the current best reference rerun under
# g7, and per new net the adopted stop rule (D_k + gate 0.2) and the D_k stop without the gate
RETRAINED_JOB_KEYS = ('base', 'N2loop_Drate_gate20', 'NN2A_Drate_gate20', 'NN2A_Drate', 'NN2B_Drate_gate20', 'NN2B_Drate')
for _k, _v in ARMS.items(): _v['title'] = TITLES[_k]      # every arm has a title (KeyError at import otherwise)
FOLDER_RE = re.compile(r'^[A-Za-z0-9]+(_[A-Za-z0-9]+)*$')
KEY_RE = re.compile(r'^[A-Za-z0-9_]+$')
DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
TIME_RE = re.compile(r'^([01]\d|2[0-3])[0-5]\d$')
# cost-breakdown legend: ledger component (benchmark/ledger.py COMPONENTS + the integrators' own) -> plain English. One table;
# a component missing here is refused by arm_plots (never a code name on a canvas)
COST_COMPONENT_WORDS = {
    'main': 'other step work', 'pass': 'Picard passes (incl. net forward)', 'newton': 'iteration vector algebra',
    'einv': r'$E^{-1}$ setups and solves', 'est': 'error estimate', 'pred': 'predictor', 'start': 'start-up',
    'gmres': 'Krylov iterations', 'jacbuild': 'Jacobian builds', 'precond_build': 'preconditioner builds',
    'phi': r'$\varphi$-function evaluations', 'bookkeeping': r'bookkeeping (not in $C_{\mathrm{meas}}$)',
}


class TreeError(ValueError):
    pass


def check_table(table=None):
    """the table's own invariants: keys and folders plain names, folders unique, not reserved, references known"""
    t = ARMS if table is None else table
    seen = {}
    for k, a in t.items():
        if not KEY_RE.match(k): raise TreeError(f'arm key {k!r}: only [A-Za-z0-9_]')
        f = a['folder']
        if not FOLDER_RE.match(f): raise TreeError(f'arm {k}: folder {f!r} is not a plain name (letters, digits, single underscores)')
        if f == ALL_ARMS or f in seen: raise TreeError(f'arm {k}: folder {f!r} reserved or already used by {seen.get(f)}')
        seen[f] = k
        if a['reference'] is not None and a['reference'] not in t: raise TreeError(f'arm {k}: reference {a["reference"]!r} is not in the table')
    return True


def arm_keys(spec_or_keys):
    """'k=spec;k2=spec' (full-T --arms) or 'k1,k2' -> [k1, k2]"""
    s = str(spec_or_keys or '').strip()
    if not s: return []
    if '=' in s or ';' in s: return [e.split('=', 1)[0].strip() for e in s.split(';') if e.strip()]
    return [k.strip() for k in s.split(',') if k.strip()]


def folder(key):
    if key not in ARMS:
        raise TreeError(f'arm {key!r} is not in benchmark/arm_tree.py ARMS: add it (folder name in words) before running / plotting')
    return ARMS[key]['folder']


def is_placeholder(key): return ARMS[key]['spec'] is None


def job_keys():
    """the arms the jobs run: in_job (an arm kept in the table but excluded from the job lists is not among them)"""
    return [k for k, a in ARMS.items() if a['in_job']]


def run_folder(run_date, rules, run_time):
    """run_<YYYY-MM-DD>_<HHMM>_rules_<tag>: the ALWAYS-present run level under each arm (UTC date and time of the job)"""
    if not DATE_RE.match(str(run_date or '')): raise TreeError(f'run date {run_date!r}: YYYY-MM-DD')
    if not TIME_RE.match(str(run_time or '')): raise TreeError(f'run time {run_time!r}: HHMM (24 h)')
    if not FOLDER_RE.match(str(rules or '')): raise TreeError(f'scheme-rules tag {rules!r} is not a plain name')
    return f'run_{run_date}_{run_time}_rules_{rules}'


def arm_dir(root, typ, campaign, key, run=None):
    """R/<type>/<campaign>/<arm folder>[/<run>]  (key may be ALL_ARMS for the cross-arm csv folder)"""
    if typ not in ('png', 'csv', 'json'): raise TreeError(f'arm_dir: type {typ!r} (png, csv, json; logs: log_dir)')
    if key == ALL_ARMS and typ != 'csv': raise TreeError('the cross-arm folder exists under csv/ only')
    f = ALL_ARMS if key == ALL_ARMS else folder(key)
    return os.path.join(os.path.abspath(root), typ, campaign, f, *((run,) if run else ()))


def kind_dir(root, campaign, key, kind, run):
    if kind not in KIND_FOLDERS: raise TreeError(f'plot kind {kind!r} not in {PLOT_KINDS}')
    if key == BASE and KIND_FOLDERS[kind][1]: raise TreeError(f'{kind}: not drawn for the base arm (its folder holds comparator plots only)')
    return os.path.join(arm_dir(root, 'png', campaign, key, run), kind)


def kinds_for(key): return [k for k, (_, ml) in KIND_FOLDERS.items() if not (ml and key == BASE)]


def group_words(group, M=None):
    """'T1', 256 -> test_group_1_M256; 'T1hiM', 1024 -> test_group_1_high_resolution_M1024; M None (a plot against M) ->
    test_group_1_all_resolutions"""
    g = str(group); hi = g.endswith('hiM'); b = g[:-3] if hi else g
    if b not in GROUP_WORDS: raise TreeError(f'test group {group!r}: no words in arm_tree.GROUP_WORDS (add them)')
    if M is None: return GROUP_WORDS[b] + '_all_resolutions'
    return GROUP_WORDS[b] + ('_high_resolution' if hi else '') + f'_M{int(M)}'


def setting_words(equation_name, setting):
    """file stem in words for one setting: '<equation name>__<param>_<value>__...' from the setting kwargs (M dropped: the
    resolution is in the group folder)"""
    def v(x): return (f'{x:g}' if isinstance(x, float) else str(x)).replace('/', '-')
    return '__'.join([str(equation_name)] + [f'{k}_{v(x)}' for k, x in setting.items() if k != 'M'])


def log_dir(root, campaign, job_id):
    j = str(job_id)
    if not re.match(r'^[A-Za-z0-9_.-]+$', j): raise TreeError(f'job id {job_id!r} is not a plain name')
    return os.path.join(os.path.abspath(root), 'log', campaign, f'job_{j}')


def manifest_path(root, campaign, key, job_id, run):
    return os.path.join(arm_dir(root, 'json', campaign, key, run), f'outputs_{job_id}.json')


def plan(root, campaign, keys, job_id, run):
    """{type: [folders]} a campaign run writes for these arms"""
    out = {t: [] for t in TYPES}
    for k in keys:
        out['png'] += [arm_dir(root, 'png', campaign, k)] + [kind_dir(root, campaign, k, kd, run) for kd in kinds_for(k)]
        out['csv'].append(arm_dir(root, 'csv', campaign, k, run)); out['json'].append(arm_dir(root, 'json', campaign, k, run))
    out['csv'].append(arm_dir(root, 'csv', campaign, ALL_ARMS, run))
    out['log'].append(log_dir(root, campaign, job_id))
    return out


def print_plan(root, campaign, keys, job_id, run, echo=print):
    p = plan(root, campaign, keys, job_id, run)
    echo(f'output tree: root {os.path.abspath(root)}  campaign {campaign}  run {run}  job {job_id}')
    for t in TYPES:
        for d in p[t]: echo(f'  {t:4s} {d}')
    return p


def table_lines():
    w = max(len(k) for k in ARMS)
    return [f'{k:{w}s}  {a["folder"]:40s}  ref {str(a["reference"] or "-"):14s}  '
            f'{"PLACEHOLDER (no spec yet)" if a["spec"] is None else a["spec"]}' for k, a in ARMS.items()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--table', action='store_true'); ap.add_argument('--check')
    ap.add_argument('--specs', action='store_true', help="print the full-T --arms string 'k=spec;...' of the table (exit 3 when an arm is a placeholder)")
    ap.add_argument('--plan', action='store_true'); ap.add_argument('--root'); ap.add_argument('--campaign', default=MODEL, help='the MODEL folder')
    ap.add_argument('--sub-campaign', default=MAIN_CAMPAIGN); ap.add_argument('--equation')
    ap.add_argument('--job-id'); ap.add_argument('--run-date'); ap.add_argument('--run-time', help='HHMM (default now, UTC)'); ap.add_argument('--rules'); ap.add_argument('--arms')
    a = ap.parse_args(argv)
    try:
        check_table()
        if a.table:
            for line in table_lines(): print(line)
        if a.specs:
            ph = [k for k in job_keys() if is_placeholder(k)]
            print(';'.join(f'{k}={ARMS[k]["spec"]}' for k in job_keys() if not is_placeholder(k)))
            if ph:
                lst = ', '.join('%s (%s)' % (k, ARMS[k]['folder']) for k in ph)       # python 3.11: no same-quote nesting
                print(f'arm_tree: NOT READY: placeholder arm(s) without a spec: {lst}', file=sys.stderr)
                return 3
        if a.check is not None:
            ks = arm_keys(a.check)
            bad = [k for k in ks if k not in ARMS]
            if bad: print(f'arm_tree: ERROR: arm(s) {bad} not in the arm table (benchmark/arm_tree.py ARMS)', file=sys.stderr); return 2
            ph = [k for k in ks if is_placeholder(k)]
            if ph: print(f'arm_tree: ERROR: arm(s) {ph} are PLACEHOLDERS (no spec in the table yet)', file=sys.stderr); return 2
            for k in ks: print(f'{k} -> {ARMS[k]["folder"]}')
        if a.plan:
            if not (a.root and a.job_id and a.run_date and a.rules): ap.error('--plan needs --root --job-id --run-date --rules')
            import datetime
            rt = a.run_time or datetime.datetime.now(datetime.timezone.utc).strftime('%H%M')
            print_plan(a.root, campaign_path(a.sub_campaign, a.equation, a.campaign), arm_keys(a.arms) or list(ARMS), a.job_id, run_folder(a.run_date, a.rules, rt))
    except TreeError as e:
        print(f'arm_tree: ERROR: {e}', file=sys.stderr); return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
