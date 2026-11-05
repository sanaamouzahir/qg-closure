"""g10_cases.py -- the cells and the arms of the g10-port rerun (LOG.md (a); spec HERM_1D_G10PORT_RERUN_spec.md v1).

CELLS: the 1-D high-q cases = exactly the (case, M) cells of mseas group_meeting_plots/ (Sanaa, 5 Nov; listed read only):
full-T groups 1 and 5 selected high-q cells, the high-q-throughout cells, the NN2 generalisation cells; plus Fisher-KPP M 256
(a losing cell, part A only: plain Picard). Delta-t ladders = those of their original runs (job 1904765's for every cell it ran;
job 1904010's for the two full-T settings it did not run).
LOSING: the 7 (case, M) cells of the rerun whose strongest-competitor ratio was > 1 (BEST_RUNS_EQUAL_ERROR.md Table A).
ARMS: the scheme runs of this job (plain Picard and Picard + NN2, old and new rules); 'plain_g7_stored' = the rerun's own
HERMES runs (copied, never rerun except the identity probes)."""
import json
import hermes_cases as HC
import g10_scheme as G

# THE high-q set (Sanaa, 5 Nov): exactly the (case, M) cells of mseas group_meeting_plots/ (listed read-only over ssh, 5 Nov;
# manifest_group_meeting_plots_20261027_223518.csv): the full-T groups 1 and 5 selected high-q cells, the high-q-throughout
# cells and the NN2 generalisation cells. (key, M) of the rerun cells; NEW = the two full-T settings the rerun did not run.
HIGHQ_RERUN = (('F8_buckley_leverett', 256), ('F8_buckley_leverett', 1024), ('F8_buckley_leverett_T0p5', 1024), ('F8_buckley_leverett_sharp', 1024),
               ('F4_two_front', 256), ('F4_two_front', 1024), ('F4_two_front_diffusive', 1024), ('F3_steep_shock', 512), ('F3_steep_shock', 1024),
               ('F9_zeldovich_stiff_r40', 256), ('F7_fisher_kpp', 1024), ('F9_zeldovich', 256), ('F9_zeldovich', 1024),
               ('F11_cubic_flux', 256), ('F11_cubic_flux', 1024),
               ('F6_n3', 512), ('F6_n3', 1024), ('F6_n3', 2048), ('F3_sindecay_n0', 256), ('F3_sindecay_n0', 512), ('F3_sindecay_n0', 2048),
               ('F5_S10_k0p02_n0p7', 1024), ('F5_S10_k0p02_n1', 1024))
# not in the rerun (no stored comparator runs): their ladders = the original g7 full-T runs (job 1904010, the plot file names)
NEW = (('F3_sindecay_n1', 'test_group_1', 'F3', dict(case='sindecay', mean=2.2, amp=1.1, kappa0=0.15, n_exp=1.0), (256, 512, 1024, 2048), (16, 32, 64, 128, 256)),
       ('F4_bistable_r5', 'test_group_1', 'F4', dict(r=5.0, a=1.35, eps=0.04, kappa0=0.04, n_exp=1.0), (256, 512, 1024, 2048), (128, 256, 512, 1024, 2048)))
LOSING = ('F8_buckley_leverett__M1024', 'F8_buckley_leverett_T0p5__M1024', 'F8_buckley_leverett_sharp__M1024', 'F4_two_front__M256',
          'F7_fisher_kpp__M256', 'F7_fisher_kpp__M1024', 'F9_zeldovich_stiff_r40__M256')
WORDS = {'F8_buckley_leverett': 'Buckley-Leverett two-phase flow, T = 0.25', 'F8_buckley_leverett_T0p5': 'Buckley-Leverett, longer window T = 0.5',
         'F8_buckley_leverett_sharp': 'Buckley-Leverett, low diffusion, sharp fronts', 'F4_two_front': 'Burgers with bistable reaction, two fronts',
         'F4_two_front_diffusive': 'Burgers with bistable reaction, two fronts, more diffusive', 'F3_steep_shock': 'viscous Burgers, steep shock',
         'F9_zeldovich_stiff_r40': 'Zeldovich combustion, stiff reaction r = 40', 'F7_fisher_kpp': 'Fisher-KPP reaction-diffusion front',
         'F9_zeldovich': 'Zeldovich combustion front', 'F11_cubic_flux': 'cubic-flux transport',
         'F6_n3': 'transport by a varying velocity with nonlinear diffusion, n = 3', 'F3_sindecay_n0': 'viscous Burgers, decaying sine wave, n = 0',
         'F3_sindecay_n1': 'viscous Burgers, decaying sine wave, n = 1', 'F5_S10_k0p02_n0p7': 'low-Mach heated gas, n = 0.7',
         'F5_S10_k0p02_n1': 'low-Mach heated gas, n = 1', 'F4_bistable_r5': 'Burgers with bistable reaction r = 5 (full-T group 1)'}
LOW_Q_FLAG = {}
NN2_NET = 'n2_v3_loop1'
NN2_NET_SHA256 = '4d4b8858b6900bb1a4ec62b1ba86a9c22c1b7faeffce93aadd30c04c589ecff2'      # the deployed 1-D in-loop net (csc_check.NET_SHA256)
NN2_OPTS = dict(pass_net=NN2_NET, pass_stop='corrected_rate', pass_gate=0.2)            # arm_tree 'N2loop_Drate_gate20'
ARMS = {
    'plain_g10': dict(words='plain Picard, new rules (g7 + applicable g10)', g10=dict(G.G10_1D), opts={}, search=True, run=True),
    'nn2_g10': dict(words='Picard + NN2 (n2_v3_loop1, D_k stop, gate 0.2), new rules, NN2 also in the halves pieces',
                    g10=dict(G.G10_1D, piece_net='on'), opts=dict(NN2_OPTS), search=True, run=True),
    'nn2_g7': dict(words='Picard + NN2 (n2_v3_loop1, D_k stop, gate 0.2), old rules g7, no net in the pieces',
                   g10={}, opts=dict(NN2_OPTS), search=True, run=True),
    'nn2_g10_nopiecenet': dict(words='Picard + NN2, new rules, no net in the pieces (ablation of the bundled piece net)',
                               g10=dict(G.G10_1D), opts=dict(NN2_OPTS), search=False, run=True),
    'plain_g7_stored': dict(words='plain Picard, old rules g7 (the stored rerun runs, job 1904765)', g10={}, opts={}, search=True, run=False),
}
RUN_ARMS = tuple(a for a, d in ARMS.items() if d['run'])
SEARCH_ARMS = tuple(a for a, d in ARMS.items() if d['search'])
STORED_ARM = 'plain_g7_stored'
COMPARATORS = HC.COMPARATORS


def arm_dir(arm): return f'HERMES__{arm}'


def _case(part, key, gw, fam, kw0, M, lad, in_rerun=True):
    kw = dict(kw0, M=int(M)); cid = f'{key}__M{int(M)}'
    hq = (key, int(M)) in HIGHQ_RERUN or not in_rerun
    arms = RUN_ARMS if hq else ('plain_g10',)                 # part A only (Fisher-KPP M 256): plain Picard
    return dict(case_id=cid, key=key, part=part, group_words=gw, family=fam, kw=kw, M=int(M), ladder=tuple(int(n) for n in lad),
                setting=json.dumps(kw, sort_keys=True), words=WORDS[key], losing=cid in LOSING, high_q=hq, low_q_flag=LOW_Q_FLAG.get(cid),
                in_rerun=in_rerun, arms=tuple(arms), search_arms=tuple(a for a in SEARCH_ARMS if a in arms or (a == STORED_ARM and in_rerun)))


def all_cells(only=None):
    want = set(HIGHQ_RERUN) | {(c.split('__M')[0], int(c.split('__M')[1])) for c in LOSING}
    out = []
    for c in HC.all_cases({k for k, _ in want}):
        if (c['key'], c['M']) not in want: continue
        out.append(_case(c['part'], c['key'], c['group_words'], c['family'], {k: v for k, v in c['kw'].items() if k != 'M'}, c['M'], c['ladder']))
    for key, gw, fam, kw0, Ms, lad in NEW:
        for M in Ms: out.append(_case(3, key, gw, fam, kw0, M, lad, in_rerun=False))
    if only: out = [c for c in out if c['case_id'] in only or c['key'] in only]
    return out


def check_cells(cells):
    bad = list(HC.check_cases(cells))
    ids = {c['case_id'] for c in cells}
    if not set(LOSING) <= ids and len(cells) == len(all_cells()): bad.append(f'losing cells missing: {sorted(set(LOSING) - ids)}')
    return bad
