"""hl_hermes_cases.py -- the cells of HERMES on the lock (ruling 8 + item 9, 19 Nov 2026).

Settings = the high-q cells of Downloads\\HERMES_vs_HERM_1D_equal_error_check_20261118\\HIGH_Q_ONLY.md (26 cells, 13 settings):
  18 cells among the 60 settings of the HERM-lock campaign (their rungs = that campaign's: every stored rung + the fill-in rungs);
   8 cells NOT among them (ruling 9.1: run BOTH arms): bistable Burgers r 5, a 1.35, eps 0.04, kappa0 0.04, n 1, T 5 and viscous Burgers
     sine decay n 1 (mean 2.2, amp 1.1, kappa0 0.15), T 1, at M 256 / 512 / 1024 / 2048; their rungs = the stored job-1904010 ladders
     (bistable 128..2048, sine decay 16..256) + the fill-in rungs of hl_driver.FILL_RUNGS strictly between the smallest and largest.
The new cells use the families' own constructors (hermes_cases.make_eq -> ml.training.splits.make_equation), whose run labels equal job
1904010's (F4_bistable_r5_a1.35_eps0.04_kappa0.04T1_..., F3_burgers_sindecay_m2.2_a1.1_kappa0.15T1_...); the job's stage 0 checks each
against its stored Radau reference (refcache meta: equation spec and u0)."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import hl_driver as D

EXISTING = ('F8_buckley_leverett__M256', 'F8_buckley_leverett__M1024', 'F7_fisher_kpp__M256', 'F7_fisher_kpp__M1024',
            'F9_zeldovich__M256', 'F9_zeldovich__M1024', 'F6_n3__M512', 'F6_n3__M1024', 'F6_n3__M2048',
            'F11_cubic_flux__M256', 'F11_cubic_flux__M1024', 'F5_S10_k0p02_n0p7__M1024', 'F5_S10_k0p02_n0p7__M2048',
            'F5_S10_k0p02_n1__M1024', 'F5_S10_k0p02_n1__M2048', 'F3_sindecay_n0__M256', 'F3_sindecay_n0__M512',
            'F3_sindecay_n0__M2048')
NEW_SETTINGS = (
    ('F4_bistable_r5', 'test_group_1', 'F4', dict(r=5.0, a=1.35, eps=0.04, kappa0=0.04, n_exp=1.0), (128, 256, 512, 1024, 2048)),
    ('F3_sindecay_n1', 'test_group_1', 'F3', dict(case='sindecay', mean=2.2, amp=1.1, kappa0=0.15, n_exp=1.0), (16, 32, 64, 128, 256)),
)
GRIDS = (256, 512, 1024, 2048)


def new_cases():
    import json
    out = []
    for key, gw, fam, kw0, lad in NEW_SETTINGS:
        for M in GRIDS:
            kw = dict(kw0, M=M)
            out.append(dict(case_id=f'{key}__M{M}', key=key, part=3, group_words=gw, family=fam, kw=kw, M=M, ladder=tuple(lad),
                            setting=json.dumps(kw, sort_keys=True), job='1904010'))
    return out


def cells():
    """(existing 18 case dicts from the HERM-lock campaign, new 8 case dicts)"""
    allc = {c['case_id']: c for c in D.all_cases()}
    miss = [k for k in EXISTING if k not in allc]
    if miss: raise SystemExit(f'hl_hermes_cases: not among the 60 settings: {miss}')
    return [allc[k] for k in EXISTING], new_cases()


def plan(out_root):
    """[(case, N, arm_kind)] arm_kind 'hermes' (26 cells) or 'herm' (the 8 new cells); every rung = stored + fill-in"""
    ex, nw = cells(); rows = []
    for c in ex + nw:
        st, fill = D.rungs_for(c['ladder'])
        for N in sorted(st + fill):
            rows.append(dict(case=c, N=N, arm_kind='hermes', source=('stored rung' if N in st else 'fill-in rung')))
            if c in nw: rows.append(dict(case=c, N=N, arm_kind='herm', source=('stored rung (job 1904010)' if N in st else 'fill-in rung')))
    return rows
