"""fullT_plots (Sanaa ruling, 22 Oct): the v3 fullT compare / val figures = perf_plots.plot_cost_v1 (the comparator plots), with
the 4 v3 arms as extra curves in colours no comparator uses and the setting's equation as the title. Synthetic rows only."""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import pytest
from HighOrderIntegration.benchmark import perf_plots as PP
from HighOrderIntegration.benchmark.figures import equation_title
from HighOrderIntegration.io.naming import run_label
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import fullT_plots as FP

import re
ARMS = ('base', 'est', 'NE', 'NEloop'); COMPS = ('ARK3', 'BDF4', 'rHEM3', 'SANAA5-num')
SHOWN = {c: FP.COMPARATOR_LABELS.get(c, c) for c in COMPS}
# Sanaa rule (22 Oct): no internal code on a canvas (titles, suptitles, legends, axis labels; tick labels excluded)
FORBIDDEN = re.compile(r'rHEM|SANAA5|NEloop|\bNE\b|\best\b|n[23]_v3|loop1|\bT[15](hiM)?\b|\bval\b|\bF[1-6]\b|Step[123]|\bv[23]\b|-num\b|samenode')

def _texts(fig):
    out = [fig._suptitle.get_text()] if fig._suptitle is not None else []
    for ax in fig.axes:
        out += [ax.get_title(), ax.get_xlabel(), ax.get_ylabel()]
        if ax.get_legend(): out += [t.get_text().replace('\n', ' ') for t in ax.get_legend().get_texts()]
    return [t for t in out if t]

def _no_codes(fig):
    for t in _texts(fig):
        m = FORBIDDEN.search(t); assert m is None, f'internal code {m.group(0)!r} on the canvas: {t!r}'
KW = dict(M=32, case='smooth', mean=1.4, amp=0.45, kappa0=0.15, n_exp=0)
KW_EMPTY = dict(M=32, case='sindecay', mean=2.2, amp=1.1, kappa0=0.15, n_exp=0)

def _physics(kw):
    lab = run_label(splits.make_equation('F3', kw), Nt=1); return lab[:lab.rfind('_Nt')] + lab[lab.rfind('_t'):]

def _cells(kw, stable=True, vs_base=False):
    eq = splits.make_equation('F3', kw); out = []
    for j, m in enumerate(ARMS + COMPS):
        for Nt in (4, 8, 16):
            e = (j + 1) * 1e-2 * (4.0 / Nt) ** 3
            c = dict(family='F3', setting=json.dumps(kw), M=kw['M'], Nt=Nt, dt=eq.T / Nt, method=m, kind='comparator' if m in COMPS else 'v3_arm',
                     label=run_label(eq, Nt=Nt), err=np.nan if vs_base else e, stable=stable, rejected_regime=False, Cmeas=10.0 * Nt * (j + 1),
                     Cmeas_def='ledger_v1', Cmeas_source='synthetic', wall=1e-3 * Nt * (j + 1))
            if vs_base: c.update(arm=m, err_vs_base=0.0 if m == 'base' else e)
            out.append(c)
    return [c for c in out if not (vs_base and c['kind'] == 'comparator')]

@pytest.fixture
def figs(monkeypatch):
    kept = []; real = plt.close
    def close(fig=None):
        if fig is not None: kept.append(fig)
        else: real(fig)
    monkeypatch.setattr(PP.plt, 'close', close)
    yield kept
    for f in kept: real(f)

def _lines(ax): return [l for l in ax.get_lines() if isinstance(l, Line2D) and not str(l.get_label()).startswith('_')]

def test_compare_naming_lines_labels_colours_and_empty_skip(tmp_path, figs, capsys):
    png = str(tmp_path / 'png'); pdf = str(tmp_path / 'pdf')
    files = FP.compare_plots(_cells(KW) + _cells(KW_EMPTY, stable=False), 'compare_T1_M32', png, pdf)
    root = tmp_path / 'cost_v1' / 'compare_T1_M32'
    stem = f"cost_v1_F3__{_physics(KW)}__N32"
    assert sorted(os.path.basename(f) for f in files if os.path.basename(f).startswith('cost_v1_')) == [stem + '.pdf', stem + '.png']
    assert os.path.isfile(root / 'png' / (stem + '.png')) and os.path.isfile(root / 'pdf' / (stem + '.pdf'))
    assert os.listdir(root / 'png') == [stem + '.png']                       # the all-unstable setting: no figure written
    assert 'figure not written' in capsys.readouterr().out
    drawn = [f for f in figs if f._suptitle is not None]; cost = [f for f in figs if f.get_size_inches()[0] == 7.4]; assert len(cost) == 2 and len(drawn) == 1; fig = drawn[0]   # + the order figure (fig_order)
    want = {FP.ARM_LABELS[a] for a in ARMS} | set(SHOWN.values())
    _no_codes(fig)
    for ax in fig.axes:
        labs = [l.get_label() for l in _lines(ax)]
        assert sorted(labs) == sorted(want) and len(labs) == len(set(labs))     # one Line2D per scheme per axes
    leg = [t.get_text().replace('\n', ' ') for t in fig.axes[0].get_legend().get_texts()]; assert set(leg) == want
    assert fig.axes[1].get_legend() is None                                   # same set in both panels: one legend, as the comparator plots
    assert fig._suptitle is not None and fig._suptitle.get_text() == equation_title('F3', splits.make_equation('F3', KW).params, 32)
    col = {l.get_label(): mcolors.to_hex(l.get_color()) for l in _lines(fig.axes[0])}
    palette = {mcolors.to_hex(c) for c in PP.HUE.values()} | {mcolors.to_hex(c) for c in plt.cm.tab10.colors} | {mcolors.to_hex(c) for c in plt.cm.tab20.colors}
    ml = [col[FP.ARM_LABELS[a]] for a in ARMS]
    assert len(set(ml)) == 4 and not (set(ml) & palette)
    for c in COMPS: assert col[SHOWN[c]] == mcolors.to_hex(PP.HUE[c])                 # comparators keep their comparator-plot colours
    assert fig.axes[0].get_ylabel() == FP.YLABELS['Cmeas']

def test_val_vs_base_and_legend_drop(tmp_path, figs):
    rows = _cells(KW, vs_base=True)
    for r in rows:
        if r['arm'] == 'NE': r['Cmeas'] = np.nan                               # NE: no finite Cmeas -> not in the Cmeas legend
    files = E.figure(rows, 'fig_val_M32', png_dir=str(tmp_path / 'png'), pdf_dir=str(tmp_path / 'pdf'))
    assert [os.path.basename(f) for f in files if f.endswith('.png') and os.path.basename(f).startswith('cost_v1_')] == [f"cost_v1_F3__{_physics(KW)}__N32.png"]
    fig = figs[0]; a0, a1 = fig.axes[:2]
    assert {l.get_label() for l in _lines(a0)} == {FP.ARM_LABELS['est'], FP.ARM_LABELS['NEloop']}       # base: err_vs_base 0, not drawable
    assert {l.get_label() for l in _lines(a1)} == {FP.ARM_LABELS[k] for k in ('est', 'NE', 'NEloop')}
    assert {t.get_text().replace('\n', ' ') for t in a0.get_legend().get_texts()} == {FP.ARM_LABELS['est'], FP.ARM_LABELS['NEloop']}
    assert {t.get_text().replace('\n', ' ') for t in a1.get_legend().get_texts()} == {FP.ARM_LABELS[k] for k in ('est', 'NE', 'NEloop')}
    assert a0.get_xlabel() == FP.XLABEL_VS_BASE; _no_codes(fig)

def test_val_all_base_writes_nothing(tmp_path, figs):
    rows = [r for r in _cells(KW, vs_base=True) if r['arm'] == 'base']
    assert E.figure(rows, 'fig_val_M32', png_dir=str(tmp_path / 'png'), pdf_dir=str(tmp_path / 'pdf')) == []
    assert not os.path.exists(tmp_path / 'cost_v1' / 'fig_val_M32' / 'png') or not os.listdir(tmp_path / 'cost_v1' / 'fig_val_M32' / 'png')

def test_compare_end_to_end(tmp_path, monkeypatch, figs):
    monkeypatch.setattr(E, 'group_settings', lambda g, M, fam=None, mode='ladder': [('F3', KW, splits.CAMPAIGN_LADDER)] if M == 32 else [])
    cells = _cells(KW); arms = [dict(c, arm=c['method'], scheme_name='rHEM3-x') for c in cells if c['kind'] == 'v3_arm']
    cdir = tmp_path / 'rows'; cdir.mkdir()
    for i, c in enumerate(c for c in cells if c['kind'] == 'comparator'):
        r = {k: v for k, v in c.items() if k not in ('method', 'kind')}; r['scheme'] = c['method']
        with open(cdir / f'r{i}.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(r)); w.writeheader(); w.writerow({k: E._cell(v) for k, v in r.items()})
    E.compare(arms, 'T1', 32, str(cdir), csv_prefix=str(tmp_path / 'csv' / 'compare_T1_M32'), png_dir=str(tmp_path / 'png'), pdf_dir=str(tmp_path / 'pdf'), print_=False)
    p = tmp_path / 'cost_v1' / 'compare_T1_M32' / 'png'
    assert os.listdir(p) == [f"cost_v1_F3__{_physics(KW)}__N32.png"]
    assert {l.get_label() for l in _lines(figs[0].axes[0])} == {FP.ARM_LABELS[a] for a in ARMS} | set(SHOWN.values()); _no_codes(figs[0])

def test_default_plot_cost_v1_has_no_title_and_comparator_colours(tmp_path, figs):
    rows = []
    for c in _cells(KW):
        if c['kind'] == 'comparator': r = {k: v for k, v in c.items() if k not in ('method', 'kind', 'setting')}; r['scheme'] = c['method']; rows.append(r)
    PP.plot_cost_v1(rows, str(tmp_path / 'o'))
    assert figs[0]._suptitle is None and len(figs[0].axes[0].get_lines()) == len(COMPS)

def test_equation_titles_render_for_every_family():
    seen = {}
    for g in ('T1', 'T5'):
        for f, kw, _ in splits.settings(g): seen.setdefault(f, dict(kw, M=32))
    assert sorted(seen) == ['F1', 'F2', 'F3', 'F4', 'F5', 'F6']
    for f, kw in sorted(seen.items()):
        t = FP.title_fn({(f, 'x'): kw})(f, 'x', 32); assert t and t.startswith('$') and r'\tfrac' not in t
        fig = plt.figure(figsize=(7.4, 3.6)); fig.suptitle(t, fontsize=7.5); fig.canvas.draw(); _no_codes(fig); plt.close(fig)
