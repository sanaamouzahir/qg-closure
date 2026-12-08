"""benchmark/high_q_vs_q.py (26 Oct 2026): the fitted curves y = exp(a)(1-q)^(-b) and the two vs-q canvases with curves."""
import math, os
import numpy as np
import pytest
from HighOrderIntegration.benchmark import high_q_vs_q as V, high_q_plots as H, arm_tree as AT, arm_plots as AP

QS = [0.42, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def cell(q, i, status='ok', selected=True):
    bC = 100.0 * (1 + i)                              # spread of orders of magnitude between cells is removed by the normalisation
    bce = bC * 4.0 / (1 - q) ** 0.8                   # base cost at the arm error
    C = bC * 1.5
    return dict(source='src', equation='', group='GBL', family='F8', setting=f's{i}', M=256, Nt=8 * (i + 1), base_q=q,
                base_passes_per_step=2.0 / (1 - q), passes_per_step=3.0, base_Cmeas=bC, Cmeas=C,
                base_cost_at_arm_error=bce if status == 'ok' else math.nan, cost_ratio_equal_error=C / bce if status == 'ok' else math.nan,
                equal_error_status=status, selected=selected)


def vals():
    v = [cell(q, i) for i, q in enumerate(QS)]
    v.append(cell(0.66, 20, status='outside base ladder'))
    v.append(cell(0.77, 21, selected=False))
    return v


def test_fit_recovers_exponents():
    fb = V.fit_curve(QS, [2.0 / (1 - q) for q in QS])
    fa = V.fit_curve(QS, [3.0] * len(QS))
    assert abs(fb['b'] - 1) < 1e-10 and abs(math.exp(fb['a']) - 2) < 1e-10 and fb['r2'] > 1 - 1e-12 and fb['n'] == len(QS)
    assert abs(fa['b']) < 1e-10 and abs(math.exp(fa['a']) - 3) < 1e-10
    assert isinstance(fb['form'], str) and (fb['q_min'], fb['q_max']) == (min(QS), max(QS))


def test_fit_none_cases():
    assert V.fit_curve([0.5, 0.6], [1, 2]) is None
    assert V.fit_curve([0.5, 0.5, 0.5], [1, 2, 3]) is None
    assert V.fit_curve([0.5, 0.6, 0.7], [1, 0, 3]) is None
    assert V.fit_curve([0.5, 0.6, 0.7], [1, -1, 3]) is None


def test_fit_xy_in_range_and_monotone():
    f = V.fit_curve(QS, [2.0 / (1 - q) * (1.1 if i % 2 else 0.9) for i, q in enumerate(QS)])
    q, y = V.fit_xy(f, n=50)
    assert len(q) == 50 and q.min() >= f['q_min'] - 1e-15 and q.max() <= f['q_max'] + 1e-15
    assert np.all(np.diff(y) > 0) and 0 < f['r2'] < 1


def test_ratio_identity_and_left_out():
    pts, om = V.cost_points(vals())
    assert len(pts) == len(QS)
    for q, by, ay, v in pts:
        assert abs((ay / by) / v['cost_ratio_equal_error'] - 1) < 1e-12
    assert len(om) == 1 and om[0]['Nt'] == 8 * 21 and 'outside base ladder' in om[0]['reason']


def _inspect(seen):
    def hook(fig, path):
        ax = fig.axes[0]
        seen.append(dict(path=path, texts=list(ax.texts) + [t for t in fig.texts if t is not fig._suptitle], title=fig._suptitle.get_text(),
                         leg=[t.get_text() for lg in fig.legends for t in lg.get_texts()],
                         lines=[(l.get_label(), l.get_linestyle()) for l in ax.get_lines()],
                         nticks=len([t for t in ax.get_yticklabels() if t.get_text()])))
    return hook


def test_canvases(tmp_path):
    seen = []; hook = _inspect(seen); AP._SAVE_HOOKS.append(hook)
    try:
        p1, f1 = V.passes_vs_q_canvas(vals(), str(tmp_path / 'p' / 'x.png'))
        p2, f2, om = V.cost_equal_error_vs_q_canvas(vals(), str(tmp_path / 'c' / 'x.png'))
    finally: AP._SAVE_HOOKS.remove(hook)
    assert os.path.isfile(p1) and os.path.isfile(p2) and len(om) == 1
    b1 = {r['arm']: r['b'] for r in f1}
    assert abs(b1[AT.BASE] - 1) < 1e-10 and abs(b1[H.ARM]) < 1e-10 and all(r['n'] == len(QS) + 1 for r in f1)   # + the 'outside' cell
    b2 = {r['arm']: r['b'] for r in f2}
    assert abs(b2[AT.BASE] - 0.8) < 1e-10 and abs(b2[H.ARM]) < 1e-10 and all(r['n'] == len(QS) for r in f2)
    for s in seen:
        assert not s['texts'] and s['title'].startswith(AT.ARMS[H.ARM]['title']) and s['nticks'] >= 3
        assert len(s['leg']) == 4 and sum('fit' in t for t in s['leg']) == 2 and AP.shown(H.ARM) in s['leg']
        fits = [ls for lab, ls in s['lines'] if lab.endswith('| fit')]
        assert fits == ['-', '-']
    assert ('_one', ':') in seen[1]['lines'] and not any(l == '_one' for l, _ in seen[0]['lines'])
    assert any(t.startswith(AP.shown(AT.BASE)) and t != AP.shown(AT.BASE) for t in seen[1]['leg'])


def test_empty_returns_none(tmp_path):
    v = [cell(0.5, 0, selected=False)]
    assert V.passes_vs_q_canvas(v, str(tmp_path / 'a.png')) == (None, [])
    assert V.cost_equal_error_vs_q_canvas(v, str(tmp_path / 'b.png')) == (None, [], [])
