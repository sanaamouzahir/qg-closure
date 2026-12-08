"""benchmark/high_q_cost_error.py (26 Oct 2026, item 6): the base-vs-arm cost/error pairs canvas of the selected high-q cells and
the rows-based cost_vs_error_vs_base curves. Synthetic values / rows only (laptop, no simulation)."""
import os
import pytest
from HighOrderIntegration.benchmark import high_q_cost_error as CE, high_q_plots as H, arm_tree as AT, arm_plots as AP

ARM = H.ARM


@pytest.fixture(autouse=True)
def legend():
    old = AT.ARMS[ARM]['label']; H.install_legend()
    yield
    AT.ARMS[ARM]['label'] = old


def canvases(fn):
    seen = []
    def hook(fig, path):
        fig.canvas.draw()
        ax = fig.axes[0]
        seen.append(dict(path=path, labels=AP.canvas_labels(fig), pairs=[l for l in ax.get_lines() if l.get_label() == '_pair'],
                         lines={l.get_label(): l for l in ax.get_lines()}, texts=list(ax.texts) + [t for t in fig.texts if t is not fig._suptitle],
                         n_axes=len(fig.axes), title=fig._suptitle.get_text(),
                         legend=[t.get_text() for lg in fig.legends for t in lg.get_texts()],
                         yticks=[t.get_text() for t in ax.get_yticklabels() if t.get_text() and ax.get_ylim()[0] <= t.get_position()[1] <= ax.get_ylim()[1]],
                         xinv=ax.xaxis_inverted(), scales=(ax.get_xscale(), ax.get_yscale())))
    AP._SAVE_HOOKS.append(hook)
    try: out = fn()
    finally: AP._SAVE_HOOKS.remove(hook)
    return out, seen


def cell(Nt, be, bc, ae, ac, src=H.MAIN_SUB, sel=True):
    return dict(source=src, equation='' if src == H.MAIN_SUB else 'eq', group='T1', family='F3', setting='{}', M=256, Nt=Nt,
                base_err=be, base_Cmeas=bc, err=ae, Cmeas=ac, selected=sel)


def test_pairs_canvas(tmp_path):
    vals = [cell(8, 1e-4, 2000.0, 1.1e-4, 900.0), cell(16, 1e-5, 4000.0, 1.2e-5, 1500.0),
            cell(32, 1e-6, 8000.0, 1e-6, 3000.0, src=H.GEN_SUB),
            cell(64, float('nan'), 100.0, 1e-7, 50.0), cell(4, 1e-3, 0.0, 1e-3, 10.0),     # left out: non-finite / non-positive
            cell(2, 1e-2, 10.0, 1e-2, 9.0, sel=False)]                                   # not selected: not drawn, not listed
    (p, om), seen = canvases(lambda: CE.pairs_canvas(vals, str(tmp_path / 'x' / 'pairs.png')))
    assert p and os.path.isfile(AP.lp(p)) and len(seen) == 1
    c = seen[0]
    assert len(c['pairs']) == 3                                             # one grey line per drawn cell
    assert all(l.get_color() == '0.6' and l.get_linewidth() == 0.6 for l in c['pairs'])
    assert c['labels'] == {'base', ARM}
    assert sorted((o['Nt'], o['reason']) for o in om) == [(4, 'not finite or not positive: base C_meas'),
                                                          (64, 'not finite or not positive: base error')]
    assert not c['texts'] and c['n_axes'] == 1                              # no annotation / text box
    assert c['title'].startswith(AT.ARMS[ARM]['title']) and H.POP in c['title'] and 'N2loop' not in c['title']
    assert c['legend'][:2] == [AP.shown('base'), H.LEGEND] and CE.FILL_MAIN in c['legend'] and CE.FILL_GEN in c['legend']
    assert c['xinv'] and c['scales'] == ('log', 'log') and len(c['yticks']) >= 3
    assert c['lines'][f'{ARM} | gen'].get_markerfacecolor() == 'none'       # open = unseen equations
    assert c['lines'][f'base | main'].get_marker() == 'o' and c['lines'][f'{ARM} | main'].get_marker() == 'D'


def test_pairs_canvas_one_campaign_no_fill_legend(tmp_path):
    (p, om), seen = canvases(lambda: CE.pairs_canvas([cell(8, 1e-4, 2000.0, 1.1e-4, 900.0)], str(tmp_path / 'p.png')))
    assert p and not om and CE.FILL_MAIN not in seen[0]['legend'] and len(seen[0]['legend']) == 2


def test_pairs_canvas_nothing(tmp_path):
    assert CE.pairs_canvas([cell(8, 0.0, 1.0, 1.0, 1.0)], str(tmp_path / 'p.png'))[0] is None


def row(arm, Nt, err, C, stable=True, rej=False):
    return dict(arm=arm, family='F8', setting='{"M": 256}', M='256', Nt=str(Nt), dt=str(1.0 / Nt), err=str(err), Cmeas=str(C),
                stable=str(stable), rejected_regime=str(rej), kind='v3_arm')


def test_rows_cost_vs_error_vs_base(tmp_path):
    rows = [row('base', 4, 1e-3, 1000, rej=True), row('base', 8, 1e-4, 1500), row('base', 16, 1e-5, 2000), row('base', 32, 1e-6, 2600),
            row(ARM, 4, 1e-3, 600, stable=False), row(ARM, 8, 1e-4, 700), row(ARM, 16, 1e-5, 900), row(ARM, 32, 1e-6, 1300),
            row('N2', 8, 1e-4, 10)]                                         # another arm: never drawn
    ps, seen = canvases(lambda: CE.rows_cost_vs_error_vs_base(ARM, 'T1', 256, rows, str(tmp_path), H.campaign(), 'run_x'))
    assert len(ps) == 1 and os.path.isfile(AP.lp(ps[0]))
    assert ps[0] == AP._png(str(tmp_path), H.campaign(), ARM, 'cost_vs_error_vs_base', 'run_x', AT.group_words('T1', 256),
                            AP.setting_info('F8', '{"M": 256}')[0])
    c = seen[0]
    assert c['labels'] == {'base', ARM}
    assert len(c['lines'][ARM].get_xdata()) == 3 and len(c['lines']['base'].get_xdata()) == 3   # unstable / rejected rungs out
    assert not c['texts'] and c['xinv'] and c['scales'] == ('log', 'log') and len(c['yticks']) >= 3
    assert c['title'].startswith(AT.ARMS[ARM]['title']) and c['legend'] == [H.LEGEND, AP.shown('base')]


def test_rows_no_arm_rung_no_canvas(tmp_path):
    rows = [row('base', 8, 1e-4, 1500), row(ARM, 8, 1e-4, 700, rej=True)]
    assert CE.rows_cost_vs_error_vs_base(ARM, 'T1', 256, rows, str(tmp_path), H.campaign(), 'run_x') == []
