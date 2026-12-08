"""arm_plots options for the high-q curves job (26 Oct): comparator_base=False (vs-comparators canvases without the base arm) and
ee_D (the cost-vs-M kind from a wider table set). Real rows: tests/arm_plots_fixture_recost_1903713 (as test_arm_plots.py)."""
import copy, os
from HighOrderIntegration.benchmark import arm_tree as AT
from HighOrderIntegration.benchmark import arm_plots as AP

DATA = os.path.join(os.path.dirname(__file__), 'arm_plots_fixture_recost_1903713')
C = AT.campaign_path()
RUNF = 'run_2026-10-26_1200_rules_legacy_1903709'
KEY = 'N2loop_Drate'
NOBASE = ('cost_vs_error_vs_comparators', 'order_of_accuracy_vs_comparators', 'cost_vs_M_at_equal_error_vs_comparators')


def _do(root, D, **kw):
    canv = []
    def hook(fig, path): canv.append((path, AP.canvas_labels(fig), [t.get_text() for lg in fig.legends for t in lg.get_texts()]))
    AP._SAVE_HOOKS.append(hook)
    try:
        res = AP.do_arm(KEY, D, str(root), C, RUNF, 'test1', 'legacy_1903709', 'conv', **kw)
    finally:
        AP._SAVE_HOOKS.remove(hook)
    return res, canv


def _kind(path):
    for k in AT.KIND_FOLDERS:
        if os.sep + k + os.sep in path: return k
    return None


def _by_kind(canv):
    out = {}
    for path, labs, leg in canv: out.setdefault(_kind(path), []).append((labs, leg))
    return out


def test_comparator_base_false_drops_base_on_vs_comparators_only(tmp_path):
    res, canv = _do(tmp_path, AP.load(DATA), comparator_base=False)
    bk = _by_kind(canv); base_name = AP.shown(AT.BASE)
    for k in NOBASE:
        assert bk.get(k), k
        for labs, leg in bk[k]:
            assert AT.BASE not in labs and KEY in labs and base_name not in leg, k
    assert any(c in labs for labs, _ in bk['cost_vs_error_vs_comparators'] for c in AP.COMPARATORS)
    assert bk.get('cost_vs_error_vs_base') and all(AT.BASE in labs for labs, _ in bk['cost_vs_error_vs_base'])
    assert all(AT.BASE in labs for labs, _ in bk['largest_stable_step_vs_comparators'])     # unchanged: keeps base
    for k in res['expected']: assert res['png'].get(k, 0) > 0, k


def test_default_keeps_base(tmp_path):
    res, canv = _do(tmp_path, AP.load(DATA))
    bk = _by_kind(canv)
    for k in NOBASE + ('cost_vs_error_vs_base',):
        assert bk.get(k) and any(AT.BASE in labs for labs, _ in bk[k]), k
    for labs, leg in bk['cost_vs_error_vs_comparators']: assert AP.shown(AT.BASE) in leg


def test_ee_D_feeds_cost_vs_M(tmp_path):
    full = AP.load(DATA); D = copy.deepcopy(full)
    for e in D['stems'].values(): e['equal_error'] = []
    k = 'cost_vs_M_at_equal_error_vs_comparators'
    assert k not in AP.expected_kinds(KEY, D, AT.PLOT_KINDS)
    assert k in AP.expected_kinds(KEY, D, AT.PLOT_KINDS, ee_D=full)
    res0, _ = _do(tmp_path / 'a', D)
    assert res0['png'].get(k, 0) == 0 and k not in res0['expected']
    res1, canv = _do(tmp_path / 'b', D, ee_D=full)
    assert res1['png'].get(k, 0) > 0 and k in res1['expected']
    assert any(p.endswith('.png') and os.path.isfile(AP.lp(p)) for p, _, _ in canv if _kind(p) == k)
