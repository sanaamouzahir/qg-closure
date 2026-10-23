"""Every arm of scripts/submit_nn2only_trace.sh (TRACE_ARMS, including its appended lines, and ARMS1) has a plain-English legend
name and a colour in fullT_plots, and a label in evaluate.LABELS, so no plot can show a raw arm key. The script's names are canonical."""
import os, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E, fullT_plots as FP
from HighOrderIntegration.benchmark import main_plots_v3 as MP

SCRIPT = os.path.join(os.path.dirname(__file__), '..', 'scripts', 'submit_nn2only_trace.sh')

def _script_specs():
    """{VAR: spec} of TRACE_ARMS / ARMS1 as the shell builds them ('...' / "$VAR;..." lines, in order)"""
    out = {}
    for line in open(SCRIPT, encoding='utf-8'):
        m = re.match(r'''^\s*(TRACE_ARMS|ARMS1)=(['"])(.*)\2\s*$''', line.rstrip('\n'))
        if not m: continue
        var, val = m.group(1), m.group(3)
        out[var] = val.replace(f'${var}', out.get(var, '')).replace('${' + var + '}', out.get(var, ''))
    return out

def test_script_arms_all_labelled_and_coloured():
    specs = _script_specs()
    assert set(specs) == {'TRACE_ARMS', 'ARMS1'}, specs.keys()
    names = set()
    for var, spec in specs.items():
        arms = E.parse_arms(spec); assert arms, var; names |= set(arms)
    tr, s1 = set(E.parse_arms(specs['TRACE_ARMS'])), set(E.parse_arms(specs['ARMS1']))
    assert 'N2-Drate' in tr and 'N2-q0' in tr                 # the trace keeps the hyphenated keys
    assert 'N2_Drate' in s1 and 'N2_q0' in s1 and not any('-' in k for k in s1)   # stage 1: '_' (the fullT script refuses '-')
    for n in names:                                           # a '_' key is an alias of its '-' twin: same label, colour, style
        tw = n.replace('_', '-')
        if tw != n and tw in FP.ARM_LABELS:
            assert FP.ARM_LABELS[n] == FP.ARM_LABELS[tw] and E.LABELS[n] == E.LABELS[tw], n
            if tw in MP.TRACE_STYLE: assert MP.TRACE_STYLE.get(n) == MP.TRACE_STYLE[tw], n
    for var, spec in specs.items():                           # Sanaa 22 Oct: NN2 only, no NN3 in any arm of this job
        for k, (sc, o) in E.parse_arms(spec).items(): assert sc == 'rHEM3-base' and 'est_model' not in o, f'{var} {k}: not an NN2-only arm'
    for n in sorted(names):
        lab = FP.ARM_LABELS.get(n); assert lab and lab != n, f'{n}: no legend name in fullT_plots.ARM_LABELS'
        assert lab in FP.ARM_HUE and mcolors.is_color_like(FP.ARM_HUE[lab]), f'{n}: no colour in fullT_plots.ARM_HUE'
        assert n in E.LABELS, f'{n}: no label in evaluate.LABELS'
        if n != 'base': assert lab in MP.ML_HUE and lab in MP.ML_STYLE, f'{n}: not drawn by main_plots_v3'
    labs = {FP.ARM_LABELS[n] for n in names}                  # aliases collapse onto their twin's name
    hues = [mcolors.to_hex(FP.ARM_HUE[l]) for l in labs]
    assert len(set(hues)) == len(hues), 'two distinct script arms share a colour'
