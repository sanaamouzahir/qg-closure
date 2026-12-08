"""L009 (23 Oct): evaluate has TWO passes-per-step definitions; each is written next to its number. Row attribution:
passes_per_step = (nnewton - nnewton_start) / nsteps (start EXCLUDED); summarize pass_limited: passes = npicard / nsteps (start
INCLUDED) plus the excluded-start ratio passes_per_step, each with its *_def column."""
import csv, math, os
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E

def test_attribution_row_carries_its_definition():
    out = E.attribution_fields(dict(nnewton=50, nsteps=10), dict(nn0=20, trace=None, tr0=0))
    assert out['passes_per_step'] == 3.0 and out['nnewton_start'] == 20 and out['passes_per_step_def'] == E.PPS_DEF
    assert 'EXCLUDED' in E.PPS_DEF and 'INCLUDED' in E.PASSES_DEF

def test_pass_limited_labels_both_definitions(tmp_path):
    # one setting, base + arm on 2 rungs; the start phase differs by arm, so the two definitions give different ratios
    hdr = ['label', 'family', 'setting', 'M', 'arm', 'scheme', 'Nt', 'err', 'stable', 'nsteps', 'npicard', 'nnewton', 'nnewton_start',
           'passes_per_step', 'nsubfb', 'Cmeas', 'wall', 'Cmeas_def', 'rejected_regime']
    rows = []
    for nt in (8, 16):
        for arm, npic, nst in (('base', 60, 30), ('N2', 40, 4)):
            ns = nt; nn = npic
            rows.append(dict(label=f'F1_x__N64_Nt{nt}', family='F1', setting='s0', M=64, arm=arm, scheme='rHEM3-base', Nt=nt, err=1e-6 / nt,
                             stable='True', nsteps=ns, npicard=npic, nnewton=nn, nnewton_start=nst, passes_per_step=(nn - nst) / ns, nsubfb=0,
                             Cmeas=100.0 + npic, wall=1.0, Cmeas_def='ledger_v1', rejected_regime=''))
    p = tmp_path / 'rows_T1hiM_M64.csv'
    with open(p, 'w', newline='') as fh: w = csv.DictWriter(fh, hdr); w.writeheader(); w.writerows(rows)
    S = E.summarize(str(p), print_=False, csv_prefix=str(tmp_path / 'summary'))
    pl = [r for r in S['pass_limited'] if r['arm'] == 'N2']
    assert len(pl) == 1; r = pl[0]
    assert r['passes_def'] == E.PASSES_DEF and r['passes_per_step_def'] == E.PPS_DEF
    want_incl = (40 / 8 / (60 / 8) + 40 / 16 / (60 / 16)) / 2
    want_excl = ((40 - 4) / 8 / ((60 - 30) / 8) + (40 - 4) / 16 / ((60 - 30) / 16)) / 2
    assert math.isclose(r['passes'], want_incl, rel_tol=1e-12) and math.isclose(r['passes_per_step'], want_excl, rel_tol=1e-12)
    assert not math.isclose(r['passes'], r['passes_per_step'])
    with open(tmp_path / 'summary_pass_limited.csv') as fh: got = list(csv.DictReader(fh))
    assert got and got[0]['passes_def'] == E.PASSES_DEF and got[0]['passes_per_step_def'] == E.PPS_DEF
