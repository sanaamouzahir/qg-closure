"""Static checks of the two vis-lane submit scripts (no bash, no qsub): the ONE-job rule and the queue/pe of each job.
Run from the repo: python -m pytest tests/test_vis_scripts.py -q"""
import os
import re

import pytest

T = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
A = os.path.join(T, 'scripts', 'submit_reference_fields_M256.sh')
B = os.path.join(T, 'scripts', 'submit_training_artefacts.sh')


def _code(path):
    """script text without comment lines and without the internal guard line that names the forbidden flags"""
    out = []
    for ln in open(path, encoding='utf-8', newline='').read().split('\n'):
        s = ln.strip()
        if s.startswith('#') or 'ERROR: internal: the qsub line has' in s:
            continue
        out.append(ln)
    return '\n'.join(out)


@pytest.mark.parametrize('path', [A, B])
def test_one_job_rules(path):
    raw = open(path, 'rb').read()
    assert b'\r' not in raw, 'CRLF line endings'
    code = _code(path)
    assert re.search(r'(^|\s)-t\s', code) is None, 'array flag -t'
    assert 'hold_jid' not in code
    assert 'h_vmem' not in code
    assert re.search(r'QUEUE="\$\{QUEUE:-ibamd\.q', code) is None
    assert 'ibamd.q is not allowed' in open(path, encoding='utf-8').read()
    assert len(re.findall(r'^Q=\(qsub ', code, flags=re.M)) == 1, 'exactly one qsub line'
    assert 'vis_import_gate' in code


def test_reference_fields_queue():
    code = _code(A)
    assert 'QUEUE="${QUEUE:-ib.q}"' in code
    assert 'SLOTS="${SLOTS:-24}"' in code and '-pe "$PE" "$SLOTS"' in code and 'PE="${PE:-smp}"' in code
    assert '-N "$JOBNAME"' in code and 'JOBNAME=hoi_reffields_M256' in code
    assert 'gpu=1' not in code
    assert '--job A --torch-optional' in code
    assert '--allow-M256' in code and 'FRAMES:-200' in code


def test_training_artefacts_queue():
    code = _code(B)
    assert 'QUEUE="${QUEUE:-ibgpu.q}"' in code
    assert '-q "$QUEUE" -l gpu=1 -pe "$PE" "$SLOTS"' in code
    assert 'SLOTS="${SLOTS:-4}"' in code and 'PE="${PE:-smp}"' in code
    assert '--require-torch-cuda' in code and 'run --device cuda' in code
    assert 'export HOI_MODELS="$BUNDLE/models"' in code
    assert 'HOI_DATA=' not in code, 'the v2 module reads HOI_DATA_TRAIN / HOI_DATA_VAL; never override HOI_DATA'


def test_training_artefacts_output_layout():
    """the script reports the vis lane v2 layout (ml/artefact_vis.py), not the old per-model folders"""
    txt = open(B, encoding='utf-8').read()
    assert 'validation/png/network_inputs/{predictor,N2,estimator}/<split>/' in txt
    assert 'validation/<ext>/training_artefacts/<model>/' in txt
    assert 'KINDS="predictor N2 estimator"' in txt and 'outputs_report "${HOI_RESULTS:-$BUNDLE/results}"' in txt
    assert 'HighOrderIntegration/ml/artefact_vis.py' in txt
    from HighOrderIntegration.ml import artefact_vis
    assert set(_code(B).split('KINDS="')[1].split('"')[0].split()) == set(artefact_vis.KIND_OF.values())
