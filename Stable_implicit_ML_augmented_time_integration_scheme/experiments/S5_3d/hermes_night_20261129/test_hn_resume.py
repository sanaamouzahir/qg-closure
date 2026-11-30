"""test_hn_resume.py -- J1-prime resubmit onto an existing j1b/ overwrites nothing (TO_LANE_007 row 1).
Checks, without jax or data: (1) hn_train.write_prov is write-once (same provenance -> no write; different -> a new
provenance_resume_step<N>.json beside it, the old file byte-identical); (2) hn_j1b.slurm names the code-sha log by job id;
(3) hn_j1b.py copies T1's state only when j1b has none, and skips smoke / unit tests behind their done markers.
    python test_hn_resume.py"""
import ast
import json
import os
import re
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def load_write_prov():
    src = open(os.path.join(HERE, "hn_train.py"), encoding="utf-8").read()
    mod = ast.parse(src)
    keep = [n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name in ("wjson", "write_prov")]
    ns = dict(os=os, json=json)
    exec(compile(ast.Module(body=keep, type_ignores=[]), "hn_train_part", "exec"), ns)
    return ns["write_prov"]


def main():
    wp = load_write_prov()
    with tempfile.TemporaryDirectory() as d:
        prov = dict(training="T3", seed=0, steps=6000, meta=dict(a=[1.0, 2.0]))
        assert wp(d, prov, 0) == os.path.join(d, "provenance.json")
        b0 = open(os.path.join(d, "provenance.json"), "rb").read()
        assert wp(d, dict(prov), 1000) is None, "identical provenance must not be rewritten"
        q = wp(d, dict(prov, steps=7000), 1000)
        assert q == os.path.join(d, "provenance_resume_step1000.json"), q
        assert open(os.path.join(d, "provenance.json"), "rb").read() == b0, "provenance.json changed"
        assert json.load(open(q))["steps"] == 7000
    sl = open(os.path.join(HERE, "hn_j1b.slurm"), encoding="utf-8").read()
    assert "CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt" in sl
    assert not re.search(r"CODE_SHA256_\$\{SLURM_RESTART_COUNT", sl)
    assert "[ ! -e $J/done/unit_tests.ok ]" in sl
    jb = open(os.path.join(HERE, "hn_j1b.py"), encoding="utf-8").read()
    assert "if not os.path.exists(dst):" in jb and "shutil.copy2(src, dst)" in jb
    assert jb.index("if not os.path.exists(dst):") < jb.index("shutil.copy2(src, dst)")
    assert "if not os.path.exists(mark):" in jb
    tr = open(os.path.join(HERE, "hn_train.py"), encoding="utf-8").read()
    assert 'wjson(os.path.join(out, "provenance.json")' not in tr
    assert "if a.smoke or (step == 0 and best is None):" in tr      # init_val.json only on a fresh start
    print("test_hn_resume: 3 groups, ALL OK")


if __name__ == "__main__":
    main()
