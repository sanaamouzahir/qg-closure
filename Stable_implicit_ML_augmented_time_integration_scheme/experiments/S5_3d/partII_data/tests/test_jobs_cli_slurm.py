"""task packing (caps from measured peaks, refusal under 1.8x), resumable CPU runs, the CLI (dry run writes nothing,
refusal exit 2, P12 -> NN1_UNAVAILABLE.md), the SLURM template (rendered, nothing submitted)"""
import os
import re
import sys

import pytest

import _cfg
from p2d import cli
from p2d import config as C
from p2d import jobs as JB


def _c(tmp, extra=()):
    return _cfg.cfg(str(tmp), list(extra))


def test_caps_and_refusals(tmp_path):
    c = _c(tmp_path)
    t = [JB.Task("a", ["x"], mem_class="solver64"), JB.Task("b", ["x"], mem_class="solver64", est=9)]
    cp, tot = JB.caps(c, t)
    assert abs(cp["a"] - 1.8 * 1.6) < 1e-12 and tot == 46.0
    with pytest.raises(C.Refused):
        JB.caps(_c(tmp_path, ["resources.cap_factor=1.5"]), t)
    with pytest.raises(C.Refused):
        JB.caps(c, [JB.Task("z", ["x"], mem_class="solver128")])          # peak still a placeholder: refused
    with pytest.raises(C.Refused):
        JB.caps(c, [JB.Task("z", ["x"], mem_class="nope")])
    p = JB.plan(c, t)
    assert [x["id"] for x in p["todo"]] == ["b", "a"] and abs(p["todo"][0]["mem_fraction"] - 2.88 / 46.0) < 1e-12


def test_run_resume(tmp_path):
    c = _c(tmp_path)
    work = str(tmp_path / "w")
    mk = lambda i, rc: JB.Task("t%d" % i, [sys.executable, "-c", "import sys; sys.exit(%d)" % rc], gpu=False,  # noqa
                               done=os.path.join(work, "done", "t%d.ok" % i))
    tasks = [mk(0, 0), mk(1, 3), mk(2, 0)]
    assert JB.run(c, tasks, work, "test", say=lambda m: None) == 1
    assert os.path.exists(os.path.join(work, "done", "t0.ok")) and not os.path.exists(os.path.join(work, "done", "t1.ok"))
    assert JB.run(c, tasks, work, "test", say=lambda m: None) == 1          # only the failed one reruns
    assert JB.run(c, tasks, work, "test", say=lambda m: None) == 0          # max_tries 2 reached: not retried
    rc = open(os.path.join(work, "done", "t1.rc")).read().split("\n")
    assert len([x for x in rc if x.strip()]) == 2


def test_cli_dry_run_writes_nothing(tmp_path, capsys):
    a = ["--config", _cfg.EXAMPLE] + sum([["--set", s] for s in _sets(tmp_path)], [])
    assert cli.main(["p4", "--dry-run"] + a) == 2                    # the hooked runs' peak is not measured yet
    capsys.readouterr()
    rc = cli.main(["p4", "--dry-run", "--set", "resources.peaks_gb.solver64_hook=4.0"] + a)
    assert rc == 0
    out = capsys.readouterr().out
    assert "[dry] p4: 28 tasks" in out and "p2d.solver_entry" in out
    assert not os.path.exists(str(tmp_path / "partII_r5wp16_20261117"))


def test_cli_refusals(tmp_path, capsys):
    a = ["--config", _cfg.EXAMPLE] + sum([["--set", s] for s in _sets(tmp_path)], [])
    assert cli.main(["p8", "--dry-run"] + a) == 2                            # 128^3 inputs are placeholders
    assert "REFUSED" in capsys.readouterr().err
    assert cli.main(["p5", "--dry-run"] + a) == 2                            # P5 without the one-step pre-check
    assert cli.main(["p9-retrain", "--dry-run"] + a) == 2                    # retrain parent still to fill


def test_p12_unavailable(tmp_path):
    a = ["--config", _cfg.EXAMPLE] + sum([["--set", s] for s in _sets(tmp_path)], [])
    assert cli.main(["p12"] + a) == 0
    p = tmp_path / "partII_r5wp16_20261117" / "NN1_UNAVAILABLE.md"
    assert p.exists() and "NN1" in p.read_text()
    assert (tmp_path / "partII_r5wp16_20261117" / "LOG.md").exists()
    assert (tmp_path / "partII_r5wp16_20261117" / "provenance.csv").exists()


def test_render_slurm(tmp_path):
    a = ["--config", _cfg.EXAMPLE] + sum([["--set", s] for s in _sets(tmp_path) + [
        "slurm.env_file=/scratch/env.sh", "slurm.trace_pool=/tree/trace_pool.py",
        'slurm.trace_trees=["/tree", "/overlay"]']], [])
    out = str(tmp_path / "same_state.slurm")
    assert cli.main(["render-slurm", "--stage", "same-state", "--out", out] + a) == 0
    t = open(out).read()
    assert not re.search(r"@[A-Z_]+@", t)
    assert "#SBATCH -p mit_normal_gpu" in t and "--exclude=node3006," in t and "--signal=B:USR1@600" in t
    assert "trap 'stop USR1' USR1" in t and "trap 'stop TERM' TERM" in t
    assert "trace_pool.py\" --fail --tree" in t and "grep -q \"L40S\"" in t
    assert not re.search(r"^\s*wait\s*(;|$)", t, re.M)                       # never a bare wait
    assert "wait \"$CHILD\"" in t and "kill -0 \"$CHILD\"" in t
    assert "/orcd/pool" not in " ".join(ln for ln in t.splitlines() if not ln.lstrip().startswith("#"))
    assert cli.main(["render-slurm", "--stage", "same-state", "--out", out, "--config", _cfg.EXAMPLE]) == 2


def _sets(tmp_path):
    return ["code.tree_root=%s" % _cfg.SI, "code.python=%s" % sys.executable,
            "campaign.results_root=%s" % tmp_path, "campaign.date=20261117"]
