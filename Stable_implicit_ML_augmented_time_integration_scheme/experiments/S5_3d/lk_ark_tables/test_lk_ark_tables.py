"""laptop tests of lk_ark_tables.py / lk_ark_price.py against the REAL tree (f7081a36) and REAL artefacts (L011):
  LKARK_TREE   the SI root of a checkout of f7081a36 (the deployed tree's files are sha-identical: TREE_SHA256_f7081a36.txt)
  LKARK_CMP3D  laptop copy of cmp20 run_2 (job 29752695; sha-identical to ORCD's report + tables)
  LKARK_R256   laptop copy of lecoanet_kh2d/sweep_256_1 (plan, done, tables, cmp records)
  LKARK_R512   laptop copy of sweep_512_c1em2 (plan, done, tables, cmp/ark3__warm records)
  LKARK_DOCS   docs/cost_tables_20261218
  LKARK_RUN16 + LKARK_WSL=1  the end-to-end `tables` + `check` on a real grid-16 lk_job RUN (WSL, jax CPU, JAX-Fluids)
A test whose artefact variable is unset is SKIPPED (reported), never stubbed.
    python -m pytest -q test_lk_ark_tables.py"""
import csv
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lk_ark_tables as LA  # noqa: E402
import lk_ark_price as LP  # noqa: E402

TREE = os.environ.get("LKARK_TREE")
CMP3D = os.environ.get("LKARK_CMP3D")
R256 = os.environ.get("LKARK_R256")
R512 = os.environ.get("LKARK_R512")
DOCS = os.environ.get("LKARK_DOCS")
RUN16 = os.environ.get("LKARK_RUN16")


def need(*v):
    if not all(v):
        pytest.skip("artefact variable unset")


def spec_local():
    return [dict(s, run={LA.R256: R256, LA.R512: R512}[s["run"]]) for s in LA.SPEC]


# ------------------------------------------------------------------------------------------------ the slurm lint rule
SLURM = open(os.path.join(HERE, "lk_ark_tables.slurm")).read()


def test_lint_real_slurm_clean():
    assert LA.lint_slurm(SLURM) == []


@pytest.mark.parametrize("old,new,msg", [
    ("#SBATCH -p mit_normal_gpu", "#SBATCH -p mit_preemptable", "partition"),
    (",node2433\n", "\n", "--exclude"),
    ("node3006,", "", "--exclude"),
    ('#SBATCH -J "Step probe"', '#SBATCH -J "lk ark tables"', "job name"),
    ("--time=01:00:00", "--time=06:00:00", "--time"),
    ("export JAX_ENABLE_X64=1", "export JAX_ENABLE_X64=0", "JAX_ENABLE_X64"),
    ("[ -f $LKARK/DEPLOY_OK ]", "[ -f $LKARK/X ]", "DEPLOY_OK"),
    ("| grep -q L40S", "| grep -q GPU", "GPU check"),
    ("$D check $A", "$D chk $A", "NaN guard"),
    ("$D gate3d $A", "$D g3d $A", "gate3d"),
    ("--gres=gpu:l40s:1", "--gres=gpu:h200:1", "--gres"),
    ("#SBATCH --open-mode=append", "#SBATCH --open-mode=append\n#SBATCH --requeue", "requeue"),
])
def test_lint_negative_fixtures(old, new, msg):
    assert old in SLURM
    v = LA.lint_slurm(SLURM.replace(old, new, 1))
    assert v and any(msg in x for x in v), v


def test_submit_script_cap_and_line():
    s = open(os.path.join(HERE, "submit_ark_solve_tables.sh")).read()
    assert "grep -c '^mit_normal'" in s and '[ "$n" -lt 3 ]' in s and "PENDING" in s
    assert s.count("sbatch ") == 1 and "DEPLOY_OK" in s
    assert "/orcd/scratch/orcd/010/sanaamz/lecoanet_kh2d/ark_solve_tables_1" in s
    assert "python" not in s.replace("#", "")


def test_submit_script_refuses_at_cap(tmp_path):
    """the real script under bash with a fake squeue (3 of our jobs on mit_normal_gpu) and a fake sbatch: refused rc 3,
    sbatch never called; with 2 jobs it calls sbatch once"""
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("no bash")
    d = tmp_path / "lkark"
    d.mkdir()
    shutil.copy(os.path.join(HERE, "submit_ark_solve_tables.sh"), d / "s.sh")
    (d / "DEPLOY_OK").write_bytes(b"ok\n")
    (d / "MANIFEST.sha256").write_bytes(("%s  s.sh\n" % LA.sha(str(d / "s.sh"))).encode())
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    log = tmp_path / "sbatch.log"
    for n, want in ((3, 3), (2, 0)):
        (bin_ / "squeue").write_bytes(("#!/bin/bash\n" + "".join("echo mit_normal_gpu\n" for _ in range(n)) +
                                       "echo mit_preemptable\n").encode())
        (bin_ / "sbatch").write_bytes(("#!/bin/bash\necho \"$@\" >> '%s'\n" % _posix(log)).encode())
        (bin_ / "mkdir").write_bytes(b"#!/bin/bash\nexit 0\n")
        for f in ("squeue", "sbatch", "mkdir"):
            os.chmod(bin_ / f, 0o755)
        script = "export PATH='%s':$PATH; cd '%s' && bash s.sh" % (_posix(bin_), _posix(d))
        r = subprocess.run([bash, "-c", script], capture_output=True, text=True)
        assert r.returncode == want, (r.stdout, r.stderr)
    lines = open(log).read().splitlines()
    assert len(lines) == 1 and "lk_ark_tables.slurm" in lines[0] and "ark_solve_tables_1" in lines[0]


def _posix(p):
    s = str(p).replace("\\", "/")
    if len(s) > 1 and s[1] == ":":
        s = "/" + s[0].lower() + s[2:]
    return s


# ------------------------------------------------------------------------------------------------ gate3d (real 3-D)
def test_gate3d_reproduces_stored_3d_rows_exactly():
    need(TREE, CMP3D)
    _LJ, CP = LA.import_tree(TREE)
    g = LA.gate3d(CP, CMP3D)
    assert g["ok"] and g["n"] == 40 and g["not_exact"] == 0, (g["n"], g["not_exact"])


def test_gate3d_negative_tampered_cost(tmp_path):
    """a copy of the real run with ONE stored cost changed by 1 ulp-ish: the gate must fail"""
    need(TREE, CMP3D)
    _LJ, CP = LA.import_tree(TREE)
    case = "TGVk0p2_64"
    dst = tmp_path / "run"
    for sub in ("cmp/ark3__warm/" + case, "cmp/ark4__warm/" + case, "cmp/ark4__cold/" + case):
        if os.path.isdir(os.path.join(CMP3D, sub)):
            shutil.copytree(os.path.join(CMP3D, sub), dst / sub)
    (dst / "tables").mkdir(parents=True)
    (dst / "inputs" / "tables").mkdir(parents=True)
    shutil.copy(os.path.join(CMP3D, "tables", case + "__cmp20.json"), dst / "tables")
    shutil.copy(os.path.join(CMP3D, "inputs", "tables", case + "__main.json"), dst / "inputs" / "tables")
    (dst / "report").mkdir()
    rows = list(csv.DictReader(open(os.path.join(CMP3D, "report", "runs_priced.csv"), newline="")))
    g0 = LA.gate3d(CP, str_(dst, rows), cases=(case,))
    assert g0["ok"] and g0["n"] > 0
    hit = next(r for r in rows if r["case"] == case and r["method"] == "ARK3" and r["cost"])
    hit["cost"] = repr(float(hit["cost"]) * (1 + 1e-12))
    g1 = LA.gate3d(CP, str_(dst, rows), cases=(case,))
    assert not g1["ok"] and g1["not_exact"] == 1


def str_(dst, rows):
    with open(dst / "report" / "runs_priced.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return str(dst)


# ------------------------------------------------------------------------------------------------ inputs (real 2-D RUNs)
def test_inputs_check_real_runs():
    need(TREE, R256, R512)
    LJ, _CP = LA.import_tree(TREE)
    for s in spec_local():
        ok, rec = LA.inputs_check(LJ, s)
        assert ok, (s["case"], rec["why"])
        assert rec["main_sha256"].startswith(LP.MAIN_SHA16[s["case"]])
        assert [x["name"] for x in rec["states"]] == ["c0", rec["states"][1]["name"], rec["states"][2]["name"],
                                                       rec["states"][3]["name"], "T"]
        assert rec["n_gen"] == int(4 * LJ.rjson(os.path.join(s["run"], "plan.json"))["cases"][s["case"]]["W"])


def test_inputs_check_negative():
    need(TREE, R256)
    LJ, _CP = LA.import_tree(TREE)
    s = spec_local()[0]
    ok, rec = LA.inputs_check(LJ, dict(s, ark3=[1272]))               # a completed rung left out
    assert not ok and any("completed ARK3" in w for w in rec["why"])
    ok, rec = LA.inputs_check(LJ, dict(s, ark3=[722, 1272, 2242]))    # an inadmissible rung listed
    assert not ok and any("N 722" in w for w in rec["why"])
    ok, rec = LA.inputs_check(LJ, dict(s, ark4_completed=[673]))
    assert not ok and any("ARK4" in w for w in rec["why"])


def test_price_case_without_family_refuses(tmp_path):
    """no cmp20 table: price_new has 'no fit' -> cost None; the harness must refuse, never fall back"""
    need(TREE, R256)
    _LJ, CP = LA.import_tree(TREE)
    rows, why = LA.price_case(CP, spec_local()[0], str(tmp_path))
    assert len(rows) == 2 and why and all(not r["ok"] for r in rows)
    assert all(r["priced_f"] is None for r in rows)


def test_price_case_nearest_fit_refused():
    """a REAL cmp20 table whose family is at another N (the 3-D TGV table on a 2-D record: nearest fit) is refused"""
    need(TREE, R256, CMP3D)
    _LJ, CP = LA.import_tree(TREE)
    s = dict(spec_local()[0])
    import tempfile
    d = tempfile.mkdtemp()
    shutil.copy(os.path.join(CMP3D, "tables", "TGVk0p2_64__cmp20.json"), os.path.join(d, "%s__cmp20.json" % s["case"]))
    rows, why = LA.price_case(CP, s, d)
    assert why and any("own-N cmp20 fit required" in w for w in why)
    shutil.rmtree(d)


def test_nonfinite_guard():
    assert LA.nonfinite(json.loads('{"a": [1.0, NaN], "b": {"c": Infinity, "d": null}}')) == ["/a[1]", "/b/c"]
    assert LA.nonfinite({"a": 1.0, "b": [2, None]}) == []


def test_spec_json_refused_in_slurm(monkeypatch, tmp_path):
    p = tmp_path / "s.json"
    p.write_text("[]")
    monkeypatch.setenv("SLURM_JOB_ID", "1")

    class A:
        spec_json, only = str(p), None
    with pytest.raises(SystemExit):
        LA.spec_of(A)


# ------------------------------------------------------------------------------------------------ the CSV fill
def test_fill_rows_changes_only_the_ark3_rows(tmp_path):
    need(DOCS)
    cols, rows, nl, raw = LP.read_csv(os.path.join(DOCS, "all_cases.csv"))
    keys = [(s["case"], N) for s in LA.SPEC for N in s["ark3"]]
    priced = [dict(case=c, N=N, priced_f=1000.0 + N, C_other=500.0, main_sha256="a" * 64, cmp20_sha256="b" * 64,
                   fit_N=N) for c, N in keys]
    new = [dict(r) for r in rows]
    assert LP.fill_rows(new, priced, "123") == 8
    out = tmp_path / "all.csv"
    LP.write_csv(str(out), cols, new, nl)
    old_lines, new_lines = raw.split(nl), open(out, newline="", encoding="utf-8").read().split(nl)
    assert len(old_lines) == len(new_lines)
    changed = [i for i, (x, y) in enumerate(zip(old_lines, new_lines)) if x != y]
    assert len(changed) == 8
    for i in changed:
        r = next(csv.DictReader([old_lines[0], new_lines[i]]))
        assert r["scheme"] == "ARK3" and (r["case"], int(r["N"])) in keys and "unpriced" not in r["note"]
    # write with no change == the original bytes (formatting preserved)
    LP.write_csv(str(out), cols, [dict(r) for r in rows], nl)
    assert open(out, newline="", encoding="utf-8").read() == raw


def test_ratios_on_real_herm_rows():
    need(DOCS)
    _c, rows, _nl, _raw = LP.read_csv(os.path.join(DOCS, "all_cases.csv"))
    lk = [dict(r) for r in rows if r["case"].startswith("LKH")]
    keys = [(s["case"], N) for s in LA.SPEC for N in s["ark3"]]
    LP.fill_rows(lk, [dict(case=c, N=N, priced_f=50000.0, C_other=1.0, main_sha256="a" * 64, cmp20_sha256="b" * 64,
                           fit_N=N) for c, N in keys], "x")
    rat = {(r["case"], r["target_relL2"]): r for r in LP.ratios(lk)}
    r = rat[("LKHc1em2_512", 1e-9)]                     # HERM 512 N 1810 (151300 f, 7.40e-10) vs ARK3 N 2558
    assert r["herm_N"] == "1810" and r["ark3_N"] == "2558" and abs(r["ratio_ark3_over_herm"] - 50000 / 151299.73674059598) < 1e-12
    r = rat[("LKHc2em5_256", 1e-8)]                     # the doc's pick: HERM N 640, 86438 f
    assert r["herm_N"] == "640" and r["ark3_N"] == "2242"
    assert rat[("LKHc2em5_256", 1e-9)]["herm_N"] is None


# ------------------------------------------------------------------------------------------------ end to end (WSL)
@pytest.mark.skipif(os.environ.get("LKARK_WSL") != "1", reason="needs the WSL jax CPU env (LKARK_WSL=1)")
def test_tables_and_check_end_to_end_grid16(tmp_path):
    """the REAL chain: lk_ark_tables tables + check on a copy of a laptop lk_job RUN (grid 16, LKHc4em2_16, ARK3 N 63,
    one completed ARK4 rung declared): table complete on the main table's 5 states, NaN guard clean, own-N price,
    identity records in NEW, RUN untouched (stat manifest), and RUN's own stored cmp20 table has the same families"""
    need(TREE, RUN16)
    run = tmp_path / "RUN"
    shutil.copytree(RUN16, run, ignore=shutil.ignore_patterns("runs", "price_hl", "deliver", "log", "mon", "smoke*"))
    os.remove(run / "tables" / "LKHc4em2_16__cmp20.json")       # RUN never held it for the 2-D grids either
    (run / "TREE_lk.txt").write_text(LA.TREE_COMMIT + "\n")     # the stamp lk_job.slurm writes at a RUN's first segment
    spec = [dict(case="LKHc4em2_16", grid=16, run=str(run), ark3=[63], ark4_completed=[19], gpu="cpu")]
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    new = tmp_path / "NEW"
    for cmd, want in (("tables", 0), ("check", 0)):
        rc = LA.main([cmd, "--tree", TREE, "--new", str(new), "--spec-json", str(sp)])
        assert rc == want, cmd
    t = json.load(open(new / "tables" / "LKHc4em2_16__cmp20.json"))
    old = json.load(open(os.path.join(RUN16, "tables", "LKHc4em2_16__cmp20.json")))
    assert sorted(t["summary"]["fams"]) == ["ark3_r@N63"] and "ark3_r@N63" in old["summary"]["fams"]
    assert [x["name"] for x in t["samples"]["states"]] == [x["name"] for x in old["samples"]["states"]]
    ck = json.load(open(new / "checks" / "check.json"))
    assert ck["ok"] and ck["cases"]["LKHc4em2_16"]["priced"][0]["fit_rule"] == "per-rung fit (own N)"
    assert json.load(open(new / "done" / "table_LKHc4em2_16.json"))["run_untouched"]


def test_run_manifest_detects_a_touched_run(tmp_path):
    """the RUN-untouched check on a copy of a real lk_job RUN: no change -> empty diff; an appended byte in a reference
    file, a new file in cases/ and a sample moved away -> each reported"""
    need(TREE, RUN16)
    LJ, _CP = LA.import_tree(TREE)
    run = tmp_path / "RUN"
    shutil.copytree(RUN16, run, ignore=shutil.ignore_patterns("runs", "price_hl", "deliver", "log", "mon", "smoke*"))
    s = dict(case="LKHc4em2_16", grid=16, run=str(run), ark3=[63])
    m0 = LA.run_manifest(LJ, s)
    assert LA.manifest_diff(m0, LA.run_manifest(LJ, s)) == dict(added=[], removed=[], changed=[])
    rf = next(os.path.join(dp, f) for dp, _d, fn in os.walk(run / "ref_out") for f in fn)
    with open(rf, "ab") as fh:
        fh.write(b" ")
    (run / "cases" / "new.json").write_bytes(b"{}")
    smp = next(os.path.join(dp, f) for dp, _d, fn in os.walk(run / "work" / "samples") for f in fn)
    os.replace(smp, tmp_path / "moved.npy")
    d = LA.manifest_diff(m0, LA.run_manifest(LJ, s))
    assert os.path.relpath(rf, run) in d["changed"] and os.path.join("cases", "new.json") in d["added"]
    assert os.path.relpath(smp, run) in d["removed"]
