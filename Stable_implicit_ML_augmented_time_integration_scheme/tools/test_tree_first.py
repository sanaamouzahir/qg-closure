"""test_tree_first.py -- lesson L034 machine check: tools/check_tree_first.py (static) and tools/tree_guard.py (runtime).
Uses the REAL lab tree (this file's tree) and, for the runtime part, a fake STALE `integrators` package put ahead of the
tree on sys.path (as the venv's jax_fvm_parent.pth puts the home copy), like test_paa_tree_root.py (c552ad12).
The four recorded occurrences are reproduced from the real code at their pre-fix commits when git can read them
(skipped otherwise), and as minimal fixtures always.  Light: stdlib + pytest, no jax.
    cd <tree root> && python -m pytest -q tools/test_tree_first.py"""
import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(HERE)
CK = os.path.join(HERE, "check_tree_first.py")
TG = os.path.join(HERE, "tree_guard.py")
ALLOW = os.path.join(HERE, "tree_first_allow.txt")
S5 = os.path.join(TREE, "experiments", "S5_3d")
SUB = "Stable_implicit_ML_augmented_time_integration_scheme"


def run_ck(args, cwd):
    r = subprocess.run([sys.executable, "-I", CK] + list(args), cwd=cwd, capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout, r.stderr


def findings(args, cwd, tmp):
    out = os.path.join(str(tmp), "f_%d.json" % len(os.listdir(str(tmp))))
    rc, so, se = run_ck(list(args) + ["--json", out], cwd)
    assert rc in (0, 1), (rc, so, se)
    return rc, json.load(open(out))["findings"]


def fake_tree(tmp):
    """a tree root shape (integrators/ + ml3d/) so that dirname chains from __file__ resolve to it"""
    root = os.path.join(str(tmp), "tree")
    for p in ("integrators/scheme", "integrators/baseline", "integrators/rhs", "ml3d"):
        os.makedirs(os.path.join(root, p), exist_ok=True)
        open(os.path.join(root, p, "__init__.py"), "w").close()
    open(os.path.join(root, "integrators", "__init__.py"), "w").close()
    return root


def put(root, rel, src):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(textwrap.dedent(src) if not src.startswith("\n#RAW") else src[5:])
    return p


def git_show(commit, rel):
    r = subprocess.run(["git", "-C", TREE, "show", "%s:%s/%s" % (commit, SUB, rel)], capture_output=True, text=True)
    if r.returncode:
        pytest.skip("git object %s:%s not readable here" % (commit, rel))
    return r.stdout


def at(fs, name, kind=None):
    return [f for f in fs if f["file"].endswith(name) and (kind is None or f["kind"] == kind)]


# ------------------------------------------------------------------------------------------- static: known-bad
def test_33650012_real_pa_ark_7302c85c(tmp_path):
    """the comparator smoke: measure() / child_ark() import integrators.rhs before build() imports pa_ctx"""
    root = fake_tree(tmp_path)
    rel = "experiments/S5_3d/paa_comparators_20261218/pa_ark.py"
    put(root, rel, "\n#RAW" + git_show("7302c85c", rel))
    rc, fs = findings([root], root, tmp_path)
    lines = sorted(f["line"] for f in at(fs, "pa_ark.py", "lazy"))
    assert rc == 1 and {277, 423} <= set(lines), fs     # child_ark / measure (INCIDENT_LOG); alone, make_scheme too


def test_33650012_fixed_pa_ark_c552ad12_is_clean(tmp_path):
    rc, fs = findings([os.path.join(S5, "paa_comparators_20261218"), os.path.join(S5, "paper_anchored_herm_20261206"),
                       os.path.join(S5, "lecoanet_kh2d")], TREE, tmp_path)
    assert at(fs, "pa_ark.py") == [], at(fs, "pa_ark.py")


def test_33650012_fixture(tmp_path):
    root = fake_tree(tmp_path)
    put(root, "experiments/S5_3d/pa/pa_ctx.py", """
        import os, sys
        SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        while SI in sys.path:
            sys.path.remove(SI)
        sys.path.insert(0, SI)
        """)
    put(root, "experiments/S5_3d/pa/bad_entry.py", """
        import sys

        def build():
            import pa_ctx
            from integrators.rhs import heat

        def measure():
            from integrators.rhs import heat
            build()

        if __name__ == "__main__":
            measure()
        """)
    put(root, "experiments/S5_3d/pa/good_entry.py", """
        import sys
        import pa_ctx
        from integrators.rhs import heat

        if __name__ == "__main__":
            print(heat)
        """)
    rc, fs = findings([root], root, tmp_path)
    assert [f["line"] for f in at(fs, "bad_entry.py", "lazy")] == [9], fs
    assert at(fs, "good_entry.py") == [] and at(fs, "pa_ctx.py") == [], fs


def test_30414884_real_lk_herm_arm_dcbb010c(tmp_path):
    root = fake_tree(tmp_path)
    rel = "experiments/S5_3d/lecoanet_kh2d/lk_herm_arm.py"
    put(root, rel, "\n#RAW" + git_show("dcbb010c", rel))
    rc, fs = findings([root], root, tmp_path)
    assert rc == 1 and [f["line"] for f in at(fs, "lk_herm_arm.py", "append")] == [28], fs


def test_29901776_real_bn_aprime_858b33b4_flagged_5a052e0f_clean(tmp_path):
    """stage A' provenance(): `from integrators.scheme import hermlocked` after APPENDING the tree; fixed in 5a052e0f"""
    rels = ["experiments/S5_3d/nn2_inloop1/benign_v1/%s.py" % n for n in ("bn_aprime", "bn_lock_run")]
    got = {}
    for c in ("858b33b4", "5a052e0f"):
        root = fake_tree(tmp_path / c)
        for rel in rels:
            put(root, rel, "\n#RAW" + git_show(c, rel))
        rc, fs = findings([root], root, tmp_path)
        got[c] = sorted((f["file"].rsplit("/", 1)[-1], f["kind"], f["line"]) for f in fs)
    assert ("bn_aprime.py", "append", 40) in got["858b33b4"] and ("bn_aprime.py", "lazy", 176) in got["858b33b4"], got
    assert ("bn_lock_run.py", "append", 25) in got["858b33b4"], got
    assert got["5a052e0f"] == [], got


def test_append_fixture(tmp_path):
    """30414884 / 29901776: the tree APPENDED (after the .pth copy), then a lab import"""
    root = fake_tree(tmp_path)
    put(root, "experiments/S5_3d/x/app.py", """
        import os, sys
        SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        if SI not in sys.path:
            sys.path.append(SI)
        from integrators.scheme import hermlocked

        if __name__ == "__main__":
            pass
        """)
    rc, fs = findings([root], root, tmp_path)
    kinds = sorted((f["kind"], f["line"]) for f in at(fs, "app.py"))
    assert kinds == [("append", 5), ("bind", 6)], fs


def test_28233542_guarded_insert_skipped_after_append(tmp_path):
    """foc.py appends SI; a3c / s5_run then skip `if SI not in sys.path: insert(0, SI)` -> stale binding"""
    root = fake_tree(tmp_path)
    put(root, "experiments/S5_3d/x/lib_guarded.py", """
        import os, sys
        SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        if SI not in sys.path:
            sys.path.insert(0, SI)
        from integrators.scheme import rhem3
        """)
    put(root, "experiments/S5_3d/x/appender.py", """
        import os, sys
        SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        if SI not in sys.path:
            sys.path.append(SI)
        import lib_guarded

        if __name__ == "__main__":
            pass
        """)
    put(root, "experiments/S5_3d/x/clean.py", """
        import lib_guarded

        if __name__ == "__main__":
            pass
        """)
    rc, fs = findings([root], root, tmp_path)
    got = sorted((f["kind"], f["line"]) for f in at(fs, "appender.py"))
    assert got == [("append", 5), ("bind", 6)], fs
    assert at(fs, "clean.py") == [] and at(fs, "lib_guarded.py") == [], fs


def test_28233542_real_foc_append_flagged():
    rc, so, se = run_ck([os.path.join(S5, "fourth_order_cmp", "code")], TREE)
    assert "foc.py:48: append" in so, so


def test_bypath_rk3_lazy_ledger(tmp_path):
    """kh_ref3d (herm_hermes 4391db8d) loads the REAL lab rk3.py by file path; rk3.count_step imports ledger3d lazily"""
    loader = put(str(tmp_path), "hh/kh_ref3d_like.py", """
        import importlib.util, os
        LAB = os.environ["LAB_ROOT"]

        def load():
            spec = importlib.util.spec_from_file_location("rk3", os.path.join(LAB, "integrators", "baseline", "rk3.py"))
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m

        if __name__ == "__main__":
            load()
        """)
    rc, fs = findings([os.path.dirname(loader), os.path.join(TREE, "integrators")], str(tmp_path), tmp_path)
    b = at(fs, "kh_ref3d_like.py", "bypath")
    assert len(b) == 1 and "48:integrators.tools" in b[0]["reason"], fs


def test_waiver_and_allowlist(tmp_path):
    root = fake_tree(tmp_path)
    put(root, "experiments/a/w.py", """
        import os, sys
        from integrators.scheme import rhem3  # tree-first-ok: laptop fixture

        if __name__ == "__main__":
            pass
        """)
    put(root, "experiments/a/v.py", """
        from integrators.scheme import rhem3

        if __name__ == "__main__":
            pass
        """)
    al = os.path.join(str(tmp_path), "allow.txt")
    open(al, "w").write("experiments/a/v.py bind audited in the fixture\n")
    rc, fs = findings([root, "--allow", al], root, tmp_path)
    assert rc == 0 and len(fs) == 2 and all(f["waived"] or f["allowed"] for f in fs), fs
    open(al, "w").write("experiments/a/v.py bind\n")
    rc, so, se = run_ck([root, "--allow", al], root)
    assert rc not in (0, 1) and "REASON" in (so + se), (rc, so, se)


# ------------------------------------------------------------------------------------------- static: known-good
GOOD = ("paa_comparators_20261218/pa_ark.py", "paper_anchored_herm_20261206/pa_ctx.py",
        "paper_anchored_herm_20261206/pa_run.py", "lecoanet_kh2d/lk_ctx.py", "lecoanet_kh2d/lk_chain.py",
        "hermlocked/hl_driver.py", "hermlocked/hl_job.py", "lean_two_jobs/code/ltj.py", "nn2_inloop1/cs16/cs_case.py",
        "nn2_inloop1/wp16/wp_cmp.py", "nn2_inloop1/wp16/wp_table.py")


def test_known_good_entry_points_clean(tmp_path):
    rc, fs = findings([S5, os.path.join(TREE, "integrators"), os.path.join(TREE, "ml3d")], TREE, tmp_path)
    for g in GOOD:
        assert at(fs, g) == [], (g, at(fs, g))


def test_lab_tree_clean_under_allowlist():
    """the deploy pre-check: the whole lab tree passes with the audited allowlist (a new finding fails it)"""
    rc, so, se = run_ck([".", "--allow", ALLOW], TREE)
    assert rc == 0, so + se


# ------------------------------------------------------------------------------------------- runtime: tree_guard
def stale_pkg(tmp):
    d = os.path.join(str(tmp), "stale")
    for p in ("integrators", "integrators/baseline", "integrators/scheme"):
        os.makedirs(os.path.join(d, p), exist_ok=True)
        open(os.path.join(d, p, "__init__.py"), "w").write("STALE = True\n")
    open(os.path.join(d, "integrators", "baseline", "ark3.py"), "w").write("STALE = True\n")
    return d


def child(code, stale, env_extra=None):
    pre = ("import sys, os, json, importlib.util\nsys.path[:0] = [%r]\n"
           "_s = importlib.util.spec_from_file_location('tree_guard', %r)\nTG = importlib.util.module_from_spec(_s)\n"
           "_s.loader.exec_module(TG)\nTREE = %r\n" % (stale, TG, TREE))
    env = dict(os.environ, **(env_extra or {}))
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, "-I", "-c", pre + textwrap.dedent(code)], cwd=str(stale), env=env,
                       capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def test_runtime_stale_ahead_reproduces_failure(tmp_path):
    rc, out, err = child("from integrators.baseline import ark4\n", stale_pkg(tmp_path))
    assert rc != 0 and "ark4" in err, err[-300:]


def test_runtime_tree_first_then_assert_ok(tmp_path):
    rc, out, err = child("""
        TG.tree_first(TREE)
        got = TG.assert_tree_imports(TREE, ("integrators",))
        from integrators.baseline import ark3, ark4
        print(json.dumps(dict(got=got, a3=ark3.__file__, a4=ark4.__file__, stale=hasattr(ark3, "STALE"),
                              bad=TG.tree_check(TREE, ("integrators",)))))
        """, stale_pkg(tmp_path))
    assert rc == 0, err[-400:]
    d = json.loads(out.splitlines()[-1])
    root = os.path.realpath(TREE) + os.sep
    assert not d["stale"] and d["bad"] == [] and all(os.path.realpath(p).startswith(root) for p in (d["a3"], d["a4"]))


def test_runtime_prebound_stale_raises(tmp_path):
    rc, out, err = child("""
        import integrators
        try:
            TG.assert_tree_imports(TREE, ("integrators",))
        except TG.TreeGuardError as ex:
            print("REFUSED", ex)
            sys.exit(7)
        """, stale_pkg(tmp_path))
    assert rc == 7 and "REFUSED" in out and "outside the tree" in out, (out, err[-300:])


def test_runtime_agrees_with_lk_chain_tree_check(tmp_path):
    """same verdict as the production guard lk_chain.tree_check (f7081a36) on the same process state"""
    code = """
        sys.path.insert(1, os.path.join(TREE, "experiments", "S5_3d", "lecoanet_kh2d"))
        import lk_chain as LC
        %s
        import integrators, integrators.scheme
        lk = sorted(n for n, _f in LC.tree_check())
        tg = sorted(n for n, _f in TG.tree_check(TREE, ("integrators",)) if n in LC.TREE_MODS)
        print(json.dumps(dict(lk=lk, tg=tg)))
        """
    for setup, want in (("", ["integrators", "integrators.scheme"]), ("TG.tree_first(TREE)", [])):
        rc, out, err = child(code % setup, stale_pkg(tmp_path), dict(S5_CODE_ROOT=TREE))
        assert rc == 0, err[-400:]
        d = json.loads(out.splitlines()[-1])
        assert d["lk"] == d["tg"] == want, (setup, d)
