"""test_rc_accept.py -- MACHINE CHECK for the rc-acceptance class (3rd occurrence, 22 Nov: stage A' smoke rc 5, the HIT
smoke, v2 job 30122459's B_extra on nof's production rc 6).  Static (ast, no imports): no code under experiments/S5_3d may
decide acceptance with a LITERAL return-code comparison -- `rc == 0`, `rc != 0`, `rc in (0, 5)`, `rc not in (...)`,
`returncode == 0`, ... -- on a name that holds a return code (rc, rcs, ..._rc, rc_..., returncode).  A nof run's acceptance
is hl_job.nof_accept(run_dir, rc) (rc 0 / 6 + the smoke rule).  Comparisons of return codes of processes that are NOT nof
runs are allowed only through ALLOW below, one entry per (file, source line text) with its reason.
benign_v1's two nof-rc hits of 22 Nov were fixed by the A' lane (7a5f0e59: hook_error_rc via nof_accept); bn_herm.py's
census-pinned line is allow-listed with that reason.
    python -B test_rc_accept.py [--only <dir>] [--list]       exit 1 on any violation (printed: file:line: text)"""
import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
RC_NAME = re.compile(r"(^|_)(rc|rcs|returncode)($|_)")
# (path relative to experiments/S5_3d with '/', stripped source line) -> reason: a return code that is NOT a nof run
ALLOW = {
    ("v2_trainer_20261122/v2_job.py", "return (0 if rc == 0 else 5), dict(case=case, rung=rung, rc=rc, stat=st, peak_bytes=st.get(\"peak_bytes\"))"):
        "v2_stageb.py gen's OWN exit code (0 ok / 5 identity or target failure), not nof's",
    ("v2_trainer_20261122/v2_job.py", "return (0 if not any(rcs) else 5), dict(rcs=rcs, ckpt=last_ckpt(a.run, r))"):
        "v2_train.py worker exit codes (0 / 3 / 6), not nof runs",
    ("v2_trainer_20261122/test_v2_job.py", "check(\"(a) rc 6 runs accepted, none relaunched: rc %s, launched %d\" % (rc, len(launched)), rc == 0 and not launched)"):
        "the test of v2_job.phase's own return code",
    ("v2_trainer_20261122/test_v2_job.py", "check(\"(b) an rc-3 run stops the phase: rc %s (relaunched %d)\" % (rc, len(launched)), rc == 5 and len(launched) == 2)"):
        "the test of v2_job.phase's own return code",
    ("v2_trainer_20261122/test_v2_train.py", "check(\"prep rc 0\", rc == 0)"): "v2_train.py prep's exit code (not a nof run)",
    ("v2_trainer_20261122/test_v2_train.py", "check(\"workers rc %s\" % rcs, rcs == [0, 0, 0])"): "v2_train.py worker exit codes",
    ('nn2_inloop1/benign_v1/bn_aprime.py', 'ok = rc == 0'):
        "cs pool exit code (each task's done predicate is bn_aprime.nof_done = hl_job.nof_accept)",
    ('nn2_inloop1/benign_v1/bn_aprime.py', 'ok = ok and x.returncode == 0'):
        'bn_c3cmp.py identity comparison exit code, not a nof run',
    ('nn2_inloop1/benign_v1/bn_aprime.py', 'return 0 if rc == 0 else 4'):
        'cs pool exit code (task done = nof_accept)',
    ('nn2_inloop1/benign_v1/bn_aprime.py', 'return 0 if (rc == 0 and res["complete"]) else 4'):
        'V2 price-table builder (cs_table) exit code, not a nof run',
    ('nn2_inloop1/benign_v1/bn_aprime.py', 'idn.append(dict(case=r["case"], N=r["N"], stored=src, identical=x.returncode == 0, rc=x.returncode))'):
        'bn_c3cmp.py identity exit code',
    ('nn2_inloop1/benign_v1/bn_census.py', 'c3_ok = rc_pool == 0'):
        'cs pool exit code (C3 identity runs; task done predicate)',
    ('nn2_inloop1/benign_v1/bn_census.py', 'ok = c1_ok and r.returncode == 0 and c3_ok'):
        'test_bn_gate.py exit code (unit tests), not a nof run',
    ('nn2_inloop1/benign_v1/bn_census.py', 'c3_ok = c3_ok and rr.returncode == 0'):
        'bn_c3cmp.py identity exit code',
    ('nn2_inloop1/benign_v1/bn_kh0101.py', 'ok = (rc == 0 and res["identity_rc"] == 0 and res["n_scalar_rows"] > 0 and res["all_finite"] and res["join_ok"]'):
        'cs pool exit code + bn_c3cmp.py exit code',
    ('nn2_inloop1/benign_v1/bn_kh0101.py', 'return 0 if rc == 0 else 4'):
        'cs pool exit code',
    ('nn2_inloop1/benign_v1/bn_kh0101.py', 'good = (rc_j == 0 and res["v2_repro"]["ok"] and all(v["identical_other"] for v in res["cross_check"].values())'):
        'bn_census_join.main exit code, not a nof run',
    ('nn2_inloop1/benign_v1/bn_kh0101.py', 'return 0 if (rc == 0 and s.get("setup_complete") and s.get("ref_complete")) else 4'):
        'cs pool exit code',
    ('nn2_inloop1/benign_v1/test_bn_aprime.py', 'check("(f) dry rc 0, 136 runs planned", rc == 0 and len(p["runs"]) == 136)'):
        "test of bn_aprime dry's own exit code",
    ('nn2_inloop1/benign_v1/test_bn_aprime.py', 'out = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else {}'):
        'test helper subprocess exit code',
    ('nn2_inloop1/benign_v1/test_bn_aprime.py', 'r.returncode, r.stderr[-300:]), r.returncode == 0 and out.get("hl", "").startswith(si)'):
        'test helper subprocess exit code',
    ('nn2_inloop1/benign_v1/test_bn_aprime.py', 'check("(g) no stored lock runs here -> identity n 0 -> overall not ok (rc 6)", r["identity"]["n"] == 0 and rc == 6)'):
        "test of bn_aprime tables' own exit code 6 (table check failed)",
    ('nn2_inloop1/benign_v1/test_bn_kh0101.py', 'check("(b) clean main(): bn_herm\'s rc passed through, no guard files", rc == 0 and not os.path.exists(mk))'):
        'test with a stub solver returning 0',
    ('nn2_inloop1/benign_v1/test_bn_kh0101.py', 'rc == 9 and os.path.exists(mk) and g["aborted"] and len(rows) == 2 and g["last_clean"]["k"] == 1'):
        "test of the guard's own exit code 9",
    ('nn2_inloop1/benign_v1/test_bn_kh0101.py', 'check("(c) dry rc 0, plan ok", rc == 0 and p["ok"])'):
        "test of the dry command's exit code",
    ('nn2_inloop1/benign_v1/test_bn_kh0101.py', 'check("(d) stage on the census_3 copy: rc 0, 90 runs", rc == 0 and st["census3_runs"] == 90)'):
        "test of the stage command's exit code",
    ('nn2_inloop1/benign_v1/test_bn_kh0101.py', 'check("(d) the case\'s 10 census rows \'ok\', steps > 0, rc 0", rc == 0 and len(r["case_rows"]) == 10 and all('):
        "test of the tables command's exit code",
    ('nn2_inloop1/benign_v1/bn_herm.py', 'if BOX["err"] and rc == 0:'):
        "census-pinned file (bytes frozen for the delivered censuses), superseded by bn_herm_guard.hook_error_rc (nof_accept; A' lane 7a5f0e59); audit: 0 hook errors in aprime_1 / khk6_1 / kh0101_1",
    ('nn2_inloop1/benign_v1/bn_aprime.py', 'idn.append(dict(case=r["case"], N=r["N"], stored=src, identical=x.returncode == 0, rc=x.returncode,'):
        "bn_c3cmp.py's identical-exit code, not a nof run",
    ('nn2_inloop1/benign_v1/test_bn_aprime.py', 'check("(k) guarded entry: rc-6 run with a hook error -> 8", rc == 8)'):
        "a test assertion on the guarded entry's own exit code",
    ('eqerr_20261122/test_eq_job_paths.py', 'ok = r.returncode == 0 and len(out) == 3 and all(os.path.normcase(os.path.abspath(x)).startswith('):
        'a test helper subprocess (prints sys.path) exit code, not a nof run',
    ('v2_trainer_20261122/test_v2_job.py', 'rc == 0 and len(joined) == sum(len(v) for v in B.EXTRA_RUNGS.values())'):
        "the test of v2_job.main's own return code",
    ('v2_trainer_20261122/v2_job.py', 'ok = ok and rc == 0  # rc of v2_stageb gen (its own codes), allow-listed in test_rc_accept'):
        "v2_stageb.py gen's OWN exit code (0 ok / 5 identity or > 5 % unlabelled / 7 raised), not nof's",
    ('v2_trainer_20261122/v2_job.py', 'return (0 if rc == 0 and chk["ok"] else 5), res'):
        "v2_job's own phase / pack return codes (not nof)",
    ('alt_arms_20261123/test_alt_flow.py', 'rc == 7 and sm["tracks_run"] == ["H"] and "bit for bit" in sm["armF_failed"] and len(w.pools) == 1'):
        "the test of alt_job.all_steps' own exit code (7 = arm F dropped by the smoke), not a nof run",
    ('alt_arms_20261123/test_alt_flow.py', 'rc == 5 and not w.pools and not rows and not sm["ok"])'):
        "the test of alt_job.all_steps' own exit code (5 = smoke STOP), not a nof run",
}


def rc_name(node):
    if isinstance(node, ast.Name):
        return RC_NAME.search(node.id) is not None
    if isinstance(node, ast.Attribute):
        return RC_NAME.search(node.attr) is not None
    if isinstance(node, ast.Subscript):
        return rc_name(node.value)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
        a = node.args[0] if node.args else None
        return isinstance(a, ast.Constant) and isinstance(a.value, str) and RC_NAME.search(a.value) is not None
    return False


def literal_int(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return bool(node.elts) and all(literal_int(e) for e in node.elts)
    return False


def violations_in(path):
    src = open(path, encoding="utf-8", errors="replace").read()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    lines = src.splitlines()
    out = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Compare):
            continue
        sides = [n.left] + list(n.comparators)
        if not any(isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) for op in n.ops):
            continue
        if any(rc_name(s) for s in sides) and any(literal_int(s) for s in sides):
            out.append((n.lineno, lines[n.lineno - 1].strip()))
    return out


def scan(root):
    res = []
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(".py"):
                p = os.path.join(d, f)
                rel = os.path.relpath(p, S5).replace(os.sep, "/")
                for ln, text in violations_in(p):
                    if (rel, text) not in ALLOW:
                        res.append((rel, ln, text))
    return res


def selftest():
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "x.py")
    open(p, "w").write("rc = run()\nif rc not in (0, 5):\n    pass\nok = J.nof_accept(d, rc)[0]\nif sm.get('rc') == 6:\n"
                       "    pass\nn = len(x) == 0\n")
    v = violations_in(p)
    return [ln for ln, _ in v] == [2, 5]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root = S5
    if "--only" in argv:
        root = os.path.abspath(argv[argv.index("--only") + 1])
    ok_self = selftest()
    print("%s self-test: 'rc not in (0, 5)' and \"sm.get('rc') == 6\" are caught; nof_accept and len(x) == 0 pass"
          % ("PASS" if ok_self else "FAIL"))
    v = scan(root)
    for rel, ln, text in v:
        print("  %s:%d: %s" % (rel, ln, text))
    print("%s no literal rc acceptance under %s: %d violation(s)" % ("PASS" if not v else "FAIL",
                                                                     os.path.relpath(root, S5) or ".", len(v)))
    return 0 if (ok_self and not v) else 1


if __name__ == "__main__":
    sys.exit(main())
