"""test_hpt.py -- tests of the job-34995713 fix (hp_table3.py, hp_resume.py) against the REAL modules (CPU, no jax).
A shadow 'integrators' package WITHOUT axpy_slope stands in for the venv's jax_fvm_parent.pth (the old home code copy)
and is put on PYTHONPATH, as on ORCD.
  repro    the real sp_v2_chain.py entry3 path running the real tcp_table.py on a 3-D label -> the job's exact error
           (AttributeError ... no attribute 'axpy_slope')
  fixed    the same path running hp_table3.py -> cost3d is THIS tree's, the fallback is installed, the child goes on
           into cmp20_table.main (stopped there on purpose: the test plan has no such case -> KeyError; no jax, no GPU)
  guard    integrators pre-imported from the shadow -> hp_table3 STOPs (never prices with a stale package)
  fallback the real tcp_axpy fallback on the tree's cost3d: negative slope -> nan, positive slope -> unchanged
  release  hp_resume.release_known on the job-34995713 rc pattern (real cs.given_up): the known-error task is given up
           before and runnable after, the move is recorded; a task with another error, a success line, a complete
           table or a 2-D case is NOT released
  commands hp_resume.table_cmd on the real comparator plan: 2-D commands byte-identical to hp_herm.table_cmd,
           3-D commands differ ONLY in the script (hp_table3.py)
    python3 -B test_hpt.py"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
CHAIN = os.path.join(S5, "herm_step_probe_20261208", "sp_v2_chain.py")
TCP = os.path.join(S5, "tgv_price_fix_20261228", "tcp_table.py")
T3 = os.path.join(HERE, "hp_table3.py")
PLAN = os.path.join(S5, "tgv_train_cmp_20261222", "plan.json")
N_OK = [0]


def ok(cond, msg):
    if not cond:
        raise AssertionError(msg)
    N_OK[0] += 1


def shadow(root):
    d = os.path.join(root, "oldhome", "integrators", "tools")
    os.makedirs(d)
    open(os.path.join(root, "oldhome", "integrators", "__init__.py"), "w").write("OLD = True\n")
    open(os.path.join(d, "cost3d.py"), "w").write("class PricingError(Exception):\n    pass\n")
    return os.path.join(root, "oldhome")


def child(root, script, lab="TGVk2p5000em02_64"):
    plan = os.path.join(root, "plan.json")
    json.dump({"cases": {}}, open(plan, "w"))     # no such case: cmp20_table.main stops with a KeyError
    env = dict(os.environ, PYTHONPATH=shadow_path[0], JAX_PLATFORMS="cpu")
    env.pop("SP_V2_REG", None)
    cmd = [sys.executable, "-B", CHAIN, "entry", script, "--plan", plan, "--case", lab, "--", "table", "--case", lab,
           "--out", os.path.join(root, "out"), "--work", os.path.join(root, "work"), "--dts", "hermes:10", "--tag",
           "hermfam"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=root)
    return r.returncode, r.stdout + r.stderr


shadow_path = [None]


def release(root):
    import hp_resume as HR
    sys.path.insert(1, os.path.join(S5, "nn2_inloop1", "cs16"))
    import cs
    out = os.path.join(root, "rel_out")
    os.makedirs(os.path.join(out, "done"))
    os.makedirs(os.path.join(out, "log"))
    os.makedirs(os.path.join(out, "tables"))
    labs = ["TGVa_64", "TGVb_64", "TGVc_64", "TGVd_64", "TG2e_64"]
    plan = dict(order=labs, cases={lab: dict(dim=(2 if lab.startswith("TG2") else 3)) for lab in labs})
    err_known = "Traceback ...\n" + HR.KNOWN + "\n"
    two_fail = "1 2026-12-28 14:23:40 5\n1 2026-12-28 14:23:45 5\n"
    spec = {"TGVa_64": (two_fail, err_known), "TGVb_64": (two_fail, "Traceback\nKeyError: 'x'\n"),
            "TGVc_64": ("0 2026-12-28 14:23:40 300\n1 2026-12-28 14:30:00 5\n", err_known),
            "TGVd_64": (two_fail, err_known), "TG2e_64": (two_fail, err_known)}
    for lab, (rc, lg) in spec.items():
        open(os.path.join(out, "done", "hermfam_%s.rc" % lab), "w").write(rc)
        open(os.path.join(out, "log", "hermfam_%s.log" % lab), "w").write(lg)
    lad = [10, 20]
    fams = {"%s@N%d" % (f, n): {} for n in lad for f in ("hermes_r", "hermes_c")}
    json.dump(dict(complete=True, dts=dict(hermes={"10": 1, "20": 1}), summary=dict(fams=fams)),
              open(HP_table_path(HR, out, "TGVd_64"), "w"))
    T = {lab: cs.Task("hermfam_%s" % lab, ["true"]) for lab in labs}
    ok(cs.given_up(out, T["TGVa_64"]), "before: known-error task given up (the job-35019478 skip)")
    rel = HR.release_known(out, plan=plan, lad_of=lambda lab: lad)
    ok(rel == ["hermfam_TGVa_64"], "released only the known-error 3-D task: %s" % rel)
    ok(not cs.given_up(out, T["TGVa_64"]) and not cs.ok(out, T["TGVa_64"]), "after: runnable, not ok")
    ok(cs.given_up(out, T["TGVb_64"]), "other error stays given up")
    ok(os.path.exists(os.path.join(out, "done", "hermfam_TGVc_64.rc")), "success line: untouched")
    ok(os.path.exists(os.path.join(out, "done", "hermfam_TGVd_64.rc")), "complete table: untouched")
    ok(os.path.exists(os.path.join(out, "done", "hermfam_TG2e_64.rc")), "2-D: untouched")
    recs = [json.loads(x) for x in open(os.path.join(out, "done", "released_rc.jsonl"))]
    ok(len(recs) == 1 and recs[0]["n_failed_lines"] == 2 and os.path.exists(recs[0]["moved_to"])
       and open(recs[0]["moved_to"]).read() == two_fail, "record + moved file bytes")
    ok(HR.release_known(out, plan=plan, lad_of=lambda lab: lad) == [], "second call: nothing more")


def HP_table_path(HR, out, lab):
    return HR.HP.table_path(out, lab)


def main():
    root = tempfile.mkdtemp(prefix="test_hpt_")
    shadow_path[0] = shadow(root)
    # repro: the job's exact failure
    rc, o = child(root, TCP)
    ok(rc != 0 and "has no attribute 'axpy_slope'" in o and "tcp_axpy.py" in o, "repro rc %s\n%s" % (rc, o[-1500:]))
    # fixed: tree cost3d, fallback installed, the child reaches cmp20_table's prewire
    rc, o = child(root, T3)
    want = "[hp_table3] cost3d %s" % os.path.join(SI, "integrators", "tools", "cost3d.py")
    ok(want in o, "fixed: cost3d line missing\n%s" % o[-1500:])
    ok("axpy_slope" not in o.split(want, 1)[1], "fixed: axpy_slope error after wiring\n%s" % o[-1500:])
    ok(rc != 0 and "cmp20_table.py" in o and "KeyError: 'TGVk2p5000em02_64'" in o, "fixed: did not reach cmp20_table "
       "rc %s\n%s" % (rc, o[-1500:]))
    # guard: integrators pre-imported from the shadow -> STOP
    g = ("import sys; sys.path.insert(0, %r); import integrators; sys.path.insert(0, %r); import hp_table3; "
         "hp_table3.wire()" % (shadow_path[0], HERE))
    r = subprocess.run([sys.executable, "-B", "-c", g], capture_output=True, text=True, cwd=root,
                       env=dict(os.environ, PYTHONPATH=""))
    ok(r.returncode != 0 and "hp_table3: STOP: integrators already imported" in r.stderr, "guard %s" % r.stderr[-800:])
    # fallback on the tree's cost3d (in this process, shadow NOT on the path)
    sys.path.insert(0, HERE)
    import hp_table3
    C3 = hp_table3.wire()
    ok(os.path.realpath(C3.__file__) == os.path.realpath(os.path.join(SI, "integrators", "tools", "cost3d.py")),
       "wire file %s" % C3.__file__)
    import tcp_axpy as TA
    stock = C3.axpy_slope
    log = []
    TA.install(C3, log)
    neg = {"axpy[n=12800]": 1.2e-4, "axpy[n=25600]": 1.1e-4, "axpy[n=51200]": 1.0e-4, "axpy[n=102400]": 1.05e-4}
    pos = {"axpy[n=12800]": 1.0e-4, "axpy[n=25600]": 1.1e-4, "axpy[n=51200]": 1.2e-4, "axpy[n=102400]": 1.6e-4}
    b, _a, _p = C3.axpy_slope(neg)
    ok(b != b and log[-1]["fallback"], "negative slope -> nan, recorded")
    ok(C3.axpy_slope(pos) == stock(pos) and not log[-1]["fallback"], "positive slope unchanged")
    C3.axpy_slope = stock
    # commands
    import hp_herm as HP
    orig = HP.table_cmd
    import hp_resume as HR
    ok(HP.table_cmd is HR.table_cmd and HR._orig_table_cmd is orig, "hp_herm.table_cmd patched")
    plan = json.load(open(PLAN))
    lad = [10, 20]
    n3 = 0
    for lab, pc in plan["cases"].items():
        a, b = orig(root, plan, lab, lad), HR.table_cmd(root, plan, lab, lad)
        if int(pc["dim"]) == 3:
            n3 += 1
            diff = [(x, y) for x, y in zip(a, b) if x != y]
            ok(len(a) == len(b) and diff == [(HP.TCP_TABLE, T3)], "3-D %s diff %s" % (lab, diff))
        else:
            ok(a == b, "2-D %s changed" % lab)
    ok(n3 == 5 and len(plan["cases"]) == 15, "5 of 15 cases 3-D")
    release(root)
    print("test_hpt: %d checks OK" % N_OK[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
