"""test_ptm.py -- laptop tests of ptm_state.py (stdlib, no jax, no simulation): the skip-if-done decision of the price
phase on fake output dirs written in pp_table.py's own formats, the failure marker, the TGV phase read-out, the plan
order, the provenance stamp (write, verify, tamper).   python -B test_ptm.py"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ptm_state as S  # noqa: E402


def wj(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        json.dump(o, fh, indent=1)


def run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = S.main(argv)
    return rc, buf.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="ptm_test_")
        self.pp, self.tc, self.m = (os.path.join(self.d, x) for x in ("pp", "tc", "m"))

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def table(self, c, complete=True, dry=False):
        wj(os.path.join(self.pp, "tables", "%s__%s.json" % (c, "dry" if dry else "main")),
           dict(complete=complete, case=c, dry=dry))

    def finish_pp(self, ok=True):
        for c in S.CASES_ORDER:
            self.table(c)
        wj(os.path.join(self.pp, "checks", "check.json"), dict(ok=ok, cases={c: dict(ok=True) for c in S.CASES_ORDER}))
        with open(os.path.join(self.pp, "TABLES_SHA256.txt"), "w") as fh:
            fh.write("x  plan.json\n")


class PricePhase(Base):
    def test_empty_runs(self):
        rc, out = run(["pp-decide", "--m-out", self.m, "--pp-out", self.pp])
        self.assertEqual(rc, 10)
        self.assertIn("0/7 tables complete", out)
        self.assertIn("C4 C5 C2 C3 V1 C1 C0", out)

    def test_partial_runs_only_missing(self):
        self.table("C4", dry=True)
        for c in ("C4", "C5", "C2"):
            self.table(c)
        wj(os.path.join(self.pp, "tables", "C3__main.json.not_alone.json"), dict(complete=True))
        rc, out = run(["pp-decide", "--m-out", self.m, "--pp-out", self.pp])
        self.assertEqual(rc, 10)
        self.assertIn("3/7 tables complete and NOT re-timed; to time: C3 V1 C1 C0", out)
        self.assertIn("C3=not_alone", out)
        self.assertIn("dry pass C4: complete", out)

    def test_incomplete_json_not_done(self):
        self.table("C4", complete=False)
        self.assertEqual(S.pp_cases(self.pp)["C4"], "partial")
        self.table("C5", dry=True)                     # a dry table never counts as the main one
        self.assertEqual(S.pp_cases(self.pp)["C5"], "missing")

    def test_all_tables_but_no_check_runs(self):
        for c in S.CASES_ORDER:
            self.table(c)
        rc, out = run(["pp-decide", "--m-out", self.m, "--pp-out", self.pp])
        self.assertEqual(rc, 10)
        self.assertIn("to time: none (check only)", out)

    def test_done_skips(self):
        self.finish_pp()
        rc, out = run(["pp-decide", "--m-out", self.m, "--pp-out", self.pp])
        self.assertEqual(rc, 0)
        self.assertIn("SKIP (done", out)

    def test_check_not_ok_not_done(self):
        self.finish_pp(ok=False)
        self.assertFalse(S.pp_done(self.pp)[0])

    def test_mark_done_then_skip(self):
        self.finish_pp()
        self.assertEqual(run(["pp-mark", "--m-out", self.m, "--pp-out", self.pp, "--rc", "0"])[0], 0)
        self.assertEqual(S.pp_marker(self.m)["status"], "done")
        self.assertEqual(run(["pp-decide", "--m-out", self.m, "--pp-out", self.pp])[0], 0)

    def test_failed_is_final(self):
        self.table("C4")
        run(["pp-mark", "--m-out", self.m, "--pp-out", self.pp, "--rc", "4"])
        self.assertEqual(S.pp_marker(self.m)["status"], "failed")
        rc, out = run(["pp-decide", "--m-out", self.m, "--pp-out", self.pp])
        self.assertEqual(rc, 0)
        self.assertIn("FAILED, final: rc 4", out)

    def test_rc0_without_outputs_is_failed(self):
        run(["pp-mark", "--m-out", self.m, "--pp-out", self.pp, "--rc", "0"])
        self.assertEqual(S.pp_marker(self.m)["status"], "failed")


class TgvAndPlan(Base):
    def test_tc_status(self):
        wj(os.path.join(self.tc, "done", "phase_stage.json"), dict(ok=True))
        wj(os.path.join(self.tc, "done", "phase_smoke.json"), dict(ok=False))
        wj(os.path.join(self.tc, "done", "phase_runs.json"), dict(ok=True))
        L = S.tc_status(self.tc)
        self.assertIn("ok (skipped", L[0])
        self.assertIn("recorded not ok", L[1])
        self.assertIn("re-entered", L[2])
        self.assertIn("to run", L[3])
        self.assertTrue(L[-1].startswith("TC DECISION: RUN"))

    def test_plan_order(self):
        self.table("C4")
        rc, out = run(["plan", "--m-out", self.m, "--pp-out", self.pp, "--tc-out", self.tc])
        self.assertEqual(rc, 0)
        i0, i1, i2 = out.index("[0] stamp"), out.index("[1] PP DECISION: RUN"), out.index("[2] tc phase stage")
        self.assertTrue(i0 < i1 < i2)
        self.assertFalse(os.path.exists(self.m))          # plan writes nothing


class Stamp(Base):
    def roots(self):
        R = {}
        for k in ("m", "pp", "tc"):
            r = os.path.join(self.d, "tree_" + k)
            f = os.path.join(r, S.SUB, S.FOLDERS[k])
            os.makedirs(f)
            with open(os.path.join(f, "a.py"), "w") as fh:
                fh.write(k)
            R[k] = r
        return R

    def argv(self, R, tree_pp="b" * 40):
        return ["stamp", "--m-out", self.m, "--root-m", R["m"], "--root-pp", R["pp"], "--root-tc", R["tc"],
                "--tree-m", "a" * 40, "--tree-pp", tree_pp, "--tree-tc", "c" * 40]

    def test_write_verify_tamper(self):
        R = self.roots()
        self.assertEqual(run(self.argv(R))[0], 0)
        P = json.load(open(os.path.join(self.m, "PROVENANCE.json")))
        self.assertEqual(P["n_files"], 3)
        self.assertEqual(P["trees"]["pp"], "b" * 40)
        rc, out = run(self.argv(R))
        self.assertEqual(rc, 0)
        self.assertIn("verified: 3 files", out)
        self.assertEqual(run(self.argv(R, tree_pp="d" * 40))[0], 2)
        with open(os.path.join(R["tc"], S.SUB, S.FOLDERS["tc"], "a.py"), "w") as fh:
            fh.write("changed")
        rc, out = run(self.argv(R))
        self.assertEqual(rc, 2)
        self.assertIn("sha differs", out)


if __name__ == "__main__":
    unittest.main(verbosity=1)
