"""test_saved_chain_e2e.py -- END TO END on the laptop (numpy, no jax): the saved-steps chain of the diagnostic job,
   recorder (arm A, saved whole steps)  ->  reference task part (2)+(3)  ->  postrun_diag (Hermite join + nu assert).
    python -B test_saved_chain_e2e.py        (exit 0 = all passed; 2 = not run: needs the MERGED job tree)
Needs the three roles' files side by side (the job tree: recorder nof_core.StepSaver + test_nof_diag, ref_pieces.py,
postrun_diag.py).  Nothing is mocked on the recorder side: the saved steps are produced by the recorder's OWN toy path
(test_nof_diag.march: the real rhem3 g10p + march3 on test_bn's ToyProb, PassRecorder + StepSaver installed exactly as
nof.py does), and the run folder is written with the recorder's own writers (K.write_csv / K.step_table, nof.py's column
lists), in nof.py's layout <case>/N<NNNN>/<arm>/{passes,solves,steps}.csv + saved_states/.  The only relabel: march()'s
meta arm 'x' / case 'TOY' -> 'A' / 'KHr_64' on the recorder's rows (the reference task's law table and postrun's flows
are per real case); the saver folder is named by nof.py's arm_dir, so the index carries no case.
Reference task: ref_pieces.saved_items / saved_worker / saved_piece_row / run_loop / cmd_report, with a numpy context
in place of the jax Ctx (the problem's own norm, f, jvp, Lmake; RK3 = integrators.baseline.rk3; E^-1 by rhem3's partial
fractions on the toy L.solve).
Checks:
 (1) the toy run has fallback steps with rejected AND accepted pieces among the saved steps; index.csv header = the
     reader's verified column list
 (2) every saved piece of the recorder (rec.solves, kind piece, saved) is an item of the reference task, keyed by the
     recorder's solve id; per-column typed agreement index <-> recorder rows (explicit column list, dtype branch)
 (3) saved_A_pieces.csv: explicit, verified column list; numeric columns finite where required, text columns non-empty
     (dtype branch); one row per saved piece; solve / step = the recorder's
 (4) postrun: rc 0, the nu assert ran on EVERY saved piece with nu from the floor threshold (independent of the
     state recompute), max rel diff <= 1e-12; every joined estimate = the table's absolute value / the log's nu
     (recomputed here from passes.csv floor_thr / floor, csv module); arm A's saved rows reach no other arm
 (5) a corrupted log nu (floor_thr scaled 1 + 1e-9 on one saved piece) makes postrun raise NuMismatch, whose
     message names the run folder, the step, the solve id and both nu values"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import csv
import json
import math
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
if HERE not in sys.path:
    sys.path.insert(0, HERE)
try:
    import test_nof_diag as TD  # noqa: E402  (the recorder's toy harness; its own path setup)
    import nof_core as K  # noqa: E402
    import ref_pieces as R  # noqa: E402
    import postrun_diag as PD  # noqa: E402
    if not (hasattr(K, "StepSaver") and hasattr(R, "saved_piece_row") and hasattr(PD, "NuMismatch")):
        raise ImportError("a role's file is an older version")
except ImportError as ex:
    print("NOT RUN: needs the merged job tree (recorder + reference task + postrun side by side): %s" % ex)
    sys.exit(2)
import numpy as np  # noqa: E402
from integrators.baseline import rk3 as RK  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402

CASE, NFOLD, ARM = "KHr_64", "N0016", "A"
DT, NSTEPS = 2.5, 16                      # fallbacks with rejected pieces and depth 2 (probed on this toy)
H_RK3 = DT / 25.0                         # the toy's 'h_RK3': dt = 25 h_RK3 as KH N80
NU_RTOL = 1e-12
OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


class ToyCtx:
    """ref_pieces.Ctx's surface on the numpy toy: the problem's OWN norm / f / jvp / Lmake (not re-implemented)"""

    def __init__(self, prob):
        self.np = self.jnp = np
        self.prob = prob
        self.h_rk3, self.t0 = H_RK3, 0.0
        self.step = RK.make_rk3(lambda u: prob.f(u, 0.0))

    def norm(self, a):
        return float(self.prob.norm(a))

    def finite(self, a):
        return bool(np.all(np.isfinite(a)))

    def ref(self, u0, h, frac=4):
        return R.rk3_reference(self.step, u0, h, self.h_rk3, frac)

    def einv_at(self, uL, h):
        L = self.prob.Lmake(uL)

        def einv(v):
            w1, _ = L.solve(R3.G1, v, h)
            w2, _ = L.solve(R3.G2, v, h)
            return R3.C1 * w1 + 2.0 * np.real(R3.C2 * w2)
        return L, einv


def typed(col, v, ints, floats):
    """a csv cell by its column's declared dtype (text columns stay text)"""
    s = "" if v is None else str(v).strip()
    if s in ("", "None"):
        return None
    if col in ints:
        return int(float(s)) if s not in ("True", "False") else int(s == "True")
    if col in floats:
        return float(s)
    return s


def rows_of(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        return list(rd.fieldnames or []), list(rd)


def write_run(root, sch, rec):
    """the recorder's run folder exactly as nof.py writes it (its writers and column lists)"""
    d = os.path.join(root, CASE, NFOLD, ARM)
    for r in rec.passes + rec.solves:
        r.update(arm=ARM, case=CASE, N=NSTEPS)
    meta = dict(arm=ARM, case=CASE, N=NSTEPS)
    K.write_csv(os.path.join(d, "passes.csv"), rec.passes, K.PASS_COLS)
    K.write_csv(os.path.join(d, "solves.csv"), [dict(s, h_over_dt=s["h"] / DT) for s in rec.solves], K.SOLVE_COLS)
    K.write_csv(os.path.join(d, "steps.csv"), K.step_table(rec, meta, {}, None, None), K.STEP_COLS)
    K.wjson(os.path.join(d, "row.json"), dict(case=CASE, N=NSTEPS, h_rk3=H_RK3,
                                              floor_knobs=dict(getattr(sch, "floor_knobs", {}) or {})))
    return d


def main():
    tmp = tempfile.mkdtemp(prefix="chain_e2e_")
    try:
        root = os.path.join(tmp, "run")
        sdir = os.path.join(root, CASE, NFOLD, ARM, "saved_states")
        sch, r, tr, _c, rec = TD.march(K.diag_arm_opts(ARM), DT, nsteps=NSTEPS, instrument=True, saver_dir=sdir,
                                       save_steps=range(0, NSTEPS, 2))     # every other step: unsaved pieces exist
        adir = write_run(root, sch, rec)
        # ---- (1)
        saved_steps = {s["step"] for s in rec.steps if s.get("saved")}
        pcs = [s for s in rec.solves if s["kind"] == "piece" and s["step"] in saved_steps]
        check("(1) recorder toy: %d saved steps, %d saved pieces (%d accepted, %d rejected)" % (
            len(saved_steps), len(pcs), sum(1 for s in pcs if s["accepted_by_step"]),
            sum(1 for s in pcs if not s["ok"])),
            saved_steps and any(s["accepted_by_step"] for s in pcs) and any(s["ok"] is False for s in pcs))
        hdr, idx = rows_of(os.path.join(sdir, "index.csv"))
        check("(1) index.csv header == the reader's verified column list", tuple(hdr) == R.SAVED_INDEX_COLS)
        # ---- (2)
        items = R.saved_items(root, CASE, ARM)
        check("(2) reference task items == the recorder's saved pieces, by solve id (%d)" % len(items),
              [(it["step"], it["solve"]) for it in items] == sorted((s["step"], s["solve"]) for s in pcs))
        icols_int = ("step", "solve", "depth", "parent", "ok", "accepted", "npass")
        icols_float = ("h", "t0")
        icols_text = ("kind", "reason")
        icols = icols_int + icols_float + icols_text
        check("(2) explicit index column list present in the header", all(c in hdr for c in icols))
        recmap = {"accepted": "accepted_by_step"}
        bad = []
        for row in idx:
            if typed("solve", row["solve"], icols_int, ()) is None:
                continue
            s = rec.solves[int(row["solve"])]
            for c in icols:
                got = typed(c, row[c], icols_int, icols_float)
                want = s.get(recmap.get(c, c))
                if isinstance(want, bool):
                    want = int(want)
                if c in icols_float:
                    same = (got is None and want is None) or (got is not None and want is not None and got == float(want))
                elif c in icols_int:
                    same = got == (None if want is None else int(want))
                else:
                    same = got == (None if want is None else str(want))
                if not same:
                    bad.append((row["name"], c, got, want))
        check("(2) index.csv == the recorder's solve rows on every typed column (%d mismatches %s)" % (len(bad), bad[:3]),
              not bad)
        # ---- reference task parts (2)+(3) on the saved steps, then its report
        out = os.path.join(tmp, "refout")
        prob = TD.TB.ToyProb()
        rc, cnt = R.run_loop(items, out, "saved_" + ARM, CASE, R.saved_worker(ToyCtx(prob), ARM, CASE),
                             log=lambda m: None)
        check("(2) reference task part (2)+(3): rc %d %s" % (rc, cnt), rc == 0 and cnt["done"] == len(items))
        R.cmd_report(argparse.Namespace(out=out))
        tab = R.refdir(out, "report", "saved_%s_pieces.csv" % ARM)
        thdr, trows = rows_of(tab)
        # ---- (3)
        num_req = ("step", "solve", "depth", "h", "t0", "nu_state", "e_prod", "size", "n_sub")
        num_opt = ("e_herm_E", "e_herm_noE", "herm_r", "parent")
        txt_req = ("key", "arm", "case", "N", "kind", "nu_state_src", "herm_label", "herm_prev", "u1_key")
        ok_cols = all(c in thdr for c in num_req + num_opt + txt_req)
        check("(3) saved_A_pieces.csv carries the explicit column list (verified against its header)", ok_cols)
        probs = []
        for t in trows:
            for c in num_req + num_opt + txt_req:
                v = t.get(c, "")
                if c in num_req:
                    try:
                        x = float(v)
                    except ValueError:
                        probs.append((t["key"], c, v))
                        continue
                    if not math.isfinite(x):
                        probs.append((t["key"], c, v))
                elif c in num_opt:
                    if v.strip() != "":
                        try:
                            if not math.isfinite(float(v)):
                                probs.append((t["key"], c, v))
                        except ValueError:
                            probs.append((t["key"], c, v))
                elif v.strip() == "":
                    probs.append((t["key"], c, "empty text"))
        check("(3) every row: required numbers finite, optional numbers finite when present, text non-empty (%d problems "
              "%s)" % (len(probs), probs[:3]), not probs and len(trows) == len(items))
        check("(3) rows keyed by the recorder: (step, solve) == the items, arm A, case %s, kind piece" % CASE,
              sorted((int(t["step"]), int(t["solve"])) for t in trows) == [(it["step"], it["solve"]) for it in items]
              and {t["arm"] for t in trows} == {ARM} and {t["case"] for t in trows} == {CASE} and
              {t["kind"] for t in trows} == {"piece"})
        nh = sum(1 for t in trows if t["e_herm_E"].strip() != "")
        check("(3) Hermite estimate on %d of %d saved pieces (others: no accepted level ends at t0)" % (nh, len(trows)),
              nh > 0)
        # ---- (4) postrun on the run + the table
        pout = os.path.join(tmp, "post")
        rc = PD.main(["--run", root, "--out", pout, "--hermite", tab])
        check("(4) postrun rc %r" % rc, rc == 0)
        run = rows_of(os.path.join(pout, "%s_N%d" % (CASE, NSTEPS), "runs.csv"))[1][0]
        check("(4) nu assert ran on every saved piece (%s of %d), all from the floor threshold (%s), max rel diff %s" % (
            run["nu_checked"], len(trows), run["nu_checked_from_floor_thr"], run["nu_max_rel_diff"]),
            int(run["nu_checked"]) == len(trows) and int(run["nu_checked_from_floor_thr"]) == len(trows) and
            float(run["nu_max_rel_diff"]) <= NU_RTOL)
        # the log's nu, read here independently (csv module): floor_thr / floor of each solve's passes
        _, P = rows_of(os.path.join(adir, "passes.csv"))
        nu_log = {}
        for p in P:
            nu_log.setdefault((int(p["step"]), int(p["solve"])), float(p["floor_thr"]) / float(p["floor"]))
        nu_rec = {(s["step"], s["solve"]): s["nu"] for s in rec.solves}
        check("(4) the log's floor_thr / floor == the scheme's own hook nu on every saved piece (rel <= 1e-12)",
              all(abs(nu_log[k] - nu_rec[k]) <= NU_RTOL * nu_rec[k] for k in ((int(t["step"]), int(t["solve"]))
                                                                             for t in trows)))
        runobj = PD.Run(adir, {})
        PD.attach_estimates(runobj, PD.Richardson(None), PD.HermLookup(PD.load_hermite(tab)), PD.RHO_MEASURED)
        sol = {(s["step"], s["solve"]): s for s in runobj.solves}
        jbad = []
        for t in trows:
            k = (int(t["step"]), int(t["solve"]))
            for est, col in (("hermite", "e_herm_E"), ("hermite_noEinv", "e_herm_noE"), ("ref_measured", "e_prod")):
                if t[col].strip() == "":
                    if ("e_" + est) in sol[k]:
                        jbad.append((k, est, "joined without a value"))
                    continue
                want = float(t[col]) / nu_log[k]
                got = sol[k].get("e_" + est, math.nan)
                if not (abs(got - want) <= 1e-14 * abs(want)):
                    jbad.append((k, est, got, want))
        check("(4) every joined estimate = the table's absolute value / the LOG's nu (%d mismatches %s)" % (
            len(jbad), jbad[:3]), not jbad)
        others = [s for s in runobj.solves if s["kind"] == "piece" and (s["step"], s["solve"]) not in
                  {(int(t["step"]), int(t["solve"])) for t in trows}]
        check("(4) pieces outside the saved steps get no Hermite value (%d)" % len(others),
              others and all(("e_" + e) not in s for s in others for e in ("hermite", "hermite_noEinv", "ref_measured")))
        # ---- (5) a corrupted log nu on one saved piece -> NuMismatch
        tgt = (int(trows[0]["step"]), int(trows[0]["solve"]))
        for p in P:
            if (int(p["step"]), int(p["solve"])) == tgt:
                p["floor_thr"] = repr(float(p["floor_thr"]) * (1 + 1e-9))
        pt = next(p for p in P if (int(p["step"]), int(p["solve"])) == tgt)
        nu_bad = float(pt["floor_thr"]) / float(pt["floor"])     # the corrupted log nu, as postrun forms it
        bad_root = os.path.join(tmp, "run_bad")
        shutil.copytree(root, bad_root)
        with open(os.path.join(bad_root, CASE, NFOLD, ARM, "passes.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(P[0].keys()))
            w.writeheader()
            w.writerows(P)
        try:
            PD.main(["--run", bad_root, "--out", os.path.join(tmp, "post_bad"), "--hermite", tab])
            raised = False
        except PD.NuMismatch as ex:
            m = str(ex)
            print("    NuMismatch: " + m)
            nu_t = next(float(t["nu_state"]) for t in trows if (int(t["step"]), int(t["solve"])) == tgt)
            raised = ("step %d solve id %d" % tgt in m and os.path.join(CASE, NFOLD, ARM) in m and
                      repr(nu_t) in m and repr(nu_bad) in m)
        check("(5) a log nu off by 1e-9 on saved piece %s -> NuMismatch naming the run, solve id and both nu" % (tgt,),
              raised)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    nf = sum(1 for _n, c in OK if not c)
    print("%d / %d OK" % (len(OK) - nf, len(OK)))
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
