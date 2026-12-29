"""s8_combo_s4post.py -- the Stage 4 (d = 3) report of the combo job, built WITHOUT the D levels dropped by the order of
29 Dec ("just drop the D = 0.01 all together"; env S8_COMBO_DROP_D, default "0.01").  The Stage 4 production OUTs
(run_1_short_L0/run_L0 of job 35142482, run_1_short_L0mu/run_L0mu of job 35142483) are READ ONLY: their own report/ is
never rewritten.  Per part: s8_st3_post's part() logic with Stage 4's ladder-stop rows (= s8_stage4.post), on the plan's
rows and cases minus the dropped D, written to DEST/<part folder>/report/; then s8_st3_post.combine over both parts ->
DEST/combined/ (runs.csv, limits.csv, limits_grid.csv, slopes.csv, matched.csv, checks.json, answers.json,
ANSWERS_3D.md).  ADDITIVE: no Stage 3 / Stage 4 code changed.
    python -B s8_combo_s4post.py --dest DEST --out=OUT_L0 --out=OUT_L0mu"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
K8 = os.path.join(os.path.dirname(HERE), "section8_20261228")
if K8 not in sys.path:
    sys.path.insert(0, K8)
DROP_D = [float(x) for x in os.environ.get("S8_COMBO_DROP_D", "0.01").replace(";", " ").split() if x]


def dropped(D):
    return any(abs(float(D) - x) < 1e-12 for x in DROP_D)


def part(out, dest, S4, P):
    plan = P.rjson(os.path.join(out, "plan.json"))
    cases = [D for D in plan["cases"] if not dropped(D)]
    plan = dict(plan, cases=cases, rows=[r for r in plan["rows"] if not dropped(r["D"])])
    sk = S4._ladder_skipped(out)
    pr = {float(D): P.rjson(os.path.join(out, "price", "D%g.json" % float(D))) for D in cases}
    refs = {float(D): P._ref(out, float(D)) for D in cases}
    rows = []
    for b in plan["rows"]:
        if b["id"] in sk and not S4.S3.finished(out, b["id"]):
            rows.append(dict(b, plan_status="not_run_ladder_stop", status="not_run_ladder_stop"))
        else:
            rows.append(P.row_of(out, plan, pr, refs, b))
    rep = os.path.join(dest, os.path.basename(os.path.normpath(out)), "report")
    P.write_tables(rep, rows)
    chk = P.checks(rows, plan, refs)
    chk["dropped_D"] = DROP_D
    chk["source_out"] = out
    P.wjson(os.path.join(rep, "checks.json"), chk)
    P.wjson(os.path.join(rep, "answers_part.json"), P.answers(rows))
    print("[s8_combo_s4post] part %s: %d rows (D %s), checks %s" % (plan["part"], len(rows), cases,
                                                                   "OK" if chk["ok"] else chk["fails"]), flush=True)
    return os.path.dirname(rep), (0 if chk["ok"] else 5)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", action="append", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args(argv)
    for o in a.out:
        if os.path.abspath(a.dest).startswith(os.path.abspath(o)):
            raise SystemExit("s8_combo_s4post: DEST inside a production OUT (%s): refused" % o)
    import s8_stage4 as S4                                       # switches s8_stage3 to d = 3 (its import side effect)
    import s8_st3_post as P
    dirs, rc = [], 0
    for o in a.out:
        d, r = part(o, a.dest, S4, P)
        dirs.append(d)
        rc = max(rc, r)
    if len(dirs) == 2:
        comb = os.path.join(a.dest, "combined")
        rc = max(rc, P.combine(dirs, comb))
        md = os.path.join(comb, "ANSWERS_2D.md")
        if os.path.isfile(md):                                   # combine's file name and heading are Stage 3's
            with open(md, encoding="utf-8") as fh:
                txt = fh.read().replace("d = 2 (Stage 3)", "d = 3 (Stage 4, D = %s dropped)" % DROP_D)
            with open(os.path.join(comb, "ANSWERS_3D.md"), "w", encoding="utf-8") as fh:
                fh.write(txt)
        with open(os.path.join(a.dest, "provenance.json"), "w") as fh:
            json.dump(dict(outs=a.out, dropped_D=DROP_D, rc=rc), fh, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
