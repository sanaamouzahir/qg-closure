"""n2rt_halves.py -- the 3-D NN2 retrain's costing under the HALVES strategy (Sanaa 2 Nov: on a rejected step dt/2 +
dt/2, a rejected piece halved again, NN2 in every piece, no ramp).  Decisions: ../LOG.md (2 Nov).

Thin driver, nothing numerical here (L004 / L009 / L011): the arms are measured by the ARK3 comparator's part C path
(a3c.halves: the recorded march of job 27483236's arm picard_loop1 with 66884ca4 in the loop, every formula step replayed
as paid from the SAME state by c3d.completed_step, per-piece records by rhem3 piece_log, the error at every piece end and
step end against c3d.reference) with the retrain's arm table; the tables, csv and metrics are part C's
(a3c_report._halves_cell + a3c_metrics, one module).  The reference arms are NOT re-run: part C's items (job 27632634,
read only) of plain_ramp, plain_halves, nn2_ramp and nn2_halves_subnet (66884ca4) for the same cells and steps.

Arms (one change each against nn2_halves_subnet = halves + 66884ca4 in the attempt and in every piece):
  rtA_halves_subnet   the same with the arm-A net (new data, same inputs / loss / size)
  rtB_halves_subnet   the same with the arm-B net (+ 12 inputs), only if the gate after A passed (trained)
  rtP_halves_subnet   the same with the arm-P net (A + the halves piece records; prepared, OFF by default)
  anderson_halves     the non-ML twin: no net; classical Anderson (depth 3, mixing 1) in the attempt AND in every piece
                      (rhem3 pass_accel + substep_accel 'anderson'), halves

Accept rule (pre-registered, unchanged except the comparators, 2 Nov): an arm is ACCEPTED iff in >= 4 of the 8 high-q
cells its paid cost (sum over the cell's steps, f-equivalents) is below plain_halves' AND below nn2_halves_subnet's
(66884ca4), with its error (sum of the step-end e_ref, scheme norm) <= 1.5 x each of theirs, on the same steps, every
step completed.

    <jax python> -B n2rt_halves.py measure --out OUT --old OLDH --cell CELL --net WARM --expect-sha SHA --models M
                                           [--arms a,b]
    python -B n2rt_halves.py arms --models M                                   (no jax: the arms that can be costed)
    python -B n2rt_halves.py report --out OUT --partc PARTC --old OLDH         (no jax)
OLDH = job 27483236's output (run_highq), PARTC = job 27632634's output (run_ark3cmp): READ only."""
import argparse
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
A3C_CODE = os.path.join(S5, "ark3_comparator", "code")
for _d in (SI, os.path.join(S5, "code"), os.path.join(S5, "nn12_job", "code"), os.path.join(S5, "cost_like_1d", "code"),
           os.path.join(S5, "fullT_group_meeting_plots_3d", "code"), os.path.join(S5, "fallback_study", "code"),
           os.path.join(S5, "conduction_sweep", "code"), A3C_CODE, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)



def _a3c():
    """the ARK3 comparator driver (imports c3d: the XLA deterministic flag, S5_SOLVE_TOL, x64), imported only by the
    commands that need it (`arms` stays jax-free for the login-node dry run)"""
    import a3c
    return a3c


class Refused(Exception):
    pass

MODEL_OF = {"rtA_halves_subnet": "A", "rtB_halves_subnet": "B", "rtP_halves_subnet": "P", "rtBP_halves_subnet": "BP"}
AA = dict(pass_accel="anderson", substep_accel="anderson", aa_depth=3, aa_mix=1.0)
ARMS = {"rtA_halves_subnet": dict(net=True, substep_net="on", schedule="halves"),
        "rtB_halves_subnet": dict(net=True, substep_net="on", schedule="halves"),
        "rtP_halves_subnet": dict(net=True, substep_net="on", schedule="halves"),
        "rtBP_halves_subnet": dict(net=True, substep_net="on", schedule="halves"),     # n2p (2 Nov): B inputs + pieces
        "anderson_halves": dict(net=False, substep_net="off", schedule="halves", scheme_opts=AA)}
WORDS = {"rtA_halves_subnet": "retrained NN2 arm A (new data) in the attempt and in every piece, halves",
         "rtB_halves_subnet": "retrained NN2 arm B (new data + new inputs) in the attempt and in every piece, halves",
         "rtP_halves_subnet": "retrained NN2 arm P (arm A + halves piece records) in the attempt and every piece, halves",
         "rtBP_halves_subnet": "retrained NN2 arm BP (arm B inputs + halves piece and coverage records) in the attempt and "
                               "every piece, halves",
         "anderson_halves": "no net: classical Anderson (depth 3, mixing 1) in the attempt and in every piece, halves"}
REF_ARMS = ("plain_ramp", "plain_halves", "nn2_ramp", "nn2_halves_subnet")      # part C, reused (never re-run)
ORDER = REF_ARMS + tuple(ARMS)
ACCEPT_VS = ("plain_halves", "nn2_halves_subnet")
ACCEPT = dict(cells=4, error_ratio=1.5)


def say(msg):
    import time
    print("[n2rt_halves %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def _prov(stage):
    """n2p (2 Nov): the runtime module record of this process when the job asks for it (N2P_PROV_OUT); off = nothing"""
    if os.environ.get("N2P_PROV_OUT"):
        from ml3d.g7 import n2p as NP
        NP.provenance("n2rt_halves_" + stage)


def costable(models):
    """[(arm, model dir or None)] in the measuring order: the trained retrain nets (manifest complete), then Anderson"""
    from ml3d.g7 import n2rt as NM
    out = []
    for arm in ("rtA_halves_subnet", "anderson_halves", "rtB_halves_subnet", "rtP_halves_subnet", "rtBP_halves_subnet"):
        if arm == "anderson_halves":
            out.append((arm, None))
            continue
        d = os.path.join(models, NM.ARM_NAME[MODEL_OF[arm]])
        mp = os.path.join(d, "manifest.json")
        if os.path.isfile(mp) and json.load(open(mp)).get("complete") is True:
            out.append((arm, d))
    return out


def measure(a):
    A = _a3c()
    import c3d as C
    from ml3d.g7 import n2rt as NM
    todo = costable(a.models)
    want = [x.strip() for x in a.arms.split(",")] if a.arms else [x for x, _ in todo]
    bad = [x for x in want if x not in ARMS]
    if bad:
        raise Refused("unknown arm(s) %s (offered %s)" % (bad, ", ".join(ARMS)))
    have = dict(todo)
    missing = [x for x in want if x not in have]
    for x in missing:
        say("%s: arm %s not trained (not in ARMS or stopped by the gate): skipped" % (a.cell, x))
    want = [x for x in want if x in have]
    nets = {}
    for arm in want:
        d = have[arm]
        if d is None:
            continue
        m = json.load(open(os.path.join(d, "manifest.json")))
        sha = NM.sha256_file(os.path.join(d, "weights.pkl"))
        if m.get("weights_sha256") != sha:                 # the sha the TRAIN stage wrote, checked against the bytes
            raise Refused("%s: manifest weights_sha256 %s, the bytes are %s" % (d, m.get("weights_sha256"), sha))
        nets[arm] = C.load_net(d, sha)
    if not want:
        say("%s: no arm to cost" % a.cell)
        return 0
    a.arms = ",".join(want)
    say("%s: arms %s (march net %s)" % (a.cell, a.arms, a.expect_sha[:8]))
    return A.halves(a, table=ARMS, words=WORDS, arm_nets=nets)


def spec_for(out, partc, arms=None, reuse=None):
    """the a3c_report._halves_cell spec: the retrain's arms from OUT, the reused reference arms from PARTC; reuse (n2p, 2
    Nov; None = as before) = {arm: another job's halves OUT} for arms measured there (read only)"""
    A = _a3c()
    camp = os.path.join("json", A.CAMPAIGN, "halves")
    dirs = {x: os.path.join(partc, camp, x) for x in REF_ARMS}
    dirs.update({x: os.path.join(out, camp, x) for x in (arms or ARMS)})
    dirs.update({x: os.path.join(r_, camp, x) for x, r_ in (reuse or {}).items()})
    words = dict({x: A.C_WORDS[x] for x in REF_ARMS}, **WORDS)
    words["nn2_halves_subnet"] = "(4) Picard + NN2 66884ca4, halves fallback, NN2 in both halves (Sanaa's main arm; reused)"
    return dict(dirs=dirs, words=words, order=list(ORDER), s_arms=(), perstep_out=partc)


def _fin(x):
    import math
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def accept_table(steps_rows, cells, planned=None):
    """the pre-registered accept rule on the per-step rows of the report (one row per (cell, arm, step))"""
    by = {}
    for r in steps_rows:
        by.setdefault((r["cell"], r["arm"]), {})[int(r["step"])] = r
    table, verdict = [], {}
    for arm in ARMS:
        wins = []
        for cell in cells:
            mine = by.get((cell, arm))
            if not mine:
                continue
            row = dict(cell=cell, arm=arm, steps=len(mine))
            ok = True
            f_a = sum(float(x["f"]) if _fin(x.get("f")) else float("nan") for x in mine.values())
            e_a = sum(float(x["e_ref"]) if _fin(x.get("e_ref")) else float("nan") for x in mine.values())
            never = sum(1 for x in mine.values() if x.get("kind") == "never_completed")
            row.update(cost_f=f_a, e_ref_sum=e_a, never_completed=never)
            n_plan = (planned or {}).get(cell)
            row["planned_steps"] = n_plan
            # review 2 Nov: every planned step measured (a step missing in the arm AND both references is a loss)
            ok = ok and never == 0 and _fin(f_a) and _fin(e_a) and (n_plan is None or len(mine) == int(n_plan))
            for ref in ACCEPT_VS:
                theirs = by.get((cell, ref)) or {}
                same = set(theirs) == set(mine)
                f_r = sum(float(x["f"]) if _fin(x.get("f")) else float("nan") for x in theirs.values()) \
                    if theirs else float("nan")
                e_r = sum(float(x["e_ref"]) if _fin(x.get("e_ref")) else float("nan") for x in theirs.values()) \
                    if theirs else float("nan")
                fr = f_a / f_r if (_fin(f_r) and f_r > 0) else float("nan")
                er = e_a / e_r if (_fin(e_r) and e_r > 0) else float("nan")
                row.update({"%s_f" % ref: f_r, "%s_e_ref_sum" % ref: e_r, "ratio_f_vs_%s" % ref: fr,
                            "error_ratio_vs_%s" % ref: er, "same_steps_as_%s" % ref: same})
                # a NaN, a missing reference or another step set is a loss, never a pass (L016 / L026)
                ok = ok and same and _fin(fr) and fr < 1.0 and _fin(er) and er <= ACCEPT["error_ratio"]
            row["won"] = bool(ok)
            wins.append(bool(ok))
            table.append(row)
        verdict[arm] = dict(cells_won=int(sum(wins)), cells_measured=len(wins), cells=len(cells),
                            accept=bool(sum(wins) >= ACCEPT["cells"]))
    return table, verdict


def report(out, partc, old, prices_for=None, cells=None, reuse=None):
    A = _a3c()
    import a3c_metrics as MT
    import a3c_report as RP
    import c3d_report as CR
    from integrators.scheme import rhem3 as R3
    cells = list(cells or A.B_CELLS)
    spec = spec_for(out, partc, reuse=reuse)
    md = os.path.join(out, "md", "n2rt_halves")
    cd = os.path.join(out, "csv", "n2rt_halves")
    os.makedirs(md, exist_ok=True)
    os.makedirs(cd, exist_ok=True)
    L = ["# NN2 retrain under the halves strategy: per cell, every arm", "",
         "Every step replayed as paid from the SAME state as job 27483236's recorded run (66884ca4 in that march). "
         "Retrained arms measured by this job; plain_ramp, plain_halves, nn2_ramp and nn2_halves_subnet (66884ca4) are "
         "part C's items of job 27632634, reused for the same steps (not re-run). Arms: %s." % "; ".join(
             "%s = %s" % (k, spec["words"][k]) for k in ORDER), "",
         "Columns as part C (a3c_report): f-eq with job 27483236's price tables (feature builds excluded, the net forward "
         "counted), wall (feature builds excluded), e_ref vs RK3 from u_n at h_RK3/4. The 'arm (4)' columns are vs "
         "nn2_halves_subnet. For the Anderson arm the 'net calls' of the pieces are its accelerated passes.", ""]
    srows, prows = [], []
    for cell in cells:
        try:
            Lc, cs, cp, _pp, _acc = RP._halves_cell(out, old, cell, prices_for, MT, CR, R3, spec=spec)
        except Exception as ex:                          # noqa: BLE001  one cell's failure never loses the report
            Lc, cs, cp = ["## %s" % cell, "", "REPORT FAILED for this cell: %s: %s" % (type(ex).__name__, ex), ""], [], []
        L += Lc
        srows += cs
        prows += cp
    planned = {}
    for cell in cells:
        m_ = RP._march_done(out, "halves", cell)
        if m_ is not None:
            planned[cell] = int(m_["n_formula_planned"])
    table, verdict = accept_table(srows, cells, planned)
    L += ["## Acceptance (pre-registered, 2 Nov)", "",
          "ACCEPT iff in >= %d of the %d cells the arm's paid cost (sum over the steps, f-eq) is below plain_halves' AND "
          "below nn2_halves_subnet's (66884ca4), with its error sum <= %g x each, same steps, every step completed." % (
              ACCEPT["cells"], len(cells), ACCEPT["error_ratio"]), "",
          "| cell | arm | steps | f-eq | / plain_halves | error / plain_halves | / nn2_halves_subnet | error / "
          "nn2_halves_subnet | never completed | won |", "|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        L.append("| %s | %s | %d | %s | %s | %s | %s | %s | %d | %s |" % (
            t["cell"], t["arm"], t["steps"], RP.g(t["cost_f"], "%.5g"), RP.g(t["ratio_f_vs_plain_halves"]),
            RP.g(t["error_ratio_vs_plain_halves"]), RP.g(t["ratio_f_vs_nn2_halves_subnet"]),
            RP.g(t["error_ratio_vs_nn2_halves_subnet"]), t["never_completed"], "yes" if t["won"] else "no"))
    L += ["", "Verdict: " + ("; ".join("%s %d of %d cells (%d measured) -> %s" % (
        a, v["cells_won"], v["cells"], v["cells_measured"], "ACCEPT" if v["accept"] else "not accepted")
        for a, v in verdict.items()) or "no arm measured"), ""]
    with open(os.path.join(md, "HALVES_RETRAIN.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    RP._wcsv(os.path.join(cd, "HALVES_RETRAIN_STEPS.csv"), srows)
    RP._wcsv(os.path.join(cd, "HALVES_RETRAIN_PIECES.csv"), prows)
    A.wjson(os.path.join(out, "json", "acceptance_halves.json"),
            dict(rule="cost < plain_halves AND < nn2_halves_subnet (66884ca4) in >= %d of %d cells, error <= %g x each, "
                      "same steps, all completed" % (ACCEPT["cells"], len(cells), ACCEPT["error_ratio"]),
                 table=table, verdict=verdict, reused_from=os.path.abspath(partc),
                 reused_arms={x: os.path.abspath(r_) for x, r_ in (reuse or {}).items()}))
    print(json.dumps(verdict))
    bad = any(r.get("pieces_sum_check") is False for r in srows)
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("arms", "measure", "report"))
    ap.add_argument("--out")
    ap.add_argument("--old", help="job 27483236's output (run_highq), read only")
    ap.add_argument("--partc", help="job 27632634's output (run_ark3cmp), read only")
    ap.add_argument("--cell")
    ap.add_argument("--net", help="the march net (66884ca4: job 27483236's recorded march)")
    ap.add_argument("--expect-sha")
    ap.add_argument("--models")
    ap.add_argument("--arms", default=None)
    ap.add_argument("--reuse", default=None, help="n2p: another job's halves OUT holding --reuse-arms (read only)")
    ap.add_argument("--reuse-arms", default=None)
    a = ap.parse_args(argv)
    reuse = None
    if a.reuse_arms:
        if not a.reuse:
            raise SystemExit("--reuse-arms needs --reuse")
        reuse = {x.strip(): a.reuse for x in a.reuse_arms.split(",") if x.strip()}
        bad = [x for x in reuse if x not in ARMS]
        if bad:
            raise SystemExit("--reuse-arms: unknown arm(s) %s" % bad)
    try:
        if a.cmd == "arms":
            print(" ".join(x for x, _ in costable(a.models)))
            return 0
        if a.cmd == "report":
            if not (a.out and a.partc and a.old):
                raise Refused("report needs --out, --partc and --old")
            rc_ = report(a.out, a.partc, a.old, reuse=reuse)
            _prov("report")
            return rc_
        if not (a.out and a.cell and a.net and a.expect_sha and a.models):
            raise Refused("measure needs --out, --cell, --net, --expect-sha and --models")
        rc_ = measure(a)
        _prov("measure_%s" % str(a.cell).replace(":", "_"))
        return rc_
    except Exception as e:                               # noqa: BLE001  a refusal of either driver -> exit 2
        if type(e).__name__ != "Refused":
            raise
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
