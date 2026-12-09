"""s2_cases_from_v2.py -- the stage-2 case json of the spec-v2 Taylor-Green cases, written from a REAL sp_v2_job RUN (read
only): one entry per case that is ACCEPTED (levels/<case>.json status 'accepted'), HAS a ladder (search/<case>.json
ladder.N) from the CURRENT search rule (rule_version == sp_v2_job.SEARCH_RULE; else "ladder from a superseded search
rule") and PASSES the keep rule of spec v2 4c (search keep.ok); every other case is listed as skipped, with why.  Only
levels/<case>.json, levels/dev/<label>.json, search/<case>.json and v2_registry.json are read -- never search/superseded/
or levels/rulings/.
Pure python.

Entry (s2_job's case json; record_path_version "spec-v1, 8 Dec"):
  case = the case id; run_label = the level's label (sp_v2_cases.label; registered by sp_v2_chain from the RUN's
  v2_registry.json); dim, grid, law (words) + v2_law (t3 | rho | const), coef = the level's coefficient;
  role train (jobs A, B) / select (job C); ladder = search ladder N; ladder_status "proposed, not confirmed by Sanaa";
  chain "v2" (children through sp_v2_chain entry, as sp_v2_job.probe_run: --law orig, the chain wires the case's law
  from the registry by its --case label); solver_law "orig"; v2_registry = <RUN>/v2_registry.json; roots = <RUN>/build/
  {cases, ref_out, ref_work} (sp_v2_job.env_v2); census_from = <RUN>/runs/<case> (the probe's twin runs, bn schema);
  config = $S5_CODE_ROOT/... (sp_tg_cases.config_path: 2-D tg2_config.json, 3-D bn_config_v2.json, the probe's);
  record_cap 325 for a new 3-D TRAIN case, 650 otherwise (spec v2 5); quota_scale 1.0 (a new case: the full quota);
  keep (the 4c verdict), level_coef, level_D (D at the reference step, D_reached), level_rho (rho(L_cond) at the start
  state, levels/dev/<label>.json), D_at_largest_step, start_sha256, n_ge6 -- carried into every record row.
--gate-out G: also writes the v2-path identity gates' entries (s2_job identity_v2), through the SAME entry builder, chain v2
with this RUN's registry, label_route stage1, record_path_version stage1, each with the stage-1 run it must reproduce:
  2-D  TG2k0p2_64 (TG2 kappa0 T^3 0.2, 64^2), rung --gate-rung (138), roots + sel / census / data of --stage1-root
       (big1/tg2_A_train: sel, census/steps.csv, data_tg2), config tg2_config.json
  3-D  TGVk0p2_64 (TGV kappa0 T^3 0.2, 64^3), rung --gate-rung3 (123), roots = sp_tg_cases.roots(3, 0.2) (cs16 run_1, arm
       A's case roots), sel / census / data of --armA-root (v2_trainer/armA: sel, census_v2_steps.csv, data_r0), config
       bn_config_v2.json
    python -B s2_cases_from_v2.py --run RUN [--run RUN2 ...] --jobs A,C --out cases.json [--gate-out gate.json
                                  --stage1-root /orcd/.../big1/tg2_A_train --gate-rung 138] [--run-as PATH]
--run-as: the RUN's path as the job will see it (when reading a fetched copy); default the RUN itself."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import sp_v2_cases as VC  # noqa: E402

VERSION = "spec-v1, 8 Dec"
UNCONFIRMED = "proposed, not confirmed by Sanaa"
LAW_WORDS = {"t3": "kappa0 T^3", "rho": "kappa0 rho", "const": "constant"}
CONFIG = {2: "$S5_CODE_ROOT/experiments/S5_3d/big1_tgv2d_20261203/tg2_config.json",
          3: "$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/benign_v1/bn_config_v2.json"}
GATE_LABEL, GATE_COEF = "TG2k0p2_64", 0.2


def search_rule():
    """the current search rule (sp_v2_job.SEARCH_RULE); a search file must carry it as rule_version.  Only
    search/<case>.json is ever read: never search/superseded/ nor levels/rulings/"""
    import sp_v2_job as VJ
    return VJ.SEARCH_RULE


def rj(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def entry(case, dim, grid, law, coef, role, ladder, label, run_as, extra):
    e = dict(case=case, run_label=label, dim=int(dim), grid=grid, law=LAW_WORDS[law], v2_law=law, coef=float(coef),
             matched_to=None, role=role, ladder=sorted(int(N) for N in ladder), ladder_status=UNCONFIRMED,
             record_path_version=VERSION, chain="v2", solver_law="orig", v2_registry=os.path.join(run_as, "v2_registry.json"),
             roots=dict(LTJ_CASE_ROOT=os.path.join(run_as, "build", "cases"),
                        G10P_SRC_OUT=os.path.join(run_as, "build", "ref_out"),
                        G10P_SRC_WORK=os.path.join(run_as, "build", "ref_work")),
             census_from=os.path.join(run_as, "runs", case), config=CONFIG[int(dim)], quota_scale=1.0,
             record_cap=(325 if (int(dim) == 3 and role == "train") else 650))
    e.update(extra)
    return e


def cases_of_run(run, jobs, run_as=None):
    """-> (entries, skipped) from one sp_v2_job RUN"""
    run_as = run_as or run
    reg = rj(os.path.join(run, "v2_registry.json")) or {}
    out, skipped = [], []
    for c in VC.cases(jobs):
        lv = rj(os.path.join(run, "levels", c["id"] + ".json"))
        if lv is None:
            continue                                     # not a case of this RUN
        if lv.get("status") != "accepted":
            skipped.append(dict(case=c["id"], why="level %s: %s" % (lv.get("status"), lv.get("why", ""))))
            continue
        sr = rj(os.path.join(run, "search", c["id"] + ".json"))
        lad = ((sr or {}).get("ladder") or {}).get("N") or []
        if not lad:
            skipped.append(dict(case=c["id"], why="no ladder yet (search/%s.json %s)" % (
                c["id"], "absent" if sr is None else "without ladder.N")))
            continue
        if sr.get("rule_version") != search_rule():
            skipped.append(dict(case=c["id"], why="ladder from a superseded search rule (rule_version %r, current %r)" % (
                sr.get("rule_version"), search_rule())))
            continue
        keep = (sr.get("keep") or {})
        if not keep.get("ok"):
            skipped.append(dict(case=c["id"], why="keep rule (spec v2 4c) failed: %s" % sr.get("flag", keep)))
            continue
        lab = lv["label"]
        if lab not in reg:
            skipped.append(dict(case=c["id"], why="label %s not in v2_registry.json" % lab))
            continue
        dev = rj(os.path.join(run, "levels", "dev", lab + ".json")) or {}
        role = "select" if c["job"] == "C" else "train"
        out.append(entry(c["id"], c["dim"], VC.grid_str(c["dim"], c["N_grid"]), c["law"], lv["coefficient"], role, lad,
                         lab, run_as, dict(keep=bool(keep.get("ok")), n_ge6=keep.get("n_ge6"),
                                           level_coef=float(lv["coefficient"]), level_D=lv.get("D_reached"),
                                           level_rho=dev.get("rho"), D_target=lv.get("D_target"),
                                           D_at_largest_step=sr.get("D_at_largest_step"),
                                           D_window=(float(sr["D_at_largest_step"]) * min(lad) / float(c["N_ref"])
                                                     if sr.get("D_at_largest_step") and lad else None),
                                           start_sha256=lv.get("start_state_sha256"), job=c["job"],
                                           ladder_flags=(sr.get("ladder") or {}).get("flags"))))
    return out, skipped


def gate_entry(run_as, stage1_root, rung):
    """the 2-D gate: TG2k0p2_64 vs big1/tg2_A_train"""
    e = entry("GATE_TG2_t3_k0p2_64", 2, VC.grid_str(2, 64), "t3", GATE_COEF, "train", [rung], GATE_LABEL, run_as,
              dict(keep=True, level_coef=GATE_COEF, label_route="stage1", record_path_version="stage1",
                   ladder_status="locked (present case, v1 3a)", gate=True))
    e["roots"] = dict(LTJ_CASE_ROOT=os.path.join(stage1_root, "cases"), G10P_SRC_OUT=os.path.join(stage1_root, "ref_out"),
                      G10P_SRC_WORK=os.path.join(stage1_root, "ref_work"))
    e["census_from"] = None
    e["stage1"] = dict(sel=os.path.join(stage1_root, "sel"), census=os.path.join(stage1_root, "census", "steps.csv"),
                       data=os.path.join(stage1_root, "data_tg2"))
    return e


def gate_entry3(run_as, arma_root, rung):
    """the 3-D gate: TGVk0p2_64 vs arm A (v2_trainer/armA), through sp_v2_chain entry3"""
    import sp_tg_cases as TC
    e = entry("GATE_TGV_t3_k0p2_64", 3, VC.grid_str(3, 64), "t3", GATE_COEF, "train", [rung], "TGVk0p2_64", run_as,
              dict(keep=True, level_coef=GATE_COEF, label_route="stage1", record_path_version="stage1",
                   ladder_status="locked (present case, v1 3a)", gate=True))
    e["roots"] = TC.roots(3, GATE_COEF)
    e["census_from"] = None
    e["stage1"] = dict(sel=os.path.join(arma_root, "sel"), census=os.path.join(arma_root, "census_v2_steps.csv"),
                       data=os.path.join(arma_root, "data_r0"))
    return e


PATH_KEYS = ("census_from", "config", "roots", "probe_run", "registry", "stage1_root", "armA_root")


def assert_posix_paths(doc):
    """every path written for ORCD starts with '/' and has no backslash or drive letter (main session ruling 9 Dec:
    a Windows-generated case json carried Windows drive-letter and backslash paths)"""
    bad = []

    def walk(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str) and (key in PATH_KEYS or key.endswith(("_root", "_path", "_dir", "_from"))):
            if not x.startswith(("/", "$S5_CODE_ROOT/")) or "\\" in x or ":" in x[:3]:
                bad.append("%s=%s" % (key, x))
    walk(doc)
    if bad:
        raise SystemExit("s2_cases_from_v2: non-POSIX paths refused: %s" % bad[:5])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--run-as", action="append", default=None)
    ap.add_argument("--jobs", default="A,B,C")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate-out", default=None)
    ap.add_argument("--stage1-root", default="/orcd/scratch/orcd/010/sanaamz/big1/tg2_A_train")
    ap.add_argument("--gate-rung", type=int, default=138)
    ap.add_argument("--armA-root", default="/orcd/scratch/orcd/010/sanaamz/v2_trainer/armA")
    ap.add_argument("--gate-rung3", type=int, default=123)
    ap.add_argument("--only", nargs="*", default=None, help="write only these case ids (the rest listed as held)")
    a = ap.parse_args(argv)
    jobs = [x.strip() for x in a.jobs.split(",") if x.strip()]
    run_as = a.run_as or a.run
    if len(run_as) != len(a.run):
        raise SystemExit("s2_cases_from_v2: give one --run-as per --run")
    allc, skipped = [], []
    for r, ra in zip(a.run, run_as):
        e, s = cases_of_run(r, jobs, ra)
        allc += e
        skipped += [dict(x, run=ra) for x in s]
    if os.path.exists(a.out):
        raise SystemExit("s2_cases_from_v2: %s exists (never overwritten)" % a.out)
    if a.only:
        keep = set(a.only)
        skipped += [dict(case=e["case"], run="", why="held by --only (main session: D reconciliation)") for e in allc
                    if e["case"] not in keep]
        allc = [e for e in allc if e["case"] in keep]
    doc = dict(_doc="stage-2 cases of the spec-v2 TG cases, from %s (jobs %s); written by s2_cases_from_v2.py" % (
        run_as, jobs), cases=allc, skipped=skipped)
    assert_posix_paths(doc)
    with open(a.out, "w") as fh:
        json.dump(doc, fh, indent=1)
    for e in allc:
        print("CASE %s label %s %s %s c %r role %s ladder %s cap %d D %s keep %s" % (
            e["case"], e["run_label"], e["grid"], e["v2_law"], e["coef"], e["role"], e["ladder"], e["record_cap"],
            e.get("level_D"), e.get("keep")))
    for x in skipped:
        print("SKIP %s (%s): %s" % (x["case"], x["run"], x["why"]))
    if a.gate_out:
        if os.path.exists(a.gate_out):
            raise SystemExit("s2_cases_from_v2: %s exists" % a.gate_out)
        gdoc = dict(cases=[gate_entry(run_as[0], a.stage1_root, a.gate_rung),
                           gate_entry3(run_as[0], a.armA_root, a.gate_rung3)])
        assert_posix_paths(gdoc)
        with open(a.gate_out, "w") as fh:
            json.dump(gdoc, fh, indent=1)
        print("GATE entries -> %s (2-D TG2k0p2_64 N %d vs %s; 3-D TGVk0p2_64 N %d vs %s)" % (
            a.gate_out, a.gate_rung, a.stage1_root, a.gate_rung3, a.armA_root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
