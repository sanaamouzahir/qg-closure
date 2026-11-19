"""hl_driver.py -- the hermLOCKED 3-D run driver (campaigns spec v2 3.3).  New file; no existing file is edited.

    python -B hl_driver.py plan --out-root R [--with-pt5]              the plan table (no jax, no run): plan.csv
    <jax py> -B hl_driver.py identity --run RUN1 --out O              the identity run (spec 5): the sweep's TGV kappa0
                                 0.1 N 73, all flags OFF + records, through the cs16 wiring (cs_solver), into O
    <jax py> -B hl_driver.py run --case TGC_64 --N n --arm locked|control --out-root R [--max-steps k]
                                 [--preset g10p] [--flags JSON]

The run path is the production one, unchanged: wp_solver.main('HERM', 'run', ..., '--arm', 'plain', '--no-save',
'--no-eps') -> nof.run (g10p.wire -> hfa / nnj / march3, start 'ramp1d', fallback 'halves', the reference and the price
table of the env) with three in-memory additions, as cs_solver.py does for the sweep cases:
  1. the case wiring: ltj.JOBS['hl'] = the Part I case (new=True: ljc's setup records under LTJ_CASE_ROOT, ltj job 1's
     path for TGC_64), ltj.wire('hl') BEFORE g10p.wire; nof.WINDOW = the case's own window (setup record); nof's 'run'
     parser accepts the case;
  2. hermlocked.patch_nof_core(K, flags): every HERM scheme nof_core builds becomes hermLOCKED with the arm's flags
     (all on = 'locked', the campaign; all off = 'control', today's g10p);
  3. hermlocked_rec.install on the same scheme (record only), and after the run the Section 9 files (hl_tables) in
     <run folder>/hl_records/.
Refuses: any preset other than g10p; any flag set other than all on (arm locked) or all off (arm control); a run folder
that already holds hl_records (nothing is overwritten).  Writes the plan row of the run (plan_run.csv) BEFORE anything is
imported or run.
Env (job inputs, recorded in provenance): LTJ_CASE_ROOT, G10P_SRC_OUT / G10P_SRC_WORK (the case's reference OUT / WORK),
G10P_PRICE_ROOT (the V2 price table), HL_BRANCH (git branch), SLURMD_NODENAME, SLURM_JOB_ID.
Exit: 0 ok; 2 refused; else wp_solver's code."""
import argparse
import csv
import datetime
import hashlib
import json
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)                                   # experiments/S5_3d
SI = os.path.dirname(os.path.dirname(S5))
for _d in (CODE,):
    if _d not in sys.path:
        sys.path.insert(1, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import section9 as S9  # noqa: E402

PRESET = "g10p"
ARMS = ("locked", "control")
CASE = "TGC_64"
CASE_WORDS = ("conduction-dominated Taylor-Green vortex, lambda(T) = 1.242 T^3, gamma 5/3, R 0.6, mu 1e-6, V0 0.35, 64^3, "
              "t 1.2013446 to 2.0173712")
# spec 7.1: every N of the stored Part I HERM runs of this case, plus this list
SPEC_RUNGS = (73, 92, 116, 130, 147, 184, 220, 260, 368, 520, 736, 1040, 1470)
# the stored HERM runs of TGC_64 (g10 job 28252585 and g10s job 28363683, the same 13 N; inventory addendum item 11)
STORED_TGC_RUNGS = (57, 80, 112, 123, 157, 173, 242, 339, 474, 663, 929, 1300, 1821)
# added by Sanaa (18 Nov evening): two rungs in the gap 260 -> 339 (the sweep's cheapest HERM run sat in it), "about 290
# and 315".  Both ladders this plan merges are geometric in dt (TGC: x1.4; spec list: x sqrt 2), so the gap is split into
# three equal dt ratios: N = round_half_up(260 (339/260)^(i/3)), i = 1, 2 -> 284, 310 (ratio 1.0925 per step)
ADDED_RUNGS = (284, 310)
# the Peclet-sweep rerun of the same case as PT5_64 (g10p, job 28922344): whether these count is Sanaa's ruling
STORED_PT5_RUNGS = (61, 91, 183, 365, 730, 1460)
SCHEME_FILES = ("integrators/scheme/rhem3.py", "integrators/scheme/rhem2.py", "integrators/scheme/hermlocked_rec.py",
                "integrators/scheme/march3.py")


class Refused(Exception):
    pass


LOCK_OVERRIDES = ("pred", "start_tol")    # the lock's option changes vs plain g10p (predictor_rational, start_tol)


def declare_lock_overrides(K, flags):
    """Sanaa's GO (18 Nov evening): nof's scheme check (preset_switches / options_equal_plain_path) skips exactly the
    lock's declared option changes {pred, start_tol} on the LOCKED arm; the control arm's list is untouched"""
    from integrators.scheme import hermlocked as HL
    if dict(flags) != HL.FLAGS_LOCKED:
        return K
    d0 = K.declared_overrides
    if getattr(d0, "_hl_lock", False):
        return K

    def declared_overrides(arm, net):
        return set(d0(arm, net)) | set(LOCK_OVERRIDES)
    declared_overrides._hl_lock = True
    K.declared_overrides = declared_overrides
    return K


def flags_of(arm, flags_json=None):
    """the arm's flag set; an explicit set must be all on (locked) or all off (control) and match the arm"""
    from integrators.scheme import hermlocked as HL
    if arm not in ARMS:
        raise Refused("arm must be one of %s (got %r)" % (ARMS, arm))
    want = HL.FLAGS_LOCKED if arm == "locked" else HL.FLAGS_TODAY
    if flags_json is not None:
        fl = json.loads(flags_json) if isinstance(flags_json, str) else dict(flags_json)
        if fl not in (HL.FLAGS_LOCKED, HL.FLAGS_TODAY):
            raise Refused("flags must be all on or all off (got %s)" % fl)
        if fl != want:
            raise Refused("flags %s do not match arm %s" % (fl, arm))
    return dict(want)


def check_preset(preset):
    if preset != PRESET:
        raise Refused("hermLOCKED 3-D runs preset %s only (got %r)" % (PRESET, preset))
    return preset


def run_folder(out_root, arm, case, N):
    """<out_root>/<arm>/<case>/N%04d/plain  (wp_solver / nof's own layout under the arm's root)"""
    return os.path.join(out_root, arm, case, "N%04d" % int(N), "plain")


def plan_rows(out_root, case=CASE, with_pt5=False):
    """the plan table of spec 7.1 (arm locked) and 7.2 (arm control, conditional).  with_pt5: the PT5_64 g10p rungs are
    listed as rows whose condition names the pending ruling (they are never silently included)"""
    src = {}
    for n in STORED_TGC_RUNGS:
        src.setdefault(n, []).append("stored HERM rung (TGC_64 g10 / g10s)")
    for n in SPEC_RUNGS:
        src.setdefault(n, []).append("spec 7.1 list")
    for n in ADDED_RUNGS:
        src.setdefault(n, []).append("added by Sanaa 18 Nov evening (gap 260 -> 339, geometric thirds)")
    pt5 = {}
    if with_pt5:
        for n in STORED_PT5_RUNGS:
            pt5[n] = "stored HERM rung of the same case run as PT5_64 (g10p, Peclet sweep)"
    rows = []
    for arm in ARMS:
        for n in sorted(set(src) | set(pt5)):
            cond = []
            if arm == "control":
                cond.append("7.2 triggered: inventory item 11 marks the stored HERM runs invalid (Sanaa, 18 Nov evening)")
            if n in pt5 and n not in src:
                cond.append("PT5_64 rung (DROPPED by Sanaa's ruling 2, 18 Nov evening: listed only with --with-pt5)")
            rows.append(dict(case=case, rung=n, arm=arm, output_folder=run_folder("<out_root>", arm, case, n).replace(
                os.sep, "/"), condition="; ".join(cond) or "always",
                source="; ".join(src.get(n, []) + ([pt5[n]] if n in pt5 else []))))
    return rows


def write_plan(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, S9.names(S9.PLAN))
        w.writeheader()
        w.writerows(rows)
    return path


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    try:
        return subprocess.run(["git", "-C", SI] + list(a), capture_output=True, timeout=60, check=True).stdout.decode().strip()
    except (OSError, subprocess.SubprocessError):
        return None


def provenance(flags, arm, env=None):
    env = os.environ if env is None else env
    pr = env.get("G10P_PRICE_ROOT")
    tab = None
    pt = env.get("HL_PRICE_TABLE")                       # the V2 table (in-run pricing off for this case: GO 18 Nov)
    if pt and os.path.isfile(pt):
        pr, tab = pt, sha_file(pt)
    elif pr and os.path.isdir(pr):
        h = hashlib.sha256()
        for f in sorted(os.listdir(pr)):
            fp = os.path.join(pr, f)
            if os.path.isfile(fp):
                h.update(f.encode() + b"\0" + sha_file(fp).encode() + b"\n")
        tab = h.hexdigest()
    return dict(branch=env.get("HL_BRANCH") or git("rev-parse", "--abbrev-ref", "HEAD"), commit=git("rev-parse", "HEAD"),
                sha256_hermlocked=sha_file(os.path.join(SI, "integrators", "scheme", "hermlocked.py")),
                sha256_scheme_files=json.dumps({f: sha_file(os.path.join(SI, *f.split("/"))) for f in SCHEME_FILES},
                                               sort_keys=True),
                flags=json.dumps(flags, sort_keys=True), preset=PRESET, backend=None, price_table_id=pr,
                price_table_sha256=tab, reference_id=env.get("G10P_SRC_OUT"), reference_sha256=None,
                node=env.get("SLURMD_NODENAME"), date=datetime.datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
                arm=arm)


# ---------------------------------------------------------------------------------------------------- the run (ORCD)
def wire_case(case):
    """ltj job 'hl' = the Part I case through ljc's setup records (as cs_wire.wire does for the sweep cases)"""
    for d in (os.path.join(S5, "nn2_netonoff", "code"), os.path.join(S5, "nn2_inloop1", "code"),
              os.path.join(S5, "nn2_inloop1", "wp16"), os.path.join(S5, "nn2_inloop1", "cs16"),
              os.path.join(S5, "lean_two_jobs", "code")):
        if d not in sys.path:
            sys.path.insert(1, d)
    import ltj as L
    import ljc
    L.JOBS["hl"] = dict(cases=(case,), arms=(), new=True, ident={}, words="hermLOCKED 3-D Part I case (18 Nov)")
    os.environ["LTJ_JOB"] = "hl"
    if not L.STATE["wired"]:
        L.wire("hl")
    elif L.STATE.get("job") != "hl":
        raise Refused("ltj already wired for job %r" % L.STATE.get("job"))
    rec = ljc.load_record(os.environ["LTJ_CASE_ROOT"], case)
    if not (rec and rec.get("complete")):
        raise Refused("%s has no complete setup record under LTJ_CASE_ROOT" % case)
    return int(rec["window"]), rec


def nof_main_twin(nof, cases):
    import traceback

    def main(argv=None):
        ap = argparse.ArgumentParser()
        sp = ap.add_subparsers(dest="cmd", required=True)
        r = sp.add_parser("run")
        r.add_argument("--case", required=True, choices=tuple(cases))
        r.add_argument("--N", type=int, required=True)
        r.add_argument("--arm", required=True, choices=("plain",))
        r.add_argument("--out", default=None)
        r.add_argument("--max-steps", type=int, default=None)
        r.add_argument("--toy16", action="store_true")
        r.add_argument("--force", action="store_true")
        r.add_argument("--save-states", action="store_true")
        r.add_argument("--no-save", action="store_true")
        r.add_argument("--no-eps", action="store_true")
        a = ap.parse_args(argv)
        try:
            return nof.run(a)
        except nof.Refused as ex:
            nof.say("REFUSED: %s" % ex)
            return 2
        except Exception as ex:                                # noqa: BLE001
            nof.say("FAILED %s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc()))
            return 1
    return main


def run(a):
    check_preset(a.preset)
    flags = flags_of(a.arm, a.flags)
    if a.case != CASE:
        raise Refused("the hermLOCKED 3-D campaign case is %s (got %r)" % (CASE, a.case))
    d = run_folder(a.out_root, a.arm, a.case, a.N) + ("_smoke" if a.max_steps else "")   # nof's own folder name
    hd = os.path.join(d, "hl_records")
    if os.path.exists(os.path.join(hd, "runs.csv")):
        raise Refused("%s already holds records: nothing is overwritten" % hd)
    os.makedirs(d, exist_ok=True)
    write_plan(os.path.join(d, "plan_run.csv"), [r for r in plan_rows(a.out_root, a.case)
                                                 if r["rung"] == int(a.N) and r["arm"] == a.arm] or
               [dict(case=a.case, rung=int(a.N), arm=a.arm, output_folder=d, condition="not in the plan table",
                     source="command line")])
    # ---- below: jax / production modules (ORCD only)
    from integrators.scheme import hermlocked as HL
    from integrators.scheme import hermlocked_rec as HR
    W, srec = wire_case(a.case)
    import nof_core as K
    built = []
    HL.patch_nof_core(K, flags)
    declare_lock_overrides(K, flags)
    b1 = K.build_scheme_class

    def build_scheme_class(orig, cls, R3m, *aa, **kw):
        sch = b1(orig, cls, R3m, *aa, **kw)
        HR.install(sch, maxit=_maxit())
        built.append(sch)
        return sch
    K.build_scheme_class = build_scheme_class
    import nof
    nof.WINDOW = W
    nof.main = nof_main_twin(nof, (a.case,))
    import wp_solver
    argv = ["HERM", "run", "--case", a.case, "--N", str(int(a.N)), "--arm", "plain", "--out", os.path.join(a.out_root, a.arm),
            "--no-save", "--no-eps"] + (["--max-steps", str(int(a.max_steps))] if a.max_steps else [])
    rc = wp_solver.main(argv)
    if built:
        write_records(built[-1], d, hd, flags, a, W, srec, rc)
    return rc


def _maxit():
    try:
        from integrators.rhs import jaxfluids_heat as JH
        return int(JH.SOLVE_MAXIT)
    except Exception:                                          # noqa: BLE001
        from integrators.scheme import hermlocked_rec as HR
        return HR.SOLVE_MAXIT_DEFAULT


def hfa_price_fn(row, price_root):
    """counts {(comp, key): n} -> f-eq by the production pricing (hfa_report.price_ckeys on the V2 table)"""
    import hfa_report as HRp

    def price(counts):
        if not counts:
            return 0.0
        return float(HRp.price_ckeys({"%s|%s" % k: int(n) for k, n in counts.items()}, row, price_root))
    return price


def write_records(sch, d, hd, flags, a, W, srec, rc):
    import hl_tables as T
    try:
        row = json.load(open(os.path.join(d, "row.json"), encoding="utf-8"))
    except (OSError, ValueError):
        row = {}
    h_rk3 = float(srec.get("h_rk3") or 0.0)
    t0 = float(srec.get("t0")) if srec.get("t0") is not None else None
    dt = (W * h_rk3 / int(a.N)) if h_rk3 else None
    run_fields = dict(provenance(flags, a.arm), dimension="3d", case_code=a.case, case_words=CASE_WORDS, grid="64^3",
                      N=int(a.N), dt=dt, t_start=t0, t_end=(t0 + W * h_rk3) if (t0 is not None and h_rk3) else None,
                      status=("completed" if (rc == 0 and row.get("completed", True)) else "failed"),
                      status_reason=(None if rc == 0 else "rc %s %s" % (rc, row.get("status"))),
                      time_reached=row.get("t_last_observed"), err_rel_l2=row.get("err_T_rel_l2"),
                      err_scheme_norm=row.get("err_T_scheme_norm"),
                      reference_floor=(row.get("reference") or {}).get("own_error_at_T"),
                      reference_sha256=(row.get("reference") or {}).get("record_sha256"))
    meta = dict(run="%s_N%d_%s" % (a.case, int(a.N), a.arm), counted_steps=int(a.N) - 3, run_fields=run_fields)
    os.makedirs(hd, exist_ok=True)
    with open(os.path.join(hd, "hl_rec.json"), "w", encoding="utf-8") as fh:     # the records, for the V2 pricing step
        json.dump(dict(meta=meta, rec=T.export(sch.hl_rec)), fh, default=str)
    tabs = T.build(sch.hl_rec, meta, None)              # unpriced here; hl_job.py price writes hl_records_v2/ (V2)
    T.write(hd, tabs, extra_json=dict(rc=rc, row_json_status=row.get("status"), priced="no (see hl_records_v2)"))


IDENT_CASE, IDENT_N = "TGVk0p1_64", 73                  # spec 5: the sweep's TGV kappa0 0.1, N 73 (as the rules4 gate)


def identity(a):
    """all flags OFF (+ the record-only additions) on the sweep cell, through cs_solver.py (the sweep's own wiring),
    into a.out (the stored run is RUN1/solver/HERM/<case>/N0073/plain; the comparison is hl_job.py identity's)"""
    from integrators.scheme import hermlocked as HL
    from integrators.scheme import hermlocked_rec as HR
    cs16 = os.path.join(S5, "nn2_inloop1", "cs16")
    if cs16 not in sys.path:
        sys.path.insert(1, cs16)
    import cs_solver
    import nof_core as K
    built = []
    HL.patch_nof_core(K, HL.FLAGS_TODAY)
    b1 = K.build_scheme_class

    def build_scheme_class(orig, cls, R3m, *aa, **kw):
        sch = b1(orig, cls, R3m, *aa, **kw)
        HR.install(sch, maxit=_maxit())
        built.append(sch)
        return sch
    K.build_scheme_class = build_scheme_class
    rc = cs_solver.main(["HERM", "run", "--case", IDENT_CASE, "--N", str(IDENT_N), "--arm", "plain", "--out", a.out,
                         "--no-save", "--no-eps"])
    d = os.path.join(a.out, IDENT_CASE, "N%04d" % IDENT_N, "plain")
    if built and os.path.isdir(d):
        import hl_tables as T
        sch = built[-1]
        meta = dict(run="identity_%s_N%d_flags_off" % (IDENT_CASE, IDENT_N), counted_steps=IDENT_N - 3,
                    run_fields=dict(provenance(HL.FLAGS_TODAY, "identity"), dimension="3d", case_code=IDENT_CASE, N=IDENT_N))
        hd = os.path.join(d, "hl_records")
        os.makedirs(hd, exist_ok=True)
        with open(os.path.join(hd, "hl_rec.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(meta=meta, rec=T.export(sch.hl_rec)), fh, default=str)
        T.write(hd, T.build(sch.hl_rec, meta, None), extra_json=dict(rc=rc, identity=True))
        with open(os.path.join(d, "hl_identity_live.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(hl_tags=getattr(sch, "hl_tags", None), flags=getattr(sch, "hl_flags", None),
                           preset=sch.o.get("preset"), pred=sch.o.get("pred"),
                           exit_installed=bool(getattr(sch, "r4_exit_installed", False))), fh, indent=1, default=str)
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan")
    p.add_argument("--out-root", required=True)
    p.add_argument("--with-pt5", action="store_true", help="also the 6 PT5_64 rungs (dropped by ruling 2)")
    p.add_argument("--file", default=None)
    r = sp.add_parser("run")
    r.add_argument("--case", required=True)
    r.add_argument("--N", type=int, required=True)
    r.add_argument("--arm", required=True)
    r.add_argument("--out-root", required=True)
    r.add_argument("--preset", default=PRESET)
    r.add_argument("--flags", default=None)
    r.add_argument("--max-steps", type=int, default=None)
    i = sp.add_parser("identity")
    i.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "identity":
            return identity(a)
        if a.cmd == "plan":
            rows = plan_rows(a.out_root, with_pt5=a.with_pt5)
            print(write_plan(a.file or os.path.join(a.out_root, "plan.csv"), rows), len(rows))
            return 0
        return run(a)
    except Refused as ex:
        print("[hl_driver] REFUSED: %s" % ex, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
