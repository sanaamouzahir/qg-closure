"""n2sf.py -- the driver of the NN2 smooth-flux retrain, ONE GPU job (spec experiments/S5_3d/spec/
NN2_SMOOTHFLUX_RETRAIN_spec.md v1, Part 2; Sanaa 8 Nov "the 3D lane prepares the retraining code (out and in loop) in one
job"; decisions ../LOG.md D1).  Thin: every number path is reused, wrapped in-process, never edited:
  scheme / runs   the lean job 2 path (lean_two_jobs/code/ltj.py -> smooth_flux_cmp/sfc.py -> foc -> hfa arms ARM_PLAIN /
                  ARM_NET (n2sf_names.py) -> s5_run.cell -> nnj.run_arm -> rhem3 preset PRESET, halves fallback, NN2 in the pieces, no ramp
                  except the start), on the smooth flux (d of run_ltj2's reference record) + smooth positivity sigma 0.5
                  installed in EVERY process (sfc.apply_smooth -> ltj.install_x); in the data processes with the install
                  check of ltj.install_flux_verified (hvp along f; record only)
  data            the g7 data lane's recorder / draw / targets / files (ml3d/g7/data.py) via n2sf_data.py; records from the
                  full-dt attempts AND the halves pieces; split by whole time thirds, one held-out third per case
  training        ml3d.g7.train unchanged: OUT = `N2` (the recipe of n2_v3_3d_picard, 58901b3c), IN = `N2loop` warm from
                  the new OUT (the recipe of 66884ca4); one module switch set in-process: train.SUBSTEPS = True (pieces)
  evaluation      ltj.py arms (ARM_PLAIN and ARM_NET with the new nets) / cmp / ark3 against run_ltj2's REUSED references, comparator run
                  caches and plain / netA / netB rows (byte copies into this run's OUT by `seed`; run_ltj2 is read only)
Commands (one task type each; see config):
  python -B n2sf.py config --py PY --write CFG.json                   the scheduler config (no jax)
  python -B n2sf.py seed                                              byte copies from run_ltj2 (no jax)
  <jax py> -B n2sf.py gen --phase out|in --case C                     data generation (one case per process)
  <jax py> -B n2sf.py train --which out|in                            training (+ the per case / window validation table)
  <jax py> -B n2sf.py arms --which out|in --case C                    the arm ladder with a new net (new stop rule)
  python -B n2sf.py waitdata                                          the plain data + rows made by the stop-fix job (no jax)
  <jax py> -B n2sf.py cmp --case C --scheme rk3|rk4|ark3|ark4         equal-error searches (both norms), new arms only
  python -B n2sf.py report                                            tables (no jax)
Paths from the environment (n2sf_body.sh): N2SF_OUT, N2SF_POOL (records, models, spools), N2SF_SRC_OUT / N2SF_SRC_WORK
(run_ltj2, READ ONLY), N2SF_PRICE_ROOT.  N2SF_DRY=1 (CPU dry run): the TGV16 toy (window 12 h_RK3, N 12, 2 epochs)
through the SAME production path (ltj -> sfc -> foc -> hfa, the verified install, the data hooks, write_run); `dryprep`
builds its smooth-flux reference record in N2SF_SRC_OUT / N2SF_SRC_WORK (the stand-in for run_ltj2).
Exit 0 ok; 1 failed; 2 refused."""
import glob
import hashlib
import json
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))                      # the stamped tree root
while SI in sys.path:                                          # stamped tree FIRST (ltj.py after fb21a303)
    sys.path.remove(SI)
sys.path.insert(0, SI)
LTJ_CODE = os.path.join(S5, "lean_two_jobs", "code")
for _d in (LTJ_CODE, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
os.environ["LTJ_JOB"] = "2"                                    # the lean job-2 scope: KHr_64, TGVL_64 (ltj.JOBS['2'])
import ltj as L  # noqa: E402  (sfc -> foc -> lowq -> hfa ... before any jax; no jax here)
import n2sf_data as ND  # noqa: E402  (numpy only)
from n2sf_names import ARM_NET, ARM_PLAIN, KMAX, PRESET  # noqa: E402  (the stop rule's names: ONE place)

S, H, F = L.S, L.H, L.F
CASES = ("KHr_64", "TGVL_64")
LADDERS = dict(L.SPEC_LADDERS)                                 # KH N 100..20, TGV N 80..20 over 2000 h_RK3
NAME = {"out": "n2sf_out_picard", "in": "n2sf_in_picard_loop1"}
OLD_AIDS = ("g10_plain", "g10_net__w66884ca4", "g10_net__w14ac168d")     # run_ltj2's rows: OLD stop rule, comparison only
NETA_SHA = F.NET_A
NETB_SHA = F.NET_B
COMPS = L.COMPS                                                # rk3, rk4, ark3, ark4 (cold)
SEED_DIRS = ("reference", "runs", "ladders", "cmp", "ark3", "match", "match_scheme", "cmpmatch")
DECLARED_MIB = {"seed": 1024, "gen": 16384, "train": 24576, "arms_net": L.DECLARED_MIB["arms_net"],
                "waitdata": 1024,
                "cmp_rk3": L.DECLARED_MIB["cmp_rk3"], "cmp_rk4": L.DECLARED_MIB["cmp_rk4"],
                "cmp_ark3": L.DECLARED_MIB["cmp_ark3"], "cmp_ark4": L.DECLARED_MIB["cmp_ark4"], "report": 1024}
DRY_CASE, DRY_W, DRY_N, DRY_EPOCHS = "TGV16", 12, 12, 2
GEN_REC = {"install": []}
_GEN = {"run": None}


class Refused(Exception):
    pass


def say(msg):
    print("[n2sf %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def dry():
    return os.environ.get("N2SF_DRY") == "1"


def env(k, required=True):
    v = os.environ.get(k)
    if required and not v:
        raise Refused("%s is not set (n2sf_body.sh / n2sf_dry.slurm set it)" % k)
    return v


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, p)


# ------------------------------------------------------------------------------------------------ paths
def out_eval():
    return env("N2SF_OUT")


def out_gen(phase):
    return os.path.join(env("N2SF_OUT"), "gen", phase)


def pool():
    return env("N2SF_POOL")


def records_root():
    return os.path.join(pool(), "records")


def models_root():
    return os.path.join(pool(), "models")


def model_dir(which):
    return os.path.join(models_root(), NAME[which])


def src_work():
    """--work of every science command: run_ltj2's pool work (READ ONLY: hfa reads its reference extension there)"""
    return env("N2SF_SRC_WORK")


def jroot(out):
    return F.jroot(out)


def gen_marker(phase, case, N):
    return os.path.join(jroot(out_gen(phase)), "n2sf_gen", "%s_N%04d.json" % (case, int(N)))


def cases():
    return (DRY_CASE,) if dry() else CASES


def ladder(case):
    return [DRY_N] if dry() else list(LADDERS[case][1])


def window(case):
    return DRY_W if dry() else int(LADDERS[case][0])


def ladder_argv(case):
    """the ladder / window options of hfa's arms command: the job's (--rungs, --window-h, as ltj's config); the dry
    toy's through hfa's test switches (--Ns / --window / --grid-every: the window 12 is not a job window)"""
    if dry():
        return ["--Ns", ",".join(str(n) for n in ladder(case)), "--window", str(DRY_W), "--grid-every", "4"]
    return ["--rungs", ",".join(str(n) for n in ladder(case)), "--window-h", str(window(case))]


def gen_aid(base, case):
    """hfa's arm folder id (another window than 2000 gets __T<window>)"""
    return base if window(case) == H.WINDOW else "%s__T%d" % (base, window(case))


def register_dry():
    """N2SF_DRY: the TGV16 toy in the registries ltj's scope cut to the job's cases (foc ALL / HIGHQ / PART_OF), so the
    PRODUCTION path (ltj -> sfc -> foc -> hfa) accepts it; its smooth-flux reference record is built by `dryprep`"""
    d = dict(window=DRY_W, rungs=(DRY_N,), words="Taylor-Green 16^3 toy (CPU dry run)")
    F.ALL[DRY_CASE] = dict(d)
    F.HIGHQ[DRY_CASE] = dict(d)
    F.PART_OF[DRY_CASE] = "highq"


# ------------------------------------------------------------------------------------------------ nets
def resolve_net(which):
    """(dir, full sha256, info) of a trained model of this job: complete manifest, weights sha == the manifest's"""
    from ml3d.g7 import models as Mo
    d = model_dir(which)
    mp = os.path.join(d, "manifest.json")
    if not os.path.exists(mp):
        raise Refused("the %s net %s is not trained (no manifest)" % (which, d))
    m = Mo.load_manifest(d)
    got = sha_file(os.path.join(d, "weights.pkl"))
    if m.get("complete") is not True or m.get("weights_sha256") != got:
        raise Refused("%s: complete %r, weights sha %s, manifest says %s" % (d, m.get("complete"), got,
                                                                             m.get("weights_sha256")))
    return d, got, dict(dir=d, name=m.get("name"), weights_sha256=got, variant=m.get("variant"),
                        data_rule=(m.get("data") or {}).get("data_rule"), loop=(m.get("data") or {}).get("loop"))


def aid_of_net(sha):
    return H.arm_id(ARM_NET, sha)


# ------------------------------------------------------------------------------------------------ seed (no jax)
def seed(_a=None):
    """byte copies (never overwritten, manifest) from run_ltj2's OUT into this run's OUT: the reference records (also
    into both gen OUTs), the plain / netA / netB arm rows and ladders, the comparator run caches (RK3 / RK4 / ARK4 cmp/,
    ARK3 ark3/, stability records) and the old arms' exact searches.  run_ltj2 is read only.  A missing reference
    record is a missing input (rc 2); everything else is counted."""
    src_j = jroot(env("N2SF_SRC_OUT"))
    if os.path.realpath(env("N2SF_SRC_OUT")) == os.path.realpath(out_eval()):
        raise Refused("N2SF_OUT must not be run_ltj2's OUT")
    B = F.B
    man_p = os.path.join(jroot(out_eval()), "seed", "SEED.json")
    items, miss = [], []
    for c in cases():
        s = os.path.join(src_j, "reference", "%s.json" % c)
        if not (os.path.isfile(s) and json.load(open(s)).get("complete")):
            miss.append(s)
            continue
        for o in (out_eval(), out_gen("out"), out_gen("in")):
            new, hs = B._copy(s, os.path.join(jroot(o), "reference", "%s.json" % c))
            items.append(dict(rel="reference/%s.json" % c, dst_out=o, source=s, sha256=hs, new=new))
    if miss:
        raise Refused("seed: no complete reference record %s (run_ltj2's ref stage)" % miss)
    n = {}
    for sub in SEED_DIRS[1:]:
        for p in sorted(glob.glob(os.path.join(src_j, sub, "**", "*.json"), recursive=True)):
            if not B._complete_json(p):
                continue
            rel = os.path.relpath(p, src_j).replace("\\", "/")
            if sub in ("runs", "ladders", "match", "match_scheme") and rel.split("/")[1] not in OLD_AIDS:
                continue
            if sub == "cmpmatch" and rel.split("/")[2] not in OLD_AIDS:
                continue
            new, hs = B._copy(p, os.path.join(jroot(out_eval()), rel))
            items.append(dict(rel=rel, dst_out=out_eval(), source=p, sha256=hs, new=new))
            n[sub] = n.get(sub, 0) + 1
    wjson(man_p, dict(items=items, counts=n, source_out=env("N2SF_SRC_OUT"), rule="byte-identical copies (bn._copy: "
                      "never overwritten; a differing destination is refused); run_ltj2 read only",
                      utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), job=os.environ.get("SLURM_JOB_ID")))
    say("seed: %d items (%s) from %s" % (len(items), n, src_j))
    return 0


# ------------------------------------------------------------------------------------------------ waitdata (no jax)
def waitdata(_a=None):
    """Sanaa 8 Nov: "it should not generate the plain Picard again".  The out-of-loop records and the plain ladder rows are
    made by the stop-fix job (`n2sf.py gen --phase out`, same N2SF_OUT / N2SF_POOL).  This task checks, for the FULL ladder
    of every case, the data marker and the hfa row of the plain arm: any missing one fails the task with the list (a
    missing genuine input; never a partial training set).  Then the plain rows and ladders are byte-copied from gen/out into
    the eval folder (foc.arm_rows and the report read the eval folder only): never overwritten, a differing destination is
    refused, the sha256 of every copy in json/.../seed/PLAIN_ROWS.json.  Runs that broke have a marker with drawn False:
    recorded, not a failure."""
    B = F.B
    have, miss, items = [], [], []
    for c in cases():
        aid = gen_aid(ARM_PLAIN, c)
        for N in ladder(c):
            mk, rw = gen_marker("out", c, N), H.run_path(out_gen("out"), aid, c, N)
            if not os.path.exists(mk):
                miss.append("data marker %s" % mk)
            if not os.path.exists(rw):
                miss.append("plain row %s" % rw)
            if os.path.exists(mk) and os.path.exists(rw):
                m = json.load(open(mk))
                have.append(dict(case=c, N=int(N), drawn=bool(m.get("drawn")), kind=m.get("kind")))
    rec_p = os.path.join(jroot(out_eval()), "seed", "PLAIN_ROWS.json")
    if miss:
        wjson(rec_p, dict(complete=False, missing=miss, present=have, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        raise Refused("waitdata: the stop-fix job's plain data is incomplete (%d missing; first: %s): nothing trained on a "
                      "partial set" % (len(miss), miss[0]))
    src_j, dst_j = jroot(out_gen("out")), jroot(out_eval())
    for c in cases():
        aid = gen_aid(ARM_PLAIN, c)
        paths = [H.run_path(out_gen("out"), aid, c, N) for N in ladder(c)]
        lp = H.ladder_path(out_gen("out"), aid, c)
        for p in paths + ([lp] if os.path.exists(lp) else []):
            rel = os.path.relpath(p, src_j).replace("\\", "/")
            new, hs = B._copy(p, os.path.join(dst_j, rel))
            items.append(dict(rel=rel, source=p, sha256=hs, new=new))
    wjson(rec_p, dict(complete=True, present=have, items=items, rule="byte copies from gen/out (bn._copy: never overwritten, a "
                      "differing destination refused); costs and errors are the same bytes",
                      n_not_drawn=sum(1 for x in have if not x["drawn"]),
                      utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    say("waitdata: %d rungs present (%d without records: run did not finish); %d plain rows / ladders in the eval folder" % (
        len(have), sum(1 for x in have if not x["drawn"]), len(items)))
    return 0


# ------------------------------------------------------------------------------------------------ gen
def install_verified_flux():
    """every data process: sfc.apply_smooth installs the flux with ltj.install_x(verify=True) instead of verify False:
    the same patch + spos sigma 0.5, plus the install check of ltj.install_flux_verified (f, J f, hvp along f; record
    only).  The info goes into the gen record."""
    if getattr(S.install_smooth_flux, "_n2sf", False):
        return

    def inst(case, jax, jnp, d, u_at, verify=True):
        info = L.install_x(case, jax, jnp, d, u_at, verify=True)
        GEN_REC["install"].append(dict(case=case.name, **{k: info.get(k) for k in (
            "label", "rel_change_of_f", "rel_change_of_jv", "rel_change_of_hvp", "rel_change_of_hvp_along_u", "finite",
            "d", "d_repr", "hvp_direction")}, smooth_positivity={k: (info.get("smooth_positivity") or {}).get(k)
                                                                  for k in ("sigma", "rel_change_of_f", "finite")}))
        say("install check %s: %s (f %.3g, J f %.3g, hvp along f %s)" % (case.name, info.get("label"),
                                                                           info.get("rel_change_of_f") or 0,
                                                                           info.get("rel_change_of_jv") or 0,
                                                                           info.get("rel_change_of_hvp")))
        return info
    inst._n2sf = True
    S.install_smooth_flux = inst


def install_gen_hooks(phase, net_meta):
    """the data recorder in the arm's scheme (nnj.scheme, after hfa's wiring) and the per-run draw / targets / files
    after hfa's one_run (innermost wrapper: the foc / sfc / ltj wrappers go on top of it at their patch time)"""
    import nnj as NJ
    H.wire_scheme()                                     # hfa's (guarded): warm start off, halves, substep_net, logs
    if getattr(NJ.scheme, "_n2sf", False):
        return
    inner = NJ.scheme

    def scheme_gen(case, **kw):
        sch = inner(case, **kw)
        g = _GEN["run"]
        if g is None:
            return sch
        if g.get("sch") is not None:                    # one scheme per run expected (s5_run.cell, repeats 0)
            g["extra_schemes"] += 1
            return sch
        g["sch"] = sch
        rec = ND.GenRecorder(g["spool"], float(sch.fields.g), g["key"], g["t0"], g["T"], parent_dt=g["dt"],
                             sch_ref=lambda: sch)
        sch.data_recorder = rec
        g["rec"] = rec
        st0, step0 = sch.start_ramp1d, sch.step

        def start(u0, t0, dt):
            S_, recs = st0(u0, t0, dt)
            rec.confirm_start(S_)
            g["steps"].extend(recs)
            return S_, recs

        def step(S_, dt, tight=False):
            S2, r = step0(S_, dt, tight=tight)
            rec.parent_dt = float(dt)
            rec.confirm(S_, S2, r.get("kind") == "three_step", g["istep"] % g["n_dt"] == 0, dt)
            g["istep"] += 1
            g["steps"].append(r)
            return S2, r
        sch.start_ramp1d, sch.step = start, step
        return sch
    scheme_gen._n2sf = True
    NJ.scheme = scheme_gen
    orig = H.one_run

    def one_run_gen(case, sname, M, N, mon, rel, extra):
        cend = float(case.spec["cend"])
        dt = cend * float(case.h) / int(N)
        g = dict(spool=os.path.join(pool(), "spool", phase, case.name, "N%04d" % int(N)), key="%s/%s/N%04d" % (
            phase, case.name, int(N)), n_dt=ND.n_dt_of(case.name, N), istep=0, steps=[], sch=None, rec=None,
            extra_schemes=0, t0=float(case.t0), T=float(case.t0) + cend * float(case.h), dt=dt)
        shutil.rmtree(g["spool"], ignore_errors=True)
        os.makedirs(g["spool"])
        _GEN["run"] = g
        try:
            row, kind = orig(case, sname, M, N, mon, rel, extra)
        finally:
            _GEN["run"] = None
        if kind == "completed" and g["rec"] is not None and g["sch"] is not None:
            info = dict(case=case.name, phase=phase, arm=extra.get("arm"), arm_id=extra.get("arm_id"), N=int(N),
                        dt_over_h_rk3=dt / float(case.h), smooth_flux=dict((getattr(case, "sfc", None) or {}).get(
                            "install") or {}, d_repr=(getattr(case, "sfc", None) or {}).get("d_repr")),
                        scheme_options={k: (v if not callable(v) else "callable")
                                        for k, v in sorted(g["sch"].o.items()) if k != "inloop_record"},
                        install_check=list(GEN_REC["install"]), extra_schemes=g["extra_schemes"])
            summ = ND.write_run(g["sch"], g["rec"], records_root(), case.name, N, phase, g["t0"], g["T"], dt, g["steps"],
                                info, net_meta, log=say)
            summ["rebuild_selfcheck"] = ND.rebuild_selfcheck(records_root(), case.name, N, phase)
            summ["drawn"] = True
        else:
            summ = dict(drawn=False, reason="run %s (the data lane draws nothing from a run that did not finish: "
                                            "ml3d/g7/data.py generate_run)" % kind)
        summ.update(extra_schemes=g["extra_schemes"], n_dt=g["n_dt"], steps_recorded=len(g["steps"]),
                    scheme_options_vs_run_ltj2=options_diff(phase, case.name, N, row.get("scheme_options")))
        shutil.rmtree(g["spool"], ignore_errors=True)
        row["n2sf_data"] = summ
        wjson(gen_marker(phase, case.name, N), dict(summ, case=case.name, N=int(N), phase=phase, kind=kind,
                                                     err_T_rel_l2=row.get("err_T_rel_l2"), nsubfb=row.get("nsubfb"),
                                                     utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        return row, kind
    H.one_run = one_run_gen


def options_diff(phase, case, N, opts):
    """record only: this run's scheme options vs the OLD-stop-rule lean arm row of run_ltj2 at the same case / rung (plain
    for the out-of-loop data, netA for the in-loop data: the options do not name the net); seeded copy in this run's OUT.
    Only the option dictionary of the old row is read, for this record; no number of an old-rule run enters the run or
    its records.  Differences in the preset's own switches are expected: diff_outside_preset is what must be empty."""
    if dry():
        return dict(compared=False, note="dry run (TGV16 toy): no run_ltj2 row; options = %d keys" % len(opts or {}))
    src = H.run_path(out_eval(), "g10_plain" if phase == "out" else "g10_net__w66884ca4", case, N)
    r = json.load(open(src)) if os.path.exists(src) else None
    if r is None or not opts:
        return dict(compared=False, reason="no run_ltj2 row %s or no options in this row" % src)
    theirs = r.get("scheme_options") or {}
    keys = sorted(set(opts) | set(theirs))
    diff = {k: [opts.get(k), theirs.get(k)] for k in keys if json.dumps(opts.get(k), sort_keys=True, default=str) !=
            json.dumps(theirs.get(k), sort_keys=True, default=str)}
    from integrators.scheme import rhem3 as R3
    own = set(R3.PRESETS.get(PRESET, {})) | {"preset", "preset_override"}
    return dict(compared=True, source=src, n_keys=len(keys), diff=diff, equal=not diff, against="old stop rule",
                diff_outside_preset={k: v for k, v in diff.items() if k not in own})


def stale_rows(phase, case, aid, Ns):
    """a rung whose hfa row exists but whose data marker does not (a kill between hfa's row and our marker cannot
    happen -- the marker is written first -- but a row of an older code would skip the data): moved aside"""
    moved = []
    for N in Ns:
        p = H.run_path(out_gen(phase), aid, case, N)
        if os.path.exists(p) and not os.path.exists(gen_marker(phase, case, N)):
            os.replace(p, p[:-5] + ".no_n2sf_records.bak")
            moved.append(N)
    return moved


def gen(a):
    """one case's ladder under the lean arm's scheme with the recorder: phase out = ARM_PLAIN (no net anywhere), phase
    in = ARM_NET with the new OUT net in the attempt and in every piece"""
    phase, case = a.phase, a.case
    if phase not in ("out", "in") or case not in cases():
        raise Refused("gen --phase out|in --case %s" % (cases(),))
    net_args, net_meta, aid = [], None, gen_aid(ARM_PLAIN, case)
    if phase == "in":
        d, sha, net_meta = resolve_net("out")
        net_args = ["--net", d, "--expect-sha", sha]
        aid = gen_aid(aid_of_net(sha), case)
    Ns = ladder(case)
    moved = stale_rows(phase, case, aid, Ns)
    install_gen_hooks(phase, net_meta)
    arm = ARM_NET if phase == "in" else ARM_PLAIN
    install_verified_flux()
    rc = L.main(["arms", "--out", out_gen(phase), "--work", src_work(), "--case", case, "--arm", arm] + net_args +
                ladder_argv(case))
    done = [N for N in Ns if os.path.exists(gen_marker(phase, case, N))]
    wjson(os.path.join(jroot(out_gen(phase)), "n2sf_gen", "%s__summary.json" % case),
          dict(case=case, phase=phase, arm=arm, arm_id=aid, ladder=Ns, rungs_with_marker=done, moved_aside=moved, rc=rc,
               loop_net=net_meta, install_check=GEN_REC["install"], dry=dry(), val_third=ND.VAL_THIRD[case],
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    say("gen %s %s: rc %s, data markers %s of %s" % (phase, case, rc, done, Ns))
    return 0 if (rc == 0 and len(done) == len(Ns)) else 1


# ------------------------------------------------------------------------------------------------ dry (CPU, TGV16)
def dryprep(_a):
    """N2SF_DRY only: the dry run's stand-in for run_ltj2 -- a smooth-flux reference record of the TGV16 toy in
    N2SF_SRC_OUT / N2SF_SRC_WORK (then `seed` copies it as it copies run_ltj2's).  The flux (d = sfc's rule at u0) and
    spos are installed by ltj.install_x (verify True); the reference is hfa's toy reference (RK3 h/4 over the window,
    test switches) computed with both installed; the record gets sfc's smooth_flux / start fields (the f / J f
    fingerprint at the start with both installed), so sfc.apply_smooth in the production processes accepts it.  No
    warm-up (warm_h_rk3 0); own_error_h4_vs_h8 empty (the toy has no h/8 leg)."""
    if not dry():
        raise Refused("dryprep is the CPU dry run's (N2SF_DRY=1)")
    import numpy as np
    import nnj as NJ
    import jax
    import jax.numpy as jnp
    so, sw = env("N2SF_SRC_OUT"), env("N2SF_SRC_WORK")
    case = NJ.case_of(DRY_CASE, DRY_W)
    g = float(case.cx.gas[0])
    d = S.SOFT_D * S.mean_sound_speed(np.asarray(case.u0), g, np)
    inst = L.install_x(case, jax, jnp, d, case.u0, verify=True)
    fp = S.fingerprint(case.prob, case.u0)
    rc = H.main(["ref", "--out", so, "--work", sw, "--case", DRY_CASE, "--toy-base", "2", "--window", str(DRY_W),
                 "--grid-every", "4"])
    if rc:
        return rc
    rp = H.ref_json(so, DRY_CASE)
    rec = json.load(open(rp))
    sp = os.path.join(sw, "start", DRY_CASE, "u0.npy")
    H._save_npy(sp, case.u0)
    rec.update(t0=float(case.t0), h_rk3=float(case.h), own_error_h4_vs_h8={}, dry_toy=True,
               smooth_flux=dict(d=float(d), d_repr=repr(float(d)), fingerprint_at_start=fp, alpha0=None, alpha0_repr=None,
                                flux_rule=S.RULE_FLUX, install={k: inst.get(k) for k in ("label", "rel_change_of_f",
                                                                                         "rel_change_of_hvp")}),
               start=dict(path=sp, sha256=sha_file(sp), stock_t0=float(case.t0), stock_t0_repr=repr(float(case.t0)),
                          warm_h_rk3=0, t0=float(case.t0)))
    wjson(rp, rec)
    say("dryprep: toy smooth-flux reference record %s (d %r, install %s)" % (rp, d, inst.get("label")))
    return 0


# ------------------------------------------------------------------------------------------------ train
def recipe(which):
    """the command line of the replaced net's trainer, verbatim (g7port_stages.sh:75 for OUT, g7port_stages_2PS.sh:207
    for IN), with this job's names / roots; N2SF_DRY: --epochs 2"""
    R, M = records_root(), models_root()
    ep = str(DRY_EPOCHS if dry() else 120)
    if which == "out":
        return ["N2", NAME["out"], "--root", R, "--models", M, "--variant", "picard", "--arch", "dil2t", "--train",
                "train", "--val", "val", "--rate-weight", "--per-run", "18", "--kmax", str(KMAX), "--epochs", ep, "--seed", "0"]
    return ["N2loop", NAME["in"], "--root", R, "--models", M, "--variant", "picard", "--arch", "dil2t", "--train",
            "train", "--val", "val", "--loop", "--after", model_dir("out"), "--rate-weight", "--per-run", "18",
            "--kmax", str(KMAX), "--epochs", ep, "--seed", "0", "--exclude-families", "SLABp"]


def train(a):
    from ml3d.g7 import train as T
    if a.which not in ("out", "in"):
        raise Refused("train --which out|in")
    T.SUBSTEPS[0] = True                                 # DECLARED (LOG D1): the halves piece records are trained on
    skipped = isolate_runs()                             # review M2: a run whose trace replay raises is skipped
    argv = recipe(a.which)
    say("train %s: python -m ml3d.g7.train %s  (train.SUBSTEPS = True)" % (a.which, " ".join(argv)))
    try:
        rc = T._cli(argv)
    except SystemExit as ex:                             # the trainer's own refusals (REFUSED: ...) -> this task fails
        say("train %s: the trainer stopped: %s" % (a.which, ex))
        rc = 1
    ok, why = T.check_model(model_dir(a.which), "picard", a.which == "in", "SLABp")
    try:                                                 # complete + weights sha == manifest: the net exists
        resolve_net(a.which)
        usable = True
    except Refused as ex:
        usable, why = False, "%s; %s" % (why, ex)
    label = "PASS" if ok else "FAIL"
    say("train %s: rc %s, model check %s (record only) %s; net usable %s; runs left out by the replay isolation %d" % (
        a.which, rc, label, why, usable, len(skipped)))
    rec = dict(which=a.which, argv=argv, rc=rc, check_label=label, check_ok=ok, check_why=why, usable=usable,
               check_rule="RECORD ONLY (spec: only memory, finiteness, GPU may stop work): the task passes when the "
                          "manifest is complete and its weights sha matches weights.pkl",
               substeps_trained=True, runs_skipped_replay=list(skipped))
    try:
        rec["valtable"] = valtable(a.which)
    except Exception as ex:                              # noqa: BLE001  a record (the report flags a missing table)
        rec["valtable_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:400])
    wjson(os.path.join(jroot(out_eval()), "n2sf_train", "%s.json" % a.which), rec)
    return 0 if usable else 1


SKIPPED_RUNS = []


def isolate_runs():
    """per-run isolation of the trainer's loader (review M2): data.iter_passes reads the runs through data.runs and
    replays each g7 run's pass-0 trace (data.rebuild_placeholders), which raises on a trace it does not understand --
    one such run would stop the whole training.  data.runs is wrapped (a module global, looked up at call time): a run
    whose replay raises ValueError is left out (all its records) and recorded with the reason (train json, report); the
    trainer's own 'empty training / validation set' refusal still stops the task when no run remains."""
    from ml3d.g7 import data as D
    if getattr(D.runs, "_n2sf", False):
        return SKIPPED_RUNS
    orig = D.runs

    def runs_iso(root, split, cases=None):
        for case, lab, dd, m in orig(root, split, cases) or []:
            if int(m.get("n_selected", 0)) and m.get("data_rule") == "g7":
                try:
                    D.rebuild_placeholders(dd, m)
                except ValueError as ex:
                    if not any(x["dir"] == dd for x in SKIPPED_RUNS):
                        SKIPPED_RUNS.append(dict(dir=dd, split=split, case=case, label=lab,
                                                 n_records=m.get("n_selected"), reason=str(ex)[:400]))
                        say("loader isolation: run %s left out (%s)" % (dd, str(ex)[:200]))
                    continue
            yield case, lab, dd, m
    runs_iso._n2sf = True
    D.runs = runs_iso
    return SKIPPED_RUNS


def valtable(which):
    """record only: the trained net and the zero net on every split it saw, grouped per (split, case, window third,
    record kind) and per (split, case, rung): rate-weighted mse (train.val_loss / zero_net_loss), EV = 1 - net / zero"""
    import numpy as np
    from ml3d.g7 import data as D
    from ml3d.g7 import models as Mo
    from ml3d.g7 import train as T
    d = model_dir(which)
    m = Mo.load_manifest(d)
    net = Mo.load_net(d)
    consts = (np.asarray(m["consts"][0]), np.asarray(m["consts"][1]))
    D.set_variant("picard")
    splits = ["train", "val"] + (["train_loop", "val_loop"] if which == "in" else [])
    groups = {}
    for sp in splits:
        for r in D.iter_passes(sp, records_root(), None, ND.PER_RUN, KMAX, ND.SEED):
            o = T.n2_record(r, consts, KMAX, "picard")
            if o[0] != "keep":
                continue
            _, x, y, q, _n = o
            kind = "piece" if r.get("kind") == "one" else "three"
            for key in ("%s|%s|third%s|%s" % (sp, r["case"], r.get("window_third"), kind),
                        "%s|%s|%s|all" % (sp, r["case"], r["label"])):
                g = groups.setdefault(key, ([], [], []))
                g[0].append(x)
                g[1].append(y)
                g[2].append(float(T.record_weight([q])[0]))
    out = {}
    for key, (X, Y, W) in sorted(groups.items()):
        G = T._groups(X, Y, W)
        nv, zv = T.net_val_loss(net, G), T.zero_net_loss(G)
        out[key] = dict(n=len(X), net=nv, zero=zv, ev=(1.0 - nv / zv) if zv > 0 else None)
    return dict(model=d, rule="weighted mse of train.val_loss with w = min(1, max(q_in, 1e-2)) (not normalised); EV = "
                              "1 - net / zero net; groups (split|case|window third|kind) and (split|case|rung|all)",
                groups=out)


# ------------------------------------------------------------------------------------------------ arms / cmp
def arms(a):
    if a.which not in ("out", "in") or a.case not in cases():
        raise Refused("arms --which out|in --case %s" % (cases(),))
    d, sha, _m = resolve_net(a.which)
    net_args = ["--net", d, "--expect-sha", sha]
    return L.main(["arms", "--out", out_eval(), "--work", src_work(), "--case", a.case, "--arm", ARM_NET] + net_args +
                  ladder_argv(a.case))


def new_aids():
    """the arm ids of this job's evaluation (new stop rule): plain, then the nets that are trained"""
    out = [ARM_PLAIN]
    for w in ("out", "in"):
        try:
            out.append(aid_of_net(resolve_net(w)[1]))
        except Refused as ex:
            say("cmp: %s net not available (%s)" % (w, ex))
    return out


def cmp(a):
    """the equal-error searches of the NEW arms only (foc.ARMS['highq'] / hfa --arm-prefix restricted in-process), both
    norms, cold, on the seeded comparator caches; the old arms' searches are the seeded ones"""
    if a.case not in cases() or a.scheme not in COMPS:
        raise Refused("cmp --case %s --scheme %s" % (cases(), COMPS))
    aids = new_aids()
    F.ARMS["highq"] = tuple(aids)
    rc = 0
    for n in ("rel_l2", "scheme"):
        if a.scheme == "ark3":
            argv = ["ark3", "--out", out_eval(), "--work", src_work(), "--case", a.case, "--allow-ark3"] + (
                ["--window", str(DRY_W)] if dry() else ["--window-h", str(window(a.case))]) + [
                "--norm", n, "--ark3-variant", "cold", "--arm-prefix", ",".join(aids)]
        else:
            argv = ["cmp", "--out", out_eval(), "--work", src_work(), "--case", a.case, "--scheme", a.scheme,
                    "--variant", "cold", "--norm", n]
        r = L.main(argv)
        say("cmp %s %s %s: rc %s (arms %s)" % (a.case, a.scheme, n, r, aids))
        rc = rc or r
    return rc


# ------------------------------------------------------------------------------------------------ report (no jax)
def install_checks_preset(GR):
    """the priced report's per-row rule checks (g10_report.checks_of, reached from foc_report; another study's file, wrapped
    in-process): a row of this job's preset is judged against rhem3.PRESETS[PRESET], read live, instead of the g10 locks.
    Every locked value the preset does not set stays g10_report's own (LOCKED_KNOBS, LOCKED_OPTS); LOCKED_OPTS' preset
    name becomes PRESET.  Any other row (the old-rule g10 rows) goes to the original check unchanged."""
    if getattr(GR.checks_of, "_n2sf", False):
        return
    orig = GR.checks_of

    def checks_of_x(r, R3):
        rp = r.get("rule_preset") or {}
        if rp.get("name") != PRESET:
            return orig(r, R3)
        bad = []
        want = dict(R3.PRESETS[PRESET])
        if rp.get("switches_effective") != want or rp.get("override") not in ({}, None):
            bad.append("rule preset record %s != %s %s" % (json.dumps(rp.get("switches_effective"), sort_keys=True), PRESET,
                                                           json.dumps(want, sort_keys=True, default=str)))
        fk, so = r.get("floor_knobs") or {}, r.get("scheme_options") or {}
        for k, v0 in GR.LOCKED_KNOBS.items():
            v, x = want.get(k, v0), fk.get(k)
            if (isinstance(v, float) and not (GR.fin(x) and abs(float(x) - v) <= 1e-15 * v)) or (
                    not isinstance(v, float) and x != v):
                bad.append("floor knob %s = %r, %s %r" % (k, x, PRESET, v))
        for k, v0 in GR.LOCKED_OPTS.items():
            v = PRESET if k == "preset" else want.get(k, v0)
            if so.get(k) != v:
                bad.append("option %s = %r, %s %r" % (k, so.get(k), PRESET, v))
        if str(r.get("solve_tol")) not in ("1e-12", "1.0e-12"):
            bad.append("S5_SOLVE_TOL %r, locked 1e-12" % r.get("solve_tol"))
        return bad
    checks_of_x._n2sf = True
    GR.checks_of = checks_of_x


def report(a):
    import n2sf_report as RP
    F.ARMS["highq"] = tuple(OLD_AIDS) + tuple(new_aids())
    rc_sfc = None
    try:                                                 # the priced tables (the dry toy has no L40S price table:
        import sfc_report as SR                          # its rc / exception is recorded, never the task's)
        import foc_report as FR
        FR.COMPS[:] = [(s, "cold") for s in COMPS]
        install_checks_preset(FR.GR)
        FR.ARM_LABEL.update({k: "%s (old stop rule)" % v for k, v in list(FR.ARM_LABEL.items())})
        FR.ARM_LABEL[ARM_PLAIN] = "plain Picard (new stop rule)"
        for aid in new_aids()[1:]:
            FR.ARM_LABEL[aid] = "Picard + NN2, retrained net %s (new stop rule)" % aid.split("__w")[-1]
        rc_sfc = SR.main(["--out", out_eval(), "--price-root", env("N2SF_PRICE_ROOT")] + (["--final"] if a.final
                                                                                          else []))
    except Exception as ex:                              # noqa: BLE001  record: our own tables still get written
        rc_sfc = "%s: %s" % (type(ex).__name__, str(ex)[:300])
    rc = RP.write(out_eval(), [out_gen("out"), out_gen("in")], models_root(), NAME, records_root(),
                  cases(), OLD_AIDS, rc_sfc=rc_sfc)
    say("report: sfc_report rc %s, n2sf report rc %s" % (rc_sfc, rc))
    return rc


# ------------------------------------------------------------------------------------------------ config (no jax)
def task_config(py, max_procs=8, budget=0.92, margin=2048):
    me = os.path.abspath(__file__)
    Lc = lambda *x: [py, "-B", me] + [str(y) for y in x]                    # noqa: E731
    T = []
    envd = {"FOC_WALL_CONDITION": "shared GPU (n2sf job: up to %d processes on one L40S, admitted by measured memory)"
                                  % max_procs, "LTJ_JOB": "2"}
    logd = os.path.join(out_eval(), "log")

    def add(tid, typ, deps, cmds, **kw):
        T.append(dict(id=tid, type=typ, deps=list(deps), cmds=cmds, env=envd, cwd=SI, exclusive=False,
                      log=os.path.join(logd, "task_%s.log" % tid.replace(":", "_")), **kw))
    cs = cases()
    add("seed", "seed", [], [Lc("seed")])
    add("waitdata", "waitdata", ["seed"], [Lc("waitdata")], gate=True)   # plain data: the stop-fix job's (Sanaa 8 Nov)
    add("train_out", "train", ["waitdata"], [Lc("train", "--which", "out")])
    for c in cs:
        add("gen_in:%s" % c, "gen", ["train_out"], [Lc("gen", "--phase", "in", "--case", c)])
    add("train_in", "train", ["gen_in:%s" % c for c in cs], [Lc("train", "--which", "in")])
    for c in cs:
        add("arms:%s__out" % c, "arms_net", ["train_in"], [Lc("arms", "--which", "out", "--case", c)], arms=True)
        add("arms:%s__in" % c, "arms_net", ["train_in"], [Lc("arms", "--which", "in", "--case", c)], arms=True)
    cmp_ids = []
    for s in COMPS:
        for c in cs:
            tid = "cmp:%s__%s" % (c, s)
            add(tid, "cmp_%s" % s, ["seed", "waitdata", "~arms:%s__out" % c, "~arms:%s__in" % c], [Lc("cmp", "--case", c, "--scheme", s)])
            cmp_ids.append(tid)
    add("report", "report", ["~" + t for t in cmp_ids], [Lc("report")])
    return dict(budget=budget, margin_mib=margin, max_procs=max_procs, poll_s=5, settle_s=20, max_tries=2,
                declared_mib=dict(DECLARED_MIB), tasks=T, job="n2sf",
                words="NN2 smooth-flux retrain: data (out / in loop), training, arms, comparators, report")


def config(a):
    cfg = task_config(a.py, a.max_procs, a.budget, a.margin_mib)
    wjson(a.write, cfg)
    say("config: %d tasks -> %s" % (len(cfg["tasks"]), a.write))
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("config", "seed", "waitdata", "gen", "train", "arms", "cmp", "report", "dryprep"))
    ap.add_argument("--phase", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--which", default=None)
    ap.add_argument("--scheme", default=None)
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--write", default=None)
    ap.add_argument("--max-procs", type=int, default=8)
    ap.add_argument("--budget", type=float, default=0.92)
    ap.add_argument("--margin-mib", type=int, default=2048)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    import atexit
    if a.cmd not in ("config", "report", "seed", "waitdata"):
        atexit.register(L._tree_check_at_exit)          # one line per process (record only), as ltj
    L.STATE["cmd"] = a.cmd
    atexit.register(L._peak_at_exit)
    try:
        L.wire("2")
        if dry():                                        # the toy through the PRODUCTION path (hfa's test switches
            register_dry()                               # are refused inside Slurm: the id is hidden, as ltj armsmoke)
            os.environ.pop("SLURM_JOB_ID", None)
        return {"config": config, "seed": seed, "waitdata": waitdata, "gen": gen, "train": train, "arms": arms, "cmp": cmp,
                "report": report, "dryprep": dryprep}[a.cmd](a)
    except (Refused, L.Refused, S.Refused, F.Refused, H.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
