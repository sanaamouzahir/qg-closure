"""n2v2.py -- the driver of NN2 training v2, ONE GPU job (spec experiments/S5_3d/spec/NN2_RETRAIN_V2_spec.md; decisions
../LOG.md).  Thin: the scheme / run path is v1's (nn2_smoothflux_retrain/code/n2sf.py, imported as N: ltj -> sfc -> foc ->
hfa arms ARM_PLAIN / ARM_NET -> rhem3 preset g10s, halves, NN2 in the pieces; the smooth flux + smooth positivity
installed in every process with the install check), with v2's recorder / draw / targets / records (n2v2_data) and v2's
training and EV tables (n2v2_train).  n2sf.py's environment names are kept (N2SF_OUT, N2SF_POOL, N2SF_SRC_OUT,
N2SF_SRC_WORK; n2v2_body.sh points them at this study's folders); v1's model names are replaced in-process
(N.NAME = n2v2_out / n2v2_in) so v1's net resolver / arm ids serve the v2 nets.
Commands (one task type each):
  python -B n2v2.py inputs [--write RUN_MANIFEST.json]          the job inputs check + the run manifest (no jax)
  python -B n2v2.py config --py PY --write CFG.json             the scheduler config (no jax; N2V2_PLAN)
  python -B n2v2.py seed                                        v1's seed: reference records (+ v1's comparison copies)
  <jax py> -B n2v2.py floorprobe --case C                       the piece-map floor (one rung, ~20 accepted pieces)
  <jax py> -B n2v2.py gen --phase out|in --case C               data: one case's ladder, records to POOL/records_v2
  <jax py> -B n2v2.py train --which out|in                      training (out of loop; "data with the parent net in
                                                                the loop, supervised" round)
  <jax py> -B n2v2.py evalnets                                  C7: one EV function on v2 / v1 / A / B nets, every split
  python -B n2v2.py report                                      tables (no jax)
  <jax py> -B n2v2.py dryprep                                   N2SF_DRY=1 only: v1's toy reference record
Test-only environment (the CPU dry run): N2SF_DRY=1 (the TGV16 toy), N2V2_DRY_WINDOW / N2V2_DRY_LADDER, N2V2_PER_WINDOW,
N2V2_EPOCHS, N2V2_UNROLL_PROBE=1 (C5 probe after the first data run), N2V2_KILL_AFTER_TARGETS / N2V2_KILL_AFTER_EPOCH /
N2V2_KILL_IN_MEMMAP (die with 137 like a preempted task: the restart path), N2V2_MODEL_TAG (a twin model name).
Job inputs (Sanaa 10 Nov): N2V2_RECORDS (the records root, REQUIRED, read only), N2V2_COMPARE_NETS ('none' or
label=dir,...); outputs N2V2_OUT / N2V2_POOL (n2v2_body.sh maps them to N2SF_OUT / N2SF_POOL); N2V2_PLAN outofloop
(default: train_out -> evalnets -> report on the input records) | full (the legacy generating pipeline) | inloop (11 Nov:
the "data with the parent net in the loop, supervised" round from an EXISTING out-of-loop model: train_in -> evalnets ->
report; job inputs N2V2_PARENT_NET + N2V2_PARENT_SHA256 (the pinned parent), N2V2_RECORDS_OUT (the parent's out-of-loop
records root) + N2V2_RECORDS_LOOP (the in-loop records root: nn2_data_v3 with the parent in the loop); `combine` builds
N2V2_OUT/records_combined by hard links and the body points N2V2_RECORDS at it).  The data's preset label is read from
the records (N2V2_PRESET, when set, must equal it).
Exit 0 ok; 1 failed; 2 refused."""
import glob
import json
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:                                          # stamped tree FIRST
    sys.path.remove(SI)
sys.path.insert(0, SI)
V1_CODE = os.path.join(S5, "nn2_smoothflux_retrain", "code")
for _d in (V1_CODE, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import n2sf as N  # noqa: E402  (v1 driver: ltj / sfc / foc / hfa, no jax at import)
import n2v2_data as V  # noqa: E402
import n2v2_names as NM  # noqa: E402

L, S, H, F = N.L, N.S, N.H, N.F
N.NAME = {"out": "n2v2_out", "in": "n2v2_in"}                  # v1's resolver / arm ids serve the v2 nets
CASES = N.CASES
DECLARED_MIB = {"seed": 1024, "floorprobe": 16384, "gen": 16384, "train": 24576, "evalnets": 8192, "report": 1024}
_LADDER = {}                                                   # a one-rung override (the floor probe)
_GEN = {"run": None}
say = N.say
Refused = N.Refused


def dry():
    return N.dry()


if dry():                                                      # the toy's window / ladder (test switches; v1's n2sf_dry_pieces)
    N.DRY_W = V.env_int("N2V2_DRY_WINDOW", 60)
    N.DRY_N = int(os.environ.get("N2V2_DRY_LADDER", "6,5").split(",")[0])


def ladder(case):
    if case in _LADDER:
        return list(_LADDER[case])
    if dry():
        return [int(x) for x in os.environ.get("N2V2_DRY_LADDER", "6,5").split(",")]
    return list(N.LADDERS[case][1])


N.ladder = ladder                                              # n2sf.ladder_argv / waitdata read it at call time


def records_root():
    """Sanaa 10 Nov ruling 1: the records root is a REQUIRED job input (N2V2_RECORDS, passed by sbatch --export); no
    default, no fallback to the old POOL/records_v2.  Refused when unset or not a directory."""
    r = os.environ.get("N2V2_RECORDS")
    if not r:
        raise Refused("N2V2_RECORDS is not set: the records root is a required job input (no default)")
    if not os.path.isdir(r):
        raise Refused("N2V2_RECORDS=%s does not exist or is not a directory" % r)
    return r


PLANS = ("outofloop", "full", "inloop")


def plan():
    """the job's task plan (N2V2_PLAN): 'outofloop' = train_out -> evalnets -> report on the INPUT records (default);
    'full' = the legacy v2 pipeline (seed, floorprobe, gen out/in into N2V2_RECORDS, both trainings); 'inloop' = train_in
    warm from the pinned parent (N2V2_PARENT_NET) on the combined records -> evalnets (parent vs in-loop net) -> report"""
    p = os.environ.get("N2V2_PLAN") or "outofloop"
    if p not in PLANS:
        raise Refused("N2V2_PLAN=%r: one of %s" % (p, PLANS))
    return p


def run_manifest_path():
    return os.path.join(N.out_eval(), "RUN_MANIFEST.json")


def check_inputs(allow_empty=False):
    """the job inputs (records root + its preset label READ FROM THE DATA, refused on mismatch with N2V2_PRESET), checked
    against the run manifest when one exists (a resumed run must read the SAME data: same resolved root and data
    manifest sha).  Returns the inputs record (n2v2_data.data_inputs)."""
    try:
        inp = V.data_inputs(records_root(), env_preset=os.environ.get("N2V2_PRESET") or None, allow_empty=allow_empty)
    except V.InputRefused as ex:
        raise Refused("inputs: %s" % ex)
    mp = run_manifest_path()
    if os.path.exists(mp):
        with open(mp) as fh:
            old = json.load(fh).get("data") or {}
        if old.get("records_root_resolved") not in (None, inp["records_root_resolved"]):
            raise Refused("inputs: this run (%s) read %s, now N2V2_RECORDS resolves to %s: use a new N2V2_OUT" % (
                mp, old.get("records_root_resolved"), inp["records_root_resolved"]))
        if old.get("n_records") and old.get("data_manifest_sha256") != inp["data_manifest_sha256"] and plan() != "full":
            raise Refused("inputs: the data under %s changed since this run's manifest (%s: sha %s, now %s): use a new "
                          "N2V2_OUT" % (inp["records_root_resolved"], mp, old.get("data_manifest_sha256"),
                                        inp["data_manifest_sha256"]))
    return inp


def inputs_brief(inp):
    return dict(records_root=inp["records_root"], records_root_resolved=inp["records_root_resolved"],
                preset=inp["preset"], preset_source=inp["preset_source"], n_records=inp["n_records"],
                data_manifest_sha256=inp["data_manifest_sha256"], run_manifest=run_manifest_path())


def _deploy_commit():
    try:
        with open(os.path.join(SI, "DEPLOY_COMMIT.txt")) as fh:
            return fh.readline().strip()
    except OSError:
        return None


def inputs(a):
    """job step 1b (n2v2_body.sh, before the config): check the inputs and write RUN_MANIFEST.json into N2V2_OUT: the
    resolved paths (records, out, pool, models, compare nets), the tree, the job, the plan, the data's preset label and
    the data manifest sha (+ the per-folder counts).  A requeued segment re-checks and appends itself.  Prints
    N2V2_DATA_PRESET=<label> last (the body exports it to every task)."""
    pl = plan()
    inp = check_inputs(allow_empty=(pl == "full"))
    lrec = loss_record()                                       # loss E (11 Nov): mode + pinned solver weights, or refused
    mp = a.write or run_manifest_path()
    old = json.load(open(mp)) if os.path.exists(mp) else {}
    cn = compare_nets_env()
    man = dict(rule="Sanaa 10 Nov: inputs come in via the job (N2V2_RECORDS, N2V2_COMPARE_NETS), outputs go where the job "
                    "says (N2V2_OUT, N2V2_POOL); the data preset label is read from the data",
               plan=pl, paths=dict(records=inp["records_root"], records_resolved=inp["records_root_resolved"],
                                   out=os.path.realpath(N.out_eval()), pool=os.path.realpath(N.pool()),
                                   models=os.path.realpath(models_root()), compare_nets=cn,
                                   compare_nets_env=os.environ.get("N2V2_COMPARE_NETS")),
               tree=dict(S5_CODE_ROOT=os.environ.get("S5_CODE_ROOT"), deploy_commit=_deploy_commit(), code=CODE),
               training_gpu_determinism=dict(
                   N2V2_DETERMINISTIC=os.environ.get("N2V2_DETERMINISTIC", "0"),
                   rule="speed fix A (Sanaa 10 Nov): the train task drops --xla_gpu_deterministic_ops=true when 0 "
                        "(other tasks keep it); 0 = not bit-for-bit reproducible, a resumed fit is not exactly the "
                        "uninterrupted one, losses agree within noise",
                   fit_path=os.environ.get("N2V2_FIT_PATH") or "overlap"),
               inloop=(_inloop_brief() if pl == "inloop" else None),
               training_loss=lrec,
               data=inp, segments=list(old.get("segments") or []) + [dict(
                   job=os.environ.get("SLURM_JOB_ID"), restart=os.environ.get("SLURM_RESTART_COUNT"),
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))])
    N.wjson(mp, man)
    say("inputs: records %s (-> %s), preset %s (%s), %d records in %d folders %s, data manifest sha %s; plan %s; "
        "manifest %s" % (inp["records_root"], inp["records_root_resolved"], inp["preset"], inp["preset_source"],
                         inp["n_records"], inp["n_folders"], inp["per_split"], inp["data_manifest_sha256"], pl, mp))
    print("N2V2_DATA_PRESET=%s" % (inp["preset"] or ""))
    return 0


def loss_record():
    """N2V2_LOSS (job input, default A) and, under E, the pinned solver weights (n2v2_train.solver_weights): checked at
    job step 1b, before anything is scheduled; a refusal is Refused (exit 2)"""
    import n2v2_train as TR
    try:
        m = TR.loss_mode()
        if m == "A":
            return dict(N2V2_LOSS="A", rule="today's loss (mse weighted by w_q / wm), bit for bit as 1a020498")
        sw = TR.solver_weights()
    except SystemExit as ex:
        raise Refused(str(ex))
    return dict(N2V2_LOSS="E", rule=NM.LOSS_E_RULE, formula=NM.LOSS_E_FORMULA, weights_files=sw["files"],
                weights_sha256=sw["sha256"], weights_sha256_all=sw["sha256_all"],
                w_per_field={c: v.tolist() for c, v in sw["w"].items()}, source=sw["source"],
                fit_path=os.environ.get("N2V2_FIT_PATH") or "overlap")


# ------------------------------------------------------------------------------------------------ in-loop round (11 Nov)
COMBINED = "records_combined"
INLOOP_CHANGES = ("the training data gain the in-loop records (train_loop / select_loop: nn2_data_v3, same plan, cases, "
                  "steps and split rule, generated with the parent in the loop, stop reads D by Sanaa's ruling of 11 Nov); "
                  "init = warm from the parent (its constants and sigma, lr / 3, epochs / 2; fresh-init fallback per spec "
                  "C5); the in-loop records are selected, filtered, weighted and q-banded on the gate rate q_Phi = "
                  "q_gate (Sanaa's ruling of 11 Nov, settled: the out-of-loop records' plain rate when the net is off; "
                  "select_rate q_phi); nothing else")


def combined_root():
    return os.path.join(N.out_eval(), COMBINED)


def _sha64(v, name):
    v = (v or "").strip().lower()
    if len(v) != 64 or any(ch not in "0123456789abcdef" for ch in v):
        raise Refused("%s=%r: the pinned weights sha256 (64 hex) is a required job input of plan inloop" % (name, v))
    return v


def parent_net():
    """plan inloop: the PARENT (the existing out-of-loop model) is a job input: N2V2_PARENT_NET (model dir) +
    N2V2_PARENT_SHA256 (pinned).  Refused unless: manifest.json + weights.pkl exist; manifest complete is True; the
    weights file's sha256 == the manifest's == the pin; a v2.1 net (target_norm); a data preset label (inputs.preset).
    Returns the record (with the data manifest sha of its training records, inputs.data_manifest_sha256)."""
    d = (os.environ.get("N2V2_PARENT_NET") or "").strip()
    if not d:
        raise Refused("N2V2_PARENT_NET is not set: plan inloop warm-starts from a job-input parent (no default)")
    pin = _sha64(os.environ.get("N2V2_PARENT_SHA256"), "N2V2_PARENT_SHA256")
    mp, wp = os.path.join(d, "manifest.json"), os.path.join(d, "weights.pkl")
    if not (os.path.isfile(mp) and os.path.isfile(wp)):
        raise Refused("parent %s: no manifest.json + weights.pkl (the out-of-loop training has not finished?)" % d)
    with open(mp) as fh:
        m = json.load(fh)
    got = N.sha_file(wp)
    if m.get("complete") is not True:
        raise Refused("parent %s: manifest complete is %r (must be True)" % (d, m.get("complete")))
    if m.get("weights_sha256") != got:
        raise Refused("parent %s: weights sha %s != its manifest's %s" % (d, got[:16], str(m.get("weights_sha256"))[:16]))
    if got != pin:
        raise Refused("parent %s: weights sha %s != the pinned N2V2_PARENT_SHA256 %s" % (d, got[:16], pin[:16]))
    if m.get("target_norm") is None:
        raise Refused("parent %s has no target_norm: not a v2.1 net" % d)
    inp = m.get("inputs") or {}
    if not inp.get("preset"):
        raise Refused("parent %s: its manifest names no data preset label (inputs.preset)" % d)
    return dict(dir=os.path.abspath(d), dir_resolved=os.path.realpath(d), weights_sha256=got, name=m.get("name"),
                preset=inp.get("preset"), data_manifest_sha256=inp.get("data_manifest_sha256"),
                records_root=inp.get("records_root_resolved") or inp.get("records_root"), best_val=m.get("best_val"),
                best_epoch=m.get("best_epoch"), round=m.get("round"))


def _loop_nets(root):
    """{(net, net_weights_sha256, v3_net_stop_reads): [folders]} from the meta.json files of <root>/in (nn2_data_v3
    assemble writes meta['net'])"""
    out = {}
    for dp, _dn, fn in os.walk(os.path.join(root, "in")):
        if "meta.json" in fn:
            with open(os.path.join(dp, "meta.json")) as fh:
                nt = json.load(fh).get("net") or {}
            k = (nt.get("net"), nt.get("net_weights_sha256"), nt.get("v3_net_stop_reads"))
            out.setdefault(k, []).append(os.path.relpath(dp, root))
    return out


def combine_roots(ool, loop, dst, par, log=None):
    """plan inloop: ONE records root for train_in (spec NN2_RETRAIN_V2 C5 / A7: fit = train + train_loop, select = select
    + select_loop): <dst>/out = the out-of-loop records (N2V2_RECORDS_OUT), <dst>/in = the in-loop records
    (N2V2_RECORDS_LOOP), by hard links (copies where a link fails, counted).  Refused unless: the out-of-loop root holds
    only phase 'out' (no '_loop' split) and its data manifest sha == the parent's training data (the out-of-loop records
    ARE the parent's); the in-loop root holds only phase 'in' / '_loop' splits, every folder made with the pinned parent
    in the loop (meta net sha) and ONE stop-reads value; one preset label everywhere.  Idempotent: an existing dst must
    carry the same COMBINE.json sources (else refused: use a new N2V2_OUT).  Returns the record (<dst>/COMBINE.json)."""
    log = log or say
    try:
        io = V.data_inputs(ool)
        il = V.data_inputs(loop)
    except V.InputRefused as ex:
        raise Refused("combine: %s" % ex)
    if os.path.isdir(os.path.join(io["records_root_resolved"], "in")) or any(k.endswith("_loop") for k in io["per_split"]):
        raise Refused("combine: the out-of-loop root %s holds in-loop data (an 'in' folder / '_loop' split)" % ool)
    if os.path.isdir(os.path.join(il["records_root_resolved"], "out")) or \
            any(not k.endswith("_loop") for k in il["per_split"]):
        raise Refused("combine: the in-loop root %s holds out-of-loop data (an 'out' folder / a split without _loop)" % loop)
    if io["preset"] != il["preset"] or io["preset"] != par["preset"]:
        raise Refused("combine: preset labels differ: out-of-loop %s, in-loop %s, parent %s" % (
            io["preset"], il["preset"], par["preset"]))
    if par.get("data_manifest_sha256") != io["data_manifest_sha256"]:
        raise Refused("combine: the out-of-loop records %s (data sha %s) are not the parent's training data (parent "
                      "manifest inputs.data_manifest_sha256 %s)" % (ool, io["data_manifest_sha256"][:16],
                                                                     str(par.get("data_manifest_sha256"))[:16]))
    nets = _loop_nets(il["records_root_resolved"])
    bad = {k: v for k, v in nets.items() if k[1] != par["weights_sha256"]}
    if not nets or bad:
        raise Refused("combine: in-loop folders not made with the pinned parent %s in the loop: %s" % (
            par["weights_sha256"][:16], {str(k): len(v) for k, v in (bad or {"(no meta net)": []}).items()}))
    reads = sorted(set(str(k[2]) for k in nets))
    if len(reads) != 1:
        raise Refused("combine: the in-loop records mix v3_net_stop_reads values %s" % reads)
    src = dict(out=dict(root=ool, resolved=io["records_root_resolved"], data_manifest_sha256=io["data_manifest_sha256"],
                        n_records=io["n_records"], per_split=io["per_split"]),
               loop=dict(root=loop, resolved=il["records_root_resolved"], data_manifest_sha256=il["data_manifest_sha256"],
                         n_records=il["n_records"], per_split=il["per_split"], v3_net_stop_reads=reads[0],
                         n_folders=sum(len(v) for v in nets.values())),
               parent_sha256=par["weights_sha256"])
    cj = os.path.join(dst, "COMBINE.json")
    if os.path.exists(dst):
        if not os.path.exists(cj):
            raise Refused("combine: %s exists without COMBINE.json (use a new N2V2_OUT)" % dst)
        with open(cj) as fh:
            old = json.load(fh)
        if old.get("sources") != json.loads(json.dumps(src)):
            raise Refused("combine: %s was combined from other sources (%s): use a new N2V2_OUT" % (dst, cj))
        log("combine: %s exists with the same sources: reused" % dst)
        return old
    tmp = "%s.tmp.%d" % (dst, os.getpid())
    shutil.rmtree(tmp, ignore_errors=True)
    nl = nc = 0
    for ph, r in (("out", io["records_root_resolved"]), ("in", il["records_root_resolved"])):
        for dp, _dn, fn in os.walk(os.path.join(r, ph)):
            rel = os.path.relpath(dp, r)
            os.makedirs(os.path.join(tmp, rel), exist_ok=True)
            for f in fn:
                a_, b_ = os.path.join(dp, f), os.path.join(tmp, rel, f)
                try:
                    os.link(a_, b_)
                    nl += 1
                except OSError:
                    shutil.copy2(a_, b_)
                    nc += 1
    ic = V.data_inputs(tmp)
    if ic["n_records"] != io["n_records"] + il["n_records"] or \
            any(ic["per_split"].get(k) != v for d_ in (io["per_split"], il["per_split"]) for k, v in d_.items()):
        shutil.rmtree(tmp, ignore_errors=True)
        raise Refused("combine: the combined root does not hold both inputs (%s vs %s + %s)" % (
            ic["per_split"], io["per_split"], il["per_split"]))
    rec = dict(rule="plan inloop (11 Nov): fit = train + train_loop, select = select + select_loop (spec NN2_RETRAIN_V2 "
                    "C5 / A7); out-of-loop records = the parent's training data (data sha checked); in-loop records = "
                    "nn2_data_v3 with the pinned parent in the loop (meta net sha checked)",
               sources=src, combined=dict(root=dst, data_manifest_sha256=ic["data_manifest_sha256"],
                                          n_records=ic["n_records"], per_split=ic["per_split"]),
               select_rate=dict(out=V.SELECT_RATE_OUT, loop=V.SELECT_RATE_LOOP, generator="q_phi"),
               hard_links=nl, copies=nc, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    N.wjson(os.path.join(tmp, "COMBINE.json"), rec)
    os.replace(tmp, dst)
    log("combine: %d + %d records -> %s (%d hard links, %d copies); in-loop stop reads %s" % (
        io["n_records"], il["n_records"], dst, nl, nc, reads[0]))
    return rec


def combine(_a):
    """job step 1a of plan inloop (no jax): the parent check + combine_roots into N2V2_OUT/records_combined; prints
    N2V2_RECORDS=<combined root> last (the body exports it)"""
    if plan() != "inloop":
        raise Refused("combine: only plan inloop")
    par = parent_net()
    for v in ("N2V2_RECORDS_OUT", "N2V2_RECORDS_LOOP"):
        if not os.environ.get(v):
            raise Refused("%s is not set: a required job input of plan inloop" % v)
    rec = combine_roots(os.environ["N2V2_RECORDS_OUT"], os.environ["N2V2_RECORDS_LOOP"], combined_root(), par)
    say("combine: parent %s sha %s; combined data sha %s" % (par["dir"], par["weights_sha256"][:16],
                                                             rec["combined"]["data_manifest_sha256"][:16]))
    print("N2V2_RECORDS=%s" % combined_root())
    return 0


def _inloop_brief():
    """plan inloop: the parent record + COMBINE.json + what the round changes, into RUN_MANIFEST.json"""
    cj = os.path.join(combined_root(), "COMBINE.json")
    return dict(parent=parent_net(), combine=(json.load(open(cj)) if os.path.exists(cj) else None),
                changes_vs_outofloop=INLOOP_CHANGES)


def cache_root():
    return os.path.join(N.pool(), "target_cache_v2")


def models_root():
    return N.models_root()


def model_name(which):
    tag = os.environ.get("N2V2_MODEL_TAG", "")
    return N.NAME[which] + (("_" + tag) if tag else "")


def floor_json(case):
    return os.path.join(N.jroot(N.out_gen("out")), "n2v2_floor", "%s.json" % case)


def apply_floor(case):
    """every data process: the thresholds from the case's measured floor (task floorprobe), else the declared default"""
    f = V.load_floor(floor_json(case))
    if f is None:
        V.set_floor(NM.FLOOR_DEFAULT, "default %g (no floor probe for %s)" % (NM.FLOOR_DEFAULT, case))
        say("WARN floor: no measured floor for %s, default %g used (record only)" % (case, NM.FLOOR_DEFAULT))
    else:
        V.set_floor(f, "measured: %s" % floor_json(case))
    return V.thresholds()


def job_disk_need_mb():
    """the WHOLE job's pool estimate (MB): every record of both phases, the memmaps of both training rounds (fit +
    select sets, 2/3 + 1/3 of the training rungs' records), and two concurrent runs' spool"""
    out = {}
    if plan() == "inloop":                                     # no generation: warm + (maybe) fresh fit / select memmaps
        inp = check_inputs()
        n_fs = sum(v for k, v in inp["per_split"].items() if k.replace("_loop", "") in (NM.FIT_SPLIT, NM.STOP_SPLIT))
        out["memmaps_in"] = 2 * n_fs * NM.MEMMAP_MB_REC
        out["total"] = out["memmaps_in"]
        return out
    if plan() == "outofloop":                                  # no generation: the fit + select memmaps of train_out only
        inp = check_inputs()
        n_fs = sum(v for k, v in inp["per_split"].items() if k in (NM.FIT_SPLIT, NM.STOP_SPLIT))
        out["memmaps_out"] = n_fs * NM.MEMMAP_MB_REC
        out["total"] = out["memmaps_out"]
        return out
    n_rec = {}
    for ph in ("out", "in"):
        n_rec[ph] = sum(len(ladder(c)) * NM.N_WINDOWS * V.per_window(ph) for c in N.cases())
        out["records_" + ph] = n_rec[ph] * NM.REC_MB
    tr = {ph: sum((len(ladder(c)) - len([n for n in ladder(c) if n in NM.HOLDOUT_RUNGS.get(c, ())])) * NM.N_WINDOWS *
                  V.per_window(ph) for c in N.cases()) for ph in ("out", "in")}
    out["memmaps_out"] = tr["out"] * NM.MEMMAP_MB_REC
    out["memmaps_in"] = (tr["out"] + tr["in"]) * NM.MEMMAP_MB_REC
    out["spool"] = 2 * NM.SPOOL_MB_RUN
    out["total"] = sum(out.values())
    return out


def diskcheck(_a):
    """the job's free-space preflight (n2v2_body.sh step 2, BEFORE any task generates data): exit 2 (the body stops
    with 4, nothing launched) when the pool's free space is below the whole job's estimate minus what this run folder
    already holds (a requeued job keeps its records).  An OOM-type check: the only hard stop added (spec R6)."""
    import shutil as sh_
    need = job_disk_need_mb()
    held = 0.0
    for dp, _dn, fn in os.walk(N.pool()):
        for f in fn:
            try:
                held += os.path.getsize(os.path.join(dp, f)) / 1e6
            except OSError:
                pass
    du = sh_.disk_usage(N.pool())
    rec = dict(need_mb=need, held_by_this_run_mb=held, free_mb=du.free / 1e6, total_mb=du.total / 1e6,
               rule="refuse when free + held < need total", utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    N.wjson(os.path.join(N.jroot(N.out_eval()), "n2v2_disk", "job_preflight.json"), rec)
    say("disk preflight (plan %s): need %.0f GB (%s), this run holds %.0f GB, free %.0f GB" % (
        plan(), need["total"] / 1e3, ", ".join("%s %.0f" % (k, v / 1e3) for k, v in need.items() if k != "total"),
        held / 1e3, du.free / 1e9))
    if du.free / 1e6 + held < need["total"]:
        raise Refused("disk preflight: the job needs ~%.0f GB on %s, free %.0f GB + %.0f GB already held: decision for "
                      "Sanaa (LOG D3)" % (need["total"] / 1e3, N.pool(), du.free / 1e9, held / 1e3))
    return 0


def disk_check(phase, case):
    """review 6: free space on the pool before a data task.  Record only (json), EXCEPT a hard stop when the free
    space is below the task's estimate (an OOM-type preflight): rungs x 6 windows x PER_WINDOW x REC_MB + one run's
    spool.  The user quota (lfs quota) is recorded when the command exists."""
    import shutil as sh_
    import subprocess as sp_
    pw = V.per_window(phase) if phase in NM.PER_WINDOW else 0
    need = len(ladder(case)) * NM.N_WINDOWS * pw * NM.REC_MB + NM.SPOOL_MB_RUN
    du = sh_.disk_usage(N.pool())
    q = None
    try:
        q = sp_.run(["lfs", "quota", "-h", "-u", os.environ.get("USER", ""), N.pool()], capture_output=True, text=True,
                    timeout=30).stdout[-800:]
    except Exception as ex:                                   # noqa: BLE001  record only
        q = "not recorded (%s)" % type(ex).__name__
    rec = dict(phase=phase, case=case, need_mb=need, free_mb=du.free / 1e6, total_mb=du.total / 1e6, lfs_quota=q,
               rule="hard stop only when free < need", utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    N.wjson(os.path.join(N.jroot(N.out_gen(phase)), "n2v2_disk", "%s.json" % case), rec)
    say("disk %s %s: need %.0f MB, free %.0f MB" % (phase, case, need, du.free / 1e6))
    if du.free / 1e6 < need:
        raise Refused("disk: %s %s needs ~%.0f MB on %s, %.0f MB free" % (phase, case, need, N.pool(), du.free / 1e6))


def gen_marker(phase, case, Nn):
    return os.path.join(N.jroot(N.out_gen(phase)), "n2v2_gen", "%s_N%04d.json" % (case, int(Nn)))


def jdir(*p):
    return os.path.join(N.jroot(N.out_eval()), *p)


# ------------------------------------------------------------------------------------------------ gen
def install_gen_hooks(phase, net_meta):
    """v1's hook structure (n2sf.install_gen_hooks) with the v2 recorder: the recorder in the arm's scheme (nnj.scheme,
    after hfa's wiring); the macro step's start time set before every step (one window / split per step); after a
    finished run the v2 draw / targets / records (n2v2_data.write_run) and the gen marker"""
    import nnj as NJ
    H.wire_scheme()
    if getattr(NJ.scheme, "_n2v2", False):
        return
    inner = NJ.scheme

    def scheme_gen(case, **kw):
        sch = inner(case, **kw)
        g = _GEN["run"]
        if g is None:
            return sch
        if g.get("sch") is not None:
            g["extra_schemes"] += 1
            return sch
        g["sch"] = sch
        rec = V.V2Recorder(g["spool"], float(sch.fields.g), g["key"], g["t0"], g["T"], phase, parent_dt=g["dt"],
                           sch_ref=lambda: sch, probe_keep=(NM.FLOOR_PROBE_PIECES if phase == "probe" else 0))
        sch.data_recorder = rec
        g["rec"] = rec
        st0, step0 = sch.start_ramp1d, sch.step

        def start(u0, t0, dt):
            rec.step_t = float(t0)
            S_, recs = st0(u0, t0, dt)
            rec.confirm_start(S_)
            g["nsteps"] += len(recs)
            return S_, recs

        def step(S_, dt, tight=False):
            rec.step_t = float(S_["t"])
            S2, r = step0(S_, dt, tight=tight)
            rec.parent_dt = float(dt)
            rec.confirm(S_, S2, r.get("kind") == "three_step", True, dt)
            g["nsteps"] += 1
            return S2, r
        sch.start_ramp1d, sch.step = start, step
        return sch
    scheme_gen._n2v2 = True
    NJ.scheme = scheme_gen
    orig = H.one_run

    def one_run_gen(case, sname, M, Nn, mon, rel, extra):
        cend = float(case.spec["cend"])
        dt = cend * float(case.h) / int(Nn)
        g = dict(spool=os.path.join(N.pool(), "spool_v2", phase, case.name, "N%04d" % int(Nn)),
                 key="%s/%s/N%04d" % (phase, case.name, int(Nn)), nsteps=0, sch=None, rec=None, extra_schemes=0,
                 t0=float(case.t0), T=float(case.t0) + cend * float(case.h), dt=dt)
        shutil.rmtree(g["spool"], ignore_errors=True)
        os.makedirs(g["spool"])
        _GEN["run"] = g
        try:
            row, kind = orig(case, sname, M, Nn, mon, rel, extra)
        finally:
            _GEN["run"] = None
        if phase == "probe":                                   # the floor probe: no records, the floor json only
            fl = None
            if kind == "completed" and g["rec"] is not None and g["sch"] is not None:
                fl = V.floor_probe(g["sch"], g["rec"], floor_json(case.name), log=say)
            summ = dict(drawn=False, floor=fl, kind=kind)
            shutil.rmtree(g["spool"], ignore_errors=True)
            row["n2v2_probe"] = summ
            N.wjson(gen_marker(phase, case.name, Nn), dict(summ, case=case.name, N=int(Nn), phase=phase,
                                                            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
            return row, kind
        if kind == "completed" and g["rec"] is not None and g["sch"] is not None:
            info = dict(case=case.name, phase=phase, arm=extra.get("arm"), arm_id=extra.get("arm_id"), N=int(Nn),
                        dt_over_h_rk3=dt / float(case.h),
                        smooth_flux=dict((getattr(case, "sfc", None) or {}).get("install") or {},
                                         d_repr=(getattr(case, "sfc", None) or {}).get("d_repr")),
                        scheme_options={k: (v if not callable(v) else "callable")
                                        for k, v in sorted(g["sch"].o.items()) if k != "inloop_record"},
                        install_check=list(N.GEN_REC["install"]), extra_schemes=g["extra_schemes"])
            probe = probe_unroll if (os.environ.get("N2V2_UNROLL_PROBE") == "1" and not _PROBED) else None
            summ = V.write_run(g["sch"], g["rec"], records_root(),
                               os.path.join(cache_root(), phase, case.name, "N%04d" % int(Nn)), case.name, Nn, phase, dt,
                               info, net_meta, log=say, probe=probe)
            summ["drawn"] = True
        else:
            summ = dict(drawn=False, reason="run %s (nothing is drawn from a run that did not finish)" % kind)
        summ.update(extra_schemes=g["extra_schemes"], steps_seen=g["nsteps"])
        shutil.rmtree(g["spool"], ignore_errors=True)
        row["n2v2_data"] = {k: v for k, v in summ.items() if k in ("drawn", "key", "splits", "recorder", "windows")}
        N.wjson(gen_marker(phase, case.name, Nn), dict(summ, case=case.name, N=int(Nn), phase=phase, kind=kind,
                                                        err_T_rel_l2=row.get("err_T_rel_l2"), nsubfb=row.get("nsubfb"),
                                                        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        return row, kind
    H.one_run = one_run_gen


def gen_preset_ok():
    """this generator has hfa arms only for NM.GEN_PRESETS (g10p data come from nn2_data_v3)"""
    if NM.PRESET not in NM.GEN_PRESETS:
        raise Refused("gen / floorprobe: preset %s has no arm in this generator (%s); g10p records come from "
                      "experiments/S5_3d/nn2_data_v3" % (NM.PRESET, NM.GEN_PRESETS))


def stale_rows(phase, case, aid, Ns):
    """an hfa row without our marker (a kill between the two, or an older code's row) is moved aside: the rung reruns"""
    moved = []
    for Nn in Ns:
        p = H.run_path(N.out_gen(phase), aid, case, Nn)
        if os.path.exists(p) and not os.path.exists(gen_marker(phase, case, Nn)):
            os.replace(p, p[:-5] + ".no_n2v2_records.bak")
            moved.append(Nn)
    return moved


def gen(a):
    """one case's ladder: phase out = ARM_PLAIN (no net), phase in = ARM_NET with the v2 out-of-loop net in the attempt
    and in every piece; every rung's records through n2v2_data.write_run"""
    phase, case = a.phase, a.case
    gen_preset_ok()
    if phase not in ("out", "in") or case not in N.cases():
        raise Refused("gen --phase out|in --case %s" % (N.cases(),))
    net_args, net_meta, aid = [], None, N.gen_aid(NM.ARM_PLAIN, case)
    if phase == "in":
        d, sha, net_meta = N.resolve_net("out")
        net_args = ["--net", d, "--expect-sha", sha]
        aid = N.gen_aid(H.arm_id(NM.ARM_NET, sha), case)
    Ns = ladder(case)
    disk_check(phase, case)
    th = apply_floor(case)
    moved = stale_rows(phase, case, aid, Ns)
    install_gen_hooks(phase, net_meta)
    N.install_verified_flux()
    arm = NM.ARM_NET if phase == "in" else NM.ARM_PLAIN
    rc = L.main(["arms", "--out", N.out_gen(phase), "--work", N.src_work(), "--case", case, "--arm", arm] + net_args +
                N.ladder_argv(case))
    done = [Nn for Nn in Ns if os.path.exists(gen_marker(phase, case, Nn))]
    N.wjson(os.path.join(N.jroot(N.out_gen(phase)), "n2v2_gen", "%s__summary.json" % case),
            dict(case=case, phase=phase, arm=arm, arm_id=aid, ladder=Ns, rungs_with_marker=done, moved_aside=moved, rc=rc,
                 loop_net=net_meta, install_check=N.GEN_REC["install"], dry=dry(), holdout=NM.HOLDOUT_RUNGS.get(case),
                 thresholds=th,
                 utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    say("gen %s %s: rc %s, data markers %s of %s" % (phase, case, rc, done, Ns))
    return 0 if (rc == 0 and len(done) == len(Ns)) else 1


def floorprobe(a):
    """review 1a: one rung of the case (PROBE_RUNG; dry: the first toy rung) under the plain arm in its own folder
    (gen/probe: its hfa rows never shadow gen_out's), ~FLOOR_PROBE_PIECES accepted fallback pieces continued to their
    plateau -> json/.../n2v2_floor/<case>.json (read by every data task of the case).  Done when that json exists."""
    case = a.case
    gen_preset_ok()
    if case not in N.cases():
        raise Refused("floorprobe --case %s" % (N.cases(),))
    if V.load_floor(floor_json(case)) is not None:
        say("floorprobe %s: done (%s)" % (case, floor_json(case)))
        return 0
    Nn = ladder(case)[0] if dry() else NM.PROBE_RUNG[case]
    src = os.path.join(N.jroot(N.out_gen("out")), "reference", "%s.json" % case)
    F.B._copy(src, os.path.join(N.jroot(N.out_gen("probe")), "reference", "%s.json" % case))
    _LADDER[case] = [Nn]
    p_ = H.run_path(N.out_gen("probe"), N.gen_aid(NM.ARM_PLAIN, case), case, Nn)
    if os.path.exists(p_):                                     # a row without a floor json: rerun the probe
        os.replace(p_, p_[:-5] + ".no_floor.bak")
    install_gen_hooks("probe", None)
    N.install_verified_flux()
    rc = L.main(["arms", "--out", N.out_gen("probe"), "--work", N.src_work(), "--case", case, "--arm", NM.ARM_PLAIN] +
                N.ladder_argv(case))
    f = V.load_floor(floor_json(case))
    say("floorprobe %s N %d: rc %s, floor %s" % (case, Nn, rc, f))
    return 0 if f is not None else 1


# ------------------------------------------------------------------------------------------------ C5 probe (dry run)
_PROBED = []
T_PASS_PROD_S = 0.29          # the production piece-pass wall on the L40S: KH N 100 plain, ~700 s march (v1 LOG D1) for
#                               2418 piece passes (run5 arms table, 9 Nov report): an order-of-magnitude figure
N_FIT_PLANNED = 1760          # spec C4 (8 training-rung runs x 220 records)


def probe_unroll(sch, rec, slots):
    """C5 measurement on the real piece map of this run (record only): wall of one frozen-L piece map G(u) and of one
    tangent J v (central differences = 2 maps), and whether jax can differentiate the map (jax.jvp / jax.vjp of G); the
    forward-mode cost arithmetic of an m = 2 unrolled loss.  json/.../n2v2_probe/unroll_probe.json"""
    import numpy as np
    from ml3d.g7 import models as Mo
    _PROBED.append(1)
    out = dict(rule="spec NN2_RETRAIN_V2 C5", case=rec.key, ok=False)
    try:
        sl = next((s for s in slots if s["sc"].get("v2kind") == "piece"), None)
        if sl is None:
            out["note"] = "no piece record in this run"
        else:
            import jax
            c = V.D.load_ctx(os.path.join(rec.d, sl["ctx"]))
            xp, p = sch.p.xp, sch.p
            setup, G, _ = sch._onestep_ops(xp.asarray(c["u0"]), float(c["t0"]), float(c["h"]))
            setup(xp.asarray(c["Lpts"][int(c["L_final"])]))
            u = xp.asarray(c["uP"])
            v = G(u)
            float(p.norm(v))
            tg = []
            for _ in range(3):
                t0 = time.perf_counter()
                float(p.norm(G(u)))
                tg.append(time.perf_counter() - t0)
            e = 1e-5 * (1.0 + float(p.norm(u))) / max(float(p.norm(v)), 1e-300)
            t0 = time.perf_counter()
            float(p.norm((G(u + e * v) - G(u - e * v)) * (0.5 / e)))
            tj = time.perf_counter() - t0
            res = {}
            for name, fn in (("jax.jvp", lambda: jax.jvp(G, (u,), (v,))), ("jax.vjp", lambda: jax.vjp(G, u))):
                try:
                    fn()
                    res[name] = "OK (differentiable)"
                except Exception as ex:                       # noqa: BLE001  the finding itself
                    res[name] = "%s: %s" % (type(ex).__name__, str(ex).splitlines()[0][:300] if str(ex) else "")
            P = int(Mo.build("N2", NM.ARCH, 23, 5, d=3, seed=0).meta["params"])
            ratio = tj / max(float(np.median(tg)), 1e-12)
            m = 2
            per_rec = P * m * ratio * T_PASS_PROD_S
            out.update(ok=True, grid=list(np.shape(c["u0"])), t_map_s=tg, t_tangent_cd_s=tj, tangent_over_map=ratio,
                       autodiff=res, params=P, m=m, t_pass_prod_s=T_PASS_PROD_S,
                       t_pass_prod_source="v1 LOG D1 (~700 s march per KH run) / run5 arms table (2418 piece passes, KH N 100)",
                       forward_mode_per_record_epoch_s=per_rec, n_fit=N_FIT_PLANNED,
                       forward_mode_per_epoch_days=per_rec * N_FIT_PLANNED / 86400.0,
                       verdict=("unrolled training through the real piece map: reverse mode %s; forward mode needs P x m = %d "
                                "map tangents per record per epoch (~%.0f s), ~%.1f days per epoch at %d records: "
                                "infeasible on one L40S; the on-policy (DAgger-style) round is kept" % (
                                    "NOT available (" + res["jax.vjp"][:80] + ")" if not res["jax.vjp"].startswith("OK")
                                    else "traceable", P * m, per_rec, per_rec * N_FIT_PLANNED / 86400.0, N_FIT_PLANNED)))
    except Exception as ex:                                   # noqa: BLE001  record only
        out["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:400])
    N.wjson(os.path.join(N.jroot(N.out_gen("out")), "n2v2_probe", "unroll_probe.json"), out)
    say("unroll probe: %s" % (out.get("verdict") or out.get("error") or out.get("note")))


# ------------------------------------------------------------------------------------------------ train
def epochs():
    return V.env_int("N2V2_EPOCHS", 2 if dry() else NM.EPOCHS)


def train(a):
    import n2v2_train as TR
    train_xla_flags()                                          # again after the imports (an import may have re-added it)
    if a.which not in ("out", "in"):
        raise Refused("train --which out|in")
    kill = os.environ.get("N2V2_KILL_AFTER_EPOCH")
    stop_after = int(kill) if kill not in (None, "") else None
    inp = check_inputs()
    brief = inputs_brief(inp)
    say("train %s: records %s, data preset %s, data manifest sha %s" % (a.which, inp["records_root_resolved"],
                                                                        inp["preset"], inp["data_manifest_sha256"][:16]))
    logp = jdir("n2v2_train", "%s.log" % model_name(a.which))
    os.makedirs(os.path.dirname(logp), exist_ok=True)

    class Tee:
        def __init__(self, fh):
            self.fh = fh

        def write(self, s):
            sys.stdout.write(s)
            self.fh.write(s)

        def flush(self):
            sys.stdout.flush()
            self.fh.flush()
    with open(logp, "a") as fh:
        log = Tee(fh)
        try:
            if a.which == "out":
                net, m = TR.train_out(records_root(), models_root(), model_name("out"), epochs=epochs(), log=log,
                                      stop_after=stop_after, extra=dict(inputs=brief))
            else:
                if plan() == "inloop":                         # 11 Nov: the pinned job-input parent (never this job's)
                    d = parent_net()["dir"]
                else:
                    d, _sha, _m = N.resolve_net("out")
                net, m = TR.train_in(records_root(), models_root(), model_name("in"), d, epochs=epochs(), log=log,
                                     stop_after=stop_after, extra=dict(inputs=brief))
        except SystemExit as ex:
            say("train %s: refused: %s" % (a.which, ex))
            return 2
    if m is None:
        say("train %s: N2V2_KILL_AFTER_EPOCH=%s reached: exit 137 (restart test)" % (a.which, kill))
        sys.stdout.flush()
        os._exit(137)
    rec = dict(which=a.which, model=os.path.join(models_root(), model_name(a.which)), weights_sha256=m["weights_sha256"],
               best_val=m["best_val"], zero_net_val=m["zero_net_val"], best_epoch=m["best_epoch"],
               params=net.meta.get("params"), macs_per_point=m["macs_per_point"], data=m["data"],
               selection=m.get("selection"), target_norm=m.get("target_norm"), q_input=m.get("q_input"),
               filters=m.get("filters"), loss_share=m.get("loss_share"), inputs=brief, model_inputs=m.get("inputs"),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if (m.get("inputs") or {}).get("data_manifest_sha256") != brief["data_manifest_sha256"]:
        say("== WARN train %s: the model %s records data sha %s, the job's inputs are %s (an existing complete model "
            "was reused?)" % (a.which, rec["model"], (m.get("inputs") or {}).get("data_manifest_sha256"),
                              brief["data_manifest_sha256"]))
    N.wjson(jdir("n2v2_train", "%s.json" % model_name(a.which)), rec)
    say("train %s: %s sha %s (selection score on the select set is not a result; see the report)" % (
        a.which, rec["model"], m["weights_sha256"][:12]))
    return 0


# ------------------------------------------------------------------------------------------------ evalnets (C7)
def compare_nets():
    """{label: dir}: the v2 nets of this job + N2V2_COMPARE_NETS ('label=dir,label=dir': v1 out / in, nets A / B)"""
    out = {}
    for w in ("out", "in"):
        d = os.path.join(models_root(), model_name(w))
        if os.path.exists(os.path.join(d, "manifest.json")):
            out["v2_" + w] = d
    if plan() == "inloop":                                     # 11 Nov: the parent = the out-of-loop net (job input)
        out["v2_out"] = parent_net()["dir"]
    out.update(compare_nets_env())
    return out


def expected_sha(lab):
    """the expected weights sha (prefix or full) of a compared net: plan inloop pins v2_out to N2V2_PARENT_SHA256"""
    if lab == "v2_out" and plan() == "inloop":
        return parent_net()["weights_sha256"]
    return NM.COMPARE_SHA.get(lab)


def compare_nets_env():
    """N2V2_COMPARE_NETS ('label=dir,label=dir' or 'none'): a job input; 'none' / unset = no comparison nets"""
    out = {}
    v = (os.environ.get("N2V2_COMPARE_NETS") or "").strip()
    if v.lower() == "none":
        return out
    for item in [x for x in v.split(",") if x.strip()]:
        lab, d = item.split("=", 1)
        out[lab.strip()] = d.strip()
    return out


def evalnets(_a):
    import hashlib
    import numpy as np
    from ml3d.g7 import features as Fe
    from ml3d.g7 import models as Mo
    import n2v2_train as TR
    nets, info = {}, {}
    for lab, d in compare_nets().items():
        try:
            m = Mo.load_manifest(d)
            with open(os.path.join(d, "weights.pkl"), "rb") as fh:
                sha = hashlib.sha256(fh.read()).hexdigest()
            want = expected_sha(lab)
            ok = m.get("features_version") == Fe.FEATURES_VERSION and int(m.get("cin", 0)) == 23 and \
                int(m.get("cout", 0)) == 5 and m.get("consts")
            info[lab] = dict(dir=d, sha256=sha, expected_prefix=want, sha_ok=(None if want is None else sha.startswith(want)),
                             arch=m.get("arch"), params=m.get("params"), features_version=m.get("features_version"),
                             comparable=bool(ok))
            if not ok:
                continue
            net = Mo.load_net(d)
            nets[lab] = TR.net_spec_of_manifest(TR.predictor(net), m)     # its own q input and output scale
            info[lab].update(q_input=nets[lab]["q_input"], target_norm=nets[lab]["target_norm"])
        except Exception as ex:                               # noqa: BLE001  record: a missing comparison net
            info[lab] = dict(dir=d, error="%s: %s" % (type(ex).__name__, str(ex)[:300]))
    splits = [s for s in NM.SCORED_SPLITS] + [s + "_loop" for s in NM.SCORED_SPLITS]   # item 9/10: tests only
    inp = check_inputs()
    recs = list(V.iter_records(records_root(), splits))
    say("evalnets: %d nets (%s), %d records" % (len(nets), sorted(nets), len(recs)))
    res = TR.ev_tables(nets, recs, list(NM.TARGET_COLUMNS))
    res["nets"] = info
    res["inputs"] = inputs_brief(inp)
    fails = {lab: v for lab, v in info.items() if v.get("error") or not v.get("comparable") or v.get("sha_ok") is False}
    res["failed_nets"] = fails
    for lab, v in fails.items():                               # loud, never the task's rc (record only)
        say("== EVALNETS FAILURE: net %s NOT evaluated or not as expected: %s" % (lab, json.dumps(v, default=str)[:400]))
    N.wjson(jdir("n2v2_eval", "ev_tables.json"), res)
    rows = []
    for lab, cols in res["tables"].items():
        for col, groups in cols.items():
            for g, ws in groups.items():
                for wk, v in ws.items():
                    rows.append([lab, col, g, wk, v["n"], v["EV0"], v["EVm"], v["mse"], v["zero"]])
    p = jdir("n2v2_eval", "ev_tables.csv")
    with open(p + ".tmp", "w") as fh:
        fh.write("net,target_column,group(split|case|rung|third|kind[|q band]),weighting,n_records,EV0_uncentred,"
                 "EVm_centred,mse,zero_mse\n")
        for r in rows:
            fh.write(",".join("not recorded" if x is None else str(x) for x in r) + "\n")
    os.replace(p + ".tmp", p)
    say("evalnets: %d rows -> %s" % (len(rows), p))
    return 0 if nets else 1


# ------------------------------------------------------------------------------------------------ report (no jax)
def report(_a):
    """md/N2V2_REPORT.md + csv: data per case x rung x window x kind (counts, share, drops, d_tight vs d_rec), training
    (per net: records, best / zero val, epoch, selection), the EV tables (per net x column x split x case x rung)"""
    rm = json.load(open(run_manifest_path())) if os.path.exists(run_manifest_path()) else {}
    dm = rm.get("data") or {}
    lines = ["# NN2 training v2: report (spec NN2_RETRAIN_V2)", "", "Never pooled across cases.  Splits: train = fit; "
             "select = early stopping / selection (NOT a test); test_rung / test_both = the reported tests.  Data preset "
             "%s (%s)." % (dm.get("preset", "not recorded"), dm.get("preset_source", "no RUN_MANIFEST.json")), "",
             "## 0. Inputs (RUN_MANIFEST.json)", ""]
    if rm:
        pa = rm.get("paths") or {}
        lines += ["- plan: %s" % rm.get("plan"),
                  "- records: %s (resolved %s)" % (dm.get("records_root"), dm.get("records_root_resolved")),
                  "- data manifest sha256: %s (%s)" % (dm.get("data_manifest_sha256"), dm.get("data_manifest_rule")),
                  "- records per split: %s; folders %s" % (dm.get("per_split"), dm.get("n_folders")),
                  "- out / pool / models: %s / %s / %s" % (pa.get("out"), pa.get("pool"), pa.get("models")),
                  "- comparison nets: %s" % pa.get("compare_nets"), "- tree: %s" % rm.get("tree"), "",
                  "| folder (phase/split/case/rung) | records |", "|---|---|"]
        lines += ["| %s | %d |" % (k, v) for k, v in sorted((dm.get("folders") or {}).items())]
    else:
        lines.append("not recorded (no RUN_MANIFEST.json: `n2v2.py inputs` did not run)")
    lines += ["", "## 1. Data generated by this job per case x rung (plan full only)", "",
             "| phase | case | rung | held out | records | splits | share_att | gate-open att / piece | dropped att / "
             "piece | solves (cache hits) | pieces with <= 2 passes / all | d_tight vs d_rec median / max |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for phase in ("out", "in"):
        for mk in sorted(glob.glob(os.path.join(N.jroot(N.out_gen(phase)), "n2v2_gen", "*_N*.json"))):
            m = json.load(open(mk))
            if not m.get("drawn"):
                lines.append("| %s | %s | %s | | not drawn (%s) | | | | | | | |" % (phase, m.get("case"), m.get("N"),
                                                                                m.get("reason")))
                continue
            rs = m["recorder"]
            wins = [w for w in m["windows"] if "window" in w]     # the last entry is the run totals (dry run 28498041)
            dr = [sum(w["att_dropped"] for w in wins), sum(w["piece_dropped"] for w in wins)]
            lines.append("| %s | %s | %s | %s | %d | %s | %.4f | %d / %d | %d / %d | %d (%d) | %d / %d | %s / %s |" % (
                phase, m["case"], m["N"], int(m["N"]) in NM.HOLDOUT_RUNGS.get(m["case"], ()), m["drawn"],
                {k: v["n"] for k, v in m["splits"].items()}, rs["share_att"], rs["gate_open"]["att"],
                rs["gate_open"]["piece"], dr[0], dr[1], m["n_solves"], m["cache_hits"], rs["piece_npass_le2"],
                rs["n_fallback_pieces"], m.get("d_tight_vs_rec_median"), m.get("d_tight_vs_rec_max")))
    lines += ["", "Floors (task floorprobe; every threshold = a factor x the floor):"]
    for fj in sorted(glob.glob(os.path.join(N.jroot(N.out_gen("out")), "n2v2_floor", "*.json"))):
        m = json.load(open(fj))
        lines.append("- %s: floor %s over %s pieces" % (os.path.basename(fj)[:-5], m.get("floor"), m.get("n")))
    lines += ["", "## 2. Training", ""]
    for p in sorted(glob.glob(jdir("n2v2_train", "*.json"))):
        t = json.load(open(p))
        lines.append("- %s: %s, sha %s, best epoch %s (selected on the select set; its score is NOT a result); fit %s / "
                     "stop %s records; selection %s; sigma %s; excluded from fit %s" % (
                         t["which"], t["model"], t["weights_sha256"][:12], t["best_epoch"], t["data"].get("n_fit"),
                         t["data"].get("n_stop"), (t.get("selection") or {}).get("reason"),
                         (t.get("target_norm") or {}).get("sigma"), (t.get("filters") or {}).get("excluded_fit")))
        sh = t.get("loss_share") or {}
        if sh:                                                    # item 11: with every training run
            lines += ["", "Loss share per kind x clean-q band (%s):" % t["which"], "",
                      "| set | kind / q band | n | share |", "|---|---|---|---|"]
            for k_ in ("fit_zero", "fit_net", "stop_zero", "stop_net"):
                for g, v in (sh.get(k_) or {}).items():
                    lines.append("| %s | %s | %s | %s |" % (k_, g, v.get("n"), "not recorded" if v.get("share") is None
                                                           else "%.4f" % v["share"]))
            if sh.get("net_error"):
                lines.append("trained-net shares not recorded: %s" % sh["net_error"])
            lines.append("")
    lines += ["", "## 3. Explained fraction (C7 / item 10), weight_w, per net x column x test split x case x rung x kind "
              "(x third, x clean-q band); test records only (train / select are never scored)", "",
              "HEADLINE test = test_both (held-out rungs, last time third: out of rung AND out of time).  test_rung "
              "(held-out rungs, thirds 0-1) is SECONDARY: it shares its time windows with the training rungs (the flow "
              "at the same times on neighbouring rungs is close), so it is out of rung but in time.  select = early "
              "stopping / selection, NOT a test.  train = in sample.", ""]
    ep = jdir("n2v2_eval", "ev_tables.json")
    if os.path.exists(ep):
        ev = json.load(open(ep))
        if ev.get("failed_nets"):
            lines += ["**FAILED COMPARISON NETS (not evaluated or not as expected):**", ""]
            lines += ["- %s: %s" % (k, json.dumps(v, default=str)[:300]) for k, v in ev["failed_nets"].items()] + [""]
        lines.append(ev["rule"])
        lines.append("")
        lines.append("| net | column | group | n | EV0 (uncentred) | EVm (centred) |")
        lines.append("|---|---|---|---|---|---|")
        order = {"test_both": 0, "test_rung": 1, "select": 2, "train": 3}

        def gkey(g):
            sp_ = g.split("|")[0]
            return (order.get(sp_.replace("_loop", ""), 9), sp_.endswith("_loop"), g)
        for lab, cols in ev["tables"].items():
            for col, groups in cols.items():
                for g in sorted(groups, key=gkey):
                    ws = groups[g]
                    v = ws.get("weight_w") or {}
                    f = lambda x: "not recorded" if x is None else "%.3f" % x                      # noqa: E731
                    lines.append("| %s | %s | %s | %s | %s | %s |" % (lab, col, g, v.get("n"), f(v.get("EV0")),
                                                                     f(v.get("EVm"))))
        lines += ["", "Nets: " + json.dumps(ev.get("nets"), default=str)]
    else:
        lines.append("not recorded (evalnets did not finish)")
    pr = os.path.join(N.jroot(N.out_gen("out")), "n2v2_probe", "unroll_probe.json")
    if os.path.exists(pr):
        lines += ["", "## 4. Unroll probe (C5)", "", json.dumps(json.load(open(pr)), indent=1, default=str)]
    p = os.path.join(N.out_eval(), "md", "N2V2_REPORT.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    say("report: %s (%d lines)" % (p, len(lines)))
    return 0


# ------------------------------------------------------------------------------------------------ config (no jax)
def task_config(py, max_procs=8, budget=0.92, margin=2048, plan_="full"):
    me = os.path.abspath(__file__)
    Lc = lambda *x: [py, "-B", me] + [str(y) for y in x]                    # noqa: E731
    T = []
    envd = {"FOC_WALL_CONDITION": "shared GPU (n2v2 job: up to %d processes on one L40S, admitted by measured memory)"
                                  % max_procs, "LTJ_JOB": "2"}
    logd = os.path.join(N.out_eval(), "log")

    def add(tid, typ, deps, cmds, **kw):
        T.append(dict(id=tid, type=typ, deps=list(deps), cmds=cmds, env=envd, cwd=SI, exclusive=False,
                      log=os.path.join(logd, "task_%s.log" % tid.replace(":", "_")), **kw))
    if plan_ == "inloop":                                      # 11 Nov: from an EXISTING parent, on the combined records
        add("train_in", "train", [], [Lc("train", "--which", "in")])
        add("evalnets", "evalnets", ["train_in"], [Lc("evalnets")])
        add("report", "report", ["~evalnets"], [Lc("report")])
        return dict(budget=budget, margin_mib=margin, max_procs=max_procs, poll_s=5, settle_s=20, max_tries=2,
                    declared_mib=dict(DECLARED_MIB), tasks=T, job="n2v2", plan=plan_,
                    words="NN2 training v2.1 in-loop round: train_in warm from the pinned parent on out-of-loop + "
                          "in-loop records, EV tables (parent vs in-loop net), report")
    if plan_ == "outofloop":                                   # the input records only: no generation, no in-loop round
        add("train_out", "train", [], [Lc("train", "--which", "out")])
        add("evalnets", "evalnets", ["train_out"], [Lc("evalnets")])
        add("report", "report", ["~evalnets"], [Lc("report")])
        return dict(budget=budget, margin_mib=margin, max_procs=max_procs, poll_s=5, settle_s=20, max_tries=2,
                    declared_mib=dict(DECLARED_MIB), tasks=T, job="n2v2", plan=plan_,
                    words="NN2 training v2.1 out of loop on the input records (N2V2_RECORDS): training, EV tables, report")
    cs = N.cases()
    add("seed", "seed", [], [Lc("seed")])
    for c in cs:
        add("floorprobe:%s" % c, "floorprobe", ["seed"], [Lc("floorprobe", "--case", c)])
    for c in cs:
        add("gen_out:%s" % c, "gen", ["floorprobe:%s" % c], [Lc("gen", "--phase", "out", "--case", c)], gate=True)
    add("train_out", "train", ["gen_out:%s" % c for c in cs], [Lc("train", "--which", "out")])
    for c in cs:
        add("gen_in:%s" % c, "gen", ["train_out"], [Lc("gen", "--phase", "in", "--case", c)])
    add("train_in", "train", ["gen_in:%s" % c for c in cs], [Lc("train", "--which", "in")])
    add("evalnets", "evalnets", ["train_out", "~train_in"], [Lc("evalnets")])
    add("report", "report", ["~evalnets"], [Lc("report")])
    return dict(budget=budget, margin_mib=margin, max_procs=max_procs, poll_s=5, settle_s=20, max_tries=2,
                declared_mib=dict(DECLARED_MIB), tasks=T, job="n2v2", plan=plan_,
                words="NN2 training v2: data (out / on-policy), targets, training, EV tables, report")


def config(a):
    cfg = task_config(a.py, a.max_procs, a.budget, a.margin_mib, plan())
    N.wjson(a.write, cfg)
    say("config (plan %s): %d tasks -> %s" % (cfg["plan"], len(cfg["tasks"]), a.write))
    return 0


# ------------------------------------------------------------------------------------------------ speed fix A
DET_FLAG = "--xla_gpu_deterministic_ops=true"


def determinism_env():
    """N2V2_DETERMINISTIC (job input, n2v2_body.sh default 0): '0' | '1'; unset = '0' (this trainer's default)"""
    v = (os.environ.get("N2V2_DETERMINISTIC") or "0").strip()
    if v not in ("0", "1"):
        raise Refused("N2V2_DETERMINISTIC=%r: 0 | 1" % v)
    return v


def train_xla_flags():
    """the TRAINING task only (Sanaa 10 Nov, speed fix A): XLA_FLAGS without --xla_gpu_deterministic_ops=true when
    N2V2_DETERMINISTIC=0, with it when 1.  Set before jax creates its backend (XLA reads XLA_FLAGS there); refused
    when a backend already exists in this process."""
    v = determinism_env()
    jx = sys.modules.get("jax")
    if jx is not None:
        try:
            from jax._src import xla_bridge as _xb
            if getattr(_xb, "_backends", None):
                raise Refused("train: a jax backend exists before the determinism flag was set")
        except ImportError:
            pass
    fl = [x for x in (os.environ.get("XLA_FLAGS") or "").split() if x != DET_FLAG]
    if v == "1":
        fl.append(DET_FLAG)
    os.environ["XLA_FLAGS"] = " ".join(fl)
    os.environ["N2V2_DETERMINISTIC"] = v
    say("train: N2V2_DETERMINISTIC=%s -> XLA_FLAGS=%r (deterministic GPU ops %s)" % (v, os.environ["XLA_FLAGS"],
                                                                                    "ON" if v == "1" else "OFF"))
    return v


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("config", "inputs", "diskcheck", "seed", "floorprobe", "gen", "train", "evalnets",
                                    "report", "dryprep", "combine"))
    ap.add_argument("--phase", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--which", default=None)
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--write", default=None)
    ap.add_argument("--max-procs", type=int, default=8)
    ap.add_argument("--budget", type=float, default=0.92)
    ap.add_argument("--margin-mib", type=int, default=2048)
    a = ap.parse_args(argv)
    import atexit
    if a.cmd in ("floorprobe", "gen", "train", "evalnets", "dryprep"):
        atexit.register(L._tree_check_at_exit)
    L.STATE["cmd"] = a.cmd
    atexit.register(L._peak_at_exit)
    try:
        if a.cmd == "train":                                   # speed fix A: before any jax backend (L.wire on)
            train_xla_flags()
        L.wire("2")
        if dry():
            N.register_dry()
            os.environ.pop("SLURM_JOB_ID", None)
        return {"config": config, "inputs": inputs, "diskcheck": diskcheck, "seed": N.seed, "floorprobe": floorprobe, "gen": gen, "train": train, "evalnets": evalnets, "report": report,
                "dryprep": N.dryprep, "combine": combine}[a.cmd](a)
    except (Refused, L.Refused, S.Refused, F.Refused, H.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
