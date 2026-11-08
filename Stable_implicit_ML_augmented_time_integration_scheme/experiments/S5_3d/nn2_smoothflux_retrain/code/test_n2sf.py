"""test_n2sf.py -- laptop toys for the NN2 smooth-flux retrain (ONE python process, numpy only, no jax, no sims):
the task graph + its preflight, the recorder (three-step rows through data.Recorder, the piece reservoir), the window
split (no leakage, one held-out third per case), the record files read back by data.iter_passes and taken by the
trainer's own record filter (train.n2_record with SUBSTEPS on), the q_in of piece passes, the smooth install wrapper of
the data processes, the net / sha plumbing into the arms / cmp / gen command lines, the recipes against the g7port
stage scripts, seed's byte copies (run_ltj2 untouched), the report, and the stamped-tree import order.
    S5_EXPERIMENTS=<main tree>/experiments python -B test_n2sf.py"""
import glob
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp(prefix="n2sf_test_")
for k in ("N2SF_OUT", "N2SF_POOL", "N2SF_SRC_OUT", "N2SF_SRC_WORK", "N2SF_PRICE_ROOT"):
    os.environ[k] = os.path.join(TMP, k.lower())
os.environ.pop("N2SF_DRY", None)
import numpy as np  # noqa: E402
import n2sf as N  # noqa: E402
import n2sf_data as ND  # noqa: E402
from ml3d.g7 import data as D  # noqa: E402
import n2sf_names as NM  # noqa: E402

OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


# ---- stamped tree first
_first = [p for p in sys.path if os.path.isdir(os.path.join(p or ".", "integrators"))
          or os.path.isdir(os.path.join(p or ".", "ml3d"))]
check("the stamped tree is the FIRST sys.path entry holding integrators / ml3d (code dirs above it hold neither)",
      _first and os.path.realpath(_first[0]) == os.path.realpath(N.SI))
n_, bad_ = N.L.tree_check()
check("every loaded integrators / ml3d module is from the stamped tree (%d loaded, outside %s)" % (n_, bad_[:2]),
      n_ > 0 and not bad_)

# ---- task graph
cfg = N.task_config("PY")
T = {t["id"]: t for t in cfg["tasks"]}
want = ["seed", "waitdata", "train_out", "gen_in:KHr_64", "gen_in:TGVL_64", "train_in",
        "arms:KHr_64__out", "arms:KHr_64__in", "arms:TGVL_64__out", "arms:TGVL_64__in", "report"] + \
       ["cmp:%s__%s" % (c, s) for s in ("rk3", "rk4", "ark3", "ark4") for c in ("KHr_64", "TGVL_64")]
check("task ids (%d)" % len(T), sorted(T) == sorted(want))
check("deps: no plain stage in the job; waitdata <- seed; train_out <- waitdata; gen_in <- train_out; train_in <- every gen_in",
      not any(t.startswith("gen_out") or t.endswith("__plain") for t in T) and T["waitdata"]["deps"] == ["seed"]
      and T["train_out"]["deps"] == ["waitdata"]
      and T["gen_in:TGVL_64"]["deps"] == ["train_out"] and sorted(T["train_in"]["deps"]) == ["gen_in:KHr_64",
                                                                                             "gen_in:TGVL_64"])
check("deps: arms out AND in <- train_in (no JAX arms beside training); cmp <- seed + both arms FINISHED ('~'); "
      "report <- every cmp", T["arms:KHr_64__out"]["deps"] == ["train_in"] and T["arms:TGVL_64__in"]["deps"] == ["train_in"]
      and T["cmp:KHr_64__ark3"]["deps"] == ["seed", "waitdata", "~arms:KHr_64__out", "~arms:KHr_64__in"]
      and sorted(T["report"]["deps"]) == sorted("~" + t for t in T if t.startswith("cmp:")))
check("gate flag on waitdata, arms flag on the arms tasks",
      T["waitdata"].get("gate") and all(T[t].get("arms") for t in T if
                                                                         t.startswith("arms:")))
check("every command is n2sf.py <task type's entry point>", all(t["cmds"][0][2] == os.path.abspath(N.__file__) and
                                                                 t["cmds"][0][3] == t["id"].split(":")[0].split("_")[0]
                                                                 for t in T.values()))
import ltj_sched as SC  # noqa: E402
bad = SC.check_config(cfg, 46068, env={"XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
check("ltj_sched preflight accepts the config on an L40S (46068 MiB): %s" % bad, not bad)
bad95 = SC.check_config(N.task_config("PY", budget=0.95), 46068, env={"XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
check("... and refuses budget 0.95", bool(bad95))

# ---- split rule
for c in ("KHr_64", "TGVL_64"):
    sp = [ND.split_of("out", j, c) for j in range(3)]
    check("%s: exactly ONE held-out third (val), the others train; the in-loop phase -> _loop splits" % c,
          sp.count("val") == 1 and sp.count("train") == 2 and
          [ND.split_of("in", j, c) for j in range(3)] == [x + "_loop" for x in sp])
check("store rule = families.S_STORE (KH 30, TGV 45)", ND.n_dt_of("KHr_64", 100) == 3 and ND.n_dt_of("TGVL_64", 20) == 1)


# ---- the recorder on a toy run
class P:
    xp = np

    @staticmethod
    def norm(x):
        return float(np.sqrt(np.mean(np.square(x))))


class FakeSch:
    """the scheme's interface the data side uses: p, gmres_max, the two NK target solves (root = predictor + 1e-3)"""
    p = P()
    gmres_max = 50
    _last_gate_q = None

    def fixed_point_full_nk(self, S, h, u_start, tol=1e-12, maxit=12):
        return np.asarray(u_start) + 1e-3, dict(converged=True, its=2, res=1e-13)

    def onestep_full_nk(self, u0, t0, h, u_start, tol=1e-12, maxit=12):
        return np.asarray(u_start) + 1e-3, dict(converged=True, its=3, res=1e-13)


n = 6
rng = np.random.default_rng(1)


def fld():
    u = 1.0 + 0.1 * rng.standard_normal((5, n, n, n))
    u[4] += 3.0                                           # positive energy / pressure
    return u


sch = FakeSch()
spool = os.path.join(TMP, "spool")
t0, Tend, dt = 0.0, 12.0, 1.0
case = "TGVL_64"
rec = ND.GenRecorder(spool, 1.4, "out/%s/N0012" % case, t0, Tend, parent_dt=dt, sch_ref=lambda: sch)
steps = []
npiece_rows = 0
for i in range(9):                                        # 9 formula steps, t = 3 .. 11
    t = 3.0 + i
    S = {k: fld() for k in ("u", "um", "uq", "f", "fm", "fq", "Jf")}
    S["t"] = t
    rec.begin("main", fld())
    for k in (1, 2):                                      # three-step rows k >= 1 (no pass-0 rows: no replay needed)
        rec.row(dict(k=k, u=fld(), dup=0.01 * fld(), dup_prev=0.01 * fld(), kappa=np.abs(fld()[0]), rate=0.5,
                     q_in=0.5, q_unc=0.5, rho=0.5, Lfresh=1, placeholder=0, placeholder_rule="p_seed", net_on=0,
                     dx=[0.1, 0.1, 0.1]))
    rec.end(False, "rate_gt1")
    for pc in range(4):                                   # 4 halves pieces per step, 4 passes each
        sch._last_gate_q = None
        rec.sub_begin("fallback", fld(), t + 0.25 * pc, 0.5, fld())
        for k in range(4):
            if k == 2:
                sch._last_gate_q = 0.7                    # a net pass: the gate secant of _subnet_pass
            rec.sub_row(dict(k=k, u=fld(), dup=0.01 * fld(), dup_prev=(None if k == 0 else 0.01 * fld()),
                             kappa=np.abs(fld()[0]), rate=0.4 + 0.1 * k, q_unc=0.4, rho=0.4, Lfresh=1,
                             placeholder=int(k == 0), net_on=int(k == 2), dx=[0.1, 0.1, 0.1], refreshed=0))
            npiece_rows += 1
        rec.sub_end(True, "stop", fld())
    S2 = dict(S, t=t + 1, u=fld())
    rec.confirm(S, S2, False, True, dt)
    steps.append(dict(kind="three_step_substep_fallback", t_from=t, n_retry=0, n_predfb=0, attempt_rates=[]))
files = sorted(os.listdir(spool))
rows_on_disk = [f for f in files if f.startswith("row_")]
pieces_on_disk = [f for f, (p, _ff) in zip(files, rec.files)]
cands_p = [x for x in rec.cand if x["kind"] == "one"]
check("piece candidates: every pass of every piece (%d of %d rows)" % (len(cands_p), npiece_rows),
      len(cands_p) == npiece_rows)
picks = rec.piece_picks()
thirds = [D.third_of(rec.cand[p]["t_step"], t0, Tend) for p in picks]
check("piece reservoir: %d picks <= 18, <= 6 per third, every pick eligible (k >= 1, fallback)" % len(picks),
      len(picks) == 18 and max(thirds.count(j) for j in range(3)) <= 6
      and all(ND.piece_eligible(rec.cand[p]) for p in picks))
ctx_on_disk = set(f for f in files if f.startswith("ctx_"))
ctx_needed = set(rec.cand[p]["ctx_file"] for p in picks)
three_ctx = set(rec.cand[p]["ctx_file"] for p, _ in rec.files if rec.cand[p]["kind"] == "three")
check("spool bounded: piece row files = picks; ctx files = the picks' pieces + the stored three-step steps",
      len([1 for p, _ in rec.files if rec.cand[p]["kind"] == "one"]) == 18 and ctx_on_disk == ctx_needed | three_ctx)
q_rows = {(rec.cand[p]["k"]): rec.cand[p]["q_in"] for p in range(len(rec.cand)) if rec.cand[p]["kind"] == "one"}
from integrators.scheme.rhem3 import g7_q_in  # noqa: E402
check("piece q_in: no net consulted -> the rate (k 1: %.2f); net gate evaluated -> g7_q_in(gate) (k 2: %.2f)" % (
    q_rows[1], q_rows[2]), q_rows[1] == 0.5 and q_rows[2] == g7_q_in(1, 1.0, 0.7, False) and q_rows[0] == 1.0)
check("piece q_in when the gate is not evaluated (k 3): the rate", abs(q_rows[3] - 0.7) < 1e-12)

root = os.path.join(TMP, "records")
summ = ND.write_run(sch, rec, root, case, 12, "out", t0, Tend, dt, steps, dict(note="toy"), None, log=lambda *_: None)
D.set_variant("picard")
recs_tr = list(D.iter_passes("train", root, None, ND.PER_RUN, ND.KMAX, ND.SEED))
recs_va = list(D.iter_passes("val", root, None, ND.PER_RUN, ND.KMAX, ND.SEED))
check("data.iter_passes reads both split folders (train %d, val %d records)" % (len(recs_tr), len(recs_va)),
      len(recs_tr) + len(recs_va) == summ["picks_three"] + summ["picks_piece"] and recs_tr and recs_va)
check("NO leakage: every val record is in the held-out third, no train record is",
      all(r["window_third"] == ND.VAL_THIRD[case] for r in recs_va) and
      all(r["window_third"] != ND.VAL_THIRD[case] for r in recs_tr))
check("third recomputed from t_step agrees with the stored window_third",
      all(D.third_of(r["t_step"], t0, Tend) == r["window_third"] for r in recs_tr + recs_va))
check("records of both kinds, with u* (root of the step equation) and family TGV",
      {r["kind"] for r in recs_tr} == {"three", "one"} and all("ustar" in r and r["family"] == "TGV"
                                                               for r in recs_tr + recs_va))
from ml3d.g7 import train as TR  # noqa: E402
kept = [TR.n2_record(r, None, ND.KMAX, "picard")[0] for r in recs_tr]
TR.SUBSTEPS[0] = False
kept_off = [TR.n2_record(r, None, ND.KMAX, "picard")[0] for r in recs_tr]
TR.SUBSTEPS[0] = True
kept_on = [TR.n2_record(r, None, ND.KMAX, "picard")[0] for r in recs_tr]
TR.SUBSTEPS[0] = False
nP = sum(1 for r in recs_tr if r["kind"] == "one")
check("the trainer's own filter: pieces skipped with SUBSTEPS off (%d), kept with SUBSTEPS on (the declared switch)" % nP,
      kept_off.count("keep") == len(recs_tr) - nP and kept_on.count("keep") == len(recs_tr))
m = json.load(open(os.path.join(D.sdir(root, "val"), case, "N0012", "meta.json")))
check("meta: draw keys (per_run 18, kmax 6, seed 0, g7, draw rule), the split's thirds, finished",
      (m["per_run"], m["kmax"], m["seed"], m["data_rule"], m["draw_rule"]) == (18, 6, 0, "g7", D.DRAW_RULE) and
      m["window_split"]["thirds_in_split"] == [ND.VAL_THIRD[case]] and m["finished"] is True)
check("spool removed by the caller only (write_run keeps it): rows and ctx still on disk", os.path.isdir(spool))
rb = ND.rebuild_selfcheck(root, case, 12, "out")
check("the loader replay self-check runs on both split folders (record only): %s" % {k: v.get("ok") for k, v in rb.items()},
      set(rb) == {"train", "val"} and all(v.get("ok") for v in rb.values()))
check("run_done after write", ND.run_done(root, case, 12, "out") and not ND.run_done(root, case, 12, "in"))

# ---- smooth install wrapper (data processes): ltj.install_x with verify=True, recorded
calls = []
orig_x = N.L.install_x
N.L.install_x = lambda case_, jax, jnp, d, u_at, verify=True: (calls.append(verify) or dict(label="PASS", d=d,
                                                                                         rel_change_of_f=0.1))
orig_s = N.S.install_smooth_flux
try:
    N.install_verified_flux()

    class C_:
        name = "KHr_64"
    N.S.install_smooth_flux(C_(), None, None, 0.3, None, verify=False)   # sfc.apply_smooth's call (verify False)
    check("data process: sfc's install (asked verify False) runs ltj.install_x with verify=True and is recorded",
          calls == [True] and N.GEN_REC["install"][-1]["label"] == "PASS")
finally:
    N.L.install_x, N.S.install_smooth_flux = orig_x, orig_s
    N.GEN_REC["install"].clear()

# ---- net / sha plumbing
md = N.models_root()
for w, byte in (("out", b"A"), ("in", b"B")):
    d = os.path.join(md, N.NAME[w])
    os.makedirs(d)
    with open(os.path.join(d, "weights.pkl"), "wb") as fh:
        fh.write(byte * 100)
    json.dump(dict(complete=True, name=N.NAME[w], variant="picard", weights_sha256=N.sha_file(os.path.join(d, "weights.pkl")),
                   data=dict(loop=(w == "in"))), open(os.path.join(d, "manifest.json"), "w"))
got = []
orig_main = N.L.main
N.L.main = lambda argv: got.append(list(argv)) or 0


class A_:
    pass


try:
    a = A_()
    a.which, a.case = "in", "KHr_64"
    N.arms(a)
    d_in, sha_in, _ = N.resolve_net("in")
    av = got[-1]
    check("arms: ARM_NET with the IN net's folder and FULL sha, the spec ladder, window 2000",
          av[av.index("--net") + 1] == d_in and av[av.index("--expect-sha") + 1] == sha_in and len(sha_in) == 64 and
          av[av.index("--rungs") + 1] == "100,80,65,50,40,33,25,20" and av[av.index("--window-h") + 1] == "2000"
          and av[av.index("--arm") + 1] == NM.ARM_NET and NM.ARM_NET == "g10s_net"
          and av[av.index("--work") + 1] == os.environ["N2SF_SRC_WORK"])
    a.case, a.scheme = "TGVL_64", "ark3"
    got.clear()
    N.cmp(a)
    aids = [NM.ARM_PLAIN] + [NM.ARM_NET + "__w" + N.resolve_net(w)[1][:8] for w in ("out", "in")]
    check("cmp ark3: both norms, --arm-prefix = the three NEW-rule arm ids only (plain + two nets); foc.ARMS['highq'] restricted to them",
          len(got) == 2 and all(x[x.index("--arm-prefix") + 1] == ",".join(aids) for x in got) and
          [x[x.index("--norm") + 1] for x in got] == ["rel_l2", "scheme"] and tuple(N.F.ARMS["highq"]) == tuple(aids))
    a.scheme = "rk4"
    got.clear()
    N.cmp(a)
    check("cmp rk4: foc's cmp command, cold, both norms", [x[0] for x in got] == ["cmp", "cmp"] and
          all(x[x.index("--scheme") + 1] == "rk4" and x[x.index("--variant") + 1] == "cold" for x in got))
    hooks = []
    orig_h, orig_iv = N.install_gen_hooks, N.install_verified_flux
    N.install_gen_hooks = lambda phase, nm: hooks.append((phase, nm))
    N.install_verified_flux = lambda: hooks.append("verified")
    try:
        got.clear()
        a.phase, a.case = "in", "TGVL_64"
        N.gen(a)
        gv = got[-1]
        d_out, sha_out, _ = N.resolve_net("out")
        check("gen in: ARM_NET with the NEW OUT net (folder + full sha) into gen/in's OUT; hooks + verified install",
              gv[gv.index("--net") + 1] == d_out and gv[gv.index("--expect-sha") + 1] == sha_out and
              gv[gv.index("--out") + 1] == N.out_gen("in") and hooks[0][0] == "in" and
              hooks[0][1]["weights_sha256"] == sha_out and "verified" in hooks and
              gv[gv.index("--rungs") + 1] == "80,65,50,40,33,25,20")
        got.clear()
        hooks.clear()
        a.phase = "out"
        N.gen(a)
        gv = got[-1]
        check("gen out: ARM_PLAIN, no net anywhere", "--net" not in gv and gv[gv.index("--arm") + 1] == NM.ARM_PLAIN
              and hooks[0] == ("out", None))
    finally:
        N.install_gen_hooks, N.install_verified_flux = orig_h, orig_iv
finally:
    N.L.main = orig_main

# ---- recipes = the g7port stage scripts' command lines
G7 = os.path.join(N.S5, "g7port", "job")
s1 = open(os.path.join(G7, "g7port_stages.sh"), encoding="utf-8").read()
s2 = open(os.path.join(G7, "g7port_stages_2PS.sh"), encoding="utf-8").read()
ro, ri = N.recipe("out"), N.recipe("in")
opt_o = "--variant $V --arch dil2t \\\n      --train train --val val --rate-weight --per-run $PER_RUN --kmax 6 --epochs 120 --seed 0"
check("OUT recipe = g7port_stages.sh:75 (--kmax 6, Sanaa 8 Nov final)",
      opt_o in s1 and "PER_RUN=18" in s1 and ro[0] == "N2" and " ".join(ro[4:]).endswith(
          "--variant picard --arch dil2t --train train --val val --rate-weight --per-run 18 --kmax 6 --epochs 120 --seed 0"))
check("IN recipe = g7port_stages_2PS.sh:207 (N2loop --loop --after <OUT> ... --exclude-families SLABp)",
      'FF="--exclude-families $EXCLUDE_FAMILIES"' in s2 and "EXCLUDE_FAMILIES=${EXCLUDE_FAMILIES:-SLABp}" in s2 and
      "N2loop $NAME" in s2 and "--loop --after \"$OOF\" --rate-weight --per-run $PER_RUN --kmax 6 --epochs 120 --seed 0 $FF" in s2 and ri[0] == "N2loop" and
      ri[ri.index("--after") + 1] == N.model_dir("out") and "--loop" in ri and ri[-2:] == ["--exclude-families", "SLABp"]
      and ri[ri.index("--epochs") + 1] == "120" and ri[ri.index("--kmax") + 1] == "6")

# ---- seed: byte copies, run_ltj2 untouched
sj = N.jroot(os.environ["N2SF_SRC_OUT"])
for rel, obj in (("reference/KHr_64.json", dict(complete=True)), ("reference/TGVL_64.json", dict(complete=True)),
                 ("runs/g10_plain/KHr_64_N0100.json", dict(N=100)), ("runs/g10_net__w66884ca4/KHr_64_N0100.json", {}),
                 ("runs/g10_other/KHr_64_N0100.json", {}), ("runs/g10_plain/KHr_64_N0080.error.json", {}),
                 ("cmp/rk4/KHr_64__T2000/N00100.json", {}), ("ark3/KHr_64/N00100.json", {}),
                 ("cmpmatch/rk4__rel_l2/g10_plain/KHr_64_N0100.json", {}),
                 ("cmpmatch/rk4__rel_l2/g10_other/KHr_64_N0100.json", {})):
    p = os.path.join(sj, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w"))
before = {p: os.path.getmtime(p) for p in glob.glob(os.path.join(sj, "**", "*.json"), recursive=True)}
rc = N.seed()
ej = N.jroot(N.out_eval())
have = sorted(os.path.relpath(p, ej).replace("\\", "/") for p in glob.glob(os.path.join(ej, "**", "*.json"), recursive=True))
check("seed copies references (eval + both gen OUTs), the old arms' rows / matches, cmp + ARK3 caches; skips other arms "
      "and error rows: %s" % have,
      rc == 0 and "runs/g10_plain/KHr_64_N0100.json" in have and "runs/g10_other/KHr_64_N0100.json" not in have and
      "cmpmatch/rk4__rel_l2/g10_other/KHr_64_N0100.json" not in have and "cmp/rk4/KHr_64__T2000/N00100.json" in have
      and "ark3/KHr_64/N00100.json" in have and not any(x.endswith(".error.json") for x in have) and
      os.path.exists(os.path.join(N.jroot(N.out_gen("in")), "reference", "KHr_64.json")))
check("seed: run_ltj2 untouched (same files, same mtimes); a rerun is idempotent",
      before == {p: os.path.getmtime(p) for p in glob.glob(os.path.join(sj, "**", "*.json"), recursive=True)}
      and N.seed() == 0)

# ---- review M2 (a): the trainer's pass-0 replay on REAL g10 smooth-flux step sequences (run_ltj2 TGVL_64 N 65,
#      plain and netA: every step a halves fallback, skipped attempts), driven through GenRecorder with stored and
#      NON-stored steps (n_dt 3), then data.rebuild_placeholders / iter_passes as the trainer calls them
FIX = json.load(open(os.path.join(HERE, "fixtures", "ltj2_TGVL_64_N0065_steps.json")))


def drive_real(run, root_, phase, n_dt_, mixed=False):
    steps_ = run["steps"]
    t0_, dt_ = steps_[0]["t_from"] - 3 * steps_[0]["dt"], steps_[0]["dt"]
    T_ = steps_[-1]["t_from"] + dt_
    sp_ = os.path.join(TMP, "spool_real_%s_%s" % (phase, run["arm_id"]))
    rec_ = ND.GenRecorder(sp_, 1.4, "%s/TGVL_64/N0065" % phase, t0_, T_, parent_dt=dt_, sch_ref=lambda: sch)
    trace, meas = [], False
    for i, s in enumerate(steps_):
        S = {k: fld() for k in ("u", "um", "uq", "f", "fm", "fq", "Jf")}
        S["t"] = s["t_from"]
        for a in s["attempts"]:
            rec_.begin(a["attempt"], fld())
            p0 = a["crate_p_start"]
            for e in a["passes"]:
                k = int(e["k"])
                rec_.row(dict(k=k, u=fld(), dup=0.01 * fld(), dup_prev=(None if k == 0 else 0.01 * fld()),
                              kappa=np.abs(fld()[0]), rate=(min(1.0, p0) if k == 0 else e.get("q_phi")),
                              q_in=(g7_q_in(0, p0, None, False) if k == 0 else e.get("q_phi_uncapped")),
                              q_unc=(None if k == 0 else e.get("q_phi_uncapped")), Lfresh=1,
                              placeholder=int(k == 0 and not meas), placeholder_rule="p_seed",
                              net_on=int(bool(e.get("net_on"))), dx=[0.1, 0.1, 0.1],
                              ent={kk: e.get(kk) for kk in ("q_D", "q_phi", "stop", "reject") if e.get(kk) is not None}))
            e1 = [e for e in a["passes"] if int(e["k"]) == 1]
            if e1 and e1[0].get("q_D") is not None:
                meas = True
            rec_.end(False, "rate_gt1")
        for j in range(min(2, s["n_pieces"])):            # two pieces per step (passes 0..3)
            rec_.sub_begin("fallback", fld(), s["t_from"] + 0.5 * j * dt_, 0.5 * dt_, fld())
            for k in range(4):
                rec_.sub_row(dict(k=k, u=fld(), dup=0.01 * fld(), dup_prev=(None if k == 0 else 0.01 * fld()),
                                  kappa=np.abs(fld()[0]), rate=0.3, q_unc=0.3, rho=0.3, Lfresh=1,
                                  placeholder=int(k == 0), net_on=0, dx=[0.1, 0.1, 0.1], refreshed=0))
            rec_.sub_end(True, "stop", fld())
        # mixed: a g10s run can ACCEPT full steps (kind three_step, the replay's steps-trace path with crate_p_start)
        full = bool(mixed and s["attempts"] and i % 5 == 0)
        rec_.confirm(S, dict(S, t=s["t_from"] + dt_), full, i % n_dt_ == 0, dt_)
        trace.append(dict(kind="three_step", t_from=s["t_from"], g7=dict(attempts=s["attempts"])) if full else
                     dict(kind=s["kind"], t_from=s["t_from"]))
    summ_ = ND.write_run(sch, rec_, root_, "TGVL_64", 65, phase, t0_, T_, dt_, trace, dict(note="real trace"),
                         (dict(weights_sha256="x" * 64) if phase == "in" else None), log=lambda *_: None)
    return rec_, summ_


root_r = os.path.join(TMP, "records_real")
for nm, phase in (("g10_plain__TGVL_64_N0065", "out"), ("g10_net__w66884ca4__TGVL_64_N0065", "in")):
    run = FIX["runs"][nm]
    rec_r, summ_r = drive_real(run, root_r, phase, 3)
    n_att = sum(len(s["attempts"]) for s in run["steps"])
    n_skip = sum(1 for s in run["steps"] if not s["attempts"])
    n0 = sum(1 for x in rec_r.cand if x["kind"] == "three" and int(x["k"]) == 0)
    nst = sum(1 for x in rec_r.cand if x["kind"] == "three" and x.get("stored") == 0)
    check("real %s: %d attempts, %d skipped steps -> %d pass-0 candidates (%d three-step rows on non-stored steps kept "
          "as scalars only)" % (nm, n_att, n_skip, n0, nst), n0 == n_att and nst > 0)
    have = set(p for p, _f in rec_r.files)
    check("real %s: the three-step draw takes stored rows only (%d drawn)" % (nm, summ_r["picks_three"]),
          all(p in have for p in ND.draw_three(rec_r, "%s/TGVL_64/N0065" % phase, rec_r.t0, rec_r.T, phase)))
    rb_r = ND.rebuild_selfcheck(root_r, "TGVL_64", 65, phase)
    check("real %s: data.rebuild_placeholders accepts the run (both split folders): %s" % (nm, {
        k: (v.get("ok"), v.get("compared_rate"), v.get("real_events"), v.get("error")) for k, v in rb_r.items()}),
        all(v.get("ok") for v in rb_r.values()) and sum(v.get("compared_rate", 0) for v in rb_r.values()) == 2 * n_att)
    sp_ = "train" if phase == "out" else "train_loop"
    n_r = len(list(D.iter_passes(sp_, root_r, None, ND.PER_RUN, ND.KMAX, ND.SEED)))
    check("real %s: data.iter_passes loads its %s records (%d)" % (nm, sp_, n_r), n_r > 0)

# ---- g10s (v2.1): a run with ACCEPTED full steps among the fallbacks: the replay's steps-trace path (p0 compared)
root_m = os.path.join(TMP, "records_mixed")
_rec_m, _sm = drive_real(FIX["runs"]["g10_plain__TGVL_64_N0065"], root_m, "out", 3, mixed=True)
rb_m = ND.rebuild_selfcheck(root_m, "TGVL_64", 65, "out")
check("replay with accepted full steps among fallbacks (real rates, kinds toggled): %s" % {
    k: (v.get("ok"), v.get("compared_p0"), v.get("error")) for k, v in rb_m.items()},
    all(v.get("ok") for v in rb_m.values()) and all(v.get("compared_p0", 0) > 0 for v in rb_m.values()))
m_lab = json.load(open(os.path.join(D.sdir(root_m, "val"), "TGVL_64", "N0065", "meta.json")))
check("records carry the g10s rule label", m_lab["rules"] == "g7 + preset g10s (rhem3.PRESETS['g10s'])")

# ---- review M2 (b): per-run isolation of the loader -- a run whose replay raises is left out, the others load
dd_bad = os.path.join(D.sdir(root_r, "train"), "TGVL_64", "N0065")
cand_bad = D._rjson(os.path.join(dd_bad, "candidates.json.gz"))
for x in cand_bad:
    if x["kind"] == "three" and int(x["k"]) == 0:
        x["q_in"] = 0.123456                              # a pass-0 q_in the replay cannot reproduce
        break
D._wjson(os.path.join(dd_bad, "candidates.json.gz"), cand_bad, gz=True)
os.makedirs(os.path.join(D.sdir(root_r, "train"), "TGVL_64", "N0099"))
for f_ in os.listdir(os.path.join(D.sdir(root, "train"), case, "N0012")):     # a second, healthy run (the toy run)
    shutil.copy(os.path.join(D.sdir(root, "train"), case, "N0012", f_), os.path.join(D.sdir(root_r, "train"), "TGVL_64",
                                                                                     "N0099", f_))
D.REBUILD_LOG.clear()
raised = False
try:
    list(D.iter_passes("train", root_r, None, ND.PER_RUN, ND.KMAX, ND.SEED))
except ValueError:
    raised = True
orig_runs = D.runs
try:
    sk = N.isolate_runs()
    got_r = list(D.iter_passes("train", root_r, None, ND.PER_RUN, ND.KMAX, ND.SEED))
    check("isolation: unwrapped the bad run raises; wrapped it is left out with its reason, the healthy run loads "
          "(%d records, skipped %s)" % (len(got_r), [(x["label"], x["reason"][:50]) for x in sk]),
          raised and len(sk) == 1 and sk[0]["label"] == "N0065" and got_r and all(r["label"] == "N0099" for r in got_r))
finally:
    D.runs = orig_runs
    N.SKIPPED_RUNS.clear()

# ---- review M1: the model check is record only; the task passes when the manifest is complete and the sha matches
TRm = TR
orig_cli, orig_cm = TRm._cli, TRm.check_model
TRm._cli = lambda argv: 0
TRm.check_model = lambda d, v, loop, ex=None: (False, "best val is not below the zero net (toy)")
try:
    a = A_()
    a.which = "out"
    rc_t = N.train(a)
    tj = json.load(open(os.path.join(N.jroot(N.out_eval()), "n2sf_train", "out.json")))
    check("M1: a FAILed model check is recorded (label FAIL) and the task returns 0 (net usable)",
          rc_t == 0 and tj["check_label"] == "FAIL" and tj["usable"] is True)
    os.remove(os.path.join(N.model_dir("out"), "weights.pkl"))
    with open(os.path.join(N.model_dir("out"), "weights.pkl"), "wb") as fh:
        fh.write(b"tampered")
    check("M1: a weights file that is not the manifest's -> the task fails (rc 1)", N.train(a) == 1)
finally:
    TRm._cli, TRm.check_model = orig_cli, orig_cm
    N.SKIPPED_RUNS.clear()
    D.runs = orig_runs

# ---- kmax 6 (Sanaa 8 Nov, final), fallback pieces included
check("kmax: the study's 6 = the data lane's default", ND.KMAX == 6 and D.KMAX == 6)
sc_ = dict(kind="one", sub_kind="fallback", k=6)
check("kmax: a piece pass k 6 is eligible, k 7 is not, k 0 is not", ND.piece_eligible(sc_) and
      not ND.piece_eligible(dict(sc_, k=7)) and not ND.piece_eligible(dict(sc_, k=0)))
sp_k = os.path.join(TMP, "spool_k")
rec_k = ND.GenRecorder(sp_k, 1.4, "out/TGVL_64/N0020", 0.0, 3.0, parent_dt=1.0, sch_ref=lambda: sch)
rec_k.begin("main", fld())
for k in (1, 6, 7, 11):
    rec_k.row(dict(k=k, u=fld(), dup=0.01 * fld(), dup_prev=0.01 * fld(), kappa=np.abs(fld()[0]), rate=0.5, q_in=0.5, q_unc=0.5,
                   rho=0.5, Lfresh=1, placeholder=0, placeholder_rule="p_seed", net_on=0, dx=[0.1, 0.1, 0.1]))
rec_k.end(False, "rate_gt1")
rec_k.sub_begin("fallback", fld(), 0.5, 0.5, fld())
for k in range(13):
    rec_k.sub_row(dict(k=k, u=fld(), dup=0.01 * fld(), dup_prev=(None if k == 0 else 0.01 * fld()), kappa=np.abs(fld()[0]), rate=0.4,
                       q_unc=0.4, rho=0.4, Lfresh=1, placeholder=int(k == 0), net_on=0, dx=[0.1, 0.1, 0.1], refreshed=0))
rec_k.sub_end(True, "stop", fld())
S_k = {k: fld() for k in ("u", "um", "uq", "f", "fm", "fq", "Jf")}
S_k["t"] = 0.5
rec_k.confirm(S_k, dict(S_k, t=1.5), False, True, 1.0)
ks3 = sorted(int(x["k"]) for x in rec_k.cand if x["kind"] == "three")
ksp = sorted(int(x["k"]) for x in rec_k.cand if x["kind"] == "one")
check("kmax: recorder keeps attempt passes %s and piece passes up to %d (k 7+ never candidates)" % (ks3, max(ksp)),
      ks3 == [1, 6] and max(ksp) == 6 and len(ksp) == 7)
root_k = os.path.join(TMP, "records_k")
ND.write_run(sch, rec_k, root_k, "TGVL_64", 20, "out", 0.0, 3.0, 1.0, [dict(kind="three_step_substep_fallback", t_from=0.5, n_retry=0,
             n_predfb=0, attempt_rates=[])], dict(note="k"), None, log=lambda *_: None)
rk_ = list(D.iter_passes("train", root_k, None, ND.PER_RUN, ND.KMAX, ND.SEED)) + list(D.iter_passes("val", root_k, None, ND.PER_RUN, ND.KMAX, ND.SEED))
TR.SUBSTEPS[0] = True
kept_k = [TR.n2_record(r, None, ND.KMAX, "picard")[0] for r in rk_ if int(r["k"]) >= 1]
TR.SUBSTEPS[0] = False
check("kmax: records with k 1..6 load and pass the trainer's filter (%d of them)" % len(kept_k),
      len(kept_k) > 0 and all(x == "keep" for x in kept_k))
try:
    list(D.iter_passes("train", root_k, None, ND.PER_RUN, 10, ND.SEED))
    refused_k = False
except ValueError:
    refused_k = True
check("kmax: a load at another kmax (10) is refused (iter_passes), so no path can mix them silently", refused_k)

# ---- the target solve: exact J.f, tol 1e-11, restored afterwards (Sanaa 8 Nov, LOG D7)
class S_t:
    _fcache = ["fd"]
    o = {"jf": "fd"}
seen_t = {}
orig_u = D.ustar_of
def fake_u(sch_, c_, cache_, key_):
    seen_t.update(fc=sch_._fcache, jf=sch_.o["jf"], tol=D.NK_TOL)
    return "root", {}
D.ustar_of = fake_u
tol0 = D.NK_TOL
st_ = S_t()
got_t = ND.target_solve(st_, {}, {}, "k")
D.ustar_of = orig_u
check("target solve: exact J.f and tol 1e-11 during the solve, the scheme and data.NK_TOL restored after", got_t[0] == "root" and
      seen_t == dict(fc=None, jf="exact", tol=1e-11) and st_._fcache == ["fd"] and st_.o["jf"] == "fd" and D.NK_TOL == tol0 == 1e-12)

# ---- waitdata: the plain data comes from the stop-fix job
rc_w = None
try:
    N.waitdata()
except N.Refused as ex:
    rc_w = str(ex)
check("waitdata: a missing marker / row fails with the list (nothing trained on a partial set): %s" % str(rc_w)[:70],
      rc_w is not None and "incomplete" in rc_w)
for c_ in N.CASES:
    for N_ in N.ladder(c_):
        pw = N.H.run_path(N.out_gen("out"), NM.ARM_PLAIN, c_, N_)
        os.makedirs(os.path.dirname(pw), exist_ok=True)
        json.dump(dict(case=c_, N=N_, arm_id=NM.ARM_PLAIN, completed=False, status="ok"), open(pw, "w"))
        os.makedirs(os.path.dirname(N.gen_marker("out", c_, N_)), exist_ok=True)
        json.dump(dict(drawn=N_ != 20, kind="completed"), open(N.gen_marker("out", c_, N_), "w"))
check("waitdata: full ladder present -> rc 0", N.waitdata() == 0)
pw0 = N.H.run_path(N.out_gen("out"), NM.ARM_PLAIN, "KHr_64", 100)
pe0 = N.H.run_path(N.out_eval(), NM.ARM_PLAIN, "KHr_64", 100)
pr_ = json.load(open(os.path.join(N.jroot(N.out_eval()), "seed", "PLAIN_ROWS.json")))
check("waitdata: plain rows are byte copies in the eval folder (where foc.arm_rows reads), sha recorded, rungs without records "
      "listed (%d)" % pr_["n_not_drawn"], open(pw0, "rb").read() == open(pe0, "rb").read() and pr_["complete"] is True
      and pr_["n_not_drawn"] == 2 and len(pr_["items"]) == 15)
check("waitdata: idempotent", N.waitdata() == 0)
with open(pw0, "a") as fh:
    fh.write(" ")
try:
    N.waitdata()
    ow_ = False
except Exception as ex:                              # noqa: BLE001  bn.Refused
    ow_ = "other bytes" in str(ex)
check("waitdata: a differing eval copy is refused, never overwritten", ow_)
with open(pe0, "rb") as fh:
    open(pw0, "wb").write(fh.read())

# ---- report on the seeded + toy rows
import n2sf_report as RP  # noqa: E402
rr = os.path.join(ej, "runs", "g10_plain", "KHr_64_N0100.json")
json.dump(dict(case="KHr_64", N=100, arm_id="g10_plain", completed=True, err_T_rel_l2=1e-8, err_T_scheme_norm=2e-8,
               steps_detail=[dict(kind="three_step_substep_fallback", fell_back=True, attempts=[dict(passes=[
                   dict(k=0), dict(k=1, rate_tested=1.8, reject="rate_gt1")])], pieces=[dict(npass=5, rates=[0.3, 0.4])])]),
          open(rr, "w"))
rc = RP.write(N.out_eval(), [N.out_gen("out")], N.models_root(), N.NAME, root, ("KHr_64", "TGVL_64"), N.OLD_AIDS)
txt = open(os.path.join(N.out_eval(), "md", "N2SF_REPORT.md")).read()
check("report: per case x rung x arm row (plain KH N 100: 1 fallback, q1 off 1.8, 1 piece / 5 passes)",
      rc == 0 and "| KHr_64 | 100 | - | plain (old stop rule) | True | 1 | 1 | 0 | 1.8 / - |" in txt and "| 1 | 5 | 0 | 0.35 |" in txt)

# ---- the priced report's rule checks: a g10s row against rhem3.PRESETS['g10s'], an old-rule row unchanged
import foc_report as FR_  # noqa: E402
from integrators.scheme import rhem3 as R3_  # noqa: E402
GR_ = FR_.GR
check("the merged tree has the g10s arms and preset", NM.ARM_PLAIN in N.H.ARMS and NM.ARM_NET in N.H.ARMS and NM.PRESET in R3_.PRESETS)
w_ = dict(R3_.PRESETS[NM.PRESET])
s_row = dict(rule_preset=dict(name=NM.PRESET, override={}, switches_effective=dict(w_)), solve_tol="1e-12",
             floor_knobs={k: w_.get(k, v) for k, v in GR_.LOCKED_KNOBS.items()},
             scheme_options={k: (NM.PRESET if k == "preset" else w_.get(k, v)) for k, v in GR_.LOCKED_OPTS.items()})
n_orig = len(GR_.checks_of(s_row, R3_))
orig_co = GR_.checks_of
N.install_checks_preset(GR_)
try:
    check("priced report: a correct g10s row has %d false failures under the g10 locks and 0 under the wrapper" % n_orig,
          n_orig > 0 and GR_.checks_of(s_row, R3_) == [])
    bad_r = json.loads(json.dumps(s_row))
    bad_r["floor_knobs"]["newton_tol"] = 1e-9
    bad_r["scheme_options"]["preset"] = "g10"
    out_b = GR_.checks_of(bad_r, R3_)
    check("priced report: a real rule error of a g10s row is still reported: %s" % out_b,
          len(out_b) == 2 and any("newton_tol" in x for x in out_b) and any("option preset" in x for x in out_b))
    w0 = dict(R3_.PRESETS["g10"])
    old_r = dict(rule_preset=dict(name="g10", override={}, switches_effective=dict(w0)), solve_tol="1e-12",
                 floor_knobs=dict(GR_.LOCKED_KNOBS), scheme_options=dict(GR_.LOCKED_OPTS))
    check("priced report: an old-rule g10 row goes to the original check (0 failures)", GR_.checks_of(old_r, R3_) == [] and
          orig_co(old_r, R3_) == [])
finally:
    GR_.checks_of = orig_co

# ---- report labels + the triple check on a tree of REAL run_ltj2 rows (renamed folders: the row shape is what is tested)
rr2 = os.path.join(ej, "runs", NM.ARM_PLAIN, "KHr_64_N0100.json")
os.makedirs(os.path.dirname(rr2), exist_ok=True)
json.dump(dict(json.load(open(rr)), arm_id=NM.ARM_PLAIN), open(rr2, "w"))
RP.write(N.out_eval(), [N.out_gen("out")], N.models_root(), N.NAME, root, ("KHr_64", "TGVL_64"), N.OLD_AIDS)
txt = open(os.path.join(N.out_eval(), "md", "N2SF_REPORT.md")).read()
check("report: the new-rule plain row is beside the old-rule one, labelled in words", "| plain (new stop rule) |" in txt
      and "| plain (old stop rule) |" in txt)
import n2sf_triplecheck as TC  # noqa: E402
tw = os.path.join(TMP, "tc")
real_dir = os.path.join(os.path.dirname(os.path.dirname(HERE)), "..", "..", "..", "..", "ltj2_records")
real = sorted(glob.glob(os.path.join(real_dir, "*.json")))
if real:
    for f_ in real:
        arm_ = NM.ARM_NET + "__w66884ca4" if "net" in os.path.basename(f_) else NM.ARM_PLAIN
        dst = os.path.join(tw, "C", "out", "json", TC.CAMP, "runs", arm_, "TGVL_64_N0065.json")
        os.makedirs(os.path.dirname(dst))
        r_ = json.load(open(f_))
        r_["rule_preset"] = dict(r_["rule_preset"], name=NM.PRESET)
        r_["steps_detail"] = r_["steps_detail"][:8]
        json.dump(r_, open(dst, "w"))
os.makedirs(os.path.join(tw, "C", "pool", "records"), exist_ok=True)
shutil.copytree(root, os.path.join(tw, "C", "pool", "records"), dirs_exist_ok=True)
TC.ROWS.clear()
rc_tc = TC.main([tw])
byq = {}
for q_, f_, v_, y_ in TC.ROWS:
    byq.setdefault(q_, []).append((f_, v_, y_))
check("triple check runs on a toy tree without crashing, attempt and piece records counted separately (rows %d)" % len(TC.ROWS),
      rc_tc == 0 and "attempt records [train]" in byq and "piece records [train]" in byq
      and byq["attempt records [train]"][0][2] == "yes")
check("triple check: a missing train record is a 'no', not a crash",
      any(y_ == "no" for _f, _v, y_ in byq.get("training task record [out]", [("", "", "yes")])))
if real:
    nn_ = {f_.split("/")[0]: y_ for f_, _v, y_ in byq["n_NN (net > 0, plain = 0)"]}
    check("triple check on the REAL row shape: n_NN yes for net, plain row counters read; ledgers, norms, steps_detail seen",
          nn_.get(NM.ARM_NET + "__w66884ca4") == "yes" and all(y_ == "yes" for _f, _v, y_ in byq["ledger"])
          and all(y_ == "yes" for _f, _v, y_ in byq["err_T_scheme_norm"]) and all(y_ == "yes" for _f, _v, y_ in byq["per-piece ledgers"]))
else:
    print("SKIP triple check on the real row shape: %s not found" % real_dir)

shutil.rmtree(TMP, ignore_errors=True)
n_bad = sum(1 for _n, v in OK if not v)
print("ALL OK (%d checks)" % len(OK) if not n_bad else "%d FAILED of %d" % (n_bad, len(OK)))
sys.exit(1 if n_bad else 0)
