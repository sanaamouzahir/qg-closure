"""d1_job.py -- job D1 (TO_LANE_032, 30 Nov 2026): records for four more 3-D cases, in order of value
    KHk0p048_64, TGVk0p4_64, TGC_64, KHk0p024_64
with the EXISTING scripts and their settings (the settings that made the FIT5 records), imported, never edited:
bn_select / v2_stageb (which steps, which passes, the twin = bn_lock_run lock6, the exact targets), v2_job (phase code,
packing, byte budget), bn_aprime / bn_census / bn_census_join (the census of TGC_64), j4_prep8 + t2_prep (the prepared
memmaps), j4_cf (the LIN5 score of the smoke records, in d1_score.py), j4_data.seed_index (the merged record index).
Everything is written under NIGHT/<sub> (default NIGHT/d1); nothing existing on ORCD is written, moved or deleted.

Rulings of TO_LANE_033 built in: all four cases at HALF the FIT quotas (settings of the D1 config; every census rung
kept); V2_GEN_FREE_GB = the disk budget of D1 (min(180 GB, free - 150 GB)), absolute, enforced by v2_budget's byte cap,
one quarter of the generation part per case (a dropped case leaves its share unused); the census of TGC_64 runs while
the other cases generate when the card and host memory rules allow it; the count table is written after the smoke and
after every case.

Phases (each resumable; markers in NIGHT/d1/done).  `all` runs stage, smoke, select, gen, index, prep, merge, report:
  stage       inputs/: the D1 config (bn_config_khk.json + case roots of the new cases + the halved quota settings + the
              'd1' block) and its sha; census_base_steps.csv = the census rows of the cases that have one (KH from
              khk6_1, TGVk0p4_64 from arm A), split set to FIT (a quota label), the original label kept in the new
              column split_orig; shas of every input; config_differences.json.
              Checks (rc 2): config == build_config; bn_config_khk.json differs from bn_config_v2.json only by the
              block 'khk'; twin lock6 / no NN1; the lock code by sha; case inputs present
  smoke       ONE rung of KHk0p048_64, a few selected steps, through selection -> generation -> index -> prep (first and
              later) -> d1_score, in smoke/.  Gating (smoke/identity.json, rc 5): the prep csv columns equal those of
              run_2/prep/<case>.csv; the k of every first / later record equals the pass bn_select picks from the census
              row (first gate-open pass with >= 2 floors); r of LIN5 finite on every record.  Reported: median r, share
              r >= 1; report/smoke_record_counts_by_iter_k_band.csv
  select      inputs/census_v2_steps.csv (base rows + TGC_64's rows once its census is complete) -> v2_job B_select with
              the halved quotas; report/selection_first_k.csv (planned first gate-open records by k) and the size check
  gen         v2_job B_smoke semantics (run_bsmoke/, TGC_64 not among its candidates) -> packing caps; the 3-step run of
              TGC_64, then its census as a second pool beside the generation (or after it when the card is too small);
              v2_job.pack on run/data_d1, tasks ordered by the value of their case; then TGC_64 is selected and
              generated.  KH children start through `bn_khk.py entry`, TGC_64 children through d1_entry.py
  census_tgc  (inside gen, or alone) TGC_64 only: plain lock6 HERM at the TGV census + eval rungs through bn_lock_run
              (d1_entry.py: TGC_64 routed to hl_driver.run in memory), scalars joined, tables in the A' format.  Any
              failure DROPS TGC_64 (recorded); the other cases go on
  index       v2_stageb.index on run/data_d1 (record_index.csv, quotas, C9, C10) + the precision audit
  prep        per case: j4_prep8.py --which first / later -> prep/<which>/<case>/, then t2_prep.py case (unchanged); the
              count table is rewritten each time a case is finished
  merge       index/record_index_d1.csv (new rows) and record_index_merged.csv (arm A's rows unchanged and first);
              j4_data.seed_index gives every old record the same index from the merged file (checked, rc 6)
  report      report/: record counts per case x iteration x set x k-bin x band (FROM_LANE_034's columns), the share of
              first gate-open records at k >= 3, the stored counters of every step, walls.  Raw numbers only
  dry         the plan, the config block, the size check and the commands printed; nothing launched, nothing written
    python -B d1_job.py <phase|all|dry|config> --night NIGHT [--sub d1] [--smoke-only]
Exit: 0 ok; 2 refused (stage); 4 a step failed for every case; 5 smoke gate; 6 a check failed / no V2_GEN_FREE_GB;
8 stopped by the byte budget (the job resumes when resubmitted with a larger budget)."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
V2 = os.path.join(S5, "v2_trainer_20261122")
J4 = os.path.join(S5, "hermes_j4_20261130")
T2 = os.path.join(S5, "test2_net_first_gate_20261125")
PY = sys.executable
ENTRY = os.path.join(CODE, "d1_entry.py")
SCORE = os.path.join(CODE, "d1_score.py")

SCR = "/orcd/scratch/orcd/010/sanaamz"
TGC = "TGC_64"
ORDER = ("KHk0p048_64", "TGVk0p4_64", TGC, "KHk0p024_64")          # TO_LANE_032 rule e: most valuable first
KHK_SHA = "987d7a82e1e4ec674ac23beded3d30405a16a7038bb34b710177c462cb6f83c3"   # bn_config_khk.json at commit 4a395840
PHASES = ("stage", "smoke", "census_tgc", "select", "gen", "index", "prep", "merge", "report")
ALL_ORDER = ("stage", "smoke", "select", "gen", "index", "prep", "merge", "report")   # census_tgc runs inside gen
WHICH = ("first", "later")
RC_REFUSED, RC_FAILED, RC_SMOKE, RC_CHECK, RC_BUDGET = 2, 4, 5, 6, 8
POLL_S = 5.0


def default_paths(night):
    return dict(arma=SCR + "/v2_trainer/armA", khk=SCR + "/inloop1/khk6_1", aprime=SCR + "/inloop1/benign_v1/aprime_1",
                tgc=SCR + "/hermlocked3d/run_1", ref_prep=SCR + "/test2_net_first_gate/run_2/prep",
                lin_cf=night.rstrip("/") + "/j4a/cf")


def say(m):
    print("[d1 %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def rjson(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def sha_file(p):
    if not (p and os.path.isfile(p)):
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def header_of(p):
    with open(p, newline="") as fh:
        return next(csv.reader(fh))


def write_csv(p, rows, cols):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(t, p)


# ------------------------------------------------------------------------------------------------ existing modules
_M = {}


def mods():
    """the existing modules, imported once (their own sys.path set-up); v2_job.gen_cmd is wrapped IN THIS PROCESS so
    that the children of the new KH cases start through `bn_khk.py entry` and TGC_64's through d1_entry.py"""
    if _M:
        return _M["ns"]
    for d in (V2, BNV, J4, T2, CODE):
        if d not in sys.path:
            sys.path.insert(1, d)
    import v2_job as VJ
    import v2_stageb as B
    import v2_budget as VB
    import bn_aprime as BA
    import bn_census as BN
    import bn_census_join as BJ
    import bn_lock_run as BL
    import bn_khk as BK
    ns = argparse.Namespace(VJ=VJ, B=B, VB=VB, BA=BA, BN=BN, BJ=BJ, BL=BL, BK=BK)
    if not getattr(VJ.gen_cmd, "_d1", False):
        g0 = VJ.gen_cmd

        def gen_cmd(a, case, rung, data, rnd=0, net=None, cn=None, sel=None):
            return child_cmd(g0(a, case, rung, data, rnd, net, cn, sel), case)
        gen_cmd._d1, gen_cmd._orig = True, g0
        VJ.gen_cmd = gen_cmd
    _M["ns"] = ns
    return ns


def kh_new():
    return [lab for lab, _k in mods().BK.new_cases()]


def child_cmd(cmd, case):
    """[PY, -B, SCRIPT, args...] as the case's children must be started: the new KH labels through `bn_khk.py entry`
    (cs_case registration in memory, as job khk6 ran them), TGC_64 through d1_entry.py, every other case unchanged"""
    if case in kh_new():
        return mods().BK.wrap(cmd)
    if case == TGC:
        assert cmd[1] == "-B" and cmd[2].endswith(".py"), cmd
        return [cmd[0], "-B", ENTRY] + list(cmd[2:])
    return list(cmd)


# ------------------------------------------------------------------------------------------------ config
def build_config(paths):
    """bn_config_khk.json (as parsed, sha checked) + a_prime.case_roots of the cases it does not hold + the 'd1' block.
    Every other key keeps its value: gate, classes, quotas, stage_b seed, stage_c, checks are those of arm A / khk6."""
    src = os.path.join(BNV, "bn_config_khk.json")
    got = sha_file(src)
    if got != KHK_SHA:
        raise SystemExit("d1: bn_config_khk.json sha %s != %s (commit 4a395840)" % (got, KHK_SHA))
    c = json.load(open(src))
    khk, tgc = paths["khk"], paths["tgc"]
    add = {}
    for lab in ("KHk0p048_64", "KHk0p024_64"):
        add[lab] = dict(path="cs", LTJ_CASE_ROOT=khk + "/cases", G10P_SRC_OUT=khk + "/ref_out",
                        G10P_SRC_WORK=khk + "/ref_work", HL_PRICE_TABLE=khk + "/tables/%s__main.json" % lab)
    add[TGC] = dict(path="wp (hl_driver CASES7, new=True: ltj job 'hl' from LTJ_CASE_ROOT)", LTJ_CASE_ROOT=tgc + "/cases",
                    G10P_SRC_OUT=tgc + "/ref_out", G10P_SRC_WORK=tgc + "/ref_work",
                    HL_PRICE_TABLE=tgc + "/inputs/v2/TGC_64.json")
    roots = c["a_prime"]["case_roots"]
    for lab, r in add.items():
        if lab in roots and roots[lab] != r:
            raise SystemExit("d1: %s already has other case roots in bn_config_khk.json" % lab)
        roots[lab] = r
    kh = {x["case"]: x["kappa0"] for x in c["khk"]["cases"]}
    # TO_LANE_033 section 1: all four cases at HALF the FIT quotas, as settings of this config (no code change)
    fq = c["quotas"]["fit_per_case_per_round"]
    full = dict(fit_per_case_per_round=dict(fq, E=E_QUOTA_FULL),
                min_distinct_steps_per_cell=int(c["stage_b"]["min_distinct_steps_per_cell"]))
    for k in list(fq):
        fq[k] = half(fq[k])
    c["stage_b"]["min_distinct_steps_per_cell"] = half(full["min_distinct_steps_per_cell"])
    c["d1"] = dict(
        _doc=("Job D1 (TO_LANE_032, 30 Nov 2026): Stage B records + prepared memmaps for four more cases, with the "
              "settings of arm A / J4a (this file = bn_config_khk.json + the case roots of KHk0p048_64, KHk0p024_64, "
              "TGC_64 + this block).  The role of the new cases (fit or held out) is NOT decided: the census copy "
              "carries split FIT only so that the FIT quotas apply; the original label is kept in split_orig."),
        base_config="bn_config_khk.json", base_config_sha256=KHK_SHA,
        cases=[dict(case="KHk0p048_64", flow="KH", kappa0=kh["KHk0p048_64"], census="khk6", entry="bn_khk"),
               dict(case="TGVk0p4_64", flow="TGV", kappa0=0.4, census="armA", entry="plain"),
               dict(case=TGC, flow="TGV", kappa0=1.242, census="d1", entry="d1_entry"),
               dict(case="KHk0p024_64", flow="KH", kappa0=kh["KHk0p024_64"], census="khk6", entry="bn_khk")],
        census_csv=dict(khk6=khk + "/census/steps.csv", armA=paths["arma"] + "/census_v2_steps.csv"),
        census_runs=dict(khk6=khk + "/runs", armA=paths["aprime"] + "/runs", d1="<NIGHT>/d1/census_tgc/runs"),
        split_label="FIT",
        quota=dict(factor=0.5, full=full, fit_per_case_per_round=dict(fq, E=half(E_QUOTA_FULL)),
                   min_distinct_steps_per_cell=c["stage_b"]["min_distinct_steps_per_cell"], E_quota=half(E_QUOTA_FULL),
                   _doc="TO_LANE_033 section 1: half the FIT quotas, every census rung kept.  bn_select draws per (case, "
                        "class) cell, pooled over the rungs: steps needed = max(ceil(quota / 2 records per step), "
                        "min_distinct_steps_per_cell) = 100 at full quota for every class.  Halved here: the quotas "
                        "(quotas.fit_per_case_per_round M / S / L of this file; the E quota is v2_stageb's module "
                        "constant E_QUOTA = 150, set to E_quota IN MEMORY for the selection) and "
                        "stage_b.min_distinct_steps_per_cell (100 -> 50), each rounded up.  The halved draw is the "
                        "first half of the full draw of every cell (same seed, same order).  The SELECT-tail quota "
                        "(quotas.select, 17 records per case and class) is not a FIT quota and is unchanged."),
        size=dict(rec_mb=52.4, step_mb=94.4, prep_mb=30.4, source="FROM_LANE_035: file sizes in armA/data_r0 (record "
                  "npz 52.4 MB, step npz 94.4 MB) and 30.4 MB of prepared memmaps per record (64^3 x 116 bytes)"),
        budget=dict(n_shares=4, reserve_gb_per_case=12.0, reserve_other_gb=5.0,
                    _doc="TO_LANE_033 section 1: V2_GEN_FREE_GB = the disk budget of D1 in GB = min(180, free - 150), "
                         "ABSOLUTE (it includes what D1 already wrote).  Reserve = reserve_gb_per_case x 4 (prepared "
                         "memmaps, written after generation) + reserve_other_gb (smoke, census, logs); D1_RESERVE_GB "
                         "overrides it.  Generation may write (budget - reserve) x cases / 4 under run/data*: a case "
                         "that is dropped or not selected yet leaves its share unused (section 2 point 6).  The cap is "
                         "enforced by v2_budget (V2_GEN_MARGIN_GB is computed by the job for it)"),
        tgc=dict(census_nproc_shared=3, gen_nproc_min_shared=3,
                 case=TGC, root=tgc, setup=tgc + "/cases/TGC_64/setup.json", kappa0=1.242, split_label="NEW",
                 smoke_max_steps=int(c["a_prime"]["smoke"]["max_steps"]), smoke_mf="0.085",
                 kappa0_doc="setup.json 'kappa0' (ljc's calibrated value; the law is kappa0 T^3, as every other case); "
                            "checked at stage, a different value drops TGC_64"),
        smoke=dict(case="KHk0p048_64", max_march_steps=80,
                   rule="the smallest census rung of the case on which the selected steps with n < max_march_steps "
                        "hold a first and a later record in both step sets (n % 5 != 0, n % 5 == 0); the steps up to "
                        "the first n that gives all four"),
        prep=dict(per_card=3, mem_fraction="0.25", max_gb_per_case=15.0,
                  _doc="per_card / mem_fraction: t2_run.py's --prep-per-card 3 --prep-mf 0.25 (Test 2, the logged "
                       "practice); max_gb_per_case: j4_prep8's size limit on first + later of one case (J4a: 20 for "
                       "673 records at full quota; half quota ~ 10 GB)"),
        gen=dict(nproc_max=9),
        arma_record_index=paths["arma"] + "/data_r0/record_index.csv", arma_data=paths["arma"] + "/data_r0",
        ref_prep=paths["ref_prep"], lin_cf=paths["lin_cf"])
    return c


E_QUOTA_FULL = 150                  # v2_stageb.E_QUOTA (ruling 17), checked against the module at stage


def half(q):
    """half of a quota, rounded up (TO_LANE_033 section 1)"""
    return -(-int(q) // 2)


def config_diff(a, b, path=""):
    """every key path in which two configs differ: [(path, value in a, value in b)] ('<absent>' where missing)"""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append((path + k, "<absent>", b[k]))
            elif k not in b:
                out.append((path + k, a[k], "<absent>"))
            else:
                out += config_diff(a[k], b[k], path + k + ".")
        return out
    return [] if a == b else [(path.rstrip("."), a, b)]


D1_DIFF_OK = ("a_prime.case_roots.KHk0p048_64", "a_prime.case_roots.KHk0p024_64", "a_prime.case_roots.TGC_64", "d1",
              "quotas.fit_per_case_per_round.M", "quotas.fit_per_case_per_round.S", "quotas.fit_per_case_per_round.L",
              "stage_b.min_distinct_steps_per_cell")


def config_checks(cfg):
    """TO_LANE_033 point 1: (ok, record).  bn_config_khk.json (the census config of the KH cases) against
    bn_config_v2.json (the census config of arm A / stage A'): every differing key with both values -- the only
    difference allowed is the added block 'khk' (no scheme key).  The D1 config against bn_config_khk.json: only the
    keys of D1_DIFF_OK (case roots, the d1 block, the halved quota settings)"""
    v2 = json.load(open(os.path.join(BNV, "bn_config_v2.json")))
    khk = json.load(open(os.path.join(BNV, "bn_config_khk.json")))
    d_kv = config_diff(v2, khk)
    d_dk = config_diff(khk, {k: v for k, v in cfg.items() if k not in ("_path", "_sha256")})
    bad_kv = [p for p, _a, _b in d_kv if p != "khk"]
    bad_dk = [p for p, _a, _b in d_dk if p not in D1_DIFF_OK]
    short = lambda v: v if not isinstance(v, (dict, list)) else "<%s, %d entries>" % (type(v).__name__, len(v))     # noqa: E731
    return (not bad_kv and not bad_dk), dict(
        khk_vs_v2=[dict(key=p, bn_config_v2=short(a), bn_config_khk=short(b)) for p, a, b in d_kv], khk_vs_v2_not_allowed=bad_kv,
        d1_vs_khk=[dict(key=p, bn_config_khk=short(a), d1_config=short(b)) for p, a, b in d_dk], d1_vs_khk_not_allowed=bad_dk,
        bn_config_v2_sha256=sha_file(os.path.join(BNV, "bn_config_v2.json")), bn_config_khk_sha256=KHK_SHA)


class quota_setting(object):
    """v2_stageb.E_QUOTA (a module constant, not a config key) set to the D1 config's value for a selection, in this
    process, and restored"""

    def __init__(self, X):
        self.v = int(X.d1()["quota"]["E_quota"])

    def __enter__(self):
        B = mods().B
        self.old = B.E_QUOTA
        B.E_QUOTA = self.v

    def __exit__(self, *a):
        mods().B.E_QUOTA = self.old


def config_text(c):
    return json.dumps(c, indent=1)


def load_cfg(p):
    raw = open(p, "rb").read()
    cfg = json.loads(raw.decode())
    cfg["_path"], cfg["_sha256"] = p, hashlib.sha256(raw).hexdigest()
    return cfg


class Ctx(object):
    def __init__(self, night, sub="d1", paths=None):
        self.night = night
        self.D = os.path.join(night, sub)
        self.paths = dict(default_paths(night), **(paths or {}))
        self.cfgp = os.path.join(self.D, "inputs", "d1_config.json")
        self.run = os.path.join(self.D, "run")
        self.data = os.path.join(self.run, "data_d1")
        self.sel = os.path.join(self.run, "sel")
        self._cfg = None

    @property
    def cfg(self):
        if self._cfg is None:
            self._cfg = load_cfg(self.cfgp)
        return self._cfg

    def d1(self):
        return self.cfg["d1"]

    def p(self, *a):
        return os.path.join(self.D, *a)

    def ns(self, run=None):
        """the argparse namespace v2_job's phase() / pack() / gen_cmd() read"""
        run = run or self.run
        return argparse.Namespace(config=self.cfgp, run=run, census=os.path.join(run, "census_v2_steps.csv"), arm="A",
                                  out_dl=os.path.join(run, "deliver"), cn_json=None, data_from=None, epochs="2,1,1", K=8,
                                  until="D")


def marker(X, name):
    return X.p("done", name + ".json")


def done(X, name):
    return (rjson(marker(X, name)) or {}).get("ok") is True


def mark(X, name, rec, ok=True):
    wjson(marker(X, name), dict(rec, ok=bool(ok), t=time.strftime("%Y-%m-%d %H:%M:%S"), job=os.environ.get("SLURM_JOB_ID"),
                                segment=os.environ.get("SLURM_RESTART_COUNT", "0")))


def case_rows(X):
    return list(X.d1()["cases"])


def case_info(X, case):
    return next(c for c in case_rows(X) if c["case"] == case)


# ------------------------------------------------------------------------------------------------ host memory rule
def child_rss(X=None):
    """the largest host memory of a child of this process so far (bytes; 0 where not measurable), kept across requeues"""
    try:
        import resource
        v = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) * 1024
    except (ImportError, ValueError, OSError):
        v = 0
    if X is None:
        return v
    p = X.p("done", "rss.json")
    old = int((rjson(p, {}) or {}).get("rss_children_max_bytes") or 0)
    if v > old:
        wjson(p, dict(rss_children_max_bytes=v, t=time.strftime("%F %T"),
                      note="resource.getrusage(RUSAGE_CHILDREN).ru_maxrss x 1024 of the driver"))
    return max(v, old)


def host_n(n, rss):
    """TO_LANE_016 item 1 (j4_drv.host_cap, imported): the largest n' <= n with n' x rss x 1.2 + 8 GB <= the job's
    memory (SLURM_MEM_PER_NODE); no RAM copy in this job"""
    mods()
    import j4_drv as DR
    return DR.host_cap(int(n), 0, int(rss or 0))


# ------------------------------------------------------------------------------------------------ census copy
def relabel(rows, label):
    """the census rows with split -> label; the original label kept in split_orig (a new last column)"""
    out = []
    for r in rows:
        o = dict(r)
        o["split_orig"] = r.get("split_orig") or r["split"]
        o["split"] = label
        out.append(o)
    return out


def census_cols():
    return list(mods().BN.STEP_COLS) + ["split_orig"]


def base_census(X):
    """the rows of the D1 cases that have a census (khk6_1 / arm A), relabelled; (rows, info per case)"""
    d1 = X.d1()
    cache, rows, info = {}, [], {}
    for c in case_rows(X):
        src = d1["census_csv"].get(c["census"])
        if src is None:
            continue
        if src not in cache:
            cache[src] = (header_of(src), read_csv(src))
        hd, allr = cache[src]
        rs = [r for r in allr if r["case"] == c["case"]]
        info[c["case"]] = dict(source=src, rows=len(rs), split_orig=sorted({r["split"] for r in rs}),
                               rungs=sorted({int(r["rung"]) for r in rs}), header_ok=(list(hd) == list(mods().BN.STEP_COLS)),
                               flow=sorted({r["flow"] for r in rs}), kappa0=sorted({r["kappa0"] for r in rs}))
        rows += relabel(rs, d1["split_label"])
    return rows, info


def write_once(p, text):
    """write text to p; if p exists its content must be identical (-> 'kept'), else SystemExit (never overwritten)"""
    if os.path.exists(p):
        if open(p, newline="").read() != text:
            raise SystemExit("d1: %s exists with other content (never overwritten): STOP" % p)
        return "kept"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp.%d" % os.getpid(), "w", newline="") as fh:
        fh.write(text)
    os.replace(p + ".tmp.%d" % os.getpid(), p)
    return "written"


def csv_text(rows, cols):
    import io
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(cols), extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return s.getvalue()


# ------------------------------------------------------------------------------------------------ stage
def stage(X):
    M = mods()
    os.makedirs(X.p("inputs"), exist_ok=True)
    os.makedirs(X.p("log"), exist_ok=True)
    cfg_new = build_config(X.paths)
    how = write_once(X.cfgp, config_text(cfg_new))
    write_once(X.cfgp + ".sha256", "%s  d1_config.json\n" % sha_file(X.cfgp))
    X._cfg = None
    cfg, d1 = X.cfg, X.d1()
    import j4_common as JC
    sealed = [c["case"] for c in case_rows(X) if JC.is_sealed(c["case"])]
    okc, why = M.BL.check_config(cfg)
    okd, cdiff = config_checks(cfg)
    okc = bool(okc and okd and M.B.E_QUOTA == E_QUOTA_FULL)
    why = list(why) + ([] if okd else ["config differences not allowed: %s %s" % (cdiff["khk_vs_v2_not_allowed"],
                                                                              cdiff["d1_vs_khk_not_allowed"])]) + (
        [] if M.B.E_QUOTA == E_QUOTA_FULL else ["v2_stageb.E_QUOTA is %s, not %s" % (M.B.E_QUOTA, E_QUOTA_FULL)])
    wjson(X.p("inputs", "config_differences.json"), cdiff)
    okl, lock = M.BA.lock_code_ok(cfg)
    ins = M.BA.case_inputs(cfg)
    ins = {c["case"]: ins[c["case"]] for c in case_rows(X)}
    rows, cinfo = base_census(X)
    cen_ok = all(v["rows"] > 0 and v["header_ok"] for v in cinfo.values())
    for c in case_rows(X):
        if c["case"] in cinfo:
            v = cinfo[c["case"]]
            v["rungs_expected"] = M.BA.rungs_all(cfg, c["flow"])
            v["rungs_ok"] = v["rungs"] == v["rungs_expected"]
            v["flow_ok"] = v["flow"] == [c["flow"]]
            v["kappa0_ok"] = [float(x) for x in v["kappa0"]] == [float(c["kappa0"])]
            cen_ok = cen_ok and v["rungs_ok"] and v["flow_ok"] and v["kappa0_ok"]
    base = X.p("inputs", "census_base_steps.csv")
    hb = write_once(base, csv_text(rows, census_cols())) if cen_ok else "not written"
    wjson(X.p("inputs", "split_relabel.json"),
          dict(split_label=d1["split_label"], rule="split set to the label so that the FIT quotas of bn_select apply; "
               "the census's own label is in the column split_orig; the role of the case is NOT decided (TO_LANE_032 1)",
               cases={k: v["split_orig"] for k, v in cinfo.items()}))
    su = rjson(d1["tgc"]["setup"], {}) or {}
    tgc = dict(setup=d1["tgc"]["setup"], setup_complete=bool(su.get("complete")), kappa0_setup=su.get("kappa0"),
               kappa0_config=d1["tgc"]["kappa0"], words=su.get("words"), inputs=ins.get(TGC))
    tgc["ok"] = bool(tgc["setup_complete"] and su.get("kappa0") is not None and
                     abs(float(su["kappa0"]) - float(d1["tgc"]["kappa0"])) < 1e-12 and (ins.get(TGC) or {}).get("ok"))
    lin = os.path.join(d1["lin_cf"], "W", "LIN5.npz")
    ref = ref_prep_file(d1["ref_prep"])
    files = dict(d1_config=X.cfgp, bn_config_khk=os.path.join(BNV, "bn_config_khk.json"),
                 bn_config_v2=os.path.join(BNV, "bn_config_v2.json"), census_base=base, lin5_W=lin, ref_prep_csv=ref,
                 arma_record_index=d1["arma_record_index"], tgc_setup=d1["tgc"]["setup"],
                 **{"census_" + k: v for k, v in d1["census_csv"].items()})
    for c in case_rows(X):
        x = ins[c["case"]]
        files["reference_" + c["case"]] = x.get("reference")
        if x.get("setup"):
            files["setup_" + c["case"]] = x["setup"]
    wjson(X.p("inputs", "INPUTS_SHA256.json"), {k: dict(path=v, sha256=sha_file(v)) for k, v in sorted(files.items())})
    others = [c["case"] for c in case_rows(X) if c["case"] != TGC]
    ok = bool(okc and okl and not sealed and cen_ok and all(ins[c]["ok"] for c in others)
              and os.path.isfile(lin) and ref and os.path.isfile(d1["arma_record_index"]))
    rec = dict(config=X.cfgp, config_sha256=cfg["_sha256"], config_file=how, check_config=okc, check_why=why,
               config_differences=cdiff, quota=d1["quota"],
               lock_code_ok=okl, lock_code_bad=[r for r in lock if not r["ok"]], sealed=sealed, case_inputs=ins,
               census=cinfo, census_ok=cen_ok, census_base=base, census_base_file=hb, tgc=tgc, lin5_W=lin,
               lin5_present=os.path.isfile(lin), ref_prep_csv=ref, tree=os.environ.get("S5_CODE_ROOT"),
               d1_tree=os.environ.get("D1_TREE"))
    mark(X, "stage", rec, ok)
    say("stage: config %s (%s); lock6 / no NN1 %s %s; lock code %s; census rows %s; case inputs %s; TGC_64 inputs %s -> %s"
        % (how, cfg["_sha256"][:12], okc, why, okl, {k: v["rows"] for k, v in cinfo.items()},
           {k: v["ok"] for k, v in ins.items()}, tgc["ok"], "OK" if ok else "REFUSED"))
    return 0 if ok else RC_REFUSED


def ref_prep_file(d):
    """the first prep csv (sorted) of Test 2's run_2/prep: its header is the reference column list"""
    try:
        fs = sorted(f for f in os.listdir(d) if f.endswith(".csv"))
    except OSError:
        return None
    return os.path.join(d, fs[0]) if fs else None


# ------------------------------------------------------------------------------------------------ TGC decision
def tgc_state(X):
    """(in the plan, why): TGC_64 runs only while nothing dropped it.  D1_TGC=0 at launch drops it by choice"""
    if os.environ.get("D1_TGC", "1").strip() in ("0", "no", "off"):
        return False, "dropped at launch (D1_TGC=0)"
    st = rjson(marker(X, "stage"), {}) or {}
    if st and not (st.get("tgc") or {}).get("ok"):
        return False, "stage: TGC_64 inputs not ok (setup record / reference / kappa0)"
    cm = rjson(marker(X, "census_tgc"))
    if cm is not None and cm.get("status") == "dropped":
        return False, "census: %s" % cm.get("why")
    return True, "in the plan"


def live_cases(X, need_census=False):
    """the D1 cases still in the plan, in order (TGC_64 only if not dropped; need_census: and its census complete)"""
    inc, _why = tgc_state(X)
    out = []
    for c in ORDER:
        if c == TGC:
            if not inc:
                continue
            if need_census and (rjson(marker(X, "census_tgc"), {}) or {}).get("status") != "ok":
                continue
        out.append(c)
    return out


# ------------------------------------------------------------------------------------------------ small runners
def call_log(cmd, log, env=None, cwd=None):
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "a") as fh:
        fh.write("\n== %s %s\n" % (time.strftime("%c"), " ".join(cmd)))
        fh.flush()
        t0 = time.time()
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=cwd)
    return rc, time.time() - t0


def _popen(cmd, env, fh, cwd):
    return subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=cwd)


def run_pool(jobs, n, launch=None, cwd=None, poll=None, on_end=None):
    """jobs [(key, cmd, env, log)] run at most n at a time, in order -> {key: (rc, wall_s)}"""
    launch = launch or _popen
    q, live, res = list(jobs), [], {}
    while q or live:
        while q and len(live) < max(1, int(n)):
            key, cmd, env, log = q.pop(0)
            os.makedirs(os.path.dirname(log), exist_ok=True)
            fh = open(log, "a")
            fh.write("\n== %s %s\n" % (time.strftime("%c"), " ".join(cmd)))
            fh.flush()
            live.append((key, launch(cmd, env, fh, cwd), fh, time.time()))
            say("start %s" % (key,))
        time.sleep(POLL_S if poll is None else poll)
        for x in list(live):
            key, p, fh, t0 = x
            if p.poll() is not None:
                fh.close()
                res[key] = (p.returncode, time.time() - t0)
                say("end %s rc %s (%.0f s)" % (key, p.returncode, time.time() - t0))
                live.remove(x)
                if on_end is not None:
                    on_end(key, p.returncode, time.time() - t0)
    return res


def prep_env(X, case):
    e = mods().VJ.env_of(X.cfg, case)
    e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=str(X.d1()["prep"]["mem_fraction"]),
             JAX_ENABLE_X64="1")
    return e


def plan_cmd(X, data, sel_csv, run, case, which, other_bytes):
    return [PY, "-B", os.path.join(J4, "j4_prep8.py"), "--data", data, "--sel", sel_csv, "--run", run, "--case", case,
            "--which", which, "--max-gb", repr(float(X.d1()["prep"]["max_gb_per_case"])), "--other-bytes",
            repr(float(other_bytes))]


def prep_cmd(X, data, run, case):
    return child_cmd([PY, "-B", os.path.join(T2, "t2_prep.py"), "case", "--config", X.cfgp, "--data", data, "--run", run,
                      "--case", case], case)


def prep_done(run, case):
    return os.path.exists(os.path.join(run, "prep", "%s.csv" % case))


def plan_one(X, data, sel_csv, run, case, which, other_bytes, log):
    """j4_prep8's plan of one (case, which) -> (rc, size report).  A folder left by an interrupted plan (arrays but no
    plan.json) is moved aside, kept, and planned again (j4_prep8 never overwrites an array)"""
    if os.path.isdir(run) and not os.path.exists(os.path.join(run, "plan.json")) and os.listdir(run):
        dst = "%s.partial_%s_%d" % (run, time.strftime("%Y%m%dT%H%M%S"), os.getpid())
        os.rename(run, dst)
        say("prep plan: interrupted folder moved aside (kept): %s" % dst)
    rc, _w = call_log(plan_cmd(X, data, sel_csv, run, case, which, other_bytes), log, cwd=SI)
    return rc, (rjson(os.path.join(run, "size_report.json"), {}) or {})


def prep_cases(X, data, sel_csv, root, cases, tag, launch=None, nproc=None, on_done=None):
    """plan (CPU, in turn) then t2_prep 'case' (GPU, up to per_card at once, the host memory rule) of every
    (case, which) not prepared yet; -> {(case, which): dict(rc_plan, rc, wall_s, run, records, ...)}"""
    res, jobs = {}, []
    for case in cases:
        other = 0.0
        for which in WHICH:
            run = os.path.join(root, which, case)
            key = (case, which)
            log = X.p("log", "%s_%s_%s.log" % (tag, which, case))
            if prep_done(run, case):
                rep = rjson(os.path.join(run, "size_report.json"), {}) or {}
                res[key] = dict(rc_plan=0, rc=0, run=run, resumed=True, records=rep.get("records"), bytes=rep.get("bytes"))
                other += float(rep.get("bytes") or 0.0)
                continue
            rc, rep = plan_one(X, data, sel_csv, run, case, which, other, log)
            res[key] = dict(rc_plan=rc, rc=None, run=run, records=rep.get("records"), bytes=rep.get("bytes"),
                            size_ok=rep.get("ok"), fit=rep.get("fit"), held=rep.get("held"))
            if rc != 0:
                say("prep plan %s %s rc %s (%s)" % (case, which, rc, log))
                continue
            other += float(rep.get("bytes") or 0.0)
            jobs.append((key, prep_cmd(X, data, run, case), prep_env(X, case), log))
    n = int(nproc or X.d1()["prep"]["per_card"])
    n_host = host_n(n, child_rss(X))
    say("%s: %d prep processes to run, %d at a time (per card %d; host memory rule %d)" % (tag, len(jobs), n_host, n, n_host))
    def on_end(key, rc, wall):
        res[key].update(rc=rc, wall_s=wall, nproc=n_host)
        if rc == 0 and not prep_done(res[key]["run"], key[0]):
            res[key]["rc"] = -1
        if on_done is not None:
            on_done(key, res[key])
    for key, v in res.items():
        if v.get("resumed") and on_done is not None:
            on_done(key, v)
    run_pool(jobs, n_host, launch=launch, cwd=SI, on_end=on_end)
    child_rss(X)
    return res


# ------------------------------------------------------------------------------------------------ smoke
def smoke_pick(passes, case, max_n):
    """(rung, [n], why) for the smoke: the smallest census rung of `case` on which the selected steps with n < max_n hold
    a 'first' and a 'random' pick in both step sets (n % 5 != 0 -> fit, n % 5 == 0 -> held); the steps kept are those up
    to the first n that gives all four (so the twin march is as short as the rule allows)"""
    by = {}
    for p in passes:
        if p["case"] == case:
            by.setdefault(int(p["rung"]), {}).setdefault(int(p["n"]), set()).add(p["pick"])
    for rung in sorted(by):
        have, ns = set(), []
        for n in sorted(by[rung]):
            if n >= int(max_n):
                break
            ns.append(n)
            for pk in by[rung][n]:
                have.add((pk, "held" if n % 5 == 0 else "fit"))
            if len(have & {("first", "fit"), ("first", "held"), ("random", "fit"), ("random", "held")}) == 4:
                return rung, ns, "rung %d: %d selected steps, last n %d" % (rung, len(ns), n)
    return None, [], "no rung of %s holds first and later records in both step sets below n %d" % (case, int(max_n))


def gen_one(X, run, sel, data, case, rung, log):
    """one generation task alone (the smoke): (rc, gen_stat, ok by v2_job.stat_ok)"""
    M = mods()
    cmd = M.VJ.gen_cmd(X.ns(run), case, rung, data, sel=sel)
    rc, wall = call_log(cmd, log, env=M.VJ.env_of(X.cfg, case), cwd=SI)
    sp = os.path.join(data, "gen_stat", "%s_N%04d.json" % (case, int(rung)))
    return rc, (rjson(sp, {}) or {}), bool(rc == 0 and M.VJ.stat_ok(sp)), wall, cmd


def index_gate(chk, d1_cases):
    """D1's reading of v2_stageb.index's checks: C9 (exclusions) and C10 (a step in two splits, duplicate arrays) gate
    as in v2_job; C10's 'test_case_records' does NOT (bn_config's pass_criteria_test lists TGVk0p4_64, which D1
    generates by order; its records are listed, and any such record of a case outside D1 still gates)"""
    c10 = chk.get("C10") or {}
    foreign = [r for r in (c10.get("test_case_records") or []) if r.split("|")[0] not in d1_cases]
    ok = (not chk.get("C9_excluded_present") and not c10.get("step_in_two_splits") and not c10.get("duplicate_hash")
          and not foreign)
    return bool(ok), dict(C9=len(chk.get("C9_excluded_present") or []), step_in_two_splits=len(c10.get("step_in_two_splits") or []),
                          duplicate_hash=c10.get("duplicate_hash"), test_case_records_d1=len(c10.get("test_case_records") or [])
                          - len(foreign), test_case_records_other=len(foreign))


def smoke(X, launch=None):
    M = mods()
    d1 = X.d1()
    case = d1["smoke"]["case"]
    S = X.p("smoke")
    run, sel_full, sel, data = (os.path.join(S, x) for x in ("run", "sel_full", os.path.join("run", "sel"),
                                                             os.path.join("run", "data_s")))
    ident = os.path.join(S, "identity.json")
    rec = rjson(X.p("smoke", "plan.json"), {}) or {}
    t0 = time.time()
    os.makedirs(run, exist_ok=True)
    cen = os.path.join(run, "census_v2_steps.csv")
    if not rec.get("rung"):
        rows = [r for r in read_csv(X.p("inputs", "census_base_steps.csv")) if r["case"] == case]
        write_once(cen, csv_text(rows, census_cols()))
        with quota_setting(X):
            _s, ps, _f = M.B.select(dict(X.cfg, _path=X.cfgp), cen, sel_full)
        rung, ns, why = smoke_pick(ps, case, d1["smoke"]["max_march_steps"])
        if rung is None:
            mark(X, "smoke", dict(why=why), False)
            say("smoke: %s -> FAIL" % why)
            return RC_SMOKE
        keep = lambda r: r["case"] == case and int(r["rung"]) == rung and int(r["n"]) in ns          # noqa: E731
        M.B.write_csv(os.path.join(sel, "selected_steps.csv"),
                      [r for r in read_csv(os.path.join(sel_full, "selected_steps.csv")) if keep(r)], M.B.BS.SEL_COLS)
        M.B.write_csv(os.path.join(sel, "selected_passes_netoff.csv"), [p for p in ps if keep(p)], M.B.BS.PASS_COLS)
        shutil.copyfile(os.path.join(sel_full, "cfg_v2_stageb.json"), os.path.join(sel, "cfg_v2_stageb.json"))
        rec = dict(case=case, rung=rung, steps=ns, why=why, census_rows=len(rows))
        wjson(X.p("smoke", "plan.json"), rec)
    rung = int(rec["rung"])
    say("smoke: %s, %s" % (case, rec["why"]))
    sp = os.path.join(data, "gen_stat", "%s_N%04d.json" % (case, rung))
    if not M.VJ.stat_ok(sp):
        rc, st, ok, wall, cmd = gen_one(X, run, sel, data, case, rung, X.p("log", "smoke_gen.log"))
        rec.update(gen=dict(rc=rc, ok=ok, wall_s=wall, cmd=cmd, stat={k: st.get(k) for k in (
            "rc_twin", "wall_twin_s", "want_steps", "got_steps", "n_records", "peak_bytes", "identity_bad", "target_fail",
            "raised", "why")}))
        wjson(X.p("smoke", "plan.json"), rec)
        if not ok:
            mark(X, "smoke", dict(rec, why="generation of the smoke rung failed (log/smoke_gen.log)"), False)
            say("smoke: generation rc %s -> FAIL" % rc)
            return RC_SMOKE
    st = rjson(sp, {}) or {}
    chk = M.B.index(X.cfg, sel, data)
    iok, ig = index_gate(chk, list(ORDER))
    pr = prep_cases(X, data, os.path.join(sel, "selected_passes_netoff.csv"), os.path.join(S, "prep"), [case], "smoke_prep",
                    launch=launch)
    pok = all(v.get("rc_plan") == 0 and v.get("rc") == 0 for v in pr.values())
    rec.update(index=ig, index_ok=iok, prep={"%s|%s" % k: v for k, v in pr.items()}, prep_ok=pok,
               peak_bytes=st.get("peak_bytes"), rss_children_max_bytes=child_rss(X))
    wjson(X.p("smoke", "plan.json"), rec)
    if not (iok and pok):
        mark(X, "smoke", dict(rec, why="index checks / prep of the smoke rung failed"), False)
        say("smoke: index ok %s, prep ok %s -> FAIL" % (iok, pok))
        return RC_SMOKE
    cmd = [PY, "-B", SCORE, "--src", os.path.join(S, "prep", "first", case) + "=first", "--src",
           os.path.join(S, "prep", "later", case) + "=later", "--cf", d1["lin_cf"], "--ref-prep", d1["ref_prep"],
           "--cases", case, "--out", ident, "--census", cen, "--config", os.path.join(sel, "cfg_v2_stageb.json")]
    rc, _w = call_log(cmd, X.p("log", "smoke_score.log"), cwd=SI)
    idr = rjson(ident, {}) or {}
    ok = bool(rc == 0 and idr.get("ok"))
    try:                                                     # TO_LANE_033 section 4: the count table right after the smoke
        write_counts(X, [(case, w, os.path.join(S, "prep", w, case, "prep", "%s.csv" % case), "d1_smoke_prep_%s" % w)
                         for w in WHICH], "smoke_")
    except Exception as ex:                                  # noqa: BLE001  a table, not a gate
        say("smoke: count table not written (%s: %s)" % (type(ex).__name__, ex))
    mark(X, "smoke", dict(rec, identity=ident, identity_rc=rc, gate_columns=idr.get("gate_columns_ok"),
                          gate_finite=idr.get("gate_finite_ok"), gate_first_k=idr.get("gate_first_k_ok"),
                          reported=idr.get("reported"), wall_s=time.time() - t0), ok)
    say("smoke: columns %s, first gate-open k == the census's %s, r of LIN5 finite %s (%s records); reported %s -> %s" % (
        idr.get("gate_columns_ok"), idr.get("gate_first_k_ok"), idr.get("gate_finite_ok"), idr.get("n_records"),
        idr.get("reported"), "OK" if ok else "GATE FAILED"))
    return 0 if ok else RC_SMOKE


# ------------------------------------------------------------------------------------------------ TGC census
def tgc_rungs(X):
    return mods().BA.rungs_all(X.cfg, "TGV")


def tgc_lock_cmd(X, N, root, max_steps=None):
    return child_cmd(mods().BA.lock_cmd(X.cfg, TGC, N, root, max_steps), TGC)


def tgc_tasks(X, out, smoke_only=False):
    import cs
    M = mods()
    env0 = M.BA.case_env(X.cfg, TGC)
    T = []
    if smoke_only:
        n = tgc_rungs(X)[0]
        d = M.BA.run_dir(os.path.join(out, "smoke"), TGC, n, True)
        T.append(cs.Task("d1cen_smoke_%s_N%04d" % (TGC, n),
                         tgc_lock_cmd(X, n, os.path.join(out, "smoke"), X.d1()["tgc"]["smoke_max_steps"]),
                         dict(env0, BN_KHK_FRESH_DIR=d), "solver",
                         done=lambda d=d: M.BA.nof_done(d) and os.path.isfile(os.path.join(d, "bn_lock.json"))))
        return T
    for n in tgc_rungs(X):
        d = M.BA.run_dir(os.path.join(out, "runs"), TGC, n)
        T.append(cs.Task("d1cen_%s_N%04d" % (TGC, n), tgc_lock_cmd(X, n, os.path.join(out, "runs")),
                         dict(env0, BN_KHK_FRESH_DIR=d), "solver", (), float(n),
                         done=lambda d=d: os.path.isfile(os.path.join(d, "bn_lock.json")) and
                         os.path.isfile(os.path.join(d, "summary.json"))))
    return T


def tgc_tables(X, out):
    """joined scalars + the census tables of TGC_64 in the A' format (bn_census_join.join_one, bn_aprime.table_cfg,
    bn_census.tables with its case / rung lists replaced in memory as bn_khk.tables does, bn_aprime.budget_rows)"""
    M = mods()
    cfg, t = X.cfg, X.d1()["tgc"]
    C = os.path.join(out, "census")
    J = os.path.join(out, "joined", M.BA.ARM)
    res = dict(joined=[], refused=[], aborted=[], missing=[])
    for n in tgc_rungs(X):
        d = M.BA.run_dir(os.path.join(out, "runs"), TGC, n)
        if os.path.isfile(os.path.join(d, "bn_guard.json")):
            res["aborted"].append(n)
        elif not os.path.isfile(os.path.join(d, "summary.json")):
            res["missing"].append(n)
        else:
            try:
                res["joined"].append(dict(N=n, rows=M.BJ.join_one(d, os.path.join(J, TGC, "N%04d" % n, "plain"))))
            except (ValueError, OSError, KeyError) as ex:
                res["refused"].append(dict(N=n, why=str(ex)))
    c0, r0 = M.BN.cases_of, M.BN.rungs_of
    M.BN.cases_of = lambda _c: [(TGC, "TGV", float(t["kappa0"]), t["split_label"], True)]
    M.BN.rungs_of = lambda _c, flow: tgc_rungs(X)
    try:
        M.BN.tables(argparse.Namespace(out=out, solver_root=J), M.BA.table_cfg(cfg))
    finally:
        M.BN.cases_of, M.BN.rungs_of = c0, r0
    br = M.BA.budget_rows(os.path.join(C, "steps.csv"), cfg)
    write_csv(os.path.join(C, "lock_budget.csv"), br, list(br[0].keys()) if br else ["case"])
    cen = read_csv(os.path.join(C, "census.csv"))
    okr = [x for x in cen if x["status"] == "ok"]
    sums = all(int(x["F"]) + int(x["M"]) + int(x["S"]) + int(x["L"]) + int(x["W"]) == int(x["steps"]) and
               int(x["alt17_F"]) + int(x["alt17_M"]) + int(x["alt17_S"]) + int(x["alt17_L"]) + int(x["alt17_W"]) ==
               int(x["steps"]) for x in okr)
    res.update(n_census_rows=len(cen), n_census_ok=len(okr), n_census_need=len(tgc_rungs(X)), class_sums_ok=sums,
               steps_csv=os.path.join(C, "steps.csv"), steps_rows=len(read_csv(os.path.join(C, "steps.csv"))))
    res["ok"] = bool(not res["refused"] and not res["aborted"] and not res["missing"] and sums
                     and len(okr) == len(tgc_rungs(X)) and res["steps_rows"] > 0)
    wjson(os.path.join(C, "d1_tgc_checks.json"), res)
    return res


def tgc_smoke(X):
    """the 3-step run of TGC_64 through bn_lock_run (alone on the card): (ok, record); done/tgc_smoke.json.  Its device
    peak gives the census pool's cap"""
    m = rjson(marker(X, "tgc_smoke"))
    if m is not None:
        return bool(m.get("ok")), m
    M = mods()
    out = X.p("census_tgc")
    os.makedirs(os.path.join(out, "done"), exist_ok=True)
    M.BA.clean_parent_env()
    os.environ["CS_MF_SOLVER"] = str(X.d1()["tgc"]["smoke_mf"])
    t0 = time.time()
    M.BA.pool(out, tgc_tasks(X, out, smoke_only=True), "D1 TGC_64 census smoke (1 rung, %d steps)" %
              X.d1()["tgc"]["smoke_max_steps"], 1)
    n0 = tgc_rungs(X)[0]
    d = M.BA.run_dir(os.path.join(out, "smoke"), TGC, n0, True)
    try:
        o, r = M.BA.run_checks(d, X.cfg, True)
        r["joined_rows"] = M.BJ.join_one(d, os.path.join(out, "smoke_joined", TGC, "N%04d" % n0, "plain"))
        r["join_ok"] = r["joined_rows"] == r["n_scalar_rows"]
    except Exception as ex:                                  # noqa: BLE001  any failure of the TGC path drops TGC only
        o, r = False, dict(why="checks raised %s: %s" % (type(ex).__name__, str(ex)[:300]))
    ok = bool(o and r.get("join_ok") and r.get("peak_bytes"))
    rec = dict(run=r, peak_bytes=r.get("peak_bytes"), rss_children_max_bytes=child_rss(X), wall_s=time.time() - t0,
               why=None if ok else "3-step run not accepted (nof %s, lock %s, scalars finite %s, joined %s, peak %s; %s)" % (
                   r.get("nof"), r.get("lock_ok"), r.get("finite"), r.get("join_ok"), r.get("peak_bytes"), r.get("why")))
    mark(X, "tgc_smoke", rec, ok)
    say("TGC_64 3-step run: %s (peak %s)" % ("ok" if ok else rec["why"], rec["peak_bytes"]))
    return ok, rec


def caps_of(peak, nmax):
    """(mf, nproc, card MiB) by hl_job.caps (cap = 1.8 x peak; nproc (cap card + 512) <= 0.9 card), nproc <= nmax;
    None when hl_job refuses"""
    mods()
    import cs9
    import hl_job as J
    card = cs9.card_mib()
    old = os.environ.get("HL_NPROC_MAX")
    os.environ["HL_NPROC_MAX"] = str(int(nmax))
    try:
        mf, n = J.caps(peak, card)
    except SystemExit:
        return None
    finally:
        if old is None:
            os.environ.pop("HL_NPROC_MAX", None)
        else:
            os.environ["HL_NPROC_MAX"] = old
    return mf, min(int(n), int(nmax)), card


def census_tgc(X):
    """never stops the job: TGC_64 is either complete ('ok') or dropped with its reason.  D1_CENSUS_NPROC (set by gen
    when the census shares the card with the generation) limits its pool"""
    inc, why = tgc_state(X)
    if os.path.exists(marker(X, "census_tgc")) and (rjson(marker(X, "census_tgc"), {}) or {}).get("status") == "ok":
        return 0
    t0 = time.time()

    def drop(why_, **kw):
        mark(X, "census_tgc", dict(status="dropped", why=why_, wall_s=time.time() - t0, **kw))
        say("== TGC_64 DROPPED: %s" % why_)
        return 0
    if not inc:
        return drop(why)
    M = mods()
    import cs9
    out = X.p("census_tgc")
    ok, sm = tgc_smoke(X)
    if not ok:
        return drop(sm.get("why"))
    rss = child_rss(X)
    nmax = host_n(int(X.d1()["gen"]["nproc_max"]), rss)
    cp = caps_of(sm["peak_bytes"], nmax)
    if cp is None:
        return drop("caps refused (one process does not fit the card)")
    mf, nproc, card = cp
    shared = os.environ.get("D1_CENSUS_NPROC")
    if shared:
        nproc = max(1, min(nproc, int(shared)))
    pk, need, lim = cs9.packing_ok(nproc, mf, card)
    if not pk:
        return drop("packing check failed (%d x cap %.3f on %.0f MiB)" % (nproc, mf, card))
    M.BA.clean_parent_env()
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    T = tgc_tasks(X, out)
    rc = M.BA.pool(out, T, "D1 TGC_64 census, %d runs, %d at a time%s" % (len(T), nproc, " (beside the generation)" if shared else ""),
                   nproc)
    child_rss(X)
    try:
        tb = tgc_tables(X, out)
    except Exception as ex:                                  # noqa: BLE001
        return drop("tables raised %s: %s" % (type(ex).__name__, str(ex)[:300]), pool_rc=rc)
    if not tb["ok"]:
        return drop("census incomplete (aborted %s, missing %s, refused %s, class sums %s)" % (
            tb["aborted"], tb["missing"], tb["refused"], tb["class_sums_ok"]), pool_rc=rc, tables=tb)
    mark(X, "census_tgc", dict(status="ok", pool_rc=rc, tables=tb, mf=mf, nproc=nproc, beside_generation=bool(shared),
                               packing=dict(need_mib=need, limit_mib=lim), rss_children_max_bytes=rss, nproc_host_rule=nmax,
                               wall_s=time.time() - t0, rungs=tgc_rungs(X)))
    say("census_tgc: %d rungs ok, %d step rows" % (tb["n_census_ok"], tb["steps_rows"]))
    return 0


# ------------------------------------------------------------------------------------------------ select
def final_census(X):
    """base rows + TGC_64's rows (when its census is complete), in the order of ORDER"""
    rows = read_csv(X.p("inputs", "census_base_steps.csv"))
    cm = rjson(marker(X, "census_tgc"), {}) or {}
    if cm.get("status") == "ok" and tgc_state(X)[0]:
        rows += relabel(read_csv(os.path.join(X.p("census_tgc"), "census", "steps.csv")), X.d1()["split_label"])
    by = {}
    for r in rows:
        by.setdefault(r["case"], []).append(r)
    out = []
    for c in ORDER:
        out += by.pop(c, [])
    if by:
        raise SystemExit("d1: census rows of cases outside D1: %s" % sorted(by))
    return out


def replace_text(p, text):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp.%d" % os.getpid(), "w", newline="") as fh:
        fh.write(text)
    os.replace(p + ".tmp.%d" % os.getpid(), p)


def pkey(p):
    return (p["case"], str(int(p["rung"])), str(int(p["n"])), str(int(p["k"])), p["pick"], p["split"], p["class"])


def share_rows(case, source, recs):
    """recs [(step n, k)] of FIRST gate-open records -> one row per set (fit: n % 5 != 0, V: n % 5 == 0, all): the
    counts at k = 2, k = 3, k >= 4 and the share at k >= 3"""
    out = []
    for st in ("fit", "V", "all"):
        g = [int(k) for n, k in recs if st == "all" or ("V" if int(n) % 5 == 0 else "fit") == st]
        n3 = sum(1 for k in g if k >= 3)
        out.append(dict(case=case, source=source, set=st, first_total=len(g), first_k2=sum(1 for k in g if k == 2),
                        first_k3=sum(1 for k in g if k == 3), first_kge4=sum(1 for k in g if k >= 4), first_k_ge3=n3,
                        share_k_ge3=("" if not g else "%.4f" % (n3 / float(len(g))))))
    return out


SHARE_COLS = ["case", "source", "set", "first_total", "first_k2", "first_k3", "first_kge4", "first_k_ge3", "share_k_ge3"]


def size_check(X, per):
    """the bytes D1 is expected to write, from the selection's own counts and the file sizes of FROM_LANE_035, against
    the budget's share per case (reported; the byte cap enforces the budget, not this table)"""
    z, b = X.d1()["size"], X.d1()["budget"]
    B = os.environ.get("V2_GEN_FREE_GB")
    out = dict(sizes=z, cases={}, budget_gb=(float(B) if B else None))
    share = None
    if B:
        R = float(os.environ.get("D1_RESERVE_GB") or (b["reserve_gb_per_case"] * b["n_shares"] + b["reserve_other_gb"]))
        share = (float(B) - R) / b["n_shares"]
        out.update(reserve_gb=R, generation_share_gb_per_case=share)
    tot = 0.0
    for c, v in per.items():
        g = (v["records"] * z["rec_mb"] + v["steps"] * z["step_mb"]) / 1e3
        pz = v["records"] * z["prep_mb"] / 1e3
        tot += g + pz
        out["cases"][c] = dict(records=v["records"], steps=v["steps"], generation_gb=round(g, 2), prep_gb=round(pz, 2),
                               over_share=(None if share is None else bool(g > share)))
    out["total_gb"] = round(tot, 2)
    out["within_budget"] = None if not B else bool(tot <= float(B))
    return out


def select(X):
    """the census copy of the cases whose census exists (the base three; TGC_64 once its census is complete) and v2_job's
    B_select on it with the halved quotas.  Run a second time when TGC_64 joins: the selection of the cases already
    selected must come out identical (a case's draw depends on its own rows only), else rc 6"""
    M = mods()
    rows = final_census(X)
    text = csv_text(rows, census_cols())
    cen_in = X.p("inputs", "census_v2_steps.csv")
    sp = os.path.join(X.sel, "selected_passes_netoff.csv")
    old = read_csv(sp) if os.path.exists(sp) and os.path.exists(marker(X, "select")) else None
    os.makedirs(X.run, exist_ok=True)
    replace_text(cen_in, text)
    replace_text(os.path.join(X.run, "census_v2_steps.csv"), text)
    with quota_setting(X):
        rc, rec = M.VJ.phase(X.ns(), X.cfg, "B_select")
    sel = read_csv(os.path.join(X.sel, "selected_steps.csv"))
    ps = read_csv(sp)
    dq = json.load(open(os.path.join(X.sel, "cfg_v2_stageb.json")))
    q_ok = (dq["quotas"]["fit_per_case_per_round"] == X.d1()["quota"]["fit_per_case_per_round"]
            and dq["stage_b"]["min_distinct_steps_per_cell"] == X.d1()["quota"]["min_distinct_steps_per_cell"])
    same_old = None
    if old is not None:
        oc = {p["case"] for p in old}
        same_old = sorted(map(pkey, old)) == sorted(pkey(p) for p in ps if p["case"] in oc)
    cases = sorted({r["case"] for r in rows}, key=ORDER.index)
    per, shares = {}, []
    for c in cases:
        per[c] = dict(census_rows=sum(1 for r in rows if r["case"] == c), steps=sum(1 for s in sel if s["case"] == c),
                      steps_by_class_split={}, steps_by_rung={}, records=sum(1 for p in ps if p["case"] == c),
                      first=sum(1 for p in ps if p["case"] == c and p["pick"] == "first"),
                      later=sum(1 for p in ps if p["case"] == c and p["pick"] == "random"),
                      rungs=sorted({int(p["rung"]) for p in ps if p["case"] == c}),
                      census_rungs=sorted({int(r["rung"]) for r in rows if r["case"] == c}))
        for s in sel:
            if s["case"] == c:
                k = "%s|%s" % (s["class"], s["split"])
                per[c]["steps_by_class_split"][k] = per[c]["steps_by_class_split"].get(k, 0) + 1
                per[c]["steps_by_rung"][s["rung"]] = per[c]["steps_by_rung"].get(s["rung"], 0) + 1
        shares += share_rows(c, "selection (planned records)", [(p["n"], p["k"]) for p in ps if p["case"] == c and p["pick"] == "first"])
        if not done(X, "select_%s" % c):
            mark(X, "select_%s" % c, per[c], per[c]["records"] > 0)
    write_csv(X.p("report", "selection_first_k.csv"), shares, SHARE_COLS)
    sm = X.p("smoke", "sel_full", "selected_passes_netoff.csv")
    same = None
    if os.path.exists(sm):
        c0 = X.d1()["smoke"]["case"]
        same = sorted(map(pkey, read_csv(sm))) == sorted(pkey(p) for p in ps if p["case"] == c0)
    sz = size_check(X, per)
    ok = rc == 0 and q_ok and same_old is not False and same is not False and any(v["records"] > 0 for v in per.values())
    mark(X, "select", dict(rc=rc, cases=cases, per_case=per, census=cen_in, census_sha256=sha_file(cen_in),
                           flags=rec.get("flags"), tgc=tgc_state(X), smoke_selection_identical=same,
                           earlier_selection_identical=same_old, quota_settings_in_selection=q_ok, quota=X.d1()["quota"],
                           seed=X.cfg["stage_b"]["seed"], size_check=sz,
                           first_gate_open_k=[r for r in shares if r["set"] == "all"]), ok)
    say("select (half quotas): %s; smoke selection of %s identical: %s; earlier selection identical: %s" % (
        {c: (v["steps"], v["records"]) for c, v in per.items()}, X.d1()["smoke"]["case"], same, same_old))
    say("size check: %s; total %.1f GB; budget %s GB; within budget: %s" % (
        {c: (v["generation_gb"], v["prep_gb"]) for c, v in sz["cases"].items()}, sz["total_gb"], sz["budget_gb"],
        sz["within_budget"]))
    for r in shares:
        if r["set"] == "all":
            say("planned first gate-open records %s: %s, at k >= 3: %s (share %s)" % (r["case"], r["first_total"],
                                                                                    r["first_k_ge3"], r["share_k_ge3"]))
    if same_old is False or same is False or not q_ok:
        return RC_CHECK
    return 0 if ok else RC_FAILED


# ------------------------------------------------------------------------------------------------ gen
def selected_cases(X):
    return [c for c in ORDER if done(X, "select_%s" % c)]


def bsmoke(X):
    """v2_job's B_smoke (one step of every class F / M / S / L / E, pass k = 2, the shortest marches) on the D1 census
    WITHOUT TGC_64, in its own folder run_bsmoke/; its device peak (and the smoke rung's) -> the packing caps that
    v2_job.pack reads from run/done/B_smoke.json.  D1's verdict: every task rc 0 and every class that HAS a candidate
    step in these cases labelled at least once (a class with no candidate is reported, not gating)"""
    M = mods()
    mk = os.path.join(X.run, "done", "B_smoke.json")
    if (rjson(mk, {}) or {}).get("d1_ok"):
        return 0
    rb = X.p("run_bsmoke")
    os.makedirs(rb, exist_ok=True)
    rows = [r for r in read_csv(os.path.join(X.run, "census_v2_steps.csv")) if r["case"] != TGC]
    replace_text(os.path.join(rb, "census_v2_steps.csv"), csv_text(rows, census_cols()))
    t0 = time.time()
    rc, rec = M.VJ.phase(X.ns(rb), X.cfg, "B_smoke")
    picks = rec.get("picks") or {}
    lab = rec.get("labelled_by_class") or {}
    have = [c for c, v in picks.items() if v is not None]
    ok = bool(have) and all(t.get("rc") == 0 for t in rec.get("tasks") or []) and all(lab.get(c, 0) >= 1 for c in have)
    pk_s = (rjson(marker(X, "smoke"), {}) or {}).get("peak_bytes") or 0
    peak = max(int(rec.get("peak_bytes") or 0), int(pk_s))
    wjson(mk, dict(rec, peak_bytes=peak, peak_bytes_bsmoke=rec.get("peak_bytes"), peak_bytes_smoke_rung=pk_s, v2_job_rc=rc,
                   d1_ok=ok, classes_without_candidate=[c for c, v in picks.items() if v is None], wall_s=time.time() - t0,
                   rss_children_max_bytes=child_rss(X), t=time.strftime("%F %T")))
    say("B_smoke: picks %s, labelled %s, v2_job rc %s, peak %s -> %s" % (picks, lab, rc, peak, "OK" if ok else "FAIL"))
    return 0 if ok else RC_SMOKE


def gen_tasks(X, case=None):
    """v2_stageb.tasks of the D1 selection (the function as it is on disk), optionally of one case"""
    M = mods()
    t0 = getattr(M.B.tasks, "_orig", M.B.tasks)
    return [t for t in t0(X.sel) if case is None or t[0] == case]


def prio_tasks(tasks, order):
    """the task list with its 'longest first' weight raised by the case's rank: v2_job.pack hands the third field to
    cs.Task as est and cs.run_dag starts the largest est first -- so the cases start in the order of their value while
    the card stays packed.  The field is used for nothing else by pack (gen computes its own max-steps)"""
    n = len(order)
    out = [(c, r, float(mx) + 1.0e7 * (n - order.index(c)), ns, npass) for c, r, mx, ns, npass in tasks if c in order]
    return sorted(out, key=lambda t: -t[2])


def gen_status(X, case):
    M = mods()
    ts = gen_tasks(X, case)
    st = {}
    for c, r, _mx, _ns, _np in ts:
        sp = os.path.join(X.data, "gen_stat", "%s_N%04d.json" % (c, r))
        s = rjson(sp, {}) or {}
        st[int(r)] = dict(ok=M.VJ.stat_ok(sp), budget_stop=bool(s.get("budget_stop")), n_records=s.get("n_records"),
                          present=os.path.isfile(sp))
    return dict(tasks=len(ts), ok=sum(1 for v in st.values() if v["ok"]),
                budget_stops=sum(1 for v in st.values() if v["budget_stop"]), rungs=st,
                complete=bool(ts) and all(v["ok"] for v in st.values()))


def budget_env(X, n_cases):
    """TO_LANE_033 section 1 / point 6: the generation's byte allowance = (budget - reserve) x n_cases / 4 under
    run/data*, ABSOLUTE.  v2_budget's cap is 'bytes now + (V2_GEN_FREE_GB - V2_GEN_MARGIN_GB)', so the margin handed to
    v2_job.pack is budget - (allowance - bytes now).  -> (record, room left)"""
    M = mods()
    b = X.d1()["budget"]
    B = float(os.environ["V2_GEN_FREE_GB"])
    R = float(os.environ.get("D1_RESERVE_GB") or (b["reserve_gb_per_case"] * b["n_shares"] + b["reserve_other_gb"]))
    share = (B - R) / float(b["n_shares"])
    allow = share * n_cases
    now = M.VB.run_bytes(X.run) / 1e9 if os.path.isdir(X.run) else 0.0
    rem = allow - now
    rec = dict(budget_gb=B, reserve_gb=R, share_gb_per_case=share, cases=n_cases, allowance_gb=allow, written_gb=now,
               remaining_gb=rem)
    if rem <= 0:
        return rec, False
    os.environ["V2_GEN_MARGIN_GB"] = repr(B - rem)
    rec["V2_GEN_MARGIN_GB"] = os.environ["V2_GEN_MARGIN_GB"]
    return rec, True


def do_pack(X, cases, pack, nproc):
    """v2_job.pack on run/data_d1 for the selected cases: the byte allowance, at most nproc processes, tasks ordered by
    the value of their case -> (rc, budget record)"""
    M = mods()
    brec, room = budget_env(X, len(cases))
    say("generation budget: %s" % json.dumps(brec))
    if not room:
        say("== generation: the allowance of %d cases is used up (nothing started)" % len(cases))
        return RC_BUDGET, brec
    os.environ["HL_NPROC_MAX"] = str(int(nproc))
    t_orig = M.B.tasks

    def tasks(sel_dir):
        return prio_tasks(t_orig(sel_dir), cases)
    tasks._orig = t_orig
    M.B.tasks = tasks
    try:
        rc = pack(X.ns(), X.cfg, X.data)
    finally:
        M.B.tasks = t_orig
    child_rss(X)
    return rc, brec


def card_split(X, peak_gen, peak_cen):
    """TO_LANE_033 section 3: the census pool of TGC_64 (k processes) beside the generation pool (n_gen), allowed when
    n_gen (cap_g card + 512) + k (cap_c card + 512) <= 0.9 card (cs9's rule with each pool's own cap = 1.8 x its smoke
    peak), n_gen + k <= nproc_max (9), the host memory rule holds for n_gen + k, and n_gen >= gen_nproc_min_shared"""
    t, nmax = X.d1()["tgc"], int(X.d1()["gen"]["nproc_max"])
    cg, cc = caps_of(peak_gen, nmax), caps_of(peak_cen, nmax)
    if cg is None or cc is None:
        return dict(ok=False, why="caps refused")
    (mf_g, n_alone, card), (mf_c, _n, _c) = cg, cc
    k = int(t["census_nproc_shared"])
    per_g, per_c = mf_g * card + 512.0, mf_c * card + 512.0
    n_gen = min(int((0.9 * card - k * per_c) // per_g), nmax - k)
    n_host = host_n(max(1, n_gen + k), child_rss(X))
    n_gen = min(n_gen, n_host - k)
    ok = n_gen >= int(t["gen_nproc_min_shared"])
    return dict(ok=bool(ok), n_gen=int(n_gen), k=k, n_gen_alone=int(n_alone), mf_gen=mf_g, mf_census=mf_c, card_mib=card,
                need_mib=n_gen * per_g + k * per_c, limit_mib=0.9 * card, host_rule_n=n_host,
                why="" if ok else "the card / host memory leaves %d generation processes beside %d census processes "
                                  "(minimum %d): the census runs after the generation" % (n_gen, k, int(t["gen_nproc_min_shared"])))


def spawn_census(X, k):
    """the census of TGC_64 as a second driver process (its own cs pool, k at a time) beside the generation"""
    log = open(X.p("log", "census_tgc.log"), "a")
    return subprocess.Popen([PY, "-B", os.path.abspath(__file__), "census_tgc", "--night", X.night, "--sub",
                             os.path.basename(X.D)], env=dict(os.environ, D1_CENSUS_NPROC=str(int(k))), stdout=log,
                            stderr=subprocess.STDOUT, cwd=SI)


def census_ok(X):
    return (rjson(marker(X, "census_tgc"), {}) or {}).get("status") == "ok" and tgc_state(X)[0]


def gen(X, pack=None, spawn=None):
    """B_smoke -> [TGC_64: 3-step run, census beside the generation] -> pack of the selected cases -> [TGC_64 selected,
    packed].  One done marker per case (done/gen_<case>.json: every task of the case good by v2_job.stat_ok)"""
    M = mods()
    pack = pack or M.VJ.pack
    cases = selected_cases(X)
    tgc_pending = TGC in live_cases(X) and not os.path.exists(marker(X, "census_tgc"))
    tgc_unselected = census_ok(X) and not done(X, "select_%s" % TGC)
    todo = [c for c in cases if not done(X, "gen_%s" % c)]
    if not todo and not tgc_pending and not tgc_unselected:
        return 0
    if not os.environ.get("V2_GEN_FREE_GB"):
        say("== STOP gen: V2_GEN_FREE_GB unset (the disk budget of D1 in GB = min(180, free - 150))")
        return RC_CHECK
    rc = bsmoke(X)
    if rc:
        return rc
    t0 = time.time()
    nmax = host_n(int(X.d1()["gen"]["nproc_max"]), child_rss(X))
    child, n_gen, split, packs, sm_ok = None, nmax, None, [], False
    if tgc_pending:
        sm_ok, sm = tgc_smoke(X)
        if not sm_ok:
            census_tgc(X)                                    # records the drop
        elif todo:
            split = card_split(X, (rjson(os.path.join(X.run, "done", "B_smoke.json"), {}) or {}).get("peak_bytes"), sm["peak_bytes"])
            say("TGC_64 census beside the generation: %s" % json.dumps(split))
            if split["ok"]:
                child, n_gen = (spawn or spawn_census)(X, split["k"]), min(nmax, split["n_gen"])
    rc = 0
    if todo:
        rc, brec = do_pack(X, cases, pack, n_gen)
        packs.append(dict(cases=list(cases), rc=rc, nproc_max=n_gen, budget=brec))
    if child is not None:
        packs.append(dict(census_child_rc=child.wait()))
    elif tgc_pending and sm_ok:
        census_tgc(X)                                        # after the generation: the card does not hold both pools
    if rc != RC_CHECK and census_ok(X) and not done(X, "select_%s" % TGC):
        rs = select(X)
        if rs:
            return rs
    cases = selected_cases(X)
    if rc != RC_CHECK and TGC in cases and not done(X, "gen_%s" % TGC) and (not packs or packs[0].get("cases") != cases):
        rc2, brec = do_pack(X, cases, pack, nmax)
        packs.append(dict(cases=list(cases), rc=rc2, nproc_max=nmax, budget=brec))
        rc = rc2 if rc in (0, 1) else rc
    res = {}
    for c in cases:
        res[c] = gen_status(X, c)
        if res[c]["complete"] and not done(X, "gen_%s" % c):
            mark(X, "gen_%s" % c, dict(res[c], pack_rc=rc))
    comp = [c for c in cases if res[c]["complete"]]
    wjson(marker(X, "gen"), dict(ok=len(comp) == len(cases), pack_rc=rc, cases=cases, complete=comp, per_case=res,
                                 budget_gb=os.environ.get("V2_GEN_FREE_GB"), packs=packs, v2_budget=M.VB.load(X.run),
                                 card_split=split, tgc=tgc_state(X), nproc_host_rule=nmax,
                                 rss_children_max_bytes=child_rss(X), wall_s=time.time() - t0, t=time.strftime("%F %T")))
    say("gen: pack rc %s; complete %s of %s; %s" % (rc, comp, cases, {c: "%d/%d" % (v["ok"], v["tasks"]) for c, v in res.items()}))
    if rc == RC_CHECK:
        return RC_CHECK
    if len(comp) == len(cases):
        return 0
    return RC_BUDGET if (rc == RC_BUDGET or any(v["budget_stops"] for v in res.values())) else RC_FAILED


def gen_done_cases(X):
    return [c for c in ORDER if done(X, "gen_%s" % c)]


# ------------------------------------------------------------------------------------------------ index
def index(X):
    M = mods()
    cases = gen_done_cases(X)
    if not cases:
        return RC_FAILED
    old = rjson(marker(X, "index"), {}) or {}
    if old.get("ok") and old.get("cases") == cases:
        return 0
    chk = M.B.index(X.cfg, X.sel, X.data)
    ok, g = index_gate(chk, list(ORDER))
    aud = None
    try:
        M.B.audit(X.data, os.path.join(X.run, "deliver", "precision_audit.csv"))
        aud = "written"
    except Exception as ex:                                  # noqa: BLE001  the audit is a table, not a gate
        os.makedirs(os.path.join(X.run, "deliver"), exist_ok=True)
        aud = "raised %s: %s" % (type(ex).__name__, str(ex)[:200])
    rows = read_csv(os.path.join(X.data, "record_index.csv"))
    pick = pick_map(read_csv(os.path.join(X.sel, "selected_passes_netoff.csv")))
    per = {}
    for c in sorted({r["case"] for r in rows}, key=ORDER.index):
        rs = [r for r in rows if r["case"] == c]
        per[c] = dict(records=len(rs), first=sum(1 for r in rs if pick.get(rkey(r)) == "first"),
                      later=sum(1 for r in rs if pick.get(rkey(r)) == "random"), gen_complete=c in cases)
        if c in cases:
            mark(X, "index_%s" % c, per[c], ok)
    mark(X, "index", dict(cases=cases, gate=g, n_records=chk.get("n_records"), per_case=per, C8_cells_off=len(chk.get("C8_cells_off") or []),
                          audit=aud, record_index=os.path.join(X.data, "record_index.csv"),
                          note="record_index.csv holds the parts of EVERY generation task that wrote one; the cases whose "
                               "generation is complete are listed in 'cases' (only these are prepared and merged)"), ok)
    say("index: %s records, gate %s -> %s" % (chk.get("n_records"), g, "OK" if ok else "CHECK FAILED"))
    return 0 if ok else RC_CHECK


def rkey(r):
    return (r["case"], str(int(r["rung"])), str(int(r["n"])), str(int(r["k"])))


def pick_map(sel_rows):
    return {rkey(p): p["pick"] for p in sel_rows}


# ------------------------------------------------------------------------------------------------ prep
def write_counts(X, csvs, prefix="", sel_csv=None):
    """report/<prefix>record_counts_by_iter_k_band.csv (FROM_LANE_034's columns) and
    report/<prefix>first_gate_open_k_share.csv (per case: first gate-open records at k = 2 / 3 / >= 4 and the share at
    k >= 3; from the prepared records, and beside them from the selection when sel_csv is given)"""
    R = X.p("report")
    os.makedirs(R, exist_ok=True)
    write_csv(os.path.join(R, prefix + "record_counts_by_iter_k_band.csv"), count_rows(csvs), COUNT_COLS)
    sh = []
    ps = read_csv(sel_csv) if sel_csv and os.path.exists(sel_csv) else []
    for c in sorted({p["case"] for p in ps}, key=ORDER.index):
        sh += share_rows(c, "selection (planned records)", [(p["n"], p["k"]) for p in ps if p["case"] == c and p["pick"] == "first"])
    for c, it, path, _lab in csvs:
        if it == "first":
            sh += share_rows(c, "prep (prepared records)", [(r["step"], r["k"]) for r in read_csv(path)])
    write_csv(os.path.join(R, prefix + "first_gate_open_k_share.csv"), sh, SHARE_COLS)
    return sh


def prep_csvs(X):
    return [(c, w, os.path.join(X.p("prep"), w, c, "prep", "%s.csv" % c), "d1_prep_%s" % w) for c, w in prepped(X)]


def prep(X, launch=None):
    cases = [c for c in gen_done_cases(X) if done(X, "index_%s" % c)]
    if not cases:
        return RC_FAILED
    todo = [c for c in cases if not all(done(X, "prep_%s_%s" % (w, c)) for w in WHICH)]
    if not todo:
        return 0
    t0 = time.time()

    def on_done(key, v):
        c, w = key
        if not (v.get("rc_plan") == 0 and v.get("rc") == 0):
            return
        if not done(X, "prep_%s_%s" % (w, c)):
            pj = rjson(os.path.join(v["run"], "prep", "%s.json" % c), {}) or {}
            mark(X, "prep_%s_%s" % (w, c), dict(v, written=pj.get("written"), build_s=pj.get("build_s"),
                                                prep_wall_s=pj.get("wall_s")))
        if all(done(X, "prep_%s_%s" % (w_, c)) for w_ in WHICH) and not done(X, "counts_%s" % c):
            sh = write_counts(X, prep_csvs(X), sel_csv=os.path.join(X.sel, "selected_passes_netoff.csv"))
            mine = [r for r in sh if r["case"] == c and r["set"] == "all" and r["source"].startswith("prep")]
            mark(X, "counts_%s" % c, dict(first_gate_open=mine, table=X.p("report", "record_counts_by_iter_k_band.csv")))
            say("== case %s finished: first gate-open records %s, at k >= 3 %s (share %s); count table rewritten" % (
                c, mine[0]["first_total"] if mine else "?", mine[0]["first_k_ge3"] if mine else "?",
                mine[0]["share_k_ge3"] if mine else "?"))
    res = prep_cases(X, X.data, os.path.join(X.sel, "selected_passes_netoff.csv"), X.p("prep"), todo, "prep", launch=launch,
                     on_done=on_done)
    bad = ["%s %s (plan rc %s, prep rc %s)" % (c, w, v.get("rc_plan"), v.get("rc")) for (c, w), v in res.items()
           if not (v.get("rc_plan") == 0 and v.get("rc") == 0)]
    wjson(marker(X, "prep"), dict(ok=not bad, cases=cases, failed=bad, wall_s=time.time() - t0, t=time.strftime("%F %T"),
                                  rss_children_max_bytes=child_rss(X)))
    say("prep: %d (case, iteration) done now, failed %s" % (len(res) - len(bad), bad))
    if not bad:
        return 0
    return RC_FAILED


def prepped(X):
    return [(c, w) for c in ORDER for w in WHICH if done(X, "prep_%s_%s" % (w, c))]


# ------------------------------------------------------------------------------------------------ merge
def merge(X):
    """index/record_index_d1.csv (the rows of the cases whose generation is complete) and record_index_merged.csv = arm
    A's file byte for byte, then the new rows under arm A's header.  A copy named record_index.csv sits in
    index/merged/ so that j4_data.seed_index(<folder>) reads it; the check runs on the real files"""
    M = mods()
    import j4_data as JD
    cases = gen_done_cases(X)
    if not cases or not done(X, "index"):
        return RC_FAILED
    d1 = X.d1()
    old_p = d1["arma_record_index"]
    hd_old = header_of(old_p)
    cols = list(M.B.INDEX_COLS)
    new = [r for r in read_csv(os.path.join(X.data, "record_index.csv")) if r["case"] in cases]
    I = X.p("index")
    os.makedirs(os.path.join(I, "merged"), exist_ok=True)
    write_csv(os.path.join(I, "record_index_d1.csv"), new, cols)
    old_rows = read_csv(old_p)
    old_rids = [r["rid"] for r in old_rows]
    clash = sorted(set(old_rids) & {r["rid"] for r in new})
    raw = open(old_p, "rb").read()
    eol = b"\r\n" if raw.endswith(b"\r\n") or b"\r\n" in raw[:4096] else b"\n"
    body = csv_text(new, hd_old).split("\r\n", 1)[1].replace("\r\n", eol.decode())
    mp = os.path.join(I, "record_index_merged.csv")
    with open(mp + ".tmp", "wb") as fh:
        fh.write(raw if raw.endswith(eol) else raw + eol)
        fh.write(body.encode())
    os.replace(mp + ".tmp", mp)
    shutil.copyfile(mp, os.path.join(I, "merged", "record_index.csv"))
    write_csv(os.path.join(I, "record_index_merged_roots.csv"),
              [dict(rid=r, data_root=d1["arma_data"]) for r in old_rids] + [dict(rid=r["rid"], data_root=X.data) for r in new],
              ("rid", "data_root"))
    s_old = JD.seed_index(os.path.dirname(old_p))
    s_new = JD.seed_index(os.path.join(I, "merged"))
    moved = [r for r in s_old if s_new.get(r) != s_old[r]]
    new_idx = [s_new[r["rid"]] for r in new if r["rid"] in s_new]
    merged_rows = read_csv(mp)
    chk = dict(old_file=old_p, old_sha256=sha_file(old_p), old_rows=len(old_rows), new_rows=len(new), new_cases=cases,
               merged=mp, merged_rows=len(merged_rows), merged_sha256=sha_file(mp),
               old_bytes_are_prefix=open(mp, "rb").read(len(raw)) == raw,
               header_equal=hd_old == cols, d1_cols_not_in_old_header=[c for c in cols if c not in hd_old],
               old_cols_not_in_d1=[c for c in hd_old if c not in cols], rid_clash=clash,
               seed_index_old_records=len(s_old), seed_index_moved=len(moved), seed_index_moved_examples=moved[:5],
               seed_index_new_records=len(new_idx), seed_index_new_min=min(new_idx) if new_idx else None,
               seed_index_new_max=max(new_idx) if new_idx else None,
               seed_index_new_unique=len(set(new_idx)) == len(new_idx),
               seed_index_new_disjoint=not (set(new_idx) & set(s_old.values())),
               new_not_indexed=sorted({r["case"] for r in new if r["rid"] not in s_new}),
               resolve="rec_file / step_file are relative paths: the rows of arm A resolve under %s, the new rows under "
                       "%s (record_index_merged_roots.csv gives the folder of every rid)" % (d1["arma_data"], X.data))
    ok = bool(not clash and not moved and chk["old_bytes_are_prefix"] and chk["seed_index_new_unique"]
              and chk["seed_index_new_disjoint"] and len(merged_rows) == len(old_rows) + len(new)
              and not chk["new_not_indexed"])
    wjson(os.path.join(I, "merge_check.json"), dict(chk, ok=ok))
    mark(X, "merge", chk, ok)
    say("merge: %d old + %d new rows; seed_index of the old records unchanged: %s; new indices unique and disjoint: %s -> %s"
        % (len(old_rows), len(new), not moved, chk["seed_index_new_unique"] and chk["seed_index_new_disjoint"],
           "OK" if ok else "CHECK FAILED"))
    return 0 if ok else RC_CHECK


# ------------------------------------------------------------------------------------------------ report
COUNT_COLS = ["case", "iteration", "set", "k_bin", "band_0.4-0.6", "band_0.6-1", "band_other", "total", "laptop_copy_dir"]
SUM_KEYS = ("rc", "n_steps", "n_steps_planned", "passes_total", "passes_full", "passes_pieces", "n_full_attempts",
            "full_attempts_rejected", "n_pieces", "n_rhs_passes", "n_krylov_passes", "n_rhs_steps", "wall_steps_s",
            "wall_run_s", "priced")


def count_rows(prep_csvs):
    """prep_csvs [(case, iteration, path, label)] -> the rows of FROM_LANE_034_record_counts_by_iter_k_band.csv:
    set fit = step n % 5 != 0, V = n % 5 == 0; k-bin k=2 / k=3 / k>=4; band from q_k: 0.4 <= q < 0.6, 0.6 <= q < 1, other"""
    mods()
    import j4_common as JC
    out = []
    for case, it, path, label in prep_csvs:
        rows = read_csv(path)
        for st in ("fit", "V"):
            for kb in ("k=2", "k=3", "k>=4"):
                g = [r for r in rows if ("V" if int(r["step"]) % 5 == 0 else "fit") == st and JC.k_bin_of(r["k"]) == kb]
                b = [JC.band8(JC.fnum(r["q_k"])) for r in g]
                n1, n2 = b.count("0.4-0.6"), b.count("0.6-1")
                out.append({"case": case, "iteration": it, "set": st, "k_bin": kb, "band_0.4-0.6": n1, "band_0.6-1": n2,
                            "band_other": len(g) - n1 - n2, "total": len(g), "laptop_copy_dir": label})
    return out


def summary_row(d, base):
    sm = rjson(os.path.join(d, "summary.json"))
    row = dict(base, run_dir=d, recorded=sm is not None)
    for k in SUM_KEYS:
        row[k] = "" if sm is None or sm.get(k) is None else sm.get(k)
    return row


def rc_lines(run, prefix):
    out = {}
    dd = os.path.join(run, "done")
    for f in sorted(os.listdir(dd)) if os.path.isdir(dd) else []:
        if f.startswith(prefix) and f.endswith(".rc"):
            out[f[:-3]] = [ln.split() for ln in open(os.path.join(dd, f)) if ln.strip()]
    return out


def report(X):
    M = mods()
    R = X.p("report")
    os.makedirs(R, exist_ok=True)
    d1 = X.d1()
    pp = prepped(X)
    shares = write_counts(X, prep_csvs(X), sel_csv=os.path.join(X.sel, "selected_passes_netoff.csv"))
    # census: the stored counters of every census run (summary.json of the run folder), as stored
    cen = []
    for c in case_rows(X):
        root = d1["census_runs"][c["census"]].replace("<NIGHT>/d1", X.D)
        for n in M.BA.rungs_all(X.cfg, c["flow"]):
            cen.append(summary_row(M.BA.run_dir(root, c["case"], n), dict(case=c["case"], rung=n, census_of=c["census"])))
    write_csv(os.path.join(R, "cost_census.csv"), cen, ["case", "rung", "census_of", "recorded"] + list(SUM_KEYS) + ["run_dir"])
    # generation: gen_stat + the twin march's stored counters (the newest attempt folder) + the pool's rc lines
    gen_rows = []
    rcl = rc_lines(X.run, "v2gen_")
    import glob
    for c, r, _mx, ns, npass in (gen_tasks(X) if os.path.isdir(X.sel) else []):
        st = rjson(os.path.join(X.data, "gen_stat", "%s_N%04d.json" % (c, r)), {}) or {}
        tw = sorted(glob.glob(os.path.join(X.data, "twin", "*", M.BA.ARM, c, "N%04d" % r, "plain_smoke")), key=os.path.getmtime)
        row = summary_row(tw[-1], dict(case=c, rung=r)) if tw else dict(case=c, rung=r, recorded=False, run_dir="")
        tries = [x for k, v in rcl.items() if k.startswith("v2gen_%s_N%04d" % (c, r)) for x in v]
        row.update(selected_steps=ns, selected_passes=npass, twin_attempt_folders=len(tw), rc_twin=st.get("rc_twin", ""),
                   wall_twin_s=st.get("wall_twin_s", ""), want_steps=st.get("want_steps", ""), got_steps=st.get("got_steps", ""),
                   n_records=st.get("n_records", ""), peak_bytes=st.get("peak_bytes", ""),
                   target_fail=len(st.get("target_fail") or []), budget_stop=bool(st.get("budget_stop")),
                   pool_tries="; ".join("rc %s %s s" % (x[0], x[-1]) for x in tries),
                   label_solve_counters="not recorded (u*, d_tight and the FD-map residual are solved after the march; "
                                        "no counter is stored for them)")
        gen_rows.append(row)
    gen_rows.sort(key=lambda r: (ORDER.index(r["case"]), r["rung"]))
    write_csv(os.path.join(R, "cost_gen.csv"), gen_rows,
              ["case", "rung", "selected_steps", "selected_passes", "want_steps", "got_steps", "n_records", "rc_twin",
               "wall_twin_s", "peak_bytes", "target_fail", "budget_stop", "pool_tries", "twin_attempt_folders", "recorded"]
              + list(SUM_KEYS) + ["label_solve_counters", "run_dir"])
    prows = []
    for c, w in pp:
        m = rjson(marker(X, "prep_%s_%s" % (w, c)), {}) or {}
        prows.append(dict(case=c, iteration=w, records=m.get("records"), written=m.get("written"), bytes=m.get("bytes"),
                          process_wall_s=m.get("wall_s"), t2_prep_wall_s=m.get("prep_wall_s"), scheme_build_s=m.get("build_s"),
                          processes_at_once=m.get("nproc"), resumed=m.get("resumed", ""),
                          rhs_counters="none stored (t2_prep builds the scheme with a 1-step march and evaluates the "
                                       "input channels; it records no RHS counter)"))
    write_csv(os.path.join(R, "cost_prep.csv"), prows, ["case", "iteration", "records", "written", "bytes", "process_wall_s",
                                                         "t2_prep_wall_s", "scheme_build_s", "processes_at_once", "resumed",
                                                         "rhs_counters"])
    walls = []
    for f in sorted(os.listdir(X.p("done"))):
        if f.startswith("phase_") and f.endswith(".json"):
            for s in (rjson(X.p("done", f), {}) or {}).get("segments", []):
                walls.append(dict(phase=f[6:-5], **s))
    write_csv(os.path.join(R, "walls.csv"), walls, ["phase", "job", "segment", "start", "end", "wall_s", "rc"])
    live, tg = live_cases(X), tgc_state(X)
    rep = dict(order=list(ORDER), tgc=dict(included=tg[0], why=tg[1], census=(rjson(marker(X, "census_tgc"), {}) or {}).get("status")),
               cases={c: dict(in_plan=c in live, selected=done(X, "select_%s" % c), gen_complete=done(X, "gen_%s" % c),
                              indexed=done(X, "index_%s" % c), prep_first=done(X, "prep_first_%s" % c),
                              prep_later=done(X, "prep_later_%s" % c), gen=(rjson(marker(X, "gen"), {}) or {}).get("per_case", {}).get(c))
                      for c in ORDER},
               not_recorded=dict(census=[dict(case=r["case"], rung=r["rung"]) for r in cen if not r["recorded"]],
                                 gen=[dict(case=r["case"], rung=r["rung"]) for r in gen_rows if not r["recorded"]]),
               first_gate_open_k=[r for r in shares if r["set"] == "all"],
               quota=d1["quota"], select=dict((k, (rjson(marker(X, "select"), {}) or {}).get(k)) for k in (
                   "per_case", "size_check", "earlier_selection_identical", "quota_settings_in_selection")),
               files=sorted(os.listdir(R)), smoke=rjson(X.p("smoke", "identity.json")), merge=rjson(X.p("index", "merge_check.json")),
               budget=(rjson(marker(X, "gen"), {}) or {}).get("packs"), v2_budget=M.VB.load(X.run) if os.path.isdir(X.run) else None, config_sha256=X.cfg["_sha256"],
               units="counters are the stored ones (summary.json of the run folder: n_rhs_passes, n_krylov_passes, "
                     "n_rhs_steps, passes); nothing is priced here (the lock runs' rule: V2 pricing is hl_job's later "
                     "CPU step); walls are seconds, per process, the card shared (see processes at once)",
               job_wall="the job's START / rc lines in the slurm output; per phase in walls.csv")
    wjson(os.path.join(R, "report.json"), rep)
    mark(X, "report", dict(files=rep["files"], prepped=["%s|%s" % x for x in pp]))
    say("report: %d (case, iteration) counted -> %s" % (len(pp), R))
    return 0


# ------------------------------------------------------------------------------------------------ dry
def dry(X):
    cfg = build_config(X.paths)
    d1 = cfg["d1"]
    print("== D1 plan (nothing is launched or written).  Output root %s" % X.D)
    print("order: %s" % ", ".join(ORDER))
    print("config = bn_config_khk.json (sha %s) + case roots + block 'd1'; sha256 of the text %s" % (
        KHK_SHA[:12], hashlib.sha256(config_text(cfg).encode()).hexdigest()))
    for c in d1["cases"]:
        print("  %-13s flow %-3s kappa0 %-6s census %-5s children via %-8s roots %s" % (
            c["case"], c["flow"], c["kappa0"], c["census"], c["entry"], cfg["a_prime"]["case_roots"][c["case"]]["LTJ_CASE_ROOT"]))
    print("d1 block:\n%s" % json.dumps({k: v for k, v in d1.items() if k != "cases"}, indent=1))
    X._cfg = dict(cfg, _path=X.cfgp, _sha256="(dry)")
    M = mods()
    ns = X.ns()
    print("phases: %s" % ", ".join(PHASES))
    print("smoke gen   : %s" % " ".join(M.VJ.gen_cmd(X.ns(X.p("smoke", "run")), d1["smoke"]["case"], 151,
                                                     X.p("smoke", "run", "data_s"), sel=X.p("smoke", "run", "sel"))))
    print("smoke score : %s" % " ".join([PY, "-B", SCORE, "--src", X.p("smoke", "prep", "first", d1["smoke"]["case"]) + "=first",
                                         "--src", X.p("smoke", "prep", "later", d1["smoke"]["case"]) + "=later", "--cf",
                                         d1["lin_cf"], "--ref-prep", d1["ref_prep"], "--cases", d1["smoke"]["case"], "--out",
                                         X.p("smoke", "identity.json")]))
    rungs = {"TGV": M.BA.rungs_all(cfg, "TGV"), "KH": M.BA.rungs_all(cfg, "KH")}
    print("TGC census  : rungs %s; e.g. %s" % (rungs["TGV"], " ".join(tgc_lock_cmd(X, rungs["TGV"][0], X.p("census_tgc", "runs")))))
    for c in d1["cases"]:
        n = rungs[c["flow"]][0]
        print("gen  %-12s: %s" % (c["case"], " ".join(M.VJ.gen_cmd(ns, c["case"], n, X.data))))
        print("     env keys : %s" % sorted(M.BA.case_env(cfg, c["case"])))
        for w in WHICH:
            run = X.p("prep", w, c["case"])
            print("prep %-5s    : %s" % (w, " ".join(plan_cmd(X, X.data, os.path.join(X.sel, "selected_passes_netoff.csv"),
                                                              run, c["case"], w, 0.0))))
            print("              %s" % " ".join(prep_cmd(X, X.data, run, c["case"])))
    b, z, q = d1["budget"], d1["size"], d1["quota"]
    print("quotas      : HALF (TO_LANE_033): FIT per case %s (full %s), min distinct steps per cell %s (full %s); every "
          "census rung kept" % (q["fit_per_case_per_round"], q["full"]["fit_per_case_per_round"],
                                q["min_distinct_steps_per_cell"], q["full"]["min_distinct_steps_per_cell"]))
    B = os.environ.get("V2_GEN_FREE_GB")
    R = float(os.environ.get("D1_RESERVE_GB") or (b["reserve_gb_per_case"] * b["n_shares"] + b["reserve_other_gb"]))
    print("disk budget : V2_GEN_FREE_GB = D1's budget in GB = min(180, free - 150)  [REQUIRED; now %s]" % (B or "unset"))
    print("              reserve %.0f GB (prepared memmaps %.0f x 4 + %.0f other); generation allowance = (budget - "
          "reserve) x cases / 4, enforced by v2_budget's byte cap (exit 8)" % (R, b["reserve_gb_per_case"], b["reserve_other_gb"]))
    nr, nst = 325, 195
    g, pz = (nr * z["rec_mb"] + nst * z["step_mb"]) / 1e3, nr * z["prep_mb"] / 1e3
    print("size check  : per case at half quota (TO_LANE_033's arithmetic: %d records, %d steps; %s MB per record file, "
          "%s MB per step file, %s MB of memmaps per record): generation %.1f GB + prep %.1f GB = %.1f GB; four cases "
          "%.1f GB" % (nr, nst, z["rec_mb"], z["step_mb"], z["prep_mb"], g, pz, g + pz, 4 * (g + pz)))
    if B:
        sh = (float(B) - R) / b["n_shares"]
        print("              budget %.0f GB: generation share %.1f GB per case (estimate %.1f GB: %s); total estimate "
              "%.1f GB vs budget: %s" % (float(B), sh, g, "fits" if g <= sh else "ABOVE the share: the byte cap will stop it",
                                         4 * (g + pz), "within" if 4 * (g + pz) <= float(B) else "ABOVE"))
    print("              the selection's own counts replace this estimate in done/select.json (size_check) before any array")
    print("TGC_64      : in the plan unless D1_TGC=0, its inputs fail at stage, or its census fails (then dropped, the "
          "other three go on; its budget share stays unused).  Its census runs beside the generation (%d census "
          "processes) when the card and host memory rules leave >= %d generation processes, else after it" % (
              d1["tgc"]["census_nproc_shared"], d1["tgc"]["gen_nproc_min_shared"]))
    return 0


# ------------------------------------------------------------------------------------------------ driver
FN = dict(stage=stage, smoke=smoke, census_tgc=census_tgc, select=select, gen=gen, index=index, prep=prep, merge=merge,
          report=report)


def run_phase(X, p):
    """one phase with its wall recorded (done/phase_<p>.json, one entry per job segment)"""
    t0 = time.time()
    rc = FN[p](X)
    f = X.p("done", "phase_%s.json" % p)
    segs = (rjson(f, {}) or {}).get("segments", [])
    segs.append(dict(job=os.environ.get("SLURM_JOB_ID"), segment=os.environ.get("SLURM_RESTART_COUNT", "0"),
                     start=time.strftime("%F %T", time.localtime(t0)), end=time.strftime("%F %T"), wall_s=time.time() - t0,
                     rc=rc))
    wjson(f, dict(segments=segs))
    return rc


def run_all(X, smoke_only=False):
    """stage -> smoke (gate) -> select -> gen (with TGC_64's census) -> index -> prep -> merge -> report.  A phase whose
    marker is ok is skipped.  stage / smoke / select / index / merge failures stop the job; gen and prep go on with the
    cases that are complete and the job ends with their code (8 budget, 4 failed) after the report"""
    os.makedirs(X.p("done"), exist_ok=True)
    os.makedirs(X.p("log"), exist_ok=True)
    if os.path.exists(X.p("done", "DONE")):
        say("DONE already")
        return 0
    if not smoke_only and not os.environ.get("V2_GEN_FREE_GB"):
        say("== REFUSED: V2_GEN_FREE_GB unset (the disk budget of D1 in GB = min(180, free - 150)); nothing started")
        return RC_CHECK
    late = 0
    for p in ALL_ORDER:
        if smoke_only and p not in ("stage", "smoke"):
            break
        if p in ("stage", "smoke", "select") and done(X, p):
            say("%s: done (resumed)" % p)
            continue
        say("%s: start" % p)
        rc = run_phase(X, p)
        if rc and p in ("gen", "prep") and rc in (RC_BUDGET, RC_FAILED) and gen_done_cases(X):
            say("%s rc %s: goes on with the complete cases %s" % (p, rc, gen_done_cases(X)))
            late = late or rc
            continue
        if rc:
            say("%s rc %s: STOP (no later phase started)" % (p, rc))
            return rc
    if smoke_only:
        say("smoke-only: stage and smoke passed")
        return 0
    if late:
        say("ended with rc %s: not every case is complete (done/gen.json, done/prep.json); a resubmit resumes" % late)
        return late
    with open(X.p("done", "DONE"), "w") as fh:
        fh.write(time.strftime("%c") + "\n")
    say("DONE")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=PHASES + ("all", "dry", "config"))
    ap.add_argument("--night", required=True)
    ap.add_argument("--sub", default="d1")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--out", default=None, help="config: the file to write")
    a = ap.parse_args(argv)
    X = Ctx(a.night, a.sub)
    if a.cmd == "config":
        text = config_text(build_config(X.paths))
        if a.out:
            write_once(a.out, text)
        else:
            sys.stdout.write(text + "\n")
        return 0
    if a.cmd == "dry":
        return dry(X)
    if a.cmd == "all":
        return run_all(X, a.smoke_only)
    os.makedirs(X.p("done"), exist_ok=True)
    return run_phase(X, a.cmd)


if __name__ == "__main__":
    sys.exit(main())
