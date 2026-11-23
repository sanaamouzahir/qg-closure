"""test_alt_flow.py -- laptop test of alt_job's step FLOW (all_steps: stage -> smoke -> runs1 -> train -> runs2 -> price)
with the REAL alt_job / hl_job / hl_driver / eq_job code and only the GPU work replaced (the child processes, the pool,
the pricer, the bit-for-bit comparison): every line of the step functions runs once before the GPU job does.
python -B test_alt_flow.py
 (1) a clean pass: both tracks; 83 runs pooled before training with the record folders in the child environment, 4
     trainers launched together, 32 runs after training with the kept checkpoints in the environment, alt_runs.csv has
     one row per planned run (115), exit code 0; a second call resumes (smoke and trainers not repeated)
 (2) the arm F smoke chain fails (the record run is not HERM bit for bit): track H still runs (64 runs), no training,
     exit code 7, the reason is in smoke_alt.json
 (3) a hybrid smoke run fails: STOP before any run (exit code 5)
 (4) track H only: no record run, no training, 64 rows"""
import csv
import json
import os
import shutil
import sys
import tempfile
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import alt_job as AJ  # noqa: E402
J, J8, J10 = AJ.J, AJ.J8, AJ.J10

NF = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


class World(object):
    """the replaced GPU work; counts what the job asked for"""

    def __init__(self, hl, fail_variant=None, identity_ok=True):
        self.hl, self.fail_variant, self.identity_ok = hl, fail_variant, identity_ok
        self.smoke, self.pools, self.trainers, self.calls = [], [], [], []

    def stage10(self, a):
        J.wjson(os.path.join(a.hl, "done", "stage10.json"), dict(ok=True, tree_commit=J.tree()))
        return 0

    def _finish(self, d):
        os.makedirs(os.path.join(d, "hl_records"), exist_ok=True)
        for f in ("runs.csv", "hl_rec.json"):
            open(os.path.join(d, "hl_records", f), "w").write("{}")
        J.wjson(os.path.join(d, "summary.json"), dict(rc=6))

    def call(self, cmd, env=None, cwd=None):
        self.calls.append(cmd)
        if "alt_train.py" in cmd[2]:
            if cmd[3] == "train":
                out = cmd[cmd.index("--out") + 1]
                os.makedirs(out, exist_ok=True)
                J.wjson(os.path.join(out, "result.json"), dict(ok=True, select_loss=-0.5, killed=False,
                                                               f=dict(median=2.0), peak_bytes=None))
                self.trainers.append((cmd[cmd.index("--kind") + 1], env.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
                                      cmd[cmd.index("--epochs") + 1]))
            return 0
        v, N, case = cmd[cmd.index("--variant") + 1], int(cmd[cmd.index("--N") + 1]), cmd[cmd.index("--case") + 1]
        d = AJ.run_dir(self.hl, "smoke", case, v, N, True)
        self._finish(d)
        J.wjson(os.path.join(d, "alt_variant.json"), dict(exit_wraps_variant=True, alt=dict(cnt=dict(records=3,
                                                                                                    nn_calls=4))))
        self.smoke.append((case, v, dict(env or {})))
        return 6

    def popen(self, cmd, env=None, cwd=None, stdout=None, stderr=None):
        self.call(cmd, env=env)
        return types.SimpleNamespace(wait=lambda: 0)

    def checks_of(self, hl, case, arm, N, d, rc, short):
        bad = self.fail_variant and ("/%s/" % AJ.AP.tag(self.fail_variant)) in d.replace(os.sep, "/")
        r = dict(ok=not bad, failed=[], missing=[], C=(None if bad else 100.0), peak_bytes=1.5e9, nof="rc 6")
        return r, dict(C=100.0, err_rel_l2=1e-8, err_scheme_norm=1e-8, counted_steps=N - 3, passes_total=4 * N)

    def pool(self, a, rows, label, env_of):
        envs = [env_of(*r) for r in rows]
        self.pools.append((label, list(rows), envs))
        for (track, split, case, v, N) in rows:
            d = AJ.run_dir(a.hl, "runs", case, v, N)
            self._finish(d)
            J.wjson(os.path.join(d, "alt_variant.json"), dict(alt=dict(cnt=dict(used=5, quintic=6, records=40),
                                                                        f_used=dict(median=2.5, n=5))))
        return 0


def run(tracks, **kw):
    hl = tempfile.mkdtemp(prefix="alt_f_")
    w = World(hl, **kw)
    keep = (J10.stage10, AJ.subprocess.call, AJ.subprocess.Popen, J8.checks_of, AJ._pool, J.identity_compare,
            J.nof_accept, os.environ.get("RUN_TREE_COMMIT"))
    os.environ["RUN_TREE_COMMIT"] = "testtree"
    J10.stage10, AJ.subprocess.call, AJ.subprocess.Popen = w.stage10, w.call, w.popen
    J8.checks_of, AJ._pool = w.checks_of, w.pool
    J.identity_compare = lambda a, b: dict(ok=w.identity_ok, why="" if w.identity_ok else "passes.csv differs",
                                           passes=dict(identical=w.identity_ok))
    J.nof_accept = lambda d, rc: (True, "rc 6")
    try:
        a = types.SimpleNamespace(hl=hl, run1="RUN1", run7="RUN7", tracks=tuple(tracks))
        os.makedirs(os.path.join(hl, "done"), exist_ok=True)
        rc = AJ.all_steps(a)
        rc2 = AJ.all_steps(types.SimpleNamespace(hl=hl, run1="RUN1", run7="RUN7", tracks=tuple(tracks))) if not rc else None
    finally:
        (J10.stage10, AJ.subprocess.call, AJ.subprocess.Popen, J8.checks_of, AJ._pool, J.identity_compare,
         J.nof_accept) = keep[:7]
        if keep[7] is None:
            os.environ.pop("RUN_TREE_COMMIT", None)
        else:
            os.environ["RUN_TREE_COMMIT"] = keep[7]
    f = os.path.join(hl, "report", "alt_runs.csv")
    rows = list(csv.DictReader(open(f, encoding="utf-8"))) if os.path.exists(f) else []
    sm = json.load(open(os.path.join(hl, "done", "smoke_alt.json")))
    return rc, rc2, w, rows, sm, hl


def main():
    made = []
    try:
        rc, rc2, w, rows, sm, hl = run(("H", "F"))
        made.append(hl)
        p1, p2 = w.pools[0], w.pools[1]
        gen_env = [e for r, e in zip(p1[1], p1[2]) if r[0] == "Fgen"]
        sv = [v for _, v, _ in w.smoke]
        check("(1) smoke ran %d runs %s; tracks %s" % (len(sv), sv, sm["tracks_run"]),
              sv == ["herm", "u0mem:1", "aa_u0mem:2", "aa_u0:2:4", "aa:3", "rec:1:3", "rec:1:3", "nn1:F", "nn1:Fm",
                     "aa_nn1:1:Fm"] and sm["ok"] and sm["tracks_run"] == ["H", "F"]
              and all(e.get("ALT_NN1_F") and e.get("ALT_NN1_Fm") for _, v, e in w.smoke if "nn1" in v)
              and [e.get("ALT_REC_DIR") is not None for _, v, e in w.smoke if v == "rec:1:3"] == [True, True])
        check("(1) runs before training: %d (%d record runs, each with its own record folder under data_f and the budget "
              "folder)" % (len(p1[1]), len(gen_env)), len(p1[1]) == 83 and len(gen_env) == 19
              and len({e["ALT_REC_DIR"] for e in gen_env}) == 19 and all(e["ALT_REC_RUN"] == hl for e in gen_env)
              and all(os.path.join(hl, "data_f") in e["ALT_REC_DIR"] for e in gen_env)
              and os.path.exists(os.path.join(hl, "gen_budget.json")))
        main_tr = [t for t in w.trainers if t[2] == str(AJ.EPOCHS)]
        check("(1) training: %d smoke trainings at the production cap, then %d trainers at %s of the card each" % (
            len(w.trainers) - len(main_tr), len(main_tr), main_tr[0][1] if main_tr else None),
              len(main_tr) == 4 and len(w.trainers) == 6 and all(t[1] == AJ.TRAIN_FRACTION for t in w.trainers)
              and sorted(t[0] for t in main_tr) == ["F", "F", "Fm", "Fm"])
        check("(1) runs after training: %d, checkpoints in the environment; csv %d rows (%d ok), exit code %s" % (
            len(p2[1]), len(rows), sum(r["ok"] == "True" for r in rows), rc),
              len(p2[1]) == 32 and all(e.get("ALT_NN1_F") and e.get("ALT_NN1_Fm") for e in p2[2]) and len(rows) == 115
              and all(r["ok"] == "True" for r in rows) and not rc
              and {r["track"] for r in rows} == {"H", "Fgen", "F"}
              and all(r["f_used_median"] == "2.5" and r["alt_used"] == "5" for r in rows))
        check("(1) resumed call: exit code %s, smoke not repeated (%d runs), no new trainer (%d)" % (
            rc2, len(w.smoke), len(w.trainers)), not rc2 and len(w.smoke) == 10 and len(w.trainers) == 6)
        rc, _, w, rows, sm, hl = run(("H", "F"), identity_ok=False)
        made.append(hl)
        check("(2) arm F chain fails in the smoke: exit code %s, tracks run %s, reason %r, %d pooled runs, %d trainers, "
              "%d rows" % (rc, sm["tracks_run"], sm["armF_failed"], len(w.pools[0][1]), len(w.trainers), len(rows)),
              rc == 7 and sm["tracks_run"] == ["H"] and "bit for bit" in sm["armF_failed"] and len(w.pools) == 1
              and len(w.pools[0][1]) == 64 and not w.trainers and len(rows) == 64)
        rc, _, w, rows, sm, hl = run(("H", "F"), fail_variant="aa_u0mem:2")
        made.append(hl)
        check("(3) a hybrid fails in the smoke: exit code %s, no pooled run (%d), no table" % (rc, len(w.pools)),
              rc == 5 and not w.pools and not rows and not sm["ok"])
        rc, _, w, rows, sm, hl = run(("H",))
        made.append(hl)
        check("(4) track H only: exit code %s, %d runs, %d trainers, %d rows, no record smoke" % (
            rc, len(w.pools[0][1]), len(w.trainers), len(rows)),
              not rc and len(w.pools) == 2 and len(w.pools[0][1]) == 64 and not w.trainers and len(rows) == 64
              and not any(v.startswith("rec") for _, v, _ in w.smoke))
    finally:
        for d in made:
            shutil.rmtree(d, ignore_errors=True)
    print("test_alt_flow: %d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
