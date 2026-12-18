"""test_paa.py -- laptop tests of the comparator jobs' pure-python parts (no jax): the family-B cut, the task lists,
the ladder at 64^3, the ARK3 warm-class extraction, the plan rows, the error / reference-check arithmetic on synthetic
states.  Run with S5_CODE_ROOT = a checkout of the deployed tree.   python -I test_paa.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OK = []


def check(name, cond, info=""):
    OK.append((name, bool(cond)))
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, info))


def run(code, env):
    e = dict(os.environ, **env)
    r = subprocess.run([sys.executable, "-I", "-c", code], cwd=HERE, env=e, capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


PRE = "import sys, os; sys.path[:0] = [%r, os.path.join(os.environ['S5_CODE_ROOT'], 'experiments', 'S5_3d', " \
      "'paper_anchored_herm_20261206')]\n" % HERE

# 1 the cut, applied in memory: B at 64^3, t 5, 2 rungs ratio 2, dt at dx 1/64; A / C untouched
rc, out, err = run(PRE + """
import pa_spec as P
A0, C0 = dict(P.FAM['A']), dict(P.FAM['C'])
import pab_spec as B
rec = B.apply(P); B.apply(P)
rg = P.rungs('B')
import json
print(json.dumps(dict(N=P.FAM['B']['N'], shape=P.FAM['B']['shape'], T=P.T_END, save=P.T_SAVE['B'], rg=rg,
  A_same=(A0 == P.FAM['A']), C_same=(C0 == P.FAM['C']), CA=P.CFL['A'], order=P.ORDER_3D,
  coefB2=P.coef_estimate('B2'), coefB4=P.coef_estimate('B4'))))
""", dict(PAB_CUT="1"))
d = json.loads(out) if rc == 0 else {}
check("cut grid 64^3", d.get("N") == 64 and tuple(d.get("shape", ())) == (64, 64, 64), err[-300:])
check("cut t_end 5 / saves", d.get("T") == 5.0 and d.get("save") == [0.0, 1.0, 2.0, 4.0, 5.0])
rg = d.get("rg") or []
check("2 rungs, dt ratio 2", len(rg) == 2 and abs(rg[1][1] * 2 - rg[0][1]) / rg[0][1] < 0.01, rg)
# native N 320 / 640 per window 0.767 at dx 1/64 (the six-KH comparator rungs): dt ~ 0.767/320, 0.767/640
check("rungs = six-KH N 320 / 640", rg and abs(rg[0][1] - 0.767 / 320) / (0.767 / 320) < 0.05
      and abs(rg[1][1] - 0.767 / 640) / (0.767 / 640) < 0.05, [r[1] for r in rg])
check("A and C untouched", d.get("A_same") and d.get("C_same"))
check("3-D order = B0 B1 B2 B4", d.get("order") == ["B0", "B1", "B2", "B4"], d.get("order"))

# 2 pab_run: tasks with 2 rungs, children re-enter pab_run, T_END 5
rc, out, err = run(PRE + """
import pab_run, pa_run, json
print(json.dumps(dict(t=pa_run.tasks('3d'), T=pa_run.T_END, f=os.path.basename(pa_run.__file__))))
""", dict(PAB_CUT="1", PA_CASES="B0,B1,B2,B4"))
d = json.loads(out) if rc == 0 else {}
want = ["ref:B0:h", "ref:B0:h2"] + sum([["herm:%s:0" % c, "herm:%s:1" % c, "ref:%s:h" % c, "ref:%s:h2" % c]
                                       for c in ("B1", "B2", "B4")], [])
check("pab_run tasks", d.get("t") == want, (d.get("t"), err[-300:]))
check("pab_run T_END 5, children re-enter pab_run", d.get("T") == 5.0 and d.get("f") == "pab_run.py")
rc, out, err = run(PRE + "import pab_run\n", dict(PAB_CUT=""))
check("pab_run refuses without PAB_CUT", rc != 0)

# 3 pa_ark plans: JOB 2 rows / JOB 1 rows; mode guard
rc, out, err = run(PRE + """
import pa_ark as A, json
print(json.dumps([list(r) for r in A.plan_rows('/RUN')]))
""", dict(PAA_JOB="2", PAB_CUT=""))
rows = json.loads(out) if rc == 0 else []
n = len(rows)
check("JOB 2 rows: A0-A5 x4 + C0 x4 + C1 x4 + 5 cases x3 = 47", n == 47, (n, err[-300:]))
check("JOB 2 C1 = rungs 0-3, campaign_2d_5, t 4 (18 Dec)",
      sorted(r[2] for r in rows if r[1] == "C1") == [0, 1, 2, 3]
      and all(r[0].endswith("campaign_2d_5") and r[3] == 4.0 for r in rows if r[1] == "C1"))
check("JOB 2 t_end: 3-D and C0 8, others 4", all((r[3] == 8.0) == (r[1][0] == "A" or r[1] == "C0") for r in rows))
rc, out, err = run(PRE + """
import pa_ark as A, json
print(json.dumps([list(r) for r in A.plan_rows('/RUN')]))
""", dict(PAA_JOB="1", PAB_CUT="1"))
rows1 = json.loads(out) if rc == 0 else []
check("JOB 1 rows: B1 B2 B4 x 2 rungs, t 5, src = RUN", len(rows1) == 6 and all(r[0] == "/RUN" and r[3] == 5.0
                                                                                 for r in rows1), (rows1, err[-200:]))
rc, out, err = run(PRE + "import pa_ark as A; A.job()\n", dict(PAA_JOB="1", PAB_CUT=""))
check("JOB 1 without the cut refused", rc != 0)
rc, out, err = run(PRE + "import pa_ark as A; A.job()\n", dict(PAA_JOB="2", PAB_CUT="1"))
check("JOB 2 with the cut refused", rc != 0)

# 4 the ARK3 warm class: cut from hfa.py, compiles, is the function alone
rc, out, err = run(PRE + """
import pa_ark as A
s = A.ark3_warm_source()
ns = {}
exec(compile(s, 'x', 'exec'), ns)
print(s.splitlines()[0]); print(callable(ns['ark3_warm_class'])); print(s.count('\\ndef '))
""", dict(PAA_JOB="2", PAB_CUT=""))
lines = out.splitlines()
check("ARK3 warm source extracted", rc == 0 and lines[:3] == ["def ark3_warm_class(base_cls):", "True", "0"],
      (lines, err[-300:]))

# 5 errors + reference check on synthetic states (numpy only)
rc, out, err = run(PRE + r"""
import numpy as np, json, os, tempfile
import pa_ark as A
T = tempfile.mkdtemp()
src = os.path.join(T, 'camp'); out = os.path.join(T, 'run')
def save(d, t, U):
    os.makedirs(d, exist_ok=True); np.save(os.path.join(d, 'state_t%s.npy' % (('%g' % t).replace('.', 'p'))), U)
rng = np.random.default_rng(0)
base = {t: rng.standard_normal((5, 4, 4, 4)) for t in (4.0, 8.0)}
for t, U in base.items():
    save(os.path.join(src, 'runs', 'A1', 'ref_h2'), t, U)
    save(os.path.join(src, 'runs', 'A1', 'ref_h'), t, U * (1 + 1e-9))                 # ref error ~1.1e-9
    save(os.path.join(src, 'runs', 'A1', 'rung0'), t, U * (1 + 1e-6))                 # HERM 1e-6
    save(os.path.join(out, 'runs', 'A1', 'ark3_rung0'), t, U * (1 + 2e-6))
    save(os.path.join(out, 'runs', 'A1', 'ark4_rung0'), t, U * (1 + 5e-9))            # ark4 5e-9 -> floor fails
for s in ('ark3', 'ark4'):
    os.makedirs(os.path.join(out, 'runs', 'A1', s + '_rung0'), exist_ok=True)
    A.wjson(os.path.join(out, 'runs', 'A1', s + '_rung0', 'end.json'), dict(status='ok', result='completed', t_reached=8.0))
A.wjson(os.path.join(out, 'plan.json'), dict(job='2', tasks=[dict(task='%s:A1:0' % s, src=src, case='A1', rung=0,
        t_end=8.0, scheme=s) for s in ('ark3', 'ark4')]))
class a: pass
a.out = out
A.errors(a)
rows = A.rjson(os.path.join(out, 'report', 'errors_ark.json'))
chk = A.rjson(os.path.join(out, 'REF_CHECK.json'))['rows']
print(json.dumps(dict(rows=[(r['t'], r['method'], round(r['rel_l2'] / 1e-9, 2)) for r in rows if 'method' in r], miss=[r['t'] for r in rows if 'note' in r],
                      chk=[(c['t'], c['converged'], round(c['ref_floor'] / 1e-9, 3)) for c in chk])))
""", dict(PAA_JOB="2", PAB_CUT="", PAA_SRC_ROOT="/nonexistent"))
d = json.loads(out.splitlines()[-1]) if rc == 0 else {}
r = {(t, m): v for t, m, v in d.get("rows", [])}
check("errors: HERM 1e-6, ARK3 2e-6, ARK4 5e-9 (relative)", rc == 0 and abs(r.get((8.0, "herm"), 0) - 1000) < 1
      and abs(r.get((8.0, "ark3"), 0) - 2000) < 1 and abs(r.get((8.0, "ark4"), 0) - 5) < 0.01, (d, err[-400:]))
c = d.get("chk") or []
check("t 3.5 reference missing -> noted, not compared", d.get("miss") == [3.5])
check("reference floor (8/7) 1e-9 and NOT converged vs ARK4 5e-9 (needs <= 5e-10)",
      len(c) == 1 and all(abs(x[2] - 8 / 7) < 1e-3 and x[1] is False for x in c), c)

# 6 stage dt check (18 Dec): comparator dt (ref_h meta rungs) == HERM meta dt; a mismatch refuses
rc, out, err = run(PRE + r"""
import json, os, tempfile
import pa_ark as A
T = tempfile.mkdtemp(); src = os.path.join(T, 'camp')
dts = [0.0003831417624521073, 0.00026881720430107527]
A.wjson(os.path.join(src, 'runs', 'C1', 'ref_h', 'meta.json'), dict(flux_d=0.3, rungs=[[0.5, dts[0], 261, 1], [0.35, dts[1], 372, 1]]))
A.wjson(os.path.join(src, 'scaled.json'), dict(C1=dict(coef_final=0.0125, nu_final=1e-4)))
for r, dt in ((0, dts[0]), (1, dts[1] * (1 + 1e-15))):
    A.wjson(os.path.join(src, 'runs', 'C1', 'rung%d' % r, 'meta.json'), dict(dt=dt, coef=0.0125, flux_d=0.3))
hm = lambda r: os.path.join(src, 'runs', 'C1', 'rung%d' % r, 'meta.json')
print(json.dumps(dict(ok0=A.dt_check(src, 'C1', 0, hm(0)), bad1=A.dt_check(src, 'C1', 1, hm(1)),
                      out2=A.dt_check(src, 'C1', 2, hm(1)))))
""", dict(PAA_JOB="2", PAB_CUT=""))
d = json.loads(out.splitlines()[-1]) if rc == 0 else {}
check("dt check: equal -> no refusal", d.get("ok0") == [], (d, err[-300:]))
check("dt check: 1 ulp off -> refused", len(d.get("bad1") or []) == 1 and "dt" in d["bad1"][0], d)
check("dt check: rung not in the ladder -> refused", len(d.get("out2") or []) == 1, d)

print("\n%d / %d passed" % (sum(v for _, v in OK), len(OK)))
sys.exit(0 if all(v for _, v in OK) else 1)
