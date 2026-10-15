"""X3 off-identity, static part (spec 0.7 (i)), for items 1 and 4.  No jax (blocked on this laptop), no files written.

For each entry id, in a FRESH python process: import the runner (e31_run, or the DH runner), snapshot sys.modules and the
function objects O.make_mheat_r2, F.E1Rule.shat, O.install_set, Y19.make_cond_nl (+ C.Kernels when e6_core is loaded),
then call run_entry(eid) with side-effect stubs (done -> False, claim -> True, attempts_bump -> 1, write -> captured)
and a setup_process / Z._imports stub that raises StopStub BEFORE jax is imported.  Reports: new modules, replaced
function objects, jax imported?  OFF ids (no X3 token) must show: no x3_heatpc / wins_arms module, all objects `is`
unchanged.  ON ids are positive controls (x3_heatpc imported for X3 tokens; wins_arms for E1 tokens; the parse accepts
them; mutually exclusive combinations refused).
    python check_off_static.py
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E31C = os.path.join(EXP, "E31_lock_scheme", "code")

CHILD = r'''
import json, os, sys
os.chdir(%(cwd)r); sys.path.insert(0, %(cwd)r)
eid = %(eid)r
dh = %(dh)r
class StopStub(Exception):
    pass
if dh:
    import e31_dh as R
    Z = R.Z
    Y19 = Z.Y19
    O = None
else:
    import e31_run as R
    Z, O = R.Z, R.O
    Y19 = sys.modules.get("e19_gpu")
F = sys.modules.get("e15_gpu")
def objs():
    d = {}
    if O is not None:
        d["O.make_mheat_r2"] = O.make_mheat_r2
        d["O.install_set"] = O.install_set
    if F is not None and hasattr(F, "E1Rule"):
        d["F.E1Rule"] = F.E1Rule
        d["F.E1Rule.shat"] = getattr(F.E1Rule, "shat", None)
    if Y19 is not None:
        d["Y19.make_cond_nl"] = Y19.make_cond_nl
    if "e6_core" in sys.modules:
        d["C.Kernels"] = sys.modules["e6_core"].Kernels
    return d
m0 = set(sys.modules)
o0 = objs()
R.done = lambda e: False
R.claim = lambda e: True
R.attempts_bump = lambda e, d: 1
W = []
R.write = lambda e, row: W.append(row)
def stop(*a, **k):
    raise StopStub()
if dh:
    Z._imports = stop
    R.prereqs = lambda e: []
else:
    R.setup_process = stop
res = {"eid": eid}
try:
    rc = R.run_entry(eid)
    res["reached"] = "returned %%r" %% (rc,)
except StopStub:
    res["reached"] = "setup stub (before jax)"
except AssertionError as ex:
    res["reached"] = "refused: AssertionError %%s" %% str(ex)[:160]
new = sorted(set(sys.modules) - m0)
o1 = objs()
res["new_modules"] = [m for m in new if not m.startswith(("encodings", "_"))]
res["x3_imported"] = "x3_heatpc" in sys.modules
res["wins_imported"] = "wins_arms" in sys.modules
res["jax_imported"] = "jax" in sys.modules
res["replaced"] = sorted(k for k in o0 if o1.get(k) is not o0[k])
res["objs_checked"] = sorted(o0)
res["writes"] = [str(w)[:160] for w in W]
print("RESULT " + json.dumps(res))
'''

CASES = [  # (eid, dh, expect)
    ("OURS|H1_128|x1000|ext+e36", False, "off"),
    ("OURS|H1_128|x50|base+e36", False, "off"),
    ("OURS|H1_128|x1000|ext+e36+e1f1", False, "wins"),
    ("OURS|H1_128|x1000|ext+e36+mgpc", False, "x3"),
    ("OURS|H1_128|x1000|ext+e36+chebpc", False, "x3"),
    ("OURS|H1_128|x1000|ext+e36+mgpcp", False, "x3"),
    ("OURS|H1_128|x1000|ext+e36+e1f001", False, "wins"),
    ("OURS|H1_128|x1000|ext+e36+e1f0001", False, "wins"),
    ("OURS|H1_128|x1000|ext+e36+mgpc+chebpc", False, "refuse"),
    ("OURS|H1_128|x1000|ext+e36+mgpc+fftpc", False, "refuse"),
    ("OURS|H1_128|x1000|ext+e36+e1f001+e1f0001", False, "refuse"),
    ("OURS|H1_128|x1000|ext+e36+e1f1+e1f001", False, "refuse"),
    ("SPL|H1_128|x1000", True, "off"),
]


def run(eid, dh, expect):
    cwd = os.path.join(E31C, "DH") if dh else E31C
    env = dict(os.environ)
    env.setdefault("E31_LANE", "R")
    code = CHILD % {"cwd": cwd, "eid": eid, "dh": dh}
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    if not line:
        return {"eid": eid, "error": (p.stdout + p.stderr)[-1500:]}, False
    r = json.loads(line[0][7:])
    if expect == "off":
        ok = (not r["x3_imported"] and not r["wins_imported"] and not r["jax_imported"] and not r["replaced"]
              and r["reached"].startswith("setup stub"))
    elif expect == "x3":
        ok = r["x3_imported"] and not r["jax_imported"] and not r["replaced"] and r["reached"].startswith("setup stub")
    elif expect == "wins":
        ok = r["wins_imported"] and not r["x3_imported"] and not r["jax_imported"] and not r["replaced"] \
            and r["reached"].startswith("setup stub")
    else:
        ok = r["reached"].startswith("refused") and not r["jax_imported"]
    r["expect"], r["pass"] = expect, bool(ok)
    return r, ok


def main():
    allok = True
    out = []
    for eid, dh, ex in CASES:
        r, ok = run(eid, dh, ex)
        allok &= ok
        out.append(r)
        print(json.dumps({k: r.get(k) for k in ("eid", "expect", "pass", "reached", "x3_imported", "wins_imported",
                                                "jax_imported", "replaced", "objs_checked", "error")}), flush=True)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "out", "off_static.json"), "w"), indent=1)
    print("STATIC OFF CHECK", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
