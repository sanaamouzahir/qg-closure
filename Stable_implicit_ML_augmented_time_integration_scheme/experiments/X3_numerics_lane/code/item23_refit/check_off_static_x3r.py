"""X3 off-identity, static part (spec 0.7 (i)), for the +x3r switch.  Reuses item 1's child harness (check_off_static.CHILD:
fresh process, runner imported, run_entry driven to a setup_process stub that raises BEFORE jax), extended with the
x3r facts: x3r_switch imported?  setname selected?  Function objects O.make_mheat_r2 / O.install_set / F.E1Rule.shat /
Y19.make_cond_nl / C.Kernels `is`-unchanged.
OFF ids (no +x3r): x3r_switch NOT imported, nothing replaced, jax not imported.  ON ids: x3r_switch imported, its
prechecks pass (set validated, production-formula cubic exactness), nothing replaced (the set swap happens later, in
O.install_set, exactly as for +perun).  Refusals: +x3r+perun, +x3r+hermite.
    python check_off_static_x3r.py   -> results/off_static_x3r.json
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
sys.path.insert(0, os.path.join(HERE, "..", "item1_heatpc"))
import check_off_static as A  # noqa: E402

CHILD = A.CHILD.replace('res["x3_imported"] = "x3_heatpc" in sys.modules',
                        'res["x3_imported"] = "x3_heatpc" in sys.modules\n'
                        'res["x3r_imported"] = "x3r_switch" in sys.modules\n'
                        'res["x3r_info"] = sys.modules["x3r_switch"].INFO if "x3r_switch" in sys.modules else None')
assert "x3r_imported" in CHILD

CASES = [
    ("OURS|H1_128|x1000|ext+e36", "off"),
    ("OURS|H1_128|x50|base+e36", "off"),
    ("OURS|TGVm_64|x10|base+e36", "off"),
    ("SMOKE|TGVm_64|x10|n33", "off"),
    ("OURS|H1_128|x1000|ext+e36+perun", "off"),
    ("ONE|H1_128|x10|ts100+e36", "off"),
    ("ONE|H1_128|x90|ts100+e36+x3r", "on"),
    ("OURS|H1_128|x1000|ext+e36+x3r", "on"),
    ("OURS|H1_128|x50|base+e36+x3r", "on"),
    ("OURS|TGVm_64|x10|base+e36+x3r", "on"),
    ("OURS|H1_128|x50|base+e36+x3r+perun", "refuse"),
    ("OURS|H1_128|x50|base+e36+x3r+hermite", "refuse"),
]


def run(eid, expect):
    env = dict(os.environ)
    env.setdefault("E31_LANE", "R")
    code = CHILD % {"cwd": E31C, "eid": eid, "dh": False}
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    if not line:
        return {"eid": eid, "error": (p.stdout + p.stderr)[-1500:], "pass": False}
    r = json.loads(line[0][7:])
    stub = r["reached"].startswith("setup stub")
    if expect == "off":
        ok = stub and not r["x3r_imported"] and not r["jax_imported"] and not r["replaced"]
    elif expect == "on":
        ok = stub and r["x3r_imported"] and not r["jax_imported"] and not r["replaced"] \
            and r["x3r_info"]["set"] == "pe_x3r" and r["x3r_info"]["prechecks"]["max_R_iy"] <= 1 + 1e-12
    else:
        ok = r["reached"].startswith("refused") and not r["jax_imported"]
    r["expect"], r["pass"] = expect, bool(ok)
    return r


def main():
    out = [run(e, x) for e, x in CASES]
    for r in out:
        print(json.dumps({k: r.get(k) for k in ("eid", "expect", "pass", "reached", "x3r_imported", "jax_imported",
                                                "replaced", "objs_checked", "error")}))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "off_static_x3r.json"), "w"), indent=1, default=str)
    ok = all(r["pass"] for r in out)
    print("STATIC OFF CHECK x3r", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
