"""X4 off-identity, static part: ids WITHOUT +hems / +embest / +embnd never import x4s_switch, leave EMB off and
HEMS empty, replace no function object, and reach setup_process before jax exactly as before.  Reuses X3 item 1's
fresh-process child harness (run_entry driven to a setup_process stub that raises BEFORE jax; side effects stubbed).
ON ids are positive controls (module imported, numerators / EW_om loaded and their checks passed); refusals raise at
parsing.  The dynamic part (CPU runner identity, bitwise) is the E36 e36_lap.py idS harness.
    python x4s_check_off.py  -> ../checks/off_static_x4s.json
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
sys.path.insert(0, os.path.join(EXP, "X3_numerics_lane", "code", "item1_heatpc"))
import check_off_static as A  # noqa: E402

ADD = ('res["x3_imported"] = "x3_heatpc" in sys.modules\n'
       'res["x4s_imported"] = "x4s_switch" in sys.modules\n'
       'res["emb"] = {k: (v if k != "mod" else (v is not None)) for k, v in R.EMB.items() if k != "ewom"}\n'
       'res["hems_loaded"] = R.HEMS["coef"] is not None\n'
       'res["hems_info"] = R.HEMS["info"]\n'
       'res["herm_step_defaults"] = list(R.hermite_step.__defaults__)\n'
       'res["x4x"] = {"edeg3": (R.X4X["edeg3"] or {}).get("set"), "p9": R.X4X["p9"]}\n'
       'res["deg3_imported"] = "x4s_deg3" in sys.modules\n'
       'res["p9_imported"] = "x4s_p9" in sys.modules\n'
       'res["hpred_flag"] = R.HPRED["on"]\n')
CHILD = A.CHILD.replace('res["x3_imported"] = "x3_heatpc" in sys.modules\n', ADD)
assert "x4s_imported" in CHILD

CASES = [
    ("SMOKE|TGVm_64|x10|n36", "off"),
    ("OURS|H1_128|x50|base+e36", "off"),
    ("OURS|H1_128|x1000|ext+e36+e1f001", "off"),
    ("OURS|HOT_64|x200|base+e36", "off"),
    ("OURS|HOT_64|x200|base+e36+perun", "off"),
    ("OURS|HOT_64|x200|base+e36+hermite", "off"),
    ("OURS|TGVm_64|x10|base+e36+x3r", "off"),
    ("OURS|HOT_64|x200|base+e36+hems", "hems"),
    ("OURS|HOT_64|x200|base+e36+perun+hems", "hems"),
    ("SMOKE|HOT_64|x200|n3+e36+hems", "hems"),
    ("OURS|H1_128|x50|base+e36+embest", "embest"),
    ("OURS|H1_128|x50|base+e36+embnd", "embnd"),
    ("OURS|H1_128|x1000|ext+e36+e1f1+embnd", "embnd"),
    ("OURS|HOT_64|x200|base+e36+hems+embest", "hems+embest"),
    ("OURS|HOT_64|x200|base+e36+edeg3+hems", "edeg3+hems"),
    ("OURS|HOT_64|x200|base+e36+edeg3", "edeg3"),
    ("OURS|HOT_64|x200|base+e36+hpred", "hpred"),
    ("OURS|HOT_64|x200|base+e36+psbdf2", "psbdf2"),
    ("OURS|TGVL_64|x100|ext+e36+p9pc", "p9"),
    ("OURS|TGVL_64|x100|ext+e36+p9pc20", "p9"),
    ("OURS|TGVL_64|x100|ext+e36+hpred", "hpred"),
    ("OURS|HOT_64|x200|base+e36+edeg3+perun", "refuse"),
    ("OURS|HOT_64|x200|base+e36+edeg3+hermite", "refuse"),
    ("OURS|H1_128|x50|base+e36+edeg3+embest", "refuse"),
    ("OURS|TGVL_64|x100|ext+e36+p9pc+p9pc20", "refuse"),
    ("OURS|TGVL_64|x100|ext+e36+psbdf2", "refuse"),
    ("OURS|H1_128|x50|base+e36+hpred+psbdf2", "refuse"),
    ("OURS|H1_128|x50|base+e36+embest+embnd", "refuse"),
    ("OURS|HOT_64|x200|base+e36+hems+hermite", "refuse"),
    ("OURS|TGVm_64|x10|base+e36+x3r+hems", "refuse"),
    ("XDUMP|H1_128|x50|n3+e36+embest", "refuse"),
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
    clean = stub and not r["jax_imported"] and not r["replaced"]
    if expect == "off":
        ok = clean and not r["x4s_imported"] and not r["emb"]["on"] and not r["hems_loaded"] \
            and r["herm_step_defaults"] == [None, None] and not r["deg3_imported"] and not r["p9_imported"] \
            and not r["hpred_flag"] and r["x4x"] == {"edeg3": None, "p9": None}
    elif expect == "edeg3+hems":
        ok = clean and r["deg3_imported"] and r["x4x"]["edeg3"] == "pe_deg3" and r["hems_loaded"] \
            and r["hems_info"]["set"] == "pe_deg3" and r["hems_info"]["conditions"]["ok"]
    elif expect == "edeg3":
        ok = clean and r["deg3_imported"] and r["x4x"]["edeg3"] == "pe_deg3" and not r["hems_loaded"]
    elif expect == "hpred":
        ok = clean and r["x4s_imported"] and r["hpred_flag"] and not r["emb"]["on"]
    elif expect == "psbdf2":
        ok = clean and r["x4s_imported"] and not r["hpred_flag"]
    elif expect == "p9":
        ok = clean and r["p9_imported"] and r["x4x"]["p9"] in (10, 20)
    elif expect == "hems":
        ok = clean and r["x4s_imported"] and r["hems_loaded"] and not r["emb"]["on"] \
            and r["hems_info"]["conditions"]["ok"]
    elif expect in ("embest", "embnd"):
        want = "rational" if expect == "embest" else "bound"
        ok = clean and r["x4s_imported"] and r["emb"]["on"] and r["emb"]["mode"] == want and not r["hems_loaded"]
    elif expect == "hems+embest":
        ok = clean and r["x4s_imported"] and r["emb"]["on"] and r["hems_loaded"]
    else:
        ok = r["reached"].startswith("refused") and not r["jax_imported"]
    r["expect"], r["pass"] = expect, bool(ok)
    return r


def main():
    out = [run(e, x) for e, x in CASES]
    for r in out:
        print(json.dumps({k: r.get(k) for k in ("eid", "expect", "pass", "reached", "x4s_imported", "emb",
                                                "hems_loaded", "jax_imported", "replaced", "error")}), flush=True)
    os.makedirs(os.path.join(HERE, "..", "checks"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "..", "checks", "off_static_x4s.json"), "w"), indent=1, default=str)
    ok = all(r["pass"] for r in out)
    print("STATIC OFF CHECK x4s", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
