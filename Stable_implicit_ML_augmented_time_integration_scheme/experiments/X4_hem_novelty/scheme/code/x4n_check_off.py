"""X4N static checks on the versioned runner e31_run_x4n.py (fresh process per id, run_entry driven to a setup_process
stub that raises BEFORE jax; X3 item 1's child harness with 'import e31_run' -> 'import e31_run_x4n').
  off ids    : x4s_newton never imported, X4NS off, no function object replaced (= e31_run_x3.py behaviour)
  queue ids  : every id of queue_R_x4n_newton.txt parses, imports x4s_newton, has the expected tangent / e1r / onecorr /
               hpred / estimator flags; E_deg3 + embest loads EW_om = 7/48 from the numerics v2 file
  refusals   : raise at parsing
Also S1: e31_run_x4n.py equals what build_runner_x4n.py builds now from the committed e31_run_x3.py (file vs builder).
    python x4n_check_off.py  -> ../checks/off_static_x4n.json
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
sys.path.insert(0, os.path.join(EXP, "X3_numerics_lane", "code", "item1_heatpc"))
sys.path.insert(0, HERE)
import check_off_static as A  # noqa: E402
import build_runner_x4n as B  # noqa: E402

ADD = ('res["x3_imported"] = "x3_heatpc" in sys.modules\n'
       'res["x4n_imported"] = "x4s_newton" in sys.modules\n'
       'res["x4ns"] = {k: (v if k != "mod" else (v is not None)) for k, v in R.X4NS.items()}\n'
       'XN = sys.modules.get("x4s_newton")\n'
       'res["x4n"] = ({k: v for k, v in XN.X4N.items() if k != "info"} if XN else None)\n'
       'res["hpred_flag"] = R.HPRED["on"]\n'
       'res["emb"] = {"on": R.EMB["on"], "mode": R.EMB["mode"], "ewom": (list(R.EMB["ewom"]) if R.EMB["ewom"] else None),'
       ' "file": (R.EMB["info"] or {}).get("file")}\n'
       'res["edeg3"] = (R.X4X["edeg3"] or {}).get("set")\n')
CHILD = A.CHILD.replace('res["x3_imported"] = "x3_heatpc" in sys.modules\n', ADD).replace(
    "    import e31_run as R\n", "    import e31_run_x4n as R\n")
assert "x4n_imported" in CHILD and "import e31_run_x4n as R" in CHILD

OFF = ["SMOKE|TGVm_64|x10|n46", "OURS|HOT_64|x200|base+e36", "OURS|HOT_64|x1000|base+e36+edeg3+pslog",
       "OURS|H1_128|x1000|ext+e36+hpred+embest", "OURS|HOT_64|x200|base+e36+oracle+conv",
       "OURS|TGVL_64|x40|ext+e36+edeg3+hems"]
REFUSE = ["OURS|HOT_64|x200|base+xhess", "OURS|HOT_64|x200|base+e36+xhess+xnohess",
          "OURS|HOT_64|x200|base+e36+onecorr+conv", "OURS|HOT_64|x200|base+e36+e1r",
          "OURS|HOT_64|x200|base+e36+adaptcorr+onecorr", "OURS|H1_128|x50|base+e36+adaptcorr+e1f1",
          "OURS|H1_128|x50|base+e36+edeg3+embest", "OURS|TGVL_64|x40|ext+e36+xhess+jvp",
          "OURS|HOT_64|x200|base+e36+adaptcorr+psbdf2", "XDUMP|H1_128|x50|n3+e36+adaptcorr"]


def expect_of(eid):
    o = eid.split("|")[3].split("+")[1:]
    mac = "onecorr" in o or "adaptcorr" in o
    return {"tan": "hess" if ("xhess" in o or mac) else ("nohess" if "xnohess" in o else None),
            "e1r": "e1r" in o or mac, "onecorr": "onecorr" in o, "hpred": "hpred" in o or mac,
            "emb": "rational" if ("embest" in o or mac) else None, "edeg3": "pe_deg3" if "edeg3" in o else None}


def run(eid, expect):
    env = dict(os.environ)
    env.setdefault("E31_LANE", "R")
    code = CHILD % {"cwd": E31C, "eid": eid, "dh": False}
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    if not line:
        return {"eid": eid, "error": (p.stdout + p.stderr)[-1500:], "pass": False}
    r = json.loads(line[0][7:])
    clean = r["reached"].startswith("setup stub") and not r["jax_imported"] and not r["replaced"]
    if expect == "off":
        ok = clean and not r["x4n_imported"] and not r["x4ns"]["on"]
    elif expect == "refuse":
        ok = r["reached"].startswith("refused") and not r["jax_imported"]
    else:
        x = r["x4n"] or {}
        ok = clean and r["x4n_imported"] and x.get("tan") == expect["tan"] and x.get("e1r") == expect["e1r"] \
            and x.get("onecorr") == expect["onecorr"] and r["hpred_flag"] == expect["hpred"] \
            and (r["emb"]["mode"] if r["emb"]["on"] else None) == expect["emb"] and r["edeg3"] == expect["edeg3"] \
            and r["x4ns"]["on"] == (expect["tan"] is not None)
        if ok and expect["emb"] and expect["edeg3"]:
            ok = abs(r["emb"]["ewom"][0] - 7.0 / 48.0) < 1e-16 and len(r["emb"]["ewom"]) == 1 \
                and "rHEM2_Edeg3_numerators_v2" in str(r["emb"]["file"])
    r["expect"], r["pass"] = expect, bool(ok)
    return r


def main():
    out = []
    commit, src, s, built, job2 = B.build()
    disk = open(os.path.join(E31C, "e31_run_x4n.py"), encoding="utf-8").read()
    s1 = {"check": "S1 e31_run_x4n.py == builder output from committed e31_run_x3.py", "pass": disk == built,
          "source_commit": commit}
    out.append(s1)
    print(json.dumps(s1), flush=True)
    q = [ln.split("#")[0].strip() for ln in open(os.path.join(E31C, "queue_R_x4n_newton.txt"))]
    q = [x for x in q if x]
    XT = ("xhess", "xnohess", "e1r", "onecorr", "adaptcorr")
    cases = [(e, "off") for e in OFF] + [(e, expect_of(e) if any(t in e.split("|")[3].split("+") for t in XT)
                                          else "off") for e in q if "SMOKE|TGVm_64" not in e] + \
            [(e, "refuse") for e in REFUSE]
    for e, x in cases:
        r = run(e, x)
        out.append(r)
        print(json.dumps({k: r.get(k) for k in ("eid", "pass", "reached", "x4n", "emb", "hpred_flag", "error")},
                         default=str)[:600], flush=True)
    os.makedirs(os.path.join(HERE, "..", "checks"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "..", "checks", "off_static_x4n.json"), "w"), indent=1, default=str)
    n_ok = sum(1 for r in out if r.get("pass"))
    print("STATIC CHECK x4n %d/%d" % (n_ok, len(out)), "PASS" if n_ok == len(out) else "FAIL")
    return 0 if n_ok == len(out) else 1


if __name__ == "__main__":
    sys.exit(main())
