"""c3_gates.py -- the stage-1 verdicts and the stage-2 membership of the combined 3-D job (combined_3d/PLAN.md section 3).
No jax.  The verdicts are the components' OWN pass rules, read with their own code, unchanged:
  C (new low-q cases)    lowq_new_cases/code/lq.py verdict(rows) per case, rows = the screening json records (the
                         function lq.py report uses for LOWQ_SCREEN.md), imported from the screening tree
  D (smooth positivity)  smooth_positivity/code/spv_report.py's OUT/md/verdict.json 'verdict' (written by the report the
                         validation job runs last; PASS = PLAN rules 1, 2, 4)
Membership (fixed rule): A (frozen-alpha0 flux) and B (smooth-speed flux) always; the smooth-positivity heater arms
under both fluxes iff D = PASS; for each new case with C = PASS: the case under both fluxes.
    python -B c3_gates.py --lq-tree T --lq-out O --spv-out P --record R    (writes R/verdicts.json + R/membership.json;
                                                                             refuses to overwrite a different membership)
Exit 0; 2 refused (membership exists and differs, or a verdict source is unreadable)."""
import argparse
import glob
import hashlib
import json
import os
import sys
import time


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lq_verdicts(lq_tree, lq_out):
    code = os.path.join(lq_tree, "experiments", "S5_3d", "lowq_new_cases", "code")
    if code not in sys.path:
        sys.path.insert(0, code)
    import lq
    rows, files = {}, {}
    for p in sorted(glob.glob(os.path.join(lq_out, "json", "lq_*_*.json"))):
        try:
            r = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows.setdefault(r["case"], {})[r["flux"]] = r
        files[os.path.basename(p)] = sha(p)
    out = {}
    for c in lq.CASES:
        w, why, _det = lq.verdict(rows.get(c, {}))
        out[c] = dict(verdict=w, reasons=why)
    return out, dict(code=os.path.join(code, "lq.py"), code_sha256=sha(os.path.join(code, "lq.py")), records=files)


def spv_verdict(spv_out):
    p = os.path.join(spv_out, "md", "verdict.json")
    if not os.path.isfile(p):
        return dict(verdict="NO REPORT", fails=["no %s" % p]), dict(path=p)
    v = json.load(open(p, encoding="utf-8"))
    return dict(verdict=v.get("verdict"), fails=v.get("fails"), missing=v.get("missing")), dict(path=p, sha256=sha(p))


def membership(lqv, spv):
    m = dict(A_sfc_lf0=True, B_sfc_soft=True, D_spc_lf0=spv.get("verdict") == "PASS",
             D_spc_soft=spv.get("verdict") == "PASS")
    passing = [c for c, v in sorted(lqv.items()) if v["verdict"] == "PASS"]
    m["C_lqc_lf0"] = m["C_lqc_soft"] = passing
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lq-tree", required=True)
    ap.add_argument("--lq-out", required=True)
    ap.add_argument("--spv-out", required=True)
    ap.add_argument("--record", required=True)
    a = ap.parse_args(argv)
    lqv, lsrc = lq_verdicts(a.lq_tree, a.lq_out)
    spv, ssrc = spv_verdict(a.spv_out)
    mem = membership(lqv, spv)
    os.makedirs(a.record, exist_ok=True)
    mp = os.path.join(a.record, "membership.json")
    if os.path.exists(mp):
        old = json.load(open(mp))
        if old.get("membership") != mem:
            print("REFUSED: %s exists with %s, the verdicts now give %s" % (mp, old.get("membership"), mem),
                  file=sys.stderr)
            return 2
        print("[c3_gates] membership unchanged: %s" % json.dumps(mem))
        return 0
    utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec = dict(utc=utc, job=os.environ.get("SLURM_JOB_ID"), C_new_lowq_cases=dict(verdicts=lqv, source=lsrc),
               D_smooth_positivity=dict(verdict=spv, source=ssrc))
    for fn, obj in (("verdicts.json", rec), ("membership.json", dict(utc=utc, membership=mem, rule=__doc__))):
        p = os.path.join(a.record, fn)
        with open(p + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=1, default=str)
        os.replace(p + ".tmp", p)
    print("[c3_gates] C: %s; D: %s -> membership %s" % ({c: v["verdict"] for c, v in lqv.items()}, spv.get("verdict"),
                                                         json.dumps(mem)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
