"""E10 rerun stage, second submission (Addendum 1 step C + Addendum 2 sequencing).  Same 26 cells and machinery as
e10_rerun.py (E8's run_march / run_G_ORDER called unchanged, only the step swapped; shadow plain step at step 1 and the
final step), into results/rerun_best2, driven by results/rerun_best2/CONFIG.json:
  {"per_case": {"Q1a": "V1235", "H1": "V1235", "TGVr": "V1", "B2": "V1"},   reuse combination per case
   "prec": "cg1e-3",            heat-preconditioner arm (e10_ab ARMS name; Block A's choice)
   "tau_in": {"Q1a": 3e-2, ...}, inner tolerance per case (Lever 1's winners; a float applies to every case)
   "product_mode": null,        chord-matrix product (Lever 3's winner: null | "frozen" | "fp32")
   "include_blast": true,       Block B's verdict
   "blast_arm": "S0"}           "S0" or "T9" (tightened rule on the blast, if Block B showed that tightening fixes it)
Imports jax only in run_entry -> Slurm GPU job only.
    python e10_rerun2.py --entries | --remaining          (no jax)
    python e10_rerun2.py --entry <id with | as __>
"""
import argparse
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e10_rerun as RM  # noqa: E402

G = RM.G
RR2 = os.path.join(G.RES, "rerun_best2")
ENT2 = os.path.join(RR2, "entries")
CONF = os.path.join(RR2, "CONFIG.json")


def conf():
    try:
        return json.load(open(CONF))
    except Exception:
        return None


def tau_of(c, st):
    t = c.get("tau_in", 1e-3)
    return float(t.get(st, 1e-3)) if isinstance(t, dict) else float(t)


def tag(c, st):
    s = "pc-%s_tin%g" % (c["prec"], tau_of(c, st))
    if c.get("product_mode"):
        s += "_%s" % c["product_mode"]
    return s


def entries():
    c = conf()
    if c is None:
        return []
    out = []
    for e in RM.entries():
        st = e["state"]
        if st == "B2" and not c.get("include_blast", False):
            continue
        V = c["per_case"][st]
        e = dict(e)
        e["entry_id"] = e["entry_id"].replace("E10R|", "E10R2|").replace("best-UNSET", "best-%s" % V) \
            .replace("best-%s" % (RM.best() or "UNSET"), "best-%s" % V) + "|" + tag(c, st)
        if "|best-" not in e["entry_id"]:
            e["entry_id"] += "|best-%s" % V
        e["variant_e10"] = V
        e["arm"] = c.get("blast_arm", "S0") if st == "B2" else "S0"
        out.append(e)
    return out


def epath(eid):
    return os.path.join(ENT2, RM.G_safe(eid) + ".json")


def remaining():
    return sum(0 if os.path.exists(epath(e["entry_id"])) else 1 for e in entries())


def run_entry(eid):
    if os.path.exists(epath(eid)):
        return
    c = conf()
    e = [x for x in entries() if x["entry_id"] == eid][0]
    V = e["variant_e10"]
    RM.RR, RM.ENT_R = RR2, ENT2
    RM.best = lambda: V                                     # setup() reads the variant through best()
    G._jax_imports()
    R, S6 = G.R, G.S6
    import e10_prec
    e10_prec.install(c.get("prec", "cg1e-3"))
    WK = G.WK
    cx_holder = {}
    if c.get("product_mode"):
        import e10_lev as LV
        box = {"mode": c["product_mode"]}
        modes_box = {}

        class _Lazy:
            def __getattr__(self, k):
                return getattr(modes_box["m"], k)
        StepL = LV.make_step_class(_Lazy(), box)
        R.StepR = StepL
    V_, S = RM.setup()
    P = G.P
    for k, v in (("RESULTS_DIR", RR2), ("ENTRIES_DIR", ENT2), ("HIST_DIR", os.path.join(RR2, "histories")),
                 ("STEPS_DIR", os.path.join(RR2, "steps")), ("PROGRESS_LOG", os.path.join(G.LOGS, "rerun2_progress.log"))):
        setattr(P, k, v)
    over = {"tau_in": tau_of(c, e["state"])}
    if e["kind"] == "MARCH":
        if e["arm"] == "T9":
            over.update(arm="T9", outer_cap=50)
        e["cfg"] = P.cfg(P.NEW, **over)
    WK.progress("start %s" % eid)
    try:
        cx = WK.Ctx(e["state"], e["grid"], e.get("variant"))
    except Exception as ex:
        WK.record(e, {"status": "error:context:%s" % type(ex).__name__},
                  {"error": str(ex)[:400], "traceback": traceback.format_exc()[-3000:]}, {"reused": WK.reused_shas()})
        return
    if c.get("product_mode"):
        import e10_lev as LV
        modes_box["m"] = LV.ProductModes(cx)
        if c["product_mode"] == "frozen" and modes_box["m"].jvp_frozen is None:
            WK.record(e, {"status": "not_run:frozen_product_unavailable", "notes": modes_box["m"].notes}, {}, cx.ctx)
            return
    if e["kind"] == "G_ORDER" and tau_of(c, e["state"]) != 1e-3:
        # run_G_ORDER builds its own cfgs from P.NEW: apply tau_in through the base configuration
        P.NEW = dict(P.NEW, tau_in=tau_of(c, e["state"]))
    row, extra = WK.guarded(WK.run_one, cx, e)
    for s in row.get("steps") or []:
        s["reuse"] = S["stash"].get(s["step"])
    row["rerun"] = {"variant": V, "variant_items": G.VARIANTS[V]["items"], "config": c, "shadow": S["shadow"],
                    "plain_eid": e.get("plain_eid"), "plain_sub": e.get("plain_sub"), "blast_arm": e.get("arm"),
                    "slope": "FD (c = 1e-7), production", "e10_code_sha256": G.provenance()}
    extra.setdefault("unit", cx.unit)
    WK.record(e, row, extra, cx.ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry")
    ap.add_argument("--entries", action="store_true")
    ap.add_argument("--remaining", action="store_true")
    a = ap.parse_args()
    if a.remaining:
        print(remaining() if conf() else -1)
        return
    if a.entries:
        print(" ".join(e["entry_id"].replace("|", "__") for e in entries()))
        return
    if conf() is None:
        raise SystemExit("CONFIG.json missing: step C not released")
    run_entry(a.entry.replace("__", "|"))


if __name__ == "__main__":
    main()
