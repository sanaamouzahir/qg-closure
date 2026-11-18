"""bn_stages.py -- spec v1 Stages D (§9 targets), E (§10 rounds), the manifest gate block (§3, §13), checks C5/C6/C7/
C12/C13/C14 and the §15 evaluation table.  PREPARED, NOT RUN: nothing here may run before Sanaa approves the census
(spec §6 STOP).  Pure python except where a function says it needs the solver (those import lazily).
    python -B bn_stages.py route   --twin-class L|M|S [--status converged|cut|capped|diverged]   (Stage D policy, dry)
    python -B bn_stages.py manifest --config CFG --index FIT_INDEX --in MANIFEST --out MANIFEST2  (gate block + G6)
    python -B bn_stages.py third-round --config CFG --r1 EVAL_R1.csv --r2 EVAL_R2.csv               (§10 rule)
    python -B bn_stages.py eval-table --config CFG --herm DIR --hermes DIR --fixed DIR --out DIR     (§15, C12, C13)
    python -B bn_stages.py c14 --config CFG --timed TIMED.json --v2 TABLES_DIR --out DIR             (prices)
Stage D (§9) policy, on top of the UNCHANGED n2d3 root numerics (il_roots.run_solve -> n2d3_core.solve_target):
  M / S twin steps: plain Picard continued to |d| <= tight_tol_over_nu * nu (n2d3 PICARD_TOL; asserted equal to the
  config); Newton only if that continuation fails (recorded as method 'newton', never silently).
  L twin steps, and in-loop states whose continuation does not converge: Newton (16 Nov ruling) to the same tolerance.
  NOTE (deviation, for Sanaa): n2d3's Newton tolerance is NEWTON_TOL = 1e-11 (|Phi(u) - u| <= 1e-11 (1 + |u|)) followed by
  the Picard polish to 1e-12; the spec asks Newton 'to the same tolerance' 1e-12 nu.  The route below records the
  achieved residual per record (index column ustar_residual_over_nu) and C6 checks <= 1e-12 nu; records whose Newton
  root is not polished below it fail C6 instead of being relabelled.
  d_k of a record: recomputed at the recorded iterate with tight solves (n2d3 d_tight, solve tol = S5_SOLVE_TOL =
  config stage_d.tight_solve_tol, asserted); the march keeps the deployed inexact rule.
Stage E (§10): round r >= 1 = whole marches (bn_run --bn-mode net --bn-record) with the net of round r-1 on the FIT and
  SELECT cases x the §5 rungs, roots (il_roots), passes picked by bn_select.inloop_passes, index rows with round and net
  sha; training from scratch on all rounds' records (see OPEN below); round 3 only if third_round() says so.
OPEN (not built here, reported): the trainer from scratch with the index's split -- il_train2 warm-starts from a parent
  and splits by step index mod 5; both conflict with §10 / §4 and need a new trainer entry (one change at a time)."""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)


# ------------------------------------------------------------------------------------------------ Stage D
def route(twin_class, status, cfg):
    """which root method a record's step gets (§9).  status = the solve's own end (n2d3 Collector status)."""
    if twin_class in cfg["stage_d"]["newton_classes"] or status == "diverged":
        return "newton"
    return "picard_then_newton_if_failed"


def assert_tolerances(cfg):
    """the n2d3 constants the root solver uses must equal the config (never silently different)"""
    import n2d3_names as NM
    want = float(cfg["stage_d"]["tight_tol_over_nu"])
    if float(NM.PICARD_TOL) != want:
        raise SystemExit("n2d3 PICARD_TOL %r != config tight_tol_over_nu %r" % (NM.PICARD_TOL, want))
    st = os.environ.get("S5_SOLVE_TOL")
    if st is None or float(st) != float(cfg["stage_d"]["tight_solve_tol"]):
        raise SystemExit("S5_SOLVE_TOL %r != config tight_solve_tol %r" % (st, cfg["stage_d"]["tight_solve_tol"]))
    return dict(picard_tol=float(NM.PICARD_TOL), newton_tol=float(NM.NEWTON_TOL), solve_tol=float(st))


def c6_ok(res_over_nu, picard_newton_gap_over_nu, cfg):
    t = float(cfg["stage_d"]["tight_tol_over_nu"])
    g = float(cfg["stage_d"]["c6_agree_over_nu"])
    return res_over_nu <= t and (picard_newton_gap_over_nu is None or picard_newton_gap_over_nu <= g)


def c7_ok(d_inexact_norm, d_tight_norm, d_diff_norm, cfg):
    return d_diff_norm < float(cfg["stage_d"]["c7_rel"]) * max(d_inexact_norm, d_tight_norm)


# ------------------------------------------------------------------------------------------------ manifest (§3, §13)
def g6_ranges(index_rows):
    """raw (destandardised) [min, max] of inputs 19..25 over FIT records"""
    lo, hi = [math.inf] * 7, [-math.inf] * 7
    for r in index_rows:
        if r["split"] != "FIT":
            continue
        for i in range(7):
            v = float(r["ch%d" % (19 + i)])
            lo[i], hi[i] = min(lo[i], v), max(hi[i], v)
    return lo, hi


def standardise(lo, hi, consts, extra):
    """raw ranges -> the net's input units: channels 19..22 by the manifest consts (mu, sd), 23..25 by extra_inputs"""
    mu = list(consts[0]) + list(extra["mean"])
    sd = list(consts[1]) + list(extra["sd"])
    out_lo, out_hi = [], []
    for i in range(7):
        s = float(sd[i]) if float(sd[i]) != 0.0 else 1.0
        a, b = (lo[i] - mu[i]) / s, (hi[i] - mu[i]) / s
        out_lo.append(min(a, b))
        out_hi.append(max(a, b))
    return out_lo, out_hi


def gate_block(cfg, lo_std, hi_std, lo_raw, hi_raw, set_sha):
    g = cfg["gate"]
    return dict(G1_k_min=int(g["G1_k_min"]), G3_q_lower=float(g["G3_q_lower"]), G4_q_upper=float(g["G4_q_upper"]),
                G5_level=str(g["G5_level"]), rate_test_after_net_reads=g["rate_test_after_net_reads"],
                stop_full_reads=g["stop_full_reads"], exit_rule_generation=g["exit_rule_generation"],
                G6=dict(channels=list(range(19, 26)), lo=lo_std, hi=hi_std, margin=float(g["G6_margin"]),
                        units="as fed to the net (standardised with this manifest)", raw_lo=lo_raw, raw_hi=hi_raw),
                source=dict(spec="HERMES_benign_training_spec_v1_20261118", config_sha256=cfg.get("_sha256"),
                            fit_index_sha256=set_sha))


def write_manifest(cfg, index_path, man_in, man_out):
    rows = list(csv.DictReader(open(index_path, newline="")))
    m = json.load(open(man_in))
    lo, hi = g6_ranges(rows)
    if "extra_inputs" not in m or "consts" not in m:
        raise SystemExit("manifest lacks consts / extra_inputs (the FIT-recomputed normalisation, §13)")
    ls, hs = standardise(lo, hi, m["consts"], m["extra_inputs"])
    m["bn_gate"] = gate_block(cfg, ls, hs, lo, hi, hashlib.sha256(open(index_path, "rb").read()).hexdigest())
    with open(man_out, "w") as fh:
        json.dump(m, fh, indent=1)
    return m["bn_gate"]


# ------------------------------------------------------------------------------------------------ §10 third round
def passes_per_full_step(steps_rows, eligible_ns=None):
    v = [float(r["passes_total"]) for r in steps_rows if r.get("kind", "").startswith("three_step")
         and (eligible_ns is None or int(r["step"]) in eligible_ns) and r.get("passes_total") not in ("", None)]
    return statistics.mean(v) if v else None


def third_round(cfg, p1, p2):
    """True when passes per full step on the SELECT cells changed by more than the config fraction from round 1 to 2"""
    if p1 is None or p2 is None or p1 == 0:
        return None
    return abs(p2 - p1) / p1 > float(cfg["rounds"]["third_round_if_pass_change_gt"])


# ------------------------------------------------------------------------------------------------ §15, C12, C13
def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def first_updates(d):
    """{step: |D_0|} of the first full-step attempt: the first update applied in the step (pass 0, from the predictor),
    from a run's solves.csv D_list.  (Reading of 'first update of a step', §14 C13 / §15 -- flagged for Sanaa.)"""
    import bn_classes as BC
    out = {}
    for r in read_csv(os.path.join(d, "solves.csv")):
        if r.get("kind") == "full" and int(r["step"]) not in out:
            D = BC.parse_list(r.get("D_list"))
            out[int(r["step"])] = D[0] if D else None
    return out


def eval_cell(cfg, herm_dir, hermes_dir, fixed_dir=None):
    """one (case, rung) cell: passes per full step on S and M twin steps, accepted-by-HERM rejected-with-net, first
    update ratio, gate record (C12: G6 closures), fixed-factor passes"""
    import bn_classes as BC
    cc = cfg["classes"]
    tw = {s["step"]: s for s in BC.classify_solves_csv(os.path.join(herm_dir, "solves.csv"), cc)}
    hs = {s["step"]: s for s in BC.classify_solves_csv(os.path.join(hermes_dir, "solves.csv"), cc)}
    sm = [n for n, s in tw.items() if s["cls"] in ("S", "M")]
    pp = [hs[n]["passes"] for n in sm if n in hs]
    acc_rej = [n for n, s in tw.items() if s["cls"] in ("F", "M", "S") and n in hs and hs[n]["reject_pass"] is not None]
    fh, fn = first_updates(herm_dir), first_updates(hermes_dir)
    ratio = [fn[n] / fh[n] for n in fh if n in fn and fh[n] and fn[n] is not None]
    gate = {}
    p = os.path.join(hermes_dir, "bn_gate_record.json")
    if os.path.isfile(p):
        gate = json.load(open(p))
    out = dict(passes_SM=(statistics.mean(pp) if pp else None), n_SM=len(pp), herm_accepts_net_rejects=len(acc_rej),
               first_update_ratio_median=(statistics.median(ratio) if ratio else None),
               g6_closed=(gate.get("counters") or {}).get("n_g6_closed"), c1_ok=(gate.get("c1") or {}).get("ok"))
    if fixed_dir:
        fx = {s["step"]: s for s in BC.classify_solves_csv(os.path.join(fixed_dir, "solves.csv"), cc)}
        fp = [fx[n]["passes"] for n in sm if n in fx]
        out["passes_SM_fixed"] = statistics.mean(fp) if fp else None
        out["fewer_than_fixed"] = (out["passes_SM"] is not None and out["passes_SM_fixed"] is not None and
                                   out["passes_SM"] < out["passes_SM_fixed"])
    out["identical_to_herm"] = None
    return out


def c13(cfg, cell):
    """smoke: no step HERM accepts is rejected with the net; first-update ratio median <= the config limit"""
    return cell["herm_accepts_net_rejects"] == 0 and (cell["first_update_ratio_median"] or 0.0) <= \
        float(cfg["checks"]["C13_first_update_ratio_max"])


def c12(manifest_gate, run_record):
    live = (run_record.get("c1") or {})
    keys = ("G3", "G4", "G5")
    want = dict(G3=manifest_gate["G3_q_lower"], G4=manifest_gate["G4_q_upper"], G5=manifest_gate["G5_level"])
    return all(live.get(k) == want[k] for k in keys) and live.get("G6", {}).get("lo") == manifest_gate["G6"]["lo"]


# ------------------------------------------------------------------------------------------------ C14 prices
def c14(cfg, timed, v2_tables):
    """timed: {case: {key: seconds}} timed ALONE on the GPU in batches (one process, nothing else on the card);
    v2_tables: {case: {key: seconds}} the per-case V2 tables.  Pass: the price of f agrees across cases within the config
    fraction, and each case's f is within 2x of its V2 table (the 18 Nov crowded-GPU lesson)"""
    tol = float(cfg["checks"]["C14_price_agree"])
    f = {c: float(v["f"]) for c, v in timed.items() if "f" in v}
    if not f:
        return dict(ok=False, why="no f timed")
    med = statistics.median(f.values())
    spread = {c: abs(x - med) / med for c, x in f.items()}
    vs_v2 = {c: (f[c] / float(v2_tables[c]["f"])) if c in v2_tables and "f" in v2_tables[c] else None for c in f}
    ok = all(s <= tol for s in spread.values()) and all(r is not None and 0.5 <= r <= 2.0 for r in vs_v2.values())
    return dict(ok=ok, f=f, spread=spread, ratio_to_v2=vs_v2, tol=tol)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("route", "manifest", "third-round", "eval-table", "c14"))
    ap.add_argument("--config")
    ap.add_argument("--twin-class")
    ap.add_argument("--status", default="converged")
    ap.add_argument("--index")
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--out")
    ap.add_argument("--herm")
    ap.add_argument("--hermes")
    ap.add_argument("--fixed")
    ap.add_argument("--r1")
    ap.add_argument("--r2")
    ap.add_argument("--timed")
    ap.add_argument("--v2")
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config, encoding="utf-8")) if a.config else None
    if a.cmd == "route":
        print(route(a.twin_class, a.status, cfg or {"stage_d": {"newton_classes": ["L"]}}))
        return 0
    if a.cmd == "manifest":
        print(json.dumps(write_manifest(cfg, a.index, a.inp, a.out), indent=1)[:2000])
        return 0
    if a.cmd == "third-round":
        p1 = passes_per_full_step(read_csv(a.r1))
        p2 = passes_per_full_step(read_csv(a.r2))
        print(dict(p1=p1, p2=p2, third_round=third_round(cfg, p1, p2)))
        return 0
    if a.cmd == "eval-table":
        cell = eval_cell(cfg, a.herm, a.hermes, a.fixed)
        cell["C13"] = c13(cfg, cell)
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "eval_cell.json"), "w") as fh:
            json.dump(cell, fh, indent=1)
        print(cell)
        return 0
    timed = json.load(open(a.timed))
    v2 = {}
    for p in os.listdir(a.v2):
        if p.endswith("__main.json"):
            v2[p.split("__")[0]] = json.load(open(os.path.join(a.v2, p)))
    r = c14(cfg, timed, v2)
    print(r)
    return 0 if r["ok"] else 4


if __name__ == "__main__":
    sys.exit(main())
