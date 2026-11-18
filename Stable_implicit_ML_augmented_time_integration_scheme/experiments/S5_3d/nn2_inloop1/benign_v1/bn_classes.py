"""bn_classes.py -- step classes F/M/S/L/W of spec v1 §2, exactly as written. Pure python, no jax.

Class of a step = what plain HERM does on the FULL-STEP attempt of that step (the twin run):
  passes   = number of passes INCLUDING pass 0 (= len of the per-pass rate list, = solves.csv npass)
  accepted (stop floor / theta / any accept):  F if passes <= F_max, M if <= M_max, else S
  rejected:
     reject pass  = index of the last pass (= passes - 1)
     L  if (reject by the rate test at reject pass >= L_min_reject_pass, or by the pass cap)
           and every rate from pass `rate_from_pass` on is <= wild_rate
     W  otherwise (reject at pass <= L_min_reject_pass - 1, any rate from pass 2 above wild_rate,
        or a reject of another kind: non-finite / diverged -> W, kind kept in `w_kind`)
All thresholds come from the config `classes` block.
Late rate of a step = median of its last `late_rate_n` rates (pass >= 1)."""
import json
import math
import statistics

ACCEPT_REASONS = ("floor", "theta", "phi_pre_floor", "phi_pre_theta")
RATE_REJECT = ("rate_gt1",)
CAP_REJECT = ("pass_cap",)


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def parse_list(x):
    if isinstance(x, (list, tuple)):
        return [_f(v) for v in x]
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return []
    return [_f(v) for v in json.loads(str(x))]


def classify(npass, reason, rates, cc):
    """npass: passes incl. pass 0; reason: solver stop/reject kind; rates: list indexed by pass k (k=0 None).
    cc: config['classes']. Returns dict(cls, passes, reject_pass, late_rate, max_rate_from2, w_kind)."""
    npass = int(npass)
    rates = list(rates)
    k0 = int(cc["rate_from_pass"])
    tail = [r for r in rates[k0:] if r is not None]
    mx = max(tail) if tail else None
    late_src = [r for r in rates[1:] if r is not None]
    late = statistics.median(late_src[-int(cc["late_rate_n"]):]) if late_src else None
    reason = str(reason)
    out = dict(passes=npass, reject_pass=None, late_rate=late, max_rate_from2=mx, w_kind="")
    if reason in ACCEPT_REASONS:
        if npass <= int(cc["F_max_passes"]):
            out["cls"] = "F"
        elif npass <= int(cc["M_max_passes"]):
            out["cls"] = "M"
        else:
            out["cls"] = "S"
        return out
    rp = npass - 1
    out["reject_pass"] = rp
    # reading knobs (config; defaults = the spec's literal text): reject_pass_is 'index' (pass k as in the solver) or
    # 'count' (the reject pass counted 1, 2, ... from pass 0); wild_includes_reject_pass true (every rate from pass 2)
    # or false (rates from pass 2 up to, not including, the rejecting pass)
    rpv = rp + 1 if cc.get("reject_pass_is", "index") == "count" else rp
    if not cc.get("wild_includes_reject_pass", True):
        t2 = [r for r in rates[k0:rp] if r is not None]
        mx = max(t2) if t2 else None
    wild = mx is not None and mx > float(cc["wild_rate"])
    if reason in CAP_REJECT and not wild:
        out["cls"] = "L"
    elif reason in RATE_REJECT and rpv >= int(cc["L_min_reject_pass"]) and not wild:
        out["cls"] = "L"
    else:
        out["cls"] = "W"
        out["w_kind"] = ("wild_rate" if wild else
                         "early_reject" if reason in RATE_REJECT + CAP_REJECT else "other:" + reason)
    return out


def classify_solves_csv(path, cc):
    """One row per step from a solver solves.csv: the step's FIRST full-step attempt (kind full)."""
    import csv
    rows = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("kind") != "full":
                continue
            st = int(r["step"])
            if st in rows:
                continue
            rates = parse_list(r.get("q_phi_list"))
            c = classify(r["npass"], r["reason"], rates, cc)
            c.update(step=st, rates=rates, D=parse_list(r.get("D_list")), floor=_f(r.get("floor")),
                     nu=_f(r.get("nu")), reason=r["reason"])
            rows[st] = c
    return [rows[k] for k in sorted(rows)]


def census_counts(steps):
    cnt = {c: 0 for c in "FMSLW"}
    for s in steps:
        cnt[s["cls"]] += 1
    return cnt


def late_median(steps, classes):
    v = [s["late_rate"] for s in steps if s["cls"] in classes and s["late_rate"] is not None]
    return statistics.median(v) if v else None
