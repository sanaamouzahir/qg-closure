"""E33 offline reads of the step records (pure python; laptop): T1 per-pass rows, the mechanism-ledger classifier, the
band records check, mask constancy, the T8 identity check, the T2 shadow statistic and the per-case T1 tables.

Inputs are the records the E31 runner writes (results/<lane>/steps/<id>/step_*.json, ramp_*.json; the entry row) with
the E33 fields added by e33_run (e33_t1, e33_t2, e33_t4a, e33_t2_shadow, e33_fired, e33_u_sha).

Mechanism classes (spec T1, in this priority order; thresholds in CLASSIFY, stated in every ledger row):
  non-finite at predictor  the step failed before its first solve (stop 'nonfinite_before_solve')
  divergence               the guard fired (|G_k| > 10 |G0| or non-finite iterate: 'FAIL_divergence_guard' / 'nonfinite')
  inner cap                the ending pass, or at least half of the passes, at the 100-inner cap
  limiter                  the limiter mask changed between Newton iterates of the step AND the residual cycled
                           (some |G_k| > |G_k-1|, or a stall |G_k| >= 0.9 |G_k-1|)
  noise                    residual stalled (floor registered) with the last update at round-off (d_k <= 1e-9)
  chord                    mask constant, every inner solve converged, residual stalls above the floor (or the pass
                           cap with slow contraction)
  unclassified             none of the above, or the mask data needed to separate limiter from chord is missing
"""
import json
import math
import os

CLASSIFY = {"inner_cap": 100, "noise_d": 1e-9, "stall_ratio": 0.9, "band_lo": 1e-3, "band_hi": 2e-3,
            "tau_in": {"H": 3e-2, "S": 3e-3, "K": 3e-3}, "band_tau_factor": 0.1}
FAIL_STOPS = ("FAIL_floor_gt_1e-3", "cap_hit", "nonfinite", "nonfinite_before_solve", "FAIL_divergence_guard")
FPKEYS = ("G0", "G_norms_true", "passes", "inner_its_per_pass", "stop_fired", "n_f", "e_raw_final", "err",
          "e33_u_sha")


def _g(rec, k, default=None):
    v = rec.get(k)
    return default if v is None else v


def pass_rows(rec, fam=None):
    """Per pass (spec T1): |G_k|/|G0|, d_k, contraction, GCRO claimed vs true, inner its, inner cap hit, deferred
    (stall2g), the clause on the pass that ended the step."""
    G = _g(rec, "G_norms_true", [])
    g0 = rec.get("G0")
    d = _g(rec, "d_per_pass", [])
    con = _g(rec, "contraction_per_pass", [])
    inner = _g(rec, "inner_its_per_pass", [])
    lg = _g(rec, "e1_log", [])
    t1 = (rec.get("e33_t1") or {}).get("passes") or []
    n = int(rec.get("passes") or 0)
    rows = []
    for k in range(1, n + 1):
        gk = G[k] if k < len(G) else None
        lk = lg[k] if k < len(lg) else {}
        tk = t1[k - 1] if k - 1 < len(t1) else {}
        ik = inner[k - 1] if k - 1 < len(inner) else None
        rows.append({"pass": k, "G_over_G0": (gk / g0) if (gk is not None and g0) else None,
                     "d": d[k - 1] if k - 1 < len(d) else None, "contraction": con[k - 1] if k - 1 < len(con) else None,
                     "claimed_rel": tk.get("claimed_rel"), "true_rel": tk.get("true_rel"), "inner": ik,
                     "inner_cap_hit": bool(ik is not None and ik >= CLASSIFY["inner_cap"]
                                           and tk.get("status", "inner_cap") != "ok"),
                     "deferred": bool(lk.get("o2_stall_deferred")), "clause": lk.get("clause"),
                     "ended_step": k == n})
    return rows


def _cycles(rec):
    G = [x for x in _g(rec, "G_norms_true", []) if x is not None]
    r = CLASSIFY["stall_ratio"]
    return any(G[k] > G[k - 1] or G[k] >= r * G[k - 1] for k in range(2, len(G))) or \
        (len(G) >= 2 and G[1] >= r * G[0])


def _mask_changed(rec):
    it = (rec.get("e33_t1") or {}).get("iterates")
    if not it:
        return None
    return any((x.get("new") or 0) + (x.get("released") or 0) > 0 for x in it[1:])


def classify_failure(rec, fam):
    """Mechanism of one FAILED step (spec T1 ledger).  Returns {'mechanism', 'evidence'}; None for accepted steps."""
    stop = rec.get("stop_fired")
    if not (rec.get("failed") or stop in FAIL_STOPS):
        return None
    rows = pass_rows(rec, fam)
    ev = {"stop": stop, "passes": len(rows)}
    if stop == "nonfinite_before_solve" or not rows:
        return {"mechanism": "non-finite at predictor", "evidence": ev}
    if stop in ("FAIL_divergence_guard", "nonfinite"):
        ev["non_finite_iterate"] = stop == "nonfinite"
        return {"mechanism": "divergence", "evidence": ev}
    caps = [r["inner_cap_hit"] for r in rows]
    ev["inner_cap_passes"] = sum(caps)
    if caps[-1] or 2 * sum(caps) >= len(caps):
        return {"mechanism": "inner cap", "evidence": ev}
    mc = _mask_changed(rec)
    cyc = _cycles(rec)
    ev.update(mask_changed_between_iterates=mc, residual_cycles=cyc)
    if mc and cyc:
        return {"mechanism": "limiter", "evidence": ev}
    floor = rec.get("floor_over_G0") or rec.get("floor_passes")
    dl = rows[-1]["d"]
    ev.update(floor_registered=floor is not None, d_last=dl)
    if floor is not None and dl is not None and dl <= CLASSIFY["noise_d"]:
        return {"mechanism": "noise", "evidence": ev}
    tau = CLASSIFY["tau_in"].get(fam)
    conv = all((r["claimed_rel"] is None or tau is None or r["claimed_rel"] <= tau) for r in rows)
    ev["inner_converged"] = conv
    if mc is False and conv and (floor is not None or stop == "cap_hit"):
        ev["slow_contraction_cap"] = stop == "cap_hit"
        return {"mechanism": "chord", "evidence": ev}
    ev["why"] = "mask data missing (T1 off)" if mc is None else "no rule matched"
    return {"mechanism": "unclassified", "evidence": ev}


def band_records(rec, fam, where=None):
    """Spec T1 band check: a floor in (1e-3, 2e-3] |G0| under stall2g (band removed -> the step fails there).  Returns
    the record with what the removed band's rescue pass would have been asked to do: one pass at tau_in/10 reaching
    |G| <= 1e-3 |G0| from the last |G| (required reduction factor)."""
    lg = _g(rec, "e1_log", [])
    g0 = rec.get("G0")
    fl = None
    for x in lg[1:]:
        if x.get("floor") is not None:
            fl = x["floor"]
            break
    if fl is None or not g0:
        return None
    f = fl / g0
    if not (CLASSIFY["band_lo"] < f <= CLASSIFY["band_hi"]):
        return None
    G = [x for x in _g(rec, "G_norms_true", []) if x is not None]
    gl = G[-1] / g0 if G else None
    tau = CLASSIFY["tau_in"].get(fam)
    return {"where": where if where is not None else rec.get("j"), "floor_over_G0": f, "stop": rec.get("stop_fired"),
            "G_last_over_G0": gl, "rescue_target_over_G0": CLASSIFY["band_lo"],
            "rescue_reduction_needed": (gl / CLASSIFY["band_lo"]) if gl else None,
            "rescue_tau_in": (tau * CLASSIFY["band_tau_factor"]) if tau else None,
            "deferred_passes": rec.get("deferred_passes")}


def mask_constant_in_accepted(steps):
    """Spec T1: True if the limiter mask is constant within every accepted step (G smooth on the case throughout);
    None if no T1 mask data."""
    seen = False
    for s in steps:
        if s.get("failed"):
            continue
        mc = _mask_changed(s)
        if mc is None:
            continue
        seen = True
        if mc:
            return False
    return True if seen else None


def fingerprint(s):
    return {k: s.get(k) for k in FPKEYS if k in s}


def identity_check(steps_a, steps_b):
    """T8 identity: step-by-step equality of the recorded per-step numbers (exact: JSON floats round-trip) and of the
    end-state sha where both records carry one.  Returns (identical, first difference or None)."""
    if len(steps_a) != len(steps_b):
        return False, {"what": "step count", "a": len(steps_a), "b": len(steps_b)}
    for i, (a, b) in enumerate(zip(steps_a, steps_b)):
        fa, fb = fingerprint(a), fingerprint(b)
        for k in FPKEYS:
            if k == "e33_u_sha" and (k not in fa or k not in fb):
                continue
            if k in fa or k in fb:
                if fa.get(k) != fb.get(k):
                    return False, {"step": i, "j": a.get("j"), "key": k, "a": fa.get(k), "b": fb.get(k)}
    return True, None


def fired_any(row):
    """Did any switch fire anywhere in the cell (march and ramp steps; static arms count as firing)?"""
    st = row.get("steps") or []
    rs = ((row.get("start") or {}).get("ramp_steps")) or []
    return any(any((s.get("e33_fired") or {}).values()) for s in list(st) + list(rs))


def shadow_stats(steps):
    """T2b-T2d skipped-update statistic |delta_2| / e_est over the shadow sample (median, max)."""
    xs = [s["e33_t2_shadow"].get("d2_over_e_est") for s in steps if s.get("e33_t2_shadow")]
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if not xs:
        return {"n": 0}
    ys = sorted(xs)
    n = len(ys)
    med = ys[n // 2] if n % 2 else 0.5 * (ys[n // 2 - 1] + ys[n // 2])
    return {"n": n, "median": med, "max": ys[-1]}


def cell_ledger(row, fam):
    """Per cell (T1 deliverable row): failing step and its mechanism, Ritz extremes, deferred passes, mask constancy,
    band records."""
    steps = row.get("steps") or []
    rs = ((row.get("start") or {}).get("ramp_steps")) or []
    out = {"M": row.get("M"), "status": row.get("status"), "completed": row.get("completed"),
           "deferred_passes": sum(int(s.get("deferred_passes") or 0) for s in steps),
           "deferred_passes_ramp": sum(int(s.get("deferred_passes") or 0) for s in rs),
           "mask_constant_in_accepted": mask_constant_in_accepted(list(rs) + list(steps)),
           "heat_cg_per_Minv": (row.get("totals") or {}).get("heat_cg_per_Minv")}
    fail = next((s for s in list(rs) + list(steps) if s.get("failed")), None)
    if fail is not None:
        out["failed_at"] = ("ramp step %s" % (rs.index(fail) + 1)) if fail in rs else fail.get("j")
        out["mechanism"] = classify_failure(fail, fam)
    ritz = None
    for s in steps:
        r = (s.get("e33_t1") or {}).get("ritz")
        if r:
            ritz = dict(r)
            ritz.pop("ritz", None)
            ritz["j"] = s.get("j")
            break
    out["ritz"] = ritz
    out["band_records"] = [b for b in (band_records(s, fam, where=("ramp %d" % (i + 1)))
                                       for i, s in enumerate(rs)) if b] + \
        [b for b in (band_records(s, fam) for s in steps) if b]
    return out


def load_cell(entries_dir, steps_dir, eid):
    """Entry row plus its step records from disk (the march writes every step; the row keeps them as well)."""
    p = os.path.join(entries_dir, eid.replace("|", "__") + ".json")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        row = json.load(fh)["row"]
    d = os.path.join(steps_dir, eid.replace("|", "__"))
    if os.path.isdir(d) and not row.get("steps"):
        row["steps"] = []
        for f in sorted(os.listdir(d)):
            if f.startswith("step_"):
                with open(os.path.join(d, f)) as fh:
                    row["steps"].append(json.load(fh))
    return row


def t1_tables(cells):
    """cells: list of (case, fam, recon, row).  One markdown table per (case, recon) + the summary across cases."""
    by = {}
    for case, fam, recon, row in cells:
        by.setdefault((case, recon), []).append((fam, row))
    out = []
    summ = ["| case | recon | rungs | failing mechanisms | mask constant in accepted steps | Ritz at first scheme step "
            "(rung: abs min / abs max / re min) | deferred passes |", "|---|---|---|---|---|---|---|"]
    for (case, recon), rows in sorted(by.items()):
        out.append("### %s (%s)\n" % (case, recon))
        out.append("| M | status | failed at | mechanism | mask constant | Ritz abs min / abs max / re min | deferred "
                   "(march + ramp) | band records |")
        out.append("|---|---|---|---|---|---|---|---|")
        mechs, masks, ritzs, defs = [], [], [], 0
        for fam, row in sorted(rows, key=lambda x: float(x[1].get("M") or 0)):
            L = cell_ledger(row, fam)
            mech = (L.get("mechanism") or {}).get("mechanism", "-")
            rz = L.get("ritz")
            rzs = ("%.3g / %.3g / %.3g" % (rz["abs_min"], rz["abs_max"], rz["re_min"])) if (rz and "abs_min" in rz) \
                else "-"
            out.append("| %s | %s | %s | %s | %s | %s | %d + %d | %d |" % (
                L["M"], L["status"], L.get("failed_at", "-"), mech, L["mask_constant_in_accepted"], rzs,
                L["deferred_passes"], L["deferred_passes_ramp"], len(L["band_records"])))
            if mech != "-":
                mechs.append("%s@%s" % (mech, L["M"]))
            masks.append(L["mask_constant_in_accepted"])
            if rz and "abs_min" in rz:
                ritzs.append("%s: %s" % (L["M"], rzs))
            defs += L["deferred_passes"] + L["deferred_passes_ramp"]
        out.append("")
        known = [m for m in masks if m is not None]
        summ.append("| %s | %s | %d | %s | %s | %s | %d |" % (case, recon, len(rows), ", ".join(mechs) or "-",
                                                             (all(known) if known else None), "; ".join(ritzs) or "-",
                                                             defs))
    return "\n".join(out + ["### Summary across cases\n"] + summ) + "\n"
