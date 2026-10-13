"""Lane S report builder (laptop, no jax): per-case ladder tables from results/S/entries (+ rescore), identity check
against the weekend cells, f-law / totals consistency checks.  Writes report/stage0_S_ladders.md.
    python code/S/s_report.py [--eref eref.json]
e_ref per (case, recon) is read from results/DS (lane DS entries) when available, else from --eref {key: value}.
"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.dirname(E31)
ENT = os.path.join(E31, "results", "S", "entries")
RESC = os.path.join(E31, "results", "S", "rescore")
OUT = os.path.join(E31, "report", "stage0_S_ladders.md")

CASES = [("TGVL_128", "Taylor–Green 128³"), ("TGVL_64", "Taylor–Green 64³"), ("TGVm_64", "Taylor–Green P3 64³"),
         ("KHr_64", "Kelvin–Helmholtz 64³, lowest stiffness"), ("KHm_64", "Kelvin–Helmholtz 64³, largest Mach"),
         ("SLABprm_64", "slab with pressure 64³")]

WEEKEND = {   # locked_scheme_tables.md section 1.3 (nearest weekend cells; RK3 start, gate rule, band on)
    "TGVL_128": ("E27_order4_recovery/results/GATE_TP/entries/NEW__TGVL_128__x%d__gt.json", "E29_acoustic_factor_3D/results/GPU/entries/E29__E29_TGV128__x%d__base.json"),
    "TGVm_64": ("E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x%d__gt.json", None),
    "KHr_64": ("E30_case_breadth/results/OURS/entries/NEW__KHr_64__x%d__gt.json", None),
    "KHm_64": ("E30_case_breadth/results/OURS/entries/NEW__KHm_64__x%d__gt.json", None),
    "SLABprm_64": ("E30_case_breadth/results/OURS/entries/NEW__SLABprm_64__x%d__gt.json", None),
    "TGVL_64": (None, None),
}


DSKEY = {"TGVL_128": "TGV128", "TGVL_64": "TGV64"}
DSENT = os.path.join(E31, "results", "DS", "entries")


def eref(case, recon, T):
    """Spec 3: R = e(h)/e(h/2) at end time T (both vs RK3 h/4), p = log2(R-1), e_ref = e(h/2)/(2^p - 1)."""
    k = DSKEY.get(case, case) + ("_wz" if recon == "WENO5Z" else "")
    ph, ph2 = os.path.join(DSENT, "RK3L__%s__x1.json" % k), os.path.join(DSENT, "RK3H__%s.json" % k)
    if not (os.path.exists(ph) and os.path.exists(ph2)):
        return None
    try:
        a = load(ph)
        b = load(ph2)
        ra, rb = a.get("row", a), b.get("row", b)
        ea = (ra.get("errs") or {}).get(str(int(T)))
        eb = (rb.get("errs") or {}).get(str(int(T)))
        if ea is None or eb is None:
            return None
        R = ea / eb
        p = math.log2(R - 1) if R > 1 else float("nan")
        e = eb / (2 ** p - 1) if p == p and p > 0 else float("nan")
        return dict(T=T, e_h=ea, e_h2=eb, R=R, p=p, e_ref=e, key=k)
    except Exception as ex:
        return dict(T=T, error=str(ex))


def load(p):
    with open(p) as fh:
        return json.load(fh)


def rescored(eid_file):
    p = os.path.join(RESC, eid_file)
    if os.path.exists(p):
        try:
            return load(p)
        except Exception:
            return None
    return None


def fmt(x, n=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        if x == 0:
            return "0"
        if abs(x) < 1e-2 or abs(x) >= 1e4:
            return ("%." + str(n - 1) + "e") % x
        return ("%." + str(n) + "g") % x
    return str(x)


def entries():
    out = []
    for p in sorted(glob.glob(os.path.join(ENT, "*.json"))):
        d = load(p)
        r = d.get("row", {})
        eid = d["entry_id"]
        kind, case, mx, mode = eid.split("|")
        opts = mode.split("+")[1:]
        if kind == "OURS" and "conv" in opts:
            kind = "CONV"
        out.append(dict(file=os.path.basename(p), eid=eid, kind=kind, case=case, M=r.get("M"), mode=mode.split("+")[0],
                        recon=d.get("recon_arm") or r.get("recon_arm"), row=r, d=d, opts=opts))
    return out


def err_of(e):
    r = e["row"]
    err = r.get("err_end")
    src = "in-run"
    rs = rescored(e["file"])
    if rs is not None:
        v = None
        if e["kind"] == "ONE":
            v = None
        else:
            lv = r.get("last_valid") or {}
            c = r.get("window_units") if (r.get("completed") or r.get("status") == "ok") else lv.get("c")
            for k, x in (rs.get("errs") or {}).items():
                try:
                    if c is not None and abs(float(k.split("@")[1]) - float(c)) < 1e-9:
                        v = x
                except Exception:
                    pass
        if v is not None:
            if err is not None and abs(v - err) > 1e-12 * max(abs(err), 1e-300):
                src = "rescore (in-run %s differs!)" % fmt(err)
            else:
                src = "rescore"
            err = v
    return err, src


def tight_row(e):
    r = e["row"]
    st = r.get("steps") or []
    err, src = err_of(e)
    n_reach = sum(1 for s in st if s.get("reached_1e-9"))
    gmax = max((s.get("G_final_true_over_G0") or 0) for s in st) if st else None
    stops = {}
    for s in st:
        stops[s.get("stop")] = stops.get(s.get("stop"), 0) + 1
    f = int(r.get("f_ts1_hist") or 0) + sum(int((s.get("cost") or {}).get("n_f") or 0) for s in st)
    wall = sum(float(s.get("wall_s") or 0) for s in st)
    nmin = sum(int((s.get("cost") or {}).get("n_Minv") or 0) for s in st)
    status = r.get("status") if r.get("completed") else "%s (not completed)" % r.get("status")
    return dict(M=e["M"], dt=r.get("dt"), mode=e["mode"], kind="TIGHT", window=r.get("window_units"), status=status,
                steps="%d/%d reached 1e-9 (max G/G0 %s)" % (n_reach, len(st), fmt(gmax)), steps_done=len(st),
                err=err, err_src=src, last_valid=r.get("last_valid") or {},
                clauses=", ".join("%s %d" % kv for kv in sorted(stops.items())), clauses_ramp="(incl.)",
                n_p=sum(int(s.get("best_pass") or 0) for s in st), n_K=None, caps=None, hcg=None,
                defer=r.get("deferred_passes"), defer_r=None, f_start=r.get("f_ts1_hist"), f_tot=f, f_steps=None,
                wall=wall, wall_start=None, cfl=None, flaw="n/a (tight engine)", flaw_ok=True, flaw_exc=[],
                tot_ok=None, raw=e, n_Minv=nmin)


def one_row(e):
    r = e["row"]
    st = r.get("step") or {}
    return dict(M=e["M"], dt=r.get("dt"), mode=e["mode"], kind="ONE", window=r.get("t_s_units"), status=r.get("status"),
                steps="1 step from t_s = %s h" % r.get("t_s_units"), steps_done=1, err=r.get("err_one_step"),
                err_src="in-run", last_valid={}, clauses=str(st.get("stop_fired")), clauses_ramp="—",
                n_p=st.get("passes"), n_K=sum(st.get("inner_its_per_pass") or []), caps=st.get("inner_cap_hits"),
                hcg=st.get("heat_cg_per_Minv"), defer=st.get("deferred_passes"), defer_r=0, f_start=0, f_tot=st.get("n_f"),
                f_steps=st.get("n_f"), wall=st.get("wall_s"), wall_start=None, cfl=st.get("acoustic_cfl"),
                flaw="%s" % ((st.get("f_law") or {}).get("ok")), flaw_ok=True, flaw_exc=[], tot_ok=None, raw=e)


def cell_row(e):
    if e["kind"] == "TIGHT":
        return tight_row(e)
    if e["kind"] == "ONE":
        return one_row(e)
    r = e["row"]
    t = r.get("totals", {}) or {}
    st = r.get("steps") or []
    err, src = err_of(e)
    fl = t.get("f_law") or {}
    cl = t.get("clauses") or {}
    clr = t.get("clauses_ramp") or {}
    status = r.get("status")
    if status != "ok":
        status = "%s (step %s, %s)" % (status, r.get("failed_at_step"), r.get("fail_clause") or r.get("fail_reason"))
    win = "%s→%s" % (r.get("n_intervals"), r.get("window_units"))
    lv = r.get("last_valid") or {}
    return dict(
        M=e["M"], dt=r.get("dt"), mode=e["mode"], kind=e["kind"], window=r.get("window_units"), status=status,
        steps="%d/%s (+%s ramp)" % (sum(1 for s in st if not s.get("failed")), t.get("steps_planned"), t.get("ramp_steps")),
        steps_done=sum(1 for s in st if not s.get("failed")), err=err, err_src=src, last_valid=lv,
        clauses=", ".join("%s %d" % kv for kv in sorted(cl.items())) or "—",
        clauses_ramp=", ".join("%s %d" % kv for kv in sorted(clr.items())) or "—",
        n_p=t.get("passes"), n_K=t.get("inner_its"), caps=t.get("inner_cap_hits"), hcg=t.get("heat_cg_per_Minv"),
        defer=t.get("deferred_passes"), defer_r=t.get("deferred_passes_ramp"),
        f_start=t.get("f_start"), f_tot=t.get("f_total"), f_steps=t.get("f_steps"), wall=t.get("wall_total_s"),
        wall_start=t.get("wall_start_s"), cfl=r.get("acoustic_cfl_max"),
        flaw="%s/%s%s" % (fl.get("held"), fl.get("checked"), "" if fl.get("f_start_check", True) else " start✗"),
        flaw_ok=(fl.get("held") == fl.get("checked")) or bool(fl.get("exceptions")),
        flaw_exc=fl.get("exceptions") or [],
        tot_ok=(t.get("f_total") == (t.get("f_start") or 0) + (t.get("f_steps") or 0)) if t.get("f_total") is not None else None,
        raw=e)


def consistency(rows):
    """Totals = start + steps; f-law; f_steps = sum n_f over steps; errors vs M (monotone or flagged)."""
    msgs = []
    for c in rows:
        e = c["raw"]
        r = e["row"]
        if c["tot_ok"] is False:
            msgs.append("%s: f_total != f_start + f_steps" % e["eid"])
        st = r.get("steps") or []
        sn = sum(int(s.get("n_f") or 0) for s in st)
        if e["kind"] in ("TIGHT", "ONE"):
            continue
        if c["f_steps"] is not None and sn != c["f_steps"]:
            msgs.append("%s: f_steps %s != sum step n_f %s" % (e["eid"], c["f_steps"], sn))
        fl = (r.get("totals") or {}).get("f_law") or {}
        if fl and fl.get("held") != fl.get("checked"):
            msgs.append("%s: f-law held %s of %s; exceptions %s" % (e["eid"], fl.get("held"), fl.get("checked"),
                                                                     fl.get("exceptions")))
    return msgs


def monotone_note(rows):
    ok = [c for c in rows if c["status"] == "ok" and c["err"] is not None and c["kind"] == "OURS"]
    ok.sort(key=lambda c: c["M"])
    bad = []
    for a, b in zip(ok, ok[1:]):
        if b["err"] < a["err"]:
            bad.append("%g→%g (%s → %s)" % (a["M"], b["M"], fmt(a["err"]), fmt(b["err"])))
    return bad


def identity(case, e):
    """Spec 4.3: per scheme step passes / clauses / inner counts vs the nearest weekend cell (same case, M, pe_pfloor).
    Weekend cells used the RK3 start (ours: ramp), gate rule, band on; the start differs, so differences are expected
    to come from the start and are reported, not explained away."""
    pats = WEEKEND.get(case) or (None, None)
    M = e["M"]
    found = None
    for pat in pats:
        if pat is None:
            continue
        p = os.path.join(EXP, pat % M)
        if os.path.exists(p):
            found = p
            break
    if found is None:
        return None
    w = load(found)
    wr = w.get("row", w)
    wst = {s["j"]: s for s in (wr.get("steps") or [])}
    ost = {s["j"]: s for s in (e["row"].get("steps") or [])}
    common = sorted(set(wst) & set(ost))
    if not common:
        return dict(ref=os.path.relpath(found, EXP), n=0, same=0, first=None)
    same = 0
    first = None
    for j in common:
        a, b = ost[j], wst[j]
        ka = (a.get("passes"), list(a.get("inner_its_per_pass") or []), a.get("stop_fired"))
        kb = (b.get("passes"), list(b.get("inner_its_per_pass") or []), b.get("stop_fired"))
        if ka == kb:
            same += 1
        elif first is None:
            first = (j, ka, kb)
    band_fire = any("band_rescue_pass" in str(s.get("e1_log", "")) for s in wst.values())
    return dict(ref=os.path.relpath(found, EXP).replace("\\", "/"), n=len(common), same=same, first=first,
                band=band_fire, n_ours=len(ost), n_wk=len(wst))


STEPS_OUT = os.path.join(E31, "report", "stage0_S_steps.md")


def recheck(e):
    """Spec 2.2 sec 4.3(b), from the logs: e_est jumps > 10x between consecutive steps among the first eight dt steps;
    first dt step vs the second: inner per pass > 2x higher, or ||G1||/||G0|| > 10x worse."""
    st = [x for x in (e["row"].get("steps") or []) if not x.get("failed")]
    flags = []
    ee = [x.get("e_raw_final") for x in st[:8]]
    for i in range(len(ee) - 1):
        a, b = ee[i], ee[i + 1]
        if a and b and max(a / b, b / a) > 10:
            flags.append("e_est jump %.3g→%.3g (steps j=%s→%s)" % (a, b, st[i]["j"], st[i + 1]["j"]))
    if len(st) >= 2:
        a, b = st[0], st[1]
        ia = sum(a["inner_its_per_pass"]) / max(1, len(a["inner_its_per_pass"]))
        ib = sum(b["inner_its_per_pass"]) / max(1, len(b["inner_its_per_pass"]))
        if ib > 0 and ia > 2 * ib:
            flags.append("first-step inner/pass %.1f vs second %.1f" % (ia, ib))
        ga = a["G_norms_true"][1] / a["G0"] if len(a.get("G_norms_true") or []) > 1 else None
        gb = b["G_norms_true"][1] / b["G0"] if len(b.get("G_norms_true") or []) > 1 else None
        if ga and gb and ga > 10 * gb:
            flags.append("first-step G1/G0 %.3g vs second %.3g" % (ga, gb))
    return flags


def steps_report(ents):
    out = ["# Stage 0, lane S — per-step records (spec 2.2 sec 4.4 per-step columns)", "",
           "Per cell: ramp steps (size in h_RK3) then dt steps. e_est = E1's raw estimate e (e_raw_final) of the accepted "
           "iterate; G0 = ||G^0||; inner(1) = inner iterations of the first pass. Built by `code/S/s_report.py`.", ""]
    flagged = []
    for e in ents:
        if e["kind"] != "OURS":
            continue
        r = e["row"]
        t = r.get("totals") or {}
        out += ["## %s  (recon %s; deferred total %s+%s ramp; acoustic CFL %s)" % (
            e["eid"], e["recon"], t.get("deferred_passes"), t.get("deferred_passes_ramp"), fmt(r.get("acoustic_cfl_max"))), "",
                "| step | size | clause | passes | deferred | e_est | ‖G⁰‖ | inner(1) | inner per pass |", "|---|---|---|---|---|---|---|---|---|"]
        for x in (r.get("start") or {}).get("ramp_steps") or []:
            ip = x.get("inner_its_per_pass") or []
            out.append("| ramp | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                x.get("size_over_unit"), x.get("stop_fired"), x.get("passes"), x.get("deferred_passes"),
                fmt(x.get("e_raw_final")), fmt(x.get("G0")), ip[0] if ip else "—", ip))
        for x in r.get("steps") or []:
            ip = x.get("inner_its_per_pass") or []
            out.append("| j=%s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                x.get("j"), e["M"], x.get("stop_fired"), x.get("passes"), x.get("deferred_passes"),
                fmt(x.get("e_raw_final")), fmt(x.get("G0")), ip[0] if ip else "—", ip))
        out.append("")
        fl = recheck(e)
        if fl:
            flagged.append("%s: %s" % (e["eid"], "; ".join(fl)))
    with open(STEPS_OUT, "w", encoding="utf-8", newline=chr(10)) as fh:
        fh.write(chr(10).join(out) + chr(10))
    return flagged


def ceiling_table(ents):
    """Spec sec 1 admissible dt for ours: largest M whose cell completes >= 5 scheme steps with no failed step (any
    window of the case; the extended window for the ceiling rungs), the smallest failed rung above it."""
    out = ["## Ceilings — ours, Table A input (spec §1 admissible Δt; ≥ 5 accepted Δt steps, no failed step)", "",
           "| case | recon | largest admissible M (Δt, window, steps, CFL_ac) | smallest failed M (window, step, clause) | completed with < 5 steps (not counted) |",
           "|---|---|---|---|---|"]
    for case, name in CASES:
        for recon in ("UPWIND5", "WENO5Z"):
            es = [e for e in ents if e["case"] == case and e["recon"] == recon and e["kind"] == "OURS"]
            if not es:
                continue
            good, bad, short = [], [], []
            for e in es:
                r = e["row"]
                st = r.get("steps") or []
                acc = sum(1 for x in st if not x.get("failed"))
                ok = str(r.get("status")) == "ok"
                if ok and acc >= 5:
                    good.append((e["M"], r, acc, e["mode"]))
                elif ok:
                    short.append("%g× (%s, %d steps)" % (e["M"], e["mode"], acc))
                else:
                    bad.append((e["M"], r, e["mode"]))
            g = max(good, key=lambda x: x[0]) if good else None
            above = [b for b in bad if g is None or b[0] > g[0]]
            b = min(above, key=lambda x: x[0]) if above else None
            gs = "%g× (Δt %s, %s %s h, %d steps, %s)" % (g[0], fmt(g[1].get("dt"), 4), g[3], g[1].get("window_units"), g[2],
                                                      fmt(g[1].get("acoustic_cfl_max"))) if g else "none"
            if b:
                rb = b[1]
                bs = "%g× (%s %s h, step j=%s, %s; CFL %s)" % (b[0], b[2], rb.get("window_units"), rb.get("failed_at_step"),
                                                         rb.get("fail_clause") or rb.get("status"), fmt(rb.get("acoustic_cfl_max")))
            else:
                bs = "none (lower bound)"
            out.append("| %s | %s | %s | %s | %s |" % (name, recon, gs, bs, ", ".join(sorted(set(short))) or "—"))
    return out + [""]


def compare_section(ents_all, ents, label, strip):
    """One change against Stage 0: per cell, this arm vs the Stage-0 cell with the same id minus the option."""
    base = {e["eid"]: e for e in ents_all if keep_stage0(e)}
    out = ["## %s vs Stage 0 (same case, rung, window, reconstruction; one change)" % label, "",
           "| cell (Stage-0 id) | status 0 → this | accepted steps 0 → this | error 0 | error this | ratio | f 0 | f this | wall 0 s | wall this s | passes 0 → this | deferred 0 → this |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in ents:
        bid = e["eid"].replace(strip, "")
        b = base.get(bid)
        if b is None:
            continue
        cb, ce = cell_row(b), cell_row(e)
        ratio = (ce["err"] / cb["err"]) if (ce["err"] and cb["err"] and cb["status"] == "ok" and ce["status"] == "ok") else None
        out.append("| %s | %s → %s | %s → %s | %s | %s | %s | %s | %s | %s | %s | %s → %s | %s → %s |" % (
            bid.replace("|", "/"), cb["status"].split(" ")[0], ce["status"].split(" ")[0], cb["steps_done"], ce["steps_done"],
            fmt(cb["err"]), fmt(ce["err"]), fmt(ratio), cb["f_tot"], ce["f_tot"], fmt(cb["wall"]), fmt(ce["wall"]),
            cb["n_p"], ce["n_p"], cb["defer"], ce["defer"]))
    return out + [""]


def keep_stage0(e):
    r = e["row"]
    return ((r.get("weight_set") or "pe_pfloor") == "pe_pfloor" and "perun" not in e["opts"]
            and not any(o in e["opts"] for o in ("oracle", "ts1", "ts2", "hermite")))


FILT = {"set": "pe_pfloor", "starter": "ramp", "tag": "stage0"}


def keep(e):
    r = e["row"]
    st = r.get("starter_opt") or "ramp"
    ws = r.get("weight_set") or "pe_pfloor"
    if "perun" in e["opts"]:
        ws = "pe_run"
    for o in ("oracle", "ts1", "ts2", "hermite"):
        if o in e["opts"]:
            st = o
    return ws == FILT["set"] and (FILT["starter"] == "any" or st == FILT["starter"])


def main():
    global OUT, STEPS_OUT
    a = sys.argv[1:]
    if "--set" in a:
        FILT["set"] = a[a.index("--set") + 1]
    if "--starter" in a:
        FILT["starter"] = a[a.index("--starter") + 1]
    if "--tag" in a:
        FILT["tag"] = a[a.index("--tag") + 1]
        OUT = os.path.join(E31, "report", "%s_S_ladders.md" % FILT["tag"])
        STEPS_OUT = os.path.join(E31, "report", "%s_S_steps.md" % FILT["tag"])
    ents = [e for e in entries() if keep(e)]
    sys.path.insert(0, HERE)
    from summary_S import SUMMARY
    lines = ["# Stage 0 — ours (Table 1, interim ramp start, pe_pfloor) on the S family: ladders", ""]
    if FILT["tag"] == "stage0":
        lines += SUMMARY.split(chr(10)) + [""]
    else:
        lines[0] = "# %s — weight set %s, start %s, S family (one change against Stage 0)" % (
            FILT["tag"], FILT["set"], FILT["starter"])
        lines += ["Stage 0 signed off by Sanaa (2026-10-13). Cells run before the sign-off carry the runner's "
                  "'provisional' label; under ruling 16 they count as Stage-1/2 cells. Nothing adopted until Sanaa rules.", ""]
    lines += [
             "Lane S, E31. Built by `code/S/s_report.py` from `results/S/entries/*.json` (+ `results/S/rescore/`). "
             "Runner `code/e31_run.py` (lane R). Units: M × Δt_RK3. Steps = scheme steps at Δt (ramp counted apart). "
             "f = raw f calls from t0 to the window end, start included; wall device-synced, compile excluded. "
             "Error = scheme norm at the window end vs the case's RK3 Δt_RK3/4 reference of the SAME reconstruction. "
             "Steps column = ACCEPTED scheme steps / planned (the runner's `steps_done` also counts the failed attempt). "
             "TIGHT rows: ‖G‖ ≤ 1e-9‖G0‖, cap 50, at every step incl. the ramp; steps column = steps that reached 1e-9; "
             "n_p = sum of best passes; f = ts1 history + Σ step f.", ""]
    allmsgs = []
    lines += ceiling_table(ents)
    if FILT["set"] == "pe_run":
        lines += compare_section(entries(), ents, "pe_run (Stage 2 pre-run)", "+perun")
    for case, name in CASES:
        for recon in ("UPWIND5", "WENO5Z"):
            es = [e for e in ents if e["case"] == case and e["recon"] == recon and e["kind"] in ("OURS", "CONV", "TIGHT", "ONE")]
            if not es:
                continue
            rows = [cell_row(e) for e in es]
            rows.sort(key=lambda c: ({"OURS": 0, "CONV": 1, "TIGHT": 2, "ONE": 3}[c["kind"]], c["mode"], c["M"]))
            h = es[0]["row"].get("h_unit")
            lines += ["## %s — %s (%s)" % (name, "linear upwind-5" if recon == "UPWIND5" else "WENO5-Z", case), "",
                      "Δt_RK3 = %s. e_ref: see the reference line under the table." % fmt(h, 4), "",
                      "| kind | window | M | Δt | status | steps | error (end) | clauses (steps; ramp) | n_p | n_K | cap hits | deferred (steps+ramp) | heat-CG / M⁻¹ | start f | f | wall s | f-law | CFL_ac max |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for c in rows:
                err = fmt(c["err"])
                if c["status"] != "ok" and c["last_valid"]:
                    err = "last valid c=%s: %s" % (c["last_valid"].get("c"), fmt(c["err"]))
                lines.append("| %s | %s | %s | %s | %s | %s | %s | %s; %s | %s | %s | %s | %s+%s | %s | %s | %s | %s | %s | %s |" % (
                    c["kind"], "%s (%s h)" % (c["mode"], c["window"]), c["M"], fmt(c["dt"], 4), c["status"], c["steps"],
                    err, c["clauses"], c["clauses_ramp"], c["n_p"], c["n_K"], c["caps"], c["defer"], c["defer_r"],
                    fmt(c["hcg"]), c["f_start"], c["f_tot"], fmt(c["wall"]), c["flaw"], fmt(c["cfl"])))
            refl = []
            for T in sorted(set(c["window"] for c in rows if c["window"] and c["kind"] != "ONE")):
                q = eref(case, recon, T)
                if q and "e_ref" in q:
                    refl.append("T = %g h: e(h) %s, e(h/2) %s, R %.3f, p %.2f, e_ref %s" % (
                        T, fmt(q["e_h"]), fmt(q["e_h2"]), q["R"], q["p"], fmt(q["e_ref"])))
                    for c in rows:
                        if c["kind"] != "ONE" and c["status"] == "ok" and c["window"] == T and c["err"] is not None and q["e_ref"] == q["e_ref"] and c["err"] < 10 * q["e_ref"]:
                            c["reflim"] = True
                else:
                    refl.append("T = %g h: reference check not available yet (lane DS RK3 h, h/2)" % T)
            lines.append("Reference (lane DS, RK3 Δt_RK3/4; spec §3): " + " | ".join(refl))
            rl = ["%s %s %g×" % (c["kind"], c["mode"], c["M"]) for c in rows if c.get("reflim")]
            if rl:
                lines.append("Reference-limited (error < 10 e_ref): " + ", ".join(rl))
            for kind in ("OURS", "CONV"):
                for mode in ("base", "ext"):
                    pts = sorted([(c["M"], c["err"], c["window"]) for c in rows if c["kind"] == kind and c["mode"] == mode
                                  and c["status"] == "ok" and c["err"] is not None], key=lambda x: x[0])
                    prs = []
                    for (m1, e1, w1), (m2, e2, w2) in zip(pts, pts[1:]):
                        if w1 != w2:
                            continue        # non-divisor rung: different end time, no pair order
                        if e1 and e2 and e1 > 0 and e2 > 0:
                            prs.append("%g→%g: %.2f" % (m1, m2, math.log(e2 / e1) / math.log(m2 / m1)))
                    if prs:
                        lab = {"OURS": "ours (production)", "CONV": "ours (converged solve, Table B scheme order)"}[kind]
                        lines.append("Pair orders %s, %s window (p = ln(e2/e1)/ln(M2/M1), same end time only): %s" % (
                            lab, mode, "; ".join(prs)))
            lines.append("")
            msgs = consistency(rows)
            for mode in ("base", "ext"):
                nm = monotone_note([c for c in rows if c["mode"] == mode])
                if nm:
                    msgs.append("errors non-monotone in M (%s window): %s" % (mode, "; ".join(nm)))
            lines.append("")
            if msgs:
                lines += ["Consistency findings:"] + ["- " + m for m in msgs] + [""]
                allmsgs += ["%s %s: %s" % (case, recon, m) for m in msgs]
            if recon == "UPWIND5":
                idl = []
                for e in es:
                    if e["kind"] == "OURS" and e["mode"] == "base":
                        r = identity(case, e)
                        if r:
                            s = "- %g×: %d/%d common steps identical (ours %d, weekend %d steps) vs `%s`" % (
                                e["M"], r["same"], r["n"], r.get("n_ours", 0), r.get("n_wk", 0), r["ref"])
                            if r["first"]:
                                j, ka, kb = r["first"]
                                s += "; first difference step %d: ours (n_p, inner, clause) %s, weekend %s" % (j, ka, kb)
                            idl.append(s)
                if idl:
                    lines += ["Identity check (§4.3) vs the weekend cells (RK3 start there, ramp here):"] + idl + [""]
    flagged = steps_report(ents)
    lines += ["## Ramp-cell re-check (spec 2.2 §4.3(b), from the logs)", "",
              "Flags: e_est jump > 10× between consecutive steps among the first eight Δt steps; first Δt step vs the "
              "second: inner per pass > 2× or ‖G₁‖/‖G⁰‖ > 10× worse. Per-step records: `report/stage0_S_steps.md`.", ""]
    lines += (["- " + f for f in flagged] or ["- no cell flagged"]) + [""]
    lines += ["## Consistency summary", ""] + (["- " + m for m in allmsgs] or ["- no findings"]) + [""]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", OUT, len(ents), "entries;", len(allmsgs), "findings")


if __name__ == "__main__":
    main()
