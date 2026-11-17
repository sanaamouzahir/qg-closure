"""p2d.converters -- production run folders and reports -> the schema tables (no run; CPU).

One mapping serves the converted 16 Nov records (D1, D9, D10) AND the new runs of this package (P1, P2, P8, P10):
both are folders written by the production runner (nof / il_gen_nocap through wp_solver: row.json, summary.json,
passes.csv, solves.csv, steps.csv, solves_k.csv), plus, for new runs, this package's p2raw/ files.

Costs: the production V2 pricing (pricing.Pricer = wp_report.price_run on the configured tables; per-solve k from
solves_k.csv when its check passed, else kbar), the net at its measured price.  A converted run whose production
report (runs_all.csv) carries the headline cost uses THAT number (C_headline: V2, measured net, start excluded)
-- converted, not recomputed; the per-step / per-pass costs are priced from their stored ledgers (kbar).
C_gated (P1): accepted step = the cost of its gated passes (gate_open: the production recorder's gate (G1)-(G4)
flag); rejected step = the whole full attempt plus its sub-steps."""
import csv
import json
import math
import os


def _rcsv(p):
    if not os.path.exists(p):
        return []
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _rjson(p, default=None):
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _f(x):
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _i(x):
    v = _f(x)
    return int(v) if v is not None else None


def _b(x):
    if x in (True, False):
        return bool(x)
    if x in ("True", "true", "1", 1):
        return True
    if x in ("False", "false", "0", 0):
        return False
    return None


def _jl(x):
    if x in (None, ""):
        return None
    try:
        return json.loads(x)
    except ValueError:
        return None


def full_attempt_id(step, variant, attempt="main", rule="R-std", mode="standard"):
    return "s%06d_%s_%s_%s%s" % (int(step), variant, rule, mode, "" if attempt in (None, "", "main") else "_" + attempt)


def piece_attempt_id(step, variant, solve):
    return "s%06d_%s_piece%04d" % (int(step), variant, int(solve))


def piece_label(kind, h_over_dt):
    return "full" if kind == "full" else "sub:%s" % ("%.10g" % float(h_over_dt) if h_over_dt not in (None, "") else "NA")


class RunFolder:
    """one production run folder (case/N####/arm)"""

    def __init__(self, d):
        self.d = d
        self.row = _rjson(os.path.join(d, "row.json"), {}) or {}
        self.sm = _rjson(os.path.join(d, "summary.json"), {}) or {}
        self.passes = _rcsv(os.path.join(d, "passes.csv"))
        self.solves = _rcsv(os.path.join(d, "solves.csv"))
        self.steps = _rcsv(os.path.join(d, "steps.csv"))
        self.p2 = os.path.join(d, "p2raw") if os.path.isdir(os.path.join(d, "p2raw")) else None
        self.extras = {}
        if self.p2:
            for r in _rcsv(os.path.join(self.p2, "ref_pass_extras.csv")):
                self.extras[(int(r["step"]), int(r["solve_in_step"]), int(r["k"]))] = r

    def solves_k(self, SK):
        chk = _rjson(os.path.join(self.d, "solves_k_check.json"), {}) or {}
        if chk.get("ok") and os.path.exists(os.path.join(self.d, "solves_k.csv")):
            return SK.read(self.d)
        return None


def convert_run(rf, ids, pricer, variant, method, SK=None, headline=None, max_passes=None, source="new"):
    """(runs_row, steps_rows, passes_rows) of one run folder.  ids = dict(campaign, case, grid_n); headline = the
    production report's C_headline (converted runs) or None (priced here)"""
    N = int(rf.row.get("N") or rf.sm.get("N") or 0)
    base = dict(ids, variant=variant)
    run_id = "%s_%s_N%04d" % (variant, ids["case"], N)
    base["run_id"] = run_id
    solves = {int(s["solve"]): s for s in rf.solves}
    by_step = {}
    for s in rf.solves:
        by_step.setdefault(int(s["step"]), []).append(s)
    for v in by_step.values():
        v.sort(key=lambda s: int(s["solve"]))
    rank = {int(s["solve"]): j for v in by_step.values() for j, s in enumerate(v)}
    passes_rows = []
    cpass = {}
    for n_, p in enumerate(rf.passes):
        if max_passes is not None and n_ >= max_passes:
            break
        st, so, k = int(p["step"]), int(p["solve"]), int(p["k"])
        s = solves.get(so, {})
        kind = p.get("kind") or s.get("kind")
        hod = s.get("h_over_dt") if s else p.get("h_over_dt")
        led = _jl(p.get("ledger")) or {}
        c = pricer.price(led, N) if pricer is not None else dict(C=None)
        cpass[(so, k)] = (c["C"], _b(p.get("gate_open")))
        ex = rf.extras.get((st, rank.get(so, -1), k), {})
        aid = full_attempt_id(st, variant, p.get("attempt")) if kind == "full" else piece_attempt_id(st, variant, so)
        passes_rows.append(dict(base, rule="R-std", shadow=False, step=st, attempt_id=aid,
                                piece=piece_label(kind, hod), depth=_i(p.get("depth")) or 0,
                                h_over_dt=_f(hod) if _f(hod) is not None else 1.0, k=k, nu=_f(p.get("nu")),
                                d_S=_f(p.get("d")), D_S=_f(p.get("D")), c_S=_f(p.get("c")) or 0.0,
                                q_gate=_f(p.get("q_phi")), rho=_f(p.get("q_D")), h_gain=_f(ex.get("h_gain")),
                                cos_d_dprev=_f(ex.get("cos_d_dprev")), gate_open=_b(p.get("gate_open")),
                                corr_on=bool(_b(p.get("net_on"))), act=p.get("act") or None,
                                test=p.get("test") or None, e_2=_f(ex.get("e_2")), e_S=_f(ex.get("e_S")),
                                C_pass=c["C"], source=source))
    sdiag = set()
    if rf.p2 and os.path.exists(os.path.join(rf.p2, "attempts.jsonl")):
        for ln in open(os.path.join(rf.p2, "attempts.jsonl")):
            a = json.loads(ln)
            if not a.get("shadow"):
                sdiag.add(int(a["step"]))
    steps_rows = []
    n_att = n_acc = n_rej = n_pc = n_pcr = 0
    cg_total = 0.0
    cg_ok = True
    for st in rf.steps:
        i = int(st["step"])
        sv = by_step.get(i, [])
        full = [s for s in sv if s["kind"] == "full"]
        pcs = [s for s in sv if s["kind"] != "full"]
        acc = [s for s in full if _b(s.get("ok"))]
        rej = [s for s in full if _b(s.get("ok")) is False]
        prej = [s for s in pcs if _b(s.get("ok")) is False]
        cs = [pricer.price(_jl(s.get("ledger")) or {}, N)["C"] if pricer is not None else None for s in sv]
        c_step = sum(cs) if cs and all(x is not None for x in cs) else None
        if rej:
            cg = c_step
        else:
            vals = [cpass.get((int(s["solve"]), kk)) for s in full for kk in range(int(s.get("n_pass_rows") or 0))]
            cg = sum(v[0] for v in vals if v and v[1]) if vals and all(v is not None and v[0] is not None
                                                                          for v in vals) else None
        if cg is None:
            cg_ok = False
        else:
            cg_total += cg
        q_rej = None
        cos_rej = None
        if rej:
            ql = _jl(rej[-1].get("q_phi_list")) or []
            q_rej = _f(ql[-1]) if ql else None
            ex = rf.extras.get((i, rank.get(int(rej[-1]["solve"]), -1), int(rej[-1].get("n_pass_rows") or 0) - 1), {})
            cos_rej = _f(ex.get("cos_d_dprev"))
        n_att += len(full)
        n_acc += len(acc)
        n_rej += len(rej)
        n_pc += len(pcs)
        n_pcr += len(prej)
        steps_rows.append(dict(base, step=i, t_from=_f(st.get("t_from")), t=_f(st.get("t")), dt=_f(st.get("dt")),
                               fell_back=bool(_b(st.get("fell_back"))), n_full_attempted=len(full),
                               n_full_accepted=len(acc), n_full_rejected=len(rej),
                               npass_full=sum(int(s.get("npass") or 0) for s in full), n_pieces=len(pcs),
                               n_pieces_rejected=len(prej), npass_pieces=sum(int(s.get("npass") or 0) for s in pcs),
                               depth_max=max([int(s.get("depth") or 0) for s in pcs], default=None),
                               net_calls=_i(st.get("net_calls")), stop_kind=st.get("stop") or None, C_step=c_step,
                               C_gated=cg, q_reject=q_rej, cos_reject=cos_rej,
                               in_sdiag=(i in sdiag) if rf.p2 else None, source=source))
    so = rf.row.get("scheme_options") or {}
    net = rf.row.get("net") or {}
    if headline is not None:
        c_total = headline
    elif pricer is not None:
        st_led = (rf.row.get("ledger_by_comp") or {}).get("start") or {}
        led = pricer.WR.sub_ledger(rf.row.get("ledger"), st_led)
        c_total = pricer.price(led, N, solves=rf.solves_k(SK) if SK is not None else None)["C"]
    else:
        c_total = None
    nn_key = None
    if net.get("name"):
        nn_key = "nn[%s]" % net["name"]
    runs_row = dict(base, method=method, rule="R-std", stop_mode="standard", start=None, N=N, dt=_f(rf.row.get("dt")),
                    dt_over_h_rk3=_f(rf.row.get("dt_over_h_rk3")), T_window_h_rk3=_f(rf.row.get("window_h_rk3")),
                    L_update=("per pass (L at the iterate)" if so.get("L_at") == "iterate" else so.get("L_at")),
                    predictor=so.get("pred"), error_estimate=so.get("est_mode"), piece_net=so.get("substep_net"),
                    code_commit=rf.sm.get("tree_commit") or rf.row.get("code_commit"),
                    net_ckpt=net.get("path"), net_sha256=net.get("sha256"),
                    price_table=(pricer.paths.get("main_json") if pricer is not None else None),
                    net_price_feq=(pricer.net_price(nn_key)[0] if (pricer is not None and nn_key) else None),
                    completed=bool(rf.sm.get("complete")), status=rf.sm.get("status") or rf.row.get("status"),
                    n_steps=len(rf.steps), n_full_attempted=n_att, n_full_accepted=n_acc, n_rejected=n_rej,
                    n_pieces=n_pc, n_pieces_rejected=n_pcr, net_calls=_i(rf.sm.get("net_calls")), C_total=c_total,
                    C_gated_total=(cg_total if cg_ok else None), eps_T_scheme=_f(rf.sm.get("err_T_scheme_norm")),
                    eps_T_rel=_f(rf.sm.get("err_T_rel_l2")), job_id=rf.row.get("job"), source=source)
    if pricer is not None and pricer.paths.get("main_json") and os.path.isfile(pricer.paths["main_json"]):
        from .prov import sha256_file
        runs_row["price_table_sha256"] = sha256_file(pricer.paths["main_json"])
    return runs_row, steps_rows, passes_rows


def runs_all_rows(path):
    return _rcsv(path)


def comparator_runs(runs_all, case, ids, wp_root, source):
    """D10: the comparator rows (ARK3 / ARK4 warm and cold, RK3 / RK4) of the production report, as runs rows; old
    pre-recost rows keep their stored cost and are labelled through price_table"""
    out = []
    for r in runs_all:
        if r["case"] != case or r["arm"] in ("HERM", "HERMES"):
            continue
        sch = (r.get("scheme") or r["arm"].split()[0]).lower()
        var = r.get("variant") or (r["arm"].split()[1] if len(r["arm"].split()) > 1 else "")
        N = _i(r["N"])
        nrej = None
        js = os.path.join(wp_root, "cmp", "%s__%s" % (sch, var), case, "N%05d.json" % N) if wp_root else None
        if js and os.path.exists(js):
            nrej = _i((_rjson(js, {}) or {}).get("halvings"))
        old = str(r.get("old")) == "True"
        out.append(dict(ids, run_id="%s_%s_%s_N%05d%s" % (sch, var, case, N, "_old" if old else ""),
                        variant=r["arm"], method=sch, rule=None, stop_mode=None, start=var, N=N, dt=_f(r.get("dt")),
                        dt_over_h_rk3=_f(r.get("dt_over_h_rk3")), completed=(str(r.get("completed")) == "True"),
                        status=r.get("status") or None, n_steps=_i(r.get("steps")), n_rejected=nrej,
                        C_total=_f(r.get("C_headline")), eps_T_scheme=_f(r.get("eps_scheme")),
                        eps_T_rel=_f(r.get("eps_rel_l2")),
                        price_table=(r.get("cost_label") or None), source=source))
    return out


def checkpoints_from_selection(sel_csv, round_label, train_dir=None, source=None):
    rows = _rcsv(sel_csv)
    chosen = set(r["ckpt"].split(" ", 1)[1] for r in rows if str(r["ckpt"]).startswith("CHOSEN "))
    out = []
    for r in rows:
        if str(r["ckpt"]).startswith("CHOSEN"):
            continue
        sha = None
        if train_dir:
            dj = _rjson(os.path.join(train_dir, r["ckpt"], "DONE.json"), {}) or {}
            sha = dj.get("weights_sha256_zm")
        sc = r.get("score")
        out.append(dict(round=round_label, variant=r["variant"], ckpt=r["ckpt"], epoch_done=_i(r.get("epoch_done")),
                        L_E=None, L_E_projected=_f(r.get("val_E")),
                        S_theta=(float("inf") if str(sc).strip().lower() in ("inf", "infinity") else _f(sc)),
                        selected=r["ckpt"] in chosen, net_sha256=sha, source=source or "converted:%s" % sel_csv))
    return out


def checkpoints_from_train_csv(train_csv, round_label, source=None):
    out = []
    for r in _rcsv(train_csv):
        out.append(dict(round=round_label, variant=r["net"], ckpt="%s_best" % r["net"], epoch_done=_i(r.get("best_epoch")),
                        L_E=None, L_E_projected=_f(r.get("best_val")), S_theta=None, selected=True,
                        net_sha256=r.get("sha_zm") or None, source=source or "converted:%s" % train_csv))
    return out
