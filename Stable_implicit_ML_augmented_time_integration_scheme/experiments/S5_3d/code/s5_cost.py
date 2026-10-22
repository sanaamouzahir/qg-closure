"""S5 cost lane in 3-D (the 3-D analogue of HOI benchmark/prices.py + step_profile.py + the Cmeas parts of recost):

    python s5_cost.py prices  --case C [--state u0|ref:<c>|mid]                       price table of (case, N, GPU)
    python s5_cost.py netprices --case C[,C2..] --models-root DIR [--names a,b] [--replace]
                                                                                      the TRAINED nets' rows, appended
    python s5_cost.py scaling --case C --N 32,64,128                                  one case's prices at each N
    python s5_cost.py scaling-report                                                  scaling table (md + csv), PNG + caption
    python s5_cost.py recost  --runs DIR [--strict]                                   Cmeas of every S5 row from its ledger
    python s5_cost.py profile --case C --scheme rhem3|ark3 --M m                      per-step measured cost profile
    python s5_cost.py keys    --case C                                                  the key-coverage check (one context)
Every command takes --root R (default: experiments/S5_3d; alias --out) and --campaign C (default step_profile_20261022)
and writes by the folder rule <what>/<campaign>/<sub>:
    R/prices/C/<case>/N<size>/{csv,json}     one price table per (case, N, GPU model) + its json (raw timings, fits,
                                             provenance); the scaling tables (<case>_scaling) sit in the same folders
    R/tables/C/scaling/{md,csv}              SCALING_TABLE.md / .csv + the per-case scaling_<case>.csv (finished marker)
    R/plots/C/scaling/{png,md}               component_scaling.png + captions.md
    R/costs/C/recost/{md,json}               RECOST_TABLE.md + RECOST.json
    R/profiles/C/<case>/{json,md}            PROFILE__<case>__<scheme>__x<M>.json / .md
    R/logs/C/                                the Slurm log (s5_cost.slurm)

prices   tools/prices3d.build_price_table at the case's state (u0, a reference state ref:<c>, or 'mid' = the reference
         at the middle of the S5 window, the plan's "realistic state"): every component BY ITSELF -- primitives, vector
         ops of the state size, the FFT, the solves split into per-GMRES-iteration / per-solve overhead / set-up of a new
         shift (both poles of the three-step scheme), and the three feature builds (net of kappa / speed).  No net rows:
         the arms' nets are priced after training by `netprices` under their manifest names (--untrained-nets adds
         untrained default architectures, for studies only).  One CSV per (case, N, GPU model).
netprices  after training: loads the trained nets from their model folders (manifest + weights) and APPENDS one
         nn[<manifest name>] row per net to each case's existing table (the names the arms charge); a key the table
         already holds is skipped (resume-safe; --replace re-measures); a not-yet-trained name is skipped and reported;
         refuses a table measured on another GPU model; several cases = one python process per case.
scaling  the same components on the case's mid-window state at its own N and Fourier-resampled to the other N
         (ctx16.resample_state / context_at); scaling-report: the table (time per call and t / t_f per N, exponent of
         t ~ (N^3)^p), one PNG (median over the cases, range as a band) and its caption.
recost   for every row of every S5 JSON in --runs: its ledger counts x the price table of (case, N, the run's GPU) ->
         Cmeas, T_model, the per-component C_<comp>, f count, and coverage = T_model / wall (wall = the run's median of 3
         after one warm-up).  Price-coverage preflight per row: a counted key without a price refuses that row ('refused:
         no price for ...'); --strict exits non-zero if any row was refused.  Writes RECOST.json + RECOST_TABLE.md.
profile  the HOI step_profile protocol in 3-D: one cold march (compiles; not profiled), then a march with the
         device-synchronised per-key timers ON (rhem3 timing=True, ARK3 timer); per step: the ledger counts, the timed
         seconds per key, t_step (synced), t_other = t_step - sum of the timed keys, the per-call price of each key
         measured IN this run (tau_k = time / count), Cmeas_step = sum_k n_k tau_k / tau_f and Cwall_step = t_step / tau_f.
keys     runs every 3-D path that charges the ledger (rhem3 defaults; rhem3 with the measured fallback and L at every
         iterate; rhem3 with untrained pass / estimator / predictor nets; ARK3; RK3) a few steps on the case and asserts
         that every key it charged is priced by prices3d + nnprice on the same case (tests/test_price_keys3d.py runs it).
One process per call; jax only inside the commands (pure python at import).
"""
import argparse
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import s5_run as S5  # noqa: E402  (sets the deterministic XLA flag; jax-free at import)
from integrators.tools import cost3d as CO  # noqa: E402
from integrators.tools import ledger3d as LG  # noqa: E402

S5DIR = os.path.dirname(CODE)
CAMPAIGN = "step_profile_20261022"


def outdirs(a):
    """the folder rule <what>/<campaign>/<sub> under --root (experiments/S5_3d)"""
    R, C = a.root, a.campaign
    parts = os.path.normpath(os.path.abspath(R)).replace("\\", "/").split("/")
    if any(x in parts for x in ("prices", "tables", "plots", "costs", "profiles", "logs", "probes")):
        sys.exit("== STOP: --root/--out is the experiments/S5_3d folder (outputs go to <what>/%s/<sub> under it), "
                 "not %s" % (C, R))
    return {"prices": os.path.join(R, "prices", C), "tables": os.path.join(R, "tables", C, "scaling"),
            "plots": os.path.join(R, "plots", C, "scaling"), "costs": os.path.join(R, "costs", C, "recost"),
            "profiles": os.path.join(R, "profiles", C), "logs": os.path.join(R, "logs", C)}


def _tables_of(a, case):
    import glob
    return glob.glob(os.path.join(outdirs(a)["prices"], case, "N*", "csv", "prices3d_%s_N*_*.csv" % case))


def _atomic_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


COVERAGE_OK = (0.8, 1.25)       # T_model / wall outside this band is flagged (the plan's consistency check)


def coverage_flag(cov):
    try:
        cov = float(cov)
    except (TypeError, ValueError):
        return "-"
    if cov != cov:
        return "-"
    return "ok" if COVERAGE_OK[0] <= cov <= COVERAGE_OK[1] else "FLAG"


MID = {"TGVL_64": 100, "KHr_64": 100, "SLABprm_64": 100, "H1_64": 452, "Q1a_64": 335, "HOT_64": 800,
       # 128^3: the reference save point nearest the middle of the case's window (REF__<key>.json points)
       "TGVL_128": 200, "KHr_128": 820, "H1_128": 4500, "Q1a_128": 1350, "HOT_128": 6200,
       "TGV16": 12, "SLAB16": 12}


def scaling_fit(Ns, ts):
    """least squares log t = c + p log(N^3) over every N: (p, rms residual in log10 units; nan with < 2 points)"""
    pts = [(math.log10(float(n) ** 3), math.log10(t)) for n, t in zip(Ns, ts) if t > 0]
    if len(pts) < 2:
        return float("nan"), float("nan")
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    vx = sum((x - mx) ** 2 for x, _ in pts)
    if vx <= 0:
        return float("nan"), float("nan")
    pe = sum((x - mx) * (y - my) for x, y in pts) / vx
    c0 = my - pe * mx
    rms = math.sqrt(sum((y - (c0 + pe * x)) ** 2 for x, y in pts) / len(pts))
    return pe, rms


def state_t(case, how):
    """t of the state a table is measured on (None when it is not a listed reference point)"""
    if how == "u0":
        return float(case.t0)
    c = MID.get(case.name) if how == "mid" else int(how.split(":", 1)[1])
    return None if c is None else float(case.t0 + c * case.h)


def state_of(case, how):
    if how == "u0":
        return case.u0, "u0 (t0)"
    c = MID.get(case.name) if how == "mid" else int(how.split(":", 1)[1])
    if c is None:
        return case.u0, "u0 (no mid-window reference point listed for %s)" % case.name
    if hasattr(case, "R31"):
        u = case.R31.load_ref(case.name, c, case.u0.shape)
    else:
        u = case.refs.get(int(c))
    if u is None:
        return case.u0, "u0 (reference at c = %s missing)" % c
    return u, "reference at c = %d (t0 + %d h_RK3)" % (c, c)


def cmd_prices(a):
    from integrators.tools import prices3d as PR
    have = _tables_of(a, a.case)
    if have and not a.force:                                 # finished marker: the table exists (written atomically)
        print("== SKIP (finished): %s" % ", ".join(have))
        return 0
    case = S5.Case(a.case)
    u, desc = state_of(case, a.state)
    from ml3d import nnprice
    extra = nnprice.feature_price_calls(case.prob, u, h=case.h, fields=_fields(case))
    if a.untrained_nets:
        extra.update(nnprice.net_price_calls(case.prob, u, nnprice.untrained_default_nets(), h=case.h,
                                             fields=_fields(case)))
    N = int(u.shape[-1])
    st_ = {"t": state_t(case, a.state) if desc.startswith("reference") else float(case.t0), "description": desc}
    path, pr = PR.build_price_table(case.prob, u, case.spec["M"][0] * case.h if case.spec["M"] else case.h, a.case, N,
                                    outdirs(a)["prices"], fields=_fields(case), extra=extra,
                                    note="state = %s" % desc, state=st_)
    print("== price table %s (%d keys, state %s): f %.3g ms" % (path, len([k for k in pr if not k.startswith("_")]), desc,
                                                               1e3 * pr["f"]))
    return 0


def _model_dirs(a):
    """the model folders: --models (explicit folders) or --models-root + --names; a name whose folder (manifest) does not
    exist yet is skipped and reported (e.g. the in-loop net before train_loop)"""
    if a.models:
        return [d.strip() for d in a.models.split(",") if d.strip()], []
    dirs, missing = [], []
    for nm in [x.strip() for x in a.names.split(",") if x.strip()]:
        d = os.path.join(a.models_root, nm)
        (dirs if os.path.exists(os.path.join(d, "manifest.json")) else missing).append(d)
    return dirs, missing


def cmd_netprices(a):
    """the trained nets' prices: append one nn[<manifest name>] row per net to each case's 64^3 table (after training,
    same GPU model).  Resume-safe: a key the table already holds is skipped (re-measured only with --replace); several
    cases -> one python process per case (each builds its own context)."""
    import subprocess
    cases = [c.strip() for c in a.case.split(",") if c.strip()]
    if len(cases) > 1:
        rc = 0
        for c in cases:
            argv = [sys.executable, "-B", os.path.abspath(__file__), "netprices", "--case", c, "--state", a.state,
                    "--root", a.root, "--campaign", a.campaign] + (["--models", a.models] if a.models else
                                       ["--models-root", a.models_root, "--names", a.names]) + (
                ["--replace"] if a.replace else [])
            r = subprocess.run(argv)
            print("== netprices %s exit %d" % (c, r.returncode), flush=True)
            rc = rc or r.returncode
        return rc
    from integrators.tools import prices3d as PR
    from ml3d import nnprice
    from integrators.tools import ledger3d as LGx
    c = cases[0]
    have = _tables_of(a, c)
    if len(have) != 1:
        print("== STOP: %d price tables of %s under %s (build it first with `prices`)" % (len(have), c,
                                                                                      outdirs(a)["prices"]))
        return 2
    dirs, missing = _model_dirs(a)
    for d in missing:
        print("== not yet trained (skipped): %s" % d)
    if not dirs:
        print("== no trained net to price for %s" % c)
        return 0
    priced = set(LGx.load_prices(have[0]))
    nets = nnprice.load_trained(dirs)
    todo = [n for n in nets if a.replace or nnprice.net_key(n) not in priced]
    for n in nets:
        if n not in todo:
            print("== already priced (skipped): %s" % nnprice.net_key(n))
    if not todo:
        return 0
    case = S5.Case(c)
    u, desc = state_of(case, a.state)
    calls = nnprice.net_price_calls(case.prob, u, todo, h=case.h, fields=_fields(case))
    try:
        pr = PR.append_rows(have[0], calls, c, int(u.shape[-1]), case.h, note="trained nets, state = %s" % desc,
                            replace=a.replace)
    except ValueError as ex:
        print("== STOP: %s" % ex)
        return 3
    print("== appended to %s: %s" % (have[0], ", ".join("%s %.3g ms" % (k, 1e3 * v) for k, v in sorted(pr.items()))))
    return 0


LABELS = {   # plain words + formulas for the canvases (no code names)
    "f": r"$f(u)$", "jv": r"$J(u)\,v$", "hv": r"$H(u)[v]\,w$", "L_apply": r"$L\,v$", "L_form[3d]": r"form $L$ at a new point",
    "admissible": r"admissibility test", "kappa": r"$\kappa/(\rho c_v)$ field", "speed": r"$|u|+c$ field",
    "gmres_it_r": r"one GMRES iteration, real shift", "gmres_it_c": r"one GMRES iteration, complex shift",
    "solve_r": r"solve overhead, real shift", "solve_c": r"solve overhead, complex shift",
    "solve_setup_r": r"new shift set-up, real", "solve_setup_c": r"new shift set-up, complex",
    "feat[pass_channels]": r"inputs of the pass-correction net", "feat[est_features]": r"inputs of the estimator",
    "feat[pred_channels3]": r"inputs of the predictor",
}


def _label(k):
    if k in LABELS:
        return LABELS[k]
    for kind, lab in (("axpy", r"$y \leftarrow a x + y$"), ("scale", r"$x \leftarrow a x$"), ("norm", r"$\|x\|$"),
                      ("dot", r"$\langle x, y\rangle$"), ("vop", r"elementwise test")):
        if k == kind or k.startswith(kind + "["):
            return lab
    if k.startswith("rfft3"):
        return r"3-D real FFT"
    if k.startswith("nn["):
        nm = k[3:-1]
        kind = {"N2": "pass-correction net", "P1": "predictor net", "N3": "estimator net"}.get(nm.split("_")[0], "net")
        var = " (axis-separable)" if nm.endswith("sep") else (" ($3^3$ kernels)" if nm.endswith("full") else "")
        import re
        dil = re.search(r"dil(\d+)", nm.lower())
        dil = (", dilations up to %s" % dil.group(1)) if dil else ""
        loop = ", trained in the loop" if "loop" in nm.lower() else ""
        return "forward pass, %s%s%s%s" % (kind, var, dil, loop)
    return k


def _canon(k):
    """the size-independent name of a key (vector ops / FFT carry their size in the key)"""
    return k.split("[n=")[0] if "[n=" in k else (k.split("[N=")[0] if "[N=" in k else k)


def cmd_scaling(a):
    """one case: its mid-window state (64^3 cases; the wiring cases' own state) priced at its own N and Fourier-resampled
    to the other N (ctx16.resample_state / context_at): every component by itself at each N (one price table per N,
    label <case>_scaling), the per-case summary md/scaling_<case>.json (the finished marker).  scaling-report merges
    the cases into md/SCALING_TABLE.md, one PNG and its caption."""
    import numpy as np
    import ctx16
    import kcache
    from integrators.rhs import jaxfluids_heat as JH
    from integrators.tools import prices3d as PR
    from ml3d import nnprice
    from ml3d.fields3d import Fields
    Ns = [int(x) for x in a.N.split(",")]
    jp = os.path.join(outdirs(a)["tables"], "csv", "scaling_%s.csv" % a.case)
    if os.path.exists(jp):                                   # finished marker: a rerun skips
        print("== SKIP (finished): %s" % jp)
        return 0
    base = S5.Case(a.case)
    u_mid, desc = state_of(base, "mid")
    N0 = int(u_mid.shape[-1])
    dt = (base.spec["M"][0] if base.spec["M"] else 1.0) * base.h
    rows, clipped = {}, {}
    for N in Ns:
        if N == N0:
            cx, prob, u = base.cx, base.prob, u_mid
            kcache.new_context(cx.ops)
            clipped[N] = 0
        else:
            uN, nclip = ctx16.resample_state(np.asarray(u_mid), N, float(base.cx.gas[0]))
            cx = ctx16.context_at(base.cx, uN, N)
            prob = JH.Prob3D(cx, cx.norm_weights)
            u = cx.S.u
            clipped[N] = nclip
        fields = Fields.from_context(cx, prob.w)
        extra = nnprice.feature_price_calls(prob, u, h=base.h, fields=fields)
        extra.update(nnprice.net_price_calls(prob, u, nnprice.untrained_default_nets(), h=base.h, fields=fields))
        st_ = {"t": state_t(base, "mid"), "description": "%s, %s" % (desc, "own grid" if N == N0 else
                                                                         "Fourier-resampled to N = %d" % N),
               "clipped_cells": clipped[N]}
        path, pr = PR.build_price_table(prob, u, dt, "%s_scaling" % a.case, N, outdirs(a)["prices"], fields=fields,
                                        state=st_,
                                        extra=extra, group=a.case,
                                        note="scaling: %s %s, %s at N = %d (%d cells clipped)" % (
                                            a.case, desc, "own grid" if N == N0 else "Fourier-resampled", N, clipped[N]))
        rows[N] = {_canon(k): v for k, v in pr.items() if not k.startswith("_")}
        print("== %s N = %d: %d keys, f %.3g ms, clipped %d -> %s" % (a.case, N, len(rows[N]), 1e3 * rows[N]["f"],
                                                                       clipped[N], path), flush=True)
    lines = ["case,state,N_source,N,clipped_cells,key,median_s"]
    for N in Ns:
        for k in sorted(rows[N]):
            lines.append('%s,"%s",%d,%d,%d,"%s",%r' % (a.case, desc, N0, N, clipped[N], k, float(rows[N][k])))
    _atomic_text(jp, "\n".join(lines) + "\n")
    return 0


def _read_scaling(path):
    import csv
    d = None
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if d is None:
                d = {"case": r["case"], "state": r["state"], "N_source": int(r["N_source"]), "clipped_cells": {},
                     "prices_s": {}}
            N = int(r["N"])
            d["clipped_cells"][N] = int(r["clipped_cells"])
            d["prices_s"].setdefault(N, {})[r["key"]] = float(r["median_s"])
    return d


def cmd_scaling_report(a):
    """md/scaling_<case>.json of every case -> md/SCALING_TABLE.md (per case: time per call and t / t_f at each N, the
    exponent p of t ~ (N^3)^p), png/scaling/component_scaling.png (per component, the median over the cases at each N)
    and md/captions.md"""
    import glob
    T = outdirs(a)["tables"]
    docs = [_read_scaling(p_) for p_ in sorted(glob.glob(os.path.join(T, "csv", "scaling_*.csv")))
            if os.path.basename(p_).startswith("scaling_")]      # case-sensitive: not SCALING_TABLE.csv (Windows glob)
    docs = [d for d in docs if d]
    if not docs:
        print("== no scaling results under %s" % T)
        return 2
    C = ["case,component,key," + ",".join("N%d_ms,N%d_t_over_f" % (n, n) for n in sorted(
        set(int(n) for d in docs for n in d["prices_s"]))) + ",p,p_fit_rms_log10"]
    L = ["# Per-component price against the grid size", "",
         "Each component timed by itself (one warm call, then the median of three rounds of eleven synchronised "
         "timings). Columns: time per call (ms) and in units of one f at each N; p = the exponent of t ~ (N^3)^p "
         "from a least-squares fit of log t against log N^3 over every N (1 = linear in the number of cells); fit "
         "residual = the rms misfit of that line in decades.", ""]
    med = {}
    for d in docs:
        Ns = sorted(int(n) for n in d["prices_s"])
        R = {int(n): v for n, v in d["prices_s"].items()}
        keys = sorted(set.intersection(*[set(R[n]) for n in Ns]))
        L += ["## %s (state: %s; source grid %d; resampled cells clipped %s)" % (d["case"], d["state"], d["N_source"],
                                                                                d["clipped_cells"]), "",
              "| component | " + " | ".join("N=%d ms | t/t_f" % n for n in Ns) + " | p | fit residual |",
              "|---|" + "---|---|" * len(Ns) + "---|---|"]
        for k in keys:
            pexp, prms = scaling_fit(Ns, [R[n][k] for n in Ns])
            L.append("| %s | " % _label(k).replace("|", "\\|") + " | ".join(
                "%.4g | %.3g" % (1e3 * R[n][k], R[n][k] / R[n]["f"]) for n in Ns) + " | %.2f | %.2g |" % (pexp, prms))
            C.append('%s,"%s","%s",' % (d["case"], _label(k), k) + ",".join(
                "%.6g,%.6g" % (1e3 * R[n][k], R[n][k] / R[n]["f"]) for n in Ns) + ",%.4f,%.4g" % (pexp, prms))
            for n in Ns:
                med.setdefault(k, {}).setdefault(n, []).append(R[n][k])
        L.append("")
    _atomic_text(os.path.join(T, "md", "SCALING_TABLE.md"), "\n".join(L) + "\n")
    _atomic_text(os.path.join(T, "csv", "SCALING_TABLE.csv"), "\n".join(C) + "\n")
    print("\n".join(L))
    try:
        _scaling_plot(a, med, [d["case"] for d in docs])
    except ImportError as ex:
        print("== no plot (%s): the table is complete" % ex)
    return 0


def _scaling_plot(a, med, cases):
    import statistics
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = sorted(med)
    groups = [("primitives", ["f", "jv", "hv", "L_apply", "L_form[3d]", "kappa", "speed", "admissible"]),
              ("shifted solves", [k for k in keys if k.startswith(("gmres_it", "solve"))]),
              ("vector operations and FFT", [k for k in keys if k in ("axpy", "scale", "norm", "dot", "vop", "rfft3")]),
              ("features and nets", [k for k in keys if k.startswith(("feat[", "nn["))])]
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (title, ks) in zip(axs.ravel(), groups):
        for k in ks:
            if k not in med:
                continue
            Ns = sorted(med[k])
            x = [n ** 3 for n in Ns]
            ym = [1e3 * statistics.median(med[k][n]) for n in Ns]
            lo = [1e3 * min(med[k][n]) for n in Ns]
            hi = [1e3 * max(med[k][n]) for n in Ns]
            line, = ax.loglog(x, ym, marker="o", label=_label(k))
            ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.15)
        if "f" in med:
            Ns = sorted(med["f"])
            x = [n ** 3 for n in Ns]
            f0 = 1e3 * statistics.median(med["f"][Ns[0]])
            ax.loglog(x, [f0 * xi / x[0] for xi in x], "k:", lw=1, label=r"$\propto N^3$")
        ax.set_xlabel(r"number of cells $N^3$")
        ax.set_ylabel(r"time per call (ms)")
        ax.set_title(title)
        ax.legend(fontsize=7)
    fig.suptitle(r"Step 1: cost of each component versus grid size, $t_k(N^3)$")
    fig.tight_layout()
    d = os.path.join(outdirs(a)["plots"], "png")
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, "component_scaling.png"), dpi=130)
    cap = os.path.join(outdirs(a)["plots"], "md", "captions.md")
    _atomic_text(cap, 
        "## component_scaling.png\n\nPer-call time of every priced component against the number of cells N^3, each "
        "component measured by itself (one warm call, then the median of three rounds of eleven device-synchronised "
        "timings). Lines: the median over the cases (%s); bands: their range. The states are each case's mid-window "
        "reference, Fourier-resampled to the other grid sizes. The dotted line is proportional to N^3, anchored at one f "
        "at the smallest N. The cost of a run is the sum over components of its counted calls times these prices.\n"
        % ", ".join(cases))
    print("== plot %s" % os.path.join(d, "component_scaling.png"))


def _fields(case):
    from ml3d.fields3d import Fields
    return Fields.from_context(case.cx, case.prob.w)


def cmd_recost(a):
    import glob
    out, refused = [], 0
    tables = {}
    for p in sorted(glob.glob(os.path.join(a.runs, "*.json"))):
        if os.path.basename(p).startswith("RECOST"):
            continue
        d = json.load(open(p))
        dev = d.get("gpu")
        for r in d.get("rows", []):
            o = {k: r.get(k) for k in ("case", "scheme", "M", "dt", "Nt", "err_T", "wall_s", "compile_s", "status",
                                         "f_count", "stable", "rejected_regime", "nsteps", "nsubfb")}
            o["gpu"] = dev
            if not str(r.get("status", "")).startswith("ok") or not (r.get("ledger") or r.get("ledger_by_comp")):
                o["cost_status"] = "not priced: run status %s" % r.get("status")
                out.append(o)
                continue
            try:
                key = (r["case"], CO.grid_of(r["case"]), dev)
                if key not in tables:
                    tp = CO.find_table(a.prices or outdirs(a)["prices"], key[0], key[1], dev)
                    tables[key] = (tp, CO.load_prices(tp))
                tp, pr = tables[key]
                c = CO.cost_row(r, pr)
                o.update({k: c[k] for k in c if k.startswith(("C", "T_", "coverage", "f_start", "f_refresh"))})
                o["price_table"] = tp
                o["coverage_flag"] = coverage_flag(o.get("coverage"))
                o["cost_status"] = "ok"
            except CO.PriceCoverageError as ex:
                o["cost_status"] = "refused: %s" % ex
                refused += 1
            except Exception as ex:                      # noqa: BLE001
                o["cost_status"] = "error: %s: %s" % (type(ex).__name__, str(ex)[:300])
                refused += 1
            out.append(o)
    O = outdirs(a)["costs"]
    os.makedirs(os.path.join(O, "json"), exist_ok=True)
    S5.write_json_atomic(os.path.join(O, "json", "RECOST.json"), out)
    L = ["# S5 measured cost per (case, scheme, M)", "",
         "Cmeas = sum of ledger counts x measured prices of (case, N, GPU model) / price of one f. Coverage = priced model "
         "time / measured wall (median of 3 after one warm-up). f = the exact f count.", "",
         "Shifted solves: counted GMRES iterations x the per-iteration price + a per-solve overhead + the set-ups of new "
         "shifts. T_model = sum of counts x prices (s): the cost, independent of node load; the wall is shown, never used "
         "as the cost.", "",
         "The start (the 1-D ramp of one-step sub-steps) is INCLUDED in f, Cmeas and T_model, and shown apart in the "
         "start columns (as the 1-D cost_start). C_adj = Cmeas - C_start - C_refresh (Sanaa 22 Oct, the 1-D adjusted cost): "
         "C_refresh = the redundant work of the main steps' slow-pass L refreshes (ledger component 'refresh'); RK3 / "
         "ARK3 have neither, so their C_adj = Cmeas.", "",
         "| case | scheme | M | dt | Nt | error at T | f | Cmeas | T_model s | f start | C start | T_start s | C refresh | "
         "C_adj | T_adj s | C einv | C pass | C newton | C est | wall s | coverage | coverage in 0.8-1.25 | rejected regime "
         "| cost status |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in out:
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                 % (o.get("case"), o.get("scheme"), CO.fmt(o.get("M"), "%g"), CO.fmt(o.get("dt")),
                    CO.fmt(o.get("Nt"), "%d"), CO.fmt(o.get("err_T")), CO.fmt(o.get("f_count"), "%d"),
                    CO.fmt(o.get("Cmeas"), "%.1f"), CO.fmt(o.get("T_model"), "%.3g"), CO.fmt(o.get("f_start"), "%d"),
                    CO.fmt(o.get("C_start"), "%.1f"), CO.fmt(o.get("T_start"), "%.3g"),
                    CO.fmt(o.get("C_refresh"), "%.1f"), CO.fmt(o.get("C_adj"), "%.1f"), CO.fmt(o.get("T_adj"), "%.3g"),
                    CO.fmt(o.get("C_einv"), "%.1f"), CO.fmt(o.get("C_pass"), "%.1f"), CO.fmt(o.get("C_newton"), "%.1f"),
                    CO.fmt(o.get("C_est"), "%.1f"), CO.fmt(o.get("wall_s"), "%.2f"), CO.fmt(o.get("coverage"), "%.2f"),
                    o.get("coverage_flag", "-"), ("YES" if o.get("rejected_regime") else "no"), o.get("cost_status")))
    nflag = sum(1 for o in out if o.get("coverage_flag") == "FLAG")
    L += ["", "Rows with coverage outside 0.8-1.25: %d of %d priced." % (
        nflag, sum(1 for o in out if o.get("cost_status") == "ok"))]
    _atomic_text(os.path.join(O, "md", "RECOST_TABLE.md"), "\n".join(L) + "\n")
    print("\n".join(L))
    return 1 if (a.strict and refused) else 0


def _diff(a, b):
    return {k: a.get(k, 0) - b.get(k, 0) for k in set(a) | set(b) if a.get(k, 0) - b.get(k, 0)}


def cmd_profile(a):
    import jax
    case = S5.Case(a.case)
    M = float(a.M) if "." in a.M else int(a.M)
    stem = "PROFILE__%s__%s__x%s" % (a.case, a.scheme, ("%g" % M).replace(".", "p"))
    P = os.path.join(outdirs(a)["profiles"], a.case)
    p_out = os.path.join(P, "json", stem + ".json")
    if os.path.exists(p_out):                                # finished marker: a rerun skips this profile
        print("== SKIP (finished): %s" % p_out)
        return 0
    nint, dt, _ = S5.rung(case, M, 3 if a.scheme == "rhem3" else 1)
    if a.scheme == "rhem3":
        S5.run_rhem3(case, M)                            # cold: compiles every primitive and kernel (not profiled)
        from integrators.scheme import rhem3 as R3, march3 as M3
        o3, start3 = S5.scheme_rules(case)                 # the S5 arms' rules (default: the 1-D data-lane rules)
        sch = R3.RHEM3(case.prob, timing=True, **o3)
        timer, led = sch.timer, sch.led
    else:
        S5.run_ark3(case, M)
        from integrators.baseline import ark3 as A3
        timer = LG.SyncTimer(True)
        sch = A3.ARK3(case.prob, timer=timer)
        led = sch.led
    steps = []
    last = {"t": dict(timer.t), "n": dict(timer.n), "led": led.totals_by_key(), "w": time.perf_counter()}

    def snap(kind, t):
        w = time.perf_counter()
        tt, nn, ll = dict(timer.t), dict(timer.n), led.totals_by_key()
        steps.append({"kind": kind, "t": t, "t_step_s": w - last["w"], "timed_s": _diff(tt, last["t"]),
                      "timed_n": _diff(nn, last["n"]), "counts": _diff(ll, last["led"])})
        last.update(t=tt, n=nn, led=ll, w=time.perf_counter())

    if a.scheme == "rhem3":
        def on_start(S, recs):
            case.prob.take()
            LG.block(S["u"])
            snap("start", S["t"])

        def on_step(S, rec, u_prev):
            case.prob.take()
            LG.block(S["u"])
            snap(rec.get("kind"), S["t"])
        res = M3.march(sch, case.u0, case.t0, dt, case.t0 + nint * dt, start=start3, on_start=on_start,
                       on_step=on_step, on_fail=lambda ex, info: case.prob.take())
        status = res["status"]
    else:
        def on_step(k, t, u):
            case.prob.take()
            LG.block(u)
            snap("ark3", t)
        res = A3.march(sch, case.u0, case.t0, dt, nint, on_step=on_step)
        status = res["status"]
    tot_t, tot_n = dict(timer.t), dict(timer.n)
    tau = {k: tot_t[k] / tot_n[k] for k in tot_t if tot_n.get(k)}
    tau_f = tau.get("f")
    for s in steps:
        tk = sum(s["timed_s"].values())
        s["t_other_s"] = s["t_step_s"] - tk
        if tau_f:
            s["Cmeas_step"] = sum(n * tau[k] for k, n in s["counts"].items() if k in tau) / tau_f
            s["Cwall_step"] = s["t_step_s"] / tau_f
            s["timed_share"] = tk / s["t_step_s"] if s["t_step_s"] > 0 else None
    out = {"case": a.case, "scheme": a.scheme, "M": M, "dt": dt, "status": status, "gpu": str(jax.devices()[0].device_kind),
           "tau_per_call_s": tau, "tau_f_s": tau_f, "steps": steps, "info": case.info,
           "note": "per-call prices measured IN this run (synced timers); t_other = host control flow, vector algebra, "
                   "Arnoldi bookkeeping (the untimed rest)"}
    p = p_out
    md = ["# Step profile: %s, %s, M = %g (dt = %.6g), %s" % (a.case, a.scheme, M, dt, out["gpu"]), "",
          "Per step: the measured step time, the share timed by the per-component timers, Cmeas_step = sum of counts x "
          "the per-call prices measured in this run / one f, Cwall_step = step time / one f.", "",
          "| step | kind | t | step s | timed share | Cmeas_step | Cwall_step |", "|---|---|---|---|---|---|---|"]
    for i, s_ in enumerate(steps):
        md.append("| %d | %s | %.6g | %.4f | %s | %s | %s |" % (
            i, s_["kind"], s_["t"], s_["t_step_s"], CO.fmt(s_.get("timed_share"), "%.2f"),
            CO.fmt(s_.get("Cmeas_step"), "%.1f"), CO.fmt(s_.get("Cwall_step"), "%.1f")))
    _atomic_text(os.path.join(P, "md", stem + ".md"), "\n".join(md) + "\n")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    S5.write_json_atomic(p, out)                              # the json last: it is the finished marker
    body = [s for s in steps if s["kind"] not in ("start",)]
    for s in steps:
        print("== %-10s t %.5g  t_step %.3f s  timed %.0f%%  Cmeas_step %s  Cwall_step %s" % (
            s["kind"], s["t"], s["t_step_s"], 100 * (s.get("timed_share") or 0), CO.fmt(s.get("Cmeas_step"), "%.1f"),
            CO.fmt(s.get("Cwall_step"), "%.1f")))
    if body and tau_f:
        print("== mean regular step: Cmeas %.1f  Cwall %.1f  (tau_f %.3g ms)" % (
            sum(s["Cmeas_step"] for s in body) / len(body), sum(s["Cwall_step"] for s in body) / len(body), 1e3 * tau_f))
    print("== profile written:", p)
    return 0 if str(status).startswith("ok") else 1


class CountingFields:
    """the run's Fields with a call count on kappa / speed (every other attribute is the wrapped object's)"""

    def __init__(self, f):
        self._f = f
        self.n = {"kappa": 0, "speed": 0}

    def __getattr__(self, k):
        return getattr(self._f, k)

    def kappa(self, u):
        self.n["kappa"] += 1
        return self._f.kappa(u)

    def speed(self, u):
        self.n["speed"] += 1
        return self._f.speed(u)


def charged_keys(case, nsteps=3):
    """every ledger key the 3-D paths charge on this case (a few steps each)"""
    import jax
    from integrators.scheme import rhem3 as R3, march3 as M3
    from integrators.baseline import ark3 as A3
    from ml3d import models3d
    keys = {}
    M = case.spec["M"][-1] if case.spec["M"] else 1
    dt = M * case.h
    t_end = case.t0 + (3 + nsteps) * dt

    def run3(tag, start=None, **kw):
        sch = R3.RHEM3(case.prob, **kw)
        r = M3.march(sch, case.u0, case.t0, dt, t_end, start=start or case.spec["start"], on_step=lambda S, rec, u: case.prob.take(),
                     on_start=lambda S, recs: case.prob.take(), on_fail=lambda ex, info: case.prob.take())
        tot = sch.led.totals_by_key()
        keys[tag] = {"status": r["status"], "keys": sorted(tot),
                     "_totals": {"kappa": tot.get("kappa", 0), "speed": tot.get("speed", 0)}}

    run3("rhem3 defaults")
    # the S5 / data-lane default: the 1-D rules with the 1-D ramp start (the ramp runs the same one-step-member Picard
    # solve as the sub-step fallback, so its keys are those of the fallback), plain and in the tight data mode
    run3("rhem3 1-D rules, ramp1d start", start="ramp1d", **R3.RULES_1D)
    run3("rhem3 1-D rules, tight data mode", start="ramp1d", record_passes=[], pass_tight=1e-12, **R3.RULES_1D)
    run3("rhem3 measured fallback, L at every iterate", fallback="measured", L_at="iterate", pred="quintic")
    fields = _fields(case)
    nets = dict(pass_net=models3d.build("N2", "dil2t", variant="full", name="N2_dil2t_full"),
                est_net=models3d.build("N3", name="N3_mlp"), pred_net=models3d.build("P1", "small", variant="full",
                                                                                   name="P1_small_full"))
    nets["est_net"].meta.setdefault("mu", [0.0] * 9)      # untrained: identity standardisation (keys only, no numbers)
    nets["est_net"].meta.setdefault("sd", [1.0] * 9)
    cf = CountingFields(fields)
    run3("rhem3 with pass / estimator / predictor nets", fields=cf, est="ml", pred="ml3", **nets)
    led = keys["rhem3 with pass / estimator / predictor nets"]
    led["field_calls"] = dict(cf.n)                       # every kappa / speed evaluation of the run ...
    led["field_charges"] = dict(led.pop("_totals"))       # ... must be one charged 'kappa' / 'speed' (none inside feat)
    sch = A3.ARK3(case.prob)
    r = A3.march(sch, case.u0, case.t0, dt, nsteps, on_step=lambda k, t, u: case.prob.take())
    keys["ark3"] = {"status": r["status"], "keys": sorted(sch.led.totals_by_key())}
    rk = S5.run_rk3(case, 1)
    keys["rk3"] = {"status": rk[3]["status"], "keys": sorted(rk[3]["ledger"])}
    return keys, nets


def priced_keys(case, nets):
    """(priced key set, field evaluations made INSIDE the feat[...] price callables): a feat[...] price must contain no
    kappa / speed evaluation, which have their own keys (no double pricing)"""
    from integrators.tools import prices3d as PR
    from ml3d import nnprice
    cf = CountingFields(_fields(case))
    extra = nnprice.price_callables(case.prob, case.u0, nets=list(nets.values()), h=case.h, fields=cf)
    k, solve_keys = PR.price_keys(case.prob, case.u0, case.h, fields=_fields(case), extra=extra)
    k = set(k) | set(solve_keys)
    inside = {}
    for key, fn in extra.items():
        if key.startswith("feat["):
            n0 = dict(cf.n)
            LG.block(fn())
            inside[key] = {f: cf.n[f] - n0[f] for f in cf.n}
    return set(k), inside


def cmd_keys(a):
    case = S5.Case(a.case)
    ch, nets = charged_keys(case)
    pk, inside = priced_keys(case, nets)
    bad = {}
    for tag, d in ch.items():
        d.pop("_totals", None)
        miss = sorted(k for k in d["keys"] if k not in pk and k not in LG.INFO_KEYS)
        print("== %-45s %s: %d keys, unpriced %s" % (tag, d["status"], len(d["keys"]), miss or "none"))
        if miss:
            bad[tag] = miss
        if "field_calls" in d:                            # scheme side: no field evaluation outside its own key
            same = d["field_calls"] == d["field_charges"]
            print("== no double pricing (scheme): kappa / speed evaluations %s == charged %s: %s"
                  % (d["field_calls"], d["field_charges"], same))
            if not same:
                bad[tag + " double pricing"] = d["field_calls"]
    # the solves are priced per iteration: every solving path charges GMRES iterations (priced) beside its overheads,
    # the V-cycle count stays informational, and no iteration rescaling exists in the cost code
    sv = [t for t, d in ch.items() if any(k.startswith("solve_") for k in d["keys"])]
    per_it = all(any(k.startswith("gmres_it_") for k in ch[t]["keys"]) for t in sv)
    inner_priced = all(k in pk for k in ("gmres_it_r", "gmres_it_c", "solve_setup_r", "solve_setup_c"))
    vinfo = all(k in LG.INFO_KEYS and k not in pk for k in ("vcycle_r", "vcycle_c"))
    noscale = not hasattr(CO, "iteration_scaled")
    print("== solves priced per iteration: GMRES iterations charged on every solving path %s, iteration / set-up keys "
          "priced %s, V-cycles informational only %s, no iteration rescaling %s" % (per_it, inner_priced, vinfo, noscale))
    if not (per_it and inner_priced and vinfo and noscale):
        bad["solve pricing"] = dict(per_it=per_it, inner_priced=inner_priced, vinfo=vinfo, noscale=noscale)
    dbl = {k: v for k, v in inside.items() if any(v.values())}
    print("== no double pricing (prices): kappa / speed evaluations inside the feat[...] price callables %s: %s"
          % (inside, "none" if not dbl else dbl))
    if dbl:
        bad["feat prices"] = dbl
    print("== priced keys:", sorted(pk))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prices")
    p.add_argument("--case", required=True, choices=sorted(S5.CASES))
    p.add_argument("--state", default="mid")
    p.add_argument("--untrained-nets", action="store_true", help="add untrained default nets (studies only)")
    p.add_argument("--force", action="store_true", help="re-measure even when a table of this case exists")
    r = sp.add_parser("recost")
    r.add_argument("--runs", required=True)
    r.add_argument("--prices", default="", help="price root (default: <root>/prices/<campaign>)")
    r.add_argument("--strict", action="store_true")
    q = sp.add_parser("profile")
    q.add_argument("--case", required=True, choices=sorted(S5.CASES))
    q.add_argument("--scheme", default="rhem3", choices=("rhem3", "ark3"))
    q.add_argument("--M", required=True)
    n = sp.add_parser("netprices")
    n.add_argument("--case", required=True, help="a case, or a comma-separated list (one process per case)")
    n.add_argument("--models", default="", help="comma-separated trained model folders (manifest + weights)")
    n.add_argument("--models-root", default=os.environ.get("ML3D_MODELS", ""), help="folder holding the model folders")
    n.add_argument("--names", default="n2_dil4_full,n2_dil4_sep,n2_dil4_full_loop,n3_v1,est2_v1,p1_small",
                   help="model folder names under --models-root (a not-yet-trained one is skipped)")
    n.add_argument("--state", default="mid")
    n.add_argument("--replace", action="store_true")
    g = sp.add_parser("scaling")
    g.add_argument("--case", required=True, choices=sorted(S5.CASES))
    g.add_argument("--N", default="32,64,128")
    gr = sp.add_parser("scaling-report")
    k = sp.add_parser("keys")
    k.add_argument("--case", required=True, choices=sorted(S5.CASES))
    for x in (p, r, q, n, g, gr, k):
        x.add_argument("--root", "--out", dest="root", default=S5DIR,
                       help="experiments/S5_3d (outputs by the rule <what>/<campaign>/<sub>)")
        x.add_argument("--campaign", default=CAMPAIGN)
    a = ap.parse_args()
    sys.exit({"prices": cmd_prices, "recost": cmd_recost, "profile": cmd_profile, "keys": cmd_keys,
              "netprices": cmd_netprices, "scaling": cmd_scaling, "scaling-report": cmd_scaling_report}[a.cmd](a))


if __name__ == "__main__":
    main()
