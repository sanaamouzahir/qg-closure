"""j4_cf2.py -- task CF2 of TO_LANE_028 section 3: the best cheap stencil.  Do the closed-form gains of J4a add up on
the A-L1 feature set?  CPU only, numpy only.  New file; no existing file is edited.  The recipe, the records, the sets
V and H, the scoring and the verdict rule are J4a's closed forms, imported as they are from j4_cf / j4_common / j4_data:
  fit (normal equations)   j4_cf.fit_all (its pool, fit_chunk, solve, sigma), saved by j4_cf.save_fits
  L_log by reweighting     j4_cf.irls (as L-L3), on per-record Grams of the SAME 20,000 seeded points as fit_chunk
  score                    j4_cf.score_all / score_chunk (full-field Gram, quadratic form, both high-wavenumber cuts)
  per-record csv, A10 rows j4_cf.rec_rows, j4_common.cell_rows (k-bins, both bands, both iterations, V and H per case
                           and pooled, rho median and bootstrap interval, verdict on H pooled first gate-open)

Feature set fixed: A-L1 = d_k, d_(k-1) at offsets 0, +-1 (70 features per field).  Tasks (TO_LANE_028 section 3):
  C-1    S-norm scaling (as S-L3: a_in = s_out = 'S')
  C-2    L_log by reweighting (as L-L3: j4_cf.irls 'log', started from the A-L1 refit C-0)
  C-3    S-norm scaling and L_log (irls started from C-1)
  C-4    three stencils by acoustic-CFL tercile, the edges of I-G4 (j4_cf.tasks' own I-G4 bin function)
  C-5    C-4 with S-norm scaling and L_log (irls per tercile, started from C-5ls = the S-norm tercile fits)
  C-6k2  fitted on k = 2 records only;  C-6k3  fitted on k >= 3 records only.  Both scored on every record: the k-bin
         rows give each on its own k-bin and on the other
  C-7a   d_(k-2) added (as I-L5: later records that have a k - 1 partner), plain
  C-7b   the same with S-norm scaling and L_log (irls started from C-7bls = its S-norm normal-equation fit)
  C-0    A-L1 refitted here (W against J4a's A-L1 file: reported; the start of C-2)
  helpers C-5ls, C-7bls (the starts of C-5 and C-7b) are scored and reported too.
References, re-scored here from J4a's own W files (read in place): LIN5 and A-L1.  rho per record against LIN5,
against A-L1 and against the trained B seed 0 (J4a's score/rec/B_s0.csv).
CHECKS (gating, exit 5, no table): (1) every record in every fit is a fit-step record of a FIT case (no V, no H record);
(2) the re-scored LIN5 and A-L1 reproduce r of J4a's cf/rec/LIN5.csv and A-L1.csv on every V and H record to 1e-8;
(3) the kept per-record Grams (the L_log input) reproduce C-0's normal-equation W to 1e-6 (same points as fit_chunk).
Reported, not gating: max |W(C-0) - W(J4a A-L1)|, the I-G4 edges against J4a's fit_info.json.
Speed: channels 10-14 (u - u_s) are used by no task here, so the scoring Gram skips them (j4_cf._groups filtered in
this process and its forked workers; the blocks of the other channels are computed exactly as in j4_cf).
Writes only --out (default NIGHT/af/cf2): W/, fit_info.json, rec_extras.csv, rec/<task>.csv, score_parts/,
report/cf2_results.csv (A10 columns + extras), report/cf2_info.json, report/cf2_check.json, done/DONE.
    python j4_cf2.py --night NIGHT [--out NIGHT/af/cf2] [--j4a NIGHT/j4a] [--first RUN2] [--later NIGHT/j1/later]
                     [--data ARMA/data_r0] [--workers n] [--max-records n]"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_data as JD  # noqa: E402
import j4_cf as CF  # noqa: E402  (numpy only)

FIRST = "/orcd/scratch/orcd/010/sanaamz/test2_net_first_gate/run_2"
DATA = "/orcd/scratch/orcd/010/sanaamz/v2_trainer/armA/data_r0"
CASE8 = "TGVk0p8_64"
OFF7 = CF.offs_of((1,))
AL1 = CF.cols(range(10), OFF7)                                  # J4a's A-L1 columns (70)
AL1_KM2 = CF.cols(list(range(10)) + list(CF.DM2_CH), OFF7)      # + d_(k-2) at 0, +-1 (105)
DROP = set(CF.DU_CH)                                            # u - u_s: no task here uses it
REF_TOL = 1e-8
KEEP_TOL = 1e-6
REFS = ("LIN5", "A-L1", "B_s0")


def say(m):
    JC.say("j4_cf2", m)


def sources(first, later, j4a):
    """j4a.sources' rule: first, later, + j4a/first8, j4a/later8 when they hold TGVk0p8_64's prep csv"""
    src = [first + "=first", later + "=later"]
    for d, it in ((os.path.join(j4a, "first8"), "first"), (os.path.join(j4a, "later8"), "later")):
        if os.path.exists(os.path.join(d, "prep", "%s.csv" % CASE8)):
            src.append("%s=%s" % (d, it))
    return src


def cf2_tasks(recs, part):
    """the CF2 task dicts in j4_cf's format (+ 'start', 'irls'); the J4a reference tasks LIN5 and A-L1; I-G4's binf"""
    tb = {t["name"]: t for t in CF.tasks(recs, part)}
    g4 = tb["I-G4"]
    has = lambda r: r["rid"] in part and r["iteration"] == "later"                       # noqa: E731  (I-L5's rule)
    fit = CF._fit()
    T = []

    def add(name, c, **kw):
        t = dict(name=name, block="C", ref="A-L1", cols=c, a_in="max", s_out="max", wt="e", fit=fit, nb=1, binf=None,
                 report=None, alias_of=None, note="", feats=len(c), offs=OFF7)
        t.update(kw)
        T.append(t)
    add("C-0", AL1, note="A-L1 refitted here (the start of C-2)")
    add("C-1", AL1, a_in="S", s_out="S", note="S-norm scaling (as S-L3)")
    add("C-2", AL1, irls="log", start="C-0", note="L_log by reweighting (as L-L3), from C-0")
    add("C-3", AL1, a_in="S", s_out="S", irls="log", start="C-1", note="S-norm scaling and L_log, from C-1")
    add("C-4", AL1, nb=3, binf=g4["binf"], bins=g4["bins"], note="three stencils by acoustic-CFL tercile (I-G4's edges)")
    add("C-5ls", AL1, nb=3, binf=g4["binf"], bins=g4["bins"], a_in="S", s_out="S",
        note="C-4 with S-norm scaling, normal equations (the start of C-5)")
    add("C-5", AL1, nb=3, binf=g4["binf"], bins=g4["bins"], a_in="S", s_out="S", irls="log", start="C-5ls",
        note="C-4 with S-norm scaling and L_log, per tercile, from C-5ls")
    add("C-6k2", AL1, fit=lambda r: fit(r) and int(r["k"]) == 2, note="fitted on k = 2 records only")
    add("C-6k3", AL1, fit=lambda r: fit(r) and int(r["k"]) >= 3, note="fitted on k >= 3 records only")
    add("C-7a", AL1_KM2, fit=lambda r: fit(r) and has(r), only=has,
        note="d_(k-2) added (as I-L5: later records with a k - 1 partner), plain")
    add("C-7bls", AL1_KM2, fit=lambda r: fit(r) and has(r), only=has, a_in="S", s_out="S",
        note="C-7 with S-norm scaling, normal equations (the start of C-7b)")
    add("C-7b", AL1_KM2, fit=lambda r: fit(r) and has(r), only=has, a_in="S", s_out="S", irls="log", start="C-7bls",
        note="d_(k-2) added, S-norm scaling and L_log, from C-7bls")
    for t in T:
        assert not any(CF.COLS[i][0] in DROP for i in t["cols"]), t["name"]
    return T, [tb["LIN5"], tb["A-L1"]], g4


def check_fit_sets(recs, T):
    """CHECK 1: no V / H record (and no record outside the FIT cases) in any fit"""
    bad, n = [], {}
    for t in T:
        g = [r for r in recs if t["fit"](r)]
        n[t["name"]] = len(g)
        bad += [(t["name"], r["rid"], r["set"]) for r in g if r["set"] != "fit" or r["case"] not in JC.FIT5]
    return bad, n


# ------------------------------------------------------------------------------------------------ L_log state
def keep_chunk(chunk):
    """per fit record: the Gram of the L_log columns at fit_chunk's own 20,000 points (default_rng([SEED, seed index]),
    the same draw), X^T e, the sampled |e|^2 per field, w^2, the per-record scales (j4_cf.scales)"""
    out = []
    U = KEEP_COLS
    for r in chunk:
        F, e, x, rms, hasp = CF._fields(r)
        ef = e.reshape(5, -1)
        rng = np.random.default_rng([CF.SEED, CF.G["seeds"][r["rid"]]])
        P = rng.choice(ef.shape[1], size=min(CF.N_PTS, ef.shape[1]), replace=False)
        X = CF.feats(F, P)[:, U]
        eP = ef[:, P]
        out.append(dict(rid=r["rid"], S=X.T @ X, Xe=eP @ X, e2P=np.einsum("fi,fi->f", eP, eP), w2=r["w"] ** 2,
                        E2=float(np.sum(r["w"] ** 2 * np.einsum("fi,fi->f", ef, ef))), sc=CF.scales(r, rms),
                        qhat=r["qhat"]))
    return out


KEEP_COLS = np.array(sorted(set(AL1.tolist()) | set(AL1_KM2.tolist())), np.int64)


def keep_pass(a, recs, part, T):
    seeds = JD.seed_index(a.data)
    want = [r for r in recs if any(t["fit"](r) for t in T if t.get("irls") or t["name"] == "C-0")]
    want = CF._thin(want, a.max_records)
    say("L_log pass: %d records, %d columns kept per record" % (len(want), len(KEEP_COLS)))
    pool = CF._pool(a, a.src, part, seeds, [], None)
    t0, st = time.time(), {}
    try:
        for res in CF._imap(pool, keep_chunk, CF._chunks(want, 24)):
            for o in res:
                st[o["rid"]] = o
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    say("L_log pass done: %.0f s" % (time.time() - t0))
    return st


def irls_state(t, st, recs_fit):
    """j4_cf.irls' per-record input for task t: G = a S a, Xe = a Xe (a = the input factor per column), s = the output
    scale per field (the 'max' scaling gives exactly L-L3's state)"""
    pos = {c: i for i, c in enumerate(KEEP_COLS.tolist())}
    ix = np.array([pos[c] for c in t["cols"].tolist()], np.int64)
    out = []
    for r in recs_fit:
        o = st[r["rid"]]
        ac = CF.a_cols(t["cols"], o["sc"]["a"][t["a_in"]])
        out.append(dict(rid=r["rid"], G=ac[:, None] * o["S"][np.ix_(ix, ix)] * ac[None, :], Xe=o["Xe"][:, ix] * ac[None, :],
                        e2P=o["e2P"], w2=o["w2"], s=o["sc"]["s"][t["s_out"]], qhat=o["qhat"], E2=o["E2"]))
    return out


def ne_from_state(sx):
    """the normal equations of j4_cf.fit_chunk (weight 1/E2, E2 = |e|_S^2 on the full field) from an irls state:
    A (5, nf, nf), b (5, nf)"""
    A = sum((x["w2"] * x["s"] ** 2 / x["E2"])[:, None, None] * x["G"][None] for x in sx)
    b = sum((x["w2"] * x["s"] / x["E2"])[:, None] * x["Xe"] for x in sx)
    return A, b


# ------------------------------------------------------------------------------------------------ report
def taskp_price(j4a):
    p = os.path.join(j4a, "taskp", "taskp.csv")
    if not os.path.exists(p):
        return {}
    return {r["map"]: JC.fnum(r.get("price_per_fire")) for r in JC.read_csv(p)}


def note_of(t, info):
    bins = (info.get(t["name"]) or {}).get("bins") or []
    cm = [b.get("cond_max") for b in bins if b.get("cond_max") is not None]
    ir = (info.get(t["name"]) or {}).get("irls")
    parts = [t.get("note"), ("condition number %.3g" % max(cm)) if cm else "",
             "solved by SVD (condition number above 1e10)" if any(b.get("svd") for b in bins) else "",
             ("L per iteration %s" % [["%.5f" % x["L"] for x in lg] for lg in ir]) if ir else "",
             ("records per bin %s" % [b.get("n_records") for b in bins]) if len(bins) > 1 else ""]
    return "; ".join(x for x in parts if x)


def report_rows(T, refs, rec, ref_r, P, info):
    """A10 rows of every CF2 task (and of LIN5 / A-L1 against B_s0), once per reference (rho against it)"""
    out = []
    pr_al1 = P.get("A-L1", "")
    rnames = {t["name"] for t in refs}
    for t in list(T) + list(refs):
        nm = t["name"]
        rs = rec.get(nm)
        if nm in rnames:
            pr, pn = P.get("A-L1" if nm == "A-L1" else "A-L3", ""), "J4a's W file re-scored here"
            rlist = ("B_s0",)
        else:
            pr, pn = (pr_al1, "price of A-L1 (task P; same 70-feature map, the scalars per record are not timed)") if \
                t["cols"] is AL1 else ("", "not timed by task P (105 features)")
            rlist = REFS
        for ref in rlist:
            meta = dict(block="C", task=nm, kind="closed form", tier="", features_or_parameters=len(t["cols"]),
                        price_per_fire=pr, reference=ref, note="; ".join(x for x in (note_of(t, info), pn) if x))
            if rs is None:
                out.append(dict(meta, note=meta["note"] + "; not scored"))
                continue
            rr = ref_r.get(ref)
            if rr is None:
                meta["note"] += "; reference %s missing: no rho" % ref
            out += JC.cell_rows(meta, rs, rr)
    return out


# ------------------------------------------------------------------------------------------------ main
def run(a):
    os.makedirs(os.path.join(a.out, "report"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "rec"), exist_ok=True)
    cfj = os.path.join(a.j4a, "cf")
    chk = dict(rules=dict(fit_sets="every fit record is a fit step (n % 5 != 0) of a FIT case", ref_tol=REF_TOL,
                          keep_tol=KEEP_TOL), ok=False)

    def stop(why, rc=5):
        chk["why"] = why
        JC.wjson(os.path.join(a.out, "report", "cf2_check.json"), chk)
        JC.wjson(os.path.join(a.out, "done", "cf2_check_FAILED.json"), chk)
        say("CHECK FAILED: %s: STOP" % why)
        return rc
    for f in ("W/LIN5.npz", "W/A-L1.npz", "rec/LIN5.csv", "rec/A-L1.csv", "fit_info.json"):
        if not os.path.exists(os.path.join(cfj, f)):
            return stop("%s missing" % os.path.join(cfj, f), 2)
    src = JD.parse_sources(a.src)
    hv = JD.have(src)
    miss = [(c, it) for c in JC.FIT5 + JC.HSET for it in ("first", "later") if (c, it) not in hv]
    if miss:
        return stop("records missing: %s" % miss, 2)
    recs = JD.load(src)
    part = JD.partners(recs)
    T, refs, g4 = cf2_tasks(recs, part)
    tb = {t["name"]: t for t in T}
    # ---- CHECK 1
    bad, nfit = check_fit_sets(recs, T)
    chk["fit_records_per_task"] = nfit
    if bad:
        chk["held_out_in_fit"] = bad[:20]
        return stop("%d V / H records in a fit (e.g. %s)" % (len(bad), bad[:3]))
    chk["held_out_in_fit"] = []
    ig4 = ((JC.rjson(os.path.join(cfj, "fit_info.json"), {}) or {}).get("I-G4") or {}).get("bins_def") or ""
    m_new, m_old = re.search(r"\[(.*)\]", g4["bins"]), re.search(r"\[(.*)\]", ig4)
    e_new = json.loads("[%s]" % m_new.group(1)) if m_new else None
    e_old = json.loads("[%s]" % m_old.group(1)) if m_old else None
    chk["I-G4_edges"] = dict(here=e_new, j4a_fit_info=e_old, max_abs_dev=(max(abs(x - y) for x, y in zip(e_new, e_old))
                                                                            if e_new and e_old else None))
    say("records %d (V %d, H %d, fit %d); partners %d; I-G4 edges here %s, J4a %s" % (
        len(recs), sum(r["set"] == "V" for r in recs), sum(r["set"] == "H" for r in recs),
        sum(r["set"] == "fit" for r in recs), len(part), e_new, e_old))
    # ---- fits: normal equations (j4_cf.fit_all), then L_log (j4_cf.irls)
    plain = [t for t in T if not t.get("irls")]
    fits, extras, fitr = CF.fit_all(a, recs, part, plain, only=[t["name"] for t in plain])
    st = keep_pass(a, recs, part, T)
    # CHECK 3: the kept state reproduces C-0
    sx = irls_state(tb["C-0"], st, [r for r in recs if tb["C-0"]["fit"](r) and r["rid"] in st])
    A0, b0 = ne_from_state(sx)
    W0k = CF.solve(A0, b0)[0]
    W0, s0 = fits["C-0"]["W"][0]
    dk = float(np.max(np.abs(W0k - W0 * s0[:, None])) / np.max(np.abs(W0 * s0[:, None])))
    chk["keep_vs_fit_C-0_max_rel_dev"] = dk
    if not dk <= KEEP_TOL:
        return stop("the kept Grams give C-0's W to %.3e only (> %g)" % (dk, KEEP_TOL))
    for t in [t for t in T if t.get("irls")]:
        s0 = fits[t["start"]]
        Ws, logs, bins = [], [], []
        for b in range(t["nb"]):
            if s0["W"][b] is None:
                Ws.append(None)
                bins.append(dict(bin=b, n_records=0))
                continue
            Wst, sig = s0["W"][b]
            rf = [r for r in recs if t["fit"](r) and r["rid"] in st and (t["binf"] is None or t["binf"](r) == b)]
            W1, lg = CF.irls(irls_state(t, st, rf), Wst * sig[:, None], t["irls"])
            Ws.append((W1 / sig[:, None], sig))
            logs.append(lg)
            bins.append(dict(bin=b, n_records=len(rf), sigma=sig.tolist(), start=t["start"]))
            say("%s bin %d: L per iteration %s; halvings %s" % (t["name"], b, ["%.5f" % x["L"] for x in lg],
                                                                  [x["halvings"] for x in lg]))
        fits[t["name"]] = dict(W=Ws, info=dict(bins=bins, irls=logs, irls_r="r on the 20,000 sampled points per record"))
    CF.save_fits(a.out, T, fits, extras, recs, fitr)
    z = np.load(os.path.join(cfj, "W", "A-L1.npz"))
    Wc0 = fits["C-0"]["W"][0]
    chk["C-0_vs_j4a_A-L1_W_max_rel_dev"] = float(np.max(np.abs(Wc0[0] * Wc0[1][:, None] - z["W"][0] * z["sigma"][0][:, None]))
                                                 / np.max(np.abs(z["W"][0] * z["sigma"][0][:, None])))
    # ---- score (j4_cf.score_all) the CF2 tasks and J4a's own LIN5 / A-L1 files
    Wd = CF.load_fits(a.out, T)
    Wd.update(CF.load_fits(cfj, refs))
    orig = CF._groups
    CF._groups = lambda ncol: {g: v for g, v in orig(ncol).items() if g not in DROP}
    try:
        sr, res = CF.score_all(a, recs, part, T + refs, Wd, "cf2")
    finally:
        CF._groups = orig
    rec = {}
    for t in T + refs:
        rows = CF.rec_rows(sr, res, t["name"])
        if rows:
            JC.write_csv(os.path.join(a.out, "rec", "%s.csv" % t["name"]), rows, JC.REC_COLS)
            rec[t["name"]] = JC.read_recs(os.path.join(a.out, "rec", "%s.csv" % t["name"]))
    # CHECK 2: the re-scored references against J4a's per-record csv
    dev = {}
    for nm in ("LIN5", "A-L1"):
        old = {r["rid"]: r["r"] for r in JC.read_recs(os.path.join(cfj, "rec", "%s.csv" % nm))}
        d = [abs(r["r"] - old[r["rid"]]) for r in rec.get(nm, []) if r["rid"] in old]
        dev[nm] = dict(n=len(d), n_here=len(rec.get(nm, [])), n_j4a=len(old), max_abs_dev=max(d) if d else None)
    chk["refs_vs_j4a"] = dev
    for nm, v in dev.items():
        if not (v["n"] and v["n"] == v["n_here"] and (a.max_records or v["n"] == v["n_j4a"])
                and v["max_abs_dev"] <= REF_TOL):
            return stop("%s re-scored does not reproduce J4a's r: %s" % (nm, v))
    chk["ok"] = True
    JC.wjson(os.path.join(a.out, "report", "cf2_check.json"), chk)
    say("checks OK: fit sets clean, LIN5 / A-L1 re-scored to %s, kept Grams %.1e" % (
        {k: v["max_abs_dev"] for k, v in dev.items()}, dk))
    # ---- A10 rows
    bp = os.path.join(a.j4a, "score", "rec", "B_s0.csv")
    ref_r = {nm: {r["rid"]: r["r"] for r in rec[nm]} for nm in ("LIN5", "A-L1") if nm in rec}
    if os.path.exists(bp):
        ref_r["B_s0"] = {r["rid"]: r["r"] for r in JC.read_recs(bp)}
    info = JC.rjson(os.path.join(a.out, "fit_info.json"), {}) or {}
    rows = report_rows(T, refs, rec, ref_r, taskp_price(a.j4a), info)
    JC.write_csv(os.path.join(a.out, "report", "cf2_results.csv"), rows, JC.RESULT_COLS)
    JC.wjson(os.path.join(a.out, "report", "cf2_info.json"), dict(
        sources=a.src, data=a.data, j4a=a.j4a, b_s0=bp if os.path.exists(bp) else None, n_scored=len(sr),
        tasks=[dict(name=t["name"], features=len(t["cols"]), a_in=t["a_in"], s_out=t["s_out"], irls=t.get("irls"),
                    start=t.get("start"), bins=t.get("bins"), note=t["note"], n_fit_records=nfit[t["name"]],
                    n_scored=len(rec.get(t["name"], []))) for t in T],
        rows=len(rows), references=list(REFS), test_max_records=a.max_records,
        limits=["C-7a / C-7b are fitted and scored only on later records with a k - 1 partner (I-L5's population)",
                "C-6k2 / C-6k3 are scored on every record: their k = 2 and k = 3 / k >= 4 rows give own and other bin",
                "rho against B_s0 uses J4a's score/rec/B_s0.csv as it stood when this job read it"]))
    open(os.path.join(a.out, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    say("done: %d rows -> report/cf2_results.csv" % len(rows))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--night", required=True)
    p.add_argument("--out")
    p.add_argument("--j4a")
    p.add_argument("--first", default=FIRST)
    p.add_argument("--later")
    p.add_argument("--data", default=DATA)
    p.add_argument("--src", action="append", help="override the sources (RUN=first|later), tests only")
    p.add_argument("--workers", type=int, default=max(1, min(14, (os.cpu_count() or 2) - 2)))
    p.add_argument("--max-records", type=int, default=0)
    p.add_argument("--shm")
    a = p.parse_args(argv)
    a.out = a.out or os.path.join(a.night, "af", "cf2")
    a.j4a = a.j4a or os.path.join(a.night, "j4a")
    a.later = a.later or os.path.join(a.night, "j1", "later")
    a.src = a.src or sources(a.first, a.later, a.j4a)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "done", "DONE")):
        say("done already")
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
