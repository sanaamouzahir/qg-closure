"""n2sf_triplecheck.py <dry work dir> -- Sanaa's triple check of the NN2 smooth-flux retrain's CPU dry run (stdlib + numpy;
ml3d.g7.data of the stamped tree is numpy only).  Reads the REAL outputs the dry run wrote and prints one table:
    quantity | file / key | value seen | present and non-trivial (yes / no)
Sections: pass records used as training data (attempt and piece records counted separately, read back by
data.iter_passes), the rule on records and rows, the train records, the arm rows, the ledgers, both error norms, the
comparator rows.  RECORD ONLY: every verdict is printed; the exit code is nonzero only if this script itself crashes.
A 'no' on the TGV16 toy can be legitimate (a toy run without a fallback has no pieces): the value column says what was seen."""
import glob
import json
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
sys.path.insert(0, SI)
sys.path.insert(1, CODE)
import n2sf_names as NM  # noqa: E402

CAMP = "halves_fullT_vs_ark3_3d"
SPEC_FLOOR = 1e-10            # G10_STOP_FIX v2.1: floor F(q) |D_k| <= 1e-10 (1 + |u^P|)
E_REF_SOURCES = {"full_step", "piece", "none"}   # what rhem3 writes for a piece under stop_unified 'on'
SPLITS = ("train", "val", "train_loop", "val_loop")
ROWS = []


def row(qty, where, value, ok):
    ROWS.append((str(qty), str(where), str(value)[:150], "yes" if ok else "no"))


def guarded(qty, where, fn):
    """one check: fn() -> (value, ok); an exception inside a check is a 'no', never a crash of the script"""
    try:
        v, ok = fn()
    except Exception as ex:                              # noqa: BLE001  record only
        v, ok = "check raised %s: %s" % (type(ex).__name__, str(ex)[:110]), False
    row(qty, where, v, ok)


def load(p):
    with open(p) as fh:
        return json.load(fh)


def fin_pos(x):
    return x is not None and math.isfinite(float(x)) and float(x) > 0


def field_ok(a):
    a = np.asarray(a)
    return a.size > 0 and bool(np.all(np.isfinite(a))) and bool(np.any(a != 0))


# ------------------------------------------------------------------------------------------------ records
def records(root):
    from ml3d.g7 import data as D
    D.set_variant("picard")
    for sp in SPLITS:
        where = "%s/%s" % (D.record_set(sp), sp)
        recs = None

        def read():
            nonlocal recs
            recs = list(D.iter_passes(sp, root, None, D.PER_RUN, NM.KMAX, D.SEED))
            return "%d records read back" % len(recs), len(recs) > 0
        guarded("records via data.iter_passes [%s]" % sp, where, read)
        if not recs:
            continue
        for kind, words in (("three", "attempt"), ("one", "piece")):
            R = [r for r in recs if r.get("kind") == kind]
            row("%s records [%s]" % (words, sp), where + " kind=" + kind, len(R), len(R) > 0)
            if not R:
                continue
            ks = [int(r["k"]) for r in R]
            row("  k range, within kmax %d [%s %s]" % (NM.KMAX, words, sp), "_scalars k", (min(ks), max(ks)), max(ks) <= NM.KMAX)
            T = [r for r in R if "ustar" in r]
            row("  with target u* [%s %s]" % (words, sp), "r_<j>.npz ustar", "%d of %d" % (len(T), len(R)), len(T) > 0)
            for key in ("u", "dup", "kappa", "un"):
                row("  %s finite, nonzero [%s %s]" % (key, words, sp), "r_<j>.npz " + key,
                    "%d of %d ok" % (sum(field_ok(r[key]) for r in R if key in r), len(R)),
                    all(key in r and field_ok(r[key]) for r in R))
            row("  u* finite, nonzero [%s %s]" % (words, sp), "r_<j>.npz ustar",
                "%d of %d ok" % (sum(field_ok(r["ustar"]) for r in T), len(T)), bool(T) and all(field_ok(r["ustar"]) for r in T))
            q = [r.get("q_in") for r in R]
            row("  q_in finite [%s %s]" % (words, sp), "_scalars q_in",
                "%d of %d; range %s" % (sum(x is not None and math.isfinite(float(x)) for x in q), len(q), (
                    min(float(x) for x in q if x is not None), max(float(x) for x in q if x is not None))
                    if any(x is not None for x in q) else None),
                all(x is not None and math.isfinite(float(x)) for x in q))
            h = sorted(set(float(r["h"]) for r in R))
            row("  h > 0 [%s %s]" % (words, sp), "_scalars h", "values %s" % h[:4], all(x > 0 for x in h))
            row("  window third [%s %s]" % (words, sp), "_scalars window_third",
                sorted(set(r.get("window_third") for r in R)), all(r.get("window_third") is not None for r in R))
    metas = sorted(glob.glob(os.path.join(root, "*", "*", "*", "*", "meta.json")))
    row("run meta files", root + "/*/<split>/<case>/<rung>/meta.json", len(metas), len(metas) > 0)
    for p in metas:
        lab = "/".join(p.replace("\\", "/").split("/")[-4:-1])

        def m_():
            m = load(p)
            so = (m.get("info") or {}).get("scheme_options") or {}
            return ("rules %r; preset %r; newton_tol %r; piece_floor %r; cap %r; eref %r" % (
                m.get("rules"), so.get("preset"), so.get("newton_tol"), so.get("piece_floor"), so.get("piece_stop_cap"),
                so.get("piece_eref")), so.get("preset") == NM.PRESET)
        guarded("rule on the records", lab + " meta rules, info.scheme_options", m_)

        def t_():
            nk = load(p).get("nk") or {}
            return "nk tol %r, jf %r" % (nk.get("tol"), nk.get("jf")), nk.get("tol") == NM.TARGET_NK_TOL and nk.get("jf") == NM.TARGET_JF
        guarded("target rule (exact J.f, tol 1e-11)", lab + " meta nk", t_)


# ------------------------------------------------------------------------------------------------ gen markers
def gen(out):
    for ph in ("out", "in"):
        j = os.path.join(out, "gen", ph, "json", CAMP, "n2sf_gen")
        for p in sorted(glob.glob(os.path.join(j, "*_N*.json"))):
            def m_(p=p):
                m = load(p)
                rb = m.get("rebuild_selfcheck") or {}
                return "drawn %s, three %s, pieces %s; loader replay %s; options vs old row %s" % (
                    m.get("drawn"), m.get("picks_three"), m.get("picks_piece"), {k: v.get("ok") for k, v in rb.items()},
                    (m.get("scheme_options_vs_run_ltj2") or {}).get("note")), bool(m.get("drawn"))
            guarded("data generation run [%s]" % ph, "n2sf_gen/" + os.path.basename(p), m_)
        for p in sorted(glob.glob(os.path.join(j, "*__summary.json"))):
            def s_(p=p):
                m = load(p)
                ins = m.get("install_check") or []
                return "rc %s; rungs %s; install %s" % (m.get("rc"), m.get("rungs_with_marker"), [
                    (x.get("label"), x.get("rel_change_of_f")) for x in ins]), bool(ins)
            guarded("smooth install check [%s]" % ph, "n2sf_gen/" + os.path.basename(p) + " install_check", s_)


# ------------------------------------------------------------------------------------------------ train
def train(out, models):
    import hashlib
    for w, name in (("out", "n2sf_out_picard"), ("in", "n2sf_in_picard_loop1")):
        tj_p = os.path.join(out, "json", CAMP, "n2sf_train", "%s.json" % w)
        d = os.path.join(models, name)

        def a_():
            t = load(tj_p)
            return "rc %s, check %s (%s), usable %s, runs left out %d" % (
                t.get("rc"), t.get("check_label"), str(t.get("check_why"))[:50], t.get("usable"),
                len(t.get("runs_skipped_replay") or [])), t.get("usable") is True
        guarded("training task record [%s]" % w, "n2sf_train/%s.json" % w, a_)

        def b_():
            m = load(os.path.join(d, "manifest.json"))
            h = m.get("history") or []
            return "%d history entries; first %s" % (len(h), str(h[0])[:80] if h else None), len(h) > 0
        guarded("training curve [%s]" % w, name + "/manifest.json history", b_)

        def c_():
            m = load(os.path.join(d, "manifest.json"))
            return "best val %s, zero-net val %s, best epoch %s" % (m.get("best_val"), m.get("zero_net_val"),
                                                                   m.get("best_epoch")), fin_pos(m.get("best_val"))
        guarded("validation loss finite [%s]" % w, name + "/manifest.json best_val", c_)

        def e_():
            m = load(os.path.join(d, "manifest.json"))
            with open(os.path.join(d, "weights.pkl"), "rb") as fh:
                got = hashlib.sha256(fh.read()).hexdigest()
            return "%s (manifest match %s)" % (got[:16], got == m.get("weights_sha256")), got == m.get("weights_sha256")
        guarded("weights sha [%s]" % w, name + "/weights.pkl", e_)

        def f_():
            dd = load(os.path.join(d, "manifest.json")).get("data") or {}
            return "train %s, val %s" % (dd.get("n_train"), dd.get("n_val")), bool(dd.get("n_train") and dd.get("n_val"))
        guarded("record counts [%s]" % w, name + "/manifest.json data", f_)

        def g_():
            vt = (load(tj_p).get("valtable") or {}).get("groups") or {}
            return "%d groups" % len(vt), len(vt) > 0
        guarded("validation table [%s]" % w, "n2sf_train/%s.json valtable" % w, g_)


# ------------------------------------------------------------------------------------------------ arm rows
def arms(out):
    runs = os.path.join(out, "json", CAMP, "runs")
    found = {NM.ARM_PLAIN: [], NM.ARM_NET: []}
    for p in sorted(glob.glob(os.path.join(runs, "*", "*_N*.json"))):
        if p.endswith((".error.json", ".attempts.json")):
            continue
        d = os.path.basename(os.path.dirname(p))
        for k in found:
            if d.startswith(k):
                found[k].append(p)
    gen_runs = os.path.join(out, "gen", "out", "json", CAMP, "runs")
    for p in found[NM.ARM_PLAIN]:
        def s_(p=p):
            g_ = os.path.join(gen_runs, os.path.basename(os.path.dirname(p)), os.path.basename(p))
            with open(p, "rb") as a_, open(g_, "rb") as b_:
                same = a_.read() == b_.read()
            return "eval copy == gen/out row: %s" % same, same
        guarded("plain row comes from gen/out, same bytes", "/".join(p.replace("\\", "/").split("/")[-2:]), s_)
    for arm, ps in found.items():
        row("arm rows [%s]" % arm, runs + "/%s*" % arm, len(ps), len(ps) > 0)
        for p in ps:
            one_arm(arm, p)


def one_arm(arm, p):
    tag = "/".join(p.replace("\\", "/").split("/")[-2:])
    net = arm == NM.ARM_NET
    try:
        r = load(p)
    except Exception as ex:                              # noqa: BLE001
        row("arm row", tag, "unreadable: %s" % ex, False)
        return
    st = r.get("steps_detail") or []
    atts = [a for s in st for a in s.get("attempts") or []]
    pcs = [c for s in st for c in s.get("pieces") or []]
    row("status / completed", tag, "%s / %s" % (r.get("status"), r.get("completed")),
        str(r.get("status", "")).startswith("ok") and r.get("completed") is True)
    row("steps_detail", tag + " steps_detail", "%d steps, %d attempts, %d attempt passes, %d pieces, %d piece passes" % (
        len(st), len(atts), sum(len(a.get("passes") or []) for a in atts), len(pcs), sum(int(c.get("npass") or 0) for c in pcs)),
        len(st) > 0 and (len(atts) + len(pcs)) > 0)
    row("skip_counts", tag + " skip_counts (row or last step)", r.get("skip_counts") or (st[-1].get("skip_counts") if st else None),
        bool(r.get("skip_counts") or (st and st[-1].get("skip_counts"))))
    row("halve_counts", tag + " halve_counts", r.get("halve_counts"), r.get("halve_counts") is not None)
    rp = r.get("rule_preset") or {}
    sw, fk = rp.get("switches_effective") or {}, r.get("floor_knobs") or {}
    row("rule preset", tag + " rule_preset.name", "%s; override %s" % (rp.get("name"), rp.get("override")),
        rp.get("name") == NM.PRESET)
    fl = (sw.get("newton_tol", fk.get("newton_tol")), sw.get("piece_floor", fk.get("piece_floor")))
    row("floor 1e-10 (1 + |u^P|) (spec v2.1)", tag + " switches_effective / floor_knobs newton_tol, piece_floor", fl,
        all(x is not None and float(x) == SPEC_FLOOR for x in fl))
    cap = sw.get("piece_stop_cap", fk.get("piece_stop_cap"))
    row("piece cap removed (spec v2.1)", tag + " piece_stop_cap", cap, cap is None and ("piece_stop_cap" in sw or "piece_stop_cap" in fk))
    src = sorted(set(str(c.get("e_ref_src")) for c in pcs))
    row("e_ref source of the pieces (spec v2.3 rhem3: full_step | piece | none)", tag + " steps_detail[].pieces[].e_ref_src",
        src or "no pieces in this run", bool(src) and set(src) <= E_REF_SOURCES)
    nk = sum(1 for c in pcs if "four_levels" in c and "est_prev" in c and "est_prev_h" in c and "e_ref_src" in c)
    row("per-piece estimate keys recorded (spec v2.3)", tag + " pieces[].four_levels / est_prev / est_prev_h", "%d of %d pieces" % (nk, len(pcs)),
        bool(pcs) and nk == len(pcs))
    row("one stop rule on", tag + " floor_knobs.stop_unified, switches_effective.stop_unified",
        (fk.get("stop_unified"), sw.get("stop_unified")), fk.get("stop_unified") == "on" and sw.get("stop_unified") == "on")
    nf = (r.get("counters") or {}).get("n_firstest")
    row("no first-step estimate (est_first)", tag + " counters.n_firstest", nf, nf is not None and int(nf) == 0)
    led, bc = r.get("ledger") or {}, r.get("ledger_by_comp") or {}
    row("ledger", tag + " ledger", "%d keys; f %s" % (len(led), led.get("f")), bool(led) and fin_pos(led.get("f")))
    row("ledger_by_comp", tag + " ledger_by_comp", sorted(bc)[:8], bool(bc))
    al = [x for s in st for x in s.get("attempt_ledgers") or []]
    row("per-attempt ledgers", tag + " steps_detail[].attempt_ledgers", "%d of %d non-empty" % (
        sum(1 for x in al if x.get("ledger")), len(al)), bool(al) and any(x.get("ledger") for x in al))
    row("per-piece ledgers", tag + " steps_detail[].pieces[].ledger", "%d of %d non-empty" % (
        sum(1 for c in pcs if c.get("ledger")), len(pcs)), bool(pcs) and all(c.get("ledger") for c in pcs))
    nn = (r.get("counters") or {}).get("n_NN")
    row("n_NN (net > 0, plain = 0)", tag + " counters.n_NN", nn, nn is not None and (int(nn) > 0 if net else int(nn) == 0))
    for k in ("err_T_rel_l2", "err_T_scheme_norm"):
        row(k, tag + " " + k, r.get(k), fin_pos(r.get(k)))


# ------------------------------------------------------------------------------------------------ comparators
def comparators(out):
    j = os.path.join(out, "json", CAMP)
    ps = sorted(p for p in glob.glob(os.path.join(j, "cmp", "*", "*", "N*.json")) if not p.endswith((".error.json", ".attempts.json")))
    row("comparator runs", j + "/cmp/<scheme>/<case>/N*.json", len(ps), len(ps) > 0)

    def n_(p):
        r = load(p)
        return "%s %s; rel l2 %s; scheme %s" % (r.get("status"), r.get("completed"), r.get("err_T_rel_l2"),
                                                r.get("err_T_scheme_norm")), fin_pos(r.get("err_T_rel_l2")) and fin_pos(r.get("err_T_scheme_norm"))
    for p in ps[:12]:
        guarded("comparator run", "/".join(p.replace("\\", "/").split("/")[-3:]), lambda p=p: n_(p))
    ms = sorted(glob.glob(os.path.join(j, "cmpmatch", "*", "*", "*.json")))
    row("equal-error searches", j + "/cmpmatch/*/<arm>/*.json", len(ms), len(ms) > 0)

    def m_(p):
        m = load(p)
        return "N* %s, err %s: %s" % (m.get("N_star"), m.get("err_N_star"), str(m.get("verdict"))[:50]), m.get("N_star") is not None
    for p in ms[:12]:
        guarded("equal-error search", "/".join(p.replace("\\", "/").split("/")[-3:]), lambda p=p: m_(p))
    rp = os.path.join(out, "md", "N2SF_REPORT.md")
    row("report", rp, "%d bytes" % os.path.getsize(rp) if os.path.exists(rp) else "missing", os.path.exists(rp))


def main(argv):
    w = argv[0]
    base = os.path.join(w, "C") if os.path.isdir(os.path.join(w, "C")) else w
    out, pool = os.path.join(base, "out"), os.path.join(base, "pool")
    records(os.path.join(pool, "records"))
    gen(out)
    train(out, os.path.join(pool, "models"))
    arms(out)
    comparators(out)
    wq = max(len(x[0]) for x in ROWS)
    wf = min(max(len(x[1]) for x in ROWS), 70)
    print("== TRIPLE CHECK (record only): %s" % base)
    print("%s | %s | present, non-trivial | value seen" % ("quantity".ljust(wq), "file / key".ljust(wf)))
    for q, f, v, ok in ROWS:
        print("%s | %s | %s | %s" % (q.ljust(wq), f[-wf:].ljust(wf), ok.ljust(3), v))
    n_no = sum(1 for x in ROWS if x[3] == "no")
    print("== TRIPLE CHECK: %d rows, %d yes, %d no (record only; a 'no' on the toy may be legitimate: see the value)" % (
        len(ROWS), len(ROWS) - n_no, n_no))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))
