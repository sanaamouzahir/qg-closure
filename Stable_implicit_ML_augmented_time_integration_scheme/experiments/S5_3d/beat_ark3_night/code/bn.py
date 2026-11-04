"""bn.py -- the night campaign "NN2 + halves cheaper than ARK3 in 3-D" (spec experiments/S5_3d/spec/
BEAT_ARK3_NIGHT_20261104_spec.md v1; plan ../PLAN.md; decisions ../LOG.md).  Thin driver: every number path is hfa.py's
(arms = nnj.run_arm inside s5_run.cell; ARK3 = s5_run.run_ark3; the exact integer search hfa.search) and every price is
hfa_report's (cost3d.cost_fields on the ft3d.reclass booking, L40S tables of job 27564772).  This file adds:
  import   byte-identical copies (never overwritten, sha256 manifest) of (a) job 27818706's reference records (as hfr
           refcopy), (b) job 27728303's stored ARK3 runs at window 2000 (the cache of the exact search), (c) job
           27843588's arm rows of ff_A1 / ff_A2 / ff_B (both windows) so their exact ARK3 pairs are measured here.
           Idempotent; a source still being written (no complete .json) is skipped and taken on the next call.
  pick     the pre-registered winner rule (PLAN.md section 3) on the single-change lever arms -> bn_win_opts.json
  table    the per-(case, window, arm, N) rows with the start ramp EXCLUDED from the headline f-eq and shown in its own
           column (Sanaa's convention), both norms, and the exact ARK3 pairs (bn_report.py writes md / csv from it)
    python -B bn.py import --out OUT --prev-out RUN_HFR --old-out RUN_HFA --hff-out RUN_HFF     (no jax)
    python -B bn.py pick   --out OUT --price-root P                                              (no jax)
Exit 0 ok; 1 failed; 2 refused."""
import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
HFA_CODE = os.path.join(S5, "halves_fullT_vs_ark3", "code")
if HFA_CODE not in sys.path:
    sys.path.insert(0, HFA_CODE)
import hfa as H  # noqa: E402  (a3c -> c3d -> s5_run before any jax)

C = H.C
CAMP = H.CAMPAIGN
CASES = ("KHr_64", "TGVL_64")
IMPORT_ARMS = ("ff_A1__w14ac168d", "ff_A2__w14ac168d", "ff_B__w14ac168d")     # + their __T400 folders
EXPECT_ARK3 = {"KHr_64": 66, "TGVL_64": 50}                                   # job 27728303's stored ARK3 runs
# the pre-registered pick (PLAN.md section 3): a lever wins when its equal-error-normalised cost ratio against the
# control, s = (f-eq ratio, start excluded) x (eps ratio)^(1/2), is < PICK_S on >= PICK_FRAC of the pick cells and it
# completed every pick cell; the exponent 1/2 = 1 / the measured order at small dt (R3: 1.7-2.4)
PICK_CELLS = {"KHr_64": (40, 80, 160), "TGVL_64": (40, 80, 160)}             # window 400, dt/h 10, 5, 2.5
PICK_WINDOW = 400
PICK_S = 0.97
PICK_FRAC = 2.0 / 3.0
PICK_EXP = 0.5


class Refused(Exception):
    pass


def say(msg):
    print("[bn %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jroot(out):
    return os.path.join(out, "json", CAMP)


def _copy(src, dst):
    """byte-identical copy, never overwrite: (True, sha) copied / already identical; Refused when dst differs"""
    hs = sha(src)
    if os.path.exists(dst):
        if sha(dst) != hs:
            raise Refused("%s exists with other bytes than %s" % (dst, src))
        return False, hs
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp.%d" % os.getpid()
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return True, hs


def _complete_json(p):
    """a finished row file: parses, and is not an .error / .attempts / temporary file"""
    b = os.path.basename(p)
    if b.endswith((".error.json", ".attempts.json")) or ".tmp" in b:
        return False
    try:
        C.load(p)
        return True
    except (ValueError, OSError):
        return False


def do_import(a):
    for k in ("out", "prev_out", "old_out", "hff_out"):
        if not getattr(a, k):
            raise Refused("--%s is required" % k.replace("_", "-"))
    srcs = [os.path.realpath(x) for x in (a.prev_out, a.old_out, a.hff_out)]
    if os.path.realpath(a.out) in srcs:
        raise Refused("--out must differ from every source")
    man_p = os.path.join(jroot(a.out), "import", "IMPORT.json")
    man = C.load(man_p) if os.path.exists(man_p) else {"items": []}
    have = {x["rel"] for x in man["items"]}
    n_new = 0
    items = []
    for c in CASES:                                       # (a) the reference records (job 27818706 = hfr refcopy)
        src = os.path.join(jroot(a.prev_out), "reference", "%s.json" % c)
        if not os.path.isfile(src) or not C.load(src).get("complete"):
            raise Refused("no complete reference record %s" % src)
        items.append(("reference/%s.json" % c, src, "job 27818706 reference record"))
    for c in CASES:                                       # (b) the stored ARK3 runs of job 27728303 (window 2000)
        ps = sorted(p for p in glob.glob(os.path.join(jroot(a.old_out), "ark3", c, "N*.json")) if _complete_json(p))
        if len(ps) != EXPECT_ARK3[c]:
            raise Refused("job 27728303: %d stored ARK3 runs for %s, expected %d" % (len(ps), c, EXPECT_ARK3[c]))
        for p in ps:
            items.append(("ark3/%s/%s" % (c, os.path.basename(p)), p, "job 27728303 stored ARK3 run (window 2000)"))
    for aid in IMPORT_ARMS:                               # (c) job 27843588's rows (what exists now)
        for sub in (aid, aid + "__T400"):
            for p in sorted(glob.glob(os.path.join(jroot(a.hff_out), "runs", sub, "*_N*.json"))):
                if _complete_json(p) and C.load(p).get("completed") is not None:
                    items.append(("runs/%s/%s" % (sub, os.path.basename(p)), p, "job 27843588 arm row"))
    n_skip = 0
    for rel, src, what in items:
        dst = os.path.join(jroot(a.out), rel)
        try:
            new, hs = _copy(src, dst)
        except Refused as ex:                            # review 4 Nov: an arm row rewritten at its source after the
            if not rel.startswith("runs/"):              # first copy is skipped (logged), never overwritten; the
                raise                                    # references and stored ARK3 runs must match exactly
            say("import: SKIPPED %s (%s)" % (rel, ex))
            man.setdefault("skipped", []).append(dict(rel=rel, source=src, utc=C.utc(), why=str(ex)[:300]))
            n_skip += 1
            continue
        if rel not in have:
            man["items"].append(dict(rel=rel, source=src, sha256=hs, what=what))
            have.add(rel)
            n_new += int(new)
    man.update(rule="byte-identical copies, never overwritten; a later call adds what finished since", utc=C.utc(),
               code_commit=H.code_commit(), job=os.environ.get("SLURM_JOB_ID"))
    H.wjson(man_p, man)
    say("import: %d items in the manifest (%d new files this call)" % (len(man["items"]), n_new))
    return 0


# ------------------------------------------------------------------------------------------------ pricing (reused)
def _rep():
    import hfa_report as R                               # noqa: E402  (the campaign's pricing code path)
    return R


def install_pair_price(out):
    """the price of gmres_it_pair (one lockstep iteration of the fused pair solve) = rho(case) x price(gmres_it_c) of the
    case's table, rho = the stage-0 probe's measured pair / complex iteration ratio (OUT/.../pair_probe.json, gate PASS
    only).  Without a passed probe no price is added (a row carrying the key is then refused by the pricing: never
    silently free).  Returns the rho per case (or {})."""
    from integrators.tools import cost3d as CO
    pp = os.path.join(jroot(out), "pair_probe.json")
    rho = {}
    if os.path.exists(pp):
        rec = C.load(pp)
        if rec.get("complete") and rec.get("gate") == "PASS":
            rho = {k: float(v) for k, v in (rec.get("rho") or {}).items()}
    if getattr(CO.load_prices, "_bn_pair", None) == rho:
        return rho
    base = getattr(CO.load_prices, "_bn_base", CO.load_prices)

    def load_prices(tab, *a_, **k_):
        P = dict(base(tab, *a_, **k_))
        cs = [c for c in rho if c in os.path.basename(str(tab))]
        if len(cs) == 1 and "gmres_it_c" in P:
            P["gmres_it_pair"] = rho[cs[0]] * float(P["gmres_it_c"])
        return P
    load_prices._bn_pair = rho
    load_prices._bn_base = base
    load_prices._hfr_fdnorm = getattr(base, "_hfr_fdnorm", False)
    CO.load_prices = load_prices
    return rho


def price_row(r, price_root):
    """(f-eq total, f-eq of the start ramp, headline = total - start, cost status): hfa_report.flat_run's Cmeas and the
    priced ledger component 'start' (every start-ramp charge lands there: a sticky component)"""
    R = _rep()
    fr = R.flat_run(r, price_root, None)
    st = (r.get("ledger_by_comp") or {}).get("start") or {}
    cs = R.price_ckeys({"start|%s" % k: int(n) for k, n in st.items()}, r, price_root) if st else 0.0
    tot = fr.get("feq")
    head = (float(tot) - float(cs)) if H.fin(tot) else None
    return tot, cs, head, fr.get("cost_status"), fr


def load_runs(out, window=None):
    rows = []
    for p in sorted(glob.glob(os.path.join(jroot(out), "runs", "*", "*_N*.json"))):
        if not _complete_json(p):
            continue
        r = C.load(p)
        w = int(r.get("window_h_rk3") or r.get("window") or H.WINDOW)
        if window is not None and w != int(window):
            continue
        r["_window"] = w
        rows.append(r)
    return rows


def pick(a):
    """the pre-registered winner rule on the single-change lever arms (H.BN_LEVERS) against the control bn_B"""
    _rep()
    install_pair_price(a.out)
    rows = {(r["case"], r["arm_id"].split("__")[0], int(r["N"])): r for r in load_runs(a.out, PICK_WINDOW)}
    picked, detail = [], {}
    for lev in sorted(H.BN_LEVERS):
        cells, wins, allc = [], 0, True
        for c in CASES:
            for N in PICK_CELLS[c]:
                b, x = rows.get((c, "bn_B", N)), rows.get((c, lev, N))
                if not (b and x and b.get("completed") and x.get("completed")):
                    allc = False
                    cells.append(dict(case=c, N=N, s=None, note="missing or not completed"))
                    continue
                hb, hx = price_row(b, a.price_root)[2], price_row(x, a.price_root)[2]
                eb, ex = b.get("err_T_rel_l2"), x.get("err_T_rel_l2")
                s = (hx / hb) * (ex / eb) ** PICK_EXP if (H.fin(hb) and H.fin(hx) and H.fin(eb) and H.fin(ex) and hb > 0
                                                          and eb > 0) else None
                wins += int(s is not None and s < PICK_S)
                cells.append(dict(case=c, N=N, s=s, feq_ratio=(hx / hb) if hb else None, eps_ratio=(ex / eb) if eb else None))
        n = sum(len(v) for v in PICK_CELLS.values())
        ok = allc and wins >= math.ceil(PICK_FRAC * n - 1e-9)
        detail[lev] = dict(cells=cells, wins=wins, n=n, all_completed=allc, picked=ok)
        if ok:
            picked.append(lev)
    opts = dict(H.BN_B)
    for lev in picked:
        opts.update(H.BN_LEVERS[lev])
    rec = dict(complete=True, picked=picked, opts=opts, detail=detail, rule=dict(
        s="(f-eq ratio, start excluded) x (eps rel l2 ratio)^%g vs bn_B, same (case, N), window %d" % (PICK_EXP,
                                                                                                       PICK_WINDOW),
        win="s < %g on >= %.0f %% of the %d pick cells, every pick cell completed" % (PICK_S, 100 * PICK_FRAC,
                                                                                      sum(len(v) for v in PICK_CELLS.values())),
        cells={c: list(v) for c, v in PICK_CELLS.items()}), utc=C.utc(), job=os.environ.get("SLURM_JOB_ID"),
        code_commit=H.code_commit())
    p = H.bn_win_opts_path(a.out)
    if os.path.exists(p) and C.load(p).get("complete"):
        old = C.load(p)
        if old.get("opts") != opts:
            raise Refused("%s exists with other options (%s) than this pick (%s): never overwritten" % (
                p, old.get("picked"), picked))
        say("pick: already written (%s)" % (old.get("picked") or "none"))
        return 0
    H.wjson(p, rec)
    say("pick: %s -> %s" % (picked or "none (bn_win = the control)", p))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("import", "pick"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--prev-out", default=None)
    ap.add_argument("--old-out", default=None)
    ap.add_argument("--hff-out", default=None)
    ap.add_argument("--price-root", default=None)
    a = ap.parse_args(argv)
    try:
        if not a.out:
            raise Refused("--out is required")
        if a.cmd == "pick" and not a.price_root:
            raise Refused("pick needs --price-root")
        return {"import": do_import, "pick": pick}[a.cmd](a)
    except Refused as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
