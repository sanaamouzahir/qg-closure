"""p2d.validate -- the checker of a campaign folder (spec Section 4 was not provided: the checks below are the ones
the spec text implies; each is named, and validate.txt lists every check with PASS / FAIL / SKIP and the first
offending rows).

  header        every table CSV present has the schema header, in order (schema.tables(cfg), Section 6 swappable)
  types         every cell parses as its type: float '%.10e' (or inf), int, 'True'/'False', NA = empty
  na            non-nullable columns are never empty
  ids           run_id of steps / attempts / passes / shells / svd exists in runs (when runs.csv is present)
  source        'new' or 'converted:<path>' (spec 2 reuse rule)
  steps_ident   per step: n_full_attempted = n_full_accepted + n_full_rejected; children: n_pieces =
                children_per_rejection x (n_full_rejected + n_pieces_rejected) on fallback steps (halves: 2)
  runs_ident    per run: n_full_attempted = n_full_accepted + n_rejected; sums of the steps table equal the run row
  attempts      accepted rows: d_over_D_acc filled; rejected rows: d_over_D_acc NA; stop_mode floor_only <=> eps_min set
                and the passes variant carries '@floor'; rule R-acc only for the variants listed in validate.racc_variants
  ref_reject    q_ref_reject / cos_ref_reject filled on every attempt row of a step whose reference attempt was rejected
                and NA on steps whose reference attempt was accepted
  shadow_ident  the same-state replay: every HERM shadow attempt has replay_identical True
  bit_identity  selfcheck.csv: the P2 20-step check present and passed (when attempts with shadow True exist)
  equal_error   rule in {pareto_point, pareto_interp, extrap_none}; C NA <=> extrap_none; C > 0 otherwise
  svd           per rejection: indices 0..m-1, sigma >= 0 non-increasing, m <= m_max
  shells        per iteration: s = 0..N/2 contiguous (N = grid_n), E >= 0
  words         no word of validate.verdict_words in file names or string values (spec 2: language)"""
import os

from . import schema as SC

TABLE_FILES = {t: t + ".csv" for t in SC.TABLES}


class Report:
    def __init__(self):
        self.items = []

    def add(self, name, status, detail=""):
        self.items.append((name, status, detail))

    def ok(self):
        return all(s != "FAIL" for _n, s, _d in self.items)

    def text(self):
        lines = ["validate.txt -- Part II campaign checker (checks derived from the spec text; Section 4 not provided)",
                 "result: %s" % ("PASS" if self.ok() else "FAIL"), ""]
        for n, s, d in self.items:
            lines.append("%-5s %-14s %s" % (s, n, d))
        return "\n".join(lines) + "\n"


def _load(path, table, cfg, fields, rep):
    if not os.path.exists(path):
        return None
    h, rows = SC.read(path)
    cols = SC.expand(SC.tables(cfg)[table], fields)
    want = [c[0] for c in cols]
    if h != want:
        rep.add("header", "FAIL", "%s: header != schema (first difference at %s)" % (
            os.path.basename(path), next((i for i, (a, b) in enumerate(zip(h or [], want)) if a != b),
                                         min(len(h or []), len(want)))))
        return None
    out, bad, na = [], [], []
    for i, r in enumerate(rows):
        if len(r) != len(cols):
            bad.append("row %d: %d cells" % (i + 2, len(r)))
            continue
        d = {}
        for (n, ty, nl), x in zip(cols, r):
            try:
                v = SC.parse(x, ty)
            except ValueError as ex:
                bad.append("row %d %s: %s" % (i + 2, n, ex))
                v = None
            if v is None and not nl:
                na.append("row %d %s" % (i + 2, n))
            d[n] = v
        out.append(d)
    rep.add("types", "FAIL" if bad else "PASS", "%s: %s" % (os.path.basename(path), "; ".join(bad[:5]) or "ok"))
    rep.add("na", "FAIL" if na else "PASS", "%s: %s" % (os.path.basename(path), "; ".join(na[:5]) or "ok"))
    return out


def run(cfg, folder, fields=None):
    rep = Report()
    T = {}
    present = []
    for t, fn in TABLE_FILES.items():
        p = os.path.join(folder, fn)
        if os.path.exists(p):
            present.append(t)
            rows = _load(p, t, cfg, fields, rep)
            if rows is not None:
                T[t] = rows
                rep.add("header", "PASS", fn)
    if not present:
        rep.add("tables", "FAIL", "no table CSV in %s" % folder)
    # source
    bad = []
    for t, rows in T.items():
        for i, r in enumerate(rows):
            s = r.get("source")
            if s is not None and not (s == "new" or s.startswith("converted:")):
                bad.append("%s row %d: %r" % (t, i + 2, s))
    rep.add("source", "FAIL" if bad else "PASS", "; ".join(bad[:5]) or "ok")
    # ids
    if "runs" in T:
        ids = set(r["run_id"] for r in T["runs"])
        bad = ["%s run_id %s" % (t, r["run_id"]) for t in ("steps", "attempts", "passes", "shells", "svd")
               for r in T.get(t, []) if r.get("run_id") not in ids]
        rep.add("ids", "FAIL" if bad else "PASS", "; ".join(sorted(set(bad))[:5]) or "ok")
    else:
        rep.add("ids", "SKIP", "no runs.csv")
    # steps identities
    cpr = int(cfg.get_int("validate.children_per_rejection")) if cfg is not None else 2
    bad = []
    for r in T.get("steps", []):
        if None in (r["n_full_attempted"], r["n_full_accepted"], r["n_full_rejected"]):
            continue
        if r["n_full_attempted"] != r["n_full_accepted"] + r["n_full_rejected"]:
            bad.append("%s step %d: attempted != accepted + rejected" % (r["run_id"], r["step"]))
        if r["fell_back"] and r["n_pieces"] != cpr * (r["n_full_rejected"] + r["n_pieces_rejected"]):
            bad.append("%s step %d: children %d != %d x (rejected %d + pieces rejected %d)" % (
                r["run_id"], r["step"], r["n_pieces"], cpr, r["n_full_rejected"], r["n_pieces_rejected"]))
    rep.add("steps_ident", "FAIL" if bad else ("PASS" if T.get("steps") else "SKIP"), "; ".join(bad[:5]) or "ok")
    # runs identities
    bad = []
    by_run = {}
    for r in T.get("steps", []):
        by_run.setdefault(r["run_id"], []).append(r)
    for r in T.get("runs", []):
        if None not in (r.get("n_full_attempted"), r.get("n_full_accepted"), r.get("n_rejected")):
            if r["n_full_attempted"] != r["n_full_accepted"] + r["n_rejected"]:
                bad.append("%s: attempted != accepted + rejected" % r["run_id"])
        st = by_run.get(r["run_id"])
        if st and r.get("n_rejected") is not None and sum(x["n_full_rejected"] for x in st) != r["n_rejected"]:
            bad.append("%s: steps rejections != run n_rejected" % r["run_id"])
    rep.add("runs_ident", "FAIL" if bad else ("PASS" if T.get("runs") else "SKIP"), "; ".join(bad[:5]) or "ok")
    # attempts
    racc = set(cfg.get_list("validate.racc_variants")) if cfg is not None else set()
    bad = []
    floor_ids = set()
    for r in T.get("attempts", []):
        if r["accepted"] and r["d_over_D_acc"] is None and r["npass"] > 0:
            bad.append("%s: accepted without d_over_D_acc" % r["attempt_id"])
        if not r["accepted"] and r["d_over_D_acc"] is not None:
            bad.append("%s: rejected with d_over_D_acc" % r["attempt_id"])
        if (r["stop_mode"] == "floor_only") != (r["eps_min"] is not None):
            bad.append("%s: stop_mode %s vs eps_min %s" % (r["attempt_id"], r["stop_mode"], r["eps_min"]))
        if r["stop_mode"] == "floor_only":
            floor_ids.add(r["attempt_id"])
        if r["rule"] == "R-acc" and r["variant"] not in racc:
            bad.append("%s: R-acc on variant %s" % (r["attempt_id"], r["variant"]))
    for p in T.get("passes", []):
        if p["attempt_id"] in floor_ids and not p["variant"].endswith("@floor"):
            bad.append("%s: floor-only pass without @floor" % p["attempt_id"])
    rep.add("attempts", "FAIL" if bad else ("PASS" if T.get("attempts") else "SKIP"), "; ".join(bad[:5]) or "ok")
    # reference rejection columns
    bad = []
    ref_rej = {}
    for r in T.get("attempts", []):
        if not r["shadow"]:
            ref_rej[(r["run_id"], r["step"])] = not r["accepted"]
    for r in T.get("attempts", []):
        rj = ref_rej.get((r["run_id"], r["step"]))
        if rj is None:
            continue
        if rj and r["q_ref_reject"] is None:
            bad.append("%s: q_ref_reject NA on a reference-rejected step" % r["attempt_id"])
        if not rj and (r["q_ref_reject"] is not None or r["cos_ref_reject"] is not None):
            bad.append("%s: q/cos_ref_reject filled on a reference-accepted step" % r["attempt_id"])
    rep.add("ref_reject", "FAIL" if bad else ("PASS" if ref_rej else "SKIP"), "; ".join(bad[:5]) or "ok")
    # shadow replay identity
    rv = cfg.get("validate.replay_variant") if cfg is not None else "HERM"
    reps = [r for r in T.get("attempts", []) if r["shadow"] and r["variant"] == rv and r["rule"] == "R-std"
            and r["stop_mode"] == "standard"]
    bad = [r["attempt_id"] for r in reps if r["replay_identical"] is not True]
    rep.add("shadow_ident", "FAIL" if bad else ("PASS" if reps else "SKIP"),
            ("%d / %d not identical: %s" % (len(bad), len(reps), bad[:5])) if bad else "%d replays identical" % len(reps))
    # bit identity self-check
    has_shadow = any(r["shadow"] for r in T.get("attempts", []))
    sc = [r for r in T.get("selfcheck", []) if r["check"] == "p2_bit_identity_20"]
    if has_shadow:
        okb = bool(sc) and all(r["passed"] for r in sc)
        rep.add("bit_identity", "PASS" if okb else "FAIL", "%d self-check rows" % len(sc))
    else:
        rep.add("bit_identity", "SKIP", "no shadow attempts")
    # equal error
    bad = []
    for r in T.get("equal_error", []):
        if r["rule"] not in ("pareto_point", "pareto_interp", "extrap_none"):
            bad.append("rule %s" % r["rule"])
        if (r["C"] is None) != (r["rule"] == "extrap_none"):
            bad.append("%s %s %g: C %s with rule %s" % (r["case"], r["variant"], r["eps_target"], r["C"], r["rule"]))
        if r["C"] is not None and not r["C"] > 0:
            bad.append("%s %s: C <= 0" % (r["case"], r["variant"]))
    rep.add("equal_error", "FAIL" if bad else ("PASS" if T.get("equal_error") else "SKIP"), "; ".join(bad[:5]) or "ok")
    # svd
    bad = []
    grp = {}
    for r in T.get("svd", []):
        grp.setdefault((r["run_id"], r["attempt_id"]), []).append(r)
    mmax = cfg.get_int("protocols.P7.m_max") if (cfg is not None and cfg.has("protocols.P7.m_max")) else 8
    for key, rs in grp.items():
        rs.sort(key=lambda r: r["index"])
        m = rs[0]["m"]
        if [r["index"] for r in rs] != list(range(m)) or m > mmax:
            bad.append("%s: indices / m" % (key,))
        sv = [r["sigma"] for r in rs]
        if any(x < 0 for x in sv) or any(b > a * (1 + 1e-12) for a, b in zip(sv, sv[1:])):
            bad.append("%s: sigma not non-increasing >= 0" % (key,))
    rep.add("svd", "FAIL" if bad else ("PASS" if grp else "SKIP"), "; ".join(bad[:5]) or "ok")
    # shells
    bad = []
    grp = {}
    for r in T.get("shells", []):
        grp.setdefault((r["run_id"], r["attempt_id"], r["k"], r["grid_n"]), []).append(r)
    for (rid, aid, k, n), rs in grp.items():
        ss = sorted(r["s"] for r in rs)
        if ss != list(range(n // 2 + 1)):
            bad.append("%s %s k %d: shells %s..%s of N %d" % (rid, aid, k, ss[0], ss[-1], n))
        if any((r["E_d"] < 0) or (r["E_c"] < 0) or (r["E_e"] is not None and r["E_e"] < 0) for r in rs):
            bad.append("%s %s k %d: negative energy" % (rid, aid, k))
    rep.add("shells", "FAIL" if bad else ("PASS" if grp else "SKIP"), "; ".join(bad[:5]) or "ok")
    # words
    words = [w.lower() for w in (cfg.get_list("validate.verdict_words") if cfg is not None else [])]
    bad = []
    for root, _dn, fns in os.walk(folder):
        for f in fns:
            if any(w in f.lower() for w in words):
                bad.append("file %s" % f)
    for t, rows in T.items():
        for r in rows:
            for k, v in r.items():
                if isinstance(v, str) and k not in ("source", "net_ckpt", "price_table") and \
                        any(w == x for w in words for x in v.lower().replace("-", "_").split("_")):
                    bad.append("%s.%s %r" % (t, k, v))
    rep.add("words", "FAIL" if bad else "PASS", "; ".join(sorted(set(bad))[:5]) or "ok")
    return rep


def write(cfg, folder, fields=None):
    rep = run(cfg, folder, fields)
    with open(os.path.join(folder, "validate.txt"), "w", encoding="utf-8") as fh:
        fh.write(rep.text())
    return rep
