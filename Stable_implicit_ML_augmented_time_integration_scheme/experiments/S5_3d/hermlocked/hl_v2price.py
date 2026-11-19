"""hl_v2price.py -- the V2 price of a hermLOCKED 3-D run of the Part I case, by the V2 report's OWN code (Sanaa's ruling,
18 Nov evening: "for GMRES solve cost use exactly what the V2 report for this case does ... mirror the V2 protocol, do not
invent").  No jax.  Nothing is re-derived: every number goes through experiments/S5_3d/lowq_recost/code/rcs.py --
  quad_tables(T)['hermes']  the V2 f-eq table of HERM (the linear table's non-solve keys + the quadratic solve model of the
                            families hermes_r / hermes_c, joint fits, mean over the 5 states)  [rcs.treport2]
  cost_feq_q(row, tab, ops=True)  the headline 'HERM ops' cost: priced_q(run ledger) - priced_q(start ledger), both with
                            the bookkeeping keys (admissible, norm) dropped; solves as n (a + b kbar + c2 kbar^2) + n_r0 w,
                            kbar = (gmres_it - warm_resid) / n; INFO keys never priced; aliases f_fd(_base) -> f,
                            fdnorm -> norm  [rcs.priced_q / rcs.priced]
T = the case's V2 component table json (run_rcs2/out/json/rcs/table/TGC_64.json).
reproduce(): the V2 report's equal-error HERM costs (rcs.eq_table_q on the stored ledgers) recomputed with the same calls
and compared with the published COMPONENT_TABLE_V2_TGC_64.md; any difference = the protocol is NOT reproduced (STOP)."""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
RCS_DIR = os.path.join(S5, "lowq_recost", "code")


def rcs():
    """rcs.py imported without its process-level side effects leaking (it sets two XLA memory variables at import:
    restored here; RCS_NO_POOL's audit hook is installed only when that variable is 1)"""
    keep = {k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION")}
    if RCS_DIR not in sys.path:
        sys.path.insert(0, RCS_DIR)
    import rcs as RC
    for k, v in keep.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return RC


class MissingPrice(ValueError):
    pass


def flat(counts):
    """{(component, key): n} or {'component|key': n} -> {key: n} (the V2 report prices flat ledgers)"""
    out = {}
    for k, n in (counts or {}).items():
        key = k[1] if isinstance(k, tuple) else (str(k).split("|", 1)[1] if "|" in str(k) else str(k))
        out[key] = out.get(key, 0) + int(n)
    return out


AXPY_N = "axpy[n=1310720]"
NORM_N = "norm[n=1310720]"


def excluded_key(k):
    """the keys the production cost convention EXCLUDES on a HERMES ledger: the net's feature builds (feat[...]) and the
    kappa evaluation of the features -- exactly wp16/wp_report.py price_other ('feat[' or 'kappa' -> excluded); standing
    rule: NN feature builds are never costed.  (dry7 job 29691850: the rcs-based V2 price knew no such key, because the
    V2 report priced HERM rows only, and reported them as missing.)"""
    return k.startswith("feat[") or k == "kappa"


def split_nn(counts):
    """(flat counts without the net keys and the excluded feature-build keys, number of net calls = the nn[...] keys)"""
    f = flat(counts)
    n = sum(v for k, v in f.items() if k.startswith("nn["))
    return {k: v for k, v in f.items() if not k.startswith("nn[") and not excluded_key(k)}, int(n)


def net_price_of(table_json):
    """the case's own measured net price per call (ruling 7; the WP / cs16 headline rule, wp_report2): from a wp_table
    table, summary.nn.feq_measured + summary.keys[norm[n]].feq + summary.keys[axpy[n]].feq (all in that table's f)"""
    with open(table_json, encoding="utf-8") as fh:
        T = json.load(fh)
    s = T["summary"]
    parts = dict(feq_measured=float(s["nn"]["feq_measured"]["mean"]), norm=float(s["keys"][NORM_N]["feq"]["mean"]),
                 axpy=float(s["keys"][AXPY_N]["feq"]["mean"]))
    return sum(parts.values()), parts


class V2Price(object):
    """price(counts) = priced_q(flat counts, the HERM V2 table, ops_only) [f-eq]; run_cost(total, start) = the headline
    cost_feq_q convention.  Not linear (the quadratic solve model reads kbar of the ledger it is given).
    net_price (HERMES, ruling 7): the nn[...] keys are taken out and priced n x (net_price - axpy price of this table):
    the projection's axpy sits in the ledger as axpy (priced by the V2 table) and is part of net_price (own table); its
    norm is a bookkeeping key (dropped by the ops convention) and is part of net_price -- the wp_report2 rule."""
    linear = False

    def __init__(self, table_json, net_price=None):
        self.RC = rcs()
        with open(table_json, encoding="utf-8") as fh:
            self.T = json.load(fh)
        self.qtabs, self.qfams = self.RC.quad_tables(self.T)
        self.tab = self.qtabs["hermes"]
        self.table_json = table_json
        self.net_price = None if net_price is None else float(net_price)

    def _net(self, n):
        if not n:
            return 0.0
        if self.net_price is None:
            raise MissingPrice("net calls (%d) without a net price" % n)
        return n * (self.net_price - float(self.tab[AXPY_N]))

    def missing(self, counts):
        f, n = split_nn(counts)
        m = list(self.RC.priced_q(f, self.tab, ops_only=True)[1])
        return m + (["net price"] if (n and self.net_price is None) else [])

    def net_cost(self, counts):
        return split_nn(counts)[1] * (self.net_price or 0.0)

    def __call__(self, counts):
        f, n = split_nn(counts)
        c, miss = self.RC.priced_q(f, self.tab, ops_only=True)
        if miss:
            raise MissingPrice("no V2 price for %s" % miss)
        return float(c) + self._net(n)

    def run_cost(self, total, start):
        ft, n = split_nn(total)
        fs, ns = split_nn(start)
        c, miss = self.RC.cost_feq_q(dict(ledger=ft, ledger_start=fs), self.tab, ops=True)
        if miss:
            raise MissingPrice("no V2 price for %s" % miss)
        return float(c) + self._net(n - ns)


class WPPrice(object):
    """the trained conduction case (TGVL_64): its V2 price by the WORK-PRECISION report's own code (wp16/wp_report.py
    price_run + wp_report2's projection rule) on its own tables (main + rungs, agree.json).  Headline = C_v2 (per-solve k
    from solves_k when bound to a run folder with a checked solves_k, else kbar) - net calls x axpy + net calls x
    (feq_measured + norm + axpy) = wp_report2's C_measured_nn.  price(counts) (the parts) = the kbar form."""
    linear = False

    def __init__(self, wp_out, case="TGVL_64"):
        wp = os.path.join(S5, "nn2_inloop1", "wp16")
        if wp not in sys.path:
            sys.path.insert(0, wp)
        import wp_report as WR
        self.WR, self.case, self.wp_out = WR, case, wp_out
        self.T = WR.load_tables(wp_out, case)
        if "main" not in self.T:
            raise MissingPrice("no main WP table for %s under %s" % (case, wp_out))
        self.fits = WR.fam_fits(self.T)
        with open(os.path.join(wp_out, "tables", "agree.json"), encoding="utf-8") as fh:
            self.ag = (json.load(fh) or {}).get(case) or {}
        self.pr, self.nnp = WR.price_keys(self.T)
        self.net_price = self.nnp["measured"] + self.pr[NORM_N] + self.pr[AXPY_N]
        self.N, self.solves = None, None

    def bind(self, N, run_dir=None):
        """the rung (fits are per rung) and, when the run folder has a checked solves_k.csv, its per-solve records"""
        self.N, self.solves = int(N), None
        if run_dir:
            try:
                ok = json.load(open(os.path.join(run_dir, "solves_k_check.json"))).get("ok")
            except (OSError, ValueError):
                ok = False
            if ok and os.path.exists(os.path.join(run_dir, "solves_k.csv")):
                import wp_solvek as SK
                self.solves = SK.read(run_dir)
        return self

    def _price(self, total, start, solves):
        f, n = split_nn(total)
        fs, ns = split_nn(start or {})
        led = dict(f, **({"nn[net]": n - ns} if (n - ns) else {}))
        c = self.WR.price_run("hermes", None, self.N, led, fs, solves, self.fits, self.ag, self.pr, self.nnp)
        base = c["C_v2"] if solves is not None else c["C_v2_kbar"]
        if base is None:
            raise MissingPrice("WP price: %s" % c.get("missing"))
        nn = int(c.get("nn_calls") or 0)
        return float(base) - nn * self.pr[AXPY_N] + nn * self.net_price

    def missing(self, counts):
        f, _n = split_nn(counts)
        c = self.WR.price_run("hermes", None, self.N or 1, f, None, None, self.fits, self.ag, self.pr, self.nnp)
        return [m for m in (c.get("missing") or "").split("; ") if m]

    def net_cost(self, counts):
        return split_nn(counts)[1] * self.net_price

    def __call__(self, counts):
        return self._price(counts, None, None)

    def run_cost(self, total, start):
        return self._price(total, start, self.solves)


MD_ROW = re.compile(r"^\|\s*([0-9.e+-]+)\s*\|\s*(\d+)\s*│\s*(\d+)\s*\|\s*(\d+)\s*│\s*(\d+)\s*\|")


def published(md_path):
    """the V2 md's HERM cells: {(norm, target): (stop-fix linear, stop-fix quadratic, standard linear, standard quad)}"""
    out, norm = {}, None
    for ln in open(md_path, encoding="utf-8"):
        if ln.startswith("### relative l2"):
            norm = "err_T_rel_l2"
        elif ln.startswith("### scheme norm"):
            norm = "err_T_scheme_norm"
        elif norm:
            m = MD_ROW.match(ln.strip())
            if m:
                out[(norm, "%g" % float(m.group(1)))] = tuple(int(m.group(i)) for i in (2, 3, 4, 5))
    return out


def reproduce(table_json, ledgers_json, md_path):
    """the V2 report's quadratic HERM equal-error costs recomputed (rcs.eq_table_q, same rows, same tables) against the
    published md (rounded as the md prints: %.0f).  -> dict(ok, cells)"""
    P = V2Price(table_json)
    with open(ledgers_json, encoding="utf-8") as fh:
        LR = json.load(fh)["rows"]
    eqq = P.RC.eq_table_q(LR, P.qtabs)
    pub = published(md_path)
    cells, ok = [], bool(pub)
    for (norm, t), (_sl, sq, _tl, tq) in sorted(pub.items()):
        c = eqq.get(norm, {}).get(t, {})
        got_s = (c.get("hermes_g10s") or {}).get("cost_ops")
        got_t = (c.get("hermes_g10") or {}).get("cost_ops")
        r = dict(norm=norm, target=t, published_stopfix=sq, recomputed_stopfix=(None if got_s is None else "%.0f" % got_s),
                 published_standard=tq, recomputed_standard=(None if got_t is None else "%.0f" % got_t))
        r["equal"] = r["recomputed_stopfix"] == str(sq) and r["recomputed_standard"] == str(tq)
        ok = ok and r["equal"]
        cells.append(r)
    return dict(ok=ok, n_cells=len(cells), cells=cells, table_json=table_json, ledgers_json=ledgers_json, md=md_path,
                rule="rcs.quad_tables + rcs.eq_table_q (rcs.treport2's calls) vs the published V2 md, %.0f")
