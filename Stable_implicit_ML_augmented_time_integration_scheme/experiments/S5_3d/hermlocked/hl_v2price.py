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


class V2Price(object):
    """price(counts) = priced_q(flat counts, the HERM V2 table, ops_only) [f-eq]; run_cost(total, start) = the headline
    cost_feq_q convention.  Not linear (the quadratic solve model reads kbar of the ledger it is given)."""
    linear = False

    def __init__(self, table_json):
        self.RC = rcs()
        with open(table_json, encoding="utf-8") as fh:
            self.T = json.load(fh)
        self.qtabs, self.qfams = self.RC.quad_tables(self.T)
        self.tab = self.qtabs["hermes"]
        self.table_json = table_json

    def missing(self, counts):
        return self.RC.priced_q(flat(counts), self.tab, ops_only=True)[1]

    def __call__(self, counts):
        c, miss = self.RC.priced_q(flat(counts), self.tab, ops_only=True)
        if miss:
            raise MissingPrice("no V2 price for %s" % miss)
        return float(c)

    def run_cost(self, total, start):
        row = dict(ledger=flat(total), ledger_start=flat(start))
        c, miss = self.RC.cost_feq_q(row, self.tab, ops=True)
        if miss:
            raise MissingPrice("no V2 price for %s" % miss)
        return float(c)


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
