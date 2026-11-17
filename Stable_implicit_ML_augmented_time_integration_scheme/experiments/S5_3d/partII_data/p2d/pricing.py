"""p2d.pricing -- costs in f-equivalents through the PRODUCTION V2 pricing (wp_report.price_keys / fam_fits /
price_run on the wp_table / rcs component tables named in the config), the net at its MEASURED price (projection
included: the table's nn_net measured price, or the config's measured price per net key).  Wall time is never a cost.

    P = Pricer(cfg, case_name)                       the case's tables (main, rungs), agree.json
    P.price(ledger_flat, N, solves=None)            -> dict(C, C_v2, C_nn, nn_calls, missing, solve_pricing)
    flatten(ledger)                                  'comp|key' / (comp, key) / Ledger.counts -> {key: n}, the
                                                     excluded components (config pricing.exclude_components) dropped
A ledger key nn[<name>] is priced ONLY by an explicit price: pricing.net_prices.<case>.<key> (f-eq per call, measured,
projection included), else the table's own measured price when <key> is the table's nn_net key; anything else ->
'missing' and C = NA (never a guessed price)."""
import json

from .config import Refused


def flatten(ledger, exclude=()):
    out = {}
    items = ledger.items() if isinstance(ledger, dict) else getattr(ledger, "counts", {}).items()
    for k, n in items:
        if isinstance(k, tuple):
            comp, key = k
        elif isinstance(k, str) and "|" in k:
            comp, key = k.split("|", 1)
        else:
            comp, key = None, k
        if comp in exclude:
            continue
        out[key] = out.get(key, 0) + n
    return out


def diff_counts(after, before):
    out = {}
    for k, v in after.items():
        d = v - before.get(k, 0)
        if d:
            out[k] = d
    return out


class Pricer:
    def __init__(self, cfg, case_name, WR=None):
        c = cfg.case(case_name)
        pt = c.get("price_table") or {}
        for k in ("main_json",):
            if not pt.get(k):
                raise Refused("case %s: price_table.%s missing" % (case_name, k))
        self.case = case_name
        self.paths = {k: v for k, v in pt.items() if v}
        T = {}
        for tag in ("main", "rungs"):
            p = pt.get(tag + "_json")
            if p:
                with open(p, encoding="utf-8") as fh:
                    t = json.load(fh)
                if not t.get("complete"):
                    raise Refused("price table %s is not complete" % p)
                T[tag] = t
        ag = {}
        if pt.get("agree_json"):
            with open(pt["agree_json"], encoding="utf-8") as fh:
                ag = (json.load(fh) or {}).get(case_name, {})
        if WR is None:
            from . import wiring
            WR = wiring.mod(cfg, "wp_report")
        self.WR = WR
        self.T, self.ag = T, ag
        self.pr, self.nnp = WR.price_keys(T)
        self.fits = WR.fam_fits(T)
        self.exclude = tuple(cfg.get_list("pricing.exclude_components"))
        self.net_prices = dict((cfg.get("pricing.net_prices", {}) or {}).get(case_name, {}) or {})
        self.table_net_key = (T["main"].get("nn_net") or {}).get("key")
        self.method = cfg.get("pricing.solve_family_method")         # wp_report FIT_OF method key ('hermes')

    def net_price(self, key):
        if key in self.net_prices:
            return float(self.net_prices[key]), "config (measured)"
        if key == self.table_net_key:
            return float(self.nnp["measured"]), "table measured"
        return None, "no price for %s" % key

    def price(self, ledger, N, solves=None, method=None, variant=None):
        L = flatten(ledger, self.exclude)
        nn = {k: v for k, v in L.items() if str(k).startswith("nn[")}
        rest = {k: v for k, v in L.items() if k not in nn}
        c = self.WR.price_run(method or self.method, variant, int(N), rest, None, solves, self.fits, self.ag, self.pr,
                              self.nnp)
        miss = [m for m in (c.get("missing") or "").split("; ") if m]
        cnn, ncalls = 0.0, 0
        for k, n in nn.items():
            p, why = self.net_price(k)
            ncalls += int(n)
            if p is None:
                miss.append(why)
            else:
                cnn += float(n) * p
        cv2 = c.get("C_v2")                              # per-solve k when solves are given, else kbar (price_run)
        total = (cv2 + cnn) if (cv2 is not None and not miss) else None
        return dict(C=total, C_v2=cv2, C_nn=cnn, nn_calls=ncalls, missing="; ".join(miss),
                    solve_pricing=c.get("solve_pricing") if solves is not None else "kbar from the ledger")
