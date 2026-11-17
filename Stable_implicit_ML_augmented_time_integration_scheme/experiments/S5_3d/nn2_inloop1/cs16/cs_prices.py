"""cs_prices.py -- ljc.prices (via cs_ltj / ltj 'prices', unchanged) with ONE key added to its table: the g7 feature
build feat[pass_channels_g7] (c3d.price_extras' own build, consts = the HERMES champion's manifest consts).  Why: nof's
in-run pricing (hfa_report.flat_run) refuses a run whose ledger holds a charge the table does not price, even an EXCLUDED
one (dry job 29392052: HERMES smoke rc 5, "excluded charges unpriced (their amount is not 0): feat[pass_channels_g7]");
the in-loop's locked tables (cost_breakeven_3d_like_1d) carry that key, ljc's table (nets = []) did not.  The key stays
EXCLUDED from every cost (feature builds are never charged); the headline cost is the V2 table (cs_table.py) anyway.
    <jax py> -B cs_prices.py --case C --price-root P          (env WP_NET_ZM: the champion's zero-mean model dir)"""
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(1, CODE)
import cs_wire  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    L = cs_wire.wire()
    import cs_case
    cs_case._peak_at_exit("prices:%s" % (argv[argv.index("--case") + 1] if "--case" in argv else "?"))
    import ljc
    man = json.load(open(os.path.join(os.environ["WP_NET_ZM"], "manifest.json")))
    consts = man.get("consts")
    jax0 = ljc._jax

    def _jax():                                     # c3d patched only after nnj + jax are up (ljc.prices' own order)
        r = jax0()
        import c3d
        if getattr(c3d.price_extras, "_cs", False):
            return r
        orig = c3d.price_extras

        def price_extras(cx, nets, models3d=()):
            extra = orig(cx, nets, models3d)
            from ml3d.g7 import features as g7f
            prob, u0, fl = cx["prob"], cx["u0"], cx["fields"]
            f0 = prob.f(u0, 0.0)
            kap0 = fl.kappa(u0)
            extra["feat[pass_channels_g7]"] = (lambda: g7f.pass_channels(f0, f0, u0, u0, kap0, fl.g, cx["dt"], fl.dx,
                                                                         consts=consts, rate=0.5, xp=prob.xp)[0])
            return extra
        price_extras._cs = True
        c3d.price_extras = price_extras
        return r
    ljc._jax = _jax
    return L.main(["prices"] + argv)


if __name__ == "__main__":
    sys.exit(main())
