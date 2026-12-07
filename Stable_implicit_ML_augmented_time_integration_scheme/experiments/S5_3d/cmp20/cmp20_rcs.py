"""cmp20_rcs.py -- the TGC_64 V2 table's quadratic solve model through rcs.py's OWN functions (no jax): rcs imported by
hermlocked/hl_v2price.rcs() (its import side effects on the XLA memory variables restored).
  quad_tabs(table_json) -> rcs.quad_tables(T)[0]   per scheme (hermes, ark3, ark3w, ark4, rk3, rk4) f-eq tables
  priced_q(ledger, tab) -> rcs.priced_q(ledger, tab, ops_only=True)   (cost, missing keys)"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HL = os.path.join(os.path.dirname(HERE), "hermlocked")
if HL not in sys.path:
    sys.path.insert(1, HL)


def _rc():
    import hl_v2price
    return hl_v2price.rcs()


def quad_tabs(table_json):
    with open(table_json) as fh:
        T = json.load(fh)
    return _rc().quad_tables(T)[0]


def priced_q(ledger, tab):
    return _rc().priced_q(ledger, tab, ops_only=True)
