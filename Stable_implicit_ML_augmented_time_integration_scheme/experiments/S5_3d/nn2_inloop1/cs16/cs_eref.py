"""cs_eref.py -- the 'Eref' arms of the conduction sweep (Sanaa 17 Nov): fallback PIECES also get the relative stop of
stop rule v3.  Installed per scheme INSTANCE (rhem3 / rhem4 / rhem5 unchanged); not installed = today's floor-only
pieces, bit for bit.

Definition (confirmed by the coordinator 17 Nov, points 1-6 of the design note):
  in a piece of size h, on pass k: floor |D_k| <= floor nu -> stop 'floor' (unchanged); from k >= 2: rho_k > 1 ->
  reject (unchanged); then NEW: F(q) |D_k| <= theta e_piece -> stop 'theta', F(q) = q / (1 - q), q = min(0.98, rho_k)
  (rhem3.fac_g7), theta = the scheme's piece_theta (0.1), e_piece = e_ref (h / dt_ref)^PIECE_EST_POWER (5).
  |D_k| / rho_k = the values the piece's floor reads (HERMES: the D-based stop, as wp16).
  e_ref = what rhem3 already computes at every fallback under g10p (piece_stop 'relative', piece_eref 'capped':
  _piece_eref -> self._fb['e_ref'], ['dt_ref'], ['e_ref_src']); none -> the piece stays floor-only.
Fallback pieces only (_sub_kind 'fallback'; the start ramp unchanged).  Hooks (instance attributes): _piece_v3 (sets the piece context: e_piece for this piece's h, counted), _v3_decide and
RHEM4's _f3_decide (a 'no decision' result in a piece context with e_piece gets the theta test).  Counters (row
v3_counters): cs_eref_pieces, cs_eref_none, cs_eref_some, cs_piece_theta; per piece stop_kind 'theta' | 'floor' in
pieces.csv (rhem3's piece_stop_cnt n_floor also counts theta stops of RHEM3 pieces: record only).
    install(sch)                         (cs_solver_eref.py does it when CS_PIECE_EREF=on)"""
import math

PIECE_EST_POWER = 5


def fac(q, qcap=0.98):
    """F(q) = q / (1 - q), q = min(qcap, q); non-finite / negative -> the cap (= rhem3.fac_g7)"""
    q = float(q)
    if not math.isfinite(q) or q < 0.0:
        q = qcap
    q = min(qcap, q)
    return q / (1.0 - q)


def e_piece_of(fb, h, power=PIECE_EST_POWER):
    """pure: e_ref (h / dt_ref)^power from the fallback context, or None"""
    er, dr = (fb or {}).get("e_ref"), (fb or {}).get("dt_ref")
    try:
        er, dr = float(er), float(dr)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(er) and er > 0.0 and math.isfinite(dr) and dr > 0.0):
        return None
    return er * (float(h) / dr) ** power


def theta_after(res, it, nd, q, e_piece, theta):
    """pure: the decision after the scheme's own (floor -> reject): a 'no decision' result gets the theta test"""
    if res != (None, None) or e_piece is None or q is None or it < 2:
        return res
    if fac(q) * float(nd) <= float(theta) * float(e_piece):
        return "stop", "theta"
    return res


def install(sch):
    if getattr(sch, "cs_eref_installed", False):
        return sch
    ctx = {"e": None, "on": False}
    for k in ("cs_eref_pieces", "cs_eref_none", "cs_eref_some", "cs_piece_theta"):
        sch.v3cnt[k] = 0
    theta = float(sch.floor_knobs["piece_theta"])
    pv3 = sch._piece_v3
    dv3 = sch._v3_decide
    f3 = getattr(sch, "_f3_decide", None)

    def _piece_v3(u0, t0, h, u, nu, G, setup, plog, pl0, pt0):
        if getattr(sch, "_sub_kind", None) != "fallback":     # the start ramp: unchanged (as rhem3's relative piece stop)
            return pv3(u0, t0, h, u, nu, G, setup, plog, pl0, pt0)
        e = e_piece_of(getattr(sch, "_fb", None), h)
        sch.v3cnt["cs_eref_pieces"] += 1
        sch.v3cnt["cs_eref_none" if e is None else "cs_eref_some"] += 1
        old = dict(ctx)
        ctx.update(e=e, on=True)
        try:
            return pv3(u0, t0, h, u, nu, G, setup, plog, pl0, pt0)
        finally:
            ctx.update(old)

    def _count(res):
        if res == ("stop", "theta"):
            sch.v3cnt["cs_piece_theta"] += 1
        return res

    def _v3_decide(it, nd, nu, q, floor, e_ref=None):
        res = dv3(it, nd, nu, q, floor, e_ref)
        if ctx["on"] and e_ref is None:
            return _count(theta_after(res, it, nd, q, ctx["e"], theta))
        return res

    sch._piece_v3 = _piece_v3
    sch._v3_decide = _v3_decide
    if f3 is not None:
        def _f3_decide(it, nds, nu, qs, floor, nd_d, ninfo, ent):
            res = f3(it, nds, nu, qs, floor, nd_d, ninfo, ent)    # plain passes go through _v3_decide above
            if ctx["on"] and ninfo is not None and ninfo.get("net_on"):
                return _count(theta_after(res, it, nds, qs, ctx["e"], theta))
            return res
        sch._f3_decide = _f3_decide
    sch.cs_eref_installed = True
    sch.cs_eref_rule = ("pieces: floor -> reject (rho > 1, k >= 2) -> F(q) |D_k| <= %g e_ref (h / dt_ref)^%d (k >= 2); "
                        "e_ref = rhem3 _piece_eref 'capped' (self._fb)" % (theta, PIECE_EST_POWER))
    return sch
