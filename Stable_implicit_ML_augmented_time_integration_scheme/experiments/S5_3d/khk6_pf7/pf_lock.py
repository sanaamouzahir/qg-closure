"""pf_lock.py -- the variant "HERM lock6 + piece floor 1e-7" (Sanaa, 24 Nov: "the recalibrated results if the piece tol was
1e-7 instead of 3e-10").  NOT the lock.  ONE declared difference from hermLOCKED lock6 (integrators/scheme/hermlocked.py,
FLAGS_LOCK6, preset g10p, quintic predictor, exit rule B 19 on full steps, start_tol 3e-10, theta 0.1, pass cap 60, halving
to dt/32): the fallback-piece floor of stop rule v3, rhem3 option / floor knob 'piece_floor', 3e-10 -> 1e-7.
  Under stop rule v3 a fallback piece (rhem3._piece_v3) has no relative / estimate stop: it stops only at the plain floor
  |D_k| <= piece_floor (1 + |u^P|), read from sch.floor_knobs['piece_floor'] at every piece.  The start ramp reads
  start_tol (unchanged, 3e-10); full steps read newton_tol (unchanged, 3e-10).  A run with no fallback takes no piece, so
  it is the lock bit for bit (the identity controls of the job check exactly that).
HOW (additive, nothing on disk changes): the same instance route hermlocked.install itself uses for start_tol -- after the
lock is installed on a freshly built scheme, sch.o['piece_floor'] and sch.floor_knobs['piece_floor'] are set to 1e-7
(install_pf).  The driver hooks it by wrapping hermlocked.install IN MEMORY (patch_lock_install), so every scheme the lock
path builds gets the change right after its lock install; nof's option checks skip exactly 'piece_floor' (declare_pf_override,
the same mechanism as hl_driver.declare_lock_overrides).  At run start (in the wrapper) the scheme is asserted: lock6 flags,
preset g10p, quintic, exit rule installed with B 19, start_tol 3e-10, the lock's own piece floor 3e-10 before the change,
1e-7 after, and NO other option or floor knob differs from the lock's.  A failed assertion raises (the run dies at build).
Pure python at import (no jax, no rhem3 import until a function needs it)."""
import math

LABEL = "HERM lock6 + piece floor 1e-7"
SHORT = "herm_lock6_pf1e-7"
PIECE_FLOOR_PF = 1.0e-7
PIECE_FLOOR_LOCK = 3.0e-10
DECLARED = ("piece_floor",)               # the ONE option / floor knob this variant changes
LOCK_WANT = dict(flags_are_lock6=True, pred="quintic", exit_installed=True, budget=19, start_tol=3e-10, use_nn1=False,
                 nn1_used=False)          # = khk6_cmp kc_job.LOCK_WANT (the comparator job's herm_lock_audit rule)
STATE = dict(n_built=0, records=[], errors=[])


def _eq(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return a == b


def diff_keys(a, b):
    return sorted(k for k in set(a) | set(b) if not _eq(a.get(k), b.get(k)))


def assert_pf(sch, fk_lock, o_lock, floor=PIECE_FLOOR_PF):
    """the run-start assertion on one built scheme (lock installed, then install_pf): returns the record; raises
    AssertionError listing every violation"""
    from integrators.scheme import hermlocked as HL
    why = []
    fl = dict(getattr(sch, "hl_flags", None) or {})
    if fl != dict(HL.FLAGS_LOCK6):
        why.append("flags %s != FLAGS_LOCK6" % fl)
    o, fk = sch.o, sch.floor_knobs
    if o.get("preset") != "g10p":
        why.append("preset %r" % o.get("preset"))
    if o.get("pred") != "quintic":
        why.append("pred %r" % o.get("pred"))
    if o.get("stop_v3") != "on":
        why.append("stop_v3 %r" % o.get("stop_v3"))
    if not (getattr(sch, "r4_exit_installed", False) and getattr(sch, "r4_exit_budget", None) == 19 and
            getattr(sch, "r4_exit_act", None) is True):
        why.append("exit rule not installed with B 19 (acting)")
    if getattr(sch, "pass_net", None) is not None:
        why.append("a pass net is attached")
    if float(fk.get("start_tol")) != 3.0e-10:
        why.append("start_tol %r" % fk.get("start_tol"))
    if float(fk_lock.get("piece_floor")) != PIECE_FLOOR_LOCK:
        why.append("the lock's own piece floor %r != 3e-10" % fk_lock.get("piece_floor"))
    if float(fk.get("piece_floor")) != float(floor) or float(o.get("piece_floor")) != float(floor):
        why.append("piece_floor live %r / option %r != %g" % (fk.get("piece_floor"), o.get("piece_floor"), floor))
    dk, do = diff_keys(fk, fk_lock), diff_keys(o, o_lock)
    if dk != list(DECLARED):
        why.append("floor knobs differ from the lock in %s (allowed: %s)" % (dk, list(DECLARED)))
    if do != list(DECLARED):
        why.append("options differ from the lock in %s (allowed: %s)" % (do, list(DECLARED)))
    rec = dict(label=LABEL, ok=not why, why=why, piece_floor=float(fk.get("piece_floor")),
               piece_floor_lock=float(fk_lock.get("piece_floor")), floor_knobs_diff=dk, options_diff=do,
               floor_knobs=dict(fk), floor_knobs_lock=dict(fk_lock), flags=fl, preset=o.get("preset"),
               pred=o.get("pred"), exit_budget=getattr(sch, "r4_exit_budget", None), newton_tol=o.get("newton_tol"),
               start_tol=fk.get("start_tol"), scheme=type(sch).__name__)
    if why:
        raise AssertionError("%s: run-start assertion FAILED: %s" % (LABEL, "; ".join(why)))
    return rec


def install_pf(sch, floor=PIECE_FLOOR_PF):
    """the variant on ONE scheme that already carries the lock (hermlocked.install done): piece floor -> floor, asserted.
    Idempotent (a second call on the same instance returns its record)."""
    if getattr(sch, "pf_installed", False):
        return sch.pf_record
    fk_lock, o_lock = dict(sch.floor_knobs), dict(sch.o)
    sch.o["piece_floor"] = float(floor)
    sch.floor_knobs["piece_floor"] = float(floor)
    if isinstance(getattr(sch, "preset_record", None), dict):              # record only (as hermlocked does for pred)
        sch.preset_record = dict(sch.preset_record, pf_override={"piece_floor": float(floor)}, pf_label=LABEL)
    rec = assert_pf(sch, fk_lock, o_lock, floor)
    sch.pf_installed, sch.pf_record = True, rec
    tags = dict(getattr(sch, "hl_tags", None) or {})
    tags.update(variant=LABEL, piece_floor=float(floor), not_the_lock=True)
    sch.hl_tags = tags
    return rec


def patch_lock_install(floor=PIECE_FLOOR_PF):
    """wrap hermlocked.install in memory: lock install (unchanged), then install_pf.  hermlocked.patch_nof_core calls
    install by its module-global name, so every scheme of the run gets it.  A failed assertion is kept in STATE and raised"""
    from integrators.scheme import hermlocked as HL
    if getattr(HL.install, "_pf_wrapped", False):
        return HL
    inst0 = HL.install

    def install(sch, flags=None, allow_net=False):
        s = inst0(sch, flags, allow_net=allow_net)
        try:
            rec = install_pf(s, floor)
        except AssertionError as ex:
            STATE["errors"].append(str(ex))
            raise
        STATE["n_built"] += 1
        STATE["records"].append(rec)
        STATE["last"] = s                    # the live scheme (post-run live-settings record, record only)
        return s
    install._pf_wrapped = True
    install._pf_floor = float(floor)
    HL.install = install
    return HL


def declare_pf_override(K):
    """nof's scheme checks (preset_switches, options_equal_plain_path) skip 'piece_floor' too (the variant's ONE declared
    change); hl_driver.declare_lock_overrides later wraps this, adding the lock's own"""
    d0 = K.declared_overrides
    if getattr(d0, "_pf", False):
        return K

    def declared_overrides(arm, net):
        return set(d0(arm, net)) | set(DECLARED)
    declared_overrides._pf = True
    K.declared_overrides = declared_overrides
    return K


def audit_record(lk, pf, row):
    """the post-run audit of one variant run folder: bn_lock.json (bn_lock_run's live record) against LOCK_WANT + the
    lock6 flag set (= the comparator job's herm_lock_audit rule) and bn_pf.json / row.json floor knobs against the ONE
    declared difference.  -> (ok, why)"""
    why = [k for k, v in LOCK_WANT.items() if (lk or {}).get(k) != v]
    want_flags = dict(exit_rule=True, start_tol=True, exact_est_record=True, predictor_rational=False, no_quintic=False)
    if dict((lk or {}).get("flags") or {}) != want_flags:
        why.append("flags != FLAGS_LOCK6")
    if not (pf or {}).get("ok"):
        why.append("bn_pf.json not ok: %s" % ((pf or {}).get("why")))
    fk = (row or {}).get("floor_knobs") or {}
    if fk:
        if fk.get("piece_floor") != PIECE_FLOOR_PF:
            why.append("row.json piece_floor %r" % fk.get("piece_floor"))
        if fk.get("start_tol") != 3.0e-10 or fk.get("newton_tol") != 3.0e-10:
            why.append("row.json start_tol / newton_tol %r / %r" % (fk.get("start_tol"), fk.get("newton_tol")))
    elif (row or {}):
        why.append("row.json has no floor_knobs")
    return (not why), why
