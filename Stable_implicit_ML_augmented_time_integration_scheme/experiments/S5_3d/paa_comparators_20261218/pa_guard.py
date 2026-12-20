"""pa_guard.py -- the reference of pa_ark's growth guard (19 Dec fix, job 33655024).  PURE PYTHON (no numpy / jax).

The false positive: child_ark stopped a run as 'broke' once max|row i| > 10 x max|row i|(t 0), row by row.  On the
Lecoanet KH cases (C) the seeded rho v starts at max ~0.015, so the PHYSICAL KH growth to ~0.15 tripped it (C0 t 1.1,
C2 t 0.3, C5 t 0.1) while the states matched HERM to 4-5 digits; on the TGV cases (A) rho w is exactly 0 at t 0, so any
w at all gives an unbounded ratio.  HERM's pa_run has no growth guard.  Same class as the 24 Nov slab fix
(lecoanet_kh2d/lk_job.py DECLARED abs_guard, lk_chain.reg_cmp20: a symmetry-zero momentum row took scale 1).

The rule (GUARD_RULE): the momentum rows 1..d are ONE vector field, so they share one scale = the largest t 0 max over
them; density (row 0) and energy (row d + 1) keep their own t 0 max; every entry is floored at 1e-3 x the largest
entry.  The guard then reads growth = max_i max|U_i| / ref_i > 10, unchanged otherwise.
State layout = pa_ark's (rows on axis 0, conserved variables rho, rho u_1..rho u_d, E): n rows -> d = n - 2 momentum
rows (1-D 3, 2-D 4, 3-D 5).  pa_ark's states always carry 5 rows (the 2-D C family is a z-uniform slab with rho w)."""
import math

FLOOR_REL = 1e-3
GUARD_RULE = ("growth guard reference (pa_guard, 19 Dec): momentum rows 1..d share ONE scale = max of their t 0 maxima "
              "(a vector field; a row with t 0 max 0 or a small seeded row is never its own denominator); density and "
              "energy keep their own t 0 max; every entry floored at %g x the largest entry; growth = max_i "
              "max|U_i| / ref_i, broke if > 10 (cmp20 ABS_GROWTH)" % FLOOR_REL)


def n_momentum(n_rows):
    """number of momentum rows of a conserved state with n_rows rows (rho, rho u_1..rho u_d, E)"""
    if n_rows not in (3, 4, 5):
        raise ValueError("pa_guard: a conserved state has 3 (1-D), 4 (2-D) or 5 (3-D) rows, got %d" % n_rows)
    return n_rows - 2


def guard_ref(rowmax_t0):
    """per-row reference of the growth guard from the t 0 row maxima (list of floats, pa_ark.rowmax order)"""
    m = [float(x) for x in rowmax_t0]
    d = n_momentum(len(m))
    if not all(math.isfinite(x) and x >= 0.0 for x in m):
        raise ValueError("pa_guard: t 0 row maxima must be finite and >= 0, got %r" % (m,))
    mom = max(m[1:1 + d])
    ref = [m[0]] + [mom] * d + [m[1 + d]]
    top = max(ref)
    if not top > 0.0:
        raise ValueError("pa_guard: every t 0 row max is 0 (%r): no scale for the guard" % (m,))
    return [max(x, FLOOR_REL * top) for x in ref]


def check_guard_ref(rowmax_t0, ref):
    """the machine check (second-occurrence rule): raises AssertionError unless ref is guard_ref(rowmax_t0), every entry
    finite and >= FLOOR_REL x the largest, and no momentum row is its own denominator when its t 0 max is below the
    shared momentum scale (in particular a row with t 0 max 0)"""
    m = [float(x) for x in rowmax_t0]
    r = [float(x) for x in ref]
    d = n_momentum(len(m))
    if len(r) != len(m):
        raise AssertionError("pa_guard: ref has %d rows, the state %d" % (len(r), len(m)))
    if not all(math.isfinite(x) for x in r):
        raise AssertionError("pa_guard: non-finite guard reference %r" % (r,))
    top = max(r)
    if not (top > 0.0 and all(x >= FLOOR_REL * top * (1.0 - 1e-12) for x in r)):
        raise AssertionError("pa_guard: guard reference entry below %g x its max: %r" % (FLOOR_REL, r))
    mom = max(m[1:1 + d])
    for i in range(1, 1 + d):
        if r[i] < mom * (1.0 - 1e-12):
            raise AssertionError("pa_guard: momentum row %d used alone as its denominator (ref %r < shared scale %r; "
                                 "t 0 max %r)" % (i, r[i], mom, m[i]))
    want = guard_ref(m)
    if any(abs(a - b) > 1e-12 * max(abs(b), 1e-300) for a, b in zip(r, want)):
        raise AssertionError("pa_guard: ref %r != guard_ref(rowmax_t0) %r" % (r, want))
    return True


def growth(rowmax_now, ref):
    """max_i rowmax_now[i] / ref[i] (the guard's statistic)"""
    return max(float(a) / float(b) for a, b in zip(rowmax_now, ref))


def apply_to_meta(meta):
    """child_ark's entry: (guard_ref, changed) for a task's meta.json dict.  Computes the reference from
    meta['rowmax_t0'], runs check_guard_ref, and records guard_ref + GUARD_RULE in meta (changed = True when the caller
    must rewrite meta.json: a new run, or a run started before 19 Dec and resumed from its checkpoint).  A meta.json
    that already holds a DIFFERENT guard_ref is refused (SystemExit)"""
    gref = guard_ref(meta["rowmax_t0"])
    check_guard_ref(meta["rowmax_t0"], gref)
    if "guard_ref" in meta and [float(x) for x in meta["guard_ref"]] != gref:
        raise SystemExit("pa_guard: meta.json guard_ref %r != guard_ref(rowmax_t0) %r" % (meta["guard_ref"], gref))
    changed = meta.get("guard_ref") != gref or meta.get("guard_rule") != GUARD_RULE
    if changed:
        meta.update(guard_ref=gref, guard_rule=GUARD_RULE)
    return gref, changed
