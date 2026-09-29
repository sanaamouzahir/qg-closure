"""E4 L5: cost per unit simulated time, assembled from results files only (CPU; never re-measures).

Pure python.  NO jax (standard library + e4_paths + e4_plan via e4_assemble): safe on the ORCD login node.

    python e4_l5.py [--results results_staging]

Writes <store>/L5/L5_table.csv, L5_table.md, L5_inputs.json (atomic).  For every state (E2: H1 H2 B1 B2; the L4
states of setup/L4_outputs.json; L7: Q1a Q1b), grid (64, 128) and step multiple m in {1, 2, 5, 10, 20}
(h = m h_RK3(state, grid)): the wall time per step and per unit simulated time (ms per unit t = cost per step / h)
of every scheme, the ratio to RK3, and next to each number the formula, the numbers substituted, and every input
with its source (entry id / file) and a tag  measured | proxy | bound (lower) | stopped (solve row not
converged: value at the iteration cap / wall limit) | n/a.

Schemes (AGENT_A_SPEC section 2 / E4_SPEC L5; COORDINATOR decision 9):
  RK3        C = W_M9 (wall per RK3 step; E2 M9 of the lane, or the P3 run's tables/timing.json
             wall_step_s_mean_step_ge10 = E2's M9 definition), at h_RK3 only (m = 1).  Check column: 3 t_f(C).
  SBDF4      C = t_f(E) + T_b                      T_b = total wall of the M5 b_hf solve (state, grid, m)
  IMEX-RK4   C = 6 t_f(E) + 5 T_st                 T_st = M7 total Newton wall (state, grid, m) if the row exists,
                                                  else T_a = total wall of the M5 a_hf solve (= its x ms/it)
  AM4, BDF4  C = n_N (T_M6 + t_f(C))              T_M6 = total wall of the M6 <am4|bdf4>_hf solve (stable tangent);
                                                  n_N = M7 newton_its_1e-8 (state, grid, m) if measured, else 2
                                                  (bound (lower): smallest M7 count)
  (states built from archives that are not verified, e.g. TGVr_128, give n/a in every row)
  sanaa      C = 2 t_f(C) + JVP + 20 t_JG + T_b + k (JVP + 7 t_JG + t_ov)      (learned remainder NOT costed)
             A : k = L3(ii) FGMRES (fprec) outer its, inner tol 1e-10 (primary; excludes the M^-1 cost)
             A': k = L3(ii) FGMRES outer its, inner tol 1e-6  (excludes the M^-1 cost)
             B : k (JVP + 7 t_JG + t_ov) replaced by W_L3 = measured L3(ii) FGMRES 1e-10 total wall incl. the final x
             A-rp, A'-rp, B-rp: the same with the plain right-preconditioned GMRES rows (prec_*; comparison only)
             C : k = L3(i) unpreconditioned its
             D : k = direct-T4 count (M5 c_hf its) -- bound (lower), the spec's fallback when no L3 row exists
Building blocks: t_f(C) = E2 M1 f set C on, t_f(E) = E2 M1 f set E on, JVP = E2 M2 jvp_fu_stable_tangent set C
on, t_JG = E2 M2 linapply_fu set G, t_ov = E2 M8 gmres_overhead_r30 (H1_128 vector; state-independent vector
ops).  They exist for E2 states at 128^3 only: Q1 states -> H1 values (proxy); P3 states -> mean of B1 and B2
(proxy; no heater, same numerics); 64^3 -> the 128^3 value x (M9 wall per f at 64 / at 128) of the same lane
(proxy).  All hf RHS rows.  Unavailable inputs are "n/a", never 0.  Solve walls are the measured rows' total walls
(L002: never re-derived from building blocks where the solve row exists).
"""
import argparse
import csv
import glob
import io
import os
import re
from collections import OrderedDict
from datetime import datetime, timezone

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=None)
if __name__ == "__main__":
    _A = ap.parse_args()
    if _A.results:
        os.environ["E4_RESULTS_DIR"] = _A.results

import e4_paths as P  # noqa: E402
import e4_assemble as AS  # noqa: E402  (pure python; loads the E4 + E2 stores read-only)

H_MULTS = P.H_MULTS
E2_STATES = tuple(P.E2_STATES_USED)
M9_LANE = {"H1": "Q10", "H2": "Q10", "B1": "C3_mu1em6", "B2": "C3_mu1em6", "Q1a": "Q1", "Q1b": "Q1"}
AUDIT_M6 = os.path.join(P.E2_ROOT, "results", "audit_20260926", "m6_components.json")
NA = "n/a"


def inp(name, value, tag, source, unit="ms", note=None):
    d = OrderedDict(name=name, value=value, unit=unit, tag=tag if value is not None else NA, source=source)
    if note:
        d["note"] = note
    return d


def g(x):
    return AS.fmt(x) if x is not None else NA


class L5:
    def __init__(self, S=None):
        self.S = S or AS.Stores()
        self._p3 = {}
        self.missing = []

    # -------------------------------------------------------------------------------- RK3 (M9)
    def m9(self, state, grid):
        """(wall per RK3 step ms, wall per f ms, source, extra) of the state's lane at this grid."""
        info = self.S.states.get(state, {})
        if state in M9_LANE:
            lane = M9_LANE[state]
            rows = self.S.e2_by(lambda r: r.get("measurement") == "M9" and r.get("state") == lane
                                and str(r.get("grid")) == str(grid))
            if len(rows) != 1:
                return None, None, "E2 M9 lane %s N%d: %d rows" % (lane, grid, len(rows)), {}
            r = rows[0]["row"]
            cd = AS.cd_of(r)
            ok = r.get("status") == "ok"
            return (AS.num(cd.get("wall_per_step_ms_mean_ge10")) if ok else None,
                    AS.num(cd.get("wall_per_f_ms")) if ok else None, "E2 " + r["entry_id"],
                    {"gpu": cd.get("gpu"), "status": r.get("status")})
        if info.get("family") == "P3":
            return self.p3_timing(state, grid)
        return None, None, "no M9 lane for %s" % state, {}

    def p3_timing(self, state, grid):
        k = (state, grid)
        if k not in self._p3:
            run = self.S.states[state]["run"][int(grid)]
            tj = os.path.join(run, "tables", "timing.json")
            d = AS.load_json(tj) or {}
            gpus = set()
            for lg in glob.glob(os.path.join(run, "logs", "*run*.log")):
                try:
                    with open(lg, errors="replace") as fh:
                        gpus.update(re.findall(r"NVIDIA [A-Za-z0-9]+", fh.read(200000)))
                except Exception:
                    pass
            ws = AS.num(d.get("wall_step_s_mean_step_ge10"))
            ok = d.get("status") == "ok"
            self._p3[k] = (ws * 1e3 if (ws and ok) else None, (ws * 1e3 / 3.0) if (ws and ok) else None,
                           tj, {"gpu": sorted(gpus) or None, "status": d.get("status"),
                                "t_f_ms_mean_P3_timing": AS.num(d.get("t_f_ms_mean")),
                                "t_f_snapshot_t": d.get("snapshot_t"), "n_steps": d.get("n_steps")})
        return self._p3[k]

    # -------------------------------------------------------------------------------- building blocks
    BLOCKS = OrderedDict([
        ("t_f(C)", ("M1|%s|128|C|on|f|-", "E2 M1 f, set C, lanes on, 128^3")),
        ("t_f(E)", ("M1|%s|128|E|on|f|-", "E2 M1 f, set E, lanes on, 128^3")),
        ("JVP(f)", ("M2|%s|128|C|on|jvp_fu_stable_tangent|-", "E2 M2 jvp_fu stable tangent, set C on")),
        ("t_JG", ("M2|%s|128|G|on|linapply_fu|-", "E2 M2 linapply_fu, set G")),
        ("JVP_lin(E)", ("M2|%s|128|E|on|linapply_fu_stable_tangent|-", "E2 M2 linapply_fu stable tangent, set E "
                                                                         "(check 3 only)")),
        ("JVP_lin(C)", ("M2|%s|128|C|on|linapply_fu_stable_tangent|-", "E2 M2 linapply_fu stable tangent, set C "
                                                                         "(check 1 only)")),
    ])

    def e2_ms(self, eid):
        r = self.S.e2_row(eid)
        if r and r.get("status") == "ok" and AS.num(r.get("mean_ms")) is not None:
            return AS.num(r["mean_ms"])
        return None

    def block128(self, name, state):
        """(value, tag, source) of a building block at 128^3 for any state (measured / proxy rules)."""
        pat = self.BLOCKS[name][0]
        if state in E2_STATES:
            eid = pat % state
            v = self.e2_ms(eid)
            return v, "measured", "E2 " + eid
        info = self.S.states.get(state, {})
        if info.get("lane") == "Q1":
            eid = pat % "H1"
            v = self.e2_ms(eid)
            return v, "proxy", "E2 %s (Q1 state -> H1 value)" % eid
        if info.get("family") == "P3":
            e1, e2 = pat % "B1", pat % "B2"
            v1, v2 = self.e2_ms(e1), self.e2_ms(e2)
            v = (v1 + v2) / 2.0 if (v1 is not None and v2 is not None) else None
            return v, "proxy", "mean(E2 %s = %s, E2 %s = %s) (P3 state -> mean of B1, B2)" % (e1, g(v1), e2, g(v2))
        return None, NA, "no rule for %s" % state

    def grid_scale(self, state):
        """(ratio 64/128, source): M9 wall per f of the state's lane (P3: timing.json wall per step)."""
        w64 = self.m9(state, 64)
        w128 = self.m9(state, 128)
        if w64[1] is None or w128[1] is None:
            return None, "M9 wall/f 64 = %s (%s), 128 = %s (%s)" % (g(w64[1]), w64[2], g(w128[1]), w128[2])
        return w64[1] / w128[1], "M9 wall/f 64/128 = %s/%s (%s ; %s)" % (g(w64[1]), g(w128[1]), w64[2], w128[2])

    def block(self, name, state, grid):
        v, tag, src = self.block128(name, state)
        if int(grid) == 128 or v is None:
            return inp(name, v, tag, src)
        sc, ssrc = self.grid_scale(state)
        if sc is None:
            return inp(name, None, NA, "%s; 64^3 scale unavailable: %s" % (src, ssrc))
        return inp(name, v * sc, "proxy", "%s x %s" % (src, ssrc),
                   note="64^3 = 128^3 value %s x %s" % (g(v), g(sc)))

    def overhead(self, state, grid):
        eid = "M8|H1|128|-|-|gmres_overhead_r30|-"
        v = self.e2_ms(eid)
        if int(grid) == 128 or v is None:
            return inp("t_ov", v, "measured", "E2 %s (H1_128 vector ops; state-independent)" % eid)
        sc, ssrc = self.grid_scale(state)
        if sc is None:
            return inp("t_ov", None, NA, "E2 %s; 64^3 scale unavailable" % eid)
        return inp("t_ov", v * sc, "proxy", "E2 %s x %s" % (eid, ssrc), note="64^3 = %s x %s" % (g(v), g(sc)))

    # -------------------------------------------------------------------------------- solve rows
    def launch(self, state):
        return "L7" if state in P.L7_STATES else "L4"

    def row(self, kind, state, grid, m):
        """(row, entry id, 'E2'|'E4') of a measured solve row, hf RHS."""
        N = int(grid)
        if state in E2_STATES:
            ids = {"b": ("M5|%s|%d|G|on|b_hf|%s", "E2"), "a": ("M5|%s|%d|G|on|a_hf|%s", "E2"),
                   "c": ("M5|%s|%d|G|on|c_hf|%s", "E2"),
                   "am4": ("M6|%s|%d|C|on|am4_hf_stable_tangent|%s", "E2"),
                   "bdf4": ("M6|%s|%d|C|on|bdf4_hf_stable_tangent|%s", "E2"),
                   "M7": ("M7|%s|%d|G|on|newton|%s", "E2"),
                   "fprec_1e-10": ("L3|L3|%s|%d|E+G|on|fprec_1e-10_hf|%s", "E4"),
                   "fprec_1e-6": ("L3|L3|%s|%d|E+G|on|fprec_1e-6_hf|%s", "E4"),
                   "prec_1e-10": ("L3|L3|%s|%d|E+G|on|prec_1e-10_hf|%s", "E4"),
                   "prec_1e-6": ("L3|L3|%s|%d|E+G|on|prec_1e-6_hf|%s", "E4"),
                   "unprec": ("L3|L3|%s|%d|E+G|on|unprec_hf|%s", "E4")}
        else:
            L = self.launch(state)
            ids = {"b": (L + "|M5|%s|%d|G|on|b_hf|%s", "E4"), "a": (L + "|M5|%s|%d|G|on|a_hf|%s", "E4"),
                   "c": (L + "|M5|%s|%d|G|on|c_hf|%s", "E4"),
                   "am4": (L + "|M6|%s|%d|C|on|am4_hf_stable_tangent|%s", "E4"),
                   "bdf4": (L + "|M6|%s|%d|C|on|bdf4_hf_stable_tangent|%s", "E4"),
                   "M7": (None, None),
                   "fprec_1e-10": (L + "|L3|%s|%d|E+G|on|fprec_1e-10_hf|%s", "E4"),
                   "fprec_1e-6": (L + "|L3|%s|%d|E+G|on|fprec_1e-6_hf|%s", "E4"),
                   "prec_1e-10": (L + "|L3|%s|%d|E+G|on|prec_1e-10_hf|%s", "E4"),
                   "prec_1e-6": (L + "|L3|%s|%d|E+G|on|prec_1e-6_hf|%s", "E4"),
                   "unprec": (L + "|L3|%s|%d|E+G|on|unprec_hf|%s", "E4")}
        pat, store = ids[kind]
        if pat is None:
            return None, None, None
        eid = pat % (state, N, m)
        r = self.S.e2_row(eid) if store == "E2" else self.S.e4_row(eid)
        return r, eid, store

    @staticmethod
    def tag_of(r):
        st = r.get("status")
        if st == "ok":
            return "measured"
        if st in ("not_converged", "wall_limit"):
            # the value at the stop (iteration cap / wall limit); not a convergence count
            return "stopped: status %s (value at the stop)" % st
        return None

    def solve_wall(self, name, kind, state, grid, m, field="total_wall_s"):
        """Total wall (ms) of a solve row = count_detail.total_wall_s x 1e3 (M5/M6/L3 unprec) or
        total_wall_s_incl_final_x (L3 prec)."""
        r, eid, store = self.row(kind, state, grid, m)
        src = "%s %s" % (store, eid) if eid else "no row kind %s for %s" % (kind, state)
        if not r:
            return inp(name, None, NA, src + " (not recorded)")
        t = self.tag_of(r)
        v = AS.num(AS.cd_of(r).get(field))
        if t is None or v is None:
            return inp(name, None, NA, "%s (status %s)" % (src, r.get("status")))
        return inp(name, v * 1e3, t, src, note=None if t == "measured" else "wall until the solve stopped unconverged")

    def count(self, name, kind, state, grid, m, key=None):
        r, eid, store = self.row(kind, state, grid, m)
        src = "%s %s" % (store, eid) if eid else "no row kind %s for %s" % (kind, state)
        if not r:
            return inp(name, None, NA, src + " (not recorded)", unit="its")
        t = self.tag_of(r)
        v = AS.num(AS.cd_of(r).get(key)) if key else AS.num(r.get("count"))
        if t is None or v is None:
            return inp(name, None, NA, "%s (status %s)" % (src, r.get("status")), unit="its")
        return inp(name, v, t, src + ("" if not key else " count_detail.%s" % key), unit="its")

    # -------------------------------------------------------------------------------- one (state, grid)
    def state_grid(self, state, grid):
        out = []
        h0 = self.S.h_rk3(state, grid)
        meta_src = P.state_files(state, grid)["meta"] if state in self.S.states else None
        mt = self.S.meta(state, grid) or {}
        if self.S.states.get(state, {}).get("source") == "archive" and mt.get("verified") is not True:
            # excluded state (not built or not verified, e.g. TGVr_128): every row of it is n/a
            h0 = None
            meta_src = "%s (state not verified: verified=%s) -> all rows n/a" % (meta_src, mt.get("verified"))
        H = inp("h_RK3", h0, "measured", meta_src, unit="t")
        tfC, tfE = self.block("t_f(C)", state, grid), self.block("t_f(E)", state, grid)
        jvp, tjg, tov = self.block("JVP(f)", state, grid), self.block("t_JG", state, grid), self.overhead(state, grid)
        w, wf, wsrc, wx = self.m9(state, grid)
        W = inp("W_M9", w, "measured", wsrc, note="wall per RK3 step (E2 M9 definition, steps >= 10); GPU %s"
                % (wx.get("gpu"),))
        rk3_t = (w / h0) if (w is not None and h0) else None
        chk = (3 * tfC["value"] / h0) if (tfC["value"] is not None and h0) else None
        out.append(self._res(state, grid, 1, h0, "RK3", "-", w, rk3_t, rk3_t,
                             "C = W_M9; ms/t = C / h_RK3 (m = 1 only)",
                             "C = %s ms; /h %s = %s ms/t" % (g(w), g(h0), g(rk3_t)), [W, H],
                             extra={"check_3tf_over_h": chk, "check_formula": "3 t_f(C) / h_RK3 = 3 x %s / %s = %s"
                                    % (g(tfC["value"]), g(h0), g(chk)), "check_inputs": [tfC]}))
        for m in H_MULTS:
            h = m * h0 if h0 else None
            Tb = self.solve_wall("T_b", "b", state, grid, m)
            Ta = self.solve_wall("T_a", "a", state, grid, m)
            # SBDF4
            c = self._sum([(1, tfE), (1, Tb)])
            out.append(self._res(state, grid, m, h, "SBDF4", "-", c, *self._pt(c, h, rk3_t),
                                 "C = t_f(E) + T_b(M5 b_hf)", "C = %s + %s = %s ms" % (g(tfE["value"]), g(Tb["value"]),
                                                                                         g(c)), [tfE, Tb, H]))
            # IMEX-RK4
            m7r, m7id, _ = self.row("M7", state, grid, m)
            if m7r is not None and AS.num(m7r.get("mean_ms")) is not None:
                st = m7r.get("status")
                Tst = inp("T_st", AS.num(m7r["mean_ms"]), "measured" if st == "ok" else "measured (status %s)" % st,
                          "E2 " + m7id, note="M7 total Newton wall (ms)")
                src_desc = "M7"
            else:
                Tst = dict(Ta, name="T_st", note="M7 absent: its(a_hf) x ms/it(a_hf) = total wall of M5 a_hf")
                if Tst["value"] is not None and Tst["tag"] == "measured":
                    Tst["tag"] = "measured (M5 a_hf linear solve standing in for the Newton stage solve)"
                src_desc = "M5 a_hf"
            c = self._sum([(6, tfE), (5, Tst)])
            out.append(self._res(state, grid, m, h, "IMEX-RK4", "-", c, *self._pt(c, h, rk3_t),
                                 "C = 6 t_f(E) + 5 T_st (T_st = %s)" % src_desc,
                                 "C = 6 x %s + 5 x %s = %s ms" % (g(tfE["value"]), g(Tst["value"]), g(c)),
                                 [tfE, Tst, H]))
            # AM4, BDF4
            if m7r is not None and AS.num(AS.cd_of(m7r).get("newton_its_1e-8")) is not None:
                nN = inp("n_N", AS.num(AS.cd_of(m7r)["newton_its_1e-8"]), "measured",
                         "E2 %s count_detail.newton_its_1e-8" % m7id, unit="its")
            else:
                nN = inp("n_N", 2.0, "bound (lower): smallest M7 count", "E2 M7 rows (min newton_its_1e-8 = 2)",
                         unit="its")
            for sch, kind in (("AM4", "am4"), ("BDF4", "bdf4")):
                T6 = self.solve_wall("T_M6", kind, state, grid, m)
                c = None
                if None not in (nN["value"], T6["value"], tfC["value"]):
                    c = nN["value"] * (T6["value"] + tfC["value"])
                out.append(self._res(state, grid, m, h, sch, "-", c, *self._pt(c, h, rk3_t),
                                     "C = n_N x (T_M6(%s_hf) + t_f(C))" % kind,
                                     "C = %s x (%s + %s) = %s ms" % (g(nN["value"]), g(T6["value"]),
                                                                     g(tfC["value"]), g(c)), [nN, T6, tfC, H]))
            # sanaa_scheme
            fixed_terms = [(2, tfC), (1, jvp), (20, tjg), (1, Tb)]
            fixed = self._sum(fixed_terms)
            per_it = self._sum([(1, jvp), (7, tjg), (1, tov)])
            fixed_s = "2 x %s + %s + 20 x %s + %s" % (g(tfC["value"]), g(jvp["value"]), g(tjg["value"]),
                                                     g(Tb["value"]))
            per_s = "(%s + 7 x %s + %s)" % (g(jvp["value"]), g(tjg["value"]), g(tov["value"]))
            ks = [("A", self.count("k", "fprec_1e-10", state, grid, m), "k = L3(ii) FGMRES outer its, inner tol "
                   "1e-10 (primary); excludes the M^-1 cost"),
                  ("A'", self.count("k", "fprec_1e-6", state, grid, m), "k = L3(ii) FGMRES outer its, inner tol 1e-6; "
                   "excludes the M^-1 cost"),
                  ("A-rp", self.count("k", "prec_1e-10", state, grid, m), "comparison: k = L3(ii) plain right-prec "
                   "GMRES outer its, inner tol 1e-10; excludes the M^-1 cost"),
                  ("A'-rp", self.count("k", "prec_1e-6", state, grid, m), "comparison: k = L3(ii) plain right-prec "
                   "GMRES outer its, inner tol 1e-6; excludes the M^-1 cost"),
                  ("C", self.count("k", "unprec", state, grid, m), "k = L3(i) unpreconditioned its"),
                  ("D", self.count("k", "c", state, grid, m), "k = direct-T4 count (M5 c_hf its), bound (lower)")]
            for var, K, what in ks:
                if var == "D" and K["value"] is not None:
                    K["tag"] = "bound (lower): direct-T4 count" + ("" if K["tag"] == "measured" else "; " + K["tag"])
                c = None
                if None not in (fixed, per_it, K["value"]):
                    c = fixed + K["value"] * per_it
                out.append(self._res(state, grid, m, h, "sanaa", var, c, *self._pt(c, h, rk3_t),
                                     "C = 2 t_f(C) + JVP + 20 t_JG + T_b + k (JVP + 7 t_JG + t_ov); %s; learned "
                                     "remainder not costed" % what,
                                     "C = %s + %s x %s = %s ms" % (fixed_s, g(K["value"]), per_s, g(c)),
                                     [tfC, jvp, tjg, Tb, K, tov, H]))
            for var, kind, what in (("B", "fprec_1e-10", "FGMRES (primary)"),
                                    ("B-rp", "prec_1e-10", "plain right-prec GMRES (comparison)")):
                WL3 = self.solve_wall("W_L3", kind, state, grid, m, field="total_wall_s_incl_final_x")
                c = None if (fixed is None or WL3["value"] is None) else fixed + WL3["value"]
                out.append(self._res(state, grid, m, h, "sanaa", var, c, *self._pt(c, h, rk3_t),
                                     "C = 2 t_f(C) + JVP + 20 t_JG + T_b + W_L3 (measured L3(ii) %s 1e-10 total wall "
                                     "incl. inner solves and the final x); learned remainder not costed" % what,
                                     "C = %s + %s = %s ms" % (fixed_s, g(WL3["value"]), g(c)),
                                     [tfC, jvp, tjg, Tb, WL3, H]))
        return out

    @staticmethod
    def _sum(terms):
        s = 0.0
        for k, i in terms:
            if i["value"] is None:
                return None
            s += k * i["value"]
        return s

    @staticmethod
    def _pt(c, h, rk3_t):
        if c is None or not h:
            return None, None
        pt = c / h
        return pt, (pt / rk3_t if rk3_t else None)

    def _res(self, state, grid, m, h, scheme, var, c, pt, ratio_or_rk3, formula, numeric, inputs, extra=None):
        if scheme == "RK3":
            ratio = 1.0 if pt is not None else None
        else:
            ratio = ratio_or_rk3
        tags = sorted({i["tag"] for i in inputs})
        r = OrderedDict(state=state, grid=int(grid), m=m, h=h, scheme=scheme, variant=var, cost_step_ms=c,
                        ms_per_unit_t=pt, ratio_to_RK3=ratio, tags=tags, formula=formula,
                        numeric=numeric + ("; ms/t = C / h = %s / %s = %s" % (g(c), g(h), g(pt))
                                           if scheme != "RK3" else ""), inputs=inputs)
        if extra:
            r.update(extra)
        return r

    # -------------------------------------------------------------------------------- checks (L003)
    def checks(self):
        C = OrderedDict()
        # (1) E2 M6 ms/it vs 1 JVP-apply + overhead
        tov = self.e2_ms("M8|H1|128|-|-|gmres_overhead_r30|-")
        aud = AS.load_json(AUDIT_M6) or {}
        rows = []
        for s in E2_STATES:
            lin = self.e2_ms(self.BLOCKS["JVP_lin(C)"][0] % s)
            jv = self.e2_ms(self.BLOCKS["JVP(f)"][0] % s)
            for kind in ("am4", "bdf4"):
                for rhs in ("hf", "rand"):
                    for m in H_MULTS:
                        eid = "M6|%s|128|C|on|%s_%s_stable_tangent|%s" % (s, kind, rhs, m)
                        r = self.S.e2_row(eid)
                        if not r:
                            continue
                        mpi = AS.num(r.get("mean_ms"))
                        rows.append(OrderedDict(entry_id=eid, status=r.get("status"), its=r.get("count"),
                                                ms_per_it=mpi, linapply_C=lin, jvp_C=jv, t_ov=tov,
                                                ratio_to_linapply_plus_ov=(mpi / (lin + tov)) if (mpi and lin and tov)
                                                else None,
                                                ratio_to_jvp_plus_ov=(mpi / (jv + tov)) if (mpi and jv and tov)
                                                else None))
        C["1_M6_ms_per_it_vs_apply_plus_overhead"] = {
            "definition": "E2 M6 mean_ms (wall per GMRES iteration, 128^3) / (M2 linapply_fu_stable_tangent set C "
                          "on + M8 r30) and / (M2 jvp_fu_stable_tangent set C on + M8 r30)",
            "audit_A1": {"source": AUDIT_M6, "state": aud.get("state"),
                         "apply_J_ms": (aud.get("apply_J") or {}).get("mean_ms"),
                         "apply_am4_op_ms": (aud.get("apply_am4_op") or {}).get("mean_ms"),
                         "gmres_rerun_ms_per_it": (aud.get("gmres_rerun") or {}).get("wall_per_iteration_ms"),
                         "gmres_rerun_tail_ms": (aud.get("gmres_rerun") or {}).get("tail_ms"),
                         "steady_cycle_ms_E2_report": "173.8 + 10.7 = 184.5 (E2 report A1)"},
            "rows": rows,
            "range_ratio_to_linapply_plus_ov": _rng([r["ratio_to_linapply_plus_ov"] for r in rows]),
            "range_ratio_to_jvp_plus_ov": _rng([r["ratio_to_jvp_plus_ov"] for r in rows]),
            "note": "every M6/L3 solve at 128^3 applies the linearize route (E2 audit A1); the sanaa formula uses "
                    "JVP(f) = the jvp route (spec). Reported, not fixed."}
        # (2) 3 t_f vs M9 wall per step per lane at 128
        rows = []
        for s in list(E2_STATES) + ["Q1a"] + [x for x in P.l4_state_order()]:
            if s not in self.S.states:
                continue
            tf, tag, src = self.block128("t_f(C)", s)
            w, wf, wsrc, wx = self.m9(s, 128)
            rows.append(OrderedDict(state=s, lane=M9_LANE.get(s, self.S.states[s].get("lane")), t_f_C=tf,
                                    t_f_tag=tag, t_f_source=src, three_t_f=(3 * tf) if tf else None, M9_wall_step=w,
                                    M9_source=wsrc, ratio_M9_over_3tf=(w / (3 * tf)) if (w and tf) else None,
                                    P3_timing_t_f=wx.get("t_f_ms_mean_P3_timing"),
                                    ratio_M9_over_3tf_P3own=(w / (3 * wx["t_f_ms_mean_P3_timing"]))
                                    if (w and wx.get("t_f_ms_mean_P3_timing")) else None, gpu=wx.get("gpu")))
        C["2_3tf_vs_M9_wall_per_step_128"] = {
            "definition": "M9 wall per RK3 step / (3 t_f(C)) at 128^3, per lane (t_f proxy rules as in the table); "
                          "for P3 lanes also against the P3 run's own timing.json t_f_ms_mean",
            "rows": rows}
        # (3) L3(i) ms/it vs [JVP(f) + 7 t_JG + overhead] (and with the M2 linearize-apply of set E)
        rows = []
        for s in E2_STATES:
            jv = self.e2_ms(self.BLOCKS["JVP(f)"][0] % s)
            le = self.e2_ms(self.BLOCKS["JVP_lin(E)"][0] % s)
            tj = self.e2_ms(self.BLOCKS["t_JG"][0] % s)
            for rhs in ("hf", "rand"):
                for m in H_MULTS:
                    eid = "L3|L3|%s|128|E+G|on|unprec_%s|%s" % (s, rhs, m)
                    r = self.S.e4_row(eid)
                    if not r:
                        continue
                    mpi = AS.num(r.get("mean_ms"))
                    b1 = (jv + 7 * tj + tov) if None not in (jv, tj, tov) else None
                    b2 = (le + 7 * tj + tov) if None not in (le, tj, tov) else None
                    rows.append(OrderedDict(entry_id=eid, status=r.get("status"), its=r.get("count"), ms_per_it=mpi,
                                            jvp_C=jv, linapply_E=le, t_JG=tj, t_ov=tov, blocks_jvp=b1,
                                            blocks_linE=b2, ratio_to_blocks_jvp=(mpi / b1) if (mpi and b1) else None,
                                            ratio_to_blocks_linE=(mpi / b2) if (mpi and b2) else None,
                                            op_route_E=AS.op_route((self.S.e4.get(eid) or {}).get("extra"))))
        C["3_L3i_ms_per_it_vs_blocks"] = {
            "definition": "L3(i) mean_ms (wall per outer iteration, 128^3) / [JVP(f) + 7 t_JG + t_ov] and / "
                          "[M2 linapply_fu_stable_tangent set E + 7 t_JG + t_ov]",
            "rows": rows,
            "range_ratio_to_blocks_jvp": _rng([r["ratio_to_blocks_jvp"] for r in rows]),
            "range_ratio_to_blocks_linE": _rng([r["ratio_to_blocks_linE"] for r in rows])}
        return C

    def states(self):
        return list(E2_STATES) + [s for s in P.l4_state_order()] + list(P.L7_STATES)


def short_tags(tags):
    """Summary-cell tag codes for inputs that are not plainly measured: P proxy, B bound (lower), S measured with a
    status note (M7 not_converged / M5 a_hf standing in for the Newton stage), X solve stopped unconverged (value at
    the iteration cap / wall limit), n/a."""
    c = []
    for x in tags:
        k = ("P" if x == "proxy" else "B" if x.startswith("bound") else "S" if x.startswith("measured (")
             else "X" if x.startswith("stopped") else None if x == "measured" else x)
        if k and k not in c:
            c.append(k)
    return (" [%s]" % ",".join(c)) if c else ""


def _rng(v):
    v = [x for x in v if x is not None]
    return [min(v), max(v)] if v else None


COLS = ["state", "grid", "m", "h", "scheme", "variant", "cost_step_ms", "ms_per_unit_t", "ratio_to_RK3", "tags",
        "formula", "numeric", "inputs"]


def inputs_str(ins):
    return "; ".join("%s = %s %s [%s] (%s)%s" % (i["name"], g(i["value"]), i.get("unit", ""), i["tag"], i["source"],
                                                  (" {%s}" % i["note"]) if i.get("note") else "") for i in ins)


def build(S=None):
    X = L5(S)
    res = []
    for s in X.states():
        for n in P.GRIDS:
            res += X.state_grid(s, n)
    chk = X.checks()
    return res, chk, X


def write(res, chk):
    d = os.path.join(P.RESULTS_DIR, "L5")
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLS)
    for r in res:
        w.writerow([AS.csv_cell(r[c]) if c not in ("tags", "inputs") else
                    ("; ".join(r[c]) if c == "tags" else inputs_str(r[c])) for c in COLS])
    AS.write_atomic(os.path.join(d, "L5_table.csv"), buf.getvalue())
    AS.write_json(os.path.join(d, "L5_inputs.json"), {"assembled_utc": stamp, "results_dir": P.RESULTS_DIR,
                                                       "doc": __doc__, "rows": res, "checks": chk})
    AS.write_atomic(os.path.join(d, "L5_table.md"), md(res, chk, stamp))


SCHEME_COLS = [("RK3", "-"), ("SBDF4", "-"), ("IMEX-RK4", "-"), ("AM4", "-"), ("BDF4", "-"), ("sanaa", "A"),
               ("sanaa", "A'"), ("sanaa", "B"), ("sanaa", "C"), ("sanaa", "D"), ("sanaa", "A-rp"), ("sanaa", "A'-rp"),
               ("sanaa", "B-rp")]


def md(res, chk, stamp):
    out = ["# E4 L5: cost per unit simulated time (assembled from results files)", "",
           "Assembled %s from `%s`. Tags: measured | proxy | bound (lower) | n/a. The sanaa_scheme learned remainder "
           "is not costed. Formulas and building-block rules: docstring of code/e4_l5.py (also in L5_inputs.json)."
           % (stamp, P.RESULTS_NAME), "",
           "## Summary: ms per unit t (ratio to RK3)", ""]
    idx = OrderedDict()
    for r in res:
        idx[(r["state"], r["grid"], r["m"], r["scheme"], r["variant"])] = r
    hdr = ["state", "N", "m", "h"] + ["%s%s" % (s, "" if v == "-" else " " + v) for s, v in SCHEME_COLS]
    rows = []
    keys = OrderedDict(((r["state"], r["grid"], r["m"]), r["h"]) for r in res if r["scheme"] != "RK3")
    for (s, n, m), h in keys.items():
        cells = []
        for sch, v in SCHEME_COLS:
            r = idx.get((s, n, 1 if sch == "RK3" else m, sch, v))
            if not r or r["ms_per_unit_t"] is None:
                cells.append(NA)
            else:
                t = short_tags(r["tags"])
                cells.append("%s (%s)%s" % (g(r["ms_per_unit_t"]), g(r["ratio_to_RK3"]), t))
        rows.append([s, n, m, h] + cells)
    out += [AS.md_table(hdr, rows), "",
            "Cell = ms per unit t (ratio to RK3); [..] = input tags other than measured (P proxy, B bound (lower), S "
            "measured with a status note, X solve stopped unconverged (value at the stop); see the detailed rows). RK3 runs at h_RK3 only (m = 1 value repeated).", "",
            "## Every number with its formula and inputs", ""]
    hc = ["state", "N", "m", "scheme", "var", "C ms/step", "ms/t", "/RK3", "tags", "formula", "numbers", "inputs"]
    out.append(AS.md_table(hc, [[r["state"], r["grid"], r["m"], r["scheme"], r["variant"], r["cost_step_ms"],
                                 r["ms_per_unit_t"], r["ratio_to_RK3"], ", ".join(r["tags"]), r["formula"],
                                 r["numeric"], inputs_str(r["inputs"])] for r in res]))
    out += ["", "RK3 check column (3 t_f(C) / h_RK3, ms per unit t):", ""]
    out.append(AS.md_table(["state", "N", "RK3 W_M9/h", "3 t_f/h", "ratio", "check formula"],
                           [[r["state"], r["grid"], r["ms_per_unit_t"], r.get("check_3tf_over_h"),
                             (r["ms_per_unit_t"] / r["check_3tf_over_h"]) if (r["ms_per_unit_t"] and
                                                                               r.get("check_3tf_over_h")) else None,
                             r.get("check_formula")] for r in res if r["scheme"] == "RK3"]))
    out += ["", "## Consistency checks (L003; reported, not fixed)", ""]
    c1 = chk["1_M6_ms_per_it_vs_apply_plus_overhead"]
    out += ["(1) %s. Range vs linapply + t_ov: %s; vs jvp + t_ov: %s. E2 audit A1 (%s): apply J %s ms, am4 op %s ms, "
            "rerun ms/it %s, tail %s; %s. %s" % (c1["definition"], g(c1["range_ratio_to_linapply_plus_ov"]),
                                                 g(c1["range_ratio_to_jvp_plus_ov"]), c1["audit_A1"]["state"],
                                                 g(c1["audit_A1"]["apply_J_ms"]), g(c1["audit_A1"]["apply_am4_op_ms"]),
                                                 g(c1["audit_A1"]["gmres_rerun_ms_per_it"]),
                                                 g(c1["audit_A1"]["gmres_rerun_tail_ms"]),
                                                 c1["audit_A1"]["steady_cycle_ms_E2_report"], c1["note"]), ""]
    out.append(AS.md_table(["entry", "status", "its", "ms/it", "linapply C", "jvp C", "t_ov", "/(lin+ov)",
                            "/(jvp+ov)"],
                           [[r["entry_id"], r["status"], r["its"], r["ms_per_it"], r["linapply_C"], r["jvp_C"],
                             r["t_ov"], r["ratio_to_linapply_plus_ov"], r["ratio_to_jvp_plus_ov"]] for r in c1["rows"]]))
    c2 = chk["2_3tf_vs_M9_wall_per_step_128"]
    out += ["", "(2) %s." % c2["definition"], ""]
    out.append(AS.md_table(["state", "lane", "t_f(C)", "tag", "3 t_f", "M9 wall/step", "M9/(3 t_f)", "P3 own t_f",
                            "M9/(3 t_f P3 own)", "GPU", "t_f source", "M9 source"],
                           [[r["state"], r["lane"], r["t_f_C"], r["t_f_tag"], r["three_t_f"], r["M9_wall_step"],
                             r["ratio_M9_over_3tf"], r["P3_timing_t_f"], r["ratio_M9_over_3tf_P3own"], r["gpu"],
                             r["t_f_source"], r["M9_source"]] for r in c2["rows"]]))
    c3 = chk["3_L3i_ms_per_it_vs_blocks"]
    out += ["", "(3) %s. Range vs jvp blocks: %s; vs linapply-E blocks: %s." % (
        c3["definition"], g(c3["range_ratio_to_blocks_jvp"]), g(c3["range_ratio_to_blocks_linE"])), ""]
    out.append(AS.md_table(["entry", "status", "its", "ms/it", "JVP(f)", "linapply E", "t_JG", "t_ov",
                            "blocks (jvp)", "blocks (lin E)", "ratio jvp", "ratio lin E", "route E"],
                           [[r["entry_id"], r["status"], r["its"], r["ms_per_it"], r["jvp_C"], r["linapply_E"],
                             r["t_JG"], r["t_ov"], r["blocks_jvp"], r["blocks_linE"], r["ratio_to_blocks_jvp"],
                             r["ratio_to_blocks_linE"], r["op_route_E"]] for r in c3["rows"]]))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    R, CH, _X = build()
    write(R, CH)
    n_na = sum(1 for r in R if r["ms_per_unit_t"] is None)
    print("== e4_l5: %d rows (%d n/a) -> %s" % (len(R), n_na, os.path.join(P.RESULTS_DIR, "L5")), flush=True)
