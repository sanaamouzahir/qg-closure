"""j4_sxrec.py -- solver job of TO_LANE_012 Part B: the RECORD-ONLY pieces (S-X2 recorder, S-X3 capture list).
Pure numpy; no jax at import; nothing here touches the iteration, the ledger, the counters or the timers of the scheme.

RecX(hn_inloop.Rec) -- the J2 recorder (rate_trajectories.csv, unchanged) plus, per pass of every FULL-step attempt
(the scheme's own pass_hook events, as hn_inloop / v2_rec read them; host copies of d_k, c, u only):
  update   |d_k|_S (recomputed here; its ratio to the solver's own number is kept as a check), |d_k| and max|d_k| per
           field, position of the maximum per field
  rate     q_k (the rate the stop rule read), q_d, q_D, the gate rate; lambda_k = <d_k, d_(k-1)>_S / |d_(k-1)|_S^2 in
           total and per field; cos(d_k, d_(k-1)) in total and per field
  scale    share of |d_k|^2 in the Fourier modes |m| > N/4 and |m| > N/8 (j4_common.hw_shares), per field and in total
  gate     G1 (k >= 2), G2 (a finite gate rate exists; full step), G3 (min(1, q~) > g), G4 (q~ <= 2.5), the gate rate,
           fire or not (the event's net_on)
  fire     |c|_S and per field, cos(c, d_k), |D_k|_S, the high-wavenumber shares of c
  tests    the floor threshold floor nu; the theta test's F(q) |d|, theta e_ref; the exit rule's target and predicted
           pass count (hermlocked.exit_decide, the pure function, re-evaluated on the event's numbers); decision, reason
  solves   the linear solves since the previous pass event (sch.prob_raw.solves): iterations and final residual each
  cost     the ledger increment since the previous event, by key
per attempt: step, dt, h, full / piece, |d_0|_S and per field, q_1, what the previous step did (fired / full attempt
rejected = fell back to pieces), |u^(0) - u_n|_S, passes, stop reason, class; piece attempts: h, passes, reason only.
Field sample: the attempt's fields are buffered on the host; at its end the attempt is kept if its class has room
(R fired then rejected; S2 fired, accepted, >= 2 passes after the fire; S1 fired, accepted, 1 pass after; Q1 first rate
q_1 > 1): d_j of every pass and c at the fire (float32: the fields themselves, 7 digits), u^(k) at the fire and u_n
(float64).  HERM (I1) run: the same step indices as the stencil run's sample (sample file), the same passes
(j <= fire pass + 2; j <= 3 for an attempt sampled only for q_1 > 1), u^(k) at the stencil run's fire pass.
Size report before writing; above the run's share of 20 GB (six recording runs): 10 per class, then attempts are
dropped from the end until the run is under its share (reported)."""
import json
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402

CLASSES = ("R", "S2", "S1", "Q1")
CAP, CAP_LOW = 20, 10
G_UPPER = 2.5
NOT_REACHABLE = ("final residual of a linear solve beyond what prob_raw.solves stores per solve (its keys are recorded as "
                 "they are)", "the ledger increment split INSIDE a pass (setup / solves / vector work): only the increment "
                 "between two pass events, by ledger key", "piece attempts: only scalars the piece events carry (no "
                 "per-field numbers, no fields)")


STEPCTX = {}                    # dt and u_n of the step being taken (set by wrap_step's record-only wrapper)


def wrap_step(s):
    """record only (as v2_rec.install's step wrapper): remember dt and the reference to u_n of every step"""
    if getattr(s, "_j4_step_wrapped", False):
        return s
    step0 = s.step

    def step(S, dt, tight=False):
        try:
            STEPCTX.update(dt=float(dt), un=S.get("u") if isinstance(S, dict) else None)
        except Exception:  # noqa: BLE001
            pass
        return step0(S, dt, tight=tight)
    s.step = step
    s._j4_step_wrapped = True
    return s


def _host(a):
    return None if a is None else np.asarray(a, dtype=np.float64)


def _fields(a):
    """(nf, cells) view: 5 fields for a (5, nx, ny, nz) state; one 'field' otherwise (the numpy toy)"""
    return a.reshape(a.shape[0], -1) if a.ndim == 4 else a.reshape(1, -1)


def _w2(w, nf):
    w = None if w is None else np.asarray(w, np.float64).reshape(-1)
    return (w ** 2) if (w is not None and w.size == nf) else np.ones(nf)


def ipf(a, b, w2):
    return w2 * np.einsum("fi,fi->f", _fields(a), _fields(b))


def classify(fire_k, n_pass, ok, q1):
    """the classes of an attempt ([] = none)"""
    out = []
    if fire_k is not None:
        after = n_pass - 1 - fire_k
        if not ok:
            out.append("R")
        elif after >= 2:
            out.append("S2")
        elif after == 1:
            out.append("S1")
    if q1 is not None and math.isfinite(q1) and q1 > 1.0:
        out.append("Q1")
    return out


def gate_flags(k, qg, g):
    fin = qg is not None and math.isfinite(qg)
    return dict(G1=bool(k >= 2), G2=bool(fin), G3=bool(fin and min(1.0, qg) > g), G4=bool(fin and qg <= G_UPPER))


def make_recx(Base):
    """RecX on top of hn_inloop.Rec (the class is built at run time: hn_inloop is imported by the caller, before jax)"""

    class RecX(Base):
        g = 0.5
        held = ""                                         # 'H': a held-out case (TO_LANE_015): marked in every file
        sample_from = None
        budget_bytes = 20e9 / 6.0

        def __init__(self, geom, sigma, out):
            Base.__init__(self, geom, sigma, out)
            self.x_pass, self.x_att, self.x_keep, self.x_err = [], [], [], []
            self.x = None
            self.x_led, self.x_si = None, 0
            self.x_step = {}                              # step -> dict(fired, rejected, pieces)
            self.x_cnt = {c: 0 for c in CLASSES}
            self.x_dev = 0.0
            self.x_want, self.x_fk = None, {}
            if self.sample_from:
                sj = json.load(open(self.sample_from))
                self.x_want, self.x_fk = set(sj["steps"]), sj.get("fire_k") or {}

        # ---- record-only reads of the scheme
        def _led(self, s):
            try:
                now = dict(s.led.counts)
            except Exception:  # noqa: BLE001
                return {}
            old, self.x_led = self.x_led or {}, now
            return {str(k): v - old.get(k, 0) for k, v in now.items() if v != old.get(k, 0)}

        def _solves(self, s):
            sl = getattr(s.prob_raw, "solves", None)
            if not isinstance(sl, list):
                return []
            i0 = self.x_si if self.x_si <= len(sl) else 0
            self.x_si = len(sl)
            out = []
            for r in sl[i0:]:
                out.append({k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v))
                            for k, v in r.items() if isinstance(v, (int, float, str, np.floating, np.integer)) or v is None}
                           if isinstance(r, dict) else str(r))
            return out

        def handle(self, s, ev):
            Base.handle(self, s, ev)
            try:
                self._x(s, ev)
            except Exception as ex:                      # noqa: BLE001  record only: never breaks the run
                if len(self.x_err) < 20:
                    self.x_err.append("%s: %s" % (type(ex).__name__, str(ex)[:300]))

        def _x(self, s, ev):
            e, kind = ev.get("ev"), ev.get("kind")
            if e == "begin":
                self._led(s)
                self._solves(s)
                u0 = ev.get("u0")
                self.x = dict(kind=kind, attempt=ev.get("attempt"), h=float(ev["h"]), nu=float(ev["nu"]), step=None, rows=[],
                              d=[], c=None, u_fire=None, fire_k=None, d_prev=None,
                              u0=_host(u0) if kind == "full" else None)
                return
            x = self.x
            if x is None:
                return
            if e == "pass":
                if x["step"] is None:
                    x["step"] = self.step()
                self._pass(s, x, ev)
                return
            if e == "end":
                self.x = None
                self._end(s, x, ev)

        def _pass(self, s, x, ev):
            k = int(ev["k"])
            row = dict(step=x["step"], attempt=x["attempt"], kind=x["kind"], h=x["h"], k=k, act=ev.get("act"),
                       test=ev.get("test"), q=ev.get("q"), q_d=ev.get("q_d"), q_D=ev.get("q_D"), q_gate=ev.get("q_gate"),
                       nd_solver=float(ev.get("nd_d", ev["nd"])), nD=float(ev.get("nD", ev["nd"])), nd_stop=float(ev["nd"]),
                       nu=float(ev["nu"]), net_on=bool(ev.get("net_on", False)), phi_pre=ev.get("phi_pre"))
            row["solves"] = json.dumps(self._solves(s))
            sv = json.loads(row["solves"])
            row["n_solves"] = len(sv)
            row["solve_its"] = sum(float(r.get("vcycles") or 0) for r in sv if isinstance(r, dict))
            rl = [float(r["rel_true"]) for r in sv if isinstance(r, dict) and r.get("rel_true") not in (None, "None")]
            row["solve_rel_max"] = max(rl) if rl else None
            row["ledger"] = json.dumps(self._led(s), sort_keys=True)
            if x["kind"] != "full":
                x["rows"].append(row)
                return
            d = _host(ev["d"])
            nf = _fields(d).shape[0]
            w2 = _w2(getattr(s.prob_raw, "w", None), nf)
            self.x_w = np.sqrt(w2).tolist()
            dd = ipf(d, d, w2)
            nd = math.sqrt(float(np.sum(dd)))
            row["nd"] = nd
            if row["nd_solver"] > 0:
                self.x_dev = max(self.x_dev, abs(nd / row["nd_solver"] - 1.0))
            F = _fields(d)
            am = np.argmax(np.abs(F), axis=1)
            for f in range(nf):
                row["nd_f%d" % f] = math.sqrt(float(np.sum(F[f] ** 2)))
                row["ndS_f%d" % f] = math.sqrt(float(dd[f]))
                row["max_f%d" % f] = float(np.abs(F[f, am[f]]))
                row["argmax_f%d" % f] = "|".join(str(int(i)) for i in np.unravel_index(am[f], d.shape[1:] if d.ndim == 4
                                                                                       else d.shape))
            dp = x["d_prev"]
            if dp is not None:
                pp, dpd = ipf(dp, dp, w2), ipf(d, dp, w2)
                row["lam"] = float(np.sum(dpd) / np.sum(pp))
                row["cos"] = float(np.sum(dpd) / math.sqrt(np.sum(pp) * np.sum(dd)))
                for f in range(nf):
                    row["lam_f%d" % f] = float(dpd[f] / pp[f]) if pp[f] > 0 else None
                    row["cos_f%d" % f] = float(dpd[f] / math.sqrt(pp[f] * dd[f])) if pp[f] > 0 and dd[f] > 0 else None
            if d.ndim == 4:
                w = np.sqrt(w2)
                for nm, fr in (("hw_half", 0.5), ("hw_quarter", 0.25)):
                    pf, tot = JC.hw_shares(d, w, fr)
                    row[nm] = tot
                    for f in range(nf):
                        row["%s_f%d" % (nm, f)] = float(pf[f])
            qg = ev.get("q_gate")
            row.update(gate_flags(k, qg, self.g))
            row["fire"] = row["net_on"]
            c = ev.get("c")
            if c is not None and row["net_on"]:
                c = _host(c)
                cc, cd = ipf(c, c, w2), ipf(c, d, w2)
                row["nc"] = math.sqrt(float(np.sum(cc)))
                row["cos_c_d"] = float(np.sum(cd) / math.sqrt(np.sum(cc) * np.sum(dd)))
                for f in range(nf):
                    row["nc_f%d" % f] = math.sqrt(float(cc[f]))
                if c.ndim == 4:
                    for nm, fr in (("c_hw_half", 0.5), ("c_hw_quarter", 0.25)):
                        pf, tot = JC.hw_shares(c, np.sqrt(w2), fr)
                        row[nm] = tot
                        for f in range(nf):
                            row["%s_f%d" % (nm, f)] = float(pf[f])
                if x["fire_k"] is None:
                    x.update(fire_k=k, c=np.asarray(c, np.float32), u_fire=_host(ev.get("u")))
            self._tests(s, x, row, ev)
            x["rows"].append(row)
            lim = None
            if self.x_want is not None:                  # HERM run: the stencil run's window of passes
                fk = self.x_fk.get(str(x["step"]))
                lim = (fk + 2) if fk is not None else 3
            if lim is None or k <= lim:
                x["d"].append(np.asarray(d, np.float32))
            x["d_prev"] = d
            if self.x_fk and x["u_fire"] is None and self.x_fk.get(str(x["step"])) == k:
                x["u_fire"] = _host(ev.get("u"))         # HERM run: the iterate at the stencil run's fire pass

        def _tests(self, s, x, row, ev):
            floor = float(s.o["newton_tol"])
            row["floor_nu"] = floor * row["nu"]
            er = getattr(s, "_v3_eref", {}).get(x["h"])
            th = float(getattr(s, "theta", float("nan")))
            row["e_ref"], row["theta"] = er, th
            q = ev.get("q")
            try:
                from integrators.scheme import rhem3 as R3
                from integrators.scheme import hermlocked as HL
                if q is not None:
                    row["F_q"] = float(R3.fac_g7(q))
                    row["F_q_nd"] = row["F_q"] * row["nd_stop"]
                row["theta_e_ref"] = (th * float(er)) if er is not None else None
                _, info = HL.exit_decide((None, None), int(ev["k"]), row["nd_stop"], row["nu"], q, floor, er, th,
                                         getattr(s, "r4_exit_budget", None))
                if info:
                    row.update(exit_target=info["target"], exit_passes_needed=info["passes_needed"],
                               exit_budget=info["budget"], exit_would_reject=info["acted"])
            except Exception as ex:                      # noqa: BLE001
                row["tests_note"] = "%s: %s" % (type(ex).__name__, str(ex)[:120])

        def _end(self, s, x, ev):
            st = self.x_step.setdefault(x["step"], dict(fired=False, rejected=False, pieces=0))
            prev = self.x_step.get((x["step"] - 1) if x["step"] is not None else None, {})
            ok = bool(ev.get("ok"))
            self.x_pass += x["rows"]
            a = dict(step=x["step"], attempt=x["attempt"], kind=x["kind"], h=x["h"], dt=STEPCTX.get("dt"), nu=x["nu"],
                     passes=len(x["rows"]), ok=ok, reason=ev.get("reason"), prev_fired=prev.get("fired"),
                     prev_rejected_fell_back=prev.get("rejected"), prev_pieces=prev.get("pieces"))
            if x["kind"] != "full":
                st["pieces"] += 1
                self.x_att.append(a)
                return
            r0 = x["rows"][0] if x["rows"] else {}
            q1 = x["rows"][1].get("q") if len(x["rows"]) > 1 else None
            nf = len([k for k in r0 if k.startswith("nd_f")])
            a.update(nd0=r0.get("nd"), q1=q1, fire_k=x["fire_k"], n_fires=sum(1 for r in x["rows"] if r.get("fire")),
                     **{"nd0_f%d" % f: r0.get("nd_f%d" % f) for f in range(nf)})
            un = _host(STEPCTX.get("un"))
            if un is not None and x["u0"] is not None and un.shape == x["u0"].shape:
                w2 = _w2(getattr(s.prob_raw, "w", None), _fields(un).shape[0])
                g = ipf(x["u0"] - un, x["u0"] - un, w2)
                a["n_u0_minus_un"] = math.sqrt(float(np.sum(g)))
                for f in range(len(g)):
                    a["n_u0_minus_un_f%d" % f] = math.sqrt(float(g[f]))
            cls = classify(x["fire_k"], len(x["rows"]), ok, q1)
            a["classes"] = "|".join(cls)
            st["fired"] = st["fired"] or x["fire_k"] is not None
            st["rejected"] = st["rejected"] or not ok
            keep = False
            if self.x_want is not None:                 # HERM run: the first full attempt of the sampled steps
                keep = x["step"] in self.x_want and not any(k["step"] == x["step"] for k in self.x_keep)
            else:
                for c in cls:
                    if self.x_cnt[c] < CAP:
                        keep = True
                for c in cls:
                    if keep:
                        self.x_cnt[c] += 1
            a["fields_kept"] = bool(keep)
            if keep:
                self.x_keep.append(dict(step=x["step"], attempt=x["attempt"], classes=cls, fire_k=x["fire_k"], d=x["d"],
                                        c=x["c"], u_fire=x["u_fire"], un=un, ok=ok))
            self.x_att.append(a)

        # ---- output
        def _bytes(self, keep):
            return sum(sum(v.nbytes for v in k["d"]) + sum(k[n].nbytes for n in ("c", "u_fire", "un") if k[n] is not None)
                       for k in keep)

        def dump(self, d, meta):
            Base.dump(self, d, meta)
            meta = dict(meta, heldout=self.held)
            os.makedirs(d, exist_ok=True)
            from hn_inloop import _wcsv
            if self.x_pass:
                _wcsv(os.path.join(d, "sx2_passes.csv"), [dict(meta, **r) for r in self.x_pass])
            if self.x_att:
                _wcsv(os.path.join(d, "sx2_attempts.csv"), [dict(meta, **r) for r in self.x_att])
            keep, cap = self.x_keep, CAP
            b0 = self._bytes(keep)
            if b0 > self.budget_bytes and self.x_want is None:                    # above the share: 10 per class
                cap, cnt, k2 = CAP_LOW, {c: 0 for c in CLASSES}, []
                for k in keep:
                    if any(cnt[c] < CAP_LOW for c in k["classes"]):
                        k2.append(k)
                        for c in k["classes"]:
                            cnt[c] += 1
                keep = k2
            dropped = 0
            while keep and self._bytes(keep) > self.budget_bytes:                 # still above the share: from the end
                keep = keep[:-1]
                dropped += 1
            rep = dict(meta, dropped_to_fit=dropped, attempts_buffered=len(self.x_keep), bytes_buffered=b0, attempts_written=len(keep),
                       bytes=self._bytes(keep), gb=self._bytes(keep) / 1e9, per_class_cap=cap,
                       budget_gb=self.budget_bytes / 1e9, classes={c: sum(1 for k in keep if c in k["classes"])
                                                                   for c in CLASSES},
                       rule="20 GB over six recording runs; a run above its share writes 10 per class")
            print("[j4_sxrec] SIZE REPORT (before writing): %s" % json.dumps(rep, default=str), flush=True)
            JC.wjson(os.path.join(d, "sx2_size_report.json"), rep)
            fd = os.path.join(d, "sx2_fields")
            os.makedirs(fd, exist_ok=True)
            for k in keep:
                arr = {"d_%02d" % j: v for j, v in enumerate(k["d"])}
                for n in ("c", "u_fire", "un"):
                    if k[n] is not None:
                        arr[n] = k[n]
                np.savez(os.path.join(fd, "step%05d_%s.npz" % (k["step"], k["attempt"])), step=k["step"],
                         fire_k=-1 if k["fire_k"] is None else k["fire_k"], classes="|".join(k["classes"]), ok=k["ok"], **arr)
            if self.x_want is None:
                JC.wjson(os.path.join(d, "sx2_sample.json"), dict(steps=sorted({k["step"] for k in keep}),
                                                                  fire_k={str(k["step"]): k["fire_k"] for k in keep
                                                                          if k["fire_k"] is not None},
                                                                  by_class={c: sorted(k["step"] for k in keep if c in k["classes"])
                                                                            for c in CLASSES}))
            JC.wjson(os.path.join(d, "sx2_info.json"), dict(
                meta, errors=self.x_err, passes=len(self.x_pass), attempts=len(self.x_att),
                max_rel_dev_recorder_norm_vs_solver_norm=self.x_dev, not_reachable=list(NOT_REACHABLE), gate_g=self.g,
                w=getattr(self, "x_w", None),
                sample_from=self.sample_from))
    return RecX


def fired_steps(traj_csv, n=20, max_step=None):
    """S-X3: n step indices spread evenly over the steps whose first full attempt fired in the SAME run of J2-fast"""
    import csv
    with open(traj_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    st = sorted({int(r["step"]) for r in rows if r.get("step") not in ("", None) and int(float(r["n_fires"])) >= 1
                 and (max_step is None or int(r["step"]) < max_step)})
    if len(st) <= n:
        return st
    return [st[i] for i in np.unique(np.round(np.linspace(0, len(st) - 1, n)).astype(int)).tolist()]
