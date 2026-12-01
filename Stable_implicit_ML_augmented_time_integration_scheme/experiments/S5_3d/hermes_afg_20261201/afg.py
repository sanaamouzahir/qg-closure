"""afg.py -- job AFG (TO_LANE_038, 1 Dec 2026): the states AFTER A FIRE, made from the stored steps of arm A, no march.
New file; no existing file is edited.  Imported as they are: v2_train.case_scheme, v2_ops3d.Ops3D, v2_unroll
(scheme_constants, phi_forward, pass_inputs, g7_q_in, device_peak_bytes), t2_core (RAW_META, split_of, nrm, mean_floor,
write_csv, load_scalars), t2_prep (PREP_COLS, W_TOL, load_cfg), j4_cf (load_fits, cols, scales, apply_direct, _ne_check,
NE_TOL), j4_common (role_of, set_of, is_sealed), j4_drv (host_cap, card, ncpu, CARD_USE, MEM_HEADROOM), v2_job.env_of.

One record = one stored first gate-open record (case, rung, n, pass k) of Test 2's run_2 (2,757 of seven cases):
  from its record file  u_k, d_tight_k (the residual t2_prep puts in the channels), d_dep_k (the twin's own update),
                        d_(k-1) (= the record's d_prev);   from its step file  S (history), h, dt, u*, w, u_n = S_u
  fire   x = t2_prep's channels of (d_tight_k, d_(k-1), u_k); c = the corrector on x (j4_cf.apply_direct, j4_cf.scales)
         e_k = u* - u_k - d_tight_k;  r at the fire = |e_k - c|_S / |e_k|_S
         u_(k+1) = u_k + d_upd + c,   d_upd = d_dep_k (--update dep, default: the twin's own update, the one check (a)
         is defined against) or d_tight_k (--update tight)
  j = 1  d_(k+1) = Phi(u_(k+1)) - u_(k+1) (v2_unroll.phi_forward on the stored S, tight)
         record 'after1': u = u_(k+1), d = d_(k+1), d_prev = d_upd, D_prev = d_upd + c; target e = u* - u_(k+1) - d_(k+1)
  j = 2  u_(k+2) = u_(k+1) + d_(k+1); d_(k+2) = Phi(u_(k+2)) - u_(k+2)
         record 'after2': u = u_(k+2), d = d_(k+2), d_prev = D_prev = d_(k+1); target e = u* - u_(k+2) - d_(k+2)
  channels of an after record: v2_unroll.pass_inputs with t2_core.RAW_META (t2_prep.one_record's call), pass index k + j,
         q_in = g7_q_in(k + j, 1.0, q_gate, prev_net) with q_gate as v2_unroll.forward forms it: after a fire (j = 1)
         |d - d_prev + D_prev|_S / |D_prev|_S, prev_net True; at j = 2 |d|_S / |D_prev|_S, prev_net False.
  stored: x19 float32 (channels 0..18), t = e / max|d| per field float64 -- Test 2's memmap layout, one folder per stage
         (NIGHT/afg/after1, NIGHT/afg/after2: x19_<fit|held>.npy, t_<fit|held>.npy, index.csv, plan.json, prep/<case>.csv).
Scalars for ALL records (report/afg_scalars.csv); arrays only for the selected ones: per (case, rung), by rank in n,
after2 at rank 0, 2, 4, ..., after1 at rank 0, 8, 16, ...

Commands (python afg.py <cmd> --night NIGHT [--sub afg]):
  dry     the plan, the counts, the bytes, the size check, the smoke rungs; NOTHING is written
  plan    the same, then (only if the size check passes) the memmaps are created empty and the plan is written
  case    (GPU child, one per case) --case C [--smoke-rung N]: the scheme FIRST (before jax), then every rung without a
          done marker; the smoke rung first, then it waits for done/smoke_go.json
  report  merges the per-rung parts, checks a / b / c, tables d / e, AFG_REPORT.md, done/DONE
  all     plan -> smoke (one S-X3 rung of TGVk0p2_64 and one of KHr_64; a failed check stops the job, exit 5) -> every
          other (case, rung) -> report.  Requeue-safe: a rung with done/gen/<case>_N<rung>.json is skipped; the memmaps are
          never recreated (opened r+; the rows are fixed by the plan).
Exit codes: 0 done; 2 an input is missing or differs; 4 a child failed; 5 a gating check failed; 7 size refusal.

AFG2 addition (TO_LANE_040 section 3, 1 Dec 2026): SCALARS only, appended to the scalars csv after the base columns
(AFG2_FIXED + per scoring stencil); nothing the base job writes into the memmaps, the index / plan / prep files changes.
  qD_fire = |d_upd + c|_S / |d_(k-1)|_S;  qD_j2 = |d_(k+2) + c_2|_S / |d_(k+1)|_S (c_2 = the applied corrector at the
  j = 2 state);  qD_oracle_* = the same with the exact correction e (|u* - u|_S on top);  for every scoring stencil s
  (--score; default LIN5, LIN4b, D-L4first of NIGHT/j4a/cf/W and LINa = the ladder's fit a, converted by the plan into
  NIGHT/afg/W/LINa.npz): r_<s>_fire, r_<s>_j2, qD_<s>_j2, nc_<s>_j2, on the states made by the APPLIED corrector;
  exit_rej_*_j2 / v3_*_j2: integrators/scheme/hermlocked.exit_decide (pure) at the second-fire pass it = k + 2, budget
  19, on rhem3's own decision (RHEM3._v3_decide);  nu_dev: 1 + |u0|_S (t2_core.nrm) against the step file's nu.
  report/afg_table_f.csv.  --rungs CASE:N,N ... keeps those (case, rung) only;  --no-arrays: scalars only (no memmap,
  no stage folder, no c = 0 path, no smoke; checks a and c NOT APPLICABLE);  --rec-csv none: check b NOT APPLICABLE."""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
J4 = os.path.join(S5, "hermes_j4_20261130")
T2 = os.path.join(S5, "test2_net_first_gate_20261125")
V2 = os.path.join(S5, "v2_trainer_20261122")
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
for _d in (J4, T2, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import j4_common as JC  # noqa: E402  (numpy only)
import j4_cf as CF  # noqa: E402  (numpy only)
import t2_core as C  # noqa: E402  (numpy only)

TG = JC.TG
PY = sys.executable
SCR = "/orcd/scratch/orcd/010/sanaamz"
STAGES = ("after1", "after2")
EVERY = dict(after1=8, after2=2)                 # TO_LANE_038 section 3: rank 0, 8, 16 ... / rank 0, 2, 4 ...
SPLITS = ("fit", "held")
MAX_BYTES = 55e9                                 # section 3: at most 55 GB in all
FREE_AFTER = 50e9                                # section 3: (free - 55 GB) >= 50 GB
REC_BYTES_PER_CELL = 19 * 4 + 5 * 8              # x19 float32 + t float64 (30.4 MB per record on 64^3)
SX3 = (("TGVk0p2_64", (156, 165, 175)), ("KHr_64", (215, 226, 246)))     # j4_sx.RUNGS (the six S-X3 rungs)
SX3_REF = dict(fire=0.165, j1=4.37, j2=0.34)     # TO_LANE_038 section 1 (ladder stencil, marched; S-X3)
TOL_A, TOL_B = 1e-10, 1e-6                       # section 4 a, b;  c: j4_cf.NE_TOL (1e-8)
CH_TOL = 1e-9                                    # t2_prep.CHK_TOL (raw constants against the stored ch19..21)
RC_INPUT, RC_CHILD, RC_GATE, RC_SIZE = 2, 4, 5, 7
POLL_S = 5.0
GO_WAIT_S = 3600.0
HIST = ("u", "um", "uq", "f", "fm", "fq", "Jf")  # v2_rec.HIST (checked against v2_train.HIST in the real engine)
REC_KEYS = ("u", "d_tight", "d_dep", "d_prev")
# ---- AFG2 (TO_LANE_040 section 3)
EXIT_BUDGET = 19                                 # the exit rule's pass budget of the solver runs (FROM_LANE_043)
SCORE_DEFAULT = ("LIN5", "LIN4b", "D-L4first", "LINa")
QD_SHARE = 0.7                                   # table f: share of the records with qD_j2 above this
SCHEAP_COLS = ("scheap_rej_ladder_LIN_ALT0p5_fit_a", "scheap_rej_A-L1_ALT0p5", "scheap_rej_A-L1_ALT0p4")
SCHEAP_REJ = {("KHk0p0336_64", 192): (21, 66, 65), ("KHk0p0336_64", 203): (9, 68, 45),
              ("KHk0p0336_64", 215): (3, 19, 22)}  # constants, not computed here: rejected full-step attempts after a fire
SCHEAP_SRC = ("constants from FROM_LANE_043_rejected_attempts.md / sc_table_A.csv (ladder job 31077589, S-cheap job "
              "31126327; marched in the solver, exit rule ON, budget 19)")
LINA_RECIPE = ("j4a.stand_in_w with W_a in place of W_b: np.savez(W=z['W_a'][None], sigma=z['sigma'][None], offs=[[-1 if "
               "ax is None else ax, o] for ax, o in t1_geom.offsets()] (int64), a_in='max', s_out='max')")


def say(m):
    print("[afg %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=JC._jd)
    os.replace(t, p)


def rjson(p, d=None):
    return JC.rjson(p, d)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_csv(p, rows, cols):
    """full precision (%.17g): the job's own scalar tables"""
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp%d" % os.getpid()
    with open(t, "w", newline="") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(_cell(r.get(c, "")) for c in cols) + "\n")
    os.replace(t, p)


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (float, np.floating)):
        return "%.17g" % float(v)
    s = str(v)
    if "," in s or "\n" in s or '"' in s:
        s = '"' + s.replace('"', '""') + '"'
    return s


def guard_case(case):
    """sealed cases are never read (TGVk0p317_64, HIT*); a case that is neither FIT nor H stops (j4_common.role_of)"""
    if JC.is_sealed(case):
        raise SystemExit("afg: %s is sealed: never read" % case)
    return JC.role_of(case)


def guard_path(p):
    b = os.path.basename(p)
    if any(b.startswith(s) for s in JC.SEALED_EXACT) or b.startswith("HIT"):
        raise SystemExit("afg: %s belongs to a sealed case: never read" % p)
    return p


def rel2(a, b):
    """|a - b|_2 / |b|_2 (Euclidean, as v2_stageb's c7)"""
    return float(np.linalg.norm((a - b).ravel()) / max(float(np.linalg.norm(b.ravel())), 1e-300))


# ================================================================================================ context
class Ctx(object):
    def __init__(self, night, sub="afg", first=None, data=None, corrector=None, config=None, rec_csv=None, update="dep",
                 score=None, lin=None, rungs=None, no_arrays=False):
        self.night = night
        self.score = list(SCORE_DEFAULT if score is None else score)           # AFG2: the scoring stencils
        self.lin = lin or os.path.join(night, "lin", "lin_W.npz")              # the ladder's fits (fit a = W_a)
        self.lina = os.path.join(night, "afg", "W", "LINa.npz")                # fixed place: the main run's folder
        self.rungs = parse_rungs(rungs)                                        # None = every (case, rung)
        self.no_arrays = bool(no_arrays)
        self.D = os.path.join(night, sub)
        self.first = first or (SCR + "/test2_net_first_gate/run_2")
        self.data = data or (SCR + "/v2_trainer/armA/data_r0")
        self.corrector = corrector or os.path.join(night, "j4a", "cf", "W", "A-L1.npz")
        self.config = config or os.path.join(BNV, "bn_config_v2.json")
        self.update = update
        self._rec_csv = rec_csv

    @property
    def rec_csv(self):
        """the per-record file check (b) reads: <cf>/rec/<name>.csv beside the corrector's <cf>/W/<name>.npz"""
        if self._rec_csv == "none":                      # AFG2: no per-record file for this corrector (check b n/a)
            return None
        if self._rec_csv:
            return self._rec_csv
        if self.corrector == "none":
            return None
        w = os.path.dirname(self.corrector)
        return os.path.join(os.path.dirname(w), "rec", os.path.basename(self.corrector)[:-4] + ".csv")

    def p(self, *a):
        return os.path.join(self.D, *a)

    def args(self):
        return ["--night", self.night, "--sub", os.path.basename(self.D), "--first", self.first, "--data", self.data,
                "--corrector", self.corrector, "--config", self.config, "--update", self.update] + \
               (["--rec-csv", self._rec_csv] if self._rec_csv else []) + \
               ["--score"] + (self.score or ["none"]) + ["--lin", self.lin] + \
               (["--rungs"] + ["%s:%d" % g for g in sorted(self.rungs)] if self.rungs is not None else []) + \
               (["--no-arrays"] if self.no_arrays else [])

    def score_list(self):
        """[(name, path)] of the scoring stencils: a name of NIGHT/j4a/cf/W, 'LINa', or a <cf>/W/<task>.npz path"""
        out = []
        for s in self.score:
            if s in ("none", ""):
                continue
            if s.endswith(".npz"):
                out.append((os.path.basename(s)[:-4], s))
            elif s == "LINa":
                out.append((s, self.lina))
            else:
                out.append((s, os.path.join(self.night, "j4a", "cf", "W", s + ".npz")))
        if len({n_ for n_, _ in out}) != len(out) or any("," in n_ for n_, _ in out):
            raise SystemExit("afg: --score names must differ and hold no comma (%s)" % [n_ for n_, _ in out])
        return out

    def needs_lina(self):
        ab = os.path.abspath
        return any(ab(p_) == ab(self.lina) for _n, p_ in self.score_list()) or (
            self.corrector != "none" and ab(self.corrector) == ab(self.lina))


def parse_rungs(v):
    """['CASE:N,N', ...] (or a ready set of (case, N)) -> {(case, N)}; None = no filter"""
    if v is None:
        return None
    out = set()
    for x in v:
        if isinstance(x, tuple):
            out.add((x[0], int(x[1])))
            continue
        c, _, ns = str(x).partition(":")
        if not c or not ns:
            raise SystemExit("afg: --rungs wants CASE:N,N,... (got %r)" % (x,))
        out |= {(c, int(n_)) for n_ in ns.split(",") if n_}
    if not out:
        raise SystemExit("afg: --rungs is empty")
    return out


# ================================================================================================ AFG2: LINa
class LinaStop(Exception):
    pass


def lina_arrays(lin):
    """the ladder's fit a in j4_cf's file format, EXACTLY as j4a.stand_in_w does for fit b, with W_a (cross-reference:
    j4_af.load_af0 applies fit a as W_a * sigma[:, None] on t1_geom's 19 offsets = what j4_cf.load_fits returns here)"""
    offs = [[-1 if ax is None else ax, o] for ax, o in JC.TG.offsets()]
    with np.load(lin) as z:
        out = dict(W=z["W_a"][None], sigma=z["sigma"][None], offs=np.array(offs, np.int64), a_in="max", s_out="max")
    if out["W"].shape != (1, 5, 10 * len(offs)) or out["sigma"].shape != (1, 5) or not (
            np.all(np.isfinite(out["W"])) and np.all(np.isfinite(out["sigma"]))):
        raise LinaStop("%s: W_a %s, sigma %s is not a finite (5, %d) stencil with 5 sigmas" % (
            lin, out["W"].shape[1:], out["sigma"].shape[1:], 10 * len(offs)))
    return out


def ensure_lina(X, write):
    """NIGHT/afg/W/LINa.npz + LINa.json.  Missing: written (write True: the plan step; a dry run writes nothing).
    Present: converted again in memory and required equal array by array, with the same source sha256 and an unchanged
    file; else LinaStop (the caller exits 2).  Never overwritten.  -> the record for plan.json"""
    if not os.path.isfile(X.lin):
        raise LinaStop("%s is missing (the ladder's fits; --lin)" % X.lin)
    src_sha = sha_file(X.lin)
    A = lina_arrays(X.lin)
    jp = X.lina[:-4] + ".json"
    rec = dict(path=X.lina, source=X.lin, source_sha256=src_sha, recipe=LINA_RECIPE)
    if os.path.exists(X.lina):
        old = rjson(jp)
        if old is None:
            raise LinaStop("%s exists without %s" % (X.lina, jp))
        if old.get("source_sha256") != src_sha:
            raise LinaStop("%s was made from a source with sha256 %s; %s now has %s" % (
                X.lina, old.get("source_sha256"), X.lin, src_sha))
        if old.get("sha256") != sha_file(X.lina):
            raise LinaStop("%s differs from the sha256 written in %s" % (X.lina, jp))
        with np.load(X.lina) as z_:
            z = {k_: z_[k_] for k_ in z_.files}
        for k_ in ("W", "sigma", "offs"):
            if z[k_].shape != A[k_].shape or z[k_].dtype != A[k_].dtype or not np.array_equal(z[k_], A[k_]):
                raise LinaStop("%s: array %s differs from the conversion of %s" % (X.lina, k_, X.lin))
        if str(z["a_in"]) != "max" or str(z["s_out"]) != "max":
            raise LinaStop("%s: a_in / s_out are not 'max'" % X.lina)
        return dict(rec, sha256=old["sha256"], state="present, equal to the conversion")
    if not write:
        return dict(rec, sha256="", state="to be written by the plan step")
    os.makedirs(os.path.dirname(X.lina), exist_ok=True)
    tmp = X.lina[:-4] + ".tmp%d.npz" % os.getpid()
    np.savez(tmp, **A)
    if os.path.exists(X.lina):
        os.remove(tmp)
        raise LinaStop("%s appeared during the conversion: not overwritten" % X.lina)
    os.replace(tmp, X.lina)
    rec = dict(rec, sha256=sha_file(X.lina))
    wjson(jp, dict(rec, t=time.strftime("%F %T")))
    return dict(rec, state="written")


def score_info(X, lina=None):
    """[{name, path, sha256}] of the scoring stencils (plan.json and its signature); LINa before the plan wrote it: ''"""
    out = []
    for nm, p_ in X.score_list():
        if os.path.abspath(p_) == os.path.abspath(X.lina) and not os.path.exists(p_):
            out.append(dict(name=nm, path=p_, sha256=""))
            continue
        if not os.path.isfile(p_):
            raise SystemExit("afg: scoring stencil %s is missing (--score)" % p_)
        out.append(dict(name=nm, path=p_, sha256=sha_file(p_)))
    return out


# ================================================================================================ AFG2: the exit rule
class ExitRule(object):
    """the exit rule's verdict at one pass, by the solver's own functions: res = rhem3's own decision
    integrators/scheme/rhem3.RHEM3._v3_decide (pure: it reads only self.theta), called as the class function on the
    scheme, then integrators/scheme/hermlocked.exit_decide(res, it, nd, nu, q, floor, e_ref, theta, budget) (pure).
    Why the class function of RHEM3 and neither sch._v3_decide nor type(sch)._v3_decide: the lock
    (hermlocked.install_exit_rule) wraps the INSTANCE attribute (outside a full-step solve that wrapper passes rhem3's
    result through); a scheme class may override it (bn_gate's class does: its override consumes self._bn_ctx, a
    state of the pass loop, and on a FIRE pass returns RHEM3._v3_decide unchanged) -- so RHEM3's function is what
    every one of them returns at a fire pass, and calling it touches no state of the scheme.
    floor = sch.o['newton_tol'], theta = sch.theta (as eq_passes.make_passes and install_exit_rule read them); budget
    = EXIT_BUDGET.  NOT evaluated: the pre-tests (phi_pre_floor / phi_pre_theta) and the gate of the solver's loop."""

    def __init__(self, sch):
        if SI not in sys.path:
            sys.path.append(SI)
        from integrators.scheme import hermlocked as HL
        self.decide = HL.exit_decide
        self.v3 = HL.R3.RHEM3._v3_decide
        self.cls_override = next((c.__name__ for c in type(sch).__mro__ if "_v3_decide" in vars(c)), None)
        self.sch = sch
        self.theta, self.floor, self.budget = float(sch.theta), float(sch.o["newton_tol"]), EXIT_BUDGET
        self.sch_budget, self.sch_act = getattr(sch, "r4_exit_budget", None), getattr(sch, "r4_exit_act", None)

    def info(self):
        return dict(available=True, function="integrators/scheme/hermlocked.exit_decide",
                    v3="integrators/scheme/rhem3.RHEM3._v3_decide", scheme_class=type(self.sch).__name__,
                    scheme_class_defining_v3_decide=self.cls_override, theta=self.theta,
                    newton_tol=self.floor, budget=self.budget, scheme_r4_exit_budget=self.sch_budget,
                    scheme_r4_exit_act=self.sch_act,
                    budget_flag=bool(self.sch_budget is not None and int(self.sch_budget) != self.budget))

    def verdict(self, it, nd, nu, q, e_ref):
        """-> (1 if the exit rule rejects ('reject', 'pass_budget') else 0, rhem3's own decision 'action:kind')"""
        res = self.v3(self.sch, int(it), float(nd), float(nu), float(q), self.floor, e_ref)
        new, _info = self.decide(res, int(it), float(nd), float(nu), float(q), self.floor, e_ref, self.theta, self.budget)
        return int(tuple(new) == ("reject", "pass_budget")), "%s:%s" % tuple(res)


def make_exit(sch):
    """(ExitRule, None) or (None, why): an exit rule that cannot be imported leaves its columns empty (TO_LANE_040
    section 3 item 4) and never stops the base job"""
    try:
        return ExitRule(sch), None
    except Exception as ex:                              # noqa: BLE001
        return None, "%s: %s" % (type(ex).__name__, str(ex)[:300])


def afg2_cols(names):
    """the AFG2 scalar columns, appended after SCAL_COLS: fixed ones, then four + two per scoring stencil"""
    out = list(AFG2_FIXED)
    for s in names:
        out += ["r_%s_fire" % s, "r_%s_j2" % s, "qD_%s_j2" % s, "nc_%s_j2" % s, "exit_rej_%s_j2" % s, "v3_%s_j2" % s]
    return out + ["afg2_why"]


AFG2_FIXED = ["qD_fire", "qD_j2", "nc_j2", "qD_oracle_fire", "qD_oracle_j2", "exit_rej_j2", "v3_j2",
              "exit_rej_oracle_j2", "v3_oracle_j2", "nu_step", "e_ref_step", "nu_dev", "exit_it_j2"]


def afg2_scalars(ex, scorers, p, s, keep, pool=None):
    """the AFG2 scalars of one record (module docstring), from the states after_fire made (keep) and the step file s.
    scorers: [(name, Corrector)], applied with EXACTLY the arguments stage_of gives the applied corrector (that stage's
    stored channels x19[:15], sd, w, nd, q_k).  Norm: t2_core.nrm (the solver's problem norm; nu_dev checks it)"""
    o = {}
    f0 = keep.get("f0")
    if f0 is None:
        return o
    w, us = keep["w"], keep["us"]
    wv = w.reshape(-1)
    nu, er = float(s["nu"]), float(s["e_ref"])
    e_ref = er if math.isfinite(er) else None
    o.update(nu_step=nu, e_ref_step=er, nu_dev=abs(1.0 + C.nrm(np.asarray(s["u0"], np.float64), w) - nu) / nu)
    ndp = C.nrm(keep["dp"], w)
    div = lambda a, b: (a / b) if (b > 0 and math.isfinite(b)) else math.nan       # noqa: E731
    o.update(qD_fire=div(C.nrm(keep["D0"], w), ndp), qD_oracle_fire=div(C.nrm(us - keep["u"], w), ndp))
    f2 = keep.get("f2")
    jobs = [(nm, sc, st, f) for st, f in (("fire", f0), ("j2", f2)) if f is not None for nm, sc in scorers]
    run = lambda j: j[1].apply(j[3]["x19"][:15], j[3]["sd"], wv, j[3]["nd"], j[3]["q_k"])       # noqa: E731
    cs = list(pool.map(run, jobs)) if (pool is not None and len(jobs) > 1) else [run(j) for j in jobs]
    it = int(p["k"]) + 2
    n1 = keep.get("n1")
    nD = {}
    if f2 is not None:
        d2 = keep["d2"]
        nD[""] = C.nrm(d2 + f2["c"], w)
        nD["oracle_"] = C.nrm(us - keep["u2"], w)        # d + e = u* - u
        o.update(qD_j2=div(nD[""], n1), nc_j2=f2["nc"], qD_oracle_j2=div(nD["oracle_"], n1), exit_it_j2=it)
    for (nm, _sc, st, f), c in zip(jobs, cs):
        o["r_%s_%s" % (nm, st)] = C.nrm(f["e"] - c, w) / f["ne"]
        if st == "j2":
            nD[nm + "_"] = C.nrm(keep["d2"] + c, w)
            o.update({"qD_%s_j2" % nm: div(nD[nm + "_"], n1), "nc_%s_j2" % nm: C.nrm(c, w)})
    if ex is not None:
        for lab, v in nD.items():
            q = div(v, n1)
            if math.isfinite(v) and math.isfinite(q):
                o["exit_rej_%sj2" % lab], o["v3_%sj2" % lab] = ex.verdict(it, v, nu, q, e_ref)
    return o


# ================================================================================================ the corrector
class Corrector(object):
    """a closed-form stencil of j4_cf, applied with j4_cf's own convention: W_1 = W sigma (j4_cf.load_fits), the
    per-record factors of j4_cf.scales, c = s (W_1 x) by j4_cf.apply_direct on the STORED channels (float32 values of
    d_k / max|d_k|, d_(k-1) / max|d_k|, as j4_cf._fields reads them from the memmap).  'none': c = 0 (check (a))."""

    def __init__(self, path):
        self.path, self.fires = path, path != "none"
        if not self.fires:
            self.sha, self.name, self.nch = "", "none", 0
            return
        wd = os.path.dirname(os.path.abspath(path))
        if os.path.basename(wd) != "W" or not path.endswith(".npz"):
            raise SystemExit("afg: the corrector must be a j4_cf file <cf>/W/<task>.npz (got %s)" % path)
        self.name = os.path.basename(path)[:-4]
        self.sha = sha_file(path)
        z = np.load(path)
        Wl = CF.load_fits(os.path.dirname(wd), [dict(name=self.name)])[self.name]
        if len(Wl) != 1 or Wl[0] is None:
            raise SystemExit("afg: corrector %s has %d bins / a non-finite W: only a single-bin stencil is applied" % (
                path, len(Wl)))
        offs = [(None if int(a) < 0 else int(a), int(o)) for a, o in np.asarray(z["offs"]).reshape(-1, 2)]
        nf = Wl[0].shape[1]
        if not offs or nf % len(offs) or nf // len(offs) not in (5, 10, 15):
            raise SystemExit("afg: corrector %s: %d features on %d offsets is not a set of the stored channels 0..14" % (
                path, nf, len(offs)))
        self.nch = nf // len(offs)
        self.t = dict(cols=CF.cols(range(self.nch), offs), cols_f=None, a_in=str(z["a_in"]), s_out=str(z["s_out"]),
                      prod=False)
        self.W = Wl[0]

    def apply(self, x15, sd, w, nd, q_k):
        if not self.fires:
            return np.zeros((5,) + tuple(x15.shape[1:]))
        x = np.asarray(x15, np.float64)
        rms = sd * np.sqrt(np.mean(x[:5].reshape(5, -1) ** 2, axis=1))            # j4_cf._fields
        sc = CF.scales(dict(sd=sd, w=w, nd=nd, q_k=q_k), rms)
        return CF.apply_direct(self.t, self.W, sc, x)


# ================================================================================================ the plan
def read_inputs(X):
    """the first gate-open records of run_2 (prep csvs), joined to arm A's record index; sealed cases never opened"""
    pd_ = os.path.join(X.first, "prep")
    if not os.path.isdir(pd_):
        raise SystemExit("afg: %s is missing" % pd_)
    cases, sealed = [], []
    for f in sorted(os.listdir(pd_)):
        if not f.endswith(".csv"):
            continue
        (sealed if JC.is_sealed(f[:-4]) else cases).append(f[:-4])
    idx = {}
    for r in C.read_csv(os.path.join(X.data, "record_index.csv")):
        if JC.is_sealed(r["case"]):
            continue
        idx[(r["case"], int(r["rung"]), int(r["n"]), int(r["k"]))] = r
    recs = []
    for case in cases:
        guard_case(case)
        for p in C.read_csv(guard_path(os.path.join(pd_, "%s.csv" % case))):
            if p["case"] != case:
                raise SystemExit("afg: %s.csv holds a record of %s" % (case, p["case"]))
            key = (case, int(p["N"]), int(p["step"]), int(p["k"]))
            ir = idx.get(key)
            if ir is None or ir["rid"] != p["rid"]:
                raise SystemExit("afg: record %s of run_2 is not in %s/record_index.csv: STOP" % (p["rid"], X.data))
            if (p["split"] == "held") != (key[2] % 5 == 0) or p["split"] != C.split_of(key[2]):
                raise SystemExit("afg: %s split %s vs step %d" % (p["rid"], p["split"], key[2]))
            nx = idx.get((case, key[1], key[2], key[3] + 1))
            o = dict(rid=p["rid"], case=case, N=key[1], step=key[2], k=key[3], split=p["split"],
                     set=JC.set_of(case, key[2]), step_file=ir["step_file"], rec_file=ir["rec_file"],
                     next_rec_file=(nx["rec_file"] if nx else ""), c7_index=ir.get("c7_rel", ""),
                     ch19=ir["ch19"], ch20=ir["ch20"], ch21=ir["ch21"])
            for c in ("q_k", "band", "nd", "ne", "qhat", "qg", "q_in") + tuple("sd%d" % i for i in range(5)):
                o["prep_" + c] = p[c]
            for f in (o["step_file"], o["rec_file"], o["next_rec_file"]):
                if f:
                    guard_path(f)
            recs.append(o)
    if len({r["rid"] for r in recs}) != len(recs):
        raise SystemExit("afg: a record id occurs twice in run_2's prep csvs")
    return recs, cases, sealed


def select(recs):
    """rank in n per (case, rung); after2 at rank 0, 2, 4 ...; after1 at rank 0, 8, 16 ...; a memmap row per stage and
    split (fit = n % 5 != 0, held = n % 5 == 0, as everywhere), in (case, rung, n) order"""
    recs = sorted(recs, key=lambda r: (r["case"], r["N"], r["step"], r["k"]))
    cnt = {st: {sp: 0 for sp in SPLITS} for st in STAGES}
    last, rank = None, 0
    for r in recs:
        g = (r["case"], r["N"])
        if g != last:
            last, rank, seen = g, 0, set()
        if r["step"] in seen:
            raise SystemExit("afg: two first gate-open records of %s N %d step %d" % (r["case"], r["N"], r["step"]))
        seen.add(r["step"])
        r["rank"] = rank
        for st in STAGES:
            r["sel_" + st] = int(rank % EVERY[st] == 0)
            r["row_" + st] = ""
            if r["sel_" + st]:
                r["row_" + st] = cnt[st][r["split"]]
                cnt[st][r["split"]] += 1
        rank += 1
    return recs, cnt


def grid_of(X):
    pj = rjson(os.path.join(X.first, "plan.json"), {}) or {}
    shp = tuple(int(x) for x in (pj.get("shape") or ()))
    if len(shp) != 4 or shp[0] != 5:
        raise SystemExit("afg: %s/plan.json has no (5, nx, ny, nz) shape" % X.first)
    return shp[1:]


def size_check(need, free, on_disk=0.0):
    """TO_LANE_038 section 3: refuse above 55 GB in all, or if (free - what is still to be written of the 55 GB) is
    below 50 GB.  on_disk: bytes this job's own arrays already hold (a requeue); 0 at the first start, where the rule
    reads (free - 55 GB) >= 50 GB as written"""
    why = []
    if need > MAX_BYTES:
        why.append("%.2f GB of arrays > %.0f GB" % (need / 1e9, MAX_BYTES / 1e9))
    if free - max(MAX_BYTES - on_disk, 0.0) < FREE_AFTER:
        why.append("free %.1f GB - %.1f GB still to write < %.0f GB" % (free / 1e9, max(MAX_BYTES - on_disk, 0.0) / 1e9,
                                                                         FREE_AFTER / 1e9))
    return (not why), why


def disk_blocks(paths):
    out = 0.0
    for p in paths:
        try:
            st = os.stat(p)
            out += float(getattr(st, "st_blocks", 0) * 512) if hasattr(st, "st_blocks") else float(st.st_size)
        except OSError:
            pass
    return out


def array_paths(X):
    return [X.p(st, "%s_%s.npy" % (nm, sp)) for st in STAGES for sp in SPLITS for nm in ("x19", "t")]


def b_rids(X):
    """{rid: r} of the 'first' rows of the corrector's per-record file (check b), or None when there is none"""
    p = X.rec_csv
    if p is None:
        return None
    if not os.path.isfile(p):
        raise SystemExit("afg: %s is missing (check (b) reads it)" % p)
    return {r["rid"]: float(r["r"]) for r in C.read_csv(p) if r["iteration"] == "first" and not JC.is_sealed(r["case"])}


def pick_smoke(recs, bref):
    """one S-X3 rung per smoke case: the one with stored pass k + 1 pairs (check a) and rows of the corrector's file
    (check b), most first; -> [(case, rung, pairs, b rows)]"""
    out = []
    for case, Ns in SX3:
        best = None
        for N in Ns:
            g = [r for r in recs if r["case"] == case and r["N"] == N]
            if not g:
                continue
            na = sum(1 for r in g if r["next_rec_file"])
            nb = sum(1 for r in g if bref is not None and r["rid"] in bref)
            key = (min(na, 1) + min(nb, 1), na + nb, -N)
            if best is None or key > best[0]:
                best = (key, (case, N, na, nb))
        if best is not None:
            out.append(best[1])
    return out


PLAN_COLS = ["rid", "case", "N", "step", "k", "split", "set", "rank", "sel_after1", "sel_after2", "row_after1",
             "row_after2", "step_file", "rec_file", "next_rec_file", "c7_index", "ch19", "ch20", "ch21", "prep_q_k", "prep_band", "prep_nd",
             "prep_ne", "prep_qhat", "prep_qg", "prep_q_in"] + ["prep_sd%d" % i for i in range(5)]
INDEX_COLS = ["rid", "case", "N", "step", "k", "split", "row", "src_rid", "step_file", "src_rec_file", "j"]


def after_rid(r, j):
    return "%s|%d|%d|%d|after%d|0" % (r["case"], r["N"], r["step"], r["k"] + j, j)


def build_plan(X):
    recs, cases, sealed = read_inputs(X)
    missing = []
    if X.rungs is not None:                              # AFG2: --rungs keeps those (case, rung) only
        for c_, _N in sorted(X.rungs):
            guard_case(c_)
        have = {(r["case"], r["N"]) for r in recs}
        missing = sorted(g for g in X.rungs if g not in have)
        recs = [r for r in recs if (r["case"], r["N"]) in X.rungs]
        cases = [c_ for c_ in cases if any(r["case"] == c_ for r in recs)]
        if not recs:
            raise SystemExit("afg: --rungs %s: no first gate-open record of run_2 on any of them" % sorted(X.rungs))
    recs, cnt = select(recs)
    if X.no_arrays:                                      # AFG2: scalars only, no record is selected for an array
        for r in recs:
            for st in STAGES:
                r["sel_" + st], r["row_" + st] = 0, ""
        cnt = {st: {sp: 0 for sp in SPLITS} for st in STAGES}
    grid = grid_of(X)
    cell = int(np.prod(grid))
    n_arr = {st: sum(cnt[st].values()) for st in STAGES}
    need = float(sum(n_arr.values()) * cell * REC_BYTES_PER_CELL)
    bref = b_rids(X)
    smoke = pick_smoke(recs, bref)
    late = X.corrector != "none" and os.path.abspath(X.corrector) == os.path.abspath(X.lina) and not os.path.exists(X.lina)
    corr = dict(path=X.corrector, sha256=(sha_file(X.corrector) if (X.corrector != "none" and not late) else ""),
                rec_csv=X.rec_csv)
    per = {}
    for r in recs:
        o = per.setdefault(r["case"], dict(records=0, rungs=set(), after1=0, after2=0, pairs_a=0, rows_b=0))
        o["records"] += 1
        o["rungs"].add(r["N"])
        o["after1"] += r["sel_after1"]
        o["after2"] += r["sel_after2"]
        o["pairs_a"] += int(bool(r["next_rec_file"]))
        o["rows_b"] += int(bref is not None and r["rid"] in bref)
    for o in per.values():
        o["rungs"] = len(o["rungs"])
    return dict(recs=recs, cases=cases, sealed_not_read=sealed, cnt=cnt, grid=grid, cell=cell, n_arr=n_arr, need=need,
                bref=bref, smoke=smoke, corrector=corr, per_case=per,
                roles={c: JC.role_of(c) for c in cases}, update=X.update,
                afg2=dict(score=score_info(X), exit_budget=EXIT_BUDGET, no_arrays=X.no_arrays, lin=X.lin,
                          rungs=(None if X.rungs is None else [list(g) for g in sorted(X.rungs)]),
                          rungs_without_records=[list(g) for g in missing]))


def plan_summary(P, free, on_disk, ok, why):
    return dict(records=len(P["recs"]), cases=P["cases"], roles=P["roles"], sealed_not_read=P["sealed_not_read"],
                rungs=len({(r["case"], r["N"]) for r in P["recs"]}), arrays=P["n_arr"], rows=P["cnt"],
                grid=list(P["grid"]), bytes_per_record=P["cell"] * REC_BYTES_PER_CELL, bytes=P["need"],
                gb=P["need"] / 1e9, max_gb=MAX_BYTES / 1e9, free_gb=free / 1e9, on_disk_gb=on_disk / 1e9,
                free_after_rule_gb=FREE_AFTER / 1e9, size_ok=ok, size_why=why, per_case=P["per_case"],
                smoke=[dict(case=c, rung=N, pairs_a=na, rows_b=nb) for c, N, na, nb in P["smoke"]],
                b_rows_in_file=(None if P["bref"] is None else len(P["bref"])),
                b_rows_matched=(None if P["bref"] is None else sum(1 for r in P["recs"] if r["rid"] in P["bref"])),
                corrector=P["corrector"], update=P["update"], afg2=P["afg2"],
                selection="per (case, rung), rank in n: after2 rank % 2 == 0, after1 rank % 8 == 0",
                split="held = step n % 5 == 0 (Test 2's files); set = j4_common.set_of (fit / V / H)")


def free_bytes(X):
    d = X.D
    while not os.path.isdir(d):
        d = os.path.dirname(d)
    return float(shutil.disk_usage(d).free)


def print_plan(S):
    say("PLAN: %d records of %d cases (%d rungs); arrays after1 %d + after2 %d = %.2f GB (limit %.0f GB); free %.1f GB; "
        "already on disk %.2f GB" % (S["records"], len(S["cases"]), S["rungs"], S["arrays"]["after1"], S["arrays"]["after2"],
                                     S["gb"], S["max_gb"], S["free_gb"], S["on_disk_gb"]))
    for c in S["cases"]:
        o = S["per_case"][c]
        say("  %-14s %-3s records %4d rungs %2d after1 %3d after2 %3d pairs(a) %3d rows(b) %3d" % (
            c, S["roles"][c], o["records"], o["rungs"], o["after1"], o["after2"], o["pairs_a"], o["rows_b"]))
    say("  rows per file: %s; sealed, not read: %s" % (S["rows"], S["sealed_not_read"]))
    say("  smoke rungs: %s" % S["smoke"])
    say("  corrector %s sha256 %s; update %s" % (S["corrector"]["path"], S["corrector"]["sha256"], S["update"]))
    a2 = S["afg2"]
    say("  AFG2: scoring stencils %s; exit budget %d; no arrays %s; rungs %s%s" % (
        ["%s %s" % (x["name"], x["sha256"][:12] or "(to be written)") for x in a2["score"]], a2["exit_budget"],
        a2["no_arrays"], "all" if a2["rungs"] is None else a2["rungs"],
        ("; WITHOUT RECORDS: %s" % a2["rungs_without_records"]) if a2["rungs_without_records"] else ""))
    if "lina" in a2:
        say("  AFG2: LINa %s (source %s sha256 %s)" % (a2["lina"]["state"], a2["lina"]["source"],
                                                    a2["lina"]["source_sha256"]))
    say("  SIZE CHECK: %s %s" % ("ok" if S["size_ok"] else "REFUSED", "; ".join(S["size_why"])))


def smoke_ok_plan(P):
    """the smoke must be able to run checks (a) and (b): both smoke cases present, with a pair and a row"""
    why = []
    have = {c for c, _N, _a, _b in P["smoke"]}
    for case, _Ns in SX3:
        if case not in have:
            why.append("no S-X3 rung of %s among the records" % case)
    for c, N, na, nb in P["smoke"]:
        if na < 1:
            why.append("%s N %d: no step with a stored record at pass k + 1 (check a)" % (c, N))
        if P["bref"] is not None and nb < 1:
            why.append("%s N %d: no record in the corrector's per-record file (check b)" % (c, N))
    return why


def dry(X):
    P = build_plan(X)
    on = disk_blocks(array_paths(X))
    free = free_bytes(X)
    ok, why = size_check(P["need"], free, on) if not X.no_arrays else (True, ["not applicable: no array is written"])
    if X.needs_lina():
        try:
            P["afg2"]["lina"] = ensure_lina(X, False)
        except LinaStop as ex:
            say("dry: LINa: %s: STOP" % ex)
            return RC_INPUT
    S = plan_summary(P, free, on, ok, why)
    print_plan(S)
    sw = smoke_ok_plan(P) if not X.no_arrays else []
    if sw:
        say("  SMOKE NOT POSSIBLE: %s" % "; ".join(sw))
    say("dry: nothing written")
    return 0 if (ok and not sw) else (RC_SIZE if not ok else RC_INPUT)


def plan(X):
    """size check BEFORE any write; then the plan files and the empty memmaps (never recreated)"""
    P = build_plan(X)
    paths = array_paths(X)
    on = disk_blocks(paths)
    free = free_bytes(X)
    ok, why = size_check(P["need"], free, on) if not X.no_arrays else (True, ["not applicable: no array is written"])
    sw = (smoke_ok_plan(P) if not X.no_arrays else []) if ok else []
    if ok and not sw and X.needs_lina():                 # AFG2: after the refusals (a refusal writes nothing)
        try:
            P["afg2"]["lina"] = ensure_lina(X, True)
        except LinaStop as ex:
            say("plan: LINa: %s: STOP" % ex)
            return RC_INPUT, None
        P["afg2"]["score"] = score_info(X)
        if P["corrector"]["path"] != "none" and not P["corrector"]["sha256"]:
            P["corrector"]["sha256"] = sha_file(X.corrector)
    S = plan_summary(P, free, on, ok, why)
    print_plan(S)
    if not ok:
        say("plan: REFUSED by the size rule; nothing written")
        return RC_SIZE, None
    if sw:
        say("plan: STOP, the smoke cannot run its checks: %s; nothing written" % "; ".join(sw))
        return RC_INPUT, None
    rows = [{c: r.get(c, "") for c in PLAN_COLS} for r in P["recs"]]
    text = "\n".join(",".join(_cell(r[c]) for c in PLAN_COLS) for r in rows)
    sig = dict(records_sha256=hashlib.sha256(text.encode()).hexdigest(), corrector=P["corrector"], update=X.update,
               grid=list(P["grid"]), rows=P["cnt"], first=X.first, data=X.data,
               afg2=dict(score={x["name"]: x["sha256"] for x in P["afg2"]["score"]}, exit_budget=EXIT_BUDGET,
                         no_arrays=X.no_arrays, rungs=P["afg2"]["rungs"],
                         lin_sha256=(P["afg2"].get("lina") or {}).get("source_sha256", "")))
    old = rjson(X.p("plan", "plan.json"))
    if old is not None:
        if old.get("signature") != sig:
            say("plan: %s exists and differs from this start (records, corrector, update or sources): STOP" % X.p(
                "plan", "plan.json"))
            return RC_INPUT, None
        say("plan: exists already and is the same (resumed)")
    shp = tuple(P["grid"])
    for st in (() if X.no_arrays else STAGES):           # AFG2 --no-arrays: no memmap, no stage folder
        os.makedirs(X.p(st), exist_ok=True)
        for sp in SPLITS:
            for nm, ch, dt in (("x19", 19, np.float32), ("t", 5, np.float64)):
                pth = X.p(st, "%s_%s.npy" % (nm, sp))
                want = (P["cnt"][st][sp], ch) + shp
                if os.path.exists(pth):
                    m = np.load(pth, mmap_mode="r")
                    if tuple(m.shape) != want or m.dtype != np.dtype(dt):
                        say("plan: %s exists with shape %s %s, the plan needs %s %s: STOP (never overwritten)" % (
                            pth, m.shape, m.dtype, want, np.dtype(dt)))
                        return RC_INPUT, None
                    del m
                    continue
                if old is not None:
                    say("plan: %s is missing although the plan exists: STOP" % pth)
                    return RC_INPUT, None
                np.lib.format.open_memmap(pth, mode="w+", dtype=dt, shape=want).flush()
        ix = [dict(rid=after_rid(r, STAGES.index(st) + 1), case=r["case"], N=r["N"], step=r["step"],
                   k=r["k"] + STAGES.index(st) + 1, split=r["split"], row=r["row_" + st], src_rid=r["rid"],
                   step_file=r["step_file"], src_rec_file=r["rec_file"], j=STAGES.index(st) + 1)
              for r in P["recs"] if r["sel_" + st]]
        C.write_csv(X.p(st, "index.csv"), ix, INDEX_COLS)
        wjson(X.p(st, "plan.json"), dict(n=P["cnt"][st], shape=[5] + list(shp),
                                         bytes=sum(P["cnt"][st].values()) * P["cell"] * REC_BYTES_PER_CELL,
                                         cases=P["cases"], data=X.data, first=X.first, stage=st,
                                         records="states %s after a fire of %s (TO_LANE_038); rank %% %d == 0 per (case, "
                                                 "rung)" % ("one pass" if st == "after1" else "two passes",
                                                            P["corrector"]["path"], EVERY[st]),
                                         split="held = step n % 5 == 0"))
    write_csv(X.p("plan", "records.csv"), rows, PLAN_COLS)
    wjson(X.p("plan", "plan.json"), dict(S, signature=sig, t=time.strftime("%F %T")))
    return 0, P


def plan_rows(X):
    rows = C.read_csv(X.p("plan", "records.csv"))
    for r in rows:
        for c in ("N", "step", "k", "rank", "sel_after1", "sel_after2"):
            r[c] = int(r[c])
    return rows


def rung_tag(case, N):
    return "%s_N%04d" % (case, int(N))


def marker(X, case, N):
    return X.p("done", "gen", rung_tag(case, N) + ".json")


def rung_done(X, case, N):
    return (rjson(marker(X, case, N)) or {}).get("ok") is True


# ================================================================================================ one record
def stage_of(eng, corr, us, un, w, u, d, d_prev, k, q_in, q_k):
    """one state (u, d = Phi(u) - u): the target, t2_prep's channels, the corrector on them"""
    wv = w.reshape(-1)
    o = dict(k=int(k), q_in=float(q_in), q_k=float(q_k), ok=False)
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(d))):
        o["why"] = "non-finite state / residual"
        return o
    sd = np.max(np.abs(d), axis=(1, 2, 3))
    e = us - u - d
    ne, nd = C.nrm(e, w), C.nrm(d, w)
    o.update(sd=sd, e=e, ne=ne, nd=nd)
    if not (np.all(sd > 0) and ne > 0 and math.isfinite(ne)):
        o["why"] = "max|d| = 0 in a field or |e|_S not positive"
        return o
    x19, sk, c4, e3 = eng.channels(d, d_prev, u, un, q_in, k)
    t = e / sd[:, None, None, None]
    c = corr.apply(x19[:15], sd, wv, nd, q_k)
    o.update(x19=x19, t=t, c=c, c4=c4, e3=e3, qhat=ne / C.nrm(e + d, w), r=C.nrm(e - c, w) / ne, nc=C.nrm(c, w),
             sk_dev=float(np.max(np.abs(np.asarray(sk, np.float64) - sd))), zm=C.mean_floor(e, w),
             ss=np.sum(t.reshape(5, -1) ** 2, axis=1))
    if not (np.all(np.isfinite(x19)) and np.all(np.isfinite(t)) and np.all(np.isfinite(c))):
        o["why"] = "non-finite channels / target / correction"
        return o
    if o["sk_dev"] > 0:
        o["why"] = "s (sigma 1) != max|d| (t2_prep's check)"
        return o
    o["ok"] = True
    return o


def band_e(q):
    """TO_LANE_038 check e: 0.4-0.6 / 0.6-1 / other"""
    if q is None or not math.isfinite(q):
        return "other"
    return "0.4-0.6" if 0.4 <= q < 0.6 else "0.6-1" if 0.6 <= q < 1.0 else "other"


def prep_row(p, j, st, row, w, ncell, wr):
    """the row t2_prep.one_record writes (t2_prep.PREP_COLS), for an after record"""
    o = dict(rid=after_rid(p, j), case=p["case"], N=p["N"], step=p["step"], k=st["k"], split=p["split"], row=int(row),
             q_k=st["q_k"], band=TG.band_of(st["q_k"]) or "", nd=st["nd"], ne=st["ne"], qhat=st["qhat"],
             ncell=float(ncell), qg=st["q_k"], q_in=st["q_in"], r_zm_floor=st["zm"], dev_ch19_21="", w_rel=wr,
             set=p["set"], src_rid=p["rid"], j=j, r_corr=st["r"])
    for n_, v in (("sd", st["sd"]), ("w", w.reshape(-1)), ("ss", st["ss"]), ("c4", st["c4"]), ("e3", st["e3"])):
        for i, x in enumerate(v):
            o["%s%d" % (n_, i)] = float(x)
    return o


def after_fire(eng, corr, p, s, z, zn=None, update="dep", bref=None, w_tol=1e-14, keep=None):
    """one stored first gate-open record -> (scalar row, {stage: state or None}, why).  p: its plan row; s, z: its step
    and record files; zn: the stored record of the same step at pass k + 1 (check a) or None.  keep (AFG2): a dict that
    receives the states this function made (read by afg2_scalars; nothing here depends on it)"""
    u, dt_, dd, dp = (np.asarray(z[x], np.float64) for x in REC_KEYS)
    us, un, w = np.asarray(s["ustar"], np.float64), np.asarray(s["S_u"], np.float64), np.asarray(s["w"], np.float64)
    k = int(p["k"])
    why = []
    wr = float(np.max(np.abs(np.asarray(eng.wp, np.float64).reshape(-1) - w.reshape(-1))) / np.max(np.abs(w)))
    if w.size != 5 or wr > w_tol:
        why.append("prob.w != step w (rel %.2e)" % wr)
    eng.set_step(s)
    row = dict(rid=p["rid"], case=p["case"], N=p["N"], step=p["step"], k=k, set=p["set"], split=p["split"],
               rank=p["rank"], sel_after1=p["sel_after1"], sel_after2=p["sel_after2"], row_after1=p["row_after1"],
               row_after2=p["row_after2"], update=update, corrector=corr.path, corrector_sha256=corr.sha,
               q_k=C.fnum(p["prep_q_k"]), qhat_prep=C.fnum(p["prep_qhat"]), band=p["prep_band"], w_rel=wr,
               c7_rel=rel2(dt_, dd), nd_dep_k=C.nrm(dd, w), a_pair=int(zn is not None))
    # ---- the fire
    f0 = stage_of(eng, corr, us, un, w, u, dt_, dp, k, C.fnum(p["prep_q_in"]), row["q_k"])
    out = dict(after1=None, after2=None)
    if not f0["ok"]:
        why.append("fire: %s" % f0.get("why"))
        row["why"] = "; ".join(why)
        return row, out, why
    ne_p = C.fnum(p["prep_ne"])
    row.update(nd_k=f0["nd"], ne_fire=f0["ne"], ne_fire_prep_rel_dev=abs(f0["ne"] / ne_p - 1.0), qhat_fire=f0["qhat"],
               r_fire=f0["r"], nc_fire=f0["nc"])
    if not row["ne_fire_prep_rel_dev"] <= CF.NE_TOL:
        why.append("fire: |e|_S %.12g vs run_2's prep csv %.12g" % (f0["ne"], ne_p))
    row["dev_ch19_21"] = max(abs(float(f0["c4"][i]) - C.fnum(p["ch%d" % (19 + i)])) for i in range(3))
    if not row["dev_ch19_21"] <= CH_TOL:                 # t2_prep's check: h, max kappa (sigma dt) and the wave speeds
        why.append("fire: raw constants vs stored ch19..21 (dev %.3e)" % row["dev_ch19_21"])
    if bref is not None and p["rid"] in bref:
        row.update(b_r_ref=bref[p["rid"]], b_dev=abs(f0["r"] - bref[p["rid"]]))
    c0 = f0["c"]
    d_upd = dd if update == "dep" else dt_
    D0 = d_upd + c0
    nD0 = C.nrm(D0, w)
    if keep is not None:
        keep.update(f0=f0, D0=D0, dp=dp, u=u, us=us, w=w)
    # ---- check (a): c = 0, against the stored record of pass k + 1
    u_plain = u + d_upd
    d_plain = None
    if zn is not None:
        un1, dn1 = np.asarray(zn["u"], np.float64), np.asarray(zn["d_tight"], np.float64)
        d_plain = eng.phi(u_plain)
        nu1 = float(np.linalg.norm(un1.ravel()))
        row.update(a_dev_u=rel2(u_plain, un1), a_dev_d=rel2(d_plain, dn1),
                   a_dev_u_over_d=float(np.linalg.norm((u_plain - un1).ravel()) / np.linalg.norm(d_upd.ravel())),
                   a_dev_d_over_u=float(np.linalg.norm((d_plain - dn1).ravel()) / nu1),
                   a_dev_u_dep=rel2(u + dd, un1), a_dev_u_tight=rel2(u + dt_, un1))
    # ---- one pass after
    u1 = u + D0
    d1 = d_plain if (d_plain is not None and not corr.fires) else eng.phi(u1)
    n1 = C.nrm(d1, w) if np.all(np.isfinite(d1)) else math.nan
    if corr.fires:                                       # v2_unroll.forward after a net pass: the secant, prev_net True
        qg1 = (C.nrm(d1 - d_upd + D0, w) / max(nD0, 1e-300)) if math.isfinite(n1) else math.nan
    else:
        qg1 = (n1 / nD0) if nD0 > 0 else 1.0
    f1 = stage_of(eng, corr, us, un, w, u1, d1, d_upd, k + 1, eng.q_in(k + 1, qg1, corr.fires), qg1)
    row.update(nd_j1=n1, rate_j1=n1 / f0["nd"], qg_j1=qg1, q_in_j1=f1["q_in"])
    if not f1["ok"]:
        why.append("j = 1: %s" % f1.get("why"))
        row["why"] = "; ".join(why)
        return row, out, why
    row.update(ne_j1=f1["ne"], qhat_j1=f1["qhat"], r_j1=f1["r"], e_ratio_j1=f1["ne"] / f0["ne"])
    out["after1"] = f1
    # ---- two passes after
    u2 = u1 + d1
    d2 = eng.phi(u2)
    n2 = C.nrm(d2, w) if np.all(np.isfinite(d2)) else math.nan
    qg2 = (n2 / n1) if n1 > 0 else 1.0
    f2 = stage_of(eng, corr, us, un, w, u2, d2, d1, k + 2, eng.q_in(k + 2, qg2, False), qg2)
    row.update(nd_j2=n2, rate_j2=qg2, qg_j2=qg2, q_in_j2=f2["q_in"], band_j2=band_e(qg2))
    if not f2["ok"]:
        why.append("j = 2: %s" % f2.get("why"))
        row["why"] = "; ".join(why)
        return row, out, why
    row.update(ne_j2=f2["ne"], qhat_j2=f2["qhat"], r_j2=f2["r"], e_ratio_j2=f2["ne"] / f0["ne"])
    out["after2"] = f2
    if keep is not None:
        keep.update(f2=f2, u2=u2, d2=d2, n1=n1)
    row["why"] = "; ".join(why)
    return row, out, why


SCAL_COLS = ["rid", "case", "N", "step", "k", "set", "split", "rank", "sel_after1", "sel_after2", "row_after1",
             "row_after2", "update", "corrector", "corrector_sha256", "q_k", "qhat_prep", "band", "nd_k", "nd_dep_k",
             "c7_rel", "ne_fire", "ne_fire_prep_rel_dev", "qhat_fire", "r_fire", "nc_fire", "nd_j1", "rate_j1", "qg_j1",
             "q_in_j1", "ne_j1", "qhat_j1", "r_j1", "e_ratio_j1", "nd_j2", "rate_j2", "qg_j2", "q_in_j2", "band_j2",
             "ne_j2", "qhat_j2", "r_j2", "e_ratio_j2", "a_pair", "a_dev_u", "a_dev_d", "a_dev_u_over_d", "a_dev_d_over_u",
             "a_dev_u_dep", "a_dev_u_tight", "b_r_ref", "b_dev", "c_ne_dev_after1", "c_ne_dev_after2", "w_rel", "dev_ch19_21", "why",
             "wall_s"]


def prep_cols():
    import t2_prep as TP                                 # numpy only at import
    return list(TP.PREP_COLS) + ["set", "src_rid", "j", "r_corr", "corrector", "corrector_sha256", "update"]


def c_check(mm_paths, sp, rw, pr):
    """check (c) on one written row, read back from the files: finite, and |e|_S from the memmap (t x the csv's sd, the
    csv's w, as j4_cf._fields / _ne_check read them) equal to the csv's ne to j4_cf.NE_TOL -> relative deviation"""
    X19 = np.load(mm_paths[sp][0], mmap_mode="r")
    T = np.load(mm_paths[sp][1], mmap_mode="r")
    x, t = np.asarray(X19[rw]), np.asarray(T[rw], np.float64)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(t))):
        return math.inf
    g = lambda n_: np.array([float("%.10g" % pr["%s%d" % (n_, i)]) for i in range(5)])          # noqa: E731
    e = t * g("sd")[:, None, None, None]
    E2 = float(np.sum(g("w") ** 2 * np.einsum("fi,fi->f", e.reshape(5, -1), e.reshape(5, -1))))
    ne = float("%.10g" % pr["ne"])
    try:
        CF._ne_check(dict(rid=pr["rid"], ne=ne), E2)
    except RuntimeError:
        return max(abs(math.sqrt(E2) / ne - 1.0), 2 * CF.NE_TOL)
    return abs(math.sqrt(E2) / ne - 1.0)


def do_rung(X, eng, corr, rows, bref, tol_a_u=TOL_A, tol_a_d=TOL_A, a_d_scale="d", loader=None, scorers=None):
    """every first gate-open record of one (case, rung): scalars for all, arrays for the selected.  -> (ok, stat).
    scorers (AFG2): [(name, Corrector)] of the scoring stencils"""
    scorers = list(scorers or [])
    ex = getattr(eng, "exit", None)
    nt = int(os.environ.get("AFG_SCORE_THREADS") or 2)   # the scoring applications of one record, side by side
    pool = concurrent.futures.ThreadPoolExecutor(nt) if (nt > 1 and scorers) else None
    n2err = 0
    loader = loader or (lambda f: np.load(guard_path(os.path.join(X.data, f))))
    case, N = rows[0]["case"], rows[0]["N"]
    guard_case(case)
    t0 = time.time()
    mmp = {st: {sp: (X.p(st, "x19_%s.npy" % sp), X.p(st, "t_%s.npy" % sp)) for sp in SPLITS} for st in STAGES}
    mm = {st: {sp: tuple(np.load(q, mmap_mode="r+") for q in mmp[st][sp]) for sp in SPLITS
               if any(r["sel_" + st] and r["split"] == sp for r in rows)} for st in STAGES}
    ncell = None
    scal, prep, bad, wrote = [], {st: [] for st in STAGES}, [], []
    T = dict(load=0.0, work=0.0, write=0.0, afg2=0.0)
    for p in sorted(rows, key=lambda r: r["step"]):
        t1 = time.time()
        s, z = loader(p["step_file"]), loader(p["rec_file"])
        zn = loader(p["next_rec_file"]) if (p["next_rec_file"] and not X.no_arrays) else None   # no arrays: no c = 0 path
        z = {x: np.asarray(z[x], np.float64) for x in REC_KEYS}
        t2 = time.time()
        keep = {}
        row, out, why = after_fire(eng, corr, p, s, z, zn, X.update, bref, keep=keep)
        t3 = time.time()
        try:                                             # AFG2: scalars only; an error here never stops the base job
            row.update(afg2_scalars(ex, scorers, p, s, keep, pool))
        except Exception as e_:                          # noqa: BLE001
            row["afg2_why"] = "%s: %s" % (type(e_).__name__, str(e_)[:200])
            n2err += 1
        del keep
        t4 = time.time()
        ncell = float(np.prod(z["u"].shape[1:]))
        for j, st in enumerate(STAGES, 1):
            if not p["sel_" + st]:
                continue
            f = out[st]
            if f is None:
                why.append("%s: selected for an array but no finite state" % st)
                continue
            x19m, tm = mm[st][p["split"]]
            rw = int(p["row_" + st])
            x19m[rw] = f["x19"]
            tm[rw] = f["t"]
            pr = prep_row(p, j, f, rw, np.asarray(s["w"], np.float64), ncell, row["w_rel"])
            pr.update(corrector=corr.path, corrector_sha256=corr.sha, update=X.update)
            prep[st].append(pr)
            wrote.append((st, p["split"], rw, pr, row))
        row["wall_s"] = time.time() - t1
        row["why"] = "; ".join(why)
        if why:
            bad.append(dict(rid=p["rid"], why=why))
        scal.append(row)
        T["load"] += t2 - t1
        T["work"] += t3 - t2
        T["afg2"] += t4 - t3
        T["write"] += time.time() - t4
    if pool is not None:
        pool.shutdown()
    for st in mm:
        for a, b in mm[st].values():
            a.flush()
            b.flush()
    del mm
    for st, sp, rw, pr, row in wrote:                    # check (c): read back from the files
        row["c_ne_dev_" + st] = c_check(mmp[st], sp, rw, pr)
    fin = lambda v: [x for x in v if x is not None and isinstance(x, float) and math.isfinite(x)]       # noqa: E731
    au, ad = fin([r.get("a_dev_u") for r in scal]), fin([r.get("a_dev_d") for r in scal])
    adu = fin([r.get("a_dev_d_over_u") for r in scal])
    bd = [r["b_dev"] for r in scal if "b_dev" in r]
    b_fail = [r["rid"] for r in scal if "b_dev" in r and not r["b_dev"] <= TOL_B * max(1.0, abs(r["b_r_ref"]))]
    b_miss = [r["rid"] for r in rows if bref is not None and r["rid"] in bref and
              not any(s_["rid"] == r["rid"] and "b_dev" in s_ for s_ in scal)]
    cd = [r["c_ne_dev_" + st] for st in STAGES for r in scal if ("c_ne_dev_" + st) in r]
    npair = sum(r["a_pair"] for r in scal)
    a_gate_d = adu if a_d_scale == "u" else ad
    chk = dict(
        a=dict(pairs=npair, compared=len(ad), max_dev_u=max(au) if au else None, max_dev_d_rel_d=max(ad) if ad else None,
               max_dev_d_rel_u=max(adu) if adu else None, tol_u=tol_a_u, tol_d=tol_a_d, d_scale=a_d_scale,
               max_dev_u_dep=max(fin([r.get("a_dev_u_dep") for r in scal]) or [None]),
               max_dev_u_tight=max(fin([r.get("a_dev_u_tight") for r in scal]) or [None]),
               ok=bool(len(ad) == npair and all(x <= tol_a_u for x in au) and all(x <= tol_a_d for x in a_gate_d))),
        b=dict(compared=len(bd), max_dev=max(bd) if bd else None, tol=TOL_B, failed=b_fail[:10], missing=b_miss[:10],
               ok=bool(not b_fail and not b_miss)),
        c=dict(arrays=len(cd), expected=sum(r["sel_" + st] for st in STAGES for r in rows),
               max_ne_dev=max(cd) if cd else None, tol=CF.NE_TOL,
               ok=bool(len(cd) == sum(r["sel_" + st] for st in STAGES for r in rows) and all(x <= CF.NE_TOL for x in cd))))
    hard = [b for b in bad if any(("selected for an array" in y or "prob.w" in y or "prep csv" in y
                                   or "raw constants" in y) for y in b["why"])]
    na = not_applicable(X)                               # AFG2: a check that does not apply is never a pass
    for k_, y in na.items():
        chk[k_] = dict(chk[k_], applicable=False, ok=None, why=y)
    ok = bool(all(chk[k_]["ok"] for k_ in "abc" if k_ not in na) and not hard and not (X.no_arrays and n2err))
    tag = rung_tag(case, N)
    names = [nm for nm, _sc in scorers]
    write_csv(X.p("parts", "scalars", tag + ".csv"), scal, SCAL_COLS + afg2_cols(names))
    nud = fin([r.get("nu_dev") for r in scal])
    a2 = dict(score={nm: sc.sha for nm, sc in scorers}, exit=(ex.info() if ex is not None else dict(
        available=False, why=getattr(eng, "exit_why", None) or "the engine holds no exit rule")),
        nu_dev_max=(max(nud) if nud else None), nu_dev_n=len(nud), errors=n2err, threads=nt,
        seconds_per_record=(T["afg2"] / len(scal)) if scal else None)
    for st in STAGES:
        if prep[st]:
            os.makedirs(X.p(st, "prep_parts"), exist_ok=True)
            C.write_csv(X.p(st, "prep_parts", tag + ".csv"), prep[st], prep_cols())
    stat = dict(case=case, rung=N, ok=ok, n=len(scal), checks=chk, bad=bad[:50], n_bad=len(bad), n_hard=len(hard),
                wall_s=time.time() - t0, seconds=T, engine=eng.kind, phi_calls=getattr(eng, "n_phi", None),
                arrays={st: len(prep[st]) for st in STAGES}, peak_bytes=eng.peak(), rss_bytes=rss_self(),
                update=X.update, corrector=corr.path, corrector_sha256=corr.sha, t=time.strftime("%F %T"),
                job=os.environ.get("SLURM_JOB_ID"), segment=os.environ.get("SLURM_RESTART_COUNT", "0"), afg2=a2)
    if ok:
        wjson(marker(X, case, N), stat)
    else:
        wjson(X.p("done", "gen_failed", tag + ".json"), stat)
    say("%s: %d records in %.0f s (load %.0f, work %.0f, write %.0f); a %s pairs %d max dev u %s d/|d| %s d/|u| %s; "
        "b %s n %d max %s; c %s n %d max %s; flagged %d -> %s" % (
            tag, len(scal), stat["wall_s"], T["load"], T["work"], T["write"], chk["a"]["ok"], npair,
            chk["a"]["max_dev_u"], chk["a"]["max_dev_d_rel_d"], chk["a"]["max_dev_d_rel_u"], chk["b"]["ok"], len(bd),
            chk["b"]["max_dev"], chk["c"]["ok"], len(cd), chk["c"]["max_ne_dev"], len(bad), "OK" if ok else "FAILED"))
    say("%s: AFG2 %.0f s (%.2f s per record, %d threads); scoring %s; exit rule %s; largest nu deviation %s; errors %d%s" % (
        tag, T["afg2"], a2["seconds_per_record"] or 0.0, nt, names, "on" if ex is not None else "NOT AVAILABLE",
        a2["nu_dev_max"], n2err, "; not applicable: %s" % sorted(na) if na else ""))
    return ok, stat


def not_applicable(X):
    """{check: reason} of the checks this run cannot make (reported as NOT APPLICABLE, never as a pass)"""
    na = {}
    if X.no_arrays:
        na.update(a="no array run: the c = 0 path (the stored pass k + 1 record) is not computed",
                  c="no array is written")
    if X._rec_csv == "none":
        na["b"] = "no per-record file exists for this corrector (--rec-csv none)"
    return na


def rss_self():
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except (ImportError, ValueError, OSError):
        return 0


# ================================================================================================ the real engine
class Engine(object):
    """the case's live scheme (v2_train.case_scheme, BEFORE jax) and its Ops3D: ONE build per case at the config's
    first ladder rung, as t2_prep.case does; h, dt, S, w of every record come from its own step file"""
    kind = "real"

    def __init__(self, cfg, case, root):
        if V2 not in sys.path:
            sys.path.insert(0, V2)
        import v2_train as VT                            # no jax at import
        if "jax" in sys.modules:
            raise RuntimeError("afg: jax imported before the case scheme (s5_run's import-order assert)")
        t0 = time.time()
        sch = VT.case_scheme(cfg, case, root)
        self.build_s = time.time() - t0
        self.sch = sch                                   # AFG2: the exit rule reads theta, newton_tol, _v3_decide
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import v2_ops3d as O
        import v2_unroll as U
        assert tuple(VT.HIST) == HIST, VT.HIST
        self.jnp, self.U = jnp, U
        self.ops = O.Ops3D(sch)
        self.C = U.scheme_constants()
        self.wp = np.asarray(self.ops.w, np.float64).reshape(-1)
        self.n_phi = 0
        self.S = self.h = self.dt = None
        self.exit, self.exit_why = make_exit(sch)

    def set_step(self, s):
        self.S = {k: self.jnp.asarray(s["S_" + k]) for k in HIST}
        self.S["t"] = float(s["S_t"])
        self.h, self.dt = float(s["h"]), float(s["dt"])

    def phi(self, u):
        _, d, _ = self.U.phi_forward(self.ops, self.C, self.S, self.h, self.jnp.asarray(u))
        self.n_phi += 1
        return np.asarray(d, np.float64)

    def q_in(self, k, qg, prev_net):
        return self.U.g7_q_in(k, 1.0, qg, prev_net)

    def channels(self, d, d_prev, u, un, q_in, k):
        return t2_channels(self.ops.kappa, self.ops.gamma, self.ops.dx, d, d_prev, u, un, self.h, q_in, k, self.dt)

    def peak(self):
        return self.U.device_peak_bytes()


def t2_channels(kappa_fn, gamma, dx, d, d_prev, u, un, h, q_in, k, dt):
    """t2_prep.one_record's own call of v2_unroll.pass_inputs (RAW meta: sigma 1, mu 0, sd 1) -> (channels 0..18
    float32, s (5,), the 4 raw constants, the 3 raw extras)"""
    import jax.numpy as jnp
    import v2_unroll as U
    kap = kappa_fn(jnp.asarray(u))
    ch, sk, c4, e3 = U.pass_inputs(C.RAW_META, jnp.asarray(d), jnp.asarray(d_prev), jnp.asarray(u), jnp.asarray(un), kap,
                                   gamma, h, dx, q_in, k, dt)
    return (np.asarray(ch[0:19]).astype(np.float32), np.asarray(sk, np.float64), np.asarray(c4, np.float64),
            np.asarray(e3, np.float64))


def make_engine(X, case):
    import t2_prep as TP
    cfg = TP.load_cfg(X.config)
    return Engine(cfg, case, X.p("casebuild", case))


# ================================================================================================ the case child
def case_cmd(X, case, smoke_rung=None, tol_a_d=None, a_d_scale=None):
    """every rung of one case without a done marker (the smoke rung first); rc 0 / 5 (a gating check) / 4"""
    guard_case(case)
    rows = [r for r in plan_rows(X) if r["case"] == case]
    if not rows:
        raise SystemExit("afg case: no records of %s in the plan" % case)
    rungs = sorted({r["N"] for r in rows})
    if smoke_rung is not None:
        if smoke_rung not in rungs:
            raise SystemExit("afg case: smoke rung %s is not a rung of %s" % (smoke_rung, case))
        rungs = [smoke_rung] + [N for N in rungs if N != smoke_rung]
    todo = [N for N in rungs if not rung_done(X, case, N)]
    sm = X.p("done", "smoke_%s.json" % case)
    if not todo:
        say("%s: every rung done already" % case)
        return 0
    corr = Corrector(X.corrector)
    bref = b_rids(X)
    eng = make_engine(X, case)
    say("%s: engine %s built in %.0f s; %d rungs to do of %d; corrector %s (%s)" % (
        case, eng.kind, getattr(eng, "build_s", 0.0), len(todo), len(rungs), corr.name, corr.sha[:12]))
    kw = dict(tol_a_d=TOL_A if tol_a_d is None else float(tol_a_d), a_d_scale=a_d_scale or "d")
    kw["scorers"] = [(nm, Corrector(p_)) for nm, p_ in X.score_list()]            # AFG2
    ex = getattr(eng, "exit", None)
    say("%s: AFG2 scoring %s; exit rule %s" % (case, ["%s %s" % (nm, sc.sha[:12]) for nm, sc in kw["scorers"]],
                                              ex.info() if ex is not None else "NOT AVAILABLE (%s): its columns stay "
                                              "empty" % getattr(eng, "exit_why", None)))
    if ex is not None and ex.info()["budget_flag"]:
        say("%s: FLAG: the scheme's exit budget is %s, the verdicts use %d" % (case, ex.sch_budget, EXIT_BUDGET))
    for N in todo:
        ok, stat = do_rung(X, eng, corr, [r for r in rows if r["N"] == N], bref, **kw)
        if N == smoke_rung and not (rjson(sm) or {}).get("ok"):
            ck = stat["checks"]
            real = ck["a"]["compared"] >= 1 and (bref is None or ck["b"]["compared"] >= 1) and ck["c"]["arrays"] >= 1
            wjson(sm, dict(ok=bool(ok and real), case=case, rung=N, checks=ck, not_vacuous=bool(real),
                           peak_bytes=stat["peak_bytes"], rss_bytes=stat["rss_bytes"], build_s=getattr(eng, "build_s", None),
                           wall_s=stat["wall_s"], n=stat["n"], n_bad=stat["n_bad"], engine=eng.kind))
            if not (ok and real):
                say("%s: SMOKE FAILED on rung %d: STOP" % (case, N))
                return RC_GATE
            go, t0 = X.p("done", "smoke_go.json"), time.time()
            while not os.path.exists(go):
                if os.path.exists(X.p("done", "smoke_stop.json")) or time.time() - t0 > GO_WAIT_S:
                    say("%s: no go after the smoke: STOP" % case)
                    return RC_GATE
                time.sleep(min(2.0, POLL_S))
            continue
        if not ok:
            say("%s: a gating check failed on rung %d: STOP (done/gen_failed/%s.json)" % (case, N, rung_tag(case, N)))
            return RC_GATE
    return 0


# ================================================================================================ the driver
def env_case(X, case):
    for d in (BNV, os.path.join(S5, "nn2_inloop1", "cs16"), os.path.join(S5, "hermlocked"), V2):
        if d not in sys.path:
            sys.path.insert(1, d)
    import v2_job as VJ
    import t2_prep as TP
    return VJ.env_of(TP.load_cfg(X.config), case)


def _popen(cmd, env, log):
    os.makedirs(os.path.dirname(log), exist_ok=True)
    fh = open(log, "a")
    fh.write("\n== %s %s\n" % (time.strftime("%c"), " ".join(cmd)))
    fh.flush()
    return subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=SI)


def n_procs(n_cases, peak, rss, card_bytes=None, cpus=None, mem=None):
    """processes on the card (TO_LANE_016 changes 1 and 2, j4_drv's rule): n <= CPUs - 2; n x device peak x 1.2 <=
    0.92 x the card; n x host rss x 1.2 + 8 GB <= the job's memory"""
    import j4_drv as DR
    cpus = DR.ncpu() if cpus is None else cpus
    card_bytes = DR.card()[0] if card_bytes is None else card_bytes
    n = max(1, min(int(n_cases), int(cpus) - 2))
    by_cpu = n
    while n > 1 and peak and n * peak * DR.MEM_HEADROOM > DR.CARD_USE * card_bytes:
        n -= 1
    by_card = n
    n = DR.host_cap(n, 0, int(rss or 0), mem)
    return n, dict(cases=n_cases, cpus=cpus, by_cpu=by_cpu, card_bytes=card_bytes, device_peak_bytes=peak, by_card=by_card,
                   host_rss_bytes=rss, job_mem_bytes=(DR.job_mem_bytes() if mem is None else mem), by_host=n, n=n,
                   rule="n <= CPUs - 2; n x device peak x 1.2 <= 0.92 x card; n x host rss x 1.2 + 8 GB <= job memory")


def child_env(X, case, n_max, env_of=None):
    e = dict((env_of or env_case)(X, case))
    e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.2f" % (0.92 / max(1, n_max)),
             JAX_ENABLE_X64="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    return e


def child_argv(X, case, smoke_rung=None, extra=()):
    return [PY, "-B", os.path.join(CODE, "afg.py"), "case"] + X.args() + ["--case", case] + \
        (["--smoke-rung", str(int(smoke_rung))] if smoke_rung is not None else []) + list(extra)


def run_all(X, launch=None, env_of=None, extra=(), poll=POLL_S, limits=None):
    """plan -> smoke -> the rest -> report (module docstring)"""
    launch = launch or _popen
    if os.path.exists(X.p("done", "DONE")):
        say("DONE already")
        return 0
    rc, P = plan(X)                                      # the size rule first: a refusal writes nothing
    if rc:
        return rc
    os.makedirs(X.p("done"), exist_ok=True)
    os.makedirs(X.p("log"), exist_ok=True)
    rows = plan_rows(X)
    cases = sorted({r["case"] for r in rows})
    left = lambda c: [N for N in sorted({r["N"] for r in rows if r["case"] == c}) if not rung_done(X, c, N)]   # noqa: E731
    smoke = {} if X.no_arrays else {c: N for c, N, _a, _b in P["smoke"]}     # AFG2 --no-arrays: no smoke stage
    if os.path.exists(X.p("done", "smoke_stop.json")):
        os.replace(X.p("done", "smoke_stop.json"), X.p("done", "smoke_stop_%d.json" % int(time.time())))
    import j4_drv as DR
    n_max = max(1, min(len(cases), DR.ncpu() - 2, int(os.environ.get("AFG_NPROC") or 99)))   # AFG_NPROC: a lower cap
    live, rcs = {}, {}

    def start(c):
        live[c] = launch(child_argv(X, c, smoke.get(c), extra), child_env(X, c, n_max, env_of), X.p("log", "case_%s.log" % c))
        say("start %s%s" % (c, (" (smoke rung %d first)" % smoke[c]) if c in smoke else ""))

    def reap():
        for c in list(live):
            r = live[c].poll()
            if r is not None:
                rcs[c] = r
                del live[c]
                say("end %s rc %s" % (c, r))

    def stop_all(why):
        wjson(X.p("done", "smoke_stop.json"), dict(why=why, t=time.strftime("%F %T")))
        for pr in live.values():
            try:
                pr.terminate()
            except OSError:
                pass
        while live:
            time.sleep(poll)
            reap()
    # ---- smoke
    sm_json = lambda c: rjson(X.p("done", "smoke_%s.json" % c))           # noqa: E731
    if smoke and not (rjson(X.p("done", "smoke.json")) or {}).get("ok"):
        for c in smoke:                                  # a failed smoke of an earlier start is kept aside, not read
            old = sm_json(c)
            if old is not None and not old.get("ok"):
                os.replace(X.p("done", "smoke_%s.json" % c), X.p("done", "smoke_%s_failed_%d.json" % (c, int(time.time()))))
            start(c)
        while True:
            time.sleep(poll)
            reap()
            res = {c: sm_json(c) for c in smoke}
            failed = [c for c in smoke if (res[c] is not None and not res[c].get("ok")) or (c in rcs and res[c] is None)
                      or rcs.get(c)]
            if failed:
                stop_all("smoke failed: %s" % failed)
                wjson(X.p("done", "smoke.json"), dict(ok=False, failed=failed, results=res, rcs=rcs))
                say("SMOKE FAILED (%s): STOP, exit %d" % (failed, RC_GATE))
                return RC_GATE
            if all(res[c] is not None for c in smoke):
                break
        wjson(X.p("done", "smoke.json"), dict(ok=True, results=res, t=time.strftime("%F %T")))
        say("smoke passed: %s" % {c: (res[c]["rung"], res[c]["checks"]["a"]["max_dev_d_rel_u"], res[c]["checks"]["b"][
            "max_dev"], res[c]["checks"]["c"]["max_ne_dev"]) for c in smoke})
    res = {c: sm_json(c) or {} for c in smoke}
    peak = max([int(v.get("peak_bytes") or 0) for v in res.values()] + [0])
    rss = max([int(v.get("rss_bytes") or 0) for v in res.values()] + [0])
    n, info = n_procs(n_max, peak, rss, **(limits or {}))
    wjson(X.p("report", "processes.json"), dict(info, n_max_at_start=n_max, mem_fraction_per_process=0.92 / n_max,
                                                job=os.environ.get("SLURM_JOB_ID"),
                                                segment=os.environ.get("SLURM_RESTART_COUNT", "0")))
    say("processes on the card: %d (%s)" % (n, {k: info[k] for k in ("by_cpu", "by_card", "by_host")}))
    wjson(X.p("done", "smoke_go.json"), dict(t=time.strftime("%F %T"), n=n))
    # ---- every other (case, rung)
    queue = [c for c in sorted(cases, key=lambda c: -len(left(c))) if c not in live and c not in rcs and left(c)]
    queue += [c for c in rcs if rcs[c] == 0 and left(c) and c not in queue]         # (a smoke child that ended early)
    stop = False
    while queue or live:
        while queue and len(live) < n and not stop:
            start(queue.pop(0))
        time.sleep(poll)
        reap()
        if any(rcs.values()) and not stop:
            stop, queue = True, []
            say("a child failed (%s): no further case is started" % {c: r for c, r in rcs.items() if r})
    bad = {c: r for c, r in rcs.items() if r}
    if bad:
        report(X, final=False)
        return RC_GATE if RC_GATE in bad.values() else RC_CHILD
    return report(X)


# ================================================================================================ the report
def _med(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return (float(np.median(v)) if v else math.nan), len(v)


def _f(r, c):
    return C.fnum(r.get(c))


def report(X, final=True):
    rows = plan_rows(X)
    groups = sorted({(r["case"], r["N"]) for r in rows})
    done_g = [g for g in groups if rung_done(X, *g)]
    scal, stats = [], []
    for c, N in done_g:
        scal += C.read_csv(X.p("parts", "scalars", rung_tag(c, N) + ".csv"))
        stats.append(rjson(marker(X, c, N)))
    os.makedirs(X.p("report"), exist_ok=True)
    complete = len(done_g) == len(groups)
    names = [nm for nm, _p in X.score_list()]
    if scal:
        write_csv(X.p("report", "afg_scalars.csv"), scal, SCAL_COLS + afg2_cols(names))
    cases = sorted({r["case"] for r in rows})
    merged = {}
    for st in STAGES:                                    # the prep csv of a case once all its rungs are done
        for c in cases:
            gs = [g for g in groups if g[0] == c]
            if not all(g in done_g for g in gs):
                continue
            pr = []
            for g in gs:
                f = X.p(st, "prep_parts", rung_tag(*g) + ".csv")
                if os.path.exists(f):
                    pr += C.read_csv(f)
            if pr:
                os.makedirs(X.p(st, "prep"), exist_ok=True)
                with open(X.p(st, "prep", "%s.csv" % c) + ".tmp", "w", newline="") as fh:
                    import csv
                    wr = csv.DictWriter(fh, fieldnames=prep_cols(), extrasaction="ignore")
                    wr.writeheader()
                    wr.writerows(sorted(pr, key=lambda r: (r["split"], int(r["row"]))))
                os.replace(X.p(st, "prep", "%s.csv" % c) + ".tmp", X.p(st, "prep", "%s.csv" % c))
                merged[(st, c)] = len(pr)
    # ---- checks a, b, c over the finished rungs
    fin = lambda col: [x for x in (_f(r, col) for r in scal) if math.isfinite(x)]      # noqa: E731
    bref = b_rids(X)
    got_b = {r["rid"] for r in scal if math.isfinite(_f(r, "b_dev"))}
    plan_rids = {r["rid"] for r in rows}
    b_want = set(bref or {}) & plan_rids if X.rungs is not None else set(bref or {})   # AFG2 --rungs: the plan's rows
    b_missing = sorted(b_want - got_b) if complete else []
    b_not_in_plan = sorted(set(bref or {}) - plan_rids)
    layout = {}
    if complete and not X.no_arrays:
        for st in STAGES:
            try:
                ls = C.load_scalars(X.p(st))
                layout[st] = {sp: len(ls[sp][0]) for sp in SPLITS}
            except SystemExit as ex:
                layout[st] = "FAILED: %s" % ex
    want_rows = (rjson(X.p("plan", "plan.json")) or {}).get("rows")
    chk = dict(
        complete=complete, rungs_done=len(done_g), rungs=len(groups), records=len(scal), records_planned=len(rows),
        a=dict(pairs=sum(int(r["a_pair"]) for r in scal), compared=len(fin("a_dev_d")),
               max_dev_u=max(fin("a_dev_u") or [math.nan]), max_dev_d_rel_d=max(fin("a_dev_d") or [math.nan]),
               max_dev_d_rel_u=max(fin("a_dev_d_over_u") or [math.nan]),
               max_dev_u_over_d=max(fin("a_dev_u_over_d") or [math.nan]),
               max_dev_u_if_update_dep=max(fin("a_dev_u_dep") or [math.nan]),
               max_dev_u_if_update_tight=max(fin("a_dev_u_tight") or [math.nan]),
               ok=all((s or {}).get("checks", {}).get("a", {}).get("ok") for s in stats)),
        b=dict(rows_in_file_first=(None if bref is None else len(bref)), compared=len(got_b),
               max_dev=max(fin("b_dev") or [math.nan]), missing=b_missing[:20], n_missing=len(b_missing),
               not_first_gate_open_records_of_run_2=b_not_in_plan[:20], tol=TOL_B, file=X.rec_csv,
               ok=bool(all((s or {}).get("checks", {}).get("b", {}).get("ok") for s in stats) and not b_missing)),
        c=dict(arrays=sum(len(fin("c_ne_dev_" + st)) for st in STAGES),
               max_ne_dev=max(fin("c_ne_dev_after1") + fin("c_ne_dev_after2") or [math.nan]), tol=CF.NE_TOL,
               layout_rows=layout, planned_rows=want_rows,
               ok=bool(all((s or {}).get("checks", {}).get("c", {}).get("ok") for s in stats)
                       and (not complete or layout == want_rows))),
        flagged=[dict(rid=r["rid"], why=r["why"]) for r in scal if r.get("why")][:100],
        n_flagged=sum(1 for r in scal if r.get("why")),
        engines=sorted({(s or {}).get("engine") for s in stats}),
        update=X.update, corrector=X.corrector, corrector_sha256=(scal[0]["corrector_sha256"] if scal else ""))
    na = not_applicable(X)                               # AFG2: reported as NOT APPLICABLE, never as a pass
    for k_, y in na.items():
        chk[k_] = dict(chk[k_], applicable=False, ok=None, why=y)
    a2s = [(s_ or {}).get("afg2") or {} for s_ in stats]
    nud = fin("nu_dev")
    chk["afg2"] = dict(score=[dict(name=nm, path=p_) for nm, p_ in X.score_list()],
                       score_sha256=sorted({json.dumps(a_.get("score"), sort_keys=True) for a_ in a2s}),
                       exit=sorted({json.dumps(a_.get("exit"), sort_keys=True, default=JC._jd) for a_ in a2s}),
                       exit_budget=EXIT_BUDGET, budget_flag=any((a_.get("exit") or {}).get("budget_flag") for a_ in a2s),
                       nu_dev_max=(max(nud) if nud else None), nu_dev_n=len(nud),
                       errors=sum(1 for r in scal if r.get("afg2_why")),
                       error_examples=[dict(rid=r["rid"], why=r["afg2_why"]) for r in scal if r.get("afg2_why")][:20],
                       seconds=sum((s_ or {}).get("seconds", {}).get("afg2", 0.0) for s_ in stats),
                       no_arrays=X.no_arrays, rungs=(None if X.rungs is None else sorted(X.rungs)),
                       rungs_without_records=((rjson(X.p("plan", "plan.json")) or {}).get("afg2") or {}).get(
                           "rungs_without_records"),
                       not_evaluated="the pre-tests (phi_pre_floor, phi_pre_theta) and the gate at the j = 2 pass")
    chk["ok"] = bool(complete and all(chk[k_]["ok"] for k_ in "abc" if k_ not in na)
                     and not (X.no_arrays and chk["afg2"]["errors"]))
    wjson(X.p("report", "checks.json"), chk)
    tf = table_f(scal, names, os.path.basename(X.corrector))
    write_csv(X.p("report", "afg_table_f.csv"), tf, TF_COLS)
    # ---- d: medians of r at the fire, j = 1, j = 2
    sx = {(c, N) for c, Ns in SX3 for N in Ns}
    grp = [("case", c, [r for r in scal if r["case"] == c]) for c in cases]
    grp += [("S-X3 rung", "%s N %d" % g, [r for r in scal if (r["case"], int(r["N"])) == g]) for g in sorted(sx)]
    grp += [("set", s_, [r for r in scal if r["set"] == s_]) for s_ in ("fit", "V", "H")]
    med = []
    for kind, name, g in grp:
        o = dict(kind=kind, group=name, n=len(g))
        for col in ("r_fire", "r_j1", "r_j2"):
            m, n = _med([_f(r, col) for r in g])
            v = [x for x in (_f(r, col) for r in g) if math.isfinite(x)]
            o.update({col + "_median": m, col + "_n": n, col + "_share_ge1": (float(np.mean(np.array(v) >= 1.0)) if v
                                                                              else math.nan)})
        o.update(sx3_ref_fire=SX3_REF["fire"], sx3_ref_j1=SX3_REF["j1"], sx3_ref_j2=SX3_REF["j2"])
        med.append(o)
    MC = ["kind", "group", "n"] + [c + s for c in ("r_fire", "r_j1", "r_j2") for s in ("_median", "_n", "_share_ge1")] + \
         ["sx3_ref_fire", "sx3_ref_j1", "sx3_ref_j2"]
    write_csv(X.p("report", "afg_medians_d.csv"), med, MC)
    # ---- e: bands of the plain-map rate at j = 2
    bands = []
    for kind, name, g in [("all", "all", scal)] + [("case", c, [r for r in scal if r["case"] == c]) for c in cases]:
        for which, gg in (("every record", g), ("after2 array records", [r for r in g if str(r["sel_after2"]) == "1"])):
            v = [r.get("band_j2") or "none (no j = 2 state)" for r in gg]
            o = dict(kind=kind, group=name, records=which, n=len(v))
            for b in ("0.4-0.6", "0.6-1", "other", "none (no j = 2 state)"):
                o["n_" + b] = sum(1 for x in v if x == b)
                o["share_" + b] = (o["n_" + b] / float(len(v))) if v else math.nan
            bands.append(o)
    BC = ["kind", "group", "records", "n"] + [p_ + b for b in ("0.4-0.6", "0.6-1", "other", "none (no j = 2 state)")
                                              for p_ in ("n_", "share_")]
    write_csv(X.p("report", "afg_bands_e.csv"), bands, BC)
    # ---- time
    tim = dict(rungs=len(stats), wall_sum_s=sum((s or {}).get("wall_s", 0.0) for s in stats),
               load_s=sum((s or {}).get("seconds", {}).get("load", 0.0) for s in stats),
               work_s=sum((s or {}).get("seconds", {}).get("work", 0.0) for s in stats),
               write_s=sum((s or {}).get("seconds", {}).get("write", 0.0) for s in stats),
               afg2_s=chk["afg2"]["seconds"],
               phi_calls=sum(int((s or {}).get("phi_calls") or 0) for s in stats),
               note="process seconds summed over the rungs; several processes share the card")
    wjson(X.p("report", "timing.json"), tim)
    with open(X.p("AFG_REPORT.md") + ".tmp", "w") as fh:
        fh.write("# AFG: after-fire records from the stored steps (TO_LANE_038)\n\n")
        fh.write("Corrector `%s` sha256 `%s`; update `%s`. Records %d of %d planned; rungs %d of %d.\n\n" % (
            X.corrector, chk["corrector_sha256"], X.update, len(scal), len(rows), len(done_g), len(groups)))
        fh.write("| Check | Result | Numbers |\n|---|---|---|\n")
        for k_ in sorted(na):
            fh.write("| %s | NOT APPLICABLE | %s |\n" % (k_, na[k_]))
        if "a" not in na:
            fh.write("| a | %s | pairs %d, compared %d, largest deviation u %.3e, d / |d| %.3e, d / |u| %.3e |\n" % (
                chk["a"]["ok"], chk["a"]["pairs"], chk["a"]["compared"], chk["a"]["max_dev_u"], chk["a"]["max_dev_d_rel_d"],
                chk["a"]["max_dev_d_rel_u"]))
        if "b" not in na:
            fh.write("| b | %s | compared %d of %s rows, largest deviation %.3e, missing %d |\n" % (
                chk["b"]["ok"], chk["b"]["compared"], chk["b"]["rows_in_file_first"], chk["b"]["max_dev"],
                chk["b"]["n_missing"]))
        if "c" not in na:
            fh.write("| c | %s | arrays %d, largest |e|_S deviation %.3e, rows %s |\n" % (
                chk["c"]["ok"], chk["c"]["arrays"], chk["c"]["max_ne_dev"], layout))
        fh.write("\n")
        fh.write("Medians of r (d), beside S-X3's %.3g / %.3g / %.3g (ladder stencil, marched):\n\n" % (
            SX3_REF["fire"], SX3_REF["j1"], SX3_REF["j2"]))
        fh.write("| Group | n | fire | j = 1 | j = 2 |\n|---|---|---|---|---|\n")
        for o in med:
            fh.write("| %s %s | %d | %.4g | %.4g | %.4g |\n" % (o["kind"], o["group"], o["n"], o["r_fire_median"],
                                                               o["r_j1_median"], o["r_j2_median"]))
        fh.write("\nShare of the j = 2 plain-map rate by band (e):\n\n| Group | Records | n | 0.4-0.6 | 0.6-1 | other |\n"
                 "|---|---|---|---|---|---|\n")
        for o in bands:
            fh.write("| %s | %s | %d | %.4g | %.4g | %.4g |\n" % (o["group"], o["records"], o["n"], o["share_0.4-0.6"],
                                                                 o["share_0.6-1"], o["share_other"]))
        fh.write("\nFlagged records: %d (report/checks.json). Files: report/afg_scalars.csv, report/afg_medians_d.csv, "
                 "report/afg_bands_e.csv, report/checks.json, report/timing.json, report/processes.json; arrays "
                 "after1/, after2/.\n" % chk["n_flagged"])
        write_f_section(fh, X, chk, tf, names)
    os.replace(X.p("AFG_REPORT.md") + ".tmp", X.p("AFG_REPORT.md"))
    say("report: %d / %d rungs, %d records; a %s b %s c %s" % (len(done_g), len(groups), len(scal), chk["a"]["ok"],
                                                              chk["b"]["ok"], chk["c"]["ok"]))
    if not final:
        return RC_CHILD
    if not chk["ok"]:
        say("report: not complete or a gating check failed: no DONE")
        return RC_GATE if complete else RC_CHILD
    if chk["engines"] != ["real"] and os.environ.get("AFG_TEST") != "1":
        say("report: engines %s are not the real one: no DONE" % chk["engines"])
        return RC_INPUT
    with open(X.p("done", "DONE"), "w") as fh:
        fh.write(time.strftime("%c") + "\n")
    say("DONE")
    return 0


# ================================================================================================ AFG2: table f
TF_Q = ("r_fire", "r_j2", "qD_fire", "qD_j2", "nc_j2")
TF_COLS = ["case", "N", "who", "file", "n"] + [q_ + x for q_ in TF_Q for x in ("_median", "_n")] + \
          ["share_qD_j2_gt_0p7", "exit_n", "exit_rej_n", "share_exit_rej_j2", "v3_none_n"] + list(SCHEAP_COLS) + \
          ["scheap_source"]


def table_f(scal, names, applied):
    """per (case, rung) and per 'who' (the applied corrector, the oracle e, each scoring stencil): medians of the
    quantities that exist for it, the share with qD_j2 > 0.7, the share the exit rule rejects at the j = 2 pass (among
    the records with a verdict); beside KHk0p0336_64 N 192 / 203 / 215 the solver's rejected counts as constants"""
    who = [("applied", applied, dict(r_fire="r_fire", r_j2="r_j2", qD_fire="qD_fire", qD_j2="qD_j2", nc_j2="nc_j2",
                                     ex="exit_rej_j2", v3="v3_j2")),
           ("oracle", "e (exact correction)", dict(qD_fire="qD_oracle_fire", qD_j2="qD_oracle_j2",
                                                   ex="exit_rej_oracle_j2", v3="v3_oracle_j2"))]
    who += [(s, s + ".npz", dict(r_fire="r_%s_fire" % s, r_j2="r_%s_j2" % s, qD_j2="qD_%s_j2" % s, nc_j2="nc_%s_j2" % s,
                                 ex="exit_rej_%s_j2" % s, v3="v3_%s_j2" % s)) for s in names]
    out = []
    for g in sorted({(r["case"], int(r["N"])) for r in scal}):
        rows = [r for r in scal if (r["case"], int(r["N"])) == g]
        for nm, fl, m in who:
            o = dict(case=g[0], N=g[1], who=nm, file=fl, n=len(rows))
            for q_ in TF_Q:
                if q_ in m:
                    o[q_ + "_median"], o[q_ + "_n"] = _med([_f(r, m[q_]) for r in rows])
            v = [x for x in (_f(r, m["qD_j2"]) for r in rows) if math.isfinite(x)]
            o["share_qD_j2_gt_0p7"] = float(np.mean(np.array(v) > QD_SHARE)) if v else math.nan
            e = [str(r.get(m["ex"])) for r in rows if str(r.get(m["ex"])) in ("0", "1")]
            o.update(exit_n=len(e), exit_rej_n=sum(1 for x in e if x == "1"),
                     share_exit_rej_j2=(sum(1 for x in e if x == "1") / float(len(e))) if e else math.nan,
                     v3_none_n=sum(1 for r in rows if r.get(m["v3"]) == "None:None"))
            if g in SCHEAP_REJ:
                o.update(dict(zip(SCHEAP_COLS, SCHEAP_REJ[g])), scheap_source=SCHEAP_SRC)
            out.append(o)
    return out


def write_f_section(fh, X, chk, tf, names):
    a2 = chk["afg2"]
    g_ = lambda o, c: ("%.4g" % o[c]) if isinstance(o.get(c), float) else ("" if o.get(c) is None else str(o[c]))  # noqa: E731
    fh.write("\n## AFG2 (TO_LANE_040 section 3): the rate the exit rule reads at a second fire\n\n")
    fh.write("Scalars only. Applied corrector `%s`; scoring stencils %s, scored on the states made by the applied "
             "corrector. qD at the fire = |d_upd + c|_S / |d_(k-1)|_S; qD at j = 2 = |d_(k+2) + c_2|_S / |d_(k+1)|_S; "
             "oracle = the exact correction e in place of c.\n\n" % (os.path.basename(X.corrector), names))
    fh.write("Exit rule: `integrators/scheme/hermlocked.exit_decide` on rhem3's own decision at pass k + 2, budget %d. "
             "NOT evaluated: %s. Scheme constants per case: %s.%s\n\n" % (
                 EXIT_BUDGET, a2["not_evaluated"], a2["exit"],
                 " FLAG: a scheme's own exit budget differs from %d." % EXIT_BUDGET if a2["budget_flag"] else ""))
    fh.write("Norm identity: largest |1 + |u0|_S - nu| / nu over %d records = %s. AFG2 errors: %d. AFG2 time: %.0f "
             "process seconds.%s\n\n" % (a2["nu_dev_n"], a2["nu_dev_max"], a2["errors"], a2["seconds"], (
                 " Rungs asked for without a record: %s." % a2["rungs_without_records"])
                 if a2["rungs_without_records"] else ""))
    fh.write("Table f (report/afg_table_f.csv), per case and rung; medians; share = share of the records with qD at "
             "j = 2 above %.1f; rejected = share the exit rule rejects among the records with a verdict.\n\n" % QD_SHARE)
    fh.write("| Case | N | Who | n | r fire | r j = 2 | qD fire | qD j = 2 | |c|_S j = 2 | share qD > %.1f | rejected "
             "(n) |\n|---|---|---|---|---|---|---|---|---|---|---|\n" % QD_SHARE)
    for o in tf:
        fh.write("| %s | %d | %s | %d | %s | %s | %s | %s | %s | %s | %s (%s of %s) |\n" % (
            o["case"], o["N"], o["who"], o["n"], g_(o, "r_fire_median"), g_(o, "r_j2_median"), g_(o, "qD_fire_median"),
            g_(o, "qD_j2_median"), g_(o, "nc_j2_median"), g_(o, "share_qD_j2_gt_0p7"), g_(o, "share_exit_rej_j2"),
            o["exit_rej_n"], o["exit_n"]))
    ks = [g for g in sorted(SCHEAP_REJ) if any((o["case"], o["N"]) == g for o in tf)]
    if ks:
        fh.write("\nRejected full-step attempts after a fire in the solver, %s:\n\n| Case | N | ladder LIN ALT 0.5 "
                 "(fit a) | A-L1 ALT 0.5 | A-L1 ALT 0.4 |\n|---|---|---|---|---|\n" % SCHEAP_SRC)
        for g in ks:
            fh.write("| %s | %d | %d | %d | %d |\n" % ((g[0], g[1]) + SCHEAP_REJ[g]))


# ================================================================================================ main
def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dry", "plan", "case", "report", "all"))
    ap.add_argument("--night", required=True)
    ap.add_argument("--sub", default="afg")
    ap.add_argument("--first", default=None, help="Test 2's run_2 (first gate-open prep); default the ORCD path")
    ap.add_argument("--data", default=None, help="arm A's data_r0; default the ORCD path")
    ap.add_argument("--corrector", default=None, help="<cf>/W/<task>.npz of j4_cf, or 'none' (c = 0); default A-L1")
    ap.add_argument("--rec-csv", default=None, help="the per-record file of check (b); default <cf>/rec/<task>.csv")
    ap.add_argument("--config", default=None)
    ap.add_argument("--update", default="dep", choices=("dep", "tight"))
    ap.add_argument("--case")
    ap.add_argument("--smoke-rung", type=int, default=None)
    ap.add_argument("--tol-a-d", type=float, default=None, help="check (a) tolerance on d (default 1e-10)")
    ap.add_argument("--a-d-scale", default=None, choices=("u", "d"),
                    help="check (a) on d: deviation relative to |d| (default, the order as written) or to |u| (lead review: literal reading is the default)")
    ap.add_argument("--score", nargs="*", default=None,
                    help="AFG2 scoring stencils: names of NIGHT/j4a/cf/W, LINa, or <cf>/W/<task>.npz paths; 'none'; "
                         "default LIN5 LIN4b D-L4first LINa")
    ap.add_argument("--lin", default=None, help="AFG2: the ladder's lin_W.npz (fit a = W_a); default NIGHT/lin/lin_W.npz")
    ap.add_argument("--rungs", nargs="*", default=None, help="AFG2: keep only these (case, rung): CASE:N,N ...")
    ap.add_argument("--no-arrays", action="store_true",
                    help="AFG2: scalars only (no memmap, no stage folder, no c = 0 path, no smoke)")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    X = Ctx(a.night, a.sub, a.first, a.data, a.corrector, a.config, a.rec_csv, a.update, a.score, a.lin, a.rungs,
            a.no_arrays)
    if a.cmd == "dry":
        return dry(X)
    if a.cmd == "plan":
        return plan(X)[0]
    if a.cmd == "case":
        return case_cmd(X, a.case, a.smoke_rung, a.tol_a_d, a.a_d_scale)
    if a.cmd == "report":
        return report(X)
    extra = (["--tol-a-d", repr(a.tol_a_d)] if a.tol_a_d is not None else []) + \
            (["--a-d-scale", a.a_d_scale] if a.a_d_scale else [])
    return run_all(X, extra=extra)


if __name__ == "__main__":
    sys.exit(main())
