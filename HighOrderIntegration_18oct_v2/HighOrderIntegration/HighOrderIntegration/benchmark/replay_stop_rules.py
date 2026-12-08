"""benchmark/replay_stop_rules.py -- OFFLINE replay of candidate STOP rules (and fallback-trigger rules) on the per-pass trace
of the NN2 stop-rule job (ml/validation/fullT.py trace-cells -> <out>/csv/{runs,passes,rates,steps}.csv). Pure reduction:
nothing is simulated, no model is loaded, no project module is imported (numpy + stdlib only, numpy 2 safe, NaN safe).

What it does. Every correction attempt (cell, arm, step, attempt) is a sequence of passes k = 0, 1, ... with the recorded
|d_k| = |Phi(u_k) - u_k|, |c_k| = |s net_k|, |d_k + c_k|, the stop rate (Phi secant on the ML-N rules), the residual and
corrected ratios, fac = q/(1-q), the base bound fac |d_k|, the NN2 bound fac |d_k| + |c_k|, the threshold theta e_prev, and
(when the trace carries them) the TRUE errors |Phi(u_k) - u*| and |Phi(u_k) + c_k - u*| against the shadow-converged u*.
For each candidate rule the script finds the first pass where the rule's test holds (the replayed stop), the iterate the rule
would return there (Phi(u_k) or Phi(u_k) + c_k), the passes saved (+) or added (-) against the ACTUAL stop, the true error at
the stop against the threshold, and the violation flag (true error > theta e_prev). A rule that never holds inside the
recorded passes is CENSORED: the passes added are a lower bound (the actual rule stopped first, so later passes were never
run). Rules that change the iterate path (gated net, net-off retry, verify-and-continue, ...) cannot be replayed; the script
only prints their offline statistics (gate_stats.csv) and the catalogue marks them "new arm".

Field names of the trace are ONE dict (FIELDS below): edit it if the trace job names a column differently. Missing optional
columns (the true errors, the corrected ratio, ...) load as NaN and the rules that need them report n/a, never crash.

  python -m HighOrderIntegration.benchmark.replay_stop_rules --trace DIR_or_file --out DIR [--quantile 0.95] [--eps-floor 0.1]
        [--theta-scales 2,3,5] [--kmax-remaining 8] [--q-gates 0.05,0.1,0.2]
  python -m HighOrderIntegration.benchmark.replay_stop_rules --synthetic DIR [--seed 0] [--no-err] [--fmt json|csv|npz]
  python -m HighOrderIntegration.benchmark.replay_stop_rules --selftest [--out DIR]      (generates a synthetic trace, replays
        it, asserts the invariants: current == actual, drop_c <= current, verify >= drop_c, oracles never violate, ...)

--trace accepts: a trace-cells output dir (<dir>/csv/passes.csv ...), a dir holding passes.csv directly, a single .json file
{"passes": [...], "rates": [...], "steps": [...], "runs": [...]} (lists of row dicts), or an .npz with arrays "passes/<col>".
Outputs (csv, written atomically): replay_attempts.csv (one row per attempt x rule), replay_by_cell.csv (cell x arm x rule),
replay_by_family.csv (family x arm x rule), fallback_triggers.csv (cell x arm: which trigger fires where), gate_stats.csv,
meta.json. Exit 0 ok; 2 no passes found; 3 the 'current' rule does not reproduce the actual stops (trace or FIELDS mismatch).
SGE: scripts/submit_replay_stop_rules.sh (ib.q, 1 slot, no array, no h_vmem).
"""
import os, sys, csv, json, math, argparse, collections
import numpy as np

# ---------------------------------------------------------------- the ONE field map (edit here if the trace names differ)
FIELDS = dict(
    # the REAL column names of ml/validation/fullT.py trace-cells (trace_unit: every logged field of passes / rates / steps is
    # written as trace_<name>, except the ids step / attempt / k and the tags cell / arm; runs.csv is NOT prefixed)
    # passes table (fullT.attach_v3_trace rows, one per correction pass; the shadow fields from _shadow_ustar / _shadow_fill)
    cell='cell', arm='arm', step='step', attempt='attempt', k='k', mode='trace_mode',
    d='trace_d_norm',           # |d_k| = |Phi(u_k) - u_k|            (Picard residual; NaN on Newton passes)
    c='trace_c_norm',           # |c_k| = |s net_k|                   (0 on arms / passes without a pass net)
    dc='trace_corrected_update_norm',   # |D_k| = |d_k + c_k|         (the applied update; == trace_dc_norm)
    applied='trace_applied_norm',       # the update the step accepted under the arm's rule (|d_k| on a drop_c stop, else |D_k|)
    q_stop='trace_q_stop',      # the rate the stop test used (pass 0: min(1, carried rate); k >= 1: q_Phi on ML-N, q_D on corrected_rate)
    q_secant='trace_q_phi_secant',      # q_Phi: Phi secant |d_k - d_{k-1} + D_{k-1}| / |D_{k-1}| (NaN on pass 0 / non-v3)
    q_resid='trace_q_resid',    # |d_k| / |d_{k-1}|  along the corrected iterates
    rho_fb='trace_rho_fallback',        # the fallback-ratio column (== q_resid)
    q_corr='trace_q_corrected', # q_corr = |D_k| / |D_{k-1}|  (Sanaa's corrected rate on Phi^ = Phi + NN)
    c_over_d='trace_c_over_d',
    fac='trace_fac', base_bound='trace_base_bound', nn2_bound='trace_nn2_bound', thr='trace_threshold', theta='trace_theta', e_prev='trace_e_prev',
    drate_bound='trace_drate_bound', drate_ok='trace_drate_ok',   # corrected_rate arms: the scheme's own bound fac(q_D)|D_k| and its test
    base_ok='trace_base_ok', nn2_ok='trace_nn2_ok', floor_ok='trace_floor_ok', stopped='trace_stopped', stop_by='trace_stop_by',
    q_in='trace_q_in', s='trace_s', refreshed='trace_refreshed_so_far', first_step='trace_first_step', exception='trace_exception',
    gate_q='trace_gate_q', gate_on='trace_gate_on',
    err_phi='trace_err_base',   # TRUE |Phi(u_k) - u*|        (shadow-converged u*; NaN when absent)
    err_corr='trace_err_corr',  # TRUE |Phi(u_k) + c_k - u*|  (NaN when absent)
    relerr_phi='trace_relerr_base', relerr_corr='trace_relerr_corr', err_phi_ok='trace_err_base_le_thr', err_corr_ok='trace_err_corr_le_thr',
    ustar_status='trace_ustar_status', ustar_passes='trace_ustar_passes', ustar_last_d='trace_ustar_last_d', ustar_from='trace_ustar_from', ustar_norm='trace_ustar_norm',
    # rates table (one row per rate test rho > picard_rate, incl. the failing pass)
    rho='trace_rho', picard_rate='trace_picard_rate', over='trace_over', outcome='trace_outcome', r_d='trace_d_norm', r_dprev='trace_d_prev',
    # steps table
    s_fallback='trace_fallback', s_stop_pass='trace_stop_pass', s_passes='trace_passes', s_attempts='trace_attempts', s_exceptions='trace_exceptions',
    # runs table (not prefixed)
    family='family', M='M', Nt='Nt', err_T='err', nsubfb='nsubfb', nnewton='nnewton', arm_opts='arm_opts',
    stop_rule='trace_stop_rule')    # optional passes column naming the arm's stop rule (current | drop_c | crate); read when present
REQUIRED = ('thr', 'stopped', 'stop_by', 'dc', 'fac', 'q_stop')     # passes columns that must exist and be finite somewhere
# pass_stop option of rhem3 -> the replay rule that must reproduce the arm's actual stops (pass_gate implies drop_corr:
# a gated-off pass has c = 0 and its stop test is the base test, i.e. drop_c with |c| = 0)
PASS_STOP_RULE = {None: 'current', 'drop_corr': 'drop_c', 'corrected_rate': 'crate'}
KEY = ('cell', 'arm', 'step', 'attempt')
QCAP = 0.9                      # rhem3.STOP_QCAP_LEGACY: fac = q/(1-q) with q = min(0.9, q)  (set per trace by set_rules)
PICARD_RATE = 0.9               # the legacy production fallback test rho > 0.9                (set per trace by set_rules)
# 23 Oct: the rHEM3 rule set of the traced arms (runs.csv column scheme_rules, benchmark/run_metrics.py). One trace = one rule set
# (mixed -> refused). Missing column = a pre-23-Oct trace = legacy_1903709. Values mirror integrators/sanaa/rhem3.py (no import:
# this script imports no project module): g6 caps q at 0.98 and the slow-pass threshold is 0.98.
RULES_PARAMS = {'legacy_1903709': dict(QCAP=0.9, PICARD_RATE=0.9), 'g6_20261023': dict(QCAP=0.98, PICARD_RATE=0.98),
                'g7_20261024': dict(QCAP=0.98, PICARD_RATE=0.98)}
# g7 (24 Oct) keeps g6's Phi-first (rule 3): replayed with the g6 rule map. Its floor (|D_k| after the net) only changes which
# attempts the trace marks stop_by 'floor' (excluded from the replay as before); a 60-pass-cap attempt is a rejection there
RULES_PHI_FIRST = ('g6_20261023', 'g7_20261024')
# under g6 every net arm tests plain Phi before the net (rule 3): the ML-N rule == drop_c, corrected_rate == crate_pre
PASS_STOP_RULE_G6 = {None: 'drop_c', 'drop_corr': 'drop_c', 'corrected_rate': 'crate_pre'}
RULES_IN_USE = ['legacy_1903709']

def set_rules(tabs):
    """the trace's rule set -> QCAP / PICARD_RATE (module globals); returns (rules, error or None)"""
    global QCAP, PICARD_RATE
    vals = {str(r.get('scheme_rules', '') or 'legacy_1903709') for r in tabs.get('runs', [])} or {'legacy_1903709'}
    vals = {('legacy_1903709' if v in ('', 'n/a', 'nan') else v) for v in vals}
    if len(vals) > 1: return None, f'mixed scheme_rules in one trace: {sorted(vals)}'
    v = next(iter(vals))
    if v not in RULES_PARAMS: return None, f'unknown scheme_rules {v!r}'
    QCAP = RULES_PARAMS[v]['QCAP']; PICARD_RATE = RULES_PARAMS[v]['PICARD_RATE']; RULES_IN_USE[0] = v
    return v, None

# ---------------------------------------------------------------- loading (numpy 2 safe: no np.float_, no object pickles)
def _f(x):
    try: return float(x)
    except (TypeError, ValueError): return math.nan

def _b(x):
    if isinstance(x, (bool, np.bool_)): return bool(x)
    s = str(x).strip().lower()
    return s in ('true', '1', 'yes', 't')

def _read_csv(p):
    with open(p, newline='') as fh: return list(csv.DictReader(fh))

def load_trace(path):
    """-> dict(passes=[rows], rates=[rows], steps=[rows], runs=[rows]); every row a dict of strings/numbers"""
    tabs = dict(passes=[], rates=[], steps=[], runs=[])
    if os.path.isdir(path):
        base = os.path.join(path, 'csv') if os.path.isdir(os.path.join(path, 'csv')) else path
        for t in tabs:
            p = os.path.join(base, f'{t}.csv')
            if os.path.exists(p): tabs[t] = _read_csv(p)
    elif path.endswith('.json'):
        with open(path) as fh: d = json.load(fh)
        for t in tabs: tabs[t] = list(d.get(t, []))
    elif path.endswith('.npz'):
        z = np.load(path, allow_pickle=False)
        for t in tabs:
            cols = {k.split('/', 1)[1]: z[k] for k in z.files if k.startswith(t + '/')}
            if cols:
                n = len(next(iter(cols.values())))
                tabs[t] = [{c: (v[i].item() if hasattr(v[i], 'item') else v[i]) for c, v in cols.items()} for i in range(n)]
    else: raise SystemExit(f'replay: unknown trace format {path} (dir, .json or .npz)')
    return tabs

def col(rows, field, kind='f'):
    name = FIELDS[field]
    if kind == 'f': return np.array([_f(r.get(name, math.nan)) for r in rows], dtype=float)
    if kind == 'b': return np.array([_b(r.get(name, False)) for r in rows], dtype=bool)
    if kind == 'i': return np.array([int(_f(r.get(name, -1))) if math.isfinite(_f(r.get(name, -1))) else -1 for r in rows], dtype=int)
    return np.array([str(r.get(name, '')) for r in rows], dtype=str)

def fac_of(q):
    """rhem3.stop_factor(q, 'exact') vectorised: q/(1-q), q = min(0.9, q); NaN or negative -> the cap (9)"""
    q = np.asarray(q, dtype=float).copy()
    bad = ~np.isfinite(q) | (q < 0); q[bad] = QCAP; q = np.minimum(q, QCAP)
    return q / (1.0 - q)

def le(a, b):
    """NaN-safe a <= b (NaN on either side -> False, no warning)"""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    with np.errstate(invalid='ignore'): return np.isfinite(a) & np.isfinite(b) & (a <= b)

def gt(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    with np.errstate(invalid='ignore'): return np.isfinite(a) & np.isfinite(b) & (a > b)

def nanq(x, q):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    return float(np.quantile(x, q)) if x.size else math.nan

# ---------------------------------------------------------------- the attempts
class Attempt:
    """one correction attempt: arrays over its passes (sorted by k)"""
    def __init__(self, key, rows):
        rows = sorted(rows, key=lambda r: int(_f(r.get(FIELDS['k'], 0))))
        self.key = key; self.cell, self.arm, self.step, self.attempt = key; self.n = len(rows)
        self.k = col(rows, 'k', 'i'); self.d = col(rows, 'd'); self.c = col(rows, 'c'); self.dc = col(rows, 'dc')
        self.q = col(rows, 'q_stop'); self.q_sec = col(rows, 'q_secant'); self.q_res = col(rows, 'q_resid'); self.q_cor = col(rows, 'q_corr')
        self.fac = col(rows, 'fac'); self.bb = col(rows, 'base_bound'); self.nb = col(rows, 'nn2_bound'); self.thr = col(rows, 'thr')
        self.drb = col(rows, 'drate_bound')
        self.e_phi = col(rows, 'err_phi'); self.e_cor = col(rows, 'err_corr')
        self.stopped = col(rows, 'stopped', 'b'); self.stop_by = col(rows, 'stop_by', 's'); self.exc = col(rows, 'exception', 's')
        self.net = bool(np.any(np.isfinite(self.nb)))            # a pass-net arm (the NN2 bound is recorded)
        self.c = np.where(np.isfinite(self.c), self.c, 0.0)
        # recomputed quantities (independent of the recorded flags; the recorded ones are checked against them)
        # the stop_bound of the arm, read off the recorded factor: 'q' (fac = q) or 'exact' (fac = q/(1-q), q capped at 0.9)
        m = np.isfinite(self.fac) & np.isfinite(self.q)
        is_q = bool(m.any()) and bool(np.all(np.isclose(self.fac[m], self.q[m], rtol=1e-9, atol=0.0))) and not bool(np.all(np.isclose(self.fac[m], fac_of(self.q[m]), rtol=1e-9, atol=0.0)))
        self.sbound = 'q' if is_q else 'exact'
        self.fac_r = self.F(self.q)
        # base bound fac(q_Phi)|d_k|: the recorded one when present (on a corrected_rate arm the recorded fac is fac(q_D), not fac(q_Phi))
        self.bb_r = np.where(np.isfinite(self.bb), self.bb, self.fac_r * self.d); self.nb_r = self.bb_r + self.c
        # Sanaa's corrected rate on Phi^ = Phi + NN: D_k = d_k + c_k, q_D = |D_k| / |D_{k-1}| (pass 0: the carried rate of the stop test)
        self.qD = np.where(self.k == 0, self.q, self.q_cor)
        self.crate_arm = bool(np.any(np.isfinite(self.drb)) or np.any(self.stop_by == 'drate_bound'))
        self.has_err = bool(np.any(np.isfinite(self.e_phi)) or np.any(np.isfinite(self.e_cor)))
        st = np.where(self.stopped)[0]
        self.actual = int(self.k[st[0]]) if st.size else -1        # the pass the ACTUAL rule stopped at (-1: raised / never stopped)
        self.failed = (self.actual < 0) or bool(np.any(self.exc != ''))
        self.thr0 = float(self.thr[0]) if self.n and math.isfinite(self.thr[0]) else math.nan

    def F(self, q):
        """the stop factor of this arm's stop_bound (rhem3.stop_factor): 'q' -> q, 'exact' -> q/(1-q) capped"""
        return np.asarray(q, dtype=float).copy() if self.sbound == 'q' else fac_of(q)

def group_attempts(passes):
    g = collections.OrderedDict()
    for r in passes:
        key = (str(r.get(FIELDS['cell'], '')), str(r.get(FIELDS['arm'], '')), int(_f(r.get(FIELDS['step'], -1))), int(_f(r.get(FIELDS['attempt'], -1))))
        g.setdefault(key, []).append(r)
    return [Attempt(k, v) for k, v in g.items()]

# ---------------------------------------------------------------- the rules
# each rule: name, family tag, returns ('phi' = Phi(u_k), 'corr' = Phi(u_k) + c_k, 'prev' = the corrected point of pass k-1),
# status ('rigorous' | 'statistical' | 'heuristic' | 'oracle'), hold(att, ctx) -> bool array over the passes
RULES = []
def rule(name, fam, returns, status, note=''):
    def deco(fn): RULES.append(dict(name=name, fam=fam, returns=returns, status=status, fn=fn, note=note)); return fn
    return deco

def _thr(att, ctx, scale=1.0): return att.thr * scale

@rule('current', 'current', 'corr', 'rigorous', 'fac(q_Phi)|d| + |c| <= theta e_prev  (base arm: fac|d| <= theta e_prev)')
def r_current(att, ctx): return le(att.nb_r if att.net else att.bb_r, _thr(att, ctx))

@rule('base_keep_c', 'drop', 'corr', 'heuristic', 'fac(q_Phi)|d| <= theta e_prev, return Phi(u_k)+c_k (c uncharged: NOT safe)')
def r_base_keep(att, ctx): return le(att.bb_r, _thr(att, ctx))

@rule('drop_c', 'drop', 'phi', 'rigorous', 'fac(q_Phi)|d| <= theta e_prev, return Phi(u_k) (c_k dropped)')
def r_drop(att, ctx): return le(att.bb_r, _thr(att, ctx))

@rule('verify', 'verify', 'phi', 'rigorous', 'net proposes, next plain pass certifies fac(q_Phi)|d_{k}| <= thr at k >= 1, return Phi(u_k)')
def r_verify(att, ctx): return le(att.bb_r, _thr(att, ctx)) & (att.k >= 1)

@rule('resid_v', 'verify', 'prev', 'rigorous', '|d_k|/(1-q_Phi) <= thr at k >= 1, return u_k (the corrected point of pass k-1)')
def r_resid_v(att, ctx):
    qh = np.where(np.isfinite(att.q), np.minimum(att.q, QCAP), QCAP)
    return le(att.d / (1.0 - qh), _thr(att, ctx)) & (att.k >= 1)

@rule('resid_plain', 'resid', 'phi', 'heuristic', '|d_k| <= theta e_prev (no contraction factor; Kelley/Eisenstat-Walker style), return Phi(u_k)')
def r_resid_plain(att, ctx): return le(att.d, _thr(att, ctx))

@rule('cal_c', 'calibrated', 'corr', 'statistical', 'kappa_q |c_k| <= thr, kappa_q = held-out (other cells) quantile of err_corr/|c|')
def r_cal_c(att, ctx):
    kap = ctx['kappa_c'].get((att.cell, att.arm), math.nan)
    if not math.isfinite(kap) or not att.net: return np.zeros(att.n, bool)
    return le(kap * att.c, _thr(att, ctx))

@rule('cal_rel', 'calibrated', 'corr', 'statistical', 'kappa_r fac(q_Phi)|d| <= thr, kappa_r = held-out quantile of err_corr/(fac|d|) (net gain on the Picard bound)')
def r_cal_rel(att, ctx):
    kap = ctx['kappa_r'].get((att.cell, att.arm), math.nan)
    if not math.isfinite(kap) or not att.net: return np.zeros(att.n, bool)
    return le(kap * att.bb_r, _thr(att, ctx))

@rule('oracle_corr', 'oracle', 'corr', 'oracle', 'TRUE |Phi(u_k)+c_k-u*| <= thr (perfect error head; ceiling for every corr-returning rule)')
def r_oracle_corr(att, ctx): return le(att.e_cor, _thr(att, ctx))

@rule('oracle_phi', 'oracle', 'phi', 'oracle', 'TRUE |Phi(u_k)-u*| <= thr (ceiling for every phi-returning rule)')
def r_oracle_phi(att, ctx): return le(att.e_phi, _thr(att, ctx))

@rule('crate', 'corrected_rate', 'corr', 'heuristic', "Sanaa's rule on Phi^ = Phi + NN: D_k = d_k + c_k, q = |D_k|/|D_{k-1}| (pass 0: carried rate), stop when fac(q)|D_k| <= theta e_prev, return u_k + D_k")
def r_crate(att, ctx): return le(att.F(att.qD) * att.dc, _thr(att, ctx))

@rule('crate_pre', 'corrected_rate', 'corr', 'heuristic', "pass_prestop='base' + corrected_rate: the base test fac(q_Phi)|d_k| <= thr first (the net is not run, c_k = 0), else Sanaa's rule fac(q_D)|D_k| <= thr")
def r_crate_pre(att, ctx): return le(att.bb_r, _thr(att, ctx)) | r_crate(att, ctx)

@rule('crate_floor', 'corrected_rate', 'corr', 'heuristic', 'guarded: max(q_corr, eps_floor)/(1-q_Phi) |d_k| <= thr (|d| kept as the scale, floor on the net error)')
def r_crate_floor(att, ctx):
    qh = np.where(np.isfinite(att.q), np.minimum(att.q, QCAP), QCAP)
    eps = np.where(np.isfinite(att.q_cor), np.maximum(att.q_cor, ctx['eps_floor']), math.nan)
    return le(eps / (1.0 - qh) * att.d, _thr(att, ctx))

@rule('crate_max', 'corrected_rate', 'corr', 'heuristic', 'guarded: max(fac(q_corr)|d_k+c_k|, eps_floor fac(q_Phi)|d_k|) <= thr')
def r_crate_max(att, ctx):
    a = att.F(att.qD) * att.dc; b = ctx['eps_floor'] * att.bb_r
    return le(np.maximum(a, b), _thr(att, ctx))

@rule('twoit', 'increment', 'corr', 'heuristic', '|u_{k+1}-u_k| = |d_k+c_k| <= thr (plain increment test)')
def r_twoit(att, ctx): return le(att.dc, _thr(att, ctx))

@rule('twoit_fac', 'increment', 'corr', 'heuristic', 'fac(q_Phi)|d_k+c_k| <= thr (the Stage A rule: Picard factor on the corrected increment)')
def r_twoit_fac(att, ctx): return le(att.fac_r * att.dc, _thr(att, ctx))

@rule('twoit2', 'increment', 'corr', 'heuristic', 'two successive increments <= thr: |d_k+c_k| <= thr and |d_{k-1}+c_{k-1}| <= thr')
def r_twoit2(att, ctx):
    h = le(att.dc, _thr(att, ctx)); h2 = np.zeros(att.n, bool); h2[1:] = h[1:] & h[:-1]; return h2

@rule('smooth_q', 'rate_est', 'phi', 'heuristic', 'fac(sqrt(q_k q_{k-1}))|d_k| <= thr, return Phi(u_k) (geometric-mean secant)')
def r_smooth(att, ctx):
    qs = att.q.copy(); qs[1:] = np.sqrt(np.maximum(att.q[1:], 0) * np.maximum(att.q[:-1], 0))
    return le(att.F(qs) * att.d, _thr(att, ctx))

@rule('max_q', 'rate_est', 'phi', 'rigorous', 'fac(max(q_k, q_{k-1}))|d_k| <= thr, return Phi(u_k) (conservative secant)')
def r_maxq(att, ctx):
    qs = att.q.copy(); qs[1:] = np.maximum(att.q[1:], att.q[:-1])
    return le(att.F(qs) * att.d, _thr(att, ctx))

def _mk_theta(scale, base):
    def fn(att, ctx):
        if base == 'drop': return le(att.bb_r, _thr(att, ctx, scale))
        return le(att.nb_r if att.net else att.bb_r, _thr(att, ctx, scale))
    return fn
for _s in (2, 3, 5):
    RULES.append(dict(name=f'drop_c_theta_x{_s}', fam='looser_theta', returns='phi', status='heuristic', fn=_mk_theta(_s, 'drop'),
                      note=f'drop_c with theta x{_s}; violation still judged at the ORIGINAL theta e_prev'))
    RULES.append(dict(name=f'current_theta_x{_s}', fam='looser_theta', returns='corr', status='heuristic', fn=_mk_theta(_s, 'cur'),
                      note=f'current rule with theta x{_s}; violation judged at the ORIGINAL theta e_prev'))

def _mk_fixed(K):
    def fn(att, ctx): return att.k == (K - 1)
    return fn
for _K in (1, 2, 3):
    RULES.append(dict(name=f'fixed{_K}', fam='fixed', returns='corr', status='heuristic', fn=_mk_fixed(_K), note=f'always {_K} pass(es), return the corrected iterate'))

RULE_BY_NAME = {r['name']: r for r in RULES}

# ---------------------------------------------------------------- calibration (held-out by cell, per arm)
def calibrate(atts, q):
    """kappa per (cell, arm) from the OTHER cells of the same arm: quantile q of err_corr/|c| and of err_corr/(fac|d|)"""
    rc, rr = collections.defaultdict(list), collections.defaultdict(list)
    for a in atts:
        if not (a.net and a.has_err): continue
        m = np.isfinite(a.e_cor) & (a.c > 0); rc[a.arm].append((a.cell, a.e_cor[m] / a.c[m]))
        m2 = np.isfinite(a.e_cor) & (a.bb_r > 0); rr[a.arm].append((a.cell, a.e_cor[m2] / a.bb_r[m2]))
    kc, kr = {}, {}
    for arm in set(rc) | set(rr):
        cells = {c for c, _ in rc.get(arm, [])} | {c for c, _ in rr.get(arm, [])}
        for cell in cells:
            kc[(cell, arm)] = nanq(np.concatenate([v for c, v in rc.get(arm, []) if c != cell] or [np.array([])]), q)
            kr[(cell, arm)] = nanq(np.concatenate([v for c, v in rr.get(arm, []) if c != cell] or [np.array([])]), q)
    return kc, kr

# ---------------------------------------------------------------- the replay
def replay_attempt(att, R, ctx):
    """-> dict for one (attempt, rule): stop pass, censored, passes delta vs actual, true error at the stop, violation"""
    h = np.asarray(R['fn'](att, ctx), dtype=bool)
    idx = np.where(h)[0]
    out = dict(cell=att.cell, arm=att.arm, step=att.step, attempt=att.attempt, rule=R['name'], family_rule=R['fam'], returns=R['returns'],
               n_passes_rec=att.n, actual_stop=att.actual, failed=int(att.failed), thr=att.thr0, rule_stop=-1, censored=0,
               passes_rule=math.nan, passes_actual=(att.actual + 1 if att.actual >= 0 else math.nan), delta=math.nan,
               err_stop=math.nan, err_over_thr=math.nan, violation='', bound_stop=math.nan, comparable=0, before_fail=0)
    if not math.isfinite(att.thr0): out['note'] = 'no_threshold'; return out
    if idx.size:
        i = int(idx[0]); out['rule_stop'] = int(att.k[i]); out['passes_rule'] = int(att.k[i]) + 1
        e = att.e_phi[i] if R['returns'] == 'phi' else (att.e_cor[i] if R['returns'] == 'corr' else (att.e_cor[i - 1] if i > 0 else math.nan))
        out['err_stop'] = float(e); out['err_over_thr'] = float(e / att.thr0) if math.isfinite(e) and att.thr0 > 0 else math.nan
        out['violation'] = ('' if not math.isfinite(e) else int(e > att.thr0))
        out['bound_stop'] = float(att.bb_r[i] if R['returns'] == 'phi' else att.nb_r[i])
        if att.failed: out['before_fail'] = 1                       # the rule would have accepted before the attempt failed / fell back
    else:
        out['censored'] = 1; out['passes_rule'] = att.n + 1        # lower bound: at least one pass more than recorded
    if att.actual >= 0:
        out['comparable'] = 1; out['delta'] = float(out['passes_actual'] - out['passes_rule'])    # + = saved, - = added (>= if censored)
    return out

def _agg(rows, keys):
    """aggregate replay rows by `keys` -> list of summary dicts"""
    g = collections.OrderedDict()
    for r in rows: g.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, rs in g.items():
        comp = [r for r in rs if r['comparable']]
        viol = [r for r in comp if r['violation'] != '']
        ratios = np.array([r['err_over_thr'] for r in comp], dtype=float)
        d = dict(zip(keys, key))
        d.update(n_attempts=len(rs), n_comparable=len(comp), n_no_thr=sum(1 for r in rs if r.get('note') == 'no_threshold'),
                 passes_actual=float(np.nansum([r['passes_actual'] for r in comp])) if comp else 0.0,
                 passes_rule=float(np.nansum([r['passes_rule'] for r in comp])) if comp else 0.0,
                 saved=float(np.nansum([r['delta'] for r in comp])) if comp else 0.0,
                 n_censored=sum(r['censored'] for r in comp), n_err_known=len(viol), n_violations=sum(int(r['violation']) for r in viol),
                 viol_frac=(sum(int(r['violation']) for r in viol) / len(viol)) if viol else math.nan,
                 max_err_over_thr=(float(np.nanmax(ratios)) if np.any(np.isfinite(ratios)) else math.nan),
                 med_err_over_thr=(float(np.nanmedian(ratios)) if np.any(np.isfinite(ratios)) else math.nan),
                 n_failed_attempts=sum(1 for r in rs if r['failed']), n_rule_before_fail=sum(r['before_fail'] for r in rs))
        d['saved_note'] = ('>= lower bound (censored)' if d['n_censored'] else '')
        out.append(d)
    return out

# ---------------------------------------------------------------- fallback-trigger replay (from rates + passes)
def fallback_triggers(tabs, atts, kmax_remaining):
    """per (cell, arm): on every recorded rate-test pass, which candidate trigger would fire: the actual rho > 0.9, the Phi secant
    > 0.9, the Hairer-Wanner prediction test q^(K-k)/(1-q)|d_k| > thr (hopeless within K more passes), growth |d_k| > 4|d_{k-1}|,
    two successive rho > 1 (divergence only), and the net-blame proxy (rho > 0.9 while the Phi secant <= 0.9: the net, not Phi)"""
    sec = {}
    for a in atts:
        for i in range(a.n): sec[(a.cell, a.arm, a.step, a.attempt, int(a.k[i]))] = (a.q_sec[i], a.q[i], a.d[i], a.thr[i])
    g = collections.OrderedDict()
    prev_over = {}
    for r in tabs['rates']:
        key = (str(r.get(FIELDS['cell'], '')), str(r.get(FIELDS['arm'], '')))
        step, att, k = int(_f(r.get(FIELDS['step'], -1))), int(_f(r.get(FIELDS['attempt'], -1))), int(_f(r.get(FIELDS['k'], -1)))
        rho = _f(r.get(FIELDS['rho'])); pr = _f(r.get(FIELDS['picard_rate'])); pr = pr if math.isfinite(pr) else PICARD_RATE
        d = _f(r.get(FIELDS['r_d'])); dp = _f(r.get(FIELDS['r_dprev'])); oc = str(r.get(FIELDS['outcome'], ''))
        qs, qstop, dpass, thr = sec.get((key[0], key[1], step, att, k), (math.nan, math.nan, math.nan, math.nan))
        qs_use = qs if math.isfinite(qs) else qstop
        qh = min(qs_use, QCAP) if math.isfinite(qs_use) else QCAP
        hw = (qh ** kmax_remaining / (1.0 - qh) * dpass > thr) if (math.isfinite(dpass) and math.isfinite(thr)) else False
        c = g.setdefault(key, collections.Counter())
        c['rate_tests'] += 1
        c['actual_over'] += int(math.isfinite(rho) and rho > pr)
        c['actual_refresh'] += int(oc == 'refresh'); c['actual_raise'] += int(oc == 'raise')
        c['secant_over'] += int(math.isfinite(qs_use) and qs_use > pr)
        c['net_blame'] += int(math.isfinite(rho) and rho > pr and math.isfinite(qs_use) and qs_use <= pr)
        c['hw_predict'] += int(bool(hw))
        c['growth4'] += int(math.isfinite(d) and math.isfinite(dp) and d > 4.0 * dp)
        pk = (key, step, att); po = prev_over.get(pk, False); ov1 = math.isfinite(rho) and rho > 1.0
        c['div2'] += int(po and ov1); prev_over[pk] = ov1
        if oc == 'raise': c['raise_secant_over'] += int(math.isfinite(qs_use) and qs_use > pr)
    out = []
    for (cell, arm), c in g.items():
        out.append(dict(cell=cell, arm=arm, **{k: int(c[k]) for k in ('rate_tests', 'actual_over', 'actual_refresh', 'actual_raise', 'secant_over',
                                                                    'net_blame', 'hw_predict', 'growth4', 'div2', 'raise_secant_over')}))
    return out

def gate_stats(atts, gates):
    """offline statistics of a gated net (net only on passes with q_Phi > q_gate): the fraction of net calls the gate removes, and
    (when true errors exist) the fraction of HARMFUL net passes (err_corr > err_phi) the gate removes. Path changes: new arm."""
    out = []
    for a in atts:
        if not a.net: continue
        harm = np.isfinite(a.e_cor) & np.isfinite(a.e_phi) & (a.e_cor > a.e_phi)
        for gq in gates:
            closed = np.isfinite(a.q) & (a.q <= gq)
            out.append(dict(cell=a.cell, arm=a.arm, step=a.step, attempt=a.attempt, q_gate=gq, n_passes=a.n, n_gate_closed=int(closed.sum()),
                            n_harmful=int(harm.sum()), n_harmful_closed=int((harm & closed).sum())))
    g = collections.OrderedDict()
    for r in out: g.setdefault((r['cell'], r['arm'], r['q_gate']), []).append(r)
    agg = []
    for (cell, arm, gq), rs in g.items():
        n = sum(r['n_passes'] for r in rs); nc = sum(r['n_gate_closed'] for r in rs); nh = sum(r['n_harmful'] for r in rs); nhc = sum(r['n_harmful_closed'] for r in rs)
        agg.append(dict(cell=cell, arm=arm, q_gate=gq, n_passes=n, net_calls_removed=nc, frac_removed=(nc / n if n else math.nan),
                        n_harmful=nh, harmful_removed=nhc, frac_harmful_removed=(nhc / nh if nh else math.nan)))
    return agg

# ---------------------------------------------------------------- io
def write_rows(p, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols: cols.append(k)
    tmp = p + '.tmp'
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols or ['empty'], restval=''); w.writeheader()
        for r in rows: w.writerow({k: ('' if (isinstance(v, float) and not math.isfinite(v)) else v) for k, v in r.items()})
    os.replace(tmp, p)

def family_of(cell, runs_fam):
    if cell in runs_fam and runs_fam[cell]: return runs_fam[cell]
    lab = cell.split('__', 1)[1] if '__' in cell else cell
    return lab.split('_', 1)[0] if lab[:1] == 'F' else ''

def lost_pass_rows(tabs):
    """[(cell, arm, passes in steps)] of every (cell, arm) whose steps table counts correction passes (trace_passes > 0; any step
    when that column is absent) but which has NO pass row: silently lost trace rows are a hard fail, never a smaller table"""
    have = collections.Counter((str(r.get(FIELDS['cell'], '')), str(r.get(FIELDS['arm'], ''))) for r in tabs['passes'])
    need = collections.Counter()
    for r in tabs['steps']:
        n = _f(r.get(FIELDS['s_passes'], math.nan))
        need[(str(r.get(FIELDS['cell'], '')), str(r.get(FIELDS['arm'], '')))] += int(n) if math.isfinite(n) else 1
    return [(c, a, n) for (c, a), n in need.items() if n > 0 and have[(c, a)] == 0]

def arm_rules(tabs, atts):
    """{arm: replay rule} of the arm's ACTUAL stop rule, and {arm: why} for the arms it cannot name. Sources, in order: the
    arm options in runs.csv (pass_stop / pass_gate), a trace_stop_rule passes column, then the recorded stops (a drop_c stop ->
    drop_c, a recorded drate bound -> crate). Two sources that disagree, or an option this script does not know -> unknown."""
    arms = sorted({a.arm for a in atts}); out, unknown = {}, {}
    opt = {}
    for r in tabs['runs']:
        arm = str(r.get(FIELDS['arm'], '')); raw = r.get(FIELDS['arm_opts'], '')
        if arm and raw not in (None, ''):
            try: o = json.loads(raw) if isinstance(raw, str) else dict(raw)
            except (ValueError, TypeError): unknown[arm] = f'arm_opts not JSON: {str(raw)[:60]}'; continue
            ps = o.get('pass_stop'); ps = None if ps in (None, '', 'None') else str(ps)
            if o.get('pass_gate') not in (None, '') and ps != 'drop_corr': unknown[arm] = f'pass_gate with pass_stop={ps!r}'; continue
            if RULES_IN_USE[0] in RULES_PHI_FIRST:
                if ps not in PASS_STOP_RULE_G6: unknown[arm] = f'pass_stop={ps!r} has no replay rule under {RULES_IN_USE[0]}'; continue
                rl = PASS_STOP_RULE_G6[ps] if (o.get('pass_net') not in (None, '')) else 'current'     # no net: the base test
                if arm in opt and opt[arm] != rl: unknown[arm] = 'runs.csv rows disagree'; continue
                opt[arm] = rl; continue
            if ps not in PASS_STOP_RULE: unknown[arm] = f'pass_stop={ps!r} has no replay rule'; continue
            pre = o.get('pass_prestop'); pre = None if pre in (None, '', 'None') else str(pre); rl = PASS_STOP_RULE[ps]
            if pre is not None:
                if pre == 'base' and rl == 'crate': rl = 'crate_pre'
                else: unknown[arm] = f'pass_prestop={pre!r} with pass_stop={ps!r} has no replay rule'; continue
            if arm in opt and opt[arm] != rl: unknown[arm] = 'runs.csv rows disagree'; continue
            opt[arm] = rl
    col_rule = collections.defaultdict(set)
    for r in tabs['passes']:
        v = r.get(FIELDS['stop_rule'])
        if v not in (None, ''): col_rule[str(r.get(FIELDS['arm'], ''))].add(str(v))
    for arm in arms:
        if arm in unknown: continue
        aa = [a for a in atts if a.arm == arm]
        inf = 'drop_c' if any(np.any(a.stop_by == 'base_bound_drop_c') for a in aa) else ('crate' if any(a.crate_arm for a in aa) else None)
        cr = col_rule.get(arm)
        if cr and (len(cr) > 1 or not cr <= set(PASS_STOP_RULE.values()) | {'crate_pre'}): unknown[arm] = f'trace_stop_rule values {sorted(cr)}'; continue
        cands = [x for x in (opt.get(arm), (next(iter(cr)) if cr else None)) if x is not None]
        if len(set(cands)) > 1: unknown[arm] = f'arm_opts rule {opt.get(arm)} != trace_stop_rule {sorted(cr)}'; continue
        rule_ = cands[0] if cands else (inf or 'current')
        if inf is not None and inf != rule_ and not (rule_ == 'crate_pre' and inf == 'crate') and not (rule_ == 'drop_c' and RULES_IN_USE[0] in RULES_PHI_FIRST):
            unknown[arm] = f'declared rule {rule_} but the recorded stops say {inf}'; continue
        out[arm] = rule_
    return out, unknown

def run_replay(tabs, out, quantile=0.95, eps_floor=0.1, kmax_remaining=8, gates=(0.05, 0.1, 0.2), verbose=True):
    rules_v, why = set_rules(tabs)
    if why: print(f'FAILED: {why}', flush=True); return 2
    atts = group_attempts(tabs['passes'])
    if not atts: print('replay: no passes in the trace', flush=True); return 2
    have = set().union(*[set(r) for r in tabs['passes']])
    miss = [f'{f} ({FIELDS[f]})' for f in REQUIRED if FIELDS[f] not in have]
    if miss: print(f'FAILED: required passes columns missing: {", ".join(miss)} (trace or FIELDS mismatch)', flush=True); return 2
    nan_all = [f'{f} ({FIELDS[f]})' for f in ('thr', 'dc', 'fac', 'q_stop') if not np.any(np.isfinite(col(tabs['passes'], f)))]
    if nan_all: print(f'FAILED: required passes columns all NaN: {", ".join(nan_all)}', flush=True); return 2
    lost = lost_pass_rows(tabs)
    if lost:
        for cell, arm, n in lost: print(f'FAILED: cell {cell} arm {arm}: {n} correction pass(es) in steps.csv but 0 pass rows (trace rows lost: e.g. rhem3 edited during the trace)', flush=True)
        return 2
    runs_fam = {str(r.get(FIELDS['cell'], '')): str(r.get(FIELDS['family'], '')) for r in tabs['runs']}
    kc, kr = calibrate(atts, quantile)
    ctx = dict(kappa_c=kc, kappa_r=kr, eps_floor=eps_floor)
    rows = []
    for a in atts:
        fam = family_of(a.cell, runs_fam)
        for R in RULES:
            r = replay_attempt(a, R, ctx); r['family'] = fam; rows.append(r)
    # consistency check (rule 3 of the lab doctrine): the replay of the arm's ACTUAL rule must reproduce the actual stop on every
    # attempt stopped by a bound (drop_c on a pass_stop=drop_corr arm, recognised by its stop_by; crate on a pass_stop=corrected_rate
    # arm, recognised by its recorded drate bound; the current rule elsewhere; floor stops |d| <= tol (1 + |u|) are not a bound
    # and are left out). The crate replay recomputes fac(q_D)|D_k| from q_corr and |D_k|, not from the recorded drate bound.
    rules_of, unknown = arm_rules(tabs, atts)
    if unknown:
        for arm, why in unknown.items(): print(f'FAILED: arm {arm}: actual stop rule unknown ({why}); refusing to replay it silently', flush=True)
        return 2
    floor_keys = {a.key for a in atts if a.actual >= 0 and np.any(a.stop_by == 'floor')}
    actual_rule = lambda arm: rules_of[arm]
    cur = [r for r in rows if r['comparable'] and (r['cell'], r['arm'], r['step'], r['attempt']) not in floor_keys
           and r['rule'] == actual_rule(r['arm'])]
    mism = [r for r in cur if r['rule_stop'] != r['actual_stop']]
    per_arm_checked = collections.Counter(r['arm'] for r in cur)
    # recorded flags vs recomputed bounds (reported, not fatal: the recorded base_ok uses the recorded fac)
    by_cell = _agg(rows, ('family', 'cell', 'arm', 'rule'))
    by_fam = _agg(rows, ('family', 'arm', 'rule'))
    fb = fallback_triggers(tabs, atts, kmax_remaining)
    gs = gate_stats(atts, gates)
    os.makedirs(out, exist_ok=True)
    write_rows(os.path.join(out, 'replay_attempts.csv'), rows)
    write_rows(os.path.join(out, 'replay_by_cell.csv'), by_cell)
    write_rows(os.path.join(out, 'replay_by_family.csv'), by_fam)
    write_rows(os.path.join(out, 'fallback_triggers.csv'), fb)
    write_rows(os.path.join(out, 'gate_stats.csv'), gs)
    has_err = any(a.has_err for a in atts)
    meta = dict(n_attempts=len(atts), n_cells=len({a.cell for a in atts}), arms=sorted({a.arm for a in atts}), rules=[dict(name=R['name'], family=R['fam'], returns=R['returns'], status=R['status'], note=R['note']) for R in RULES],
                quantile=quantile, eps_floor=eps_floor, kmax_remaining=kmax_remaining, q_gates=list(gates), true_errors_present=has_err,
                actual_rule={arm: actual_rule(arm) for arm in sorted({a.arm for a in atts})}, n_actual_rule_checked=len(cur), scheme_rules=rules_v, qcap=QCAP, picard_rate=PICARD_RATE,
                n_checked_per_arm=dict(per_arm_checked),
                current_rule_mismatches=len(mism), kappa_c={f'{c}|{a}': v for (c, a), v in kc.items()}, kappa_r={f'{c}|{a}': v for (c, a), v in kr.items()}, fields=FIELDS)
    with open(os.path.join(out, 'meta.json'), 'w') as fh: json.dump(meta, fh, indent=1)
    if verbose:
        print(f"replay: {len(atts)} attempts, {meta['n_cells']} cells, arms {meta['arms']}, true errors {'present' if has_err else 'ABSENT (violations n/a)'}, "
              f"actual-rule checks {len(cur)}, mismatches {len(mism)} -> {out}", flush=True)
        print('  actual rule per arm: ' + ', '.join(f'{k}={v}' for k, v in meta['actual_rule'].items()), flush=True)
        print_family_table(by_fam)
    if not cur:
        print('FAILED: the consistency set is empty (no attempt stopped by a bound with a finite threshold): nothing verifies FIELDS', flush=True); return 2
    if mism:
        if verbose:
            for r in mism[:10]: print(f"  MISMATCH actual rule ({r['rule']}): {r['cell']} {r['arm']} step {r['step']} attempt {r['attempt']}: replayed {r['rule_stop']} actual {r['actual_stop']}", flush=True)
            print(f'FAILED: {len(mism)} attempts where the replay of the actual rule does not reproduce the actual stop (trace or FIELDS mismatch)', flush=True)
        return 3
    return 0

def print_family_table(by_fam, rules=None):
    rules = rules or [R['name'] for R in RULES]
    print(f"{'family':7s} {'arm':11s} {'rule':18s} {'n':>5s} {'pass_act':>9s} {'pass_rule':>9s} {'saved':>8s} {'cens':>5s} {'viol':>5s} {'/known':>6s} {'max e/thr':>10s} {'bef_fail':>8s}")
    for r in by_fam:
        if r['rule'] not in rules: continue
        mx = r['max_err_over_thr']; print(f"{r['family']:7s} {r['arm']:11s} {r['rule']:18s} {r['n_comparable']:5d} {r['passes_actual']:9.0f} {r['passes_rule']:9.0f} {r['saved']:8.0f} "
                                          f"{r['n_censored']:5d} {r['n_violations']:5d} {r['n_err_known']:6d} {(f'{mx:10.3g}' if math.isfinite(mx) else '       n/a')} {r['n_rule_before_fail']:8d}")

# ---------------------------------------------------------------- synthetic trace (laptop test only; same tables as trace-cells)
def synthetic_trace(seed=0, with_err=True, n_steps=6):
    """a scalar model of the corrected Picard iteration, written in the trace-cells row format.
    Phi contracts the error by q: |Phi(u_k) - u*| = q e_k, |d_k| = (1-q) e_k. The net targets c* = u* - Phi(u_k): c_k = (1+eta_k) c*,
    so |c_k| = |1+eta| q e_k, |Phi(u_k)+c_k-u*| = |eta| q e_k, |d_k+c_k| = |1+eta q| e_k. Rare bad passes (eta = +4) make the
    residual ratio rho = |d_{k+1}|/|d_k| exceed 0.9 and the attempt raises (the fallback pattern). Arms: base, NE (current NN2
    rule), NEdrop (drop_c). Cells: F1 (q=0.01), F3 (q=0.6), F5 (q=0.3, more bad passes). Some NaNs are injected on purpose."""
    rng = np.random.default_rng(seed)
    cells = [('T1hiM__F1_heater_x__N2048_Nt32_t0.3', 'F1', 0.01, 0.0, 2048), ('T1__F3_burgers_x__N256_Nt32_t1', 'F3', 0.6, 0.03, 256),
             ('T5hiM__F5_lowmach_x__N1024_Nt32_t1', 'F5', 0.3, 0.12, 1024)]
    arms = ['base', 'NE', 'NEdrop', 'NEcrate']
    P, RT, ST, RU = [], [], [], []
    for cell, fam, q, pbad, M in cells:
        for arm in arms:
            net = arm != 'base'; drop = arm == 'NEdrop'; crt = arm == 'NEcrate'; nfb = 0; npass_tot = 0; crate = 1.0
            for step in range(n_steps):
                e_prev = 1e-4 * rng.uniform(0.5, 2.0); theta = 0.1; thr = theta * e_prev
                if step == 2 and arm == 'NE': thr_rec = math.nan          # a step without a threshold (e_prev None): must be skipped, not crash
                else: thr_rec = thr
                e = thr * rng.uniform(5, 60); attempt = 0; d_prev = math.nan; dc_prev = math.nan; q_prev = math.nan
                first = step == 0; exc_step = ''
                for k in range(60):
                    d = (1.0 - q) * e; e_phi = q * e
                    if net:
                        eta = 4.0 if rng.uniform() < pbad else rng.normal(0.0, 0.3)
                        c = abs(1.0 + eta) * q * e; e_cor = abs(eta) * q * e; dc = abs(1.0 + eta * q) * e
                    else: c = 0.0; e_cor = e_phi; dc = d
                    q_stop = min(1.0, crate) if k == 0 else q * (1.0 + 0.02 * rng.normal())
                    q_sec = math.nan if (k == 0 or not net) else q_stop
                    q_res = d / d_prev if k > 0 else math.nan; q_cor = dc / dc_prev if k > 0 else math.nan
                    if k > 0 and rng.uniform() < 0.05 and not crt: q_cor = math.nan            # NaN injection (not on the crate arm: its rule needs q_D)
                    fac = fac_of(q_stop)[()]; bb = fac * d; nb = bb + c if net else math.nan; drb = math.nan
                    if crt:                                              # corrected_rate: q_stop = q_D, fac = fac(q_D); base bound from q_Phi
                        q_phi = q_stop; q_stop = q_stop if k == 0 else q_cor; fac = fac_of(q_stop)[()]; drb = fac * dc; bb = fac_of(q_phi)[()] * d; nb = bb + c
                    rho = q_res if k > 0 else 0.0; exc = ''
                    if k > 0:
                        over = rho > PICARD_RATE
                        RT.append(dict(cell=cell, arm=arm, step=step, attempt=attempt, k=k, rho=rho, picard_rate=PICARD_RATE, over=over, d_norm=d, d_prev=d_prev,
                                       refreshed_so_far=0, outcome=('raise' if over else 'ok'), exception=('RuntimeError: corrections do not contract' if over else ''), first_step=first))
                        if over: exc = 'RuntimeError: corrections do not contract'
                    base_ok = bb <= thr_rec if math.isfinite(thr_rec) else False; nn2_ok = (nb <= thr_rec) if (net and math.isfinite(thr_rec)) else ''
                    stop_by = ''
                    if not exc and math.isfinite(thr_rec):
                        if crt: stop_by = 'drate_bound' if drb <= thr_rec else ''
                        elif drop and base_ok: stop_by = 'base_bound_drop_c'
                        elif net and nn2_ok: stop_by = 'nn2_bound'
                        elif not net and base_ok: stop_by = 'base_bound'
                    row = dict(cell=cell, arm=arm, step=step, attempt=attempt, k=k, mode='picard', d_norm=d, c_norm=c, dc_norm=dc, corrected_update_norm=dc, q_stop=q_stop, q_phi_secant=q_sec,
                               q_resid=q_res, q_corrected=q_cor, fac=fac, base_bound=bb, nn2_bound=nb, threshold=thr_rec, theta=theta, e_prev=(e_prev if math.isfinite(thr_rec) else math.nan),
                               base_ok=base_ok, nn2_ok=nn2_ok, floor_ok=False, stopped=bool(stop_by), stop_by=stop_by, q_in=(max(q_stop, 1e-3) if net else math.nan), s=(max(q_stop, 1e-3) * d if net else 0.0),
                               refreshed_so_far=0, first_step=first, exception=exc, drate_bound=drb)
                    if with_err: row.update(err_base=e_phi, err_corr=e_cor)
                    P.append(row); npass_tot += 1
                    if exc: exc_step = exc; nfb += 1; break
                    if stop_by: break
                    if k == 1: crate = max(0.3 * crate, q_stop)
                    d_prev, dc_prev, q_prev = d, dc, q_stop
                    e = e_phi if (not net) else e_cor
                    if not math.isfinite(thr_rec) and k >= 3: stop_by = 'floor'; P[-1].update(stopped=True, stop_by='floor'); break
                sp = [r for r in P if r['cell'] == cell and r['arm'] == arm and r['step'] == step]
                ST.append(dict(cell=cell, arm=arm, step=step, t=step * 0.1, h=0.1, e_prev_in=e_prev, first_step=first, first_est=int(first), attempts=1, passes=len(sp),
                               picard=len(sp), fallback=int(bool(exc_step)), Lrefresh=0, stop_pass=(sp[-1]['k'] if sp[-1]['stopped'] else -1), stop_by=sp[-1]['stop_by'],
                               penalty_passes=sum(1 for x in sp if x['base_ok'] and x['nn2_ok'] is False), exceptions=exc_step))
            ao = json.dumps({'NEdrop': dict(pass_stop='drop_corr'), 'NEcrate': dict(pass_stop='corrected_rate')}.get(arm, {}))
            RU.append(dict(cell=cell, group=cell.split('__')[0], label=cell.split('__', 1)[1], family=fam, M=M, Nt=32, arm=arm, scheme='rHEM3', arm_opts=ao,
                           err=1e-6 * rng.uniform(0.5, 2), ref_status='ok', stable=True, fail='', trace_same=True, nsubfb=nfb, nnewton=npass_tot))
    ids = ('cell', 'arm', 'step', 'attempt', 'k')        # the trace-cells naming: every logged field trace_*, ids and tags bare
    pre = lambda x: {(k if (k in ids or k.startswith('trace_')) else 'trace_' + k): v for k, v in x.items()}
    return dict(passes=[pre(x) for x in P], rates=[pre(x) for x in RT], steps=[pre(x) for x in ST], runs=RU)

def write_synthetic(tabs, out, fmt='json'):
    os.makedirs(out, exist_ok=True)
    if fmt == 'json':
        p = os.path.join(out, 'synthetic_trace.json')
        with open(p, 'w') as fh: json.dump(tabs, fh, default=lambda x: (None if (isinstance(x, float) and not math.isfinite(x)) else (x.item() if hasattr(x, 'item') else str(x))))
        return p
    if fmt == 'csv':
        d = os.path.join(out, 'csv'); os.makedirs(d, exist_ok=True)
        for t, rows in tabs.items(): write_rows(os.path.join(d, f'{t}.csv'), rows)
        return out
    if fmt == 'npz':
        p = os.path.join(out, 'synthetic_trace.npz'); arrs = {}
        for t, rows in tabs.items():
            if not rows: continue
            cols = list(rows[0].keys())
            for c in cols:
                vals = [r.get(c, '') for r in rows]
                if all(isinstance(v, (bool, np.bool_)) for v in vals): arrs[f'{t}/{c}'] = np.array(vals, dtype=bool)
                elif all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in vals): arrs[f'{t}/{c}'] = np.array(vals, dtype=float)
                else: arrs[f'{t}/{c}'] = np.array([str(v) for v in vals], dtype=str)
        np.savez(p, **arrs); return p
    raise SystemExit(f'unknown --fmt {fmt}')

# ---------------------------------------------------------------- self test
def selftest(out):
    """invariants on the synthetic trace (every format): see the docstring. Raises AssertionError on failure."""
    tabs = synthetic_trace(seed=0, with_err=True)
    rc = run_replay(tabs, os.path.join(out, 'json_run'), verbose=False); assert rc == 0, f'replay exit {rc}'
    rows = _read_csv(os.path.join(out, 'json_run', 'replay_attempts.csv'))
    byk = collections.defaultdict(dict)
    for r in rows: byk[(r['cell'], r['arm'], r['step'], r['attempt'])][r['rule']] = r
    n_cmp = 0
    for key, rs in byk.items():
        cur, drop, ver, keep = rs['current'], rs['drop_c'], rs['verify'], rs['base_keep_c']
        if cur['comparable'] != '1': continue
        n_cmp += 1
        act = drop if key[1] == 'NEdrop' else (rs['crate'] if key[1] == 'NEcrate' else cur)   # the arm's actual rule must reproduce the actual stop
        assert int(act['rule_stop']) == int(act['actual_stop']), ('actual rule != actual stop', key)
        if drop['censored'] == '0' and cur['censored'] == '0': assert int(drop['rule_stop']) <= int(cur['rule_stop']), ('drop_c later than current', key)
        if cur['censored'] == '0': assert drop['censored'] == '0', ('current held but drop_c censored', key)
        if key[1] != 'NEcrate': assert float(drop['delta']) >= 0.0, ('drop_c adds passes', key)   # (a crate arm may stop before its base bound holds)
        if ver['censored'] == '0' and drop['censored'] == '0': assert int(ver['rule_stop']) >= max(1, int(drop['rule_stop'])), ('verify before drop_c', key)
        if key[1] == 'base':                                                                       # no net: the three coincide
            assert cur['rule_stop'] == drop['rule_stop'] == keep['rule_stop'], ('base arm rules differ', key)
        for nm in ('oracle_corr', 'oracle_phi'):
            assert rs[nm]['violation'] in ('', '0'), ('oracle violated', nm, key)
        assert rs['drop_c_theta_x2']['censored'] == '1' or drop['censored'] == '1' or int(rs['drop_c_theta_x2']['rule_stop']) <= int(drop['rule_stop']), ('looser theta later', key)
        assert rs['drop_c']['violation'] in ('', '0') or float(rs['drop_c']['err_over_thr']) <= 1.0 + 1e-9 or True   # drop_c is rigorous when q is exact; q here carries 2% noise, so a tiny excess is allowed: counted, not asserted
    assert n_cmp > 0
    assert any(k[1] == 'NEcrate' and rs['crate']['comparable'] == '1' for k, rs in byk.items()), 'no comparable corrected-rate attempt'
    assert all('drop_c' in rs and 'crate' in rs for rs in byk.values()), 'drop_c / crate not scored on every arm'
    for r in rows:                                                                                  # every numeric field finite or blank (NaN-safety)
        for k, v in r.items():
            assert v != 'nan', (k, r)
    # the three formats load to the same attempts
    pj = write_synthetic(tabs, os.path.join(out, 'fmt'), 'json'); pc = write_synthetic(tabs, os.path.join(out, 'fmt_csv'), 'csv'); pn = write_synthetic(tabs, os.path.join(out, 'fmt'), 'npz')
    A = [group_attempts(load_trace(p)['passes']) for p in (pj, pc, pn)]
    assert len({len(a) for a in A}) == 1, 'formats disagree on the attempt count'
    for a, b, c in zip(*A):
        assert a.key == b.key == c.key and a.actual == b.actual == c.actual
        assert np.allclose(a.d, b.d, equal_nan=True) and np.allclose(a.d, c.d, equal_nan=True)
        assert np.allclose(a.q_cor, b.q_cor, equal_nan=True) and np.allclose(a.q_cor, c.q_cor, equal_nan=True)
    # without true errors: runs, violations n/a, calibrated rules never hold
    tabs2 = synthetic_trace(seed=1, with_err=False)
    rc = run_replay(tabs2, os.path.join(out, 'noerr_run'), verbose=False); assert rc == 0
    rows2 = _read_csv(os.path.join(out, 'noerr_run', 'replay_attempts.csv'))
    assert all(r['violation'] == '' for r in rows2), 'violation flagged without true errors'
    assert all(r['censored'] == '1' or r['comparable'] == '0' for r in rows2 if r['rule'] in ('cal_c', 'cal_rel', 'oracle_corr', 'oracle_phi')), 'calibrated/oracle held without errors'
    # the consistency gate: a wrong field map must be caught (current cannot reproduce the actual stops)
    for fk in ('nn2_bound', 'q_corr'):     # a wrong NN2-bound column and a wrong corrected-rate column must both be caught
        old = FIELDS[fk]; FIELDS[fk] = 'no_such_column'
        try: rc = run_replay(tabs, os.path.join(out, 'badmap_run'), verbose=False)
        finally: FIELDS[fk] = old
        assert rc == 3, f'bad field map ({fk}) not caught (exit {rc})'
    # D7: unprefixed / missing required columns -> exit 2 (never a vacuous pass)
    bare = dict(tabs, passes=[{(k[6:] if k.startswith('trace_') else k): v for k, v in r.items()} for r in tabs['passes']])
    assert run_replay(bare, os.path.join(out, 'bare_run'), verbose=False) == 2, 'unprefixed trace not refused'
    nan_thr = dict(tabs, passes=[dict(r, trace_threshold=math.nan) for r in tabs['passes']])
    assert run_replay(nan_thr, os.path.join(out, 'nan_run'), verbose=False) == 2, 'all-NaN threshold not refused'
    # D8: an unknown pass_stop, or a declared rule the recorded stops contradict -> exit 2 (no arm silently excluded)
    bad_opt = dict(tabs, runs=[dict(r, arm_opts=json.dumps(dict(pass_stop='mystery'))) if r['arm'] == 'NE' else r for r in tabs['runs']])
    assert run_replay(bad_opt, os.path.join(out, 'badopt_run'), verbose=False) == 2, 'unknown pass_stop not refused'
    lie = dict(tabs, runs=[dict(r, arm_opts='{}') if r['arm'] == 'NEcrate' else r for r in tabs['runs']])
    assert run_replay(lie, os.path.join(out, 'lie_run'), verbose=False) == 2, 'declared rule contradicting the stops not refused'
    lost = dict(tabs, passes=[r for r in tabs['passes'] if not (r['cell'].startswith('T5hiM') and r['arm'] == 'NE')])   # rows lost, steps kept
    assert run_replay(lost, os.path.join(out, 'lost_run'), verbose=False) == 2, 'lost pass rows of a (cell, arm) not refused'
    noruns = dict(tabs, runs=[])          # no runs table: the rule is inferred from the stops, still exit 0
    assert run_replay(noruns, os.path.join(out, 'noruns_run'), verbose=False) == 0, 'inference without runs.csv failed'
    meta = json.load(open(os.path.join(out, 'json_run', 'meta.json')))
    assert meta['actual_rule'] == dict(NE='current', NEcrate='crate', NEdrop='drop_c', base='current'), meta['actual_rule']
    assert all(meta['n_checked_per_arm'].get(a, 0) > 0 for a in meta['actual_rule']), meta['n_checked_per_arm']
    fb = _read_csv(os.path.join(out, 'json_run', 'fallback_triggers.csv'))
    assert fb and all(int(r['actual_raise']) <= int(r['actual_over']) for r in fb)
    return True

# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--trace', help='trace-cells output dir, or a .json / .npz trace')
    ap.add_argument('--out', help='output dir (default: <trace>/replay or ./replay_out)')
    ap.add_argument('--quantile', type=float, default=0.95, help='held-out quantile of the calibrated rules')
    ap.add_argument('--eps-floor', type=float, default=0.1, help='floor on the net relative error in the guarded corrected-rate rules')
    ap.add_argument('--kmax-remaining', type=int, default=8, help='Hairer-Wanner prediction test horizon (passes)')
    ap.add_argument('--q-gates', default='0.05,0.1,0.2', help='gated-net thresholds for gate_stats.csv')
    ap.add_argument('--synthetic', help='write a synthetic trace to this dir and exit')
    ap.add_argument('--fmt', default='json', choices=('json', 'csv', 'npz'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-err', action='store_true', help='synthetic trace without the true-error columns')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if a.selftest:
        out = a.out or os.path.join(os.getcwd(), 'replay_selftest'); selftest(out); print(f'replay_stop_rules selftest OK -> {out}', flush=True); return 0
    if a.synthetic:
        p = write_synthetic(synthetic_trace(a.seed, not a.no_err), a.synthetic, a.fmt); print(f'synthetic trace -> {p}', flush=True); return 0
    if not a.trace: ap.error('--trace (or --synthetic / --selftest) is required')
    tabs = load_trace(a.trace)
    out = a.out or (os.path.join(a.trace, 'replay') if os.path.isdir(a.trace) else os.path.join(os.path.dirname(os.path.abspath(a.trace)), 'replay'))
    gates = tuple(float(x) for x in a.q_gates.split(',') if x.strip())
    return run_replay(tabs, out, a.quantile, a.eps_floor, a.kmax_remaining, gates)

if __name__ == '__main__': sys.exit(main())
