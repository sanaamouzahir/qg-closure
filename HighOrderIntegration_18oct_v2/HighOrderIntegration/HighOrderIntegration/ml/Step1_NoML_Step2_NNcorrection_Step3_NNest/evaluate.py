"""evaluate.py — THE evaluation of this generation's arms against the reference rHEM3-base: constant-step ladders, adaptive
(constant-tolerance) runs, the summaries and the figures. One CSV of rows per campaign, resumable.

Arms are registry schemes with options, written  key=scheme[:opt=val,opt=val]  and separated by ';' (the registry's own arms
need no options):   base=rHEM3-base;est=rHEM3-est:est_model=n3_v3,E1=0.1;NE=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1

What is reported (Sanaa, 21 Oct, binding): error at T, observed order (error vs dt), stability limits, and cost as Cmeas and
wall ONLY, at M >= 512 (the CLI refuses M < 512; the library functions stay callable at small M for the tests).
Each rung = two runs of a fresh integrator, the fullT convention (ml/validation/fullT.py) with repeats = 1, no warm-up:
  1. instrumented (benchmark/step_profile.instrument before advance): counts c, per-call times tau = SP.per_call(t, c),
     Cmeas = SP.measured_cost(c, tau) (f-units; the single cost source, L009), the error at T vs the Radau reference
     (protocols.error_ref, rel L2; inf when the run fails or the error is > 10), us_per_<key>, timer_coverage
  2. uninstrumented (1 warm-up discarded + 3 timed, wall = MEDIAN, wall_rule / wall_reps): wall = perf_counter seconds of advance() / advance_adaptive() alone (no reference, no timers);
     same_as_instrumented = identical counters and final state (else tau is not valid for this rung: flagged)
No declared-price currency is written (no cost / cost1d / cost3d / costm / C_5 / C_1 / cost_meas_noNN).
Row fields: label family equation n M scheme arm arm_opts setting Nt dt T tol err stable rejected_regime fail reason, the
integrator counters (Counters.FIELDS), Cmeas wall wall_instr us_per_<k> timer_coverage same_as_instrumented backend threads.
COST DEFINITION (cost lane, Ledger API v1, 21 Oct): Cmeas is the NEW definition = sum_k n_k pi_k / pi_f from the exact ledger
counts of the wall run (Counters.led) and the shared (family, M) price table <price dir>/csv/prices_<table>_M<M>.csv
(benchmark/prices.py, stage 0 of the job: `evaluate prices`; --price-dir, default <out root>/prices; --price-family-key
'F6=F1,...' maps a family to another table). With it: T_model, coverage = T_model / wall, T_<comp> / C_<comp>,
C_gmres_bookkeeping, C_phi_internal, Cmeas_def = ledger_v1, Cmeas_source, price_table, price_table_sha256, ledger_json (sidecar
<out root>/json/ledger/ledger_<arm>__<label>.json: the per-(component, key) counts), ledger_same_as_instrumented. The
step_profile value of before is kept as Cmeas_olddef (OLD definition, never in a ratio with Cmeas). wall = median of 3
uninstrumented runs after 1 warm-up (the median run's ledger is priced; the ledger counts during it too: dict increments only). A missing table or an unpriced key raises.
Stage 0 coverage (22 Oct, job 1903678): `evaluate prices` prices, per (table, M), every nn[...] / feat[...] key any arm can emit
(group.arm_price_keys / arm_static_sites) that the table lacks, then exits 3 unless price_coverage is clean;
  evaluate price-coverage --groups G[,G] --M 512,1024 --price-dir D --arms SPEC [--families F,..] [--allow-resolution-check-256] [--static-only]
reads the tables only (no timing) and exits 0 when every key is priced, 3 listing every missing (table, M, arm, key).

Summaries (summarize): per family and arm
  * cost at equal error / base: for every base rung (e_b, C_b) the arm's cost at e_b by log-log interpolation along its ladder,
    ratio median over the rungs, mean over the settings (Cmeas, wall)
  * pass-limited rungs (base passes/step > 2.5), same N_t: mean ratios of passes, Cmeas, wall, error (median, max)
  * stability extension (hers): the coarsest rung without the sub-step fallback and the fallback counts over the ladder
  * stability limits, per arm x setting (all rows): rungs, stable (finite error at T), unstable, rejected-regime, dt_max_stable,
    dt_max_formula (stable and not in the rejected regime)
  * observed order, per arm x setting: least-squares slope of log err_T vs log dt over the stable, non-rejected rungs, and the
    number of rungs used (nan below two)
  * adaptive runs: Cmeas and wall at each tolerance / base, steps, error / tolerance
Figures (figure): Cmeas and wall vs error per family, one colour per arm, hollow markers for rejected-regime rungs; the
adaptive runs as Cmeas vs tolerance. Math labels only.

Resume: every row is appended to the CSV the moment it exists (workers: the moment its (arm, setting) unit ends); a restart
skips the (arm, label) pairs already in the CSV; a partial last line (killed write) is dropped; rows of a legacy '<out>.part'
are folded in. Failed rows (err = inf) count as done (deterministic failures are not re-run).

  python -m HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.evaluate ladder   rows.csv --M 1024 [--families F3,F4] [--workers W] [--arms '...']
  python -m ... evaluate adaptive rows_tol.csv --M 1024 --tols 1e-4,1e-6,1e-8 --with-adaptive [--workers W] [--arms ...]

B8 (Sanaa rulings, 21 Oct, binding): FIXED-dt ladders only: `adaptive` refuses to run without --with-adaptive (code path kept).
References: ladder / adaptive never BUILD a Radau reference (REF_BUILD False on the CLI unless --allow-ref-build): a cached one
(benchmark/refcache.install, HOI_REF_DIR) is used; none -> err empty, ref_status / status 'no_ref', cost columns kept.
z2c (Sanaa rulings, 21 Oct, binding): (1) the ONE build exception: M == 256 with --allow-resolution-check-256 (T1 / T5; env
HOI_REF_BUILD256) builds the reference in-job via refcache.build_ref_m256 (the old M = 256 comparator rows' compute path) into the
refcache, once per setting before the pool (a failure aborts the stage); M >= 512 never builds. (2) --group val is compared with
the rHEM3 base arm, never Radau: err_vs_base = ||u_arm(T) - u_base(T)|| / ||u_base(T)|| (base row 0), ref_source 'rHEM3_base',
ref_status 'vs_base', err empty (val summaries: attribution + stability tables; order / equal-error need a Radau err). (3) a
no_ref cell stops at noref_nt_cap (--no-ref-cap rhem3|comparators|ladder, default rhem3; hard max 2^14), logged ('NOREF CAP')
and written to the row's stop_reason -- never the campaign ladder to 2^15.
Stability attribution per row: passes_per_step = (nnewton after the start) / nsteps (rhem3: one nnewton per correction pass),
q_map / q_iter (Q_DEF, from rhem3's record-only pass_trace on the instrumented run), fb_<counter> fallback counts; summarize
writes one table per (family, setting, M): <csv-prefix>_attribution_<F>_M<M>_<sha8(setting)>.csv with nn_converges_base_fails.
  python -m ... evaluate summarize rows.csv [rows_tol.csv] [--base base] [--csv-prefix <dir>/summary_M1024]
  python -m ... evaluate figure rows.csv out.png [--arms base,est,NE] [--tol rows_tol.csv]
  python -m ... evaluate figure rows.csv fig_M1024 --png-dir <png dir> --pdf-dir <pdf dir> [--tol rows_tol.csv]
  python -m ... evaluate compare rows.csv --group T1hiM --M 1024 --comparators <rows dir of the group> --csv-prefix <dir>/<stem> [--png-dir D --pdf-dir D]

Groups (round 2, 21 Oct): ladder / adaptive / compare take --group val (default: the behaviour above) | T1hiM | T5hiM | T1 | T5.
A test group runs the CAMPAIGN ladder of benchmark/group.py (Nt = 4, 8, ... <= 2^15, stopped after two stable non-rejected
rungs with err <= FLOOR), the ladder its comparator rows ran, so arms and comparators share N_t; val keeps its splits ladder.
adaptive on a test group uses the group's own tolerances where it defines them ('tol' settings), else --tols.
M gate: M >= M_MIN (512) always, with ONE exception: --allow-resolution-check-256 admits M = 256 on T1 / T5 only (their
M = 256 settings, whose comparator rows exist); T1 / T5 are refused at every other M (use T1hiM / T5hiM); M < 256 never.

compare: the v3 arm rows of (group, M) joined with the comparator rows (benchmark/group.py: one CSV per (run label, scheme),
<rows dir>/<label>__<scheme>.csv) by run label; per (family, setting, M, Nt) tables, never pooled. Comparator Cmeas is
recomputed with step_profile.measured_cost from the row's own counters and timers only where every priced primitive it used
has an exclusive timer in the row (see comparator_cmeas); else NaN with the reason in Cmeas_source. Comparator wall is
Counters.wall of the median of 3 instrumented repeats after 1 warm-up (benchmark/instrument timers installed); arm wall is the
median of 3 uninstrumented runs after 1 warm-up: wall_def says which (the two are not the same measurement)."""
import os, sys, csv, json, time, re, math, numpy as np
from ...benchmark import protocols as PR
from ...benchmark import step_profile as SP
from ...equations.base import rel_err
from ...integrators.registry import REGISTRY
from ...benchmark import run_metrics as RM
from ...integrators.base import Counters
from ...io.naming import run_label
from ..training import splits
from .data import settings_for
from ...benchmark import group as BG      # cost lane: ledger_cost_fields, price tables, torch_threads1 (no torch import)

DEFAULT_ARMS = 'base=rHEM3-base;est=rHEM3-est:est_model=n3_v3,E1=0.1;NE=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1'   # the README v3 arms
# NN2-only arms (22 Oct; scripts/submit_nn2only_trace.sh): the NN2 pass correction with the EXACT step 3 (no NN3) = NE without
# its estimator: rHEM3-base + pass_net (same theta E1 = 0.1 default, same pass-net stop rules); tests/test_nn2only_arm.py
NN2_ONLY_ARMS = 'N2=rHEM3-base:pass_net=n2_v3;N2loop=rHEM3-base:pass_net=n2_v3_loop1'
M_MIN = 512                     # the reported resolutions (Sanaa, 21 Oct): the CLI refuses M < M_MIN
COUNT_FIELDS = tuple(k for k in Counters.FIELDS if k not in ('cost_start', 'w_ft'))     # counts only (no price, no cost)

def check_M(Ms, what):
    """the CLI gate: every M >= M_MIN, else SystemExit with the reason"""
    bad = [m for m in Ms if m < M_MIN]
    if bad: raise SystemExit(f'{what}: M = {bad} refused: v3 reports M >= {M_MIN} only (Sanaa, 21 Oct)')
    return Ms

GROUPS = ('val', 'T1hiM', 'T5hiM', 'T1', 'T5')           # the --group values of the CLI contract (round 2, 21 Oct)
CHECK256_GROUPS = ('T1', 'T5'); M_CHECK = 256              # the one resolution check below M_MIN (comparator rows exist at 256)

def check_group_M(group, M, allow256=False, what='evaluate'):
    """the CLI gate of (group, M): group in GROUPS; M >= M_MIN, except M = 256 with allow256 on T1 / T5 only; T1 / T5 only at 256"""
    if group not in GROUPS: raise SystemExit(f'{what}: --group {group!r} refused: one of {GROUPS}')
    if allow256 and M == M_CHECK:
        if group not in CHECK256_GROUPS: raise SystemExit(f'{what}: --allow-resolution-check-256 is for groups {CHECK256_GROUPS} only, not {group!r}')
        return M
    if group in CHECK256_GROUPS:
        raise SystemExit(f'{what}: group {group} is evaluated at M = {M_CHECK} only, with --allow-resolution-check-256 (use {group}hiM for M >= {M_MIN})')
    return check_M([M], what)[0]

def group_settings(group, M, families=None, mode='ladder'):
    """(family, kwargs, ladder) of a group at M: val via data.settings_for (unchanged); a test group: its settings at exactly
    that M (no M substitution); ladder mode drops 'tol' settings, adaptive mode keeps them"""
    if group == 'val': return settings_for('val', [M], families)
    S = [(f, kw, l) for f, kw, l in splits.settings(group) if int(kw.get('M', 128)) == int(M) and (not families or f in families)]
    return [x for x in S if mode == 'adaptive' or not (x[2] and x[2][0] == 'tol')]

# --cells (22 Oct, reduced full-T stage): a cell list json [dict(group, M, Nt, label, ...)] restricts a ladder campaign to exactly
# those (setting, N_t) rungs. Rows are produced by the same unit / timed_run path as a group run (same rows, ledger, cost columns);
# the floor stop is off (only the listed rung of each setting runs). Every label must resolve to a (setting, N_t) of its (group, M)
CELLS = None                     # the --cells path of this process (None = the whole group)

def load_cells(path):
    import json as _json
    with open(path) as fh: c = _json.load(fh)
    c = c.get('cells', []) if isinstance(c, dict) else c
    if not c: raise SystemExit(f'--cells {path}: no cell')
    return c

def cells_for(path, group, M, families=None, mode='ladder'):
    """{(family, json(kwargs)): sorted N_t list} of the cells of (group, M) in the list; SystemExit naming every cell of (group, M)
    whose label does not resolve to a setting of the group at M at that N_t"""
    want = [c for c in load_cells(path) if str(c['group']) == str(group) and int(c['M']) == int(M)]
    out, bad = {}, []
    sts = [(f, kw, splits.make_equation(f, kw)) for f, kw, _ in group_settings(group, M, families, mode)]
    for c in want:
        hit = [(f, kw) for f, kw, eq in sts if run_label(eq, Nt=int(c['Nt'])) == c['label']]
        if len(hit) != 1: bad.append(f"{c['group']} M={c['M']} Nt={c['Nt']} {c['label']} ({len(hit)} matches)"); continue
        f, kw = hit[0]; out.setdefault((f, json.dumps(kw, sort_keys=True)), set()).add(int(c['Nt']))
    if bad: raise SystemExit(f'--cells {path}: {len(bad)} label(s) do not resolve in group {group} at M={M}: ' + '; '.join(bad))
    return {k: sorted(v) for k, v in out.items()}

def check_cells(path, plan):
    """every cell of the list resolves, and its (group, M) is in plan [(group, M)] (a cell outside the job's groups / M: refused)"""
    cells = load_cells(path); keys = {(str(g), int(m)) for g, m in plan}
    out = [f"{c['group']} M={c['M']} Nt={c['Nt']} {c['label']}" for c in cells if (str(c['group']), int(c['M'])) not in keys]
    if out: raise SystemExit(f'--cells {path}: {len(out)} cell(s) outside the run plan {sorted(keys)}: ' + '; '.join(out))
    n = 0
    for g, m in sorted(keys): n += sum(len(v) for v in cells_for(path, g, m).values())
    if n != len(cells): raise SystemExit(f'--cells {path}: {len(cells)} cells but {n} resolved (duplicates?)')
    return n

def campaign_items(group, lad):
    """(rungs, stop floor) of a ladder setting: a test group -> group.campaign_ladder() with group.py's floor stop; val -> its ladder"""
    if group == 'val': return tuple(lad), None
    from ...benchmark.group import campaign_ladder
    return tuple(campaign_ladder()), PR.FLOOR

def parse_arms(spec):
    """'key=scheme[:opt=val,opt=val];key=...' (arms separated by ';', options by ',') -> {key: (scheme, opts)}"""
    arms = {}
    for item in [x.strip() for x in spec.split(';') if x.strip()]:
        key, rest = item.split('=', 1); scheme, _, opts = rest.partition(':'); kw = {}
        for o in [x for x in opts.split(',') if x]:
            k, v = o.split('='); kw[k.strip()] = _val(v.strip())
        arms[key.strip()] = (scheme.strip(), kw)
    return arms

def _val(v):
    try: return int(v)
    except ValueError:
        try: return float(v)
        except ValueError: return v

# ------------------------------------------------------------------------------------------------------------------------ CSV I/O
_INT = re.compile(r'^[+-]?\d+$')

def _parse(v):
    """one CSV cell -> None ('' ), bool ('True'/'False'), int, float (incl. inf / nan) or the string"""
    if v is None or v == '': return None
    if v in ('True', 'False'): return v == 'True'
    if _INT.match(v): return int(v)
    try: return float(v)
    except ValueError: return v

def _cell(v):
    """one row value -> its CSV text (numpy scalars as Python numbers, floats at full precision, containers as JSON)"""
    if v is None: return ''
    if isinstance(v, np.generic): v = v.item()
    if isinstance(v, bool): return 'True' if v else 'False'
    if isinstance(v, float): return repr(v)
    if isinstance(v, (dict, list, tuple)): return json.dumps(v, default=str)
    if isinstance(v, np.ndarray): return json.dumps(v.tolist(), default=str)
    return str(v)

def _read_raw(path):
    """(header, rows as dicts of strings) of a CSV, ([], []) when it does not exist"""
    if not os.path.exists(path): return [], []
    with open(path, newline='') as fh:
        r = csv.DictReader(fh); rows = list(r); return list(r.fieldnames or []), rows

def read_rows(path):
    """the rows of a CSV as dicts with numbers / booleans parsed (the pandas-free read_csv of this module)"""
    return [{k: _parse(v) for k, v in r.items()} for r in _read_raw(path)[1]]

class RowSink:
    """the campaign CSV, append-as-produced: a row whose keys are all in the header is appended (flushed, fsynced); a row with
    new keys rewrites the file atomically with the widened header (old rows keep their text, new cells empty). On open, a
    partial last line (killed write) is dropped and rows of a legacy '<out>.part' are folded in, then the .part is removed."""
    def __init__(self, path):
        self.path = path; d = os.path.dirname(os.path.abspath(path)); os.makedirs(d, exist_ok=True)
        self._drop_partial_line()
        self.header, self.raw = _read_raw(path)
        part = path + '.part'
        if os.path.exists(part):
            ph, prow = _read_raw(part); have = {(r.get('arm'), r.get('label')) for r in self.raw}
            add = [r for r in prow if (r.get('arm'), r.get('label')) not in have]
            if add:
                self.header += [k for k in ph if k not in self.header]; self.raw += add; self._rewrite()
            os.remove(part)
    def _drop_partial_line(self):
        """a job killed mid-write can leave a last line without its newline: drop it (that row is re-run), rewrite atomically"""
        if not os.path.exists(self.path): return
        with open(self.path, 'rb') as fh: b = fh.read()
        if not b or b.endswith(b'\n'): return
        keep = b[:b.rfind(b'\n') + 1]; tmp = f'{self.path}.tmp{os.getpid()}'
        with open(tmp, 'wb') as fh: fh.write(keep); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, self.path)
    def done(self): return {(r.get('arm'), r.get('label')) for r in self.raw}
    def _rewrite(self):
        tmp = f'{self.path}.tmp{os.getpid()}'
        with open(tmp, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=self.header, restval=''); w.writeheader()
            for r in self.raw: w.writerow({k: r.get(k, '') for k in self.header})
            fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, self.path)
    def append(self, row):
        srow = {k: _cell(v) for k, v in row.items()}; new = [k for k in srow if k not in self.header]
        self.raw.append(srow)
        if new or not os.path.exists(self.path): self.header += new; self._rewrite(); return
        with open(self.path, 'a', newline='') as fh:
            csv.DictWriter(fh, fieldnames=self.header, restval='').writerow(srow); fh.flush(); os.fsync(fh.fileno())

# ------------------------------------------------------------------------------------------------------------------------ runs
def _advance(s, eq, mode, it):
    """(u(T) or None, failure text, seconds of advance alone); a failed run counts nfail, as protocols.run_one"""
    fail = ''; t0 = time.perf_counter()
    try:
        u = s.advance(eq.u0(), eq.T / it, eq.T, start=PR.START) if mode == 'ladder' else s.advance_adaptive(eq.u0(), eq.T, it)
        if u is None: fail = 'advance returned None (non-finite or blow-up guard)'
    except Exception as e:
        u = None; s.c.nfail += 1; fail = f'{type(e).__name__}: {str(e)[:120]}'
    return u, fail, time.perf_counter() - t0

PRICES_REQUIRED = True        # tests only may set False: rows then carry Cmeas = nan, Cmeas_source 'not computed' (never on the CLI)

def out_root(out):
    """the results root of a rows CSV: <root>/csv/rows.csv -> <root>; else the CSV's folder"""
    d = os.path.dirname(os.path.abspath(out))
    return os.path.dirname(d) if os.path.basename(d) == 'csv' else d

def _ledger_dir():
    return os.environ.get('HOI_LEDGER_DIR') or os.path.join(os.getcwd(), 'json', 'ledger')

def cost_setup(out, needs, price_dir=None):
    """the price dir of a campaign (price_dir, else HOI_PRICE_DIR, else <out root>/prices) and the ledger sidecar dir
    <out root>/json/ledger, exported to the environment (worker processes inherit them); SystemExit naming every missing
    (family, M) table (run stage 0 first: evaluate prices / --stage prices) unless PRICES_REQUIRED is off (tests)"""
    pd = price_dir or os.environ.get('HOI_PRICE_DIR', '').strip() or os.path.join(out_root(out), 'prices')
    os.environ['HOI_PRICE_DIR'] = pd; os.environ['HOI_LEDGER_DIR'] = os.path.join(out_root(out), 'json', 'ledger')
    miss = [(f, M, BG.price_table_path(pd, f, M)) for f, M in needs if not os.path.isfile(BG.price_table_path(pd, f, M))]
    if miss and PRICES_REQUIRED:
        raise SystemExit('evaluate: price table(s) missing (run stage 0 first: evaluate prices ... / --stage prices): ' + '; '.join(f'{f} M={M}: {p}' for f, M, p in miss))
    return pd

def move_olddef_rows(out, verbose=True):
    """rows of an earlier job on the OLD cost definition (no Cmeas_def = ledger_v1) are moved to <out stem>_olddef.csv (kept,
    labelled) and removed from out, so the resume reruns them with the ledger; returns how many were moved"""
    if not os.path.exists(out): return 0
    hdr, raw = _read_raw(out); old = [r for r in raw if r.get('Cmeas_def') != BG.LEDGER_DEF]
    if not old: return 0
    keep = [r for r in raw if r.get('Cmeas_def') == BG.LEDGER_DEF]; bak = os.path.splitext(out)[0] + '_olddef.csv'
    bh, braw = _read_raw(bak); cols = list(bh) + [k for k in hdr if k not in bh]
    for path, rows_, cl in ((bak, braw + old, cols), (out, keep, hdr)):
        tmp = f'{path}.tmp{os.getpid()}'
        with open(tmp, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=cl, restval=''); w.writeheader()
            for r in rows_: w.writerow({k: r.get(k, '') for k in cl})
            fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, path)
    if verbose: print(f'{len(old)} old-definition row(s) moved {out} -> {bak} (rerun with the ledger cost)', flush=True)
    return len(old)

def move_prez2c_val_rows(out, verbose=True):
    """val (z2c ruling 2): rows of an earlier job that were compared with Radau (ref_status != 'vs_base') are moved to
    <out stem>_prez2c.csv (kept, labelled) and removed from out, so the resume reruns them against the base arm"""
    if not os.path.exists(out): return 0
    hdr, raw = _read_raw(out); old = [r for r in raw if r.get('ref_status') != 'vs_base']
    if not old: return 0
    keep = [r for r in raw if r.get('ref_status') == 'vs_base']; bak = os.path.splitext(out)[0] + '_prez2c.csv'
    bh, braw = _read_raw(bak); cols = list(bh) + [k for k in hdr if k not in bh]
    for path, rows_, cl in ((bak, braw + old, cols), (out, keep, hdr)):
        tmp = f'{path}.tmp{os.getpid()}'
        with open(tmp, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=cl, restval=''); w.writeheader()
            for r in rows_: w.writerow({k: r.get(k, '') for k in cl})
            fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, path)
    if verbose: print(f'{len(old)} pre-z2c val row(s) (Radau-referenced) moved {out} -> {bak} (rerun against the rHEM3 base arm)', flush=True)
    return len(old)

def _threads_field(tth):
    return '/'.join(os.environ.get(v, '-') for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')) + '/torch=' + ('-' if tth is None else str(tth))

NOT_COMPUTED = 'not computed (PRICES_REQUIRED off: tests only)'

# ---- B8 (Sanaa rulings, 21 Oct): references are READ, never built, in the fullT evaluation (the CLI sets REF_BUILD = False
# unless --allow-ref-build). A setting whose Radau reference is not in the refcache (benchmark/refcache.install: HOI_REF_DIR /
# the comparator job's cache) gets err empty and ref_status 'no_ref'; its cost columns are kept. The library default (True)
# keeps the old behaviour (protocols.error_ref: Equation.reference may solve Radau in-process) for the tests / small M.
REF_BUILD = True

class NoReference(Exception):
    """raised instead of building a Radau reference while REF_BUILD is off"""

def _ref_guard(eq):
    """REF_BUILD off: install the cached reference of eq if a refcache file exists (refcache.install: load + validate only, never
    compute), then shadow eq.reference so that any later solve raises NoReference. Analytic references (eq.ref_at overrides that
    never call reference) are untouched. Returns 'refcache' | 'missing' | 'build_allowed'."""
    if REF_BUILD and os.environ.get('HOI_REF_NOBUILD', '') != '1': return 'build_allowed'     # env: pool workers (any start method)
    st = getattr(eq, '_b8_ref_state', None)
    if st is not None: return st
    from ...benchmark import refcache as RC
    if _ref256_allowed(eq): st = ensure_ref256(eq)                 # z2c ruling 1: M = 256 resolution check only
    else: st = 'refcache' if RC.install(eq) is not None else 'missing'   # M >= 512 (and everything else): read only, never build
    cached = eq.reference
    def _no_build(T=None, rtol=1e-12, atol=1e-13):
        key = ('ref', eq.T if T is None else T, rtol)
        if key in getattr(eq, '_cache', {}): return eq._cache[key]
        raise NoReference(f'no reference cache for {run_label(eq, Nt=1)} (fullT never builds Radau references)')
    eq.reference = _no_build; eq._b8_ref_state = st; eq._b8_ref_orig = cached
    return st

# ---- z2c (Sanaa rulings, 21 Oct, binding) ------------------------------------------------------------------------------------
# Ruling 1: the no-build guard is lifted ONLY when M == 256 AND --allow-resolution-check-256 is on (the CLI sets REF256_ENV = '1'
# only for group T1 / T5 at M = 256). The reference is then built in-job by benchmark/refcache.build_ref_m256 -- the old M = 256
# comparator rows' path (prepare -> compute: Radau IIA rtol 1e-12 / atol 1e-13 + the floor solve), cached at
# refcache.cache_path so every later stage / worker reads it with refcache.install. Every M >= 512 cell stays read-only.
REF256_ENV = 'HOI_REF_BUILD256'

def _ref256_allowed(eq):
    return os.environ.get(REF256_ENV, '') == '1' and int(getattr(eq, 'M', eq.n)) == M_CHECK

def ensure_ref256(eq):
    """M = 256 resolution check only: install the cached reference of eq, else build + cache it (refcache.build_ref_m256) and
    install it. Returns 'refcache' (already cached) | 'built256'. RuntimeError outside the M = 256 resolution check."""
    if not _ref256_allowed(eq):
        raise RuntimeError(f'ensure_ref256 refused: M = {getattr(eq, "M", eq.n)}, {REF256_ENV} = {os.environ.get(REF256_ENV, "")!r} '
                           f'(only M = {M_CHECK} with --allow-resolution-check-256 builds a reference)')
    from ...benchmark import refcache as RC
    if RC.install(eq) is not None: return 'refcache'
    RC.build_ref_m256(eq)
    if RC.install(eq) is None: raise RuntimeError(f'ensure_ref256: no cache file {RC.cache_path(eq)} after build_ref_m256')
    return 'built256'

# Ruling 2: the validation group is compared with SANAA exact = the rHEM3 base arm (never Radau). base runs first; its u(T) per
# rung is kept at <out root>/state/base_uT/<label>.npy (empty array = base failed); every arm row carries
# err_vs_base = ||u_arm(T) - u_base(T)|| / ||u_base(T)|| (base row 0), ref_source 'rHEM3_base', ref_status 'vs_base', err empty.
VAL_BASE_KEY = 'base'; VAL_REF_SOURCE = 'rHEM3_base'

def _shadow_no_ref(eq):
    """val: any reference solve on eq raises NoReference (no install, no build: the Radau path is never touched)"""
    def _no(T=None, rtol=1e-12, atol=1e-13): raise NoReference('val compares against the rHEM3 base arm: no Radau reference')
    eq.reference = _no

def _base_state_path(state_dir, lab): return os.path.join(state_dir, f'{lab}.npy')

def _save_state(p, u):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = f'{p}.tmp{os.getpid()}.npy'
    np.save(tmp, np.zeros(0) if u is None else np.asarray(u)); os.replace(tmp, p)

def _load_state(p):
    """(present, u or None): an empty array marks a failed base run"""
    if not os.path.exists(p): return False, None
    a = np.load(p); return True, (None if a.size == 0 else a)

# Ruling 3: a cell without a reference (no_ref) never walks the campaign ladder to 2^15 (the comparator ladder itself is
# group.campaign_ladder() = 4 .. 2^15 with the floor stop, so "its range" must be read from the rows it produced). The no_ref cap
# of a setting (policy --no-ref-cap, env NOREF_CAP_ENV for pool workers; default 'rhem3'):
#   rhem3       : the max Nt the rHEM3 comparator row reached for the same physics label / M / T (compare()'s label join), else
#   comparators : the max Nt over the comparator rows of that setting EXCLUDING SSPRK3 (explicit: it runs to 2^15), else
#   ladder      : the setting's own declared ladder max (splits: LADDER_ALL <= 96); val: max of its ladder (always).
# ('comparators' skips the rHEM3 step, 'ladder' goes straight to the ladder max.) Always clipped to NOREF_NT_HARD_MAX = 2^14
# (the hard guard: never the full campaign ladder). The rung at the cap gets stop_reason; the stop is logged ('NOREF CAP:').
NOREF_CAP_MODES = ('rhem3', 'comparators', 'ladder'); NOREF_CAP_ENV = 'HOI_NOREF_CAP'
NOREF_CAP_RHEM3 = 'rHEM3'; NOREF_CAP_EXCLUDE = ('SSPRK3',)
NOREF_NT_HARD_MAX = splits.CAMPAIGN_LADDER[1] // 2

def _setting_key(label):
    i = label.rfind('_Nt'); j = label.rfind('_t')
    return label[:i] + label[j:] if i >= 0 and j > i else None

def _ladder_max(lad):
    """the max of a setting's declared FINITE ladder; the campaign ladder (4, 2^15: T1hiM / T5hiM, T0campaign ...) or none ->
    max(splits.LADDER_ALL) = 96 (the campaign ladder is no range: it is what the cap exists to stop)"""
    v = [int(x) for x in (lad or ()) if not isinstance(x, str)]
    if not v or tuple(lad) == tuple(splits.CAMPAIGN_LADDER) or max(v) > max(splits.LADDER_ALL + (128, 256, 512, 1024)): return max(splits.LADDER_ALL)
    return max(v)

def noref_nt_cap(group, eq, lad=None, mode=None, rows_dir=None):
    """(cap, source text) of the no_ref rung cap of eq in group (Ruling 3 above); lad = the setting's declared ladder"""
    mode = mode or os.environ.get(NOREF_CAP_ENV, '') or 'rhem3'
    if mode not in NOREF_CAP_MODES: raise ValueError(f'no-ref cap policy {mode!r}: one of {NOREF_CAP_MODES}')
    if group == 'val': cap, src = _ladder_max(lad), 'val: max of its own ladder'
    else:
        from ... import paths
        from ...io.naming import parse_label
        d = rows_dir or paths.rows_dir(group); want = _setting_key(run_label(eq, Nt=1)); nts = {}
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if not fn.endswith('.csv') or '__' not in fn: continue
                lab, sch = fn[:-4].rsplit('__', 1)
                if _setting_key(lab) != want: continue
                nt = parse_label(lab).get('Nt')
                if nt: nts.setdefault(sch, []).append(int(nt))
        cap = None
        if mode == 'rhem3' and nts.get(NOREF_CAP_RHEM3):
            cap, src = max(nts[NOREF_CAP_RHEM3]), f'rhem3: max Nt of the {NOREF_CAP_RHEM3} comparator rows in {d}'
        if cap is None and mode in ('rhem3', 'comparators'):
            v = [n for s, L in nts.items() if s not in NOREF_CAP_EXCLUDE for n in L]
            if v: cap, src = max(v), f'comparators: max Nt of the comparator rows (excl. {"/".join(NOREF_CAP_EXCLUDE)}) in {d}' + (' (no rHEM3 row)' if mode == 'rhem3' else '')
        if cap is None: cap, src = _ladder_max(lad), ("ladder: the setting's declared finite ladder max (LADDER_ALL when it carries the campaign ladder)" + (f' (no usable comparator rows in {d})' if mode != 'ladder' else ''))
    if cap > NOREF_NT_HARD_MAX: cap, src = NOREF_NT_HARD_MAX, src + f' -> clipped to the hard max {NOREF_NT_HARD_MAX}'
    return int(cap), src

# ---- B8 stability attribution (record only: pass_trace is the rhem3 opt that appends one tuple per correction pass,
# (t_n, k, mode, rate, |du_k| applied, threshold, refreshed); it never feeds back into the scheme)
FALLBACK_FIELDS = ('nswitch', 'nfirstnewton', 'npredfb', 'npredguard', 'nmloff', 'nsubfb', 'nLrefresh')
Q_DEF = ('q_map = median over correction attempts (main steps) of the median over passes k >= 1 of the rate rhem3 records '
         '(base: |Phi(u_k) - u_k| / |du_{k-1}|, the Picard residual ratio; NN arms: the secant |Phi\'| estimate, i.e. the BASE map); '
         'q_iter = the same medians of |du_k| / |du_{k-1}| of the APPLIED updates (the corrected iteration; equals q_map for base)')

def _q_stats(trace):
    """(q_map, q_iter, attempts used) from pass_trace tuples: attempts split where k restarts at 0"""
    att, cur = [], []
    for e in trace:
        if e[1] == 0 and cur: att.append(cur); cur = []
        cur.append(e)
    if cur: att.append(cur)
    qm, qi = [], []
    for a in att:
        r = [e[3] for e in a[1:] if e[2] == 'picard' and np.isfinite(e[3])]
        d = [a[j][4] / a[j - 1][4] for j in range(1, len(a)) if a[j - 1][4] > 0 and np.isfinite(a[j][4])]
        if r: qm.append(float(np.median(r)))
        if d: qi.append(float(np.median(d)))
    md = lambda v: float(np.median(v)) if v else np.nan
    return md(qm), md(qi), len(att)

def _attach_trace(s):
    """instrumented run only: a pass_trace list in s.opts (rhem schemes) and an instance wrapper of s.step that notes nnewton and
    the trace length at the first main step (after the start: Counters.start_counts set by _advance). Returns the probe dict."""
    pr = dict(trace=None, nn0=None, tr0=0)
    if not hasattr(s, 'opts') or not str(type(s).__name__).startswith('RHEM'): return pr
    pr['trace'] = []; s.opts['pass_trace'] = pr['trace']; orig = s.step
    def step(t, h):
        if pr['nn0'] is None and hasattr(s.c, 'start_counts'): pr['nn0'] = s.c.nnewton; pr['tr0'] = len(pr['trace'])
        return orig(t, h)
    s.step = step
    return pr

# L009 (23 Oct): the two passes-per-step definitions of this module, each written next to its number (they differ by up to 31
# passes/step in job 1903709 and the start phase differs by arm, so they can rank arms differently)
PPS_DEF = 'passes_per_step = (nnewton - nnewton_start) / nsteps: start phase EXCLUDED'
PASSES_DEF = 'passes = npicard / nsteps: start phase INCLUDED'

def attribution_fields(c, pr):
    """the row's attribution columns: passes_per_step = (nnewton after the start) / nsteps (rhem3 counts nnewton once per
    correction pass; npicard + nnewton would double count), q_map / q_iter (Q_DEF), the fallback counts"""
    nn0 = pr['nn0'] if pr['nn0'] is not None else 0
    out = dict(passes_per_step=(c['nnewton'] - nn0) / c['nsteps'] if c.get('nsteps') else np.nan, nnewton_start=nn0, passes_per_step_def=PPS_DEF)
    if pr['trace'] is not None:
        qm, qi, na = _q_stats(pr['trace'][pr['tr0']:]); out.update(q_map=qm, q_iter=qi, q_attempts=na)
    else: out.update(q_map=np.nan, q_iter=np.nan, q_attempts=0)
    out.update({f'fb_{k}': c.get(k, 0) for k in FALLBACK_FIELDS})
    return out

WALL_REPEATS = int(os.environ.get('HOI_TIMING_REPEATS', 3)); WALL_WARMUP = int(os.environ.get('HOI_TIMING_WARMUP', 1))   # Sanaa ruling 21 Oct

def timed_run(eq, scheme, opts, mode, it, arm=None, vs_base=None):
    """one rung (ladder: it = N_t; adaptive: it = tol) -> row: instrumented run (counts, tau, Cmeas_olddef, error) + WALL_WARMUP discarded +
    WALL_REPEATS uninstrumented runs (wall = their median, and the median run's exact ledger -> the new-definition Cmeas / T_model / coverage / per-component columns).
    vs_base (val, z2c ruling 2): dict(is_base, u_base, state_path) -> no Radau at all (no _ref_guard, no refcache, no error_ref);
    err_vs_base vs the rHEM3 base arm's u(T) (is_base: this run IS the base: err_vs_base 0, its u(T) saved to state_path)"""
    if vs_base is not None: _shadow_no_ref(eq); refst = VAL_REF_SOURCE
    else: refst = _ref_guard(eq)
    s = REGISTRY[scheme](eq, backend=PR.BACKEND, **opts); BG.torch_threads1(); T = SP.instrument(s)
    if hasattr(s, '_nn_infer') and '_nn_infer' not in vars(s):     # the v3 (torch) net forward of rhem3: counted nNN like _nn, but
        SP._set(T, s, '_nn_infer', T.wrap(s._nn_infer, 'NN', SP.COUNTER['NN']))   # step_profile.instrument does not wrap it
    probe = _attach_trace(s)
    u, fail, wall_instr = _advance(s, eq, mode, it); T.uninstall()
    c = SP.counter_values(s.c); tt, nn, _ = T.snapshot(); tau = SP.per_call(tt, c)
    # wall (Sanaa ruling 21 Oct): WALL_WARMUP discarded + WALL_REPEATS timed uninstrumented runs (fresh integrator each), wall =
    # the MEDIAN; the median-wall run's integrator (s2) is the reported one (odd repeats: its wall IS the median). Counts, ledger
    # and final state must agree across all runs and with the instrumented run (same_as_instrumented / wall_repeats_identical)
    tth = None
    for _ in range(WALL_WARMUP):
        sw = REGISTRY[scheme](eq, backend=PR.BACKEND, **opts); tth = BG.torch_threads1(); _advance(sw, eq, mode, it)
    WR = []
    for _ in range(max(WALL_REPEATS, 1)):
        sr = REGISTRY[scheme](eq, backend=PR.BACKEND, **opts); tth = BG.torch_threads1(); ur, _, wr = _advance(sr, eq, mode, it)
        WR.append((sr, ur, wr))
    _eq = lambda a, b: (a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b))
    rep_same = all(SP.counter_values(x[0].c) == SP.counter_values(WR[0][0].c) and x[0].c.led.counts == WR[0][0].c.led.counts
                   and _eq(x[1], WR[0][1]) for x in WR[1:])
    walls = [x[2] for x in WR]; s2, u2, wall = WR[sorted(range(len(WR)), key=lambda i: walls[i])[len(WR) // 2]]
    same = SP.counter_values(s2.c) == c and _eq(u, u2)
    ref_status = 'ok'
    if vs_base is not None:                        # val (z2c ruling 2): the exact is the base arm, never Radau; err stays empty
        err = None; ref_status = 'vs_base'
        if vs_base.get('is_base'):
            ev = 0.0 if u is not None else np.inf
            if vs_base.get('state_path'): _save_state(vs_base['state_path'], u)
        elif u is None: ev = np.inf
        elif vs_base.get('u_base') is None: ev = np.nan
        else: ev = float(rel_err(u, vs_base['u_base']))
        if np.isfinite(ev) and ev > 10: ev = np.inf
    elif u is None: err = np.inf
    else:
        try: err = rel_err(u, PR.error_ref(eq, eq.T))
        except NoReference: err = None; ref_status = 'no_ref'
    if err is not None and (not np.isfinite(err) or err > 10): err = np.inf
    stable = (u is not None) if err is None else bool(np.isfinite(err))
    row = dict(label=run_label(eq, Nt=it) if mode == 'ladder' else run_label(eq, tol=it), family=eq.family, equation=eq.name, n=eq.n,
               M=getattr(eq, 'M', eq.n), scheme=scheme, Nt=it if mode == 'ladder' else 0, dt=eq.T / it if mode == 'ladder' else np.nan,
               T=float(eq.T), tol=np.nan if mode == 'ladder' else it, err=None if err is None else float(err), stable=stable, fail=fail,
               ref_status=ref_status, ref_source=refst, status='no_ref' if ref_status == 'no_ref' else ('ok' if stable else 'failed'))
    if vs_base is not None: row['err_vs_base'] = ev
    row.update({k: c[k] for k in COUNT_FIELDS})
    row.update(attribution_fields(c, probe))
    row['rejected_regime']= bool(c['nsubfb'] > 0.5 * max(c['nsteps'], 1))
    why = ([fail or 'non-finite final state or error > 10'] if not row['stable'] else []) + (['no_ref: no cached Radau reference (err not computed; fullT builds none)'] if ref_status == 'no_ref' else []) +(['base arm failed at this rung: err_vs_base undefined'] if vs_base is not None and not vs_base.get('is_base') and vs_base.get('u_base') is None else []) +([f"rejected regime: {c['nsubfb']} of {c['nsteps']} steps redone"] if row['rejected_regime'] else [])
    row['reason'] = '; '.join(why)
    row['Cmeas_olddef'] = SP.measured_cost(c, tau); row['wall'] = wall; row['wall_instr'] = wall_instr   # OLD definition (step_profile): label only
    for k in SP.KEYS: row[f'us_per_{k}'] = 1e6 * tau[k] if math.isfinite(tau[k]) else np.nan
    bad = SP.coverage(nn, c); row['timer_coverage'] = 'ok' if not bad else 'MISMATCH ' + '; '.join(f'{k}: timed {a} counted {b}' for k, a, b in bad)
    row['same_as_instrumented'] = bool(same); row['backend'] = s.lin.name
    row['wall_reps'] = json.dumps([float(w) for w in walls]); row['wall_rule'] = f'warmup{WALL_WARMUP}_median{len(walls)}'
    row['wall_repeats_identical'] = bool(rep_same)
    row['threads'] = _threads_field(BG.torch_threads1() if tth is None else tth) + f"/{row['wall_rule']}"   # provenance: wall rule
    # NEW definition (cost lane): the wall run's exact ledger x the shared (family, M) price table; PricingError propagates
    # the run metrics (benchmark/run_metrics.py, ONE definition each, L009) of the reported (median-wall) run; sidecar: values + DEFS
    rmf = RM.fields(s2); row.update(rmf); row['nnewton_start_rs'] = (s2._rs.nnewton_start if getattr(s2, '_rs', None) is not None else np.nan)
    subs = RM.subsets(s2)
    try:
        row.update(BG.ledger_cost_fields(s2.c.led, eq.family, row['M'], wall, f"{arm or scheme}__{row['label']}", _ledger_dir(),
                                         extra=dict(arm=arm, scheme=scheme, mode=mode, run_metrics=rmf, run_metrics_defs=RM.DEFS,
                                                    retry_log=(s2._rs.retry_log if getattr(s2, '_rs', None) is not None else None)), subsets=subs))
    except BG.PricingError:
        if PRICES_REQUIRED: raise
        row.update(Cmeas=np.nan, Cmeas_def='', Cmeas_source=NOT_COMPUTED)
    for nm in ('fallback', 'retry'): row.setdefault(f'C_{nm}_work', np.nan)      # not separable / not priced: an explicit NaN
    row['ledger_same_as_instrumented'] = bool(s.c.led.counts == s2.c.led.counts)
    if not same: row['reason'] = (row['reason'] + '; ' if row['reason'] else '') + 'counts/state differ between the instrumented and the wall run: tau invalid'
    if not rep_same: row['reason'] = (row['reason'] + '; ' if row['reason'] else '') + 'counts/state differ between the timed wall repeats'
    return row

def _below(r, floor):
    """group.py's ladder-stop test: a stable, non-rejected rung with err <= floor"""
    e = _x(r, 'err')
    return bool(r.get('stable')) and not bool(r.get('rejected_regime')) and np.isfinite(e) and e <= floor

def _vs_base_ctx(vsb, key, eq, mode, it, lab):
    """val (z2c ruling 2): the vs_base dict of one rung. Base: where to save u(T). Other arms: u_base(T) loaded from the base
    state file; missing (a base row of an earlier job) -> one plain base run (fresh integrator, no timers, no reference), saved"""
    p = _base_state_path(vsb['state_dir'], lab)
    if key == vsb['base_key']: return dict(is_base=True, state_path=p)
    have, ub = _load_state(p)
    if not have:
        bs, bo = vsb['base_scheme']
        _shadow_no_ref(eq); ub, _, _ = _advance(REGISTRY[bs](eq, backend=PR.BACKEND, **bo), eq, mode, it); _save_state(p, ub)
    return dict(is_base=False, u_base=ub)

def _unit(mode, key, scheme, opts, f, kw, items, M, done, verbose, sink=None, floor=None, group=None, lad=None, vsb=None):
    """one (arm, setting) unit: every rung (ladder: N_t; adaptive: tol) not in done -> rows (appended to sink at once if given).
    floor (ladder on a test group): stop after two rungs below it, group.py's rule; rungs already in done (a dict) count too.
    z2c ruling 3: once a rung is no_ref, no rung above noref_nt_cap(group, setting) runs (the rung at the cap gets stop_reason;
    cells with a reference keep the floor stop only). vsb (val, ruling 2): dict(base_key, base_scheme, state_dir) -> err_vs_base"""
    eq = splits.make_equation(f, kw); rows = []; nbelow = 0; noref = False; cap = None
    def capped(it, row=None):
        nonlocal cap
        if not noref or mode != 'ladder': return False
        if cap is None: cap = noref_nt_cap(group or 'val', eq, lad)
        if it < cap[0] or it >= max(items): return False
        why = f'NOREF CAP: no reference -> ladder stopped at Nt = {it} (cap {cap[0]}: {cap[1]}; never the campaign ladder to {splits.CAMPAIGN_LADDER[1]})'
        if row is not None: row['stop_reason'] = why
        if verbose: print(f'{key:6s} {f} M={M} {why}', flush=True)
        return True
    for it in items:
        if floor is not None and nbelow >= 2: break
        if noref and mode == 'ladder' and cap is not None and it > cap[0]:          # hard guard: never past the cap
            print(f'{key:6s} {f} M={M} NOREF CAP (hard guard): Nt = {it} > cap {cap[0]} not run', flush=True); break
        lab = run_label(eq, Nt=it) if mode == 'ladder' else run_label(eq, tol=it)
        if (key, lab) in done:
            dr = done[(key, lab)] if isinstance(done, dict) else {}
            if floor is not None and isinstance(done, dict) and _below(dr, floor): nbelow += 1
            if (dr or {}).get('ref_status') == 'no_ref': noref = True
            if capped(it): break
            continue
        t0 = time.time()
        try: row = timed_run(eq, scheme, opts, mode, it, arm=key, vs_base=_vs_base_ctx(vsb, key, eq, mode, it, lab) if vsb else None)
        except BG.PricingError: raise                                   # cost lane: never a silent failure row (a resume would skip it)
        except Exception as e: row = dict(label=lab, err=np.inf, stable=False, fail=f'{type(e).__name__}: {str(e)[:120]}', M=getattr(eq, 'M', eq.n))
        row.update(arm=key, scheme_name=scheme, arm_opts=json.dumps(opts), family=f, setting=json.dumps(kw), wall_run=time.time() - t0,
                   group=group or '', cell=f"{group or ''}__{row.get('label')}")      # cell = the trace's join key (fullT.cell_id)
        rows.append(row)
        if floor is not None and _below(row, floor): nbelow += 1
        if row.get('ref_status') == 'no_ref': noref = True
        stop = capped(it, row)
        if sink is not None: sink.append(row)
        if verbose:
            tag = f"Nt={it:3d}" if mode == 'ladder' else f"tol={it:.0e}"
            print(f"{key:6s} {f} M={M} {tag} err={_x(row, 'err'):.2e}{' (no_ref)' if row.get('ref_status') == 'no_ref' else ''}{(' err_vs_base=%.2e' % _x(row, 'err_vs_base')) if 'err_vs_base' in row else ''} Cmeas={row.get('Cmeas', np.nan):.1f} wall={row.get('wall', np.nan):.3f}s steps={row.get('nsteps', 0)} passes/step={_x(row, 'passes_per_step'):.2f} q_map={_x(row, 'q_map'):.2f} q_iter={_x(row, 'q_iter'):.2f} fb={row.get('nsubfb', 0)} cov={row.get('timer_coverage', '-')} ({time.time() - t0:.0f}s)", flush=True)
        if stop: break
    return rows

def _unit_star(a): return _unit(*a)

def _campaign(mode, out, arms, M, per_setting, families, verbose, workers, group='val'):
    arms = parse_arms(arms) if isinstance(arms, str) else arms
    cf = cells_for(CELLS, group, M, families, mode) if (CELLS and mode == 'ladder') else None
    sts = group_settings(group, M, families, mode)
    if cf is not None: sts = [x for x in sts if (x[0], json.dumps(x[1], sort_keys=True)) in cf]
    cost_setup(out, BG.price_needs(sts))
    move_olddef_rows(out, verbose)
    if group == 'val': move_prez2c_val_rows(out, verbose)
    sink = RowSink(out)
    done = {(r.get('arm'), r.get('label')): {k: _parse(r.get(k)) for k in ('err', 'stable', 'rejected_regime', 'ref_status')} for r in sink.raw}
    if verbose and os.environ.get('OMP_NUM_THREADS') != '1': print('warning: OMP_NUM_THREADS != 1 (Cmeas per-call times and wall may carry BLAS thread contention)', flush=True)
    vsb = None
    if group == 'val':                                   # z2c ruling 2: exact = the rHEM3 base arm (never Radau); base runs first
        if VAL_BASE_KEY not in arms: raise SystemExit(f'evaluate {mode} --group val: arm {VAL_BASE_KEY!r} (the rHEM3 base, the exact of val) is required')
        vsb = dict(base_key=VAL_BASE_KEY, base_scheme=arms[VAL_BASE_KEY], state_dir=os.path.join(out_root(out), 'state', 'base_uT'))
    if os.environ.get(REF256_ENV, '') == '1' and int(M) == M_CHECK and group in CHECK256_GROUPS:
        for f, kw, _ in group_settings(group, M, families, mode):    # z2c ruling 1: the M = 256 references, built ONCE, before the pool
            eq = splits.make_equation(f, kw)
            try:
                st = ensure_ref256(eq)
                if verbose: print(f'reference M={M_CHECK} {f} {kw}: {st}', flush=True)
            except Exception as e:                       # abort: a reference failure must never become an "unstable" row
                raise SystemExit(f'evaluate {mode} {group} M={M_CHECK}: reference build FAILED for {f} {kw}: {type(e).__name__}: {e} '
                                 f'(refcache.build_ref_m256; HOI_REF_DIR={os.environ.get("HOI_REF_DIR", "(default)")} must be writable); nothing run')
    units = []
    for f, kw, lad in sts:
        floor = None
        if mode == 'ladder': items, floor = campaign_items(group, lad)
        else: items = tuple(lad[1:]) if (group != 'val' and lad and lad[0] == 'tol') else tuple(per_setting)
        if cf is not None: items, floor = tuple(cf[(f, json.dumps(kw, sort_keys=True))]), None      # --cells: the listed rungs only
        eq = splits.make_equation(f, kw)
        for key, (scheme, opts) in arms.items():
            labs = [(it, run_label(eq, Nt=it) if mode == 'ladder' else run_label(eq, tol=it)) for it in items]
            todo = [it for it, lab in labs if (key, lab) not in done]
            if floor is not None and sum(1 for _, lab in labs if (key, lab) in done and _below(done[(key, lab)], floor)) >= 2: todo = []
            if todo: units.append((mode, key, scheme, opts, f, kw, tuple(items if floor is not None else todo), M, done, verbose, None, floor, group, lad, vsb))
    if verbose and cf is not None: print(f"{mode} group={group} M={M}: --cells {CELLS}: {sum(len(v) for v in cf.values())} cell(s) of {len(cf)} setting(s)", flush=True)
    if verbose: print(f"{mode} group={group} M={M}: {len(units)} (arm, setting) units to run, {len(done)} rows already in {out}; workers={workers}", flush=True)
    phases = [units] if vsb is None else [[u for u in units if u[1] == VAL_BASE_KEY], [u for u in units if u[1] != VAL_BASE_KEY]]
    for ph in phases:                                    # val: phase 1 = base (saves u_base(T)), phase 2 = the other arms
        if workers > 1 and len(ph) > 1:
            from multiprocessing import Pool
            with Pool(workers) as pool:
                for rows in pool.imap_unordered(_unit_star, ph):
                    for r in rows: sink.append(r)
        else:
            for u in ph: _unit(*u[:10], sink=sink, floor=u[11], group=u[12], lad=u[13], vsb=u[14])
    return read_rows(out)

def ladder(out, arms, M, families=None, verbose=True, workers=1, group='val'):
    """every arm on every setting of group at M (default: the validation settings), every rung of its ladder -> rows appended
    to out (resumes by (arm, label)); returns the CSV's rows (list of dicts)"""
    return _campaign('ladder', out, arms, M, None, families, verbose, workers, group)

def adaptive(out, arms, M, tols=(1e-4, 1e-5, 1e-6, 1e-7, 1e-8), families=None, verbose=True, workers=1, group='val'):
    """constant-tolerance runs (the step controller picks h from the estimate): the larger admissible h of an arm shows as fewer steps"""
    return _campaign('adaptive', out, arms, M, tols, families, verbose, workers, group)

# ------------------------------------------------------------------------------------------------------------------------ summaries
def _x(r, k, default=np.nan):
    """a row field as a float (missing / empty / non-numeric -> default)"""
    v = r.get(k)
    if v is None or isinstance(v, str): return default
    return float(v)

def _rows(rows):
    return read_rows(rows) if isinstance(rows, str) else [dict(r) for r in rows]

def _group(rows, keys):
    """{key tuple: rows} in sorted key order (pandas groupby order)"""
    g = {}
    for r in rows: g.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    return {k: g[k] for k in sorted(g, key=lambda t: tuple(str(x) if not isinstance(x, (int, float)) else x for x in t))}

def _nanmean(v):
    """pandas mean: NaN / None skipped, all-NaN -> NaN"""
    v = np.asarray([x for x in v if x is not None], dtype=float); v = v[~np.isnan(v)]
    return float(v.mean()) if v.size else np.nan

def _nanagg(v, fn):
    v = np.asarray(v, dtype=float); v = v[~np.isnan(v)]
    if fn == 'sum': return float(v.sum())
    return float(getattr(v, fn)()) if v.size else np.nan

def _cost_at(sub, err_target, col):
    sub = [r for r in sub if np.isfinite(_x(r, col)) and _x(r, col) > 0]       # old-definition rows carry Cmeas = nan: never interpolated
    s = sorted(sub, key=lambda r: _x(r, 'err'))
    if len(s) < 2: return np.nan
    with np.errstate(divide='ignore', invalid='ignore'):
        e = np.log([_x(r, 'err') for r in s]); c = np.log([_x(r, col) for r in s])
    if not (e.min() <= np.log(err_target) <= e.max()): return np.nan
    return float(np.exp(np.interp(np.log(err_target), e, c)))

COSTS = ('Cmeas', 'wall')

def cost_def_normalize(r):
    """a row read from any CSV generation: a row without Cmeas_def = ledger_v1 is OLD DEFINITION -> Cmeas emptied (nan), the
    old value moved to Cmeas_olddef, Cmeas_def = 'old definition'. So no ratio can mix the two definitions."""
    if r.get('Cmeas_def') == BG.LEDGER_DEF: return r
    if r.get('Cmeas_olddef') is None and r.get('Cmeas') is not None: r['Cmeas_olddef'] = r.get('Cmeas')
    r['Cmeas'] = np.nan; r['Cmeas_def'] = BG.OLD_DEF
    return r

def _check_no_declared(tables):
    """C_5 / C_1 / costm / declared currencies never in a v3 output table (Sanaa's rule): raise when one appears"""
    for name, t in tables.items():
        bad = sorted({k for r in (t or []) for k in r if k in BG.DECLARED})
        if bad: raise ValueError(f'v3 output table {name!r} carries declared-currency column(s) {bad}')

def _write_table(p, t):
    """a table (list of dicts) as CSV; header = union of the keys in first-seen order (rows may differ: old vs new definition)"""
    cols = []
    for r in t:
        for k in r:
            if k not in cols: cols.append(k)
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval=''); w.writeheader()
        for r in t: w.writerow({k: _cell(v) for k, v in r.items()})

def order_table(rows):
    """observed order per arm x setting: least-squares slope of log err_T vs log dt over the stable, non-rejected rungs"""
    out = []
    for (fam, st, arm), g in _group(rows, ('family', 'setting', 'arm')).items():
        ok = [r for r in g if r.get('stable') and not r.get('rejected_regime') and _x(r, 'err') > 0 and np.isfinite(_x(r, 'err')) and _x(r, 'dt') > 0]
        dts = np.array([_x(r, 'dt') for r in ok]); es = np.array([_x(r, 'err') for r in ok])
        p = float(np.polyfit(np.log(dts), np.log(es), 1)[0]) if len(ok) >= 2 and np.ptp(dts) > 0 else np.nan
        out.append(dict(family=fam, setting=st, arm=arm, order=p, n_rungs_used=len(ok), dt_min=float(dts.min()) if len(ok) else np.nan,
                        dt_max=float(dts.max()) if len(ok) else np.nan, err_min=float(es.min()) if len(ok) else np.nan, err_max=float(es.max()) if len(ok) else np.nan))
    return out

def stability_limits(rows):
    """per arm x setting over ALL rows: rungs, stable (finite error at T), unstable, rejected-regime, dt_max_stable, dt_max_formula"""
    out = []
    for (fam, st, arm), g in _group(rows, ('family', 'setting', 'arm')).items():
        stab = [r for r in g if r.get('stable')]; form = [r for r in stab if not r.get('rejected_regime')]
        dmax = lambda L: max((_x(r, 'dt') for r in L if np.isfinite(_x(r, 'dt'))), default=np.nan)
        out.append(dict(family=fam, setting=st, arm=arm, rungs=len(g), stable=len(stab), unstable=len(g) - len(stab),
                        rejected_regime=sum(1 for r in g if r.get('rejected_regime')), dt_max_stable=dmax(stab), dt_max_formula=dmax(form)))
    return out

ATTR_COLS = ('family', 'setting', 'M', 'arm', 'scheme_name', 'Nt', 'dt', 'status', 'stable', 'rejected_regime', 'err', 'ref_status',
             'passes_per_step', 'q_map', 'q_iter', 'q_attempts') + tuple(f'fb_{k}' for k in FALLBACK_FIELDS) + ('err_vs_base', 'ref_source', 'stop_reason', 'Cmeas', 'wall', 'base_stable', 'nn_converges_base_fails')

def attribution_tables(rows, base='base'):
    """B8 stability attribution: {(family, setting, M): rows (one per arm x rung, every arm incl. base)}, never pooled.
    nn_converges_base_fails = (arm != base) and arm stable and the base row at the same (family, setting, M, Nt) is not stable"""
    out = {}
    for (fam, st, M), g in _group(rows, ('family', 'setting', 'M')).items():
        bstab = {r.get('Nt'): bool(r.get('stable')) for r in g if r.get('arm') == base}
        t = []
        for r in sorted(g, key=lambda r: (str(r.get('arm')) != base, str(r.get('arm')), _x(r, 'Nt', 0.0))):
            d = {k: r.get(k) for k in ATTR_COLS[:-2]}
            if d.get('status') is None: d['status'] = 'ok' if r.get('stable') else 'failed'
            if d.get('passes_per_step') is None and _x(r, 'nsteps', 0.0) > 0: d['passes_per_step'] = _x(r, 'nnewton') / _x(r, 'nsteps')   # pre-B8 row: incl. start passes
            b = bstab.get(r.get('Nt')); d['base_stable'] = b
            d['nn_converges_base_fails'] = bool(r.get('arm') != base and bool(r.get('stable')) and b is False)
            t.append(d)
        out[(fam, st, M)] = t
    return out

def _attr_path(prefix, key):
    fam, st, M = key; h = __import__('hashlib').sha256(str(st).encode()).hexdigest()[:8]
    return f'{prefix}_attribution_{fam}_M{M}_{h}.csv'

def summarize(rows, rows_tol=None, base='base', print_=True, csv_prefix=None):
    """the tables as lists of dicts: equal_error, pass_limited, stability, stability_limits, order, adaptive (None without
    rows_tol); csv_prefix: also written to <csv_prefix>_<table>.csv"""
    allrows = [cost_def_normalize(r) for r in _rows(rows)]; df = [r for r in allrows if np.isfinite(_x(r, 'err'))]
    nold = sum(1 for r in allrows if r.get('Cmeas_def') != BG.LEDGER_DEF)
    if nold and print_: print(f'# {nold} row(s) on the old cost definition: Cmeas empty (Cmeas_olddef kept), excluded from every Cmeas ratio (never mixed)')
    for r in df:
        ns = max(_x(r, 'nsteps', 0.0), 1.0); r['passes'] = _x(r, 'npicard') / ns; r['fb_frac'] = _x(r, 'nsubfb') / ns
    dk = [r for r in df if not bool(r.get('rejected_regime'))]; nrej = len(df) - len(dk)
    # 1. cost at equal error
    L = []
    for (fam, st), g in _group(dk, ('family', 'setting')).items():
        b = [r for r in g if r['arm'] == base]
        for arm in sorted({r['arm'] for r in g} - {base}):
            a = [r for r in g if r['arm'] == arm]; row = dict(family=fam, setting=st, arm=arm)
            for col in COSTS:
                ratios = [_cost_at(a, _x(bb, 'err'), col) / _x(bb, col) for bb in b]; ratios = [x for x in ratios if np.isfinite(x)]
                row[col + '_ratio'] = float(np.median(ratios)) if ratios else np.nan
            m = [_x(ra, 'err') / _x(rb, 'err') for ra in a for rb in b if ra.get('Nt') == rb.get('Nt')]
            row['err_ratio'] = float(np.median(m)) if m else np.nan
            L.append(row)
    ecols = ('Cmeas_ratio', 'wall_ratio', 'err_ratio')
    equal = [dict(family=k[0], arm=k[1], **{c: _nanmean([r[c] for r in g]) for c in ecols}) for k, g in _group(L, ('family', 'arm')).items()]
    # 2. pass-limited rungs
    passlim = []
    for fam in sorted({r['family'] for r in dk}):
        b = [r for r in dk if r['family'] == fam and r['arm'] == base]
        for arm in sorted({r['arm'] for r in dk} - {base}):
            m = [(rb, ra) for rb in b for ra in dk if ra['family'] == fam and ra['arm'] == arm and ra['label'] == rb['label']]
            m = [(rb, ra) for rb, ra in m if rb['passes'] > 2.5]
            if m:
                er = np.array([_x(ra, 'err') / _x(rb, 'err') for rb, ra in m]); ern = er[~np.isnan(er)]      # pandas: NaN skipped
                passlim.append(dict(family=fam, arm=arm, rungs=len(m), passes=_nanmean([ra['passes'] / rb['passes'] for rb, ra in m]), passes_def=PASSES_DEF,
                                    passes_per_step=_nanmean([_x(ra, 'passes_per_step') / _x(rb, 'passes_per_step') for rb, ra in m]), passes_per_step_def=PPS_DEF,
                                    Cmeas=_nanmean([_x(ra, 'Cmeas') / _x(rb, 'Cmeas') for rb, ra in m]),
                                    wall=_nanmean([_x(ra, 'wall') / _x(rb, 'wall') for rb, ra in m]),
                                    err_med=float(np.median(ern)) if ern.size else np.nan, err_max=float(ern.max()) if ern.size else np.nan))
    # 3. stability extension (hers): coarsest rung without the sub-step fallback, fallbacks over the ladder (finite-error rows)
    L = []
    for (fam, st), g in _group(df, ('family', 'setting')).items():
        for arm in sorted({r['arm'] for r in g}):
            h = [r for r in g if r['arm'] == arm]; ok = [_x(r, 'Nt') for r in h if r['fb_frac'] <= 0.5]; ok = [v for v in ok if np.isfinite(v)]
            L.append(dict(family=fam, setting=st, arm=arm, Nt_min_converging=int(min(ok)) if ok else np.nan,
                          fallback_steps=int(sum(_x(r, 'nsubfb', 0.0) for r in h)), steps=int(sum(_x(r, 'nsteps', 0.0) for r in h))))
    stab = []
    for k, g in _group(L, ('family', 'arm')).items():
        row = dict(family=k[0], arm=k[1])
        for c in ('Nt_min_converging', 'fallback_steps', 'steps'):
            for fn in ('min', 'max', 'sum'): row[f'{c}_{fn}'] = _nanagg([r[c] for r in g], fn)
        stab.append(row)
    # 4. stability limits and observed order, per arm x setting
    limits = stability_limits(allrows); order = order_table(allrows)
    # 5. adaptive
    adap = None
    if rows_tol is not None:
        dt = [cost_def_normalize(r) for r in _rows(rows_tol) if np.isfinite(_x(r, 'err'))]; L = []
        for (fam, st, tol), g in _group(dt, ('family', 'setting', 'tol')).items():
            b = [r for r in g if r['arm'] == base]
            if len(b) != 1: continue
            b = b[0]
            for a in [r for r in g if r['arm'] != base]:
                L.append(dict(family=fam, arm=a['arm'], tol=tol, Cmeas_ratio=_x(a, 'Cmeas') / _x(b, 'Cmeas'), wall_ratio=_x(a, 'wall') / _x(b, 'wall'),
                              steps_ratio=_x(a, 'nsteps') / max(_x(b, 'nsteps'), 1), err_over_tol=_x(a, 'err') / tol, err_over_tol_base=_x(b, 'err') / tol))
        acols = ('Cmeas_ratio', 'wall_ratio', 'steps_ratio', 'err_over_tol', 'err_over_tol_base')
        adap = [dict(family=k[0], arm=k[1], tol=k[2], **{c: _nanmean([r[c] for r in g]) for c in acols}) for k, g in _group(L, ('family', 'arm', 'tol')).items()]
    tables = dict(equal_error=equal, pass_limited=passlim, stability=stab, stability_limits=limits, order=order, adaptive=adap)
    attr = attribution_tables(allrows, base)
    _check_no_declared(tables); _check_no_declared({f'attribution {k}': t for k, t in attr.items()})
    if print_:
        print(f"rows: {len(dk)} kept, {nrej} rejected-regime rows excluded from the equal-error medians, {len(allrows) - len(df)} unstable rows")
        print('\n== cost at equal error / base (median over base rungs, mean over settings): Cmeas, wall; err ratio at the same N_t ==\n' + _fmt(equal, 3))
        print('\n== pass-limited rungs (base passes/step > 2.5), same N_t, ratios arm/base ==\n' + _fmt(passlim, 3))
        print('\n== stability extension: coarsest rung without sub-step fallback; fallback steps over the ladder ==\n' + _fmt(stab, None))
        print('\n== stability limits per arm x setting: stable / unstable rungs, dt_max ==\n' + _fmt(limits, 6))
        print('\n== observed order per arm x setting: slope of log err_T vs log dt over the stable non-rejected rungs ==\n' + _fmt(order, 3))
        if adap is not None: print('\n== adaptive runs: ratios arm/base at each tolerance ==\n' + _fmt(adap, 3))
    if csv_prefix:
        os.makedirs(os.path.dirname(os.path.abspath(csv_prefix)), exist_ok=True)
        for name, t in tables.items():
            if t is None: continue
            p = f'{csv_prefix}_{name}.csv'; _write_table(p, t)
            if print_: print('wrote', p)
        for k, t in attr.items():                          # B8: one attribution table per (family, setting, M)
            p = _attr_path(csv_prefix, k); _write_table(p, t)
            if print_: print('wrote', p, '(stability attribution)')
    tables['attribution'] = attr
    return tables

def _fmt(t, nd):
    """a table (list of dicts) as aligned text, floats rounded to nd digits"""
    if not t: return '(none)'
    cols = list(t[0].keys())
    def s(v):
        if isinstance(v, float) and nd is not None and np.isfinite(v): return f'{round(v, nd)}'
        return str(v)
    cells = [[s(r.get(c)) for c in cols] for r in t]; wd = [max(len(c), *(len(x[i]) for x in cells)) for i, c in enumerate(cols)]
    return '\n'.join(['  '.join(c.rjust(w) for c, w in zip(cols, wd))] + ['  '.join(x.rjust(w) for x, w in zip(row, wd)) for row in cells])

# -------------------------------------------------------------------------------------------------------------------------- figures
LABELS = {'base': r'$\mathrm{rHEM3}$', 'est': r'$\mathrm{rHEM3}+\mathcal{N}_{3}$', 'N': r'$\mathrm{rHEM3}+\mathcal{N}_{2}$', 'NE': r'$\mathrm{rHEM3}+\mathcal{N}_{2}+\mathcal{N}_{3}$',
          'N2': 'SANAA + NN correction only', 'N2loop': 'SANAA + NN correction only (in-loop)',
          # traced stop-rule arms (22 Oct, scripts/submit_nn2only_trace.sh): plain English, formulas in LaTeX
          'NEloop': 'SANAA + NN correction + NN estimate (in-loop)',
          'NEdrop': r'NN correction, drop $c_k$ at stop', 'NEloopdrop': r'NN correction (in-loop), drop $c_k$ at stop',
          'NE-Drate': r'NN correction, stop on $\hat\Phi$ rate', 'NEloop-Drate': r'NN correction (in-loop), stop on $\hat\Phi$ rate',
          'N2-Drate': r'NN correction only, stop on $\hat\Phi$ rate',
          'N2drop': r'NN correction only, drop $c_k$ at stop',
          'N2loopdrop': r'NN correction only (in-loop), drop $c_k$ at stop',
          'N2loop-Drate': r'NN correction only (in-loop), stop on $\hat\Phi$ rate',
          'N2-Drate-pre': r'NN correction only, stop on $\hat\Phi$ rate, base test first',
          'N2loop-Drate-pre': r'NN correction only (in-loop), stop on $\hat\Phi$ rate, base test first',
          'N2gate05': r'NN correction only, gated at $q_\Phi>0.05$',
          'N2gate10': r'NN correction only, gated at $q_\Phi>0.1$',
          'N2gate20': r'NN correction only, gated at $q_\Phi>0.2$',
          'N2loopgate10': r'NN correction only (in-loop), gated at $q_\Phi>0.1$',
          'N2-q0': r'NN correction only, first-pass rate as in training',
          'N2loop-q0': r'NN correction only (in-loop), first-pass rate as in training',
          'NE-Drate-pre': r'NN correction, stop on $\hat\Phi$ rate, base test first', 'NEloop-Drate-pre': r'NN correction (in-loop), stop on $\hat\Phi$ rate, base test first',
          'NEgate05': r'NN correction gated at $q_\Phi>0.05$', 'NEgate10': r'NN correction gated at $q_\Phi>0.1$',
          'NEgate20': r'NN correction gated at $q_\Phi>0.2$', 'NEloopgate10': r'NN correction (in-loop) gated at $q_\Phi>0.1$',
          'NE-q0': 'NN correction, first-pass rate as in training', 'NEloop-q0': 'NN correction (in-loop), first-pass rate as in training'}
# the stage-1 (fullT) spelling of the hyphenated arm keys ('-' -> '_', the fullT script refuses '-'): the same label
LABELS.update({k.replace('-', '_'): v for k, v in list(LABELS.items()) if '-' in k})
YLAB = {'Cmeas': r'$C_{\mathrm{meas}}$', 'wall': r'$t_{\mathrm{wall}}\ [\mathrm{s}]$'}

def _targets(out, png_dir=None, pdf_dir=None):
    """the files a figure is written to: <png_dir>/<stem>.png and / or <pdf_dir>/<stem>.pdf (each extension in its own folder);
    without dirs, out itself (must end in .png or .pdf)"""
    stem, ext = os.path.splitext(os.path.basename(out))
    if png_dir or pdf_dir:
        if ext.lower() not in ('', '.png', '.pdf'): stem += ext
        return [os.path.join(d, stem + e) for d, e in ((png_dir, '.png'), (pdf_dir, '.pdf')) if d]
    if ext.lower() not in ('.png', '.pdf'): raise ValueError(f'figure: {out!r} needs a .png / .pdf extension, or give --png-dir / --pdf-dir with a stem')
    return [out]

def figure(rows, out, arms=None, rows_tol=None, png_dir=None, pdf_dir=None):
    """the cost-vs-error figures (Cmeas and wall); returns the list of files written. Constant-step rows (Sanaa ruling, 22 Oct):
    the comparator-plot style, one figure per (family, setting, M) via fullT_plots.figure_plots -> <dir of png_dir>/cost_v1/<stem>/
    {png,pdf,csv}/ (val: error vs the base arm, err_vs_base). With rows_tol (adaptive, off by default): the grid figure below."""
    if rows_tol is None:
        from . import fullT_plots as FP
        stem = os.path.splitext(os.path.basename(out))[0]
        if not (png_dir or pdf_dir): png_dir = os.path.join(os.path.dirname(os.path.abspath(out)), 'png')
        return FP.figure_plots(_rows(rows), stem, arms, png_dir, pdf_dir)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    df = [r for r in _rows(rows) if np.isfinite(_x(r, 'err'))]; arms = arms or sorted({r['arm'] for r in df})
    cm = plt.cm.tab10 if len(arms) <= 10 else plt.cm.tab20                 # compare: arms + 10 comparators (tab10 clips past 10)
    col = {a: cm(i) for i, a in enumerate(arms)}; mk = dict(zip(arms, ['o', 's', 'x', 'P', '^', 'v', 'D', '*', 'h', '<']))
    fams = sorted({r['family'] for r in df}); ncol = max(len(fams), 1); nrow = 3 if rows_tol is not None else 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.6 * nrow), squeeze=False); M0 = _x(df[0], 'M', 0.0) if df else 0.0; M = int(M0) if np.isfinite(M0) else 0
    dt = _rows(rows_tol) if rows_tol is not None else None
    for j, fam in enumerate(fams):
        for i, c in enumerate(COSTS):
            ax = axes[i, j]
            for a in arms:
                g = [r for r in df if r['family'] == fam and r['arm'] == a]
                for k, (st, h) in enumerate(_group(g, ('setting',)).items()):
                    h = sorted(h, key=lambda r: _x(r, 'Nt')); full = np.array([not bool(r.get('rejected_regime')) for r in h], bool)
                    e = np.array([_x(r, 'err') for r in h]); y = np.array([_x(r, c) for r in h])
                    ax.loglog(e[full], y[full], marker=mk.get(a, 'o'), ms=4, lw=0.9, color=col[a], label=LABELS.get(a, a) if k == 0 else None)
                    ax.loglog(e[~full], y[~full], marker=mk.get(a, 'o'), ms=4, lw=0, mfc='none', color=col[a])
            ax.set_xlabel(r'$\|u_{N}-u(T)\|_2/\|u(T)\|_2$'); ax.set_ylabel(YLAB[c]); ax.grid(True, which='both', lw=0.3, alpha=0.5); ax.invert_xaxis()
            if i == 0: ax.set_title(r'$\mathrm{%s},\ M=%d$' % (fam, M))
        if dt is not None:
            ax = axes[2, j]
            for a in arms:
                g = sorted([r for r in dt if r['family'] == fam and r['arm'] == a], key=lambda r: _x(r, 'tol'))
                if g: ax.loglog([_x(r, 'tol') for r in g], [_x(r, 'Cmeas') for r in g], marker=mk.get(a, 'o'), ms=4, lw=0.9, color=col[a])
            ax.set_xlabel(r'$\mathrm{tol}$'); ax.set_ylabel(YLAB['Cmeas']); ax.grid(True, which='both', lw=0.3, alpha=0.5); ax.invert_xaxis()
    if fams: axes[0, 0].legend(fontsize=7, loc='lower left')
    fig.tight_layout(rect=(0, 0.02, 1, 1)); written = []
    for p in _targets(out, png_dir, pdf_dir):
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True); fig.savefig(p, dpi=150); written.append(p)
    plt.close(fig); return written

# -------------------------------------------------------------------------------------------------------------------------- compare
# Comparator rows (benchmark/group.py -> protocols.save_row + group.measured_row) carry the integrator counters
# (Counters.FIELDS), the core timers t_f t_phi t_NN t_fft t_feat (t_feat already excludes its FFTs; t_phi INCLUSIVE of the
# solves inside the phi-action), the benchmark/instrument exclusive timers t_ft t_J t_L t_S (its 'S' bucket also holds the
# lin_solve and chordJ-preconditioner solves that step_profile keeps apart as 'lin' / 'SJ', counted nlin / nSJ) and
# nS_in_phi. step_profile.measured_cost(counts, tau) = sum_k n_k tau_k / tau_f, so with tau_k = (exclusive seconds of k) / n_k
# it is (sum of exclusive primitive seconds) / tau_f -- the arms' Cmeas. Mapping (comparator_cmeas): tau_S = tau_lin = tau_SJ
# = t_S / (nS + nlin + nSJ); tau_phi = (t_phi - nS_in_phi tau_S) / nphi (the inner solves are priced once, under S);
# tau_fft = t_fft / (nfft + nrfft); others t_k / n_k. A counted primitive without its timer -> NaN with the reason.
CMP_TIMES = dict(f='t_f', ft='t_ft', J='t_J', L='t_L', NN='t_NN', feat='t_feat')     # step_profile key -> row column (direct)
WALL_DEF_ARM = 'v3 arm: median of 3 uninstrumented runs after 1 discarded warm-up (wall_rule), on this job node, perf_counter around advance() (s)'
WALL_DEF_CMP = ('comparator: Counters.wall of the median-wall instrumented repeat of 3 after 1 warm-up (wall_reps, wall_rule), on the node / cpu_model in its row (s); '
                'cross-hardware vs the arms where the nodes differ -- Cmeas is the comparable cost')

def comparator_cmeas(r):
    """(Cmeas, source) of one comparator row: step_profile.measured_cost(counts, per-call times) from the row's own counters and
    timers (mapping above); (nan, the reason) when a counted primitive has no timer. Never a declared price."""
    c = {k: int(_x(r, k, 0.0)) if np.isfinite(_x(r, k, 0.0)) else 0 for k in SP.COUNT_COLS}
    tau = {}
    def need(col):
        t = _x(r, col)
        if not np.isfinite(t) or t < 0: raise KeyError(col)
        return t
    try:
        for k, col in CMP_TIMES.items():
            n = c.get(SP.COUNTER[k], 0)
            if n: tau[k] = need(col) / n
        nsl = c['nS'] + c['nlin'] + c['nSJ']
        if nsl:
            tau['S'] = tau['lin'] = tau['SJ'] = need('t_S') / nsl
        if c['nphi']:
            inner = _x(r, 'nS_in_phi', 0.0); inner = inner if np.isfinite(inner) else 0.0
            tp = need('t_phi') - inner * tau.get('S', 0.0)
            if tp < 0: return np.nan, f'n/a: t_phi ({_x(r, "t_phi"):.3g} s) < nS_in_phi x tau_S: exclusive phi time negative'
            tau['phi'] = tp / c['nphi']
        nfft = c['nfft'] + c['nrfft']
        if nfft: tau['fft'] = need('t_fft') / nfft
    except KeyError as e:
        return np.nan, f'n/a: a counted primitive has no timer {e.args[0]} in the row'
    if 'f' not in tau or not tau['f'] > 0: return np.nan, 'n/a: no f calls / t_f'
    return float(SP.measured_cost(c, tau)), 'step_profile.measured_cost(row counters, row timers: S-bucket incl. lin/SJ, phi minus inner solves)'

COST_COL_FIXED = ('T_model', 'coverage', 'C_gmres_bookkeeping', 'C_phi_internal', 'price_table', 'price_table_sha256', 'ledger_json')

def _cost_cols(r):
    """the new-definition columns of a row (T_model, coverage, T_<comp> / C_<comp>, bookkeeping, price table, sidecar); {} on
    an old-definition row. Never a declared currency (BG.DECLARED)."""
    if r.get('Cmeas_def') != BG.LEDGER_DEF: return {}
    out = {k: r.get(k) for k in COST_COL_FIXED}
    for k in r:
        if (k.startswith('T_') or k.startswith('C_')) and k not in out and k not in BG.DECLARED: out[k] = r.get(k)
    return out

def read_comparator_rows(d, M=None):
    """every <label>__<scheme>.csv under d (one row each, benchmark/group.py), as dicts; constant-step rows (Nt > 0) at M"""
    out = []
    if not os.path.isdir(d): raise SystemExit(f'compare: comparator rows dir {d!r} does not exist')
    for fn in sorted(os.listdir(d)):
        if not fn.endswith('.csv'): continue
        for r in read_rows(os.path.join(d, fn)):
            if _x(r, 'Nt', 0.0) > 0 and (M is None or int(_x(r, 'M', -1)) == int(M)): out.append(r)
    return out

def compare(rows, group, M, comparators, csv_prefix=None, png_dir=None, pdf_dir=None, families=None, print_=True):
    """v3 arm rows (CSV path or list) of group at M joined with the comparator rows (dir) of the same (family, setting, M, Nt)
    by run label. Returns dict of tables: cells (one row per method x rung), order, stability_limits, equal_error (each v3 arm
    vs each comparator, per setting). Never pooled."""
    S = group_settings(group, M, families, 'ladder'); arm_rows = [cost_def_normalize(r) for r in _rows(rows) if int(_x(r, 'M', -1)) == int(M)]
    phys = {}                                                         # physics label + M + T -> setting (family, kwargs json)
    for f, kw, _ in S:
        eq = splits.make_equation(f, kw); lab = run_label(eq, Nt=1); phys[lab[:lab.rfind('_Nt')] + lab[lab.rfind('_t'):]] = (f, json.dumps(kw))
    def key(label):
        i = label.rfind('_Nt'); j = label.rfind('_t')
        return label[:i] + label[j:] if i >= 0 and j > i else None
    cells = []; nskip = 0
    for r in arm_rows:
        st = phys.get(key(str(r.get('label', ''))))
        if st is None: nskip += 1; continue
        cells.append(dict(family=st[0], setting=st[1], M=int(M), Nt=r.get('Nt'), dt=r.get('dt'), method=r.get('arm'), kind='v3_arm', scheme=r.get('scheme_name', r.get('scheme')),
                          label=r.get('label'), err=_x(r, 'err', np.inf), stable=bool(r.get('stable')), rejected_regime=bool(r.get('rejected_regime')),
                          Cmeas=_x(r, 'Cmeas'), Cmeas_def=r.get('Cmeas_def'), Cmeas_source=r.get('Cmeas_source') if r.get('Cmeas_def') == BG.LEDGER_DEF else BG.OLD_DEF,
                          Cmeas_olddef=_x(r, 'Cmeas_olddef'), Cmeas_olddef_source='evaluate.timed_run (step_profile.measured_cost)',
                          wall=_x(r, 'wall'), wall_def=WALL_DEF_ARM, node=r.get('node', ''), threads=r.get('threads'), **_cost_cols(r)))
    comp = read_comparator_rows(comparators, M); ncomp_skip = 0
    for r in comp:
        st = phys.get(key(str(r.get('label', ''))))
        if st is None: ncomp_skip += 1; continue
        cm, src = comparator_cmeas(r); new = r.get('Cmeas_def') == BG.LEDGER_DEF   # Cmeas_olddef: from the row's own timers
        cells.append(dict(family=st[0], setting=st[1], M=int(M), Nt=r.get('Nt'), dt=r.get('dt'), method=r.get('scheme'), kind='comparator', scheme=r.get('scheme'),
                          label=r.get('label'), err=_x(r, 'err', np.inf), stable=bool(r.get('stable')), rejected_regime=bool(r.get('rejected_regime')),
                          Cmeas=_x(r, 'Cmeas') if new else np.nan, Cmeas_def=BG.LEDGER_DEF if new else BG.OLD_DEF,
                          Cmeas_source=r.get('Cmeas_source') if new else BG.OLD_DEF, Cmeas_olddef=cm, Cmeas_olddef_source=src,
                          wall=_x(r, 'wall'), wall_def=WALL_DEF_CMP, node=r.get('node'), sigma=_x(r, 'sigma'), dt_cap=_x(r, 'dt_cap'),
                          ref_floor=_x(r, 'ref_floor'), git_hash=r.get('git_hash'),
                          threads=f"{r.get('threads_omp')}/torch={r.get('threads_torch') or '-'}", **(_cost_cols(r) if new else {})))
    cells.sort(key=lambda c: (c['family'], c['setting'], c['kind'] != 'v3_arm', str(c['method']), _x(c, 'Nt', 0.0)))
    if print_: print(f'compare {group} M={M}: {len(arm_rows) - nskip} arm rows, {len(comp) - ncomp_skip} comparator rows joined '
                     f'({nskip} arm / {ncomp_skip} comparator rows outside the group settings at this M skipped)', flush=True)
    as_arm = [dict(c, arm=c['method']) for c in cells]               # order / limits per method x setting (same code as the arms)
    order = order_table(as_arm); limits = stability_limits(as_arm)
    for t in (order, limits):
        for r in t: r['method'] = r.pop('arm')
    # cost at equal error, per setting: for every stable non-rejected comparator rung (e_c, C_c), the arm's cost at e_c by
    # log-log interpolation along its own stable non-rejected rungs, / C_c; median over the comparator rungs
    ok = lambda c: c['stable'] and not c['rejected_regime'] and np.isfinite(c['err']) and c['err'] > 0
    eqerr = []; mixed_log = []
    for (fam, st), g in _group([c for c in as_arm if ok(c)], ('family', 'setting')).items():
        arms_ = sorted({c['method'] for c in g if c['kind'] == 'v3_arm'}); comps = sorted({c['method'] for c in g if c['kind'] == 'comparator'})
        for a in arms_:
            A = [c for c in g if c['method'] == a]
            for cp in comps:
                B = [c for c in g if c['method'] == cp]; row = dict(family=fam, setting=st, M=int(M), arm=a, comparator=cp, comparator_rungs=len(B))
                for col in COSTS:
                    A_, B_ = A, B
                    if col == 'Cmeas':                                   # never mix cost definitions in a ratio: skip + log the reason
                        A_ = [c for c in A if c.get('Cmeas_def') == BG.LEDGER_DEF]; B_ = [c for c in B if c.get('Cmeas_def') == BG.LEDGER_DEF]
                        nsk = len(A) - len(A_) + len(B) - len(B_)
                        row['Cmeas_def_skip'] = f'{nsk} rung(s) not on the {BG.LEDGER_DEF} definition skipped (old definition: never mixed)' if nsk else ''
                        if nsk: mixed_log.append(f'{fam} {st} {a} vs {cp}: ' + row['Cmeas_def_skip'])
                    rat = [_cost_at(A_, b['err'], col) / b[col] for b in B_ if np.isfinite(_x(b, col)) and _x(b, col) > 0]
                    rat = [x for x in rat if np.isfinite(x)]
                    row[f'{col}_ratio_arm_over_comp'] = float(np.median(rat)) if rat else np.nan; row[f'{col}_rungs_used'] = len(rat)
                eqerr.append(row)
    tables = dict(cells=cells, order=order, stability_limits=limits, equal_error=eqerr)
    _check_no_declared(tables)
    if print_:
        nold = sum(1 for c in cells if c.get('Cmeas_def') != BG.LEDGER_DEF)
        print(f'# cost definition: Cmeas = {BG.LEDGER_DEF} (ledger counts x shared price table); {nold} of {len(cells)} cells on the old definition '
              f'(Cmeas empty, Cmeas_olddef kept, Cmeas_source = {BG.OLD_DEF!r}); Cmeas ratios use {BG.LEDGER_DEF} cells only')
        for m in mixed_log: print('# Cmeas ratio skip: ' + m)
        print('# wall: ' + WALL_DEF_ARM + ' | ' + WALL_DEF_CMP + ' -- NOT the same measurement; compare walls with that in mind')
        nn = sum(1 for c in cells if c['kind'] == 'comparator' and not np.isfinite(_x(c, 'Cmeas_olddef')))
        print(f'# comparator Cmeas_olddef: {nn} of {sum(1 for c in cells if c["kind"] == "comparator")} comparator rows have no old-definition timer split (Cmeas_olddef_source says why)')
        print('\n== order per method x setting ==\n' + _fmt(order, 3)); print('\n== stability per method x setting ==\n' + _fmt(limits, 6))
        print('\n== cost at equal error, arm / comparator, per setting ==\n' + _fmt(eqerr, 3))
    if csv_prefix:
        os.makedirs(os.path.dirname(os.path.abspath(csv_prefix)), exist_ok=True)
        for name, t in tables.items():
            p = f'{csv_prefix}_{name}.csv'; _write_table(p, t)
            if print_: print('wrote', p)
    if png_dir or pdf_dir:
        stem = os.path.basename(csv_prefix) if csv_prefix else f'compare_{group}_M{M}'
        from . import fullT_plots as FP                               # Sanaa ruling 22 Oct: the comparator plots + the v3 arms
        w = FP.compare_plots(cells, stem, png_dir=png_dir, pdf_dir=pdf_dir, group=group)
        if print_: print(f'wrote {len(w)} figure files -> {FP.out_root(stem, png_dir, pdf_dir)}')
    return tables

# ------------------------------------------------------------------------------------------------------------------------ price coverage
# netprices fix lane (22 Oct, job 1903678): stage 0 succeeds only when EVERY nn[...] / feat[...] key the requested arms can emit
# is in the (table, M) price table their runs are priced with. Keys come from benchmark.group (arm_price_keys / arm_static_sites:
# ledger.net_key / feat_key of the loaded nets and of the builders the call sites pass; never re-derived here).
# Setting dependence: an arm's keys are fixed by its options and its loaded nets (net_key = class + parameter-shape crc, M-free;
# feat_key = builder name). The ONLY problem-dependent branch is rhem3's ndot_mode (ndot='ml' arms load their Ndot net only on
# 'stencil' families / conv), chosen at build time -- so the static enumeration is done on EVERY distinct setting of the
# (family, M) (build only, no step) and the capture advance on the first one (the representative stage 0 always used).
def _price_cells(groups, Ms, families=None, allow256=False, what='evaluate prices'):
    """{(table, M): [(family, kwargs), ...]} of every setting the groups need at Ms (+ CHECK256_GROUPS at M_CHECK with
    allow256), distinct settings only, in a stable order; table = group.price_table_name(family) (HOI_PRICE_FAMILY_KEY)"""
    sts = []
    for g in groups:
        for m in Ms: sts += group_settings(g, check_group_M(g, m, False, what), families, 'adaptive')
    if allow256:
        for g in CHECK256_GROUPS: sts += group_settings(g, check_group_M(g, M_CHECK, True, what), families, 'adaptive')
    cells = {}; seen = set()
    for f, kw, _ in sts:
        m = int(kw.get('M', 128)); sig = (f, json.dumps(kw, sort_keys=True, default=str))
        if sig in seen: continue
        seen.add(sig); cells.setdefault((BG.price_table_name(f), m), []).append((f, dict(kw)))
    return dict(sorted(cells.items()))

def _table_keys(price_dir, table, M):
    """the keys of <price_dir>/csv/prices_<table>_M<M>.csv, or None when the table does not exist (read only)"""
    p = os.path.join(price_dir, 'csv', f'prices_{table}_M{int(M)}.csv')
    if not os.path.isfile(p): return None
    with open(p, newline='') as fh: return {r['key'] for r in csv.DictReader(fh)}

def _arm_cell_keys(scheme, opts, settings, capture=True):
    """({key: [producers]}, setting of each key) of one arm over the settings of one (table, M): static sites on every
    setting, plus the capture keys (group.arm_price_keys) of the first setting when capture"""
    sites, where = {}, {}
    for i, (f, kw) in enumerate(settings):
        for k, src in BG.arm_static_sites(scheme, splits.make_equation(f, kw), dict(opts)).items():
            sites.setdefault(k, set()).update(src); where.setdefault(k, (f, kw))
        if i == 0 and capture and sites:
            for k in BG.arm_price_keys(scheme, splits.make_equation(f, kw), dict(opts)):
                sites.setdefault(k, set()).add('captured'); where.setdefault(k, (f, kw))
    return {k: sorted(v) for k, v in sorted(sites.items())}, where

def price_coverage(groups, Ms, price_dir, arms_spec, families=None, allow256=False, capture=True):
    """one dict(table, M, arm, scheme, key, status, builders) per (table, M, arm, key) the arms can emit on the groups'
    settings at Ms (+ M = 256 on T1 / T5 with allow256); status 'priced' (key in the table), 'MISSING' (table present, key
    absent) or 'no_table'. Reads the tables only (no timing); builds the arms (loads nets) and, with capture, runs the
    short capture advance of group.arm_price_keys on the first setting of each (table, M)."""
    arms = parse_arms(arms_spec) if isinstance(arms_spec, str) else dict(arms_spec)
    if isinstance(groups, str): groups = groups.split(',')
    rows = []
    for (t, m), settings in _price_cells(list(groups), [int(x) for x in Ms], families, allow256, 'evaluate price-coverage').items():
        have = _table_keys(price_dir, t, m)
        for arm, (scheme, o) in arms.items():
            sites, _ = _arm_cell_keys(scheme, o, settings, capture)
            for k, src in sites.items():
                st = 'no_table' if have is None else ('priced' if k in have else 'MISSING')
                rows.append(dict(table=t, M=m, arm=arm, scheme=scheme, key=k, status=st, builders=src))
    return rows

def feat_key_collisions(rows):
    """{feat key: [builders]} of feat keys produced by MORE THAN ONE builder object across the rows (one price row then serves
    two different feature constructions: a mispricing hazard, reported, not fixed here)"""
    by = {}
    for r in rows:
        if r['key'].startswith('feat['): by.setdefault(r['key'], set()).update(b for b in r.get('builders', ()) if b != 'captured')
    return {k: sorted(v) for k, v in by.items() if len(v) > 1}

def report_coverage(rows, echo=print):
    """print one line per (table, M, arm, key) + the summary; returns the missing rows (status != 'priced')"""
    for r in rows: echo(f"  coverage {r['table']} M={r['M']} arm {r['arm']} ({r['scheme']}): {r['key']}: {r['status']}", flush=True)
    for k, b in feat_key_collisions(rows).items():
        echo(f'  coverage WARNING: {k} is produced by {len(b)} different builders {b}: one price row serves all of them', flush=True)
    bad = [r for r in rows if r['status'] != 'priced']
    cells = sorted({(r['table'], r['M']) for r in rows})
    echo(f'price coverage: {len(rows)} (table, M, arm, key) over {len(cells)} (table, M) cell(s): {len(rows) - len(bad)} priced, {len(bad)} missing', flush=True)
    for r in bad: echo(f"  MISSING {r['table']} M={r['M']} arm {r['arm']} ({r['scheme']}): {r['key']} ({r['status']})", flush=True)
    return bad

def main(a):
    """the CLI (argv list without the program name); the M / group gate runs before any work"""
    if not a: raise SystemExit(__doc__)
    cmd = a[0]; opt = lambda k, d, f=str: f(a[a.index(k) + 1]) if k in a else d
    fam = opt('--families', None); fam = fam.split(',') if fam else None; W = opt('--workers', 1, int)
    group = opt('--group', 'val'); allow = '--allow-resolution-check-256' in a
    BG.torch_threads1()                                                   # lazy: only when torch is already imported (timed_run repeats it)
    if '--price-dir' in a: os.environ['HOI_PRICE_DIR'] = os.path.abspath(opt('--price-dir', None))
    if '--price-family-key' in a: BG.parse_family_key(opt('--price-family-key', '')); os.environ['HOI_PRICE_FAMILY_KEY'] = opt('--price-family-key', '')
    if cmd == 'prices':           # stage 0: the price tables every (family, M) of the groups needs, measured ALONE, sequentially
        if '--price-dir' not in a: raise SystemExit('evaluate prices: --price-dir is required')
        groups = opt('--groups', group).split(','); Ms = [int(x) for x in str(opt('--M', '512')).split(',')]; need = []
        for g in groups:
            for m in Ms: need += BG.price_needs(group_settings(g, check_group_M(g, m, False, 'evaluate prices'), fam, 'adaptive'))
        if allow:
            for g in CHECK256_GROUPS: need += BG.price_needs(group_settings(g, check_group_M(g, M_CHECK, True, 'evaluate prices'), fam, 'adaptive'))
        need = sorted(set(need)); pd = os.environ['HOI_PRICE_DIR']; print(f'stage 0 (prices): {len(need)} (family, M) cells -> {pd}', flush=True)
        if '--no-new-tables' in a:   # 26 Oct (job 1904010): the tables must be a COPY of the campaign's shared tables; only missing KEYS may be appended
            fk = BG.parse_family_key(os.environ.get('HOI_PRICE_FAMILY_KEY', '')) if os.environ.get('HOI_PRICE_FAMILY_KEY') else None
            miss = [(f, m) for f, m in need if not os.path.isfile(BG.price_table_path(pd, f, m, fk))]
            if miss: raise SystemExit(f'evaluate prices --no-new-tables: {len(miss)} (family, M) table(s) missing from {pd} (would be MEASURED anew, '
                                      f'so costs would not be comparable with the shared tables): {miss}')
        BG.measure_prices_stage0(need, pd, dry_run='--dry-run' in a)
        # the arms' nn[...] / feat[...] keys (netprices fix, 22 Oct): per (table, M), the keys of EVERY arm on EVERY needed setting
        # (group.arm_static_sites on each setting + the capture of the first) minus the table's keys; only those are priced
        # (benchmark.group.price_arm_nets on the setting that emits them, append-only); then price_coverage must be clean (exit 3)
        arms_spec = opt('--arms', DEFAULT_ARMS); arms = parse_arms(arms_spec); dry = '--dry-run' in a
        cells = _price_cells(groups, Ms, fam, allow)
        for (t, m), settings in cells.items():
            for key, (scheme, o) in arms.items():
                have = _table_keys(pd, t, m)
                sites, where = _arm_cell_keys(scheme, o, settings, capture=not dry)      # dry run: static enumeration only (no step)
                if dry:
                    tag = 'no table yet' if have is None else f'{len(have)} keys in table'
                    print(f'  prices {t} M={m}: arm {key} ({scheme}): {len(sites)} ML key(s) [static enumeration; {tag}]', flush=True)
                    for k in sites: print(f"    {k}: {'priced' if (have is not None and k in have) else 'to price'}", flush=True)
                    continue
                miss = [k for k in sites if have is None or k not in have]
                if not miss: print(f'  prices {t} M={m}: arm {key} ({scheme}): all {len(sites)} ML key(s) priced', flush=True); continue
                todo = list(miss)
                for f, kw in settings:                       # the first setting that emits each missing key (where), in order
                    if not any(where[k][1] is kw for k in todo): continue
                    added = BG.price_arm_nets(scheme, splits.make_equation(f, kw), BG.price_table_path(pd, f, m), opts=dict(o))
                    print(f'  prices {t} M={m}: arm {key} ({scheme}) on {f} {kw}: appended {added or "none new"}', flush=True)
                    have = _table_keys(pd, t, m) or set(); todo = [k for k in todo if k not in have]
                    if not todo: break
        if dry: return 0
        bad = report_coverage(price_coverage(groups, Ms, pd, arms_spec, fam, allow))
        if bad: raise SystemExit(3)
        return 0
    if cmd == 'price-coverage':   # the machine check of stage 0: every key every arm can emit is priced (exit 0), else exit 3
        if '--price-dir' not in a: raise SystemExit('evaluate price-coverage: --price-dir is required')
        groups = opt('--groups', group).split(','); Ms = [int(x) for x in str(opt('--M', '512')).split(',')]
        # --static-only (the submit --dry-run, login node): static key enumeration only, no capture advance (no time step at M >= 512)
        bad = report_coverage(price_coverage(groups, Ms, os.environ['HOI_PRICE_DIR'], opt('--arms', DEFAULT_ARMS), fam, allow, capture='--static-only' not in a))
        if bad: raise SystemExit(3)
        return 0
    # B8 (Sanaa rulings, 21 Oct): fixed-dt ladders only -- the adaptive stage needs --with-adaptive; references are read from the
    # refcache only (never built) unless --allow-ref-build
    if cmd == 'adaptive' and '--with-adaptive' not in a:
        raise SystemExit('evaluate adaptive: disabled by default (Sanaa, 21 Oct: fixed-dt ladders only); pass --with-adaptive to run it')
    global REF_BUILD
    REF_BUILD = '--allow-ref-build' in a; os.environ['HOI_REF_NOBUILD'] = '0' if REF_BUILD else '1'
    capm = opt('--no-ref-cap', 'rhem3')                                   # z2c ruling 3: the no_ref rung cap policy
    if capm not in NOREF_CAP_MODES: raise SystemExit(f'evaluate: --no-ref-cap {capm!r}: one of {NOREF_CAP_MODES}')
    os.environ[NOREF_CAP_ENV] = capm
    if cmd in ('ladder', 'adaptive', 'compare'): M = check_group_M(group, opt('--M', 512, int), allow, f'evaluate {cmd}')
    # z2c ruling 1: the no-build guard is lifted ONLY at M = 256 with --allow-resolution-check-256 (T1 / T5); never at M >= 512
    os.environ[REF256_ENV] = '1' if (cmd in ('ladder', 'adaptive') and allow and group in CHECK256_GROUPS and M == M_CHECK) else '0'
    global CELLS
    if '--cells' in a: CELLS = os.path.abspath(opt('--cells', None))
    if cmd == 'check-cells':      # every cell resolves and lies in the plan --groups x --M (+ T1 / T5 at 256 with --allow-resolution-check-256)
        plan = [(g, int(m)) for g in opt('--groups', group).split(',') for m in str(opt('--M', '512')).split(',')] + ([(g, M_CHECK) for g in CHECK256_GROUPS] if allow else [])
        print(f'check-cells: {check_cells(CELLS, plan)} cells resolve in plan {plan}', flush=True); return 0
    if cmd == 'ladder': return ladder(a[1], opt('--arms', DEFAULT_ARMS), M, fam, workers=W, group=group)
    elif cmd == 'adaptive': return adaptive(a[1], opt('--arms', DEFAULT_ARMS), M, [float(x) for x in opt('--tols', '1e-4,1e-5,1e-6,1e-7,1e-8').split(',')], fam, workers=W, group=group)
    elif cmd == 'compare':
        if '--comparators' not in a or '--group' not in a: raise SystemExit('evaluate compare: --group and --comparators <rows dir of the group> are required')
        return compare(a[1], group, M, opt('--comparators', None), opt('--csv-prefix', None), opt('--png-dir', None), opt('--pdf-dir', None), fam)
    elif cmd == 'summarize': return summarize(a[1], a[2] if len(a) > 2 and not a[2].startswith('--') else None, base=opt('--base', 'base'), csv_prefix=opt('--csv-prefix', None))
    elif cmd == 'figure':
        arms = opt('--arms', None); print('wrote', figure(a[1], a[2], arms.split(',') if arms else None, opt('--tol', None), opt('--png-dir', None), opt('--pdf-dir', None)))
    else: raise SystemExit(f'evaluate: command must be prices / price-coverage / ladder / adaptive / compare / summarize / figure, got {cmd!r}')

if __name__ == '__main__': main(sys.argv[1:])
