#!/usr/bin/env python3
"""run_watch.py -- X-ladder watcher for SOLVER-type runs (DNS builds, coarse
reference arms, NN/LES-CNN rollout arms) on SGE (mseas) or Slurm (ORCD).

WHY THIS EXISTS AND WHY IT IS NOT A SECOND MONITOR (L009)
---------------------------------------------------------
diagnostics/monitor_training.py is the canonical I24 monitor for TRAINING runs:
it parses log.csv epoch rows and compares them to a baseline card. A solver run
has no epochs and no log.csv; its live record is scalars.npz / scalars.csv /
progress.csv. This module therefore covers a population monitor_training.py
cannot parse, and it does NOT re-implement anything it already owns:

  * digests            -> diagnostics/digest_writer.py (imported, not copied)
  * post-sim NaN gate  -> ml_closure/scan_nans.py (the L018 tool; unchanged)
  * training verdicts  -> monitor_training.py (untouched)

The X1-X6 ladder semantics are the same ladder; only the SOURCE differs.

WHAT "BAD" MEANS HERE, AND THE MEASUREMENTS BEHIND EVERY THRESHOLD
-------------------------------------------------------------------
Measured 2026-08-07 on the campaign's own stored records (population: the FULL
stored scalar arrays -- the scan hunts exactly what a mask would hide, L001/L018):

  fine 2048^2, k_cut = sqrt(2)*(2/3)*k_max = 241.359 (PHYSICAL k, L019)
    healthy members FPC-{const,ou,sine,telS-A}, FPCape-const, and both live
    dev runs:                      max k_eff = sqrt(Z/E) over the whole record
                                   ranged 0.95 .. 2.12   (<= 0.009 k_cut)
    FPC-ramp (the real blow-up):   k_eff reached 209.91 = 0.870 k_cut, then NaN

  coarse 256^2, k_cut = 30.17
    NR_ref_none_houli / _jacdealias:  k_eff 2.0 .. 2.7   (0.08 k_cut)
    NR_ref_none (UNMASKED j32):       k_eff 27.8 .. 28.4 (0.94 k_cut) -- and
                                      this run is HEALTHY and COMPLETED.

That last line is the reason a k_eff/k_cut fraction is NOT a portable kill
threshold: a legitimate un-dealiased coarse LES parks permanently at 0.94 k_cut.
Killing on "k_eff approaching k_cut" would have destroyed a good reference arm.
The discriminator is not the LEVEL, it is the RISE AT FLAT ENERGY. FPC-ramp's
last 12 records before NaN (dt 2.5e-4, 20 steps per record):

    Z    4.76 5.17 5.67 6.31 7.14 8.25 9.78 12.1 16.0 24.3 64.8 1.2e24 nan
    E    4.357 ................................................ 4.359  nan
    k    1.04 1.09 1.14 1.20 1.28 1.38 1.50 1.67 1.92 2.36 3.86  209.9 nan

Z x13.6 while E moves 0.05%. That is AB2's imaginary-axis grid-scale mode, not a
cascade -- a cascade moves energy too. Hence two kill rules, both requiring the
flat-E discriminator or an absolute level no healthy record has ever reached:

  A1 LEVEL   k_eff > level_floor, sustained --keff-consec records.
             Fine default 4.0 = 1.9x the worst healthy fine value ever recorded.
             Coarse: NO absolute default -- the floor is 3.0x the run's OWN
             baseline median (first --baseline-n records past spin-up), which
             adapts to the 2.2-vs-27.8 split above instead of guessing it.
  A2 RATE    Z_last/Z_first > --z-growth (3.0) over a --rate-window (8 records)
             while |ln(E_last/E_first)| < --e-flat (0.02), and t > --t-spinup.
             Fires ~2-3 records before A1 on FPC-ramp. GATED on t_spinup because
             spin-up legitimately triples Z at flat E (Z: 0 -> O(1), E pinned at
             the free-stream value) -- ungated it false-fires on every run.

  W  WARN    k_eff > 0.6 x the A1 floor. DIGEST ONLY, never a kill, never a mail.

Localisation honesty: the record is flushed every --flush-hint steps by the
solver, so the finest achievable localisation is one flush, not one step. An
in-loop torch.isfinite at the scalar recorder (the L018 fork port-queue item) is
the only thing that can do better; this watcher cannot and does not claim to.
What it DOES guarantee is that the A2 rate alarm fires while the field is still
finite, which is worth more than a tighter NaN localisation.

THE LADDER
----------
  X1 NONFINITE  any stored scalar non-finite      -> KILL + BROKEN escalation
  X2 S-SIGNAT.  A1 or A2 above                    -> KILL + BROKEN escalation
  X3 STALL      no new record and no mtime growth
                for --stall-min minutes           -> KILL + BROKEN escalation
  X4 VANISHED   job gone from the queue           -> COMPLETE or BROKEN (below)
  X5 RESUBMIT   NOT IMPLEMENTED -- the whitelist is EMPTY BY DECISION for this
                campaign, and that is a deliberate, stated call:
                  - a DNS restart is not bit-exact (AB2's history is an
                    unserialised module-level singleton, so a fresh process
                    silently degrades step 1 to AB1) and every segment's stored
                    `times` restarts at 0 with no stitcher -- see the NO RESTART
                    CHAINING note in scripts/sge/launch_newcases.sh;
                  - the coarse OOD arms are fired by nr_ood_launch.py behind a
                    one-shot marker file, so a resubmit outside it double-fires.
                A job that dies twice would be an escalation anyway; here the
                FIRST death is already escalated, which is stricter, not looser.
  X6 HEARTBEAT  digest only, silent.

  SCIENTIFIC failures (corr collapse, rel divergence, an arm that finishes with
  bad numbers) are NEVER killed and NEVER auto-anything. They are reported in
  the digest and, at completion, in the summary -- a human rules on them.

ESCALATION POLICY (the only two things that generate a mail)
------------------------------------------------------------
  COMPLETE  the run left the queue having reached its target
  BROKEN    X1/X2/X3, or it left the queue without reaching its target, or a
            chain input/output it was supposed to produce is missing
Everything else is silent: digest to reports/<run-name>/ and nothing more.

DIGESTS (I23) land under --repo-dir/reports/<run-name>/ (on /gdata, never
mseas-data2:/home) as progress.csv (event rows, via digest_writer) +
status.md (<= 20 lines) + watch_trace.csv (the t/E/Z/k_eff trace) +
summary.md on completion. Raw .o/.e stay on the cluster (I23a).

USAGE
  # mseas DNS build (local files, SGE)
  python run_watch.py --run-name nc_FPCape-const_short --job-id 1845xxx \\
      --run-dir <hydra-run-dir> --grid fine --t-target 220.5 --t-spinup 20 \\
      --scheduler sge

  # ORCD arm (files + queue behind the mseas control socket, Slurm)
  python run_watch.py --run-name tsaLESCNN_26P --job-id 19894193 \\
      --run-dir /home/sanaamz/qg-data/.../NR_SGSBRINK_26P --scheduler slurm \\
      --remote-shell "ssh -S ~/.ssh/cm-orcd sanaamz@orcd-login.mit.edu" \\
      --target-steps 585611
"""
import argparse
import csv
import getpass
import io
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'diagnostics'))
import digest_writer  # noqa: E402  (I23 digest contract lives in ONE module)

# The queue user is resolved IN PYTHON, never left to the shell: cron runs with
# a minimal environment in which $USER is EMPTY (LOGNAME is set, USER is not),
# so `qstat -u $USER` became `qstat -u` -> rc 127 on every cron pass. The
# tri-state guard held every verdict correctly, but the fleet was queue-blind
# from installation until 2026-08-07 and could not report a completion.
QUEUE_USER = os.environ.get('USER') or getpass.getuser()
QG_ROOT = Path('/gdata/projects/ml_scope/Closure_modeling/QG-closure')
MAIL_SPOOL = QG_ROOT / 'reporting/pending_mail'
L_DOM = 25.132741228718345          # 8*pi, every geometry (PATHS.md)

# k_cut per grid, PHYSICAL (L019 / CONVENTIONS.md section 1):
#   k_max = (N/2) * 2*pi/L ; k_cut = sqrt(2) * (2/3) * k_max
K_CUT = {2048: 241.3592, 256: 30.1699, 512: 60.3398, 1024: 120.6796}

# A1 absolute level floor -- FINE grid only. 1.9x the worst healthy fine k_eff
# ever recorded (2.12, FPC-telS-A). Deliberately absent for coarse: see the
# module docstring (NR_ref_none legitimately sits at 27.8).
LEVEL_FLOOR_FINE = 4.0
LEVEL_FLOOR_BASELINE_MULT = 3.0     # coarse / unknown grid: x the run's own median
WARN_FRAC = 0.6                     # warn at 0.6 x the kill floor (digest only)


def utc():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


# ------------------------------------------------------------------ transport

class Shell:
    """Local or remote (single quoted hop) command/file access."""

    def __init__(self, remote=None, timeout=90):
        self.remote = remote
        self.timeout = timeout

    def sh(self, cmd):
        """Run a shell command; returns (rc, stdout). Never raises on failure."""
        full = f'{self.remote} "{cmd}"' if self.remote else cmd
        try:
            p = subprocess.run(full, shell=True, capture_output=True, text=True,
                               timeout=self.timeout)
            return p.returncode, p.stdout
        except subprocess.TimeoutExpired:
            return 124, ''

    def cat(self, path):
        if not self.remote:
            try:
                return Path(path).read_text(errors='replace')
            except OSError:
                return None
        rc, out = self.sh(f'cat {path}')
        return out if rc == 0 else None

    def mtime(self, path):
        if not self.remote:
            try:
                return os.path.getmtime(path)
            except OSError:
                return None
        rc, out = self.sh(f'stat -c %Y {path}')
        try:
            return float(out.strip()) if rc == 0 else None
        except ValueError:
            return None

    def exists(self, path):
        if not self.remote:
            return Path(path).exists()
        rc, _ = self.sh(f'test -e {path} && echo Y')
        return rc == 0


# --------------------------------------------------------------------- source

class Record:
    """One read of a run's live scalar record.

    cols: {name -> 1-D float array}, always including 't'; 'E'/'Z' when the
    source carries them. n = number of records. bad_i = index of the first
    non-finite entry in ANY float column (None if clean), bad_what its name.
    """

    def __init__(self, kind, path, cols, mtime, bad_i=None, bad_what=None,
                 benign=()):
        self.kind, self.path, self.cols, self.mtime = kind, path, cols, mtime
        self.bad_i, self.bad_what = bad_i, bad_what
        self.benign = list(benign)
        self.n = len(next(iter(cols.values()))) if cols else 0

    def has_ZE(self):
        return 'E' in self.cols and 'Z' in self.cols

    def keff(self):
        E = np.abs(self.cols['E'])
        Z = np.abs(self.cols['Z'])
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.sqrt(Z / np.maximum(E, 1e-300))


PRIMARY = ('E', 'Z', 't')      # the STATE scalars -- the L018 population


def _finite_scan(cols):
    """(first_bad_index, column, benign_notes) over every stored record.

    NOT a blanket isfinite over every column, and the reason is measured
    (2026-08-07, whole stored ensemble):

      * the four documented L018 blow-ups (FPC-ramp, FPCape-{ou,ramp,tel}) go
        non-finite in E AND Z together with everything else, mid-run;
      * EVERY FPSub-sail member (FPSub-sail, FPSub-sail_3900, and the live
        FPSub-sail_6000 dev run) has U_cyl and Re_cyl non-finite in ALL of
        their records from index 0, with E and Z perfectly clean -- and those
        runs completed and are production ensemble members. FPSub_3900 (same
        family, no sail) is clean, so it is a probe undefined for the sail
        geometry: a diagnostic artifact, not a solver failure.

    So: a non-finite in a STATE scalar (E, Z, t) is always a blow-up. A
    non-finite anywhere else counts only as a TRANSITION -- finite at the
    first record, non-finite at the last. A column that was never finite is
    recorded as a benign note and never kills a run. Without this the fleet
    would false-kill FPSub-sail_6000 on its very first pass.
    """
    first, what, benign = None, None, []
    # STATE scalars first so a tie in the first-bad index is attributed to E/Z
    # rather than to whichever derived column happens to precede them in the
    # file: the headline fact in the mail must be the one that matters.
    for k in sorted(cols, key=lambda c: (c not in PRIMARY, c)):
        a = cols[k]
        bad = np.flatnonzero(~np.isfinite(a))
        if not bad.size:
            continue
        if k in PRIMARY:
            if first is None or bad[0] < first:
                first, what = int(bad[0]), k
            continue
        if not np.isfinite(a[0]):
            benign.append(f'{k}: non-finite from record 0 ({bad.size} bad '
                          f'records) -- diagnostic artifact of this geometry, '
                          f'not a blow-up')
        elif not np.isfinite(a[-1]) and (first is None or bad[0] < first):
            first, what = int(bad[0]), k
    return first, what, benign


def _csv_cols(text, alias):
    """Parse a CSV whose columns are numeric; dtype-guard non-numeric ones
    (L022: production files carry metadata columns; never cast blindly)."""
    rdr = csv.DictReader(io.StringIO(text))
    names = rdr.fieldnames or []
    acc = {n: [] for n in names}
    for row in rdr:
        for n in names:
            v = row.get(n)
            try:
                acc[n].append(float(v))
            except (TypeError, ValueError):
                acc[n].append(math.nan if v not in (None, '') else math.nan)
    cols = {}
    for n, vals in acc.items():
        a = np.asarray(vals, dtype=np.float64)
        if np.isnan(a).all():           # a genuinely non-numeric column
            continue
        cols[alias.get(n, n)] = a
    return cols


def read_record(shell, run_dir, prefer=None):
    """Source priority: scalars.npz > scalars.csv > progress.csv.
    Returns a Record, or None if nothing readable exists yet."""
    d = str(run_dir).rstrip('/')

    # 1. solver diag recorder (DNS builds) -- local only; npz over ssh is not
    #    worth base64ing and no remote run in this campaign writes one.
    p = f'{d}/scalars.npz'
    if prefer in (None, 'npz') and not shell.remote and Path(p).exists():
        try:
            z = np.load(p, allow_pickle=True)
            cols = {}
            for k in z.files:
                a = np.asarray(z[k])
                if a.dtype.kind not in 'fi':     # L022 dtype guard (meta is <U)
                    continue                     # ints kept: 'step' maps a
                                                 # record to its saved frame
                cols[k] = a.reshape(a.shape[0], -1)[:, 0].astype(np.float64) \
                    if a.ndim > 1 else a.astype(np.float64)
            if cols:
                n = min(len(v) for v in cols.values())
                cols = {k: v[:n] for k, v in cols.items()}
                bi, bw, bn = _finite_scan(cols)
                return Record('scalars.npz', p, cols, shell.mtime(p), bi, bw, bn)
        except Exception:
            return None                          # mid-write; retry next poll

    # 2. rollout-arm scalar recorder (nr_ref_run / nr_nn_run)
    p = f'{d}/scalars.csv'
    if prefer in (None, 'csv') and shell.exists(p):
        t = shell.cat(p)
        if t:
            cols = _csv_cols(t, {'Z_spec_fullframe': 'Z', 'E_spec_fullframe': 'E'})
            if cols:
                bi, bw, bn = _finite_scan(cols)
                return Record('scalars.csv', p, cols, shell.mtime(p), bi, bw, bn)

    # 3. metric recorder only (the ORCD LES-CNN arm) -- no E/Z available, so
    #    X2 is structurally unavailable there and the watcher says so.
    p = f'{d}/progress.csv'
    if shell.exists(p):
        t = shell.cat(p)
        if t:
            cols = _csv_cols(t, {})
            if cols:
                bi, bw, bn = _finite_scan(cols)
                return Record('progress.csv', p, cols, shell.mtime(p), bi, bw, bn)
    return None


# -------------------------------------------------------------------- ladder

def x2_signature(rec, args, floor):
    """A1 level / A2 rate. Returns (kind, message, detail) or None."""
    if not rec.has_ZE() or rec.n < 3:
        return None
    k = rec.keff()
    t = rec.cols.get('t', np.arange(rec.n, dtype=float))
    E, Z = np.abs(rec.cols['E']), np.abs(rec.cols['Z'])

    # A1 -- level, sustained
    c = int(args.keff_consec)
    if rec.n >= c:
        tail = k[-c:]
        if np.all(np.isfinite(tail)) and np.all(tail > floor):
            return ('X2-A1',
                    f'k_eff = sqrt(Z/E) = {tail[-1]:.3f} > floor {floor:.3f} for '
                    f'{c} consecutive records (t = {t[-1]:.4f}); '
                    f'k_cut = {args.k_cut:.3f}, so k_eff/k_cut = '
                    f'{tail[-1] / args.k_cut:.3f}',
                    dict(rule='A1-level', keff=float(tail[-1]), floor=float(floor)))

    # A2 -- rate at flat energy, past spin-up
    w = int(args.rate_window)
    if rec.n > w and t[-1] > args.t_spinup:
        Z0, Z1 = Z[-w - 1], Z[-1]
        E0, E1 = E[-w - 1], E[-1]
        if (np.isfinite([Z0, Z1, E0, E1]).all() and Z0 > 0 and E0 > 0 and E1 > 0):
            gZ = Z1 / Z0
            gE = abs(math.log(E1 / E0))
            if gZ > args.z_growth and gE < args.e_flat:
                return ('X2-A2',
                        f'enstrophy x{gZ:.2f} over the last {w} records while '
                        f'energy moved {gE * 100:.3f}% (< {args.e_flat * 100:.1f}%) '
                        f'at t = {t[-1]:.4f}: energy-flat enstrophy growth is the '
                        f'AB2 imaginary-axis grid-scale mode, not a cascade. '
                        f'k_eff {k[-w - 1]:.3f} -> {k[-1]:.3f} '
                        f'(k_cut {args.k_cut:.3f})',
                        dict(rule='A2-rate', z_growth=float(gZ), e_drift=float(gE),
                             keff=float(k[-1])))
    return None


def x2_warn(rec, floor):
    if not rec.has_ZE() or rec.n < 1:
        return None
    k = rec.keff()
    if np.isfinite(k[-1]) and k[-1] > WARN_FRAC * floor:
        return f'k_eff {k[-1]:.3f} above {WARN_FRAC:.1f} x kill floor {floor:.3f}'
    return None


def level_floor(rec, args):
    """A1 floor: the fine-grid absolute for fine runs; otherwise 3x the run's
    OWN baseline median, which is what makes this portable between the coarse
    arms that sit at 2.2 and the ones that legitimately sit at 27.8."""
    if args.level_floor is not None:
        return float(args.level_floor)
    if args.grid == 'fine':
        return LEVEL_FLOOR_FINE
    if not rec.has_ZE():
        return float('inf')
    k = rec.keff()
    t = rec.cols.get('t', np.arange(rec.n, dtype=float))
    base = k[(t > args.t_spinup) & np.isfinite(k)][:args.baseline_n]
    if base.size < 20:
        return float('inf')             # not enough baseline yet -> A1 disabled
    return LEVEL_FLOOR_BASELINE_MULT * float(np.median(base))


def resolve_job(shell, args):
    """Return (job_id_or_None, queue_query_ok).

    TRI-STATE ON PURPOSE. A failed queue query (dead ssh socket, qmaster
    hiccup, ssh timeout) is NOT the same as "the job is gone", and conflating
    them would mail a false BROKEN every time the ORCD control socket blipped.
    When queue_query_ok is False the caller skips X3 and X4 entirely and waits.

    --job-name is preferred over --job-id because a run can legitimately be a
    CHAIN: a restart segment, or a resubmission by the campaign's own autofire.
    Re-resolving the name every pass follows the chain; pinning one id would
    report BROKEN the moment a segment handed over.
    """
    # NO PIPELINE, and no inner double quotes. Both matter:
    #  * a pipeline's exit status is the LAST command's, so
    #    `qstat -u $USER | tail | awk ...` returns 0 even when qstat itself
    #    failed -- which defeats the whole tri-state guard and reports a live
    #    job as vanished. That is not hypothetical: it mailed four false
    #    BROKENs on 2026-08-07 while all four jobs were sitting in qstat.
    #  * Shell.sh wraps the command in double quotes for the remote hop, so a
    #    nested pair silently truncates a -o format string (same day, ORCD).
    # The command must also PROVE it answered: rc 0 with empty stdout is
    # indistinguishable from "qmaster said nothing", so the scheduler's own
    # header is required as the liveness proof.
    if args.scheduler == 'slurm':
        rc, out = shell.sh(f'squeue -u {args.queue_user} -o %i,%j')
        proof = 'JOBID'
    else:
        rc, out = shell.sh(f'qstat -u {args.queue_user}')
        proof = 'job-ID'
    if rc != 0 or proof not in (out or ''):
        return None, False
    rows = []
    for ln in (out or '').splitlines():
        f = ln.replace(',', ' ').split()
        if len(f) >= 2 and f[0].split('.')[0].isdigit():
            rows.append([f[0], f[2] if args.scheduler == 'sge' else f[1]])
    if args.job_name:
        # SGE truncates the qstat name column (pfdev_capeshort -> pfdev_cape),
        # so an exact match would silently never fire: compare on the prefix
        # the queue actually shows.
        hits = [r[0] for r in rows if len(r) > 1 and r[1]
                and args.job_name.startswith(r[1])]
        if hits:
            return hits[-1], True
    if args.job_id:
        ids = {r[0] for r in rows}
        # SGE truncates the qstat name column, so id matching is the fallback.
        if str(args.job_id) in ids:
            return str(args.job_id), True
    return None, True


def load_state(rep):
    try:
        return json.loads((Path(rep) / '.watch_state.json').read_text())
    except (OSError, ValueError):
        return {}


def save_state(rep, st):
    try:
        (Path(rep) / '.watch_state.json').write_text(json.dumps(st, indent=1))
    except OSError:
        pass


def kill_job(shell, args, jid):
    """The ONE authorised reflex. Idempotent: a qdel/scancel of an already-dead
    job is a harmless no-op, so coexisting with the launcher's own NaN guard
    (scripts/sge/launch_newcases.sh ncg_<member>) is safe."""
    if args.no_kill or not jid:
        return f'kill SUPPRESSED (--no-kill or no live job id: {jid})'
    cmd = f'scancel {jid}' if args.scheduler == 'slurm' else f'qdel {jid}'
    rc, out = shell.sh(cmd)
    return f'{cmd} -> rc {rc} {out.strip()[:120]}'


# ------------------------------------------------------------------- evidence

def dump_evidence(rec, args, out_dir, kind, detail):
    """On any kill: last clean state, first poisoned frame, the trace leading
    in, and where the nearest saved FIELD frames are. The field itself cannot
    be reconstructed post hoc for a DNS build (frames exist only at save_rate),
    so what is recorded is the frame INDEX either side of the event, which is
    what makes a postmortem possible at all."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = rec.cols.get('t', np.arange(rec.n, dtype=float))
    step = rec.cols.get('step')
    poisoned = rec.bad_i is not None
    i_bad = rec.bad_i if poisoned else rec.n - 1
    i_clean = max(0, i_bad - 1) if poisoned else i_bad

    lo = max(0, i_bad - int(args.trace_records))
    hdr = ['i', 't', 'step'] + (['E', 'Z', 'k_eff'] if rec.has_ZE() else [])
    k = rec.keff() if rec.has_ZE() else None
    with open(out_dir / 'watch_trace.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for i in range(lo, min(rec.n, i_bad + 2)):
            row = [i, f'{t[i]:.6f}', int(step[i]) if step is not None else '']
            if rec.has_ZE():
                row += [f'{rec.cols["E"][i]:.8g}', f'{rec.cols["Z"][i]:.8g}',
                        f'{k[i]:.6g}']
            w.writerow(row)

    ev = dict(
        utc=utc(), run_name=args.run_name, job_id=args.job_id, kind=kind,
        detail=detail, source=rec.kind, source_path=rec.path, n_records=rec.n,
        first_nonfinite_index=rec.bad_i, first_nonfinite_column=rec.bad_what,
        last_clean=dict(index=i_clean, t=float(t[i_clean]),
                        step=int(step[i_clean]) if step is not None else None),
        first_poisoned=(dict(index=i_bad, t=float(t[i_bad]),
                             step=int(step[i_bad]) if step is not None else None)
                        if poisoned else
                        'none -- the record is still entirely finite; this is a '
                        'PRE-NaN alarm and the last_clean entry is the state at '
                        'the moment of the kill'),
        save_rate=args.save_rate,
        last_clean_saved_frame=(int(step[i_clean]) // args.save_rate
                                if step is not None and args.save_rate else None),
        first_poisoned_saved_frame=(int(step[i_bad]) // args.save_rate
                                    if poisoned and step is not None
                                    and args.save_rate else None),
        k_cut=args.k_cut, grid=args.grid,
        localisation_note=(
            'finest achievable localisation is one solver flush, not one step; '
            'an in-loop torch.isfinite at the scalar recorder is the only thing '
            'that can do better (L018 fork port-queue item)'),
        trace_csv=str(out_dir / 'watch_trace.csv'),
    )
    (out_dir / 'WATCH_EVIDENCE.json').write_text(json.dumps(ev, indent=1))
    return ev


# ----------------------------------------------------------------- escalation

def escalate(args, subject, body, out_dir):
    """The ONLY two categories that leave this process: COMPLETE and BROKEN.
    Written to the reports dir (for the next agent session) AND spooled to the
    mseas pending_mail relay (for Sanaa). Everything else stays silent."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / 'ESCALATION.md').write_text(
        f'# {subject}\n\n{body}\n')
    try:
        spool = Path(args.mail_spool)
        spool.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%dT%H%M%S')
        (spool / f'{stamp}_watch_{args.run_name}.mail').write_text(
            f'To: {args.email}\nSubject: {subject}\n\n{body}\n')
    except OSError as e:
        print(f'[watch] WARNING: mail spool failed ({e}); '
              f'escalation is in {out_dir}/ESCALATION.md', flush=True)
    print(f'[watch] ESCALATED: {subject}', flush=True)


def science_flags(rec):
    """Numbers that look wrong but are NOT a reason to kill anything. Reported,
    never acted on -- a human rules on a scientific failure (mandate + I24)."""
    out = []
    for name, bad in (('corr', lambda v: v < 0.2), ('rel', lambda v: v > 1.0)):
        if name in rec.cols and rec.n:
            v = rec.cols[name][-1]
            if np.isfinite(v) and bad(v):
                out.append(f'{name} = {v:.4g} at the last recorded row')
    return out


# ----------------------------------------------------------------------- main

def build_status(args, rec, verdict, notes):
    lines = [f'# {args.run_name}',
             f'updated {utc()}  job {args.job_id} ({args.scheduler})  '
             f'verdict **{verdict}**',
             f'run_dir: {args.run_dir}']
    if rec is None:
        lines.append('source: (no scalar record yet)')
    else:
        t = rec.cols.get('t')
        lines.append(f'source: {rec.kind}  records: {rec.n}  '
                     f't_last: {t[-1]:.4f}' if t is not None and rec.n else
                     f'source: {rec.kind}  records: {rec.n}')
        if rec.has_ZE():
            k = rec.keff()
            lines.append(f'E {rec.cols["E"][-1]:.6g}  Z {rec.cols["Z"][-1]:.6g}  '
                         f'k_eff {k[-1]:.4f}  k_cut {args.k_cut:.2f}  '
                         f'(k_eff/k_cut {k[-1] / args.k_cut:.4f})')
        else:
            lines.append(f'E/Z absent from {rec.kind}: X2 S-signature '
                         f'UNAVAILABLE for this run (X1/X3/X4 active)')
    lines += [f'- {n}' for n in notes][:8]
    return lines[:digest_writer.STATUS_MAX_LINES]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--job-id', default=None)
    ap.add_argument('--job-name', default=None,
                    help='queue job NAME; re-resolved every pass so the watcher '
                         'follows a chain instead of one id (preferred)')
    ap.add_argument('--scheduler', choices=['sge', 'slurm'], default='sge')
    ap.add_argument('--remote-shell', default=None,
                    help='command prefix for a remote host, e.g. the ORCD socket hop')
    ap.add_argument('--grid', choices=['fine', 'coarse', 'unknown'], default='unknown')
    ap.add_argument('--nx', type=int, default=None, help='grid N (sets k_cut)')
    ap.add_argument('--poll', type=float, default=120.0)
    ap.add_argument('--stall-min', type=float, default=45.0,
                    help='minutes with no new record AND no mtime growth = X3')
    ap.add_argument('--t-target', type=float, default=None,
                    help='simulated end time; reaching 0.999x it = COMPLETE')
    ap.add_argument('--target-steps', type=int, default=None,
                    help='alternative completion test on the step column')
    ap.add_argument('--done-marker', default=None,
                    help='path whose existence at job exit certifies COMPLETE')
    ap.add_argument('--expect-output', default=None,
                    help='path that MUST exist when the job exits (chain-break test)')
    ap.add_argument('--t-spinup', type=float, default=0.0,
                    help='A2 is disabled below this t (spin-up triples Z at flat E)')
    ap.add_argument('--keff-consec', type=int, default=3)
    ap.add_argument('--rate-window', type=int, default=8)
    ap.add_argument('--z-growth', type=float, default=3.0)
    ap.add_argument('--e-flat', type=float, default=0.02)
    ap.add_argument('--baseline-n', type=int, default=2000)
    ap.add_argument('--level-floor', type=float, default=None)
    ap.add_argument('--save-rate', type=int, default=0,
                    help='solver save_rate, to name the field frames either side')
    ap.add_argument('--trace-records', type=int, default=300)
    ap.add_argument('--no-kill', action='store_true')
    ap.add_argument('--repo-dir', default=str(QG_ROOT / 'qg-sgs-closure'))
    ap.add_argument('--mail-spool', default=str(MAIL_SPOOL))
    ap.add_argument('--email', default='sanaamz@mit.edu')
    ap.add_argument('--max-hours', type=float, default=96.0)
    ap.add_argument('--queue-user', default=QUEUE_USER,
                    help='user for qstat/squeue; resolved in python because '
                         'cron leaves $USER empty')
    ap.add_argument('--absent-confirm', type=int, default=2,
                    help='consecutive passes a job must be missing from '
                         'the queue before X4 concludes anything')
    ap.add_argument('--once', action='store_true')
    args = ap.parse_args()

    if args.nx:
        args.k_cut = K_CUT.get(args.nx,
                               math.sqrt(2) * (2 / 3) * (args.nx / 2) * 2 * math.pi / L_DOM)
        if args.grid == 'unknown':
            args.grid = 'fine' if args.nx >= 1024 else 'coarse'
    else:
        args.k_cut = K_CUT[2048] if args.grid == 'fine' else K_CUT[256]

    if not (args.job_id or args.job_name):
        ap.error('one of --job-id / --job-name is required')

    shell = Shell(args.remote_shell)
    rep = digest_writer.report_dir(args.repo_dir, args.run_name)
    st = load_state(rep)
    if st.get('terminal'):
        print(f'[watch] {args.run_name}: already terminal '
              f'({st["terminal"]} at {st.get("terminal_utc")}); nothing to do.',
              flush=True)
        return
    if not st:
        digest_writer.append_event(args.repo_dir, args.run_name, 'start',
                                   f'watch {args.scheduler} '
                                   f'{args.job_name or args.job_id} '
                                   f'grid={args.grid} k_cut={args.k_cut:.2f}',
                                   args.job_id or '')
        st = {'started_utc': utc()}
    print(f'[watch] {args.run_name} {args.job_name or args.job_id} '
          f'({args.scheduler}) dir {args.run_dir} grid {args.grid} '
          f'k_cut {args.k_cut:.3f} poll {args.poll:g}s '
          f'stall {args.stall_min:g}min kill={"OFF" if args.no_kill else "ON"}',
          flush=True)

    t0 = time.time()
    last_n = st.get('last_n', -1)
    last_mtime = st.get('last_mtime')
    last_change = st.get('last_change_epoch', time.time())
    warned = set(st.get('warned', []))
    push_needed = False

    while True:
        jid, q_ok = resolve_job(shell, args)
        args.job_id = jid or args.job_id
        rec = read_record(shell, args.run_dir)
        notes, verdict = [], 'OK'
        floor = float('inf')

        if rec is not None:
            floor = level_floor(rec, args)
            if rec.n != last_n or rec.mtime != last_mtime:
                last_n, last_mtime, last_change = rec.n, rec.mtime, time.time()

            # ---- X1 NONFINITE -------------------------------------------
            if rec.bad_i is not None:
                ev = dump_evidence(rec, args, rep, 'X1-NONFINITE',
                                   dict(column=rec.bad_what))
                act = kill_job(shell, args, jid)
                body = (f'X1 NON-FINITE (L018) in {rec.kind} column '
                        f"'{rec.bad_what}' at record {rec.bad_i} "
                        f"(t = {ev['first_poisoned']['t']:.6f}).\n\n"
                        f"Last clean: record {ev['last_clean']['index']} "
                        f"t = {ev['last_clean']['t']:.6f} "
                        f"step = {ev['last_clean']['step']}.\n"
                        f'Action taken: {act}\n\n'
                        f'Evidence: {rep}/WATCH_EVIDENCE.json + watch_trace.csv '
                        f'(last {args.trace_records} records of t/E/Z/k_eff).\n\n'
                        f'NOT auto-resubmitted -- X5 whitelist is empty by '
                        f'decision for this campaign (restarts are not bit-exact; '
                        f'see run_watch.py docstring). Needs your judgement.')
                escalate(args, f'[QG][WATCH][sgs] BROKEN {args.run_name} '
                               f'X1 non-finite', body, rep)
                digest_writer.append_event(args.repo_dir, args.run_name, 'fail',
                                           f'X1 non-finite {rec.bad_what} '
                                           f'@rec {rec.bad_i}', args.job_id)
                st['terminal'], st['terminal_utc'] = 'BROKEN-X1', utc()
                push_needed = True
                break

            # ---- X2 S-SIGNATURE ------------------------------------------
            hit = x2_signature(rec, args, floor)
            if hit:
                kind, msg, detail = hit
                ev = dump_evidence(rec, args, rep, kind, detail)
                act = kill_job(shell, args, jid)
                body = (f'X2 S-SIGNATURE ({detail["rule"]}) -- '
                        f'AB2 imaginary-axis instability, killed BEFORE NaN.\n\n'
                        f'{msg}\n\n'
                        f"State at the kill (still finite): record "
                        f"{ev['last_clean']['index']} "
                        f"t = {ev['last_clean']['t']:.6f} "
                        f"step = {ev['last_clean']['step']}.\n"
                        f'Action taken: {act}\n\n'
                        f'Evidence: {rep}/WATCH_EVIDENCE.json + watch_trace.csv.\n\n'
                        f'Calibration behind the threshold: healthy fine records '
                        f'never exceed k_eff 2.12; FPC-ramp reached 209.9 '
                        f'(0.87 k_cut) before NaN. Consistency check: the same '
                        f'formula reproduces both, and it does NOT fire on '
                        f'NR_ref_none, which sits healthily at 0.94 k_cut.\n\n'
                        f'NOT auto-resubmitted. If this is the usual mechanism, '
                        f're-check S and halve dt before any resubmission.')
                escalate(args, f'[QG][WATCH][sgs] BROKEN {args.run_name} '
                               f'{kind} energy-flat enstrophy growth', body, rep)
                digest_writer.append_event(args.repo_dir, args.run_name, 'fail',
                                           f'{kind} {detail}', args.job_id)
                st['terminal'], st['terminal_utc'] = f'BROKEN-{kind}', utc()
                push_needed = True
                break

            w = x2_warn(rec, floor)
            if w:
                verdict = 'WARN'
                notes.append(f'X2 WARN (digest only, no action): {w}')
            notes += [f'SCIENTIFIC (no action, human rules): {s}'
                      for s in science_flags(rec)]
            notes += [f'BENIGN non-finite (no action): {b}' for b in rec.benign]
        else:
            notes.append('no scalar record readable yet')

        # ---- X3 STALL ---------------------------------------------------
        stalled = (time.time() - last_change) > args.stall_min * 60
        alive = (jid is not None) or (not q_ok)
        if not q_ok:
            notes.append('queue query FAILED this pass -- X3/X4 held '
                         '(a dead socket is not a dead job)')
        if stalled and q_ok and jid is not None and rec is not None:
            ev = dump_evidence(rec, args, rep, 'X3-STALL', dict(
                stall_minutes=args.stall_min, n_records=rec.n))
            act = kill_job(shell, args, jid)
            body = (f'X3 STALL: {rec.kind} has not grown and has not been '
                    f'rewritten for {args.stall_min:g} minutes while the job is '
                    f'still in the queue ({rec.n} records, last t = '
                    f"{ev['last_clean']['t']:.6f}).\n\n"
                    f'Action taken: {act}\n\nEvidence: {rep}/WATCH_EVIDENCE.json\n\n'
                    f'NOT auto-resubmitted. Needs your judgement.')
            escalate(args, f'[QG][WATCH][sgs] BROKEN {args.run_name} X3 stall',
                     body, rep)
            digest_writer.append_event(args.repo_dir, args.run_name, 'fail',
                                       f'X3 stall {args.stall_min:g} min', args.job_id)
            st['terminal'], st['terminal_utc'] = 'BROKEN-X3', utc()
            push_needed = True
            break

        # ---- X6 heartbeat digest (silent) --------------------------------
        (rep / 'status.md').write_text(
            '\n'.join(build_status(args, rec, verdict, notes)) + '\n')
        if verdict == 'WARN' and 'warn' not in warned:
            warned.add('warn')
            push_needed = True
            digest_writer.append_event(args.repo_dir, args.run_name, 'diag',
                                       notes[0][:180], args.job_id)

        # A registered run whose job has never appeared and which has written
        # nothing is PENDING, not broken. Stay dormant and silent.
        if jid is None and q_ok and rec is None and not st.get('ever_seen'):
            print(f'[watch] {args.run_name}: PENDING (no job, no record yet)',
                  flush=True)
            break
        if jid is not None or rec is not None:
            st['ever_seen'] = True

        # Absence must be CONFIRMED. One missed queue answer must never be
        # able to mail a verdict on its own; two independent mechanisms now
        # have to fail together for that to happen.
        if alive:
            st['absent_passes'] = 0
        else:
            st['absent_passes'] = int(st.get('absent_passes', 0)) + 1
            if st['absent_passes'] < args.absent_confirm:
                print(f'[watch] {args.run_name}: job absent '
                      f'({st["absent_passes"]}/{args.absent_confirm} passes) '
                      f'-- holding the verdict', flush=True)
                alive = True

        # ---- X4 VANISHED -> COMPLETE or BROKEN ---------------------------
        if not alive:
            t_last = float(rec.cols['t'][-1]) if (rec and 't' in rec.cols and rec.n) else None
            s_last = (int(rec.cols['step'][-1])
                      if (rec and 'step' in rec.cols and rec.n) else None)
            done = False
            why = []
            if args.done_marker:
                done = shell.exists(args.done_marker)
                why.append(f'completion marker {args.done_marker}: '
                           f'{"present" if done else "ABSENT"}')
            elif args.t_target is not None and t_last is not None:
                done = t_last >= 0.999 * args.t_target
                why.append(f't_last {t_last:.4f} vs target {args.t_target:.4f}')
            elif args.target_steps is not None and s_last is not None:
                done = s_last >= int(0.999 * args.target_steps)
                why.append(f'step_last {s_last} vs target {args.target_steps}')
            else:
                why.append('no completion criterion supplied -- cannot certify '
                           'completion, reporting as needing judgement')
            missing = (args.expect_output and not shell.exists(args.expect_output))
            if missing:
                done = False
                why.append(f'CHAIN BREAK: expected output {args.expect_output} '
                           f'is absent')
            sci = science_flags(rec) if rec else []
            tail = ('\n'.join(f'  - {s}' for s in sci)
                    if sci else '  - none flagged')
            body = ('\n'.join(f'{i + 1}. {w}' for i, w in enumerate(why))
                    + f'\n\nsource: {rec.kind if rec else "(none)"}  '
                      f'records: {rec.n if rec else 0}\n'
                    + (f'final k_eff {rec.keff()[-1]:.4f} of k_cut '
                       f'{args.k_cut:.2f}\n' if rec and rec.has_ZE() and rec.n else '')
                    + f'\nSCIENTIFIC FLAGS (not acted on):\n{tail}\n'
                    + f'\nDigest: {rep}\n')
            if done:
                escalate(args, f'[QG][WATCH][sgs] COMPLETE {args.run_name}',
                         'Run reached its target and left the queue.\n\n' + body, rep)
                digest_writer.append_event(args.repo_dir, args.run_name, 'done',
                                           f'complete; {why[0]}', args.job_id)
                st['terminal'] = 'COMPLETE'
            else:
                escalate(args, f'[QG][WATCH][sgs] BROKEN {args.run_name} '
                               f'left the queue early',
                         'Job left the queue WITHOUT reaching its target.\n\n'
                         + body
                         + '\nNOT auto-resubmitted (X5 whitelist empty by '
                           'decision). Needs your judgement.\n', rep)
                digest_writer.append_event(args.repo_dir, args.run_name, 'fail',
                                           f'left queue early; {why[0]}', args.job_id)
                st['terminal'] = 'BROKEN-X4'
            st['terminal_utc'] = utc()
            push_needed = True
            break

        if args.once or (time.time() - t0) > args.max_hours * 3600:
            break
        time.sleep(args.poll)

    # X6 heartbeat is SILENT and does not churn git: state is persisted so a
    # cron-driven `--once` chain behaves exactly like one resident loop, and a
    # commit/push happens only when something actually changed.
    st.update(last_n=last_n, last_mtime=last_mtime,
              last_change_epoch=last_change, warned=sorted(warned),
              last_seen_utc=utc(), last_job_id=args.job_id)
    save_state(rep, st)
    if push_needed:
        digest_writer.push_reports(args.repo_dir, args.run_name,
                                   f'[cluster][digest] watch {args.run_name} '
                                   f'{st.get("terminal", "update")} '
                                   f'({args.job_id})')
    print(f'[watch] {args.run_name}: exit at {utc()}', flush=True)


if __name__ == '__main__':
    main()
