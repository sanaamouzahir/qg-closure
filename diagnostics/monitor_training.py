#!/usr/bin/env python3
"""monitor_training.py -- live watcher + postmortem verdict for a training run. [fable-authored]

v2 (2026-07-08, CHARTER v1.3 I18): monitoring is part of the submission, not an
accessory. One canonical implementation, submitted TWICE per training job by
scripts/sge/monitor_training_job.sh:

  LIVE      submitted at qsub time WITHOUT -hold_jid; polls <run_dir>/log.csv
            while the trainer runs, emails [QG][MONITOR][<branch>] at the first
            val epoch, every --cadence epochs after, and IMMEDIATELY on any
            trigger. Emits the final verdict when the trainer leaves the queue.
  FINALIZE  submitted WITH -hold_jid <trainer> and --finalize; starts after the
            trainer exits. If the live watcher already emailed a final verdict
            (outbox check), exits silently; otherwise it is the safety net that
            produces the postmortem email the live watcher failed to send.

v3 (2026-07-15, CHARTER v1.4 I23/I24, Sanaa's [QG][GLOBAL] order): the monitor
is now the cluster-side REFLEX ladder -- it ACTS with NO agent present:

  X1 STOP-ON-EXPLODE    EXPLODE trigger (now incl. val > 10x best-so-far) ->
                        qdel the trainer IMMEDIATELY, digest verdict=EXPLODE,
                        email [QG][MONITOR][branch].
  X2 STOP-ON-INVERSION  ORDER-INVERSION persisting X2_PERSIST consecutive eval
                        rows after epoch 2 -> qdel, verdict=ORDER-INVERSION,
                        email. (First occurrence still emails an advisory and
                        keeps watching, as in v2.)
  X3 STOP-ON-STALL      STALL trigger -> qdel, verdict=STALL, email.
  X4 AUTO-DIAGNOSE      on ANY of X1-X3: qsub diagnostics/diag_bundle_job.sh on
                        the last saved checkpoint; the bundle pushes its table
                        to reports/<run-name>/diag_<trigger>/ and emails it.
                        Evidence is READY, not requested, when Sanaa looks.
  X5 AUTO-RESUBMIT      WHITELIST ONLY (node failure / preemption / transient
                        CUDA-driver signature in the trainer log): run the
                        --resubmit-cmd file ONCE (marker-guarded), email old+new
                        ids. NEVER fires on a scientific failure (X1-X3): those
                        need locally-authored code, so they wait for a session
                        -- by design, not by limitation.
  X6 HEARTBEAT          job alive but no new eval row for X6_FACTOR x the
                        median epoch time -> email verdict=SILENT (once per
                        silence; re-arms when rows resume).

  DIGEST (I23b): at every new eval epoch and on every verdict change the
  monitor writes reports/<run-name>/{progress.csv,status.md} under --repo-dir
  and pushes via digest_writer.py (I22b explicit-path add, I22c retry loop).
  Anything not X1-X6 waits for the next local session; the monitor never edits
  code, never changes configs, never picks a fix. --no-reflex restores the v2
  observe-only behavior (spot checks).

Triggers (each fires at most once; ORDER-INVERSION and the legacy statistical
triggers email and KEEP WATCHING; EXPLODE and FAIL email and exit):

  EXPLODE          non-finite train/val, pooled val > 10 abs or > 8x ep0, or a
                   per-order val > 10x its epoch-5 value. ACTION per I14:
                   qdel + diagnose + resubmit (branch authority; not BLOCKED).
  ORDER-INVERSION  (I18c, new) after epoch 2: any order's val rel-L2 exceeds
                   its baseline-card physics-init median by > inversion_factor,
                   OR the documented easy->hard ordering is violated.
                   Loss-level triggers alone are insufficient -- the 2026-07-08
                   deriv7_cond_local incident (job 1827034) is the proof case.
  LR_SANITY        val worsens monotonically over the first 10 epochs.
  OSCILLATE        >6 derivative sign changes of one order in a 10-ep window
                   while the others are flat (the Ndot signature).
  IMBALANCE        one order improved >5x more than another since epoch 10,
                   sustained 20 epochs.
  STALL            best val unimproved for 60 epochs with lr > 0.2x initial.
  FAIL             traceback in the stdout log, or trainer left the queue
                   before its first val epoch.
  DONE             trainer left the queue after >= 1 val epoch (final verdict
                   email summarises best/last vs the baseline card).

Baseline card (I18d): --baseline-card <json> carries the template's expected
curve -- physics-init medians, expected ordering, control-run reference epochs.
The monitor compares against the card, not just against NaN/explosion. JSON on
purpose (hard rule 4: PyYAML float parsing is banned territory).

Email path: compute nodes on this cluster have a broken sendmail
(libmysqlclient.so.18 missing -- observed 2026-07-08); the head node works.
send_email() therefore ALWAYS writes the body to <run_dir>/monitor_outbox/ and
then tries mailx/mail/sendmail; if all fail it submits a subject-only qsub
notify job (-m e) so the verdict still reaches a phone via qmaster mail, with
the full table in the outbox file. Silence is a violation (I18b).

Usage:
  python monitor_training.py --run-dir <dir-with-log.csv> --branch <branch> \
      [--job-id <sge-id>] [--baseline-card diagnostics/baseline_cards/T1_deriv7.json] \
      [--log <trainer-stdout-log>] [--email you@mit.edu] [--interval 120] \
      [--cadence 5] [--finalize] [--once] [--exit-on-trigger] \
      [--repo-dir <branch-root>] [--run-name <digest-name>] \
      [--resubmit-cmd <file>] [--no-reflex] [--no-digest-push]
"""
import argparse
import csv
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import digest_writer as dw  # noqa: E402  (sibling module; I23b digest)

# Shared spool relayed by an mseas cron (reporting/send_pending.sh, every 10 min).
# The ONLY delivery channel trusted off-mseas: compute-node mailx/sendmail can
# return rc=0 while the message is silently dropped (no off-node relay).
# QG_PENDING_MAIL_DIR override exists for the reflex-ladder test harness ONLY
# (a test must never mail Sanaa).
PENDING_MAIL_DIR = Path(os.environ.get(
    'QG_PENDING_MAIL_DIR',
    '/gdata/projects/ml_scope/Closure_modeling/QG-closure/reporting/pending_mail'))

ORDER_PREFIX = 'val_'
NON_ORDER_COLS = {'epoch', 'lr', 'train_relL2', 'val_relL2', 'best_val', 'elapsed_s'}
FLAT_REL_RANGE = 0.05      # "other orders flat" = rel range < 5% over the window
OSC_WINDOW = 10
OSC_SIGN_CHANGES = 6
EXPLODE_ABS = 10.0         # pooled val above this = blow-up regardless of ep0
EXPLODE_REL_EP0 = 8.0      # pooled val above 8x its ep0 value
EXPLODE_FACTOR = 10.0      # a per-order val above 10x its epoch-5 value
EXPLODE_BASE_EPOCH = 5
IMBALANCE_FACTOR = 5.0
IMBALANCE_START = 10
IMBALANCE_SUSTAIN = 20
STALL_EPOCHS = 60
STALL_LR_FRAC = 0.2
LR_SANITY_EPOCHS = 10
FATAL = {'EXPLODE', 'FAIL'}   # email + exit; everything else emails + keeps watching

# ---- I24 reflex-ladder constants (v3) ----
EXPLODE_X_BEST = 10.0      # X1: pooled val above 10x its best-so-far
X2_PERSIST = 3             # X2: inversion must persist this many consecutive eval rows
X6_FACTOR = 3.0            # X6: silence threshold = 3x median epoch time
X5_MARKER = '.x5_resubmitted'
X5_WHITELIST = (           # X5: transient node/driver signatures ONLY. Deliberately
    'uncorrectable ecc error',   # excludes OOM and every scientific failure --
    'gpu is lost',               # those wait for a session (I24).
    'gpu has fallen off the bus',
    'nvml',
    'cuda error: unknown error',
    'driver shutting down',
    'no cuda-capable device is detected',
    'bus error',
    'stale file handle',
    'node failure',
    'transport endpoint is not connected',
)
REFLEX_RUNG = {'EXPLODE': 'X1', 'STALL': 'X3'}   # kind -> rung for single-hit stops

# 6.1 header: config.json keys worth a phone screen, in display order.
HEADER_KEYS = ('model', 'run_name', 'lr', 'epochs', 'batch_size', 'compute_dtype',
               'rel_floor', 'n_snapshots', 'out_orders', 'grad_kernel', 'n_params',
               'seed', 'weight_decay')


# ---------------------------------------------------------------- log parsing

def read_log(path):
    """Parse log.csv -> (order_names, rows). Rows are dicts of floats keyed by column."""
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = []
        for r in reader:
            try:
                rows.append({k: float(v) for k, v in r.items() if k is not None and v not in (None, '')})
            except (TypeError, ValueError):
                # partially-written last line during an epoch flush -- skip
                continue
    orders = [c for c in cols if c.startswith(ORDER_PREFIX) and c not in NON_ORDER_COLS]
    return orders, rows


def fmt_rows(rows, idxs, orders, medians=None):
    """Render selected log rows; with a card, append (xmed) ratios per order."""
    hdr = ['epoch', 'lr', 'val_relL2', 'best_val'] + orders
    lines = [','.join(hdr) + (',  ratios-to-physics-init-median' if medians else '')]
    for i in idxs:
        r = rows[i]
        cells = [f"{int(r.get('epoch', -1))}"]
        cells += [f"{r.get(c, float('nan')):.4g}" for c in hdr[1:]]
        line = ','.join(cells)
        if medians:
            rat = ' '.join(f"{o.replace(ORDER_PREFIX, '')}x{r.get(o, float('nan')) / medians[o]:.1f}"
                           for o in orders if medians.get(o))
            line += f"   [{rat}]"
        lines.append(line)
    return '\n'.join(lines)


# ------------------------------------------------------------------- triggers

def check_explode(orders, rows, card):
    best = float('inf')
    for r_i, r in enumerate(rows):
        vals = [r.get(c) for c in orders + ['val_relL2', 'train_relL2']]
        if any(v is not None and not math.isfinite(v) for v in vals):
            return ('EXPLODE', f"non-finite value at epoch {int(r['epoch'])}", [r_i])
        v = r.get('val_relL2')
        if v is not None and v > EXPLODE_ABS:
            return ('EXPLODE', f"val_relL2 = {v:.3g} > {EXPLODE_ABS:g} absolute at "
                               f"epoch {int(r['epoch'])}", [0, r_i])
        v0 = rows[0].get('val_relL2') if rows else None
        if v is not None and v0 and v > EXPLODE_REL_EP0 * v0:
            return ('EXPLODE', f"val_relL2 = {v:.3g} > {EXPLODE_REL_EP0:g}x its ep0 "
                               f"value {v0:.3g} at epoch {int(r['epoch'])}", [0, r_i])
        if (v is not None and math.isfinite(v) and math.isfinite(best)
                and v > EXPLODE_X_BEST * best):
            return ('EXPLODE', f"val_relL2 = {v:.3g} > {EXPLODE_X_BEST:g}x its "
                               f"best-so-far {best:.3g} at epoch {int(r['epoch'])} "
                               "(I24 X1)", [r_i])
        if v is not None and math.isfinite(v):
            best = min(best, v)
    if len(rows) <= EXPLODE_BASE_EPOCH:
        return None
    base = rows[EXPLODE_BASE_EPOCH]
    for o in orders:
        b = base.get(o)
        if not b or b <= 0:
            continue
        for r_i in range(EXPLODE_BASE_EPOCH + 1, len(rows)):
            v = rows[r_i].get(o, 0.0)
            if v > EXPLODE_FACTOR * b:
                return ('EXPLODE',
                        f"{o} = {v:.3g} at epoch {int(rows[r_i]['epoch'])} "
                        f"> {EXPLODE_FACTOR:g}x its epoch-{EXPLODE_BASE_EPOCH} value {b:.3g}",
                        [EXPLODE_BASE_EPOCH, r_i])
    return None


def check_order_inversion(orders, rows, card):
    """I18c. Needs a baseline card; silent (never fires) without one."""
    if not card or not rows:
        return None
    medians = card_medians(card, orders)
    if not medians:
        return None
    factor = card.get('inversion_factor', 1.5)
    min_ep = card.get('inversion_min_epoch', 2)
    ordering = [ORDER_PREFIX + o for o in card.get('expected_ordering', [])]
    ordering = [o for o in ordering if o in orders]
    for r_i, r in enumerate(rows):
        if r.get('epoch', 0) <= min_ep:
            continue
        for o in orders:
            med, v = medians.get(o), r.get(o)
            if med and v is not None and v > factor * med:
                return ('ORDER-INVERSION',
                        f"{o} = {v:.3g} at epoch {int(r['epoch'])} > {factor:g}x its "
                        f"physics-init median {med:.3g} (baseline card "
                        f"'{card.get('template', '?')}')", [max(0, r_i - 2), r_i])
        vs = [r.get(o) for o in ordering]
        if len(vs) >= 2 and all(v is not None for v in vs):
            for a in range(len(vs) - 1):
                if vs[a] > vs[a + 1]:
                    return ('ORDER-INVERSION',
                            f"easy->hard ordering violated at epoch {int(r['epoch'])}: "
                            f"{ordering[a]} = {vs[a]:.3g} > {ordering[a + 1]} = "
                            f"{vs[a + 1]:.3g} (card expects "
                            f"{' < '.join(card['expected_ordering'])})",
                            [max(0, r_i - 2), r_i])
    return None


def _inversion_bad(r, orders, medians, factor, ordering):
    for o in orders:
        med, v = medians.get(o), r.get(o)
        if med and v is not None and v > factor * med:
            return True
    vs = [r.get(o) for o in ordering]
    if len(vs) >= 2 and all(v is not None for v in vs):
        for a in range(len(vs) - 1):
            if vs[a] > vs[a + 1]:
                return True
    return False


def inversion_streak(orders, rows, card):
    """I24 X2: trailing count of consecutive eval rows (epoch > min_ep) that
    violate the baseline card. X2 qdel fires at >= X2_PERSIST."""
    if not card or not rows:
        return 0
    medians = card_medians(card, orders)
    if not medians:
        return 0
    factor = card.get('inversion_factor', 1.5)
    min_ep = card.get('inversion_min_epoch', 2)
    ordering = [ORDER_PREFIX + o for o in card.get('expected_ordering', [])]
    ordering = [o for o in ordering if o in orders]
    n = 0
    for r in reversed(rows):
        if r.get('epoch', 0) <= min_ep:
            break
        if _inversion_bad(r, orders, medians, factor, ordering):
            n += 1
        else:
            break
    return n


def check_oscillate(orders, rows, card):
    if len(rows) < OSC_WINDOW + 1:
        return None
    w = list(range(len(rows) - OSC_WINDOW - 1, len(rows)))
    for o in orders:
        d = [rows[w[i + 1]].get(o, 0) - rows[w[i]].get(o, 0) for i in range(len(w) - 1)]
        sc = sum(1 for i in range(len(d) - 1) if d[i] * d[i + 1] < 0)
        if sc <= OSC_SIGN_CHANGES:
            continue
        others_flat = True
        for oo in orders:
            if oo == o:
                continue
            vs = [rows[i].get(oo, 0) for i in w]
            mid = sorted(vs)[len(vs) // 2]
            if mid > 0 and (max(vs) - min(vs)) / mid >= FLAT_REL_RANGE:
                others_flat = False
                break
        if others_flat:
            return ('OSCILLATE',
                    f"{o}: {sc} sign changes of d(val)/d(epoch) in the last "
                    f"{OSC_WINDOW}-epoch window while other orders are flat "
                    f"(<{FLAT_REL_RANGE:.0%} rel range)", w)
    return None


def check_imbalance(orders, rows, card):
    if len(rows) <= IMBALANCE_START + IMBALANCE_SUSTAIN:
        return None
    base = {o: rows[IMBALANCE_START].get(o, 0) for o in orders}
    if any(b <= 0 for b in base.values()):
        return None
    streak = 0
    for r_i in range(IMBALANCE_START + 1, len(rows)):
        gains = {o: base[o] / max(rows[r_i].get(o, float('inf')), 1e-300) for o in orders}
        hi, lo = max(gains, key=gains.get), min(gains, key=gains.get)
        cond = gains[hi] > IMBALANCE_FACTOR * gains[lo]
        streak = streak + 1 if cond else 0
        if streak >= IMBALANCE_SUSTAIN:
            return ('IMBALANCE',
                    f"{hi} improved {gains[hi]:.2f}x vs {lo} {gains[lo]:.2f}x since epoch "
                    f"{IMBALANCE_START} (ratio > {IMBALANCE_FACTOR:g}), sustained "
                    f"{IMBALANCE_SUSTAIN} epochs (through epoch {int(rows[r_i]['epoch'])})",
                    [IMBALANCE_START, r_i - IMBALANCE_SUSTAIN + 1, r_i])
    return None


def check_stall(orders, rows, card):
    if len(rows) < STALL_EPOCHS + 1:
        return None
    lr0 = rows[0].get('lr', 0)
    last_improve = 0
    best = float('inf')
    for r_i, r in enumerate(rows):
        if r.get('val_relL2', float('inf')) < best:
            best = r['val_relL2']
            last_improve = r_i
    r_i = len(rows) - 1
    if (r_i - last_improve >= STALL_EPOCHS
            and rows[r_i].get('lr', 0) > STALL_LR_FRAC * lr0):
        return ('STALL',
                f"best val {best:.3g} unimproved for {r_i - last_improve} epochs "
                f"(since epoch {int(rows[last_improve]['epoch'])}) with lr "
                f"{rows[r_i]['lr']:.3g} > {STALL_LR_FRAC:g}x initial {lr0:.3g}",
                [last_improve, r_i])
    return None


def check_lr_sanity(orders, rows, card):
    if len(rows) < LR_SANITY_EPOCHS:
        return None
    w = rows[:LR_SANITY_EPOCHS]
    if all(w[i + 1].get('val_relL2', 0) > w[i].get('val_relL2', 0) for i in range(len(w) - 1)):
        return ('LR_SANITY',
                f"val_relL2 worsens monotonically over epochs 0..{LR_SANITY_EPOCHS - 1} "
                f"({w[0]['val_relL2']:.3g} -> {w[-1]['val_relL2']:.3g}) -- lr likely too high",
                list(range(LR_SANITY_EPOCHS)))
    return None


# ORDER-INVERSION first: it is the absolute-baseline check the 1827034 incident
# proved necessary; the statistical checks are relative and blind to a run that
# is born broken.
CHECKS = [check_explode, check_order_inversion, check_oscillate,
          check_imbalance, check_stall, check_lr_sanity]


# --------------------------------------------------------------- card / header

def load_card(path):
    if not path:
        return None
    try:
        with open(path) as f:
            card = json.load(f)
        card['_path'] = str(path)
        return card
    except Exception as e:
        print(f"[monitor] WARNING: baseline card unreadable ({e}); "
              "ORDER-INVERSION and card comparisons disabled.", flush=True)
        return None


def card_medians(card, orders):
    """Map card physics_init_median keys (Ndot,...) onto log columns (val_Ndot,...)."""
    med = card.get('physics_init_median', {}) if card else {}
    return {o: med[o.replace(ORDER_PREFIX, '')] for o in orders
            if o.replace(ORDER_PREFIX, '') in med}


def param_header(run_dir, branch, job_id, card):
    """6.1 parameter header from <run_dir>/config.json -- first block of every email."""
    lines = [f"run: {Path(run_dir).name}  branch: {branch}  trainer-job: {job_id or '?'}",
             f"run_dir: {run_dir}", f"ckpt: {run_dir}/best.pt (+ last.pt)"]
    cfg_path = Path(run_dir) / 'config.json'
    try:
        with open(cfg_path) as f:
            cfg = json.load(f)
        kv = [f"{k}={cfg[k]}" for k in HEADER_KEYS if k in cfg]
        roots = cfg.get('sweep_roots') or cfg.get('roots')
        if roots:
            kv.append(f"pool={len(roots)} roots ({Path(str(roots[0])).parent.name}, ...)")
        lines.append('  '.join(kv) if kv else "config.json has no known keys")
    except Exception:
        lines.append(f"6.1 HEADER INCOMPLETE: {cfg_path} unreadable -- "
                     "recover parameters from the submit script before quoting numbers")
    if card:
        med = card.get('physics_init_median', {})
        lines.append(f"baseline card: {card.get('template', '?')} ({card.get('_path')})  "
                     f"physics-init medians: "
                     + ' '.join(f"{k}={v}" for k, v in med.items()))
    return '\n'.join(lines)


# --------------------------------------------------------------------- email

def send_email(subject, body, to, run_dir, notify_qsub=True):
    """Outbox first (always), then mailx/mail/sendmail, then a subject-only
    qsub notify job as the last resort (compute-node sendmail is broken on this
    cluster; qmaster mail is not). Returns the delivery channel used."""
    outbox = Path(run_dir) / 'monitor_outbox'
    outbox.mkdir(exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%dT%H%M%S')
    slug = ''.join(ch if ch.isalnum() else '_' for ch in subject)[:80]
    out_file = outbox / f"{stamp}_{slug}.txt"
    out_file.write_text(f"Subject: {subject}\nTo: {to}\nDate: {stamp}\n\n{body}\n")

    text = f"{body}\n\n[full copy: {out_file}]"
    on_mseas = socket.gethostname().startswith('mseas')
    if on_mseas:
        # Direct mail is trusted ONLY from mseas (the one host with a relay).
        for cmd in (['mailx', '-s', subject, to], ['mail', '-s', subject, to]):
            if shutil.which(cmd[0]):
                r = subprocess.run(cmd, input=text.encode(), capture_output=True)
                if r.returncode == 0 and not r.stderr:
                    print(f"[monitor] MAILED via {cmd[0]}: {subject}", flush=True)
                    return cmd[0]
        sm = shutil.which('sendmail') or '/usr/sbin/sendmail'
        if os.path.exists(sm):
            msg = f"To: {to}\nSubject: {subject}\n\n{text}"
            r = subprocess.run([sm, '-t'], input=msg.encode(), capture_output=True)
            if r.returncode == 0 and not r.stderr:
                print(f"[monitor] MAILED via sendmail: {subject}", flush=True)
                return 'sendmail'
    # Off-mseas (or mseas direct failed): queue for the mseas relay cron.
    # Compute-node mailx rc=0 proves nothing (2026-07-09: five rc=0 mails lost),
    # so it is never attempted here.
    try:
        PENDING_MAIL_DIR.mkdir(parents=True, exist_ok=True)
        pf = PENDING_MAIL_DIR / f"{stamp}_{slug}.mail"
        pf.write_text(f"To: {to}\nSubject: {subject}\n\n{text}\n")
        print(f"[monitor] QUEUED for mseas relay (<=10 min): {pf}", flush=True)
        return 'pending-relay'
    except OSError as e:
        print(f"[monitor] pending-relay queue failed: {e}", flush=True)
    if notify_qsub and shutil.which('qsub'):
        # Subject-only phone ping via qmaster mail; body stays in the outbox.
        name = ('QGMON_' + ''.join(ch if ch.isalnum() else '_' for ch in subject)
                .replace('_QG__MONITOR__', ''))[:120]
        r = subprocess.run(['qsub', '-b', 'y', '-N', name, '-m', 'e', '-M', to,
                            '-o', str(outbox), '-e', str(outbox), '/bin/true'],
                           capture_output=True, text=True)
        if r.returncode == 0:
            print(f"[monitor] mail broken on this node -- qsub notify sent "
                  f"({name}); body in {out_file}", flush=True)
            return 'qsub-notify'
    print(f"[monitor] WARNING: NO delivery channel worked; verdict only in "
          f"{out_file}", flush=True)
    return 'outbox-only'


def _indent_block(text, pad='    '):
    return '\n'.join(pad + ln if ln.strip() else ln for ln in text.splitlines())


def _numbered(items, pad='    '):
    """Sanaa's email convention: indented 'N. ' points with a blank line
    between every point."""
    out = []
    for i, it in enumerate(items, 1):
        body = _indent_block(it, pad + '   ').lstrip()
        out.append(f"{pad}{i}. {body}")
    return '\n\n'.join(out)


def build_body(kind, msg, run_dir, branch, job_id, card, orders, rows, idxs, next_items):
    """Body layout per Sanaa's convention (2026-07-08): PARAMETERS OF THE RUN
    first; BOLD + CAPITAL section titles; indented, numbered, blank-line-
    separated points; highlight what matters."""
    medians = card_medians(card, orders) if card else None
    recent = sorted(set((idxs or []) + list(range(max(0, len(rows) - 6), len(rows)))))
    table = fmt_rows(rows, recent, orders, medians) if rows else '(no epochs parsed yet)'
    hdr_items = [ln for ln in param_header(run_dir, branch, job_id, card).splitlines()
                 if ln.strip()]
    return ('**PARAMETERS OF THE RUN**\n\n'
            + _numbered(hdr_items) + '\n\n\n'
            + f'**VERDICT: {kind}**\n\n'
            + _indent_block(msg) + '\n\n\n'
            + '**PER-ORDER TABLE (RECENT + OFFENDING EPOCHS)**\n\n'
            + _indent_block(table) + '\n\n\n'
            + '**NEXT**\n\n'
            + _numbered(next_items) + '\n')


def next_for(kind, run_dir, reflex=False):
    if kind in ('EXPLODE', 'STALL') and reflex:
        rung = REFLEX_RUNG.get(kind, 'X2')
        return [f"REFLEX {rung} already qdel'd the trainer; X4 diagnostic bundle qsub'd "
                f"-- its table lands in reports/<run>/diag_{kind}/ (I24).",
                "WAITING for a session: code/config fix + resubmit under the same "
                "template (X5 never refires a scientific failure)."]
    if kind == 'ORDER-INVERSION' and reflex:
        return ["REFLEX X2 already qdel'd the trainer (inversion persisted "
                f"{X2_PERSIST} consecutive evals); X4 bundle qsub'd -> "
                "reports/<run>/diag_ORDER-INVERSION/.",
                "WAITING for a session: per-member median-vs-mean read + fix per I18c."]
    if kind == 'SILENT':
        return ["I24 X6: job alive but silent -- next session: ssh tail the trainer "
                "log; suspect NFS stall or an epoch-time regression before qdel."]
    if kind == 'RESUBMITTED':
        return ["I24 X5 fired ONCE (marker set). Verify the new unit's job ids in "
                "qstat next session; a second transient failure waits for judgment."]
    if kind == 'EXPLODE':
        return ["per I14: **QDEL + DIAGNOSE + RESUBMIT** under the same template "
                "(branch authority; not BLOCKED). Attach this table to the ACTED email."]
    if kind == 'ORDER-INVERSION':
        return ["(RECOMMENDED) per-member MEDIAN-vs-MEAN before trusting any pooled number:\n"
                f"python diagnostics/diagnose_error_distribution.py --ckpt {run_dir}/last.pt\n"
                "attach its table to the follow-up (I18c); loss-level triggers are insufficient.",
                "if median ~ card level but mean >> median: unfloored-eval artifact -> F1 "
                "metric fix (floored/median eval); qdel+resubmit per I14 if best-selection "
                "is corrupted.",
                "escalate **[QG][BLOCKED] to Fable SAME DAY** if unresolved in one cycle (I19)."]
    if kind == 'DONE':
        return ["eval per-root breakdown (eval_deriv_by_root.py) BEFORE quoting the pooled val.",
                "compare best/last vs the baseline card plateau in the LANDED email."]
    if kind == 'FAIL':
        return ["read the log tail above, fix, resubmit per I14; if the cause is outside "
                "the branch, **[QG][BLOCKED]** to Fable."]
    return ["no action needed; next cadence email in --cadence epochs."]


# ----------------------------------------------------------------------- main

def job_alive(job_id):
    return subprocess.run(['qstat', '-j', str(job_id)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def median_epoch_time(rows):
    """I24 X6 helper: median per-epoch seconds from the elapsed_s column.
    Handles both cumulative (monotone -> diffs) and per-epoch encodings.
    Returns None when fewer than 3 usable values exist."""
    el = [r.get('elapsed_s') for r in rows if r.get('elapsed_s') is not None]
    if len(el) < 3:
        return None
    samples = ([b - a for a, b in zip(el, el[1:])]
               if all(b >= a for a, b in zip(el, el[1:])) else el)
    samples = [s for s in samples if s > 0]
    return sorted(samples)[len(samples) // 2] if samples else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True, help='dir containing log.csv')
    ap.add_argument('--branch', required=True, help='branch tag for the [QG][MONITOR][<branch>] subject')
    ap.add_argument('--job-id', default=None, help='SGE id of the training job; monitor exits when it leaves qstat')
    ap.add_argument('--log', default=None, help='trainer stdout log (optional; enables traceback detection)')
    ap.add_argument('--baseline-card', default=None, help='JSON baseline card (I18d); required for ORDER-INVERSION')
    ap.add_argument('--email', default=os.environ.get('QG_NOTIFY_EMAIL', 'sanaamz@mit.edu'))
    ap.add_argument('--interval', type=float, default=120.0, help='poll seconds')
    ap.add_argument('--cadence', type=int, default=5, help='email every N epochs (I18b)')
    ap.add_argument('--max-hours', type=float, default=96.0, help='hard runtime cap')
    ap.add_argument('--once', action='store_true', help='single pass (no loop) -- for qlogin spot checks')
    ap.add_argument('--finalize', action='store_true',
                    help='held postmortem mode (-hold_jid): only email if the live watcher did not')
    ap.add_argument('--exit-on-trigger', action='store_true',
                    help='exit 2 on ANY trigger (supervisor-side background use); default: only EXPLODE/FAIL exit')
    ap.add_argument('--repo-dir',
                    default=os.environ.get('QG_REPO_DIR') or os.environ.get('SGE_O_WORKDIR', '.'),
                    help='branch checkout root; digests go to <repo-dir>/reports/<run-name>/ (I23b)')
    ap.add_argument('--run-name', default=None,
                    help='digest dir name (default: basename of --run-dir)')
    ap.add_argument('--resubmit-cmd', default=os.environ.get('QG_RESUBMIT_CMD'),
                    help='file holding the exact resubmission command of the WHOLE unit (I24 X5)')
    ap.add_argument('--no-reflex', action='store_true',
                    help='observe-only v2 behavior: no qdel, no X4/X5/X6, digest still written')
    ap.add_argument('--no-digest-push', action='store_true',
                    help='write digests but skip git push (test harness)')
    args = ap.parse_args()

    run_dir = str(Path(args.run_dir))
    run_name = args.run_name or Path(run_dir).name
    log = Path(run_dir) / 'log.csv'
    card = load_card(args.baseline_card)
    reflex = not args.no_reflex
    fired = set()
    last_mailed_ep = None
    t0 = time.time()
    subj = lambda tag, ep: f"[QG][MONITOR][{args.branch}] {Path(run_dir).name} ep{ep} {tag}"

    def email(kind, msg, orders, rows, idxs):
        ep = int(rows[-1]['epoch']) if rows else -1
        body = build_body(kind, msg, run_dir, args.branch, args.job_id, card,
                          orders, rows, idxs, next_for(kind, run_dir, reflex))
        send_email(subj(kind, ep), body, args.email, run_dir)

    def digest(verdict, orders, rows, final=False):
        """I23b: reports/<run-name>/{progress.csv,status.md[,summary.md]} + push."""
        hdr = param_header(run_dir, args.branch, args.job_id, card).splitlines()
        try:
            dw.write_digest(args.repo_dir, run_name, rows, orders, hdr, args.job_id,
                            verdict, next_for(verdict, run_dir, reflex), final)
            if not args.no_digest_push:
                ep = int(rows[-1]['epoch']) if rows else -1
                dw.push_reports(args.repo_dir, run_name,
                                f"[cluster][digest] {run_name} ep{ep} {verdict}")
        except Exception as e:
            print(f"[monitor] digest write/push failed: {e}", flush=True)

    def qdel_trainer(rung):
        if not args.job_id:
            print(f"[monitor] REFLEX {rung}: no --job-id, cannot qdel", flush=True)
            return
        r = subprocess.run(['qdel', str(args.job_id)], capture_output=True, text=True)
        print(f"[monitor] REFLEX {rung}: qdel {args.job_id} rc={r.returncode} "
              f"{(r.stdout + r.stderr).strip()[:120]}", flush=True)

    def x4_diagnose(trigger):
        """I24 X4: qsub the standing diagnostic bundle; evidence must be READY."""
        script = Path(args.repo_dir) / 'diagnostics' / 'diag_bundle_job.sh'
        if not script.exists() or not shutil.which('qsub'):
            print(f"[monitor] X4: unavailable (script={script}, "
                  f"qsub={'yes' if shutil.which('qsub') else 'NO'})", flush=True)
            return None
        logdir = Path(args.repo_dir) / 'logs'
        logdir.mkdir(exist_ok=True)
        name = f"diagB_{run_name}"[:14]
        # all.q: diagnostics NEVER run on the GPU queue (Sanaa ruling 2026-07-15)
        r = subprocess.run(['qsub', '-terse', '-q', 'all.q',
                            '-N', name, '-m', 'ea', '-M', args.email,
                            '-o', str(logdir), '-e', str(logdir),
                            str(script), run_dir, str(args.repo_dir), run_name,
                            trigger, args.branch, args.email],
                           capture_output=True, text=True)
        jid = r.stdout.strip().split('.')[0] if r.returncode == 0 else None
        print(f"[monitor] X4: diag bundle -> "
              f"{jid or (r.stdout + r.stderr).strip()[:200]}", flush=True)
        return jid

    def reflex_stop(rung, kind, msg, orders, rows, idxs):
        """X1/X2/X3: qdel NOW, then diagnose (X4), digest, email, exit 2."""
        qdel_trainer(rung)
        diag_jid = x4_diagnose(kind)
        note = (f"REFLEX {rung}: trainer {args.job_id} qdel'd. X4 bundle "
                f"{('job ' + diag_jid) if diag_jid else 'NOT submitted (script/qsub missing)'}"
                f" -> reports/{run_name}/diag_{kind}/.\n{msg}")
        digest(kind, orders, rows, final=True)
        email(kind, note, orders, rows, idxs)
        raise SystemExit(2)

    def x5_maybe_resubmit(orders, rows):
        """I24 X5: whitelist-only, identical unit, ONCE. Returns truthy if the
        exit was fully handled (email + digest already sent)."""
        if not args.log or not Path(args.log).exists():
            return None
        try:
            tail = '\n'.join(Path(args.log).read_text(errors='ignore')
                             .splitlines()[-200:]).lower()
        except OSError:
            return None
        pat = next((p for p in X5_WHITELIST if p in tail), None)
        if not pat:
            return None
        marker = Path(run_dir) / X5_MARKER
        if marker.exists():
            email('FAIL', f"transient signature '{pat}' in the log tail but X5 already "
                          "resubmitted once (marker set); WAITING for a session (I24: "
                          "X5 fires ONCE).", orders, rows, [])
            digest('FAIL', orders, rows, final=True)
            return 'marker'
        if not args.resubmit_cmd or not Path(args.resubmit_cmd).exists():
            email('FAIL', f"transient signature '{pat}' matched (X5-eligible) but no "
                          "--resubmit-cmd file was provided; WAITING for a session "
                          "to resubmit.", orders, rows, [])
            digest('FAIL', orders, rows, final=True)
            return 'no-cmd'
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(f"{datetime.now().isoformat()} pattern={pat} "
                          f"old_job={args.job_id}\n")
        r = subprocess.run(['bash', str(args.resubmit_cmd)],
                           capture_output=True, text=True)
        out = (r.stdout + r.stderr).strip()
        email('RESUBMITTED',
              f"I24 X5: transient signature '{pat}' in the trainer log; resubmitted "
              f"the IDENTICAL unit ONCE.\nold trainer: {args.job_id}\n"
              f"resubmit output (job ids):\n{out[-800:]}", orders, rows, [])
        digest('RESUBMITTED', orders, rows, final=True)
        return 'resubmitted'

    if args.finalize:
        # Safety net: the trainer has exited (we were held on it). If the live
        # watcher already sent a final verdict, stay silent; else send it now.
        outbox = Path(run_dir) / 'monitor_outbox'
        finals = list(outbox.glob('*_DONE*.txt')) + list(outbox.glob('*_FAIL*.txt')) \
            + list(outbox.glob('*_EXPLODE*.txt')) if outbox.exists() else []
        if finals:
            print(f"[monitor] finalize: live watcher already delivered "
                  f"({finals[-1].name}); exiting silently.", flush=True)
            return
        orders, rows = read_log(log) if log.exists() else ([], [])
        if rows:
            hits = [chk(orders, rows, card) for chk in CHECKS]
            hits = [h for h in hits if h]
            if hits:
                kind, msg, idxs = hits[0]
                email(kind, f"(postmortem -- live watcher missed this) {msg}", orders, rows, idxs)
                digest(kind, orders, rows, final=True)
            else:
                email('DONE', f"postmortem: {len(rows)} epochs, no trigger; live watcher "
                              "sent no final verdict (investigate why -- I18b).", orders, rows, [])
                digest('DONE', orders, rows, final=True)
        else:
            email('FAIL', 'postmortem: trainer exited with an empty/absent log.csv '
                          '(died before the first val epoch).', [], [], [])
            digest('FAIL', [], [], final=True)
        return

    print(f"[monitor] watching {log}  branch={args.branch}  job={args.job_id}  "
          f"interval={args.interval:g}s cadence={args.cadence} "
          f"card={args.baseline_card or 'NONE (ORDER-INVERSION disabled)'}", flush=True)
    print(f"[monitor] reflex={'ON (I24 X1-X6)' if reflex else 'OFF (--no-reflex)'}  "
          f"digest={Path(args.repo_dir) / 'reports' / run_name}  "
          f"resubmit-cmd={args.resubmit_cmd or 'NONE (X5 email-only)'}", flush=True)
    if card is None:
        print("[monitor] NOTE: I18d expects a baseline card on every training "
              "template; running without one is a detection gap.", flush=True)

    n_rows_seen = 0
    last_row_t = time.time()
    silent_since_row = -1

    while True:
        orders, rows = [], []
        if log.exists():
            try:
                orders, rows = read_log(log)
            except Exception as e:
                print(f"[monitor] log parse error (transient?): {e}", flush=True)
        if args.log and Path(args.log).exists():
            try:
                text = Path(args.log).read_text(errors='ignore')
                if 'Traceback (most recent call last)' in text and 'FAIL' not in fired:
                    fired.add('FAIL')
                    tail = '\n'.join(text.splitlines()[-15:])
                    email('FAIL', f"python traceback in trainer log:\n{tail}", orders, rows, [])
                    digest('FAIL', orders, rows, final=True)
                    raise SystemExit(3)
            except OSError:
                pass

        if rows:
            cur_ep = int(rows[-1]['epoch'])
            if len(rows) > n_rows_seen:
                n_rows_seen = len(rows)
                last_row_t = time.time()
                digest('OK', orders, rows)           # I23b: every eval epoch
            # I18b cadence: first val epoch, then every --cadence epochs.
            if last_mailed_ep is None or cur_ep >= last_mailed_ep + args.cadence:
                tag = 'FIRST-VAL' if last_mailed_ep is None else 'OK'
                email(tag, f"cadence report at epoch {cur_ep} "
                           f"(best so far: {min(r.get('val_relL2', float('inf')) for r in rows):.4g}).",
                      orders, rows, [])
                last_mailed_ep = cur_ep
            for chk in CHECKS:
                if chk.__name__ in fired:
                    continue
                hit = chk(orders, rows, card)
                if hit:
                    kind, msg, idxs = hit
                    fired.add(chk.__name__)
                    if reflex and kind in REFLEX_RUNG:
                        reflex_stop(REFLEX_RUNG[kind], kind, msg, orders, rows, idxs)
                    email(kind, msg, orders, rows, idxs)
                    if kind in FATAL or args.exit_on_trigger:
                        digest(kind, orders, rows, final=True)
                        raise SystemExit(2)
            # I24 X2: card violation persisting X2_PERSIST consecutive eval rows.
            if (reflex and 'X2' not in fired
                    and inversion_streak(orders, rows, card) >= X2_PERSIST):
                fired.add('X2')
                reflex_stop('X2', 'ORDER-INVERSION',
                            f"baseline-card violation persisted {X2_PERSIST} "
                            f"consecutive eval rows through epoch {cur_ep} (I24 X2)",
                            orders, rows, list(range(max(0, len(rows) - X2_PERSIST),
                                                     len(rows))))
            # I24 X6: heartbeat -- job alive but the digest stopped advancing.
            if (reflex and args.job_id and len(rows) >= 3
                    and silent_since_row != n_rows_seen):
                med = median_epoch_time(rows)
                quiet = time.time() - last_row_t
                if med and quiet > X6_FACTOR * med and job_alive(args.job_id):
                    silent_since_row = n_rows_seen   # once per silence; re-arms on a new row
                    email('SILENT', f"no new eval row for {quiet:.0f}s > "
                                    f"{X6_FACTOR:g}x median epoch time {med:.0f}s while job "
                                    f"{args.job_id} is still in qstat (I24 X6).",
                          orders, rows, [])
                    digest('SILENT', orders, rows)

        done = args.job_id is not None and not job_alive(args.job_id)
        expired = (time.time() - t0) > args.max_hours * 3600
        if args.once or done or expired:
            if done and not args.once:
                handled = x5_maybe_resubmit(orders, rows) if reflex else None
                if handled:
                    break
                if rows:
                    email('DONE', f"trainer left the queue after epoch "
                                  f"{int(rows[-1]['epoch'])}.", orders, rows, [])
                    digest('DONE', orders, rows, final=True)
                else:
                    email('FAIL', 'trainer left the queue before its first val epoch '
                                  '(no log.csv rows).', [], [], [])
                    digest('FAIL', [], [], final=True)
                    raise SystemExit(3)
            break
        time.sleep(args.interval)

    print(f"[monitor] exiting; fired: {sorted(fired) if fired else 'none'}", flush=True)


if __name__ == '__main__':
    main()
