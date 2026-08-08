#!/usr/bin/env python3
"""run_watch_fleet.py -- one cron pass over every live/pending run in the
campaign, invoking ml_closure/run_watch.py --once per run.

WHY CRON AND NOT A RESIDENT JOB
--------------------------------
The ORCD control socket (~/.ssh/cm-orcd) is a UNIX domain socket owned by a
master ssh process on the mseas HEAD node. A unix socket cannot be used from
another host even when $HOME is shared, so a watcher living in an all.q job
physically cannot reach ORCD. Cron on the head node is the campaign's
established, non-agent way to run head-node work (send_pending, push_digests,
nr_ood_autofire, sgs_ladder_autofire all do exactly this), so the whole fleet
uses one mechanism instead of two. run_watch.py persists its state in
reports/<run>/.watch_state.json, so a chain of --once passes behaves like one
resident loop, and a run that has reached a terminal verdict costs microseconds
forever after.

TWO ENTRY SOURCES
-----------------
  1. STATIC   watch_registry.json next to this file -- runs whose name and
              output directory are known in advance (DNS builds, preflight
              runs, the ORCD arm). An entry may be registered BEFORE its job
              is submitted: run_watch.py reports PENDING and stays silent.
  2. DYNAMIC  the coarse OOD arms, which cannot be pre-registered: their
              output directory embeds the horizon P that only the gate knows,
              and nr_ood_launch.py gives both arms the same queue name
              (oodLES / oodSMAG) for both members. They are discovered from
              the <member>/NR_OOD_LAUNCH.json that the launcher itself writes,
              which carries the exact job_id and out dir per arm.

Usage:  python run_watch_fleet.py [--dry-run] [--only NAME]
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
QG_ROOT = Path('/gdata/projects/ml_scope/Closure_modeling/QG-closure')
ENS = (QG_ROOT / 'qg-simple-package-stable/src/qg/outputs/'
       'SGS_closure_ensemble_noreflection')
REGISTRY = HERE / 'watch_registry.json'
OOD_MEMBERS = ('FPCape-const_short', 'FPSub-sail_6000')
PY = str(QG_ROOT / 'qg-env/bin/python')

FLAG = {          # entry key -> run_watch.py flag
    'run_dir': '--run-dir', 'job_id': '--job-id', 'job_name': '--job-name',
    'scheduler': '--scheduler', 'remote_shell': '--remote-shell',
    'grid': '--grid', 'nx': '--nx', 'stall_min': '--stall-min',
    't_target': '--t-target', 'target_steps': '--target-steps',
    't_spinup': '--t-spinup', 'save_rate': '--save-rate',
    'done_marker': '--done-marker', 'expect_output': '--expect-output',
    'level_floor': '--level-floor', 'email': '--email',
    'keff_consec': '--keff-consec', 'rate_window': '--rate-window',
    'z_growth': '--z-growth', 'e_flat': '--e-flat',
}


def log(m):
    print(f'[fleet {datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}] {m}',
          flush=True)


def discover_ood():
    """Coarse OOD arms, straight from the launcher's own decision record."""
    out = []
    for m in OOD_MEMBERS:
        p = ENS / m / 'NR_OOD_LAUNCH.json'
        if not p.exists():
            continue
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        for j in rec.get('jobs', []):
            jid, sub = str(j.get('job_id', '')), j.get('out')
            if not jid.isdigit() or not sub:
                continue
            d = ENS / m / sub
            out.append(dict(name=f'{m}__{sub}', run_dir=str(d), job_id=jid,
                            scheduler='sge', grid='coarse', nx=256,
                            stall_min=30,
                            done_marker=str(d / 'status.json'),
                            expect_output=str(d / 'status.json')))
    return out


def entries(args):
    out = []
    if REGISTRY.exists():
        try:
            out += json.loads(REGISTRY.read_text()).get('runs', [])
        except ValueError as e:
            log(f'registry unreadable: {e}')
    out += discover_ood()
    if args.only:
        out = [e for e in out if e.get('name') == args.only]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--only', default=None)
    ap.add_argument('--python', default=PY)
    a = ap.parse_args()

    es = entries(a)
    log(f'{len(es)} registered run(s)')
    for e in es:
        if not e.get('name') or not e.get('run_dir'):
            log(f'skipping malformed entry: {e}')
            continue
        cmd = [a.python, str(HERE / 'run_watch.py'), '--once',
               '--run-name', e['name']]
        for k, f in FLAG.items():
            if e.get(k) is not None:
                cmd += [f, str(e[k])]
        if e.get('no_kill'):
            cmd.append('--no-kill')
        if a.dry_run:
            log('DRY-RUN ' + ' '.join(cmd))
            continue
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        tail = (r.stdout or r.stderr).strip().splitlines()
        log(f'{e["name"]}: rc={r.returncode} ' + (tail[-1][:200] if tail else ''))
        if r.returncode != 0:
            log(f'{e["name"]} STDERR: {(r.stderr or "").strip()[:400]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
