"""scripts/migrate_results_r7.py — move existing outputs from the pre-R7 layout into results/<stage>/<ext>/<sub...>
(Sanaa 19 Oct). DRY RUN by default: prints every planned move and changes nothing. --apply performs the moves.

  python scripts/migrate_results_r7.py [--results DIR] [--models DIR] [--apply]

Defaults: --results = $HOI_RESULTS or $HOI_ROOT/results (paths.RESULTS), --models = $HOI_MODELS (paths.MODELS).
Mapping (old -> new; new paths come from paths.results_dir, never built here):
  results/rows/<group>/<f>.csv                -> testing/csv/rows/<group>/<f>.csv
  results/limits/<group>/<f>.json             -> testing/json/limits/<group>/<f>.json
  results/tables/<f>.md                       -> testing/md/tables/<f>.md
  results/ref_cache/<f>.pkl                   -> testing/pkl/ref_cache/<f>.pkl
  results/figures/training/<name>/<stem>.<e>  -> training/<e>/<name>/<stem>.<e>   (ml/validation/plots.py, first layout)
  results/figures/<group>/<stem>.<e>          -> testing/<e>/<group>/<stem>.<e>   (benchmark/figures.py)
  $HOI_MODELS/D5_*.json, D5_fixed_epoch_*.csv -> training/<e>/D5/                 (NOT D5_ACCEPTED.json: the marker stays)
  $HOI_MODELS/<name>/history.json             -> training/json/<name>/history.json
A destination that already exists is never overwritten: identical content -> the old copy is removed (--apply), different
content -> CONFLICT, both kept. Files under results/ that match no rule (and are not already in the R7 layout) are listed
as UNMAPPED and left in place. Empty old folders are removed after --apply. Exit 1 if any conflict."""
import os, sys, shutil, filecmp
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from HighOrderIntegration import paths

if not hasattr(paths, 'STAGES'): raise SystemExit('paths.results_dir(stage, ext, *sub) (R7) is not in this checkout; apply the R7 patch first')

def _ext(f): return os.path.splitext(f)[1].lstrip('.').lower()

def plan(results, models):
    """[(old, new)] and [unmapped] for the trees under results and models"""
    R = lambda stage, f, *sub: os.path.join(paths.results_dir(stage, _ext(f), *sub, root=results), f)
    moves, unmapped = [], []
    if os.path.isdir(results):
        for top in sorted(os.listdir(results)):
            base = os.path.join(results, top)
            if top in paths.STAGES or not os.path.isdir(base):
                if not os.path.isdir(base): unmapped.append(base)
                continue
            for root, _, files in os.walk(base):
                rel = os.path.relpath(root, base).replace('\\', '/'); parts = [] if rel == '.' else rel.split('/')
                for f in sorted(files):
                    old = os.path.join(root, f); e = _ext(f)
                    if not e: unmapped.append(old); continue
                    if top == 'rows' and len(parts) == 1: new = R('testing', f, 'rows', parts[0])
                    elif top == 'limits' and len(parts) == 1: new = R('testing', f, 'limits', parts[0])
                    elif top == 'tables' and not parts: new = R('testing', f, 'tables')
                    elif top == 'ref_cache' and not parts: new = R('testing', f, 'ref_cache')
                    elif top == 'figures' and len(parts) == 2 and parts[0] == 'training': new = R('training', f, parts[1])
                    elif top == 'figures' and len(parts) == 1: new = R('testing', f, parts[0])
                    else: unmapped.append(old); continue
                    moves.append((old, new))
    if models and os.path.isdir(models):
        for f in sorted(os.listdir(models)):
            p = os.path.join(models, f)
            if os.path.isfile(p) and f.startswith('D5_') and f != 'D5_ACCEPTED.json' and _ext(f) in ('json', 'csv'):
                moves.append((p, R('training', f, 'D5')))
            elif os.path.isdir(p) and os.path.isfile(os.path.join(p, 'history.json')):
                moves.append((os.path.join(p, 'history.json'), R('training', 'history.json', f)))
    return moves, unmapped

def migrate(results=None, models=None, apply=False, log=print):
    results = os.path.abspath(results or paths.RESULTS); models = os.path.abspath(models) if models else paths.MODELS
    moves, unmapped = plan(results, models); done = conflicts = dup = 0
    log(f"{'APPLY' if apply else 'DRY RUN'}: {len(moves)} file(s) to move  (results {results}, models {models})")
    for old, new in moves:
        if os.path.exists(new):
            if filecmp.cmp(old, new, shallow=False):
                dup += 1; log(f'  same    {old}  (already at {new}; old copy ' + ('removed)' if apply else 'would be removed)'))
                if apply: os.remove(old)
            else: conflicts += 1; log(f'  CONFLICT {old}  ->  {new} exists with different content; both kept')
            continue
        log(f'  move    {old}  ->  {new}')
        if apply: os.makedirs(os.path.dirname(new), exist_ok=True); shutil.move(old, new); done += 1
    for u in unmapped: log(f'  UNMAPPED {u}  (left in place)')
    if apply and os.path.isdir(results):
        for top in os.listdir(results):
            if top in paths.STAGES: continue
            for root, dirs, files in os.walk(os.path.join(results, top), topdown=False):
                if not os.listdir(root): os.rmdir(root)
    log(f"moved {done}, identical duplicates {dup}, conflicts {conflicts}, unmapped {len(unmapped)}" + ('' if apply else '  (dry run: nothing changed; rerun with --apply)'))
    return dict(moves=moves, unmapped=unmapped, moved=done, duplicates=dup, conflicts=conflicts)

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k: a[a.index(k) + 1] if k in a else None
    if '-h' in a or '--help' in a: raise SystemExit(__doc__)
    r = migrate(opt('--results'), opt('--models'), apply='--apply' in a)
    sys.exit(1 if r['conflicts'] else 0)
