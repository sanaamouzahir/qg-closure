"""make_hl_mseas_zip.py -- PACKAGING of the hermLOCKED 1-D mseas jobs (laptop only; reads git, the inventory and the local stored
JSON; runs nothing; NOT shipped). Same convention as ml/hermes_1d_rerun/make_hermes_1d_rerun_zip.py (job 1904765):

  python make_hl_mseas_zip.py campaign        OUT_DIR  --commit C --wc-root WC --inventory INV --stored-json JD
  python make_hl_mseas_zip.py piece_tol_check OUT_DIR  ...

ONE zip holding ONE folder F (hermlocked_1d_campaign | hermlocked_1d_piece_tol_check), for
`cd D/HighOrderIntegration/ml && unzip -n <zip> && rm <zip>`:
  F/submit_<F>.sh                                   the ONE SGE job (qsub F/submit_<F>.sh)
  F/pinned/<commit8>_wt20261030/COMMIT              the code commit (branch hermlocked-1d-20261118)
  F/pinned/<commit8>_wt20261030/PATCHED.txt         rhem2.py / rhem3.py taken from the laptop working tree (the files every stored
                                                    g7 run declares: sha256 45a5994e... / 8ff1e020...), with both sha256
  F/pinned/<commit8>_wt20261030/HighOrderIntegration/...   every other package file from its git blob at the commit
  F/expected/refs.csv, prices.csv                   the stored references / price tables (mseas paths, stored hashes): stage 0 checks
  F/expected/identity.json                          campaign: the stored run the identity gate must reproduce bit for bit
  F/expected/piece_tol_cases.csv                    piece_tol_check: the 12 stored fallback runs and why each was chosen
  F/<F>_manifest.sha256                             sha256 of every other file (the submit script checks it)"""
import os, sys, csv, json, hashlib, subprocess, zipfile, argparse

PKG_IN_REPO = 'HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration'
PATCHED = ('integrators/sanaa/rhem2.py', 'integrators/sanaa/rhem3.py')
WC_SHA = {'integrators/sanaa/rhem2.py': '45a5994e86ebbaada34a840536a28e1538162efeb1071a1d154c65e0b394d11f',
          'integrators/sanaa/rhem3.py': '8ff1e020c185e2a10cddefeb13726b25f1bb675833bf6893c84cfec885bc81b3'}
IDENTITY = ('F11_cubic_flux__M1024', 8)
PIECE_TOL_CASES = (   # (case_id, Nt, why): families, q bands (stored q_k), grids; job 1904765 only (references and price tables verified)
    ('F11_cubic_flux__M1024', 8, 'cubic flux transport; completed; 1 fallback; q 0.75-1; M 1024 (also the identity run)'),
    ('F11_cubic_flux__M256', 6, 'cubic flux transport; 2 fallbacks; q 0.6-0.75; M 256'),
    ('F3_sindecay_n0__M2048', 32, 'viscous Burgers; completed; 1 fallback; q 0.75-1; M 2048'),
    ('F3_sindecay_n0__M512', 16, 'viscous Burgers; 13 fallbacks (rejected regime); q 0.75-1; M 512'),
    ('F4_two_front_diffusive__M1024', 32, 'bistable Burgers; 29 fallbacks (the most); q 0.75-1; M 1024'),
    ('F5_S10_k0p02_n0p7__M512', 8, 'low-Mach gas heating; completed; 1 fallback; q < 0.4; M 512'),
    ('F5_S10_k0p02_n1__M2048', 8, 'low-Mach gas heating; 3 fallbacks; q 0.4-0.6; M 2048'),
    ('F6_n3__M1024', 32, 'advection-diffusion with varying velocity; completed; 3 fallbacks; q 0.4-0.6; M 1024'),
    ('F6_n0p7__M256', 8, 'advection-diffusion with varying velocity; 3 fallbacks; q 0.75-1; M 256'),
    ('F7_fisher_kpp__M256', 6, 'Fisher-KPP front; completed; 1 fallback; error 1.8e-4 (the largest stored fallback-run error); M 256'),
    ('F8_buckley_leverett_sharp__M1024', 24, 'Buckley-Leverett low diffusion; completed; 10 fallbacks; q 0.75-1; M 1024'),
    ('F9_zeldovich__M1024', 6, 'Zeldovich combustion front; 3 fallbacks; q 0.75-1; M 1024'),
)
CAMP = {'campaign': 'HERM_LOCKED_1d/hermLOCKED_four_series', 'piece_tol_check': 'HERM_LOCKED_1d/piece_tol_check',
        'hermes': 'HERM_LOCKED_1d/hermes_on_lock'}
FOLDERS = {'campaign': 'hermlocked_1d_campaign_v2', 'piece_tol_check': 'hermlocked_1d_piece_tol_check', 'hermes': 'hermes_on_lock_1d'}

SUBMIT = r'''#!/bin/bash
#$ -S /bin/bash
#$ -N {jobname}
#$ -q ib.q@ibfdr-compute-0-0.local,ib.q@ibfdr-compute-0-1.local,ib.q@ibfdr-compute-0-2.local,ib.q@ibfdr-compute-0-4.local
#$ -pe smp 16
#$ -cwd
#$ -V
#$ -j y
# submit_{folder}.sh -- ONE mseas SGE CPU job: {what}
# Code: pinned/{pin}/ (commit {commit} of branch hermlocked-1d-20261118 + the working-tree rhem2.py / rhem3.py of every stored g7 run);
# the job runs ml/hermlocked_1d/hl_job.py of that package (stages 0-3; its docstring is the contract).
# UNPACK (ONE new folder; -n never overwrites):
#   cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml && unzip -n {zipname} && rm {zipname}
# DRY RUN (login node: manifest, package, plan, stored references / price tables present; runs and writes nothing), then SUBMIT, from ml/:
#   bash {folder}/submit_{folder}.sh --dry-run
#   qsub {folder}/submit_{folder}.sh
# RESUME (deadline exit 3, a kill, a node loss): the same qsub line; finished tasks (DONE markers) are skipped.
# A STOP (exit 1 or 2) leaves STOP.txt in the work folder: read it; the job refuses to start again while it is there.
# Queue ib.q on the four ibfdr-compute hosts (the stored campaign's node type; the job refuses an ibamd host), -pe smp 16 (16 single-threaded
# workers at most; fewer if the stage-1 memory measurement says so), qg-env; never ibamd.q, never h_vmem. CPU only.
ME=submit_{folder}.sh
FOLDER={folder}
MAN={folder}_manifest.sha256
PIN=pinned/{pin}
CAMP={camp}
MODE={mode}
DRY=0; PASS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --deadline-h) PASS+=("$1" "$2"); shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
die() {{ echo "ERROR: $*" >&2; exit 2; }}
if [ "$DRY" != 1 ]; then [ -n "${{JOB_ID:-}}" ] || die "a job script: qsub $FOLDER/$ME (or bash $FOLDER/$ME --dry-run)"; JID="$JOB_ID"; else JID=DRYRUN; fi
HOST="$(hostname 2>/dev/null)"
if [ "$DRY" != 1 ]; then
  case "$HOST" in ibamd*) die "running on $HOST (an ibamd node): refused";; esac
  echo "host $HOST, queue ${{QUEUE:-?}}, slots ${{NSLOTS:-?}}"
fi
F=""
_sd="$(cd "$(dirname "$0")" 2>/dev/null && pwd)"
for _p in "${{SGE_O_WORKDIR:-}}/$FOLDER" "${{PWD:-}}/$FOLDER" "${{SGE_O_WORKDIR:-}}" "${{PWD:-}}" "$_sd"; do
  if [ -n "$_p" ] && [ -f "$_p/$ME" ] && [ -d "$_p/$PIN" ]; then F="$(cd "$_p" && pwd)"; break; fi
done
[ -n "$F" ] || die "folder $FOLDER not found (SGE_O_WORKDIR=${{SGE_O_WORKDIR:-}} PWD=${{PWD:-}})"
D="$(cd "$F/../../.." && pwd)"
{{ [ "$(basename "$(dirname "$F")")" = ml ] && [ -d "$D/HighOrderIntegration" ]; }} || die "$F is not D/HighOrderIntegration/ml/$FOLDER"
VENV="${{VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}}"
CR=$'\r'
for f in "$F/$ME" "$F/$MAN"; do [ -f "$f" ] || die "missing $f"; grep -qU "$CR" "$f" && die "CRLF line endings in $f"; done
mbad="$(cd "$F" && LC_ALL=C sha256sum -c "$MAN" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$mbad" ] || die "files do not match $MAN (stale or mixed deploy):
$mbad"
LISTED="$(awk '{{p=$2; sub(/^\*/,"",p); print p}}' "$F/$MAN")"
extra="$(cd "$F" && LC_ALL=C comm -23 <(find . -type f \( -name '*.py' -o -name '*.sh' \) -not -path '*/__pycache__/*' | sed 's#^\./##' | LC_ALL=C sort) <(printf '%s\n' "$LISTED" | LC_ALL=C sort) | head -20)"
[ -z "$extra" ] || die "files in $F not in $MAN (stale extra modules): $extra"
[ "$DRY" = 1 ] || cmp -s "$0" "$F/$ME" || die "the spooled job script differs from $F/$ME"
MSHA="$(sha256sum "$F/$MAN" | cut -c1-64)"
COMMIT="$(cat "$F/$PIN/COMMIT")"
R="$D/data/comparators/testing"
[ -d "$R" ] || die "missing $R"
[ "$DRY" = 1 ] || mkdir -p "$R/log/$CAMP" || die "mkdir $R/log/$CAMP"
IDF="$R/log/$CAMP/run_identity_${{MSHA:0:16}}.txt"
if [ -f "$IDF" ]; then read -r RD RT < "$IDF"; echo "resume: run date $RD time $RT ($IDF)"
else RD="$(date -u +%Y-%m-%d)"; RT="$(date -u +%H%M)"; [ "$DRY" = 1 ] || echo "$RD $RT" > "$IDF"; fi
RUN="run_${{RD}}_${{RT}}_{runtag}"
W="$R/csv/$CAMP/raw_runs_and_work/$RUN"; O="$R/csv/$CAMP/$RUN"; L="$R/log/$CAMP/job_$JID"
PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
if [ "$DRY" != 1 ]; then
  [ -f "$VENV/bin/activate" ] || die "no venv $VENV"; source "$VENV/bin/activate"; PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
fi
export PYTHONPATH="$F/$PIN" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_RESULTS="$R/log/$CAMP/package_results_unused"
unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA HOI_NET_MAP HOI_ROOT HOI_PRICE_FAMILY_KEY HOI_PRICE_DIR HOI_TIMING_REPEATS HOI_TIMING_WARMUP
NS="${{NSLOTS:-16}}"
ARGS=(--mode "$MODE" --work "$W" --out "$O" --log "$L" --job-id "$JID" --workers "$NS" --expected "$F/expected"
      --stamp-branch hermlocked-1d-20261118 --stamp-commit "$COMMIT" "${{PASS[@]}}")
echo "=================================================================="
echo "{folder} job $JID   manifest $MSHA   commit $COMMIT"
echo "  run   $RUN"; echo "  work  $W"; echo "  out   $O"; echo "  log   $L"
cd "$F/$PIN/HighOrderIntegration/ml/hermlocked_1d" || die "cd package"
if [ "$DRY" = 1 ]; then "$PY" -s hl_job.py preflight "${{ARGS[@]}}" --dry-run; RC=$?; [ "$RC" = 0 ] && echo "DRY RUN: READY. From $(dirname "$F"):  qsub $FOLDER/$ME"; exit $RC; fi
mkdir -p "$L" || die "mkdir $L"
"$PY" -s hl_job.py all "${{ARGS[@]}}" 2>&1 | tee -a "$L/hl_job.log"; RC=${{PIPESTATUS[0]}}
echo "hl_job exit $RC" | tee -a "$L/hl_job.log"
exit $RC
'''


HERMES_ENV = '''RECOST="$(dirname "$F")/lform_speed_recost"
[ -d "$RECOST/pinned/package/HighOrderIntegration" ] || die "missing the recost package of job 1906652: $RECOST (its deployed folder)"
export HOI_MODELS="$D/models"      # the production nets; the job checks n2_v3_loop1 against job 1904010's pin before anything runs
'''


def git(repo, *a, binary=False):
    r = subprocess.run(['git', '-C', repo, '-c', 'core.autocrlf=false'] + list(a), capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode()


def build(mode, commit, repo, wc_root, inv, stored_json, before42=None, folder=None, expected_dir=None):
    folder = folder or FOLDERS[mode]     # a new name per rebuild: unzip -n never overwrites an unpacked older build
    full = git(repo, 'rev-parse', commit).strip(); pin = f'pinned/{full[:8]}_wt20261030'
    files = {}; notes = []
    for line in git(repo, 'ls-tree', '-r', full, '--', PKG_IN_REPO).splitlines():
        meta, path = line.split('\t'); blob = meta.split()[2]; rel = path[len(PKG_IN_REPO) + 1:]
        if '__pycache__' in rel or rel.endswith('.pyc'): continue
        data = git(repo, 'cat-file', 'blob', blob, binary=True)
        if rel in PATCHED:
            new = open(os.path.join(wc_root, *rel.split('/')), 'rb').read()
            if b'\r' in new: raise SystemExit(f'CRLF in the working-tree {rel}')
            if hashlib.sha256(new).hexdigest() != WC_SHA[rel]: raise SystemExit(f'{rel}: working-tree sha256 is not the stored runs\' one')
            notes.append(f'HighOrderIntegration/{rel}  blob_{full[:8]}_sha256 {hashlib.sha256(data).hexdigest()}  shipped_sha256 {hashlib.sha256(new).hexdigest()}')
            data = new
        files[f'{pin}/HighOrderIntegration/{rel}'] = data
    if len(notes) != len(PATCHED): raise SystemExit('patched files not found')
    files[f'{pin}/PATCHED.txt'] = ('# rhem2.py / rhem3.py = the laptop working tree of 30 Oct (g7 NaN guard + record-only hooks), the files every stored g7 '
                                   'run declares; every other file = its git blob at COMMIT\n' + '\n'.join(notes) + '\n').encode()
    files[f'{pin}/COMMIT'] = (full + '\n').encode()
    # expected inputs
    refs = list(csv.DictReader(open(os.path.join(inv, 'item2_refs_all60.csv'))))
    files['expected/refs.csv'] = _csv(['case_id', 'job_id', 'ref_id_hash', 'ref_floor', 'ref_path'], refs)
    pr = list(csv.DictReader(open(os.path.join(inv, 'item4_price_tables_per_family_M_all60.csv'))))
    rows = []
    for r in pr:
        for p, s in zip(r['price_table'].split(';'), r['price_table_sha256'].split(';')):
            rows.append(dict(family=r['family'], M=r['M'], price_table=p.strip(), price_table_sha256=s.strip())); break
    files['expected/prices.csv'] = _csv(['family', 'M', 'price_table', 'price_table_sha256'], rows)
    if mode == 'hermes':       # the expected inputs made by build_hermes_expected.py (refs, recost tables, net prices, identity, HERM v3)
        if not expected_dir: raise SystemExit('hermes: --expected-dir (build_hermes_expected.py output) is required')
        for k in list(files):
            if k.startswith('expected/'): del files[k]
        for fn in sorted(os.listdir(expected_dir)):
            files[f'expected/{fn}'] = open(os.path.join(expected_dir, fn), 'rb').read().replace(bytes([13, 10]), bytes([10]))
    elif mode == 'campaign':
        files['expected/identity.json'] = json.dumps(identity_expected(stored_json), indent=1, sort_keys=True).encode()
        if not before42: raise SystemExit('campaign: --before-42 (build_before42.py output) is required')
        files['expected/before_42.csv'] = open(before42, 'rb').read().replace(bytes([13, 10]), bytes([10]))
    else:
        files['expected/piece_tol_cases.csv'] = _csv(['case_id', 'Nt', 'why'], [dict(case_id=c, Nt=n, why=w) for c, n, w in PIECE_TOL_CASES])
    zipname = f'HOI_{folder}_20261118.zip'
    what = ('the hermLOCKED 1-D campaign, four series (late-evening ruling: all lock flags on; piece tolerance 1e-7 / 3e-10 x B 19 / 13; '
            'spec v2 Section 6.1: 60 settings, every stored rung + fill-in rungs, Banded), after the gates of Section 5 (toy smoke, '
            'price-key dry run per (family, M), identity run once); then exact P* per series and the 42-run before / after table' if mode == 'campaign' else
            'the piece_tol check (12 stored fallback runs x {today, lock} x {piece_tol off, on}), after the toy smoke and the price-key dry runs')
    if mode == 'hermes':
        what = ('HERMES on the lock, 1-D (ruling 8 + item 9): prices first (2 missing recost tables + the 1-D net timed on job 1906652\'s '
                'recost package), gates (toys, price keys, identity (ii) against job 1904010), then HERMES on 26 high-q cells x every rung '
                'x 4 series and the HERM lock on the 8 new cells x every rung x 4 series; HERMES vs HERM tables at the end')
    sub = SUBMIT.format(jobname={'campaign': 'hl1d_campaign', 'piece_tol_check': 'hl1d_piecetol', 'hermes': 'hl1d_hermes'}[mode], folder=folder, what=what, pin=pin.split('/')[1],
                        commit=full[:8], zipname=zipname, camp=CAMP[mode], mode=mode,
                        runtag={'campaign': 'hermLOCKED_4series', 'piece_tol_check': 'piece_tol_check', 'hermes': 'hermes_on_lock'}[mode])
    if mode == 'hermes':
        sub = (sub.replace('ARGS=(--mode "$MODE" --work', 'ARGS=(--recost-pkg "$RECOST" --work')
                  .replace('-s hl_job.py', '-s hl_job_hermes.py').replace('hl_job.log', 'hl_job_hermes.log')
                  .replace('export HOI_BACKEND=banded', HERMES_ENV + 'export HOI_BACKEND=banded')
                  .replace("unset HOI_START HOI_FLOOR", "unset HOI_LFORM HOI_START HOI_FLOOR")
                  .replace('# the job runs ml/hermlocked_1d/hl_job.py', '# the job runs ml/hermlocked_1d/hl_job_hermes.py'))
    files[f'submit_{folder}.sh'] = sub.encode()
    bad = [k for k, v in files.items() if k.endswith(('.py', '.sh', '.txt', '.json', '.md', '.csv')) and b'\r' in v]
    if bad: raise SystemExit(f'CRLF in {bad[:10]}')
    files[f'{folder}_manifest.sha256'] = ''.join(f'{hashlib.sha256(files[k]).hexdigest()}  {k}\n' for k in sorted(files)).encode()
    return folder, zipname, files, full


def identity_expected(jd):
    cid, nt = IDENTITY
    pre = chr(92) * 2 + '?' + chr(92)
    for fn in os.listdir(pre + os.path.abspath(jd)):
        d = json.load(open(pre + os.path.abspath(os.path.join(jd, fn))))
        if d['case']['case_id'] != cid: continue
        r = next(x for x in d['rows'] if x['scheme'] == 'HERMES' and x['Nt'] == nt)
        return dict(case_id=cid, Nt=nt, source_file=fn, counters=r['counters'], ledger_counts=r['ledger_counts'],
                    bookkeeping_counts_by_kind=r['bookkeeping_counts_by_kind'], err_T_rel_l2=r['err_T_rel_l2'], err_T_rel_linf=r['err_T_rel_linf'],
                    run_metrics={k: v for k, v in r['run_metrics'].items() if k.startswith('m_')}, node=r['node'], status=r['status'],
                    raw_run_file_on_mseas=r['raw_run_file'])
    raise SystemExit(f'identity run {IDENTITY} not found in {jd}')


def _csv(cols, rows):
    import io
    b = io.StringIO(); w = csv.DictWriter(b, cols, extrasaction='ignore', lineterminator='\n'); w.writeheader(); w.writerows(rows)
    return b.getvalue().encode()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('campaign', 'piece_tol_check', 'hermes')); ap.add_argument('out')
    ap.add_argument('--expected-dir', default=None, help='hermes: the folder made by build_hermes_expected.py')
    ap.add_argument('--commit', required=True); ap.add_argument('--repo', default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--wc-root', required=True, help='the laptop working-tree package dir holding the stored runs\' rhem2.py / rhem3.py')
    ap.add_argument('--inventory', required=True, help='herm_locked_inventory_20261118/evidence/1d')
    ap.add_argument('--stored-json', required=True, help='local job-1904765 case JSON folder')
    ap.add_argument('--before-42', default=None, help='campaign: before_42.csv made by build_before42.py')
    ap.add_argument('--folder', default=None, help='the zip folder name (default FOLDERS[mode]); new for every rebuild')
    a = ap.parse_args(argv)
    repo = git(a.repo, 'rev-parse', '--show-toplevel').strip()
    folder, zipname, files, full = build(a.mode, a.commit, repo, a.wc_root, a.inventory, a.stored_json, a.before_42, a.folder, a.expected_dir)
    os.makedirs(a.out, exist_ok=True); zp = os.path.join(a.out, zipname)
    if os.path.exists(zp): raise SystemExit(f'{zp} exists: move it aside')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for k in sorted(files):
            zi = zipfile.ZipInfo(f'{folder}/{k}', date_time=(2026, 11, 18, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if k.endswith('.sh') else 0o644) << 16
            z.writestr(zi, files[k])
    zsha = hashlib.sha256(open(zp, 'rb').read()).hexdigest()
    open(zp + '.sha256', 'w', newline='\n').write(f'{zsha}  {zipname}\n')
    msha = hashlib.sha256(files[f'{folder}_manifest.sha256']).hexdigest()
    info = dict(zip=zipname, zip_sha256=zsha, manifest_sha256=msha, commit=full, files=len(files), folder=folder,
                file_sha256={k: hashlib.sha256(v).hexdigest() for k, v in files.items() if not k.startswith('pinned/') or k.endswith(('COMMIT', 'PATCHED.txt'))
                             or '/ml/hermlocked_1d/' in k or k.endswith(('integrators/sanaa/hermlocked.py', 'integrators/sanaa/rhem2.py', 'integrators/sanaa/rhem3.py'))})
    json.dump(info, open(os.path.join(a.out, f'{folder}_build.json'), 'w'), indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in info.items() if k != 'file_sha256'}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
