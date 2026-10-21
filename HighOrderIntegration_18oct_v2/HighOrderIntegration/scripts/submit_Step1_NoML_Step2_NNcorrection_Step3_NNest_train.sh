#!/bin/bash
#$ -S /bin/bash
# scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_train.sh -- v3 generation: GPU training + validation (21 Oct).
# ONE qsub, ONE qstat line: no array (-t), no second job, no -hold_jid. The job holds one GPU (-l gpu=1) and K slots of the
# GPU node (-pe smp K) on ibgpu.q and runs, one after the other:
#   round base (default) : train N3 n3_v3 (step-3 estimator MLP), then train N2 n2_v3 (step-2 correction ConvNet, dil2t)
#   round loop (--loop)  : train N2 <name> on train+train_loop / val+val_loop (records made with the net in the loop)
#   validation           : the val loss, best epoch, loss history and the N2 band table (explained variance of the target by
#                          contraction-rate band, per M) of every net, read from models/<name>/manifest.json, written to
#                          data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest/{csv,json}/
# The job stops with exit 3 if torch sees no GPU (no silent CPU training) and with exit 4 if the training data is missing.
# Resume: a net whose manifest is finished (manifest + weights.pt, finite best_val) is skipped unless --force; training
# itself restarts from scratch per net.
# Usage (from anywhere; the job works from the bundle root):
#   bash scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_train.sh --dry-run          # print the plan + the ONE qsub line
#   bash scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_train.sh                    # base round: N3 n3_v3, N2 n2_v3
#   ... --nets N3 | --nets N2       base round, one net only (default N3,N2)
#   ... --loop --name n2_v3_loop1   loop round (name REQUIRED, not n2_v3/n3_v3, never an existing unfinished model dir)
#   ... --arch dil2t                N2 architecture (dil2t, dil4, tiny, small)
#   ... --M 512,1024,2048           grid sizes (default 512,1024,2048)
#   ... --force                     retrain finished base nets (the loop round never overwrites: pick a new name)
#   ... --export-only               no training: write the validation csv/json of the finished nets (still one GPU job)
#   ... --slots 4 --pe smp --queue ibgpu.q   (defaults; ibamd.q is refused; -l h_vmem only with --vmem 8G)
#   VENV=<venv> ...                 (default the qg-env, torch 2.4.1+cu118)
# Logs: data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest/log/<RUN>.<job>.log (the job) and
#       .../log/train_<net>.<job>.log (one per trained net).
set -e
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest_train
GEN=Step1_NoML_Step2_NNcorrection_Step3_NNest
PKG=HighOrderIntegration.ml.$GEN
BUNDLE="${HOI_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"

# ---------------------------------------------------------------- python helper (stdlib + numpy only; used on both sides)
# helper count <data_root> <M csv> <split>...   finished runs per split and M (meta.json finished=true); exit 4 if a split or
#                                                a requested M has none
# helper finished <models> <name> <kind>        exit 0 if models/<name> holds a finished net of that kind, 1 if absent, 2 if
#                                                the dir exists but is not a finished net
# helper export <models> <results> <job> <name>...   validation csv/json per net
# helper prov <bundle> <script> <out.json> <key=value>...   DEPLOYED_COMMIT + sha256 of every .py and the script
read -r -d '' HELPER <<'PYEOF' || true
import sys, os, json, glob, hashlib, math, csv
cmd = sys.argv[1]; a = sys.argv[2:]
def fin(x):
    try: return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError): return False
if cmd == 'count':
    root, Ms, splits = a[0], [int(m) for m in a[1].replace(':', ',').split(',') if m], a[2:]; bad = 0
    for sp in splits:
        tot = done = 0; perM = {}; nets = set(); fams = set()
        for mp in sorted(glob.glob(os.path.join(root, sp, '*', '*', 'meta.json'))):
            tot += 1
            try: m = json.load(open(mp))
            except Exception as e: print(f"  unreadable {mp}: {e}"); continue
            if not m.get('finished'): continue
            done += 1; M = m.get('M'); perM[M] = perM.get(M, 0) + 1; fams.add(m.get('family'))
            ln = m.get('loop_net') or (m.get('opts') or {}).get('pass_net')
            if isinstance(ln, dict): ln = ln.get('name')
            if ln: nets.add(str(ln))
        print(f"  data {sp:<12s}: {done} finished of {tot} runs; per M {dict(sorted((str(k), v) for k, v in perM.items()))}; families {sorted(str(f) for f in fams)}" + (f"; loop nets {sorted(nets)}" if nets else ''))
        if done == 0: print(f"  ERROR: no finished run under {os.path.join(root, sp)}"); bad = 1
        for M in Ms:
            if perM.get(M, 0) == 0: print(f"  ERROR: split {sp} has no finished run at M={M}"); bad = 1
    sys.exit(4 if bad else 0)
if cmd == 'finished':
    d = os.path.join(a[0], a[1]); mp = os.path.join(d, 'manifest.json')
    if not os.path.isdir(d): sys.exit(1)
    try: m = json.load(open(mp))
    except Exception: sys.exit(2)
    ok = os.path.isfile(os.path.join(d, 'weights.pt')) and m.get('framework') == 'torch' and m.get('kind') == a[2] and fin(m.get('best_val'))
    sys.exit(0 if ok else 2)
if cmd == 'export':
    models, res, job, names = a[0], a[1], a[2], a[3:]
    for sub in ('csv', 'json'): os.makedirs(os.path.join(res, sub), exist_ok=True)
    rc = 0
    for name in names:
        mp = os.path.join(models, name, 'manifest.json')
        try: m = json.load(open(mp))
        except Exception as e: print(f"  export {name}: no readable manifest ({e})"); rc = 5; continue
        sha = hashlib.sha256(open(mp, 'rb').read()).hexdigest(); dat = m.get('data') or {}
        summ = dict(name=name, kind=m.get('kind'), arch=m.get('arch'), best_val=m.get('best_val'), best_epoch=m.get('best_epoch'), epochs=m.get('epochs'),
                    epochs_run=len(m.get('history') or []), val_rms_log=m.get('val_rms_log'), n_train=dat.get('n_train'), n_val=dat.get('n_val'),
                    train=dat.get('train'), val=dat.get('val'), M=dat.get('M'), loop=dat.get('loop'), macs=m.get('macs_per_point', m.get('macs')),
                    features_version=m.get('features_version'), date=m.get('date'), job=job, manifest_sha256=sha)
        cols = list(summ)
        with open(os.path.join(res, 'csv', f'train_summary_{name}.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(cols); w.writerow(['' if summ[c] is None else (':'.join(map(str, summ[c])) if isinstance(summ[c], list) else summ[c]) for c in cols])
        with open(os.path.join(res, 'csv', f'history_{name}.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['epoch', 'train_loss', 'val_loss']); [w.writerow(list(h)) for h in (m.get('history') or [])]
        bt = m.get('band_table'); rows = []
        if bt:
            for M, row in bt.items():
                for band, v in row.items():
                    ev, cnt = (v[0], v[1]) if isinstance(v, (list, tuple)) and len(v) == 2 else (None, None)
                    screen = '' if band != 'q[0.4,1.0)' else ('n/a' if not fin(ev) else ('pass' if float(ev) >= 0.8 else 'fail'))
                    rows.append([M, band, '' if not fin(ev) else repr(float(ev)), '' if cnt is None else cnt, screen])
            with open(os.path.join(res, 'csv', f'band_table_{name}.csv'), 'w', newline='') as f:
                w = csv.writer(f); w.writerow(['M', 'q_band', 'explained_variance', 'n_records', 'screen_ge_0.8']); w.writerows(rows)
        json.dump(dict(summ, band_table=bt), open(os.path.join(res, 'json', f'train_{name}.json'), 'w'), indent=1, default=str)
        print(f"  export {name}: kind {summ['kind']} best_val {summ['best_val']} at epoch {summ['best_epoch']} ({summ['epochs_run']} of {summ['epochs']} epochs run)"
              + (f", val_rms_log10 {summ['val_rms_log']}" if summ['val_rms_log'] is not None else ''))
        for r in rows:
            if r[0] == 'all' or r[1] == 'q[0.4,1.0)': print(f"    band M={r[0]:<5} {r[1]:<14} EV={r[2] or 'n/a':<22} n={r[3]} {r[4]}")
    sys.exit(rc)
if cmd == 'prov':
    bundle, script, spooled, out, kv = a[0], a[1], a[2], a[3], a[4:]
    cp = os.path.join(bundle, 'DEPLOYED_COMMIT.txt'); commit = open(cp).read().strip() if os.path.isfile(cp) else None
    files = sorted(p for p in glob.glob(os.path.join(bundle, 'HighOrderIntegration', '**', '*.py'), recursive=True) if '__pycache__' not in p)
    sha = {os.path.relpath(p, bundle).replace(os.sep, '/'): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in files}
    sha[os.path.relpath(script, bundle).replace(os.sep, '/')] = s_b = hashlib.sha256(open(script, 'rb').read()).hexdigest()
    s_s = hashlib.sha256(open(spooled, 'rb').read()).hexdigest() if os.path.isfile(spooled) else None
    print(f"provenance: DEPLOYED_COMMIT {commit}"); [print(f"sha256 {v} {k}") for k, v in sha.items()]
    print(f"script   : sha256 {s_b} {script} (bundle copy)"); print(f"script   : sha256 {s_s} {spooled} (the copy SGE runs)")
    if s_b != s_s: print("WARNING: the bundle copy of this script differs from the copy SGE runs (edited after the qsub)")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(dict(x.split('=', 1) for x in kv if '=' in x), deployed_commit=commit, sha256=sha,
                   script_sha256=dict(bundle_copy=s_b, spooled_copy=s_s, spooled_path=spooled),
                   hoi_env={k: v for k, v in sorted(os.environ.items()) if k.startswith('HOI_')}), open(out, 'w'), indent=1)
    print(f"provenance written: {out} ({len(sha)} files)"); sys.exit(0)
if cmd == 'loopcheck':
    # the loop splits were generated with some N2 in the loop (meta.json loop_net = that net's manifest at generation time);
    # compare with the CURRENT models/<ref>/manifest.json. Warn only; the record goes to <out.json> when given.
    root, models, ref, out, splits = a[0], a[1], a[2], a[3], a[4:]
    mp = os.path.join(models, ref, 'manifest.json')
    cur = json.load(open(mp)) if os.path.isfile(mp) else None
    cur_sha = hashlib.sha256(open(mp, 'rb').read()).hexdigest() if cur is not None else None
    canon = lambda d: hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()
    seen = {}
    for sp in splits:
        for p in sorted(glob.glob(os.path.join(root, sp, '*', '*', 'meta.json'))):
            try: m = json.load(open(p))
            except Exception: continue
            ln = m.get('loop_net'); name = (ln or {}).get('name') if isinstance(ln, dict) else (ln or (m.get('opts') or {}).get('pass_net'))
            same = isinstance(ln, dict) and cur is not None and canon(ln) == canon(cur)
            k = (sp, str(name), canon(ln) if isinstance(ln, dict) else None, same); seen[k] = seen.get(k, 0) + 1
    rows = [dict(split=k[0], loop_net=k[1], loop_net_manifest_canon_sha256=k[2], matches_current=k[3], runs=v) for k, v in sorted(seen.items(), key=str)]
    warn = []
    if cur is None: warn.append(f"current manifest {mp} is missing")
    for r in rows:
        if r['loop_net'] != ref: warn.append(f"split {r['split']}: {r['runs']} runs were generated with net '{r['loop_net']}', not '{ref}'")
        elif not r['matches_current']: warn.append(f"split {r['split']}: {r['runs']} runs were generated with a '{ref}' manifest that differs from the current {mp}")
    print(f"  loop data vs current {ref}: manifest sha256 {cur_sha}; " + ('; '.join(f"{r['split']} {r['loop_net']} match={r['matches_current']} runs={r['runs']}" for r in rows) or 'no loop runs'))
    for w in warn: print(f"  WARNING: {w}")
    if out != '-':
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(dict(ref=ref, current_manifest=mp, current_manifest_sha256=cur_sha, current_manifest_canon_sha256=canon(cur) if cur is not None else None,
                       groups=rows, warnings=warn), open(out, 'w'), indent=1)
    sys.exit(0)
sys.exit(f"helper: unknown command {cmd}")
PYEOF

SELF="$BUNDLE/scripts/submit_$RUN.sh"
PKGDIR="$BUNDLE/HighOrderIntegration/ml/$GEN"
# CRLF: this script, env.sh, the v3 package and the files it runs through (checked at submit AND at job start)
crlf_check() {
  local f
  for f in "$SELF" "$BUNDLE/scripts/env.sh" "$PKGDIR"/*.py "$BUNDLE/HighOrderIntegration/integrators/sanaa/rhem3.py" "$BUNDLE/HighOrderIntegration/paths.py"; do
    if grep -qU $'\r' "$f"; then echo "ERROR: $f has CRLF line endings (run: sed -i 's/\r\$//' $f)" >&2; exit 2; fi
  done
}
# ====================================================================== TRAINING CALLS (the python invocations)
# train_cmd <python> <kind> <name> <loop 0|1>  ->  the array CMD (used by the job and printed by --dry-run)
train_cmd() {
  local py="$1" kind="$2" name="$3" loop="$4"
  if [ "$kind" = N3 ]; then
    CMD=("$py" -u -m "$PKG.train" N3 "$name" --train train --val val --M "$M" --device cuda)
  elif [ "$loop" = 1 ]; then
    CMD=("$py" -u -m "$PKG.train" N2 "$name" --arch "$ARCH" --train train --val val --loop --rate-weight --per-run 6 --kmax 6 --epochs 120 --M "$M" --device cuda)
  else
    CMD=("$py" -u -m "$PKG.train" N2 "$name" --arch "$ARCH" --train train --val val --rate-weight --per-run 6 --kmax 6 --epochs 120 --M "$M" --device cuda)
  fi
}
# ====================================================================== end of training calls

# ---------------------------------------------------------------- job side (run by SGE)
if [ "${MODE:-}" = job ]; then
  THREADS="${NSLOTS:-${SLOTS:-1}}"                 # torch CPU-side ops / numpy record building may use the job's slots
  # -V carried the submit shell's environment: drop HOI_* switches that would silently change the runs; env.sh then re-sets
  # the ones it owns (HOI_BACKEND / HOI_EXPECT_BACKEND / HOI_DATA_BACKEND = banded, HOI_DATA_TRAIN / HOI_DATA_VAL, HOI_REF_DIR)
  unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP
  source "$BUNDLE/scripts/env.sh"                 # cd to the bundle, HOI_* paths, threads, commit, venv
  export HOI_DATA="$BUNDLE/data/$GEN" HOI_MODELS="$BUNDLE/models"; unset HOI_NET_MAP
  RES="$BUNDLE/data/comparators/testing/$GEN"
  crlf_check
  # matplotlib cache: node-local $TMPDIR, else a folder under the results log dir (never the shared home cache)
  if [ -n "${TMPDIR:-}" ]; then MPLCONFIGDIR="$TMPDIR/mpl"; else MPLCONFIGDIR="$RES/log/mpl_cache_${JOB_ID:-$$}"; fi
  export MPLCONFIGDIR; mkdir -p "$MPLCONFIGDIR"
  M="${M_CSV//:/,}"; NETS="${NETS//:/,}"
  hoi_banner "MODE=$MODE" "round=$ROUND" "nets=$NETS" "loop_name=${LOOP_NAME:-}" "arch=$ARCH" "M=$M" "force=$FORCE" "export_only=$EXPORT_ONLY" \
             "HOI_DATA=$HOI_DATA" "HOI_MODELS=$HOI_MODELS" "results=$RES" "NSLOTS=${NSLOTS:-unset}" "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  mkdir -p "$RES/csv" "$RES/json" "$RES/log"
  set +e
  # -- GPU gate: no silent CPU training. SGE's gpu=1 is a counter, it binds no device: when CUDA_VISIBLE_DEVICES is unset,
  #    pick the GPU with the least memory in use (nvidia-smi, if present) so another user's job on GPU 0 is not shared.
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total,utilization.gpu --format=csv 2>&1
    if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
      PICK="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -n | head -1 | cut -d, -f1 | tr -d ' ')"
      case "$PICK" in ''|*[!0-9]*) ;; *) export CUDA_VISIBLE_DEVICES="$PICK"; echo "gpu      : CUDA_VISIBLE_DEVICES=$PICK (least memory in use)" ;; esac
    fi
  else
    echo "gpu      : nvidia-smi not on PATH (driver version not printed)"
  fi
  if [ "$EXPORT_ONLY" != 1 ]; then
    "$PYTHON" -c 'import sys, torch
print("torch    :", torch.__version__, "cuda build", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
ok = torch.cuda.is_available()
print("cuda     : available", ok, "devices", torch.cuda.device_count() if ok else 0)
if not ok: sys.exit(3)
print("device   :", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
x = torch.ones(4, device="cuda", dtype=torch.float64); assert float((x * 2).sum()) == 8.0
print("cuda     : smoke ok")'
    RC=$?
    if [ "$RC" -ne 0 ]; then echo "ERROR: torch sees no usable GPU (rc $RC): exit 3, nothing trained (no silent CPU training)"; exit 3; fi
  fi
  # -- provenance (into the log and json/)
  "$PYTHON" -c "$HELPER" prov "$BUNDLE" "$SELF" "$0" "$RES/json/provenance_train_${JOB_ID:-nojob}.json" \
      "run=$RUN" "job=${JOB_ID:-}" "host=$(hostname)" "round=$ROUND" "nets=$NETS" "loop_name=${LOOP_NAME:-}" "arch=$ARCH" "M=$M" \
      "force=$FORCE" "export_only=$EXPORT_ONLY" "HOI_DATA=$HOI_DATA" "HOI_MODELS=$HOI_MODELS" "date=$(date -u '+%Y-%m-%dT%H:%M:%SZ')" \
      || { echo "ERROR: provenance failed"; exit 2; }
  # -- the plan: (kind, name, loop) per net
  PLAN=()
  if [ "$ROUND" = loop ]; then PLAN+=("N2 $LOOP_NAME 1"); SPLITS=(train val train_loop val_loop)
  else
    case ",$NETS," in *,N3,*) PLAN+=("N3 n3_v3 0") ;; esac
    case ",$NETS," in *,N2,*) PLAN+=("N2 n2_v3 0") ;; esac
    SPLITS=(train val)
  fi
  NAMES=(); FINAL=0
  fail5() { if [ "$FINAL" -eq 0 ]; then FINAL=5; fi; }
  if [ "$EXPORT_ONLY" != 1 ]; then
    echo "== training data ($HOI_DATA)"
    "$PYTHON" -c "$HELPER" count "$HOI_DATA" "$M" "${SPLITS[@]}"; RC=$?
    if [ "$RC" -ne 0 ]; then echo "ERROR: training data missing (rc $RC): exit 4, nothing trained"; exit 4; fi
    if [ "$ROUND" = loop ]; then   # the loop data's net vs the current models/n2_v3 manifest (warning + json record)
      "$PYTHON" -c "$HELPER" loopcheck "$HOI_DATA" "$HOI_MODELS" n2_v3 "$RES/json/loopcheck_train_${JOB_ID:-nojob}.json" train_loop val_loop
    fi
  fi
  for item in "${PLAN[@]}"; do
    read -r KIND NAME LOOP <<<"$item"; NAMES+=("$NAME")
    "$PYTHON" -c "$HELPER" finished "$HOI_MODELS" "$NAME" "$KIND"; ST=$?
    if [ "$EXPORT_ONLY" = 1 ]; then continue; fi
    if [ "$ST" -eq 0 ] && [ "$FORCE" != 1 ]; then echo "== $KIND $NAME: finished manifest in $HOI_MODELS/$NAME, skipped (--force retrains)"; continue; fi
    if [ "$LOOP" = 1 ] && [ "$ST" -ne 1 ]; then echo "ERROR: $HOI_MODELS/$NAME exists and the loop round never overwrites: skipped"; fail5; continue; fi
    train_cmd "$PYTHON" "$KIND" "$NAME" "$LOOP"     # the TRAINING CALLS block near the top
    NLOG="$RES/log/train_$NAME.${JOB_ID:-nojob}.log"
    echo "== $KIND $NAME: start $(date -u '+%Y-%m-%dT%H:%M:%SZ')  log $NLOG"; echo "   ${CMD[*]}"
    set -o pipefail; "${CMD[@]}" 2>&1 | tee "$NLOG"; RC=$?; set +o pipefail
    "$PYTHON" -c "$HELPER" finished "$HOI_MODELS" "$NAME" "$KIND"; ST=$?
    echo "== $KIND $NAME: end $(date -u '+%Y-%m-%dT%H:%M:%SZ') exit=$RC manifest_finished=$([ "$ST" -eq 0 ] && echo yes || echo no)"
    if [ "$RC" -ne 0 ] || [ "$ST" -ne 0 ]; then fail5; fi
  done
  # -- validation numbers from the manifests (every net of the plan that has one)
  echo "== validation export -> $RES/{csv,json}/"
  EXP=()
  for n in "${NAMES[@]}"; do [ -f "$HOI_MODELS/$n/manifest.json" ] && EXP+=("$n"); done
  if [ "${#EXP[@]}" -gt 0 ]; then
    "$PYTHON" -c "$HELPER" export "$HOI_MODELS" "$RES" "${JOB_ID:-nojob}" "${EXP[@]}" || fail5
  else
    echo "  no manifest to export"; fail5
  fi
  echo "done: $(date -u '+%Y-%m-%dT%H:%M:%SZ') exit=$FINAL"; exit "$FINAL"
fi

# ---------------------------------------------------------------- submitter (run by hand)
QUEUE="${QUEUE:-ibgpu.q}"; PE="${PE:-smp}"; SLOTS="${SLOTS:-4}"; VMEM="${VMEM:-}"; DRY_RUN=0
ROUND=base; LOOP_NAME=""; NETS="N3,N2"; ARCH="dil2t"; M_CSV="512,1024,2048"; FORCE=0; EXPORT_ONLY=0
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
usage() { sed -n '3,27p' "$0" | sed 's/^# \{0,1\}//'; }
need() { [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "ERROR: $1 needs a value" >&2; exit 2; }; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)     DRY_RUN=1; shift ;;
    --loop)        ROUND=loop; shift ;;
    --name)        need "$@"; LOOP_NAME="$2"; shift 2 ;;
    --nets)        need "$@"; NETS="$2"; shift 2 ;;
    --arch)        need "$@"; ARCH="$2"; shift 2 ;;
    --M)           need "$@"; M_CSV="$2"; shift 2 ;;
    --force)       FORCE=1; shift ;;
    --export-only) EXPORT_ONLY=1; shift ;;
    --slots)       need "$@"; SLOTS="$2"; shift 2 ;;
    --pe)          need "$@"; PE="$2"; shift 2 ;;
    --queue)       need "$@"; QUEUE="$2"; shift 2 ;;
    --vmem)        need "$@"; VMEM="$2"; shift 2 ;;
    -h|--help)     usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
case "$QUEUE" in *ibamd.q*) echo "ERROR: ibamd.q is not allowed" >&2; exit 2 ;; esac
[ "$QUEUE" = ibgpu.q ] || echo "WARNING: queue '$QUEUE' is not ibgpu.q; the job exits 3 if the node has no GPU" >&2
case "$SLOTS" in ''|*[!0-9]*|0) echo "ERROR: --slots must be a positive integer" >&2; exit 2 ;; esac
case "$M_CSV" in *[!0-9,]*|,*|*,|*,,*|'') echo "ERROR: --M takes a list of integers such as 512,1024,2048" >&2; exit 2 ;; esac
for m in ${M_CSV//,/ }; do [ $((10#$m)) -ge 512 ] || { echo "ERROR: --M $m: every M must be >= 512 (Sanaa, 21 Oct; default 512,1024,2048)" >&2; exit 2; }; done
case "$ARCH" in dil2t|dil4|tiny|small) ;; *) echo "ERROR: --arch must be dil2t, dil4, tiny or small" >&2; exit 2 ;; esac
if [ "$ROUND" = loop ]; then
  [ -n "$LOOP_NAME" ] || { echo "ERROR: --loop needs --name <new N2 name>" >&2; exit 2; }
  case "$LOOP_NAME" in n2_v3|n3_v3) echo "ERROR: --name must differ from n2_v3 and n3_v3 (the loop round never overwrites the base nets)" >&2; exit 2 ;; esac
  case "$LOOP_NAME" in *[!A-Za-z0-9_.-]*|.*) echo "ERROR: --name '$LOOP_NAME': letters, digits, _ . - only" >&2; exit 2 ;; esac
  [ "$FORCE" = 1 ] && { echo "ERROR: --force is not allowed with --loop (the loop round never overwrites: pick a new --name)" >&2; exit 2; }
  [ "$NETS" = "N3,N2" ] || { echo "ERROR: --nets applies to the base round only" >&2; exit 2; }
  NETS=N2
else
  [ -z "$LOOP_NAME" ] || { echo "ERROR: --name is for the loop round (--loop)" >&2; exit 2; }
  case "$NETS" in N3|N2|N3,N2|N2,N3) ;; *) echo "ERROR: --nets takes N3, N2 or N3,N2" >&2; exit 2 ;; esac
fi
[ -f "$VENV/bin/activate" ] && [ -x "$VENV/bin/python" ] || { echo "ERROR: VENV='$VENV' has no bin/activate or bin/python" >&2; exit 2; }
for f in "$SELF" "$BUNDLE/scripts/env.sh" "$BUNDLE/DEPLOYED_COMMIT.txt" "$PKGDIR/__init__.py" "$PKGDIR/train.py" "$PKGDIR/models.py" \
         "$PKGDIR/data.py" "$PKGDIR/features.py" "$BUNDLE/HighOrderIntegration/integrators/sanaa/rhem3.py" "$BUNDLE/HighOrderIntegration/paths.py"; do
  [ -f "$f" ] || { echo "ERROR: $f is missing" >&2; exit 2; }
done
crlf_check
# train.py's parser ignores unknown flags: without a real --device option the nets would train on the CPU in silence
grep -q -- "'--device'" "$PKGDIR/train.py" || grep -q -- '"--device"' "$PKGDIR/train.py" \
  || { echo "ERROR: $PKGDIR/train.py has no --device option (it would ignore --device cuda and train on the CPU)" >&2; exit 2; }
DATA="$BUNDLE/data/$GEN"; MODELS="$BUNDLE/models"; RES="$BUNDLE/data/comparators/testing/$GEN"
# plan + resume, checked now (stdlib python on the submit host), not after the queue wait
PY="$VENV/bin/python"; TODO=0
echo "=================================================================="
echo "$RUN  (ONE GPU job, one qstat line)"
echo "  bundle   : $BUNDLE   commit $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt")"
echo "  round    : $ROUND$([ "$ROUND" = loop ] && echo " (N2 $LOOP_NAME, arch $ARCH, splits train+train_loop / val+val_loop)")"
# the 4-job sequence Sanaa runs by hand, in order (separate single jobs: no -hold_jid): data(base) -> train(base) -> data(--net n2_v3) -> train(--loop)
if [ "$ROUND" = loop ]; then
  echo "  stage    : 4 of 4 (train, in-loop round). Expects: finished data $DATA/{train,val,train_loop,val_loop}/ at every M (stages 1, 3)"
  echo "             and the finished base N2 $MODELS/n2_v3 (stage 2; the net the loop data was made with). Writes: $MODELS/$LOOP_NAME/"
  set +e; "$PY" -c "$HELPER" finished "$MODELS" n2_v3 N2; ST=$?; set -e
  [ "$ST" -eq 0 ] || { echo "ERROR: $MODELS/n2_v3 is not a finished N2 net: run stage 2 (train, base round) and stage 3 (data --net n2_v3) first" >&2; exit 2; }
else
  echo "  stage    : 2 of 4 (train, base round). Expects: finished data $DATA/{train,val}/ at every M (stage 1). Writes: $MODELS/{n3_v3,n2_v3}/"
  echo "             next: 3 of 4 = scripts/submit_${GEN}_data.sh --net n2_v3"
fi
if [ "$ROUND" = loop ]; then PLAN=("N2 $LOOP_NAME"); SPLITS=(train val train_loop val_loop)
else PLAN=(); case ",$NETS," in *,N3,*) PLAN+=("N3 n3_v3") ;; esac; case ",$NETS," in *,N2,*) PLAN+=("N2 n2_v3") ;; esac; SPLITS=(train val); fi
for item in "${PLAN[@]}"; do
  read -r KIND NAME <<<"$item"
  set +e; "$PY" -c "$HELPER" finished "$MODELS" "$NAME" "$KIND"; ST=$?; set -e
  if [ "$EXPORT_ONLY" = 1 ]; then
    [ "$ST" -eq 0 ] && echo "  net      : $KIND $NAME  finished -> export" || echo "  net      : $KIND $NAME  NOT finished -> nothing to export"
  elif [ "$ST" -eq 0 ] && [ "$FORCE" != 1 ]; then echo "  net      : $KIND $NAME  finished -> skip (--force retrains)"
  elif [ "$ROUND" = loop ] && [ "$ST" -ne 1 ]; then
    echo "ERROR: $MODELS/$NAME already exists$([ "$ST" -eq 0 ] && echo ' (finished)' || echo ' (not a finished net)'); the loop round never overwrites: pick a new --name" >&2; exit 2
  else echo "  net      : $KIND $NAME  -> train$([ "$ST" -eq 0 ] && echo ' (--force: overwrites the finished net)')"; TODO=$((TODO + 1)); fi
done
if [ "$EXPORT_ONLY" != 1 ]; then
  [ "$TODO" -gt 0 ] || { echo "nothing to train (every net finished; --force retrains, --export-only rewrites the validation files)"; exit 0; }
  set +e; "$PY" -c "$HELPER" count "$DATA" "$M_CSV" "${SPLITS[@]}"; RC=$?; set -e
  [ "$RC" -eq 0 ] || { echo "ERROR: training data under $DATA is missing (see above); run the data job first" >&2; exit 2; }
  if [ "$ROUND" = loop ]; then   # warn now if the loop data was made with a different N2 than the current models/n2_v3
    set +e; "$PY" -c "$HELPER" loopcheck "$DATA" "$MODELS" n2_v3 - train_loop val_loop; set -e
  fi
fi
LOGDIR="$RES/log"
MEM=(); [ -n "$VMEM" ] && MEM=(-l "h_vmem=$VMEM")
# qsub -v splits on commas: the lists travel with ':' separators (the job turns them back)
VARS="HOI_BUNDLE=$BUNDLE,VENV=$VENV,MODE=job,SLOTS=$SLOTS,ROUND=$ROUND,LOOP_NAME=$LOOP_NAME,NETS=${NETS//,/:},ARCH=$ARCH,M_CSV=${M_CSV//,/:},FORCE=$FORCE,EXPORT_ONLY=$EXPORT_ONLY"
Q=(qsub -N "$RUN" -q "$QUEUE" -l gpu=1 -pe "$PE" "$SLOTS" "${MEM[@]}" -o "$LOGDIR/$RUN.\$JOB_ID.log" -j y -cwd -V -v "$VARS" -terse "$SELF")
# the ONE-job rule (Sanaa, 21 Oct): no array, no hold, exactly one qsub in this file's submit path
case " ${Q[*]} " in *" -t "*|*" -hold_jid "*) echo "ERROR: internal: the qsub line has -t or -hold_jid" >&2; exit 3 ;; esac
NQSUB=0
count_qsub() { NQSUB=$((NQSUB + 1)); [ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: qsub call number $NQSUB (exactly 1 allowed)" >&2; exit 3; }; }
echo "  M        : $M_CSV"
echo "  gpu      : -l gpu=1, -pe $PE $SLOTS on $QUEUE"
echo "  memory   : ${VMEM:+h_vmem=$VMEM}${VMEM:-not requested (queue default)}"
echo "  data     : $DATA"
echo "  models   : $MODELS"
echo "  results  : $RES/{csv,json,log}/"
echo "  venv     : $VENV"
echo "=================================================================="
cd "$BUNDLE"
echo "${Q[*]}"
if [ "$DRY_RUN" = 1 ]; then
  echo "job-side python calls (\$PYTHON from the venv; nets already finished are skipped unless --force):"
  M="$M_CSV"
  if [ "$EXPORT_ONLY" = 1 ]; then echo "  (none: --export-only writes the validation csv/json from the manifests)"
  else
    for item in "${PLAN[@]}"; do
      read -r KIND NAME <<<"$item"; LP=0; [ "$ROUND" = loop ] && LP=1
      train_cmd python3 "$KIND" "$NAME" "$LP"; echo "  [$KIND $NAME] $(printf '%q ' "${CMD[@]}")"
    done
  fi
  echo "(dry run: nothing submitted; qsub calls that would be made: 1)"
  exit 0
fi
mkdir -p "$LOGDIR"
count_qsub
OUT="$("${Q[@]}")" || { echo "ERROR: qsub refused the job: $OUT" >&2; exit 1; }
[ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: $NQSUB qsub calls" >&2; exit 3; }
ID="$(echo "$OUT" | head -1 | cut -d. -f1)"
case "$ID" in ''|*[!0-9]*) echo "ERROR: qsub returned no job id: $OUT" >&2; exit 1 ;; esac
cat <<EOF
submitted: job $ID  (qsub calls made: 1)
Watch:   qstat -u \$USER        tail -f $LOGDIR/$RUN.$ID.log
Results: $RES/csv/  $RES/json/  (train_summary_<net>.csv, band_table_<net>.csv, history_<net>.csv, train_<net>.json, provenance_train_$ID.json)
EOF
echo "JOBID $RUN $ID"
