"""LOCAL generator of the P3 case tree (P3_DESIGN sec. 6).  Not deployed; pure python (+ p3_cases).

For every (family, try): cases/<case>/runs/N32_t<t_end>/{code,setup}; code = byte copies of the shared sources of
this folder + its own slurm files, deploy.sh and PROVENANCE.txt; setup = build_case.py output (JSONs derived from the
JAX-Fluids 01_tgv numerical setup given by --tgv).  Also the family drivers in ../family_jobs/ (one CPU pre-flight
job and one GPU 32^3 scan job per family, each running its 3 tries sequentially) and deploy_all.sh.
READMEs are written by make_p3_readmes.py (separate, so results can be filled in without touching code).
Usage: python make_p3_tree.py --tgv <local copy of 01_tgv/numerical_setup.json>
"""
import argparse, hashlib, os, shutil, stat, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3_cases as P  # noqa: E402

P3 = os.path.dirname(HERE)
SHARED = ["p3_cases.py", "kappa_law.py", "build_case.py", "preflight.py", "run_pilot.py", "diagnostics.py",
          "compare_grid.py"]
REMOTE_ROOT = "~/Stable_implicit_ML_augmented_time_integration_scheme"
REMOTE_P3 = REMOTE_ROOT + "/experiments/P3_physics_variety"
P2_NUM = "P2_point_explosion/cases/blast_g1.667_kappa0.216T1_mu1e-6_T01e-3/runs/N64_t1.2/setup/numerical_setup.json"
TGV_REMOTE = "$D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write(p, text, exe=False):
    with open(p, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(text)
    if exe:
        os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


HEADER = """set -u
D={root}
E="${{SLURM_SUBMIT_DIR:?sbatch this file from its run code/ folder}}"
[ "$(basename "$E")" = code ] && [ -d "$E/../setup" ] || {{ echo "== FATAL submit dir $E is not a <run>/code folder"; exit 2; }}
EXP=$E; while [ "$(basename "$EXP")" != experiments ]; do [ "$EXP" = / ] && {{ echo "== FATAL no experiments/ above $E"; exit 2; }}; EXP=$(dirname "$EXP"); done
cd $E
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${{SLURM_JOB_ID}}"
echo "== provenance (L017: local git commit + sha256 of every deployed payload file)"
cat PROVENANCE.txt
sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
"""


def run_slurms(sp, run):
    lane = sp["lane"]
    root = REMOTE_ROOT
    h = HEADER.format(root=root)
    pre = f"""#!/bin/bash
#SBATCH -J p3_{lane}_pre
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs (mkdir -p ../logs before sbatch).  Submit FROM this code/ folder: sbatch P3_{lane}_preflight.slurm
# P3 {sp['case']} ({lane}): CPU 32^3 pre-flight (preflight.py; P3_SPEC "Per case").  No GPU, no JAX on the login node.
{h}export JAX_PLATFORMS=cpu MPLBACKEND=Agg
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $EXP/E1_ad_rung_cost/code/e1_wrapper.py
$PY build_case.py --tgv {TGV_REMOTE} --check || {{ echo "== FATAL build_case mismatch"; exit 3; }}
cmp ../setup/numerical_setup.json $EXP/{P2_NUM} && echo "== numerical_setup.json byte-equals P2 N64_t1.2" || {{ echo "== FATAL numerical_setup differs from P2"; exit 3; }}
$PY preflight.py
r=$?
echo "== preflight exit $r  $(date)"
exit $r
"""
    scan = f"""#!/bin/bash
#SBATCH -J p3_{lane}_scan32
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs (mkdir -p ../logs before sbatch).  Submit FROM this code/ folder: sbatch P3_{lane}_scan32.slurm
# P3 {sp['case']} ({lane}): single-try 32^3 scan to t_end = {sp['t_end']!r} (re-run use; the family job
# ../../../../family_jobs/P3_<family>_scan32.slurm normally runs the 3 tries).  Wall budget 6600 s of the 2 h slot.
{h}export MPLBACKEND=Agg XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $EXP/E1_ad_rung_cost/code/e1_wrapper.py
$PY build_case.py --tgv {TGV_REMOTE} --check || {{ echo "== FATAL build_case mismatch"; exit 3; }}
$PY run_pilot.py --N 32 --ntimed 10 --wall-budget-s 6600
r=$?
echo "== run_pilot exit $r  $(date)"
exit $r
"""
    diag = f"""#!/bin/bash
#SBATCH -J p3_{lane}_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs (mkdir -p ../logs before sbatch).  Submit FROM this code/ folder: sbatch P3_{lane}_diag.slurm
# P3 {sp['case']} ({lane}): diagnostics.py (CPU) on this run, then the compare_grid.py smoke test on the REAL tables
# (this run against itself -> tables/compare_grid_selftest/; G1 is expected to fail there: same grid, ratio 1).
{h}export JAX_PLATFORMS=cpu MPLBACKEND=Agg
$PY diagnostics.py --run-dir ..
r=$?
echo "== diagnostics exit $r  $(date)"
$PY compare_grid.py --coarse .. --fine .. --out-dir ../tables/compare_grid_selftest
r2=$?
echo "== compare_grid self-test exit $r2  $(date)"
[ $r -ne 0 ] && exit $r
exit $r2
"""
    return {f"P3_{lane}_preflight.slurm": pre, f"P3_{lane}_scan32.slurm": scan, f"P3_{lane}_diag.slurm": diag}


DEPLOY = r"""#!/bin/bash
# Deploy {what} to ORCD (copy of the P2 deploy.sh: writes files via one ssh session through the WSL socket; prints
# sha256 on both sides -- compare them).  Payload = a .sh built from the files (heredocs of file bytes, LF).
set -e
to_wsl_path() {{ local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }}
# payload guard (machine check, 2nd occurrence of escape-corrupted edits 2026-09-26; ported from E3 deploy.sh):
# refuse any file with CR bytes, control characters [\x00-\x08\x0b-\x1f] or no trailing LF -> exit 3 before ssh.
guard() {{
  if grep -qU $'\r' "$1"; then echo "CR bytes in $1" >&2; exit 3; fi
  if LC_ALL=C grep -qU -P '[\x00-\x08\x0b-\x1f]' "$1"; then echo "control characters in $1 (escape-corrupted edit?)" >&2; exit 3; fi
  [ -n "$(tail -c1 "$1")" ] && {{ echo "no trailing LF in $1" >&2; exit 3; }}
  return 0
}}
L="$(cd "$(dirname "$0")" && pwd)"
R='{remote}'
# REMOTE SIDE (machine check after the 2026-09-27 truncation incident: `cat > f` on a full HOME emptied every target):
#   set -e; every file is written to a temp name .<f>.deploytmp and only then mv'd onto the target, so a failed write
#   (quota, full disk) aborts the payload and NEVER truncates the existing file.
# LOCAL SIDE: the remote sha256 list must equal the local one line for line; a mismatch, a missing line or an
#   empty-file hash (e3b0c442...) -> "DEPLOY SHA MISMATCH", exit 1 (E3 deploy.sh form).
# Test hook: DEPLOY_REMOTE_CMD replaces the ssh transport (used by the local stub test; never set in production).
{{
  echo "set -e"
  echo "mkdir -p $R {mk} && cd $R"
{body}
  echo '{sumcmd}'
}} > "$L/.deploy_payload.sh"
LOCAL=$(cd "$L" && {sumcmd} | sed 's# [*]#  #' | sort)
echo "local:"; echo "$LOCAL"
if [ "${{1:-}}" = "--dry-run" ]; then echo "DRY RUN: guard passed for every payload file; payload built, nothing sent"; exit 0; fi
echo "remote:"
if [ -n "${{DEPLOY_REMOTE_CMD:-}}" ]; then
  REMOTE=$(bash -c "$DEPLOY_REMOTE_CMD" < "$L/.deploy_payload.sh" | tr -d '\r' | sed 's# [*]#  #' | sort) || true
else
  REMOTE=$(wsl.exe -e bash -c "ssh orcdw bash -s < '$(to_wsl_path "$L/.deploy_payload.sh")'" | tr -d '\r' | sed 's# [*]#  #' | sort) || true
fi
echo "$REMOTE"
NL=$(printf '%s\n' "$LOCAL" | grep -c .)
if [ "$LOCAL" == "$REMOTE" ] && [ "$NL" -gt 0 ] && ! printf '%s\n' "$REMOTE" | grep -q '^e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'; then
  echo "DEPLOY OK: $NL files, sha256 equal both sides"
else
  echo "DEPLOY SHA MISMATCH (or empty/missing remote file): local $NL lines, remote $(printf '%s\n' "$REMOTE" | grep -c .) lines" >&2
  exit 1
fi
"""


def run_deploy(case, run):
    remote = f"{REMOTE_P3}/cases/{case}/runs/{run}/code"
    body = """  for f in "$L"/*.py "$L"/*.slurm "$L"/PROVENANCE.txt; do
    guard "$f"; b=$(basename "$f"); echo "cat > .$b.deploytmp <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"; echo "mv -f .$b.deploytmp $b"
  done
  for f in "$L"/../setup/case_*.json "$L"/../setup/numerical_setup.json; do
    guard "$f"; b=$(basename "$f"); echo "cat > ../setup/.$b.deploytmp <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"; echo "mv -f ../setup/.$b.deploytmp ../setup/$b"
  done
  echo 'chmod +x *.slurm'"""
    return DEPLOY.format(what=f"this run's code/{{*.py,*.slurm,PROVENANCE.txt}} and ../setup/{{case_*.json,numerical_setup.json}}"
                              f" (P3 {case}/{run})", remote=remote, mk="$R/../logs $R/../setup", body=body,
                         sumcmd="sha256sum *.py *.slurm PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json")


def family_slurms(fam):
    runs = [f"{P.case_name(fam, i)}/runs/{P.run_name(fam, 32)}" for i in (1, 2, 3)]
    arr = "\n".join(f'  "{r}"' for r in runs)
    common = f"""set -u
D={REMOTE_ROOT}
F="${{SLURM_SUBMIT_DIR:?sbatch this file from family_jobs/}}"
[ "$(basename "$F")" = family_jobs ] || {{ echo "== FATAL submit dir $F is not family_jobs/"; exit 2; }}
P3=$(dirname "$F")
EXP=$(dirname "$P3")
PY=$D/env/bin/python
RUNS=(
{arr}
)
echo "== host $(hostname)  $(date)  job ${{SLURM_JOB_ID}}"
sha256sum $F/*.slurm
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $EXP/E1_ad_rung_cost/code/e1_wrapper.py
rc_all=0
"""
    pre = f"""#!/bin/bash
#SBATCH -J p3_{fam}_pre3
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x.%j.log
# log directory: family_jobs/logs (mkdir -p logs before sbatch).  Submit FROM family_jobs/: sbatch P3_{fam}_preflight.slurm
# P3 family {fam}: CPU 32^3 pre-flights of its 3 kappa0 tries, sequentially (each try's own code/, byte copies).
{common}export JAX_PLATFORMS=cpu MPLBACKEND=Agg
for k in 0 1 2; do
  R=$P3/cases/${{RUNS[$k]}}
  echo "==================== try $((k+1)): $R"
  cd $R/code || {{ echo "== FATAL no $R/code"; rc_all=2; continue; }}
  mkdir -p ../logs
  cat PROVENANCE.txt
  sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
  $PY build_case.py --tgv {TGV_REMOTE} --check || {{ echo "== FATAL build_case mismatch"; rc_all=3; continue; }}
  cmp ../setup/numerical_setup.json $EXP/{P2_NUM} && echo "== numerical_setup.json byte-equals P2 N64_t1.2" || {{ echo "== FATAL numerical_setup differs from P2"; rc_all=3; continue; }}
  $PY preflight.py
  r=$?
  echo "== try $((k+1)) preflight exit $r  $(date)"
  [ $r -ne 0 ] && rc_all=$r
done
echo "== all tries done rc_all=$rc_all  $(date)"
exit $rc_all
"""
    scan = f"""#!/bin/bash
#SBATCH -J p3_{fam}_scan32
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x.%j.log
# log directory: family_jobs/logs (mkdir -p logs before sbatch).  Submit FROM family_jobs/: sbatch P3_{fam}_scan32.slurm
# P3 family {fam}: GPU 32^3 scans of its 3 kappa0 tries to t_end = {P.FAMILIES[fam]['t_end']!r}, sequentially (P3_DESIGN sec. 2).
# Wall budget per try = (7200 - 300 - elapsed)/(tries left) - 150 s, so a slow try cannot starve the later ones of
# more than their share and the post-steps (h5 -> npy, t_f) always run.  One P3 GPU job at a time (P3_SPEC).
{common}export MPLBACKEND=Agg XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
for k in 0 1 2; do
  R=$P3/cases/${{RUNS[$k]}}
  echo "==================== try $((k+1)): $R"
  cd $R/code || {{ echo "== FATAL no $R/code"; rc_all=2; continue; }}
  mkdir -p ../logs
  cat PROVENANCE.txt
  sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
  $PY build_case.py --tgv {TGV_REMOTE} --check || {{ echo "== FATAL build_case mismatch"; rc_all=3; continue; }}
  B=$(( (7200 - 300 - SECONDS) / (3 - k) - 150 ))
  echo "== wall budget for this try: $B s (elapsed $SECONDS s)"
  $PY run_pilot.py --N 32 --ntimed 10 --wall-budget-s $B
  r=$?
  echo "== try $((k+1)) run_pilot exit $r  $(date)"
  [ $r -ne 0 ] && rc_all=$r
done
echo "== all tries done rc_all=$rc_all  $(date)"
exit $rc_all
"""
    return {f"P3_{fam}_preflight.slurm": pre, f"P3_{fam}_scan32.slurm": scan}


def production_slurms(sp, run, N):
    """GPU production run at N (64 or 128) + CPU diagnostics (128: also compare_grid vs the N64 run)."""
    lane = sp["lane"]
    h = HEADER.format(root=REMOTE_ROOT)
    t_lim, mem, budget = ("02:00:00", "64G", 6600) if N <= 64 else ("06:00:00", "128G", 19800)
    run_s = f"""#!/bin/bash
#SBATCH -J p3_{lane}_run{N}
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem={mem}
#SBATCH -t {t_lim}
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs (mkdir -p ../logs before sbatch).  Submit FROM this code/ folder: sbatch P3_{lane}_run{N}.slurm
# P3 {sp['case']} ({lane}): {N}^3 production run to t_end = {sp['t_end']!r} (P3_DESIGN sec. 2/6), hardened L018 guard,
# wall budget {budget} s of the slot so the post-steps (h5 -> npy, t_f) always run.  One P3 GPU job at a time.
{h}export MPLBACKEND=Agg XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $EXP/E1_ad_rung_cost/code/e1_wrapper.py
$PY build_case.py --tgv {TGV_REMOTE} --check || {{ echo "== FATAL build_case mismatch"; exit 3; }}
cmp ../setup/numerical_setup.json $EXP/{P2_NUM} && echo "== numerical_setup.json byte-equals P2 N64_t1.2" || {{ echo "== FATAL numerical_setup differs from P2"; exit 3; }}
$PY run_pilot.py --N {N} --ntimed 10 --wall-budget-s {budget}
r=$?
echo "== run_pilot exit $r  $(date)"
exit $r
"""
    cmp_line = ""
    if N > 64:
        cmp_line = f"""$PY compare_grid.py --coarse ../../{P.run_name(sp['family'], 64)} --fine ..
r2=$?
echo "== compare_grid (64 vs {N}) exit $r2  $(date)"
[ $r -ne 0 ] && exit $r
exit $r2
"""
    diag = f"""#!/bin/bash
#SBATCH -J p3_{lane}_diag{N}
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem={'32G' if N <= 64 else '64G'}
#SBATCH -t {'01:00:00' if N <= 64 else '03:00:00'}
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs (mkdir -p ../logs before sbatch).  Submit FROM this code/ folder: sbatch P3_{lane}_diag{N}.slurm
# P3 {sp['case']} ({lane}) {N}^3: diagnostics.py (CPU){' + compare_grid.py vs the N64 run (P3_DESIGN sec. 3)' if N > 64 else ''}.
{h}export JAX_PLATFORMS=cpu MPLBACKEND=Agg
$PY diagnostics.py --run-dir ..
r=$?
echo "== diagnostics exit $r  $(date)"
{cmp_line if cmp_line else 'exit $r'}
"""
    out = {f"P3_{lane}_run{N}.slurm": run_s, f"P3_{lane}_diag{N}.slurm": diag}
    if sp["family"] == "SLAB_pres":
        out[f"P3_{lane}_limmap{N}.slurm"] = f"""#!/bin/bash
#SBATCH -J p3_{lane}_limmap{N}
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs.  Submit FROM this code/ folder after the run: sbatch P3_{lane}_limmap{N}.slurm
# P3 {sp['case']} ({lane}) {N}^3: limiter_map.py (CPU, JAX on a compute node) -- where the interpolation limiter fires.
{h}export JAX_PLATFORMS=cpu MPLBACKEND=Agg
$PY limiter_map.py
r=$?
echo "== limiter_map exit $r  $(date)"
exit $r
"""
        if N > 32:
            out[f"P3_{lane}_limmap32.slurm"] = f"""#!/bin/bash
#SBATCH -J p3_{lane}_limmap32
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs.  Submit FROM this code/ folder: sbatch P3_{lane}_limmap32.slurm
# P3 {sp['case']} ({lane}): limiter_map.py on the 32^3 SCAN run of the same case (../../{P.run_name(sp['family'], 32)},
# read-only), snapshots t >= 0.7 (where the 32^3 limiter counts are); output in THIS run's tables/.
{h}export JAX_PLATFORMS=cpu MPLBACKEND=Agg
$PY limiter_map.py --run-dir ../../{P.run_name(sp['family'], 32)} --out ../tables/limiter_map_N32.json --t-min 0.7
r=$?
echo "== limiter_map (N32 scan) exit $r  $(date)"
exit $r
"""
    return out


CHAIN_FILES = ["run_chain.py", "restart_test.py", "dedupe_restart_h5.py", "pool_check.py", "stitch_check.py"]
# runs whose output/ and snapshots/ are symlinked to ORCD POOL (coordinator approval 2026-09-26; HOME quota)
POOL_ROOTS = {("BLOBc_k1", 256): "/orcd/pool/005/sanaamz/P3/BLOBc_k1_N256_t0.6"}


def chain_slurms(sp, run, N):
    """restart-chained run (P2 Q10_128 pattern): CPU 32^3 restart test, GPU memory probe, GPU chain link, CPU diag."""
    lane = sp["lane"]
    h = HEADER.format(root=REMOTE_ROOT)
    n128 = P.run_name(sp["family"], 128)
    rt = f"""#!/bin/bash
#SBATCH -J p3_{lane}_rt
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs.  Submit FROM this code/ folder: sbatch P3_{lane}_rt.slurm
# P3 {sp['case']} ({lane}): restart-mechanics test of run_chain.py (CPU, 32^3; copy of the P2 Q10_128 rt job):
# straight 40 steps vs 20 + restart-from-h5 + 20 (restart_test.py), then --force-post and diagnostics.py on the chained
# test directory (smoke test of the multi-segment conversion / diagnostics path).  All outputs in a FRESH
# ~/scratch/rt_<ts>_<jobid>/ tree (code + setup copied, sha-checked); nothing under experiments/ is written or deleted.
{h}export JAX_PLATFORMS=cpu MPLBACKEND=Agg
$PY build_case.py --tgv {TGV_REMOTE} --check || {{ echo "== FATAL build_case mismatch"; exit 3; }}
TS=$(date +%Y%m%d_%H%M%S)
S=$HOME/scratch/rt_${{TS}}_${{SLURM_JOB_ID}}
mkdir -p "$HOME/scratch" && mkdir "$S" || {{ echo "== FATAL cannot create fresh $S"; exit 2; }}
T=$S/experiments/${{E#$EXP/}}
mkdir -p "$T" "$T/../setup" "$S/experiments/E1_ad_rung_cost/code"
cp -p *.py PROVENANCE.txt "$T/"
cp -p ../setup/case_*.json ../setup/numerical_setup.json "$T/../setup/"
cp -p $EXP/E1_ad_rung_cost/code/e1_wrapper.py "$S/experiments/E1_ad_rung_cost/code/"
(sha256sum *.py PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json $EXP/E1_ad_rung_cost/code/e1_wrapper.py | awk '{{print $1}}') > "$S/sha_src.txt"
(cd "$T" && sha256sum *.py PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json "$S/experiments/E1_ad_rung_cost/code/e1_wrapper.py" | awk '{{print $1}}') > "$S/sha_copy.txt"
cmp "$S/sha_src.txt" "$S/sha_copy.txt" && echo "== copies IDENTICAL" || {{ echo "== FATAL copy sha mismatch"; exit 2; }}
cd "$T"
$PY restart_test.py --base-dir "$S"
r=$?
echo "== restart_test exit $r  $(date)"
$PY run_chain.py --N 32 --run-root "$S/rt_chain_N32" --save-step 20 --force-post --ntimed 1
echo "== force-post exit $?  $(date)"
$PY diagnostics.py --run-dir "$S/rt_chain_N32"
echo "== diagnostics (smoke) exit $?  $(date)"
$PY dedupe_restart_h5.py "$S/rt_chain_N32"
echo "== dedupe (smoke) exit $?  $(date)"
echo "== outputs in $S"
exit $r
"""
    mem = f"""#!/bin/bash
#SBATCH -J p3_{lane}_mem{N}
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 01:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs.  Submit FROM this code/ folder: sbatch P3_{lane}_mem{N}.slurm
# P3 {sp['case']} ({lane}) {N}^3 MEMORY PRE-FLIGHT on one L40S: run_chain.py, 20 steps from the IC into a fresh
# ~/scratch/p3_mem{N}_<jobid>/ root (--no-post), peak device memory from jax memory_stats (--mem-report) and from
# nvidia-smi sampled every 0.5 s.  XLA preallocation off so the numbers are the real footprint.
{h}export MPLBACKEND=Agg XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
$PY build_case.py --tgv {TGV_REMOTE} --check || {{ echo "== FATAL build_case mismatch"; exit 3; }}
S=$HOME/scratch/p3_mem{N}_${{SLURM_JOB_ID}}
mkdir -p "$HOME/scratch" && mkdir "$S" || {{ echo "== FATAL cannot create fresh $S"; exit 2; }}
nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv,noheader,nounits -lms 500 > "$S/nvsmi.csv" &
NV=$!
$PY run_chain.py --N {N} --run-root "$S/probe" --stop-after-steps 20 --no-post --mem-report --wall-budget-s 2400
r=$?
kill $NV 2>/dev/null
echo "== nvidia-smi peak memory.used (MiB): $(awk -F, 'BEGIN{{m=0}} {{if ($2+0>m) m=$2+0}} END{{print m}}' "$S/nvsmi.csv") of $(head -1 "$S/nvsmi.csv" | awk -F, '{{print $3}}')"
echo "== run_chain exit $r  $(date)"
exit $r
"""
    pr = POOL_ROOTS.get((sp["lane"], N))
    olog = "../logs/%x.%j.log"          # logs/, tables/, setup/ stay in HOME (coordinator 2026-09-27: E3 freed HOME)
    homeguard = ('for s in output snapshots; do [ -L ../$s ] || { echo "== FATAL ../$s is not a symlink '
                 'to POOL (the big data must not go to HOME)"; exit 2; }; echo "== ../$s -> $(readlink ../$s)"; done'
                 if pr else "")
    chain = f"""#!/bin/bash
#SBATCH -J p3_{lane}_chain{N}
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o {olog}
# log directory: <run>/logs (HOME){(' ; output/ and snapshots/ are POOL symlinks (' + pr + ')') if pr else ''}.  Submit FROM this code/ folder; chain links with sbatch --dependency=afterany:<prev>.
# P3 {sp['case']} ({lane}) {N}^3 to t_end = {sp['t_end']!r}: ONE link of the restart chain (the same script for every
# link; run_chain.py decides from on-disk state: segment 1 from the IC, later segments restart from the LAST h5; a link
# after completion runs the post-steps or exits 0; after an abort exits 3).  Wall guard 5.5 h (19800 s) of the 6 h
# slot, checked before every step.  Status: ../tables/chain_status.json, ../setup/chain_state.json.
{h}export MPLBACKEND=Agg XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $EXP/E1_ad_rung_cost/code/e1_wrapper.py
$PY build_case.py --tgv {TGV_REMOTE} --check || {{ echo "== FATAL build_case mismatch"; exit 3; }}
cmp ../setup/numerical_setup.json $EXP/{P2_NUM} && echo "== numerical_setup.json byte-equals P2 N64_t1.2" || {{ echo "== FATAL numerical_setup differs from P2"; exit 3; }}
{homeguard}
export PYTHONDONTWRITEBYTECODE=1
$PY run_chain.py --N {N} --ntimed 3 --wall-budget-s 19800
r=$?
echo "== run_chain exit $r  $(date)"
cat ../tables/chain_status.json 2>/dev/null
exit $r
"""
    diag = f"""#!/bin/bash
#SBATCH -J p3_{lane}_diag{N}
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 04:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs.  Submit FROM this code/ folder after the chain: sbatch P3_{lane}_diag{N}.slurm
# P3 {sp['case']} ({lane}) {N}^3: dedupe_restart_h5.py (moves bitwise-equal forced restart outputs to
# output/restart_forced_h5/), diagnostics.py, then compare_grid.py 128 vs {N} (P3_DESIGN sec. 3/7 gates, unchanged).
{h}export JAX_PLATFORMS=cpu MPLBACKEND=Agg
$PY dedupe_restart_h5.py ..
r0=$?
echo "== dedupe exit $r0  $(date)"
[ $r0 -ne 0 ] && exit $r0
$PY diagnostics.py --run-dir ..
r=$?
echo "== diagnostics exit $r  $(date)"
$PY compare_grid.py --coarse ../../{n128} --fine ..
r2=$?
echo "== compare_grid (128 vs {N}) exit $r2  $(date)"
[ $r -ne 0 ] && exit $r
exit $r2
"""
    pool_root = POOL_ROOTS.get((sp["lane"], N))
    stitch = f"""#!/bin/bash
#SBATCH -J p3_{lane}_stitchcheck
#SBATCH -p mit_normal
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs.  Submit FROM this code/ folder: sbatch P3_{lane}_stitchcheck.slurm
# P3 {sp['case']} ({lane}) {N}^3: dry check of run_chain's killed-segment recovery on a COPY of chain_state + steps logs
# in ~/scratch (stitch_check.py; nothing under the run is written).  Run before relaunching a chain whose last link died.
{h}export JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
$PY stitch_check.py
r=$?
echo "== stitch_check exit $r  $(date)"
exit $r
"""
    out = {f"P3_{lane}_rt.slurm": rt, f"P3_{lane}_stitchcheck.slurm": stitch, f"P3_{lane}_mem{N}.slurm": mem, f"P3_{lane}_chain{N}.slurm": chain,
           f"P3_{lane}_diag{N}.slurm": diag}
    if pool_root:
        out[f"P3_{lane}_pooltest.slurm"] = f"""#!/bin/bash
#SBATCH -J p3_{lane}_pooltest
#SBATCH -p mit_normal
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs.  Submit FROM this code/ folder BEFORE the chain: sbatch P3_{lane}_pooltest.slurm
# P3 {sp['case']} ({lane}) {N}^3: output/ and snapshots/ live on ORCD POOL ({pool_root}/{{output,snapshots}}, coordinator
# approval 2026-09-26: HOME at 189.7/200 GB).  This job (compute node) creates the POOL dirs and the two symlinks if
# absent (never replaces an existing path), then pool_check.py: write/read through each link, and the consumers' glob
# patterns (run_chain/dedupe/diagnostics, runplots paths.h5_files, snapshots) through directory symlinks.
{h}mkdir -p {pool_root}/output {pool_root}/snapshots
for s in output snapshots; do
  if [ -L ../$s ]; then echo "== ../$s already a symlink -> $(readlink ../$s)";
  elif [ -e ../$s ]; then echo "== FATAL ../$s exists and is not a symlink (not replacing it)"; exit 2;
  else ln -s {pool_root}/$s ../$s && echo "== linked ../$s -> {pool_root}/$s"; fi
done
ls -la ../ | grep -E "output|snapshots"
$PY pool_check.py --pool-root {pool_root} --runplots $D/tools
r=$?
echo "== pool_check exit $r  $(date)"
exit $r
"""
    return out


def build_run(fam, i, N, tgv, head, branch, slurm_fn, extra=()):
    sp = P.spec(fam, i, t_end=P.t_end_for(fam, N))
    run = P.run_name(fam, N)
    rdir = os.path.join(P3, "cases", sp["case"], "runs", run)
    code = os.path.join(rdir, "code")
    os.makedirs(code, exist_ok=True)
    os.makedirs(os.path.join(rdir, "setup"), exist_ok=True)
    for f in SHARED + list(extra) + (["limiter_map.py"] if fam == "SLAB_pres" else []):
        shutil.copyfile(os.path.join(HERE, f), os.path.join(code, f))
    for nm, txt in slurm_fn(sp, run).items():
        write(os.path.join(code, nm), txt, exe=True)
    write(os.path.join(code, "deploy.sh"), run_deploy(sp["case"], run), exe=True)
    r = subprocess.run([sys.executable, os.path.join(code, "build_case.py"), "--tgv", tgv], capture_output=True,
                       text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0, r.stderr
    files = sorted(f for f in os.listdir(code) if f.endswith((".py", ".slurm", ".sh")))
    prov = [f"LOCAL_GIT_COMMIT {head}",
            f"LOCAL_GIT_REPO   github.com/sanaamouzahir/qg-closure  (branch {branch})",
            "# L017.  These P3 files are NOT committed: the sha above is the local HEAD when they were written",
            "#        (2026-09-26, P3 build agent; agents do not commit).  The sha256 lines below and the sha256sum",
            "#        block printed in every job log pin each deployed byte (L008: independent of git).",
            f"# case {sp['case']}  lane {sp['lane']}  run {run}  (t_end {sp['t_end']!r})",
            "# Shared sources are byte copies of experiments/P3_physics_variety/shared_code/ (kappa_law.py is a byte",
            "#        copy of P2 blast_g1.667_kappa0.216T1_mu1e-6_T01e-3/runs/N64_t1.2/code/kappa_law.py).",
            "# sha256 of this folder's files at write time:"]
    if POOL_ROOTS.get((sp["lane"], N)):
        prov.insert(-1, f"# DATA LOCATION: ../output and ../snapshots are symlinks to ORCD POOL "
                        f"{POOL_ROOTS[(sp['lane'], N)]}/{{output,snapshots}} (HOME quota; coordinator approval "
                        f"2026-09-26); restart checkpoints = the h5 in output/ -> also on POOL.  setup/ tables/ logs/ "
                        f"(chain_state.json, chain_status.json) stay in HOME.")
    prov += [f"#   {sha(os.path.join(code, f))}  {f}" for f in files]
    for f in sorted(os.listdir(os.path.join(rdir, "setup"))):
        prov.append(f"#   {sha(os.path.join(rdir, 'setup', f))}  ../setup/{f}")
    write(os.path.join(code, "PROVENANCE.txt"), "\n".join(prov) + "\n")
    return sp["case"], run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tgv", required=True)
    ap.add_argument("--production", nargs=2, action="append", metavar=("LANE", "N"),
                    help="ONLY build this production run (e.g. TGV_k2 64); repeatable; N32 tree untouched")
    ap.add_argument("--chain", nargs=2, metavar=("LANE", "N"), help="ONLY build this restart-chained run")
    a = ap.parse_args()
    if a.chain:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=HERE, capture_output=True,
                                text=True).stdout.strip()
        fam, i = P.by_lane(a.chain[0])
        N = int(a.chain[1])
        print("built", build_run(fam, i, N, a.tgv, head, branch, lambda sp, run: chain_slurms(sp, run, N),
                                 extra=CHAIN_FILES))
        return
    if a.production:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=HERE, capture_output=True,
                                text=True).stdout.strip()
        for lane, n in a.production:
            fam, i = P.by_lane(lane)
            N = int(n)
            fn = (lambda sp, run: run_slurms(sp, run)) if N == 32 else (lambda sp, run: production_slurms(sp, run, N))
            print("built", build_run(fam, i, N, a.tgv, head, branch, fn))   # N = 32: scan-run slurms (preflight/scan32/diag)
        return
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=HERE, capture_output=True,
                            text=True).stdout.strip()
    fj = os.path.join(P3, "family_jobs")
    os.makedirs(fj, exist_ok=True)
    runs = []
    for fam, i in P.all_cases():
        sp = P.spec(fam, i)
        run = P.run_name(fam, 32)
        rdir = os.path.join(P3, "cases", sp["case"], "runs", run)
        code = os.path.join(rdir, "code")
        os.makedirs(code, exist_ok=True)
        os.makedirs(os.path.join(rdir, "setup"), exist_ok=True)
        for f in SHARED:
            shutil.copyfile(os.path.join(HERE, f), os.path.join(code, f))
        for nm, txt in run_slurms(sp, run).items():
            write(os.path.join(code, nm), txt, exe=True)
        write(os.path.join(code, "deploy.sh"), run_deploy(sp["case"], run), exe=True)
        r = subprocess.run([sys.executable, os.path.join(code, "build_case.py"), "--tgv", a.tgv], capture_output=True,
                           text=True)
        assert r.returncode == 0, r.stderr
        files = sorted(f for f in os.listdir(code) if f.endswith((".py", ".slurm", ".sh")))
        prov = [f"LOCAL_GIT_COMMIT {head}",
                f"LOCAL_GIT_REPO   github.com/sanaamouzahir/qg-closure  (branch {branch})",
                "# L017.  These P3 files are NOT committed: the sha above is the local HEAD when they were written",
                "#        (2026-09-26, P3 build agent; agents do not commit).  The sha256 lines below and the sha256sum",
                "#        block printed in every job log pin each deployed byte (L008: independent of git).",
                f"# case {sp['case']}  lane {sp['lane']}  run {run}",
                "# Shared sources are byte copies of experiments/P3_physics_variety/shared_code/ (kappa_law.py is a byte",
                "#        copy of P2 blast_g1.667_kappa0.216T1_mu1e-6_T01e-3/runs/N64_t1.2/code/kappa_law.py).",
                "# sha256 of this folder's files at write time:"]
        prov += [f"#   {sha(os.path.join(code, f))}  {f}" for f in files]
        for f in sorted(os.listdir(os.path.join(rdir, "setup"))):
            prov.append(f"#   {sha(os.path.join(rdir, 'setup', f))}  ../setup/{f}")
        write(os.path.join(code, "PROVENANCE.txt"), "\n".join(prov) + "\n")
        runs.append((sp["case"], run))
    for fam in P.FAMILIES:
        for nm, txt in family_slurms(fam).items():
            write(os.path.join(fj, nm), txt, exe=True)
    body = """  for f in "$L"/*.slurm "$L"/*.py; do
    guard "$f"; b=$(basename "$f"); echo "cat > .$b.deploytmp <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"; echo "mv -f .$b.deploytmp $b"
  done
  echo 'chmod +x *.slurm'"""
    write(os.path.join(fj, "deploy_family_jobs.sh"),
          DEPLOY.format(what="the P3 family job scripts (family_jobs/*.slurm)", remote=REMOTE_P3 + "/family_jobs",
                        mk="$R/logs", body=body, sumcmd="sha256sum *.slurm *.py"), exe=True)
    lines = ["#!/bin/bash", "# Deploy every P3 N32 run folder + family_jobs (each deploy prints local/remote sha256).",
             "set -e", 'H="$(cd "$(dirname "$0")" && pwd)"', 'P3="$(dirname "$H")"']
    for case, run in runs:
        lines.append(f'echo "######## {case}/{run}"; bash "$P3/cases/{case}/runs/{run}/code/deploy.sh" "$@"')
    lines.append('echo "######## family_jobs"; bash "$H/deploy_family_jobs.sh" "$@"')
    write(os.path.join(fj, "deploy_all.sh"), "\n".join(lines) + "\n", exe=True)
    print(f"wrote {len(runs)} runs + family_jobs")


if __name__ == "__main__":
    main()
