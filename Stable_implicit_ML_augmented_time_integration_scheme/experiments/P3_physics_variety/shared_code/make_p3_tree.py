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
{{
  echo "mkdir -p $R {mk} && cd $R"
{body}
  echo '{sumcmd}'
}} > "$L/.deploy_payload.sh"
echo "local:"; (cd "$L" && {sumcmd})
if [ "${{1:-}}" = "--dry-run" ]; then echo "DRY RUN: guard passed for every payload file; payload built, nothing sent"; exit 0; fi
echo "remote:"
wsl.exe -e bash -c "ssh orcdw bash -s < '$(to_wsl_path "$L/.deploy_payload.sh")'"
"""


def run_deploy(case, run):
    remote = f"{REMOTE_P3}/cases/{case}/runs/{run}/code"
    body = """  for f in "$L"/*.py "$L"/*.slurm "$L"/PROVENANCE.txt; do
    guard "$f"; b=$(basename "$f"); echo "cat > $b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
  done
  for f in "$L"/../setup/case_*.json "$L"/../setup/numerical_setup.json; do
    guard "$f"; b=$(basename "$f"); echo "cat > ../setup/$b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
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


def build_run(fam, i, N, tgv, head, branch, slurm_fn):
    sp = P.spec(fam, i, t_end=P.t_end_for(fam, N))
    run = P.run_name(fam, N)
    rdir = os.path.join(P3, "cases", sp["case"], "runs", run)
    code = os.path.join(rdir, "code")
    os.makedirs(code, exist_ok=True)
    os.makedirs(os.path.join(rdir, "setup"), exist_ok=True)
    for f in SHARED + (["limiter_map.py"] if fam == "SLAB_pres" else []):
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
    a = ap.parse_args()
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
    guard "$f"; b=$(basename "$f"); echo "cat > $b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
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
