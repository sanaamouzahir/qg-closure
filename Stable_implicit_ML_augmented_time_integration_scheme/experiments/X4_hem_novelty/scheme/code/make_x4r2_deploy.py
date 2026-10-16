"""Write the X4R2 launch files (production-form rHEM2 round 1 + W-form cubic ceiling; E31 rulings 35 / 36) with the
sha256 of every file they deploy or check (L017):
    E31_lock_scheme/code/e31_job_x4r2.slurm     ONE job, NO successor, -t 3 h; gates: queue pinned (2 queues, each with
                                                its own sha and identity id), shas, module import (jax-free), preflight
                                                of every queue id on the deployed bytes, identity before any RHEMP cell
    E31_lock_scheme/code/payload_X4r2_round1.sh  deploy (write-if-absent, sha-verified) + login-node preflight + sbatch
    E31_lock_scheme/code/payload_X4r2_ceil.sh
Run AFTER every code / queue file is final:   python -I make_x4r2_deploy.py   (prints the table of shas)
Nothing is launched here.  The payloads are run by a Sonnet launcher, ONE bare command each, from the repo root:
    ORCD_LANE=R bash experiments/E27_order4_recovery/code/orcd_call.sh < experiments/E31_lock_scheme/code/payload_X4r2_round1.sh
"""
import base64
import gzip
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
X4C = "../../X4_hem_novelty/scheme/code"                       # relative to E31 code/ (the runner's directory)
X3P = "../../X3_numerics_lane/code/item1_heatpc/x3_heatpc.py"
IDV = {"10": "5.218646823913908e-09", "20": "5.344722958653048e-09", "30": "5.484508254404822e-09"}
QUEUES = {"queue_R_x4r2_round1.txt": {"id": "SMOKE__TGVm_64__x10__n72", "idq": "SMOKE|TGVm_64|x10|n72",
                                      "job": "e31_X4r2", "probe": "RHEMP|H1_128|x2600|ext", "payload": "payload_X4r2_round1.sh",
                                      "what": "production-form round 1 (ruling 35), 21 ids, est 1.8-2.6 GPU-h"},
          "queue_R_x4r2_ceil.txt": {"id": "SMOKE__TGVm_64__x10__n73", "idq": "SMOKE|TGVm_64|x10|n73",
                                    "job": "e31_X4r2c", "probe": "RHEMP|HOT_64|x2450|base", "payload": "payload_X4r2_ceil.sh",
                                    "what": "W-form cubic ceiling (ruling 36), 5 ids, est 0.4-0.8 GPU-h"}}
DEPLOY = ["e31_run_x4r2.py", X4C + "/x4_re31_v2.py", X4C + "/x4_rhem2_v2.py", "preflight_queue.py"]
PRECOND = {X3P: None, "gatecfg/config.json": None, "e31_run_x4r.py": None}   # already on ORCD: read back, checked


def sha(rel):
    with open(os.path.join(E31C, rel), "rb") as fh:
        b = fh.read()
    assert b"\r" not in b, ("CRLF in a deployed file", rel)
    return hashlib.sha256(b).hexdigest()


def b64gz(rel):
    with open(os.path.join(E31C, rel), "rb") as fh:
        return base64.b64encode(gzip.compress(fh.read(), mtime=0)).decode()


def job_script(sh):
    qcase = "\n".join('  %s) QSHA=%s; ID=%s;;' % (q, sh[q], c["id"]) for q, c in QUEUES.items())
    idj = "{" + ", ".join('"%s": "%s"' % kv for kv in IDV.items()) + "}"
    return """#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o /home/%%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/logs/%%x.%%j.log
# E31 X4R2: rHEM2(E3) W-form PRODUCTION FORM (ruling 35) round 1 / W-form cubic ceiling (ruling 36).  Written by
# X4_hem_novelty/scheme/code/make_x4r2_deploy.py (Opus code lane, 2026-10-16).  Submit FROM code/ via
# payload_X4r2_round1.sh or payload_X4r2_ceil.sh.  ONE job, NO successor, -t 3 h = the GPU-h cap per launch.
# Gates, each a STOP (no entry runs): (1) queue pinned to one of the two X4R2 queues; (2) sha256 of the runner, the two
# modules, x3_heatpc.py, preflight_queue.py and the queue; (3) the modules import on the compute node without jax and
# carry kind RHEMP / the 1.6 envelope; (4) PREFLIGHT of every queue id through the runner's real option path on these
# bytes (jax blocked); (5) identity gate after the identity entry, before any RHEMP cell.  A crashed / refused entry
# stops the job (no retry loop).  No entry starts after 9000 s.  No scancel / scontrol.
set -u
export E15_JOB_T0=$(date +%%s)
export E15_GUARD_S=9000
export E31_LANE=R
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E31=$D/experiments/E31_lock_scheme
PY=$D/env/bin/python
cd $E31/code
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  lane $E31_LANE  queue ${E31_QUEUE:-unset}"
case "${E31_QUEUE:-}" in
%(qcase)s
  *) echo "== STOP wrong queue"; exit 4;;
esac
chk() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
chk e31_run_x4r2.py %(run)s
chk %(x4c)s/x4_re31_v2.py %(re31)s
chk %(x4c)s/x4_rhem2_v2.py %(rhem)s
chk %(x3p)s %(x3)s
chk preflight_queue.py %(pre)s
chk "$E31_QUEUE" "$QSHA"
$PY -c "import sys; sys.path.insert(0, '%(x4c)s'); import x4_re31_v2 as m, x4_rhem2_v2 as r; assert m.KIND == 'RHEMP' and m.ACFL_MAX == 1.6 and r.PICARD_RATE == 0.5 and 'jax' not in sys.modules; print('== modules ok', m.__file__, r.__file__)" || { echo "== STOP x4_re31_v2 / x4_rhem2_v2 do not import jax-free"; exit 5; }
$PY preflight_queue.py --runner e31_run_x4r2.py --queue "$E31_QUEUE" --block-jax \\
  --expect %(x4c)s/x4_re31_v2.py=%(re31_16)s --expect %(x4c)s/x4_rhem2_v2.py=%(rhem_16)s \\
  || { echo "== PREFLIGHT STOP: a queue id is refused by the deployed runner; nothing run"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \\"gpu\\", d; print(\\"== GPU visible to JAX:\\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e31_run_x4r2.py e31_job_x4r2.slurm "$E31_QUEUE" %(x4c)s/x4_re31_v2.py %(x4c)s/x4_rhem2_v2.py %(x3p)s preflight_queue.py gatecfg/config.json
last=""
while true; do
  el=$(( $(date +%%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY e31_run_x4r2.py --next)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run (crashed or refused): stop this job"; break; fi
  case "$e" in SMOKE*) ;; *)
    $PY - "$E31/results/R/entries/$ID.json" <<'PYEOF' || { echo "== IDENTITY STOP: chain stopped before $e"; exit 5; }
import json, sys
want = %(idj)s
errs = json.load(open(sys.argv[1]))["row"]["errs"]
got = {k: repr(float(errs[k])) for k in want}
print("== identity", got)
sys.exit(0 if got == want else 1)
PYEOF
  esac
  echo "== entry $e  $(date)"; $PY e31_run_x4r2.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
echo "== remaining after: $($PY e31_run_x4r2.py --remaining)  $(date)"
exit 0
""" % {"qcase": qcase, "run": sh["e31_run_x4r2.py"], "x4c": X4C, "re31": sh[X4C + "/x4_re31_v2.py"],
       "rhem": sh[X4C + "/x4_rhem2_v2.py"], "x3p": X3P, "x3": sh[X3P], "pre": sh["preflight_queue.py"],
       "re31_16": sh[X4C + "/x4_re31_v2.py"][:16], "rhem_16": sh[X4C + "/x4_rhem2_v2.py"][:16], "idj": idj}


def payload(q, c, sh):
    files = DEPLOY + ["e31_job_x4r2.slurm", q]
    puts = "\n".join("put %s %s %s" % (f, sh[f], b64gz(f)) for f in files)
    rb = " ".join('%s $(sha256sum %s | cut -c1-16) (expected %s)' % (os.path.basename(p), p, sh[p][:16]) for p in PRECOND)
    pchk = "\n".join('[ "$(sha256sum %s | cut -d\' \' -f1)" = "%s" ] || { echo "PAYLOAD_ABORT precondition %s changed on ORCD"; exit 0; }'
                     % (p, sh[p], p) for p in PRECOND)
    return """# ORCD payload (lane R), X4R2 %(what)s: deploy (new versioned files only, write-if-absent, sha-verified) +
# login-node preflight (jax blocked) + submit job %(job)s (nice 200).  Written by make_x4r2_deploy.py (Opus code lane,
# 2026-10-16); NOT run by the Opus lane.  Run as ONE bare command from the repo root (Sonnet launcher):
#   ORCD_LANE=R bash experiments/E27_order4_recovery/code/orcd_call.sh < experiments/E31_lock_scheme/code/%(payload)s
# Budget: one job, no successor, -t 03:00:00 (hard cap 3 GPU-h).  Refuses while a job named %(job)s exists or when the
# identity id %(idq)s is already recorded.  The running round-1 chain (e31_run_x4r.py / x4_re31.py / x4_rhem2.py,
# jobs 26018473 / 26084743) is not touched: new file names only (L017).
set -u
cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/code || { echo "PAYLOAD_ABORT no code dir"; exit 0; }
echo "source readback: %(rb)s"
%(pchk)s
if squeue -u $USER -h -o "%%j" | grep -qx -e %(job)s; then echo "PAYLOAD_ABORT a %(job)s job exists (nothing written):"; squeue -u $USER -o "%%i %%j %%T %%r" | grep -e %(job)s; exit 0; fi
[ -e ../results/R/entries/%(id)s.json ] && { echo "PAYLOAD_ABORT identity %(idq)s already recorded"; exit 0; }
put() { local f=$1 want=$2 b64=$3 got; if [ -e "$f" ]; then echo "exists (not overwritten): $f"; else echo "$b64" | base64 -d | gunzip > "$f.tmp" && mv "$f.tmp" "$f"; fi; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "PAYLOAD_ABORT $f sha $got != $want: not submitted"; exit 0; }; echo "sha ok $f"; }
%(puts)s
chmod +x e31_job_x4r2.slurm
echo "preflight on the deployed bytes (login node, jax blocked; 2 ids inside the 60 s call; the job runs every id on the compute node):"
~/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python preflight_queue.py --runner e31_run_x4r2.py --ids "%(idq)s" "%(probe)s" --block-jax --timeout 40 --expect %(x4c)s/x4_re31_v2.py=%(re31_16)s --expect %(x4c)s/x4_rhem2_v2.py=%(rhem_16)s > /tmp/x4r2_pre_$$.txt 2>&1; rc=$?; grep -E "PASS|FAIL" /tmp/x4r2_pre_$$.txt | grep -v modules; rm -f /tmp/x4r2_pre_$$.txt
[ "$rc" = "0" ] || { echo "PAYLOAD_ABORT preflight rc $rc: not submitted"; exit 0; }
JID=$(sbatch --parsable -J %(job)s -p mit_normal_gpu --nice=200 --export=ALL,E31_LANE=R,E31_QUEUE=%(q)s e31_job_x4r2.slurm) && echo "SUBMITTED %(job)s $JID" && echo "$JID %(job)s gen 1 $(date)" >> ../results/R/JOBS
squeue -u $USER -n %(job)s -o "%%i %%j %%T %%r %%y"
""" % {"what": c["what"], "job": c["job"], "payload": c["payload"], "idq": c["idq"], "id": c["id"], "rb": rb,
       "pchk": pchk, "puts": puts, "probe": c["probe"], "q": q, "x4c": X4C,
       "re31_16": sh[X4C + "/x4_re31_v2.py"][:16], "rhem_16": sh[X4C + "/x4_rhem2_v2.py"][:16]}


def main():
    sh = {f: sha(f) for f in DEPLOY + list(PRECOND) + list(QUEUES)}
    js = job_script(sh)
    with open(os.path.join(E31C, "e31_job_x4r2.slurm"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(js)
    sh["e31_job_x4r2.slurm"] = sha("e31_job_x4r2.slurm")
    for q, c in QUEUES.items():
        txt = payload(q, c, sh)
        with open(os.path.join(E31C, c["payload"]), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(txt)
        sh[c["payload"]] = sha(c["payload"])
    for k in sorted(sh):
        print("%s  %s" % (sh[k], k))
    return 0


if __name__ == "__main__":
    sys.exit(main())
