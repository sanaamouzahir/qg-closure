# ORCD payload (stdin of orcd_call.sh, lane R): deploy the two X4 queue files and submit e31_X4heat + e31_X4p9 after the
# X3/X4 chains (Sanaa approval 2026-10-15 ~19:35).  Data-only heredocs (no code).  Aborts before any sbatch on any mismatch.
set -u
C=~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/code
X4=~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X4_hem_novelty/scheme
cd "$C" || { echo "ABORT: no $C"; exit 1; }
fail=0
chk(){ s=$(sha256sum "$1" 2>/dev/null | cut -d' ' -f1); if [ "$s" = "$2" ]; then echo "SHA OK  $1"; else echo "SHA BAD $1 got=${s:-missing} want=$2"; fail=1; fi; }
# (1) code already deployed at 18:00 (must be unchanged)
chk e31_run_x3.py 151f52a4621917a3079148b518e9149f6d180eb9fa30a5225bff98e254250983
chk e31_job_x3.slurm a9b2c156c15d5ee707c8adec3b996868a8867f16f8576b8efd22e5389148e7f8
chk "$X4/code/x4s_switch.py" 37a738108093e9378e04bebf8d8008ecdda4714203463ddee7bab6162a315ba9
chk "$X4/code/x4s_p9.py" 6bd76062eb3a5a15b8b7a8967cf3a8c43c073576acd7ede00ab7ea725cc2c6f3
chk "$X4/sets/numerics_lf/rHEM2_estimator_EWomega_v1.json" 8bf0a18857aacaea666fb6029b8014ec47c13f16f5618740619569427b2c3448
chk e31_run.py dfcedb819ab38ef4d8fff9d9e7a01f09dce8960e88a1ea7e5fc6b8769d8dd991
[ $fail -eq 0 ] || { echo "ABORT: deployed code differs; nothing written, nothing submitted"; exit 2; }
# (2) queue files: written to .new, sha-gated, then moved; an existing file with another sha is never overwritten
put(){ f=$1; want=$2; if [ -e "$f" ]; then s=$(sha256sum "$f" | cut -d' ' -f1); [ "$s" = "$want" ] && { echo "EXISTS OK $f"; rm -f "$f.new"; return 0; }; echo "ABORT: $f exists with sha $s"; exit 3; fi
  s=$(sha256sum "$f.new" | cut -d' ' -f1); [ "$s" = "$want" ] || { echo "ABORT: $f.new sha $s != $want"; rm -f "$f.new"; exit 4; }; mv "$f.new" "$f"; echo "DEPLOY OK $f $s"; }
cat > queue_R_x4_embest_dedup.txt.new <<'X4HEAT_EOF'
# X4 queue (tag X4heat): strong-heater embedded-estimator ladders, DEDUPLICATED copy of queue_R_x4_embest.txt (f2e997a3, not edited).
# Approved by Sanaa 2026-10-15 ~19:35 ("this cna go after the currently running ones - the strong-heater estimator ladders and the Taylor-Green P9 queue").
# Dedupe: removed every id present in queue_R_x3_e1sweep.txt (0162e947, already submitted as job 26002024): 32 ids (all +e1f1/+e1f03/+e1f001/+e1f0001).
#   The removed list is in E31 LOG ([X4heat/X4p9 READY 2026-10-15 ~19:50]). Kept: 21 ids = fresh identity n37 + 2 GPU self-checks + 9 embnd + 9 embest.
# ONE CHANGE PER ARM vs the recorded base+e36 / ext+e36 cell of the same rung (switch +embnd or +embest); no combinations.
# (0) switch-off identity, FRESH id n37 (unused anywhere): MUST read 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09 at units 10/20/30, else STOP.
# (1) GPU self-checks of the new switches (legacy refs, 3 intervals): must complete, f-law held on every step.
# GPU-h (L40S): ~4.64 = embnd 2.05 + embest 2.48 (source header: 1.65x / 2.0x of the 9 recorded rung walls, 4463 s) + identity 26 s + self-checks ~14 s + start-up 360 s.
#   Check: source 9.94 = this 4.64 + the X3 part 5.3 removed.
# Launch (after X3/X4 jobs; versioned runner): sbatch -J e31_X4heat -p mit_normal_gpu --nice=200 --dependency=afterany:26002022:26002023:26002024:26002025 --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_x4_embest_dedup.txt,E31_NICE=200 e31_job_x3.slurm
SMOKE|TGVm_64|x10|n37
SMOKE|H1_128|x50|n3+e36+embnd
SMOKE|H1_128|x50|n3+e36+embest
OURS|H1_128|x450|base+e36+embnd
OURS|H1_128|x90|base+e36+embnd
OURS|H1_128|x1000|ext+e36+embnd
OURS|H1_128|x1500|ext+e36+embnd
OURS|H1_128|x2250|ext+e36+embnd
OURS|H1_128|x2600|ext+e36+embnd
OURS|H1_128|x50|base+e36+embnd
OURS|H1_128|x20|base+e36+embnd
OURS|H1_128|x10|base+e36+embnd
OURS|H1_128|x450|base+e36+embest
OURS|H1_128|x90|base+e36+embest
OURS|H1_128|x1000|ext+e36+embest
OURS|H1_128|x1500|ext+e36+embest
OURS|H1_128|x2250|ext+e36+embest
OURS|H1_128|x2600|ext+e36+embest
OURS|H1_128|x50|base+e36+embest
OURS|H1_128|x20|base+e36+embest
OURS|H1_128|x10|base+e36+embest
X4HEAT_EOF
put queue_R_x4_embest_dedup.txt ddc6e387cc683bb26c0e8e7b2f1ebda38369939b7be86dd967551989624458ac
cat > queue_R_x4_tgv.txt.new <<'X4P9_EOF'
# X4 queue (tag X4tg): Taylor-Green 64^3, extended window 600 units: P9 (inner-GMRES preconditioner, +p9pc 10 inner its, +p9pc20 20 inner its) and P10 predictor (+hpred) vs control.
# PREPARED NOT LAUNCHED.  Id count: 19.
# ONE CHANGE PER ARM vs the control OURS|TGVL_64|x<M>|ext+e36; no combinations.
# P9 is a preconditioner only: compare outer GCRO vectors per step, inner iterations (rec p9), tangents (n_tan + p9.n_tan) and wall; the end-state error must equal the control's to the solve tolerance.
# (0) switch-off identity, FRESH id n38: MUST read 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09 at units 10/20/30, else STOP.
# (1) GPU self-checks of the new switches (legacy refs, 3 intervals): must complete, f-law held on every step.
# GPU-h (L40S): 3.50.  Basis: recorded OURS|TGVL_64|x98|ext+e36 wall 394 s / 6 intervals = 65.7 s per interval; control walls for x100/x120/x150/x200 are NOT recorded as ok
#   (x120 ext+e36 is recorded failed_step, 281 s), so control = 65.7 s x intervals (6/5/4/3) = 394/328/263/197 s; arms = control x (1 + 3 + 5 + 1)
#   (p9pc 3x, p9pc20 5x: inner tangents; hpred 1x); identity 26 s; 2 self-checks = 2 x 3/6 x x100 control; 360 s start-up.
# Launch:
#   sbatch -J e31_X4tg -p mit_normal_gpu --nice=200 --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_x4_tgv.txt,E31_NICE=200 e31_job.slurm
SMOKE|TGVm_64|x10|n38
SMOKE|TGVL_64|x100|n3+e36+p9pc
SMOKE|TGVL_64|x100|n3+e36+hpred
OURS|TGVL_64|x100|ext+e36
OURS|TGVL_64|x100|ext+e36+p9pc
OURS|TGVL_64|x100|ext+e36+p9pc20
OURS|TGVL_64|x100|ext+e36+hpred
OURS|TGVL_64|x120|ext+e36   # recorded
OURS|TGVL_64|x120|ext+e36+p9pc
OURS|TGVL_64|x120|ext+e36+p9pc20
OURS|TGVL_64|x120|ext+e36+hpred
OURS|TGVL_64|x150|ext+e36
OURS|TGVL_64|x150|ext+e36+p9pc
OURS|TGVL_64|x150|ext+e36+p9pc20
OURS|TGVL_64|x150|ext+e36+hpred
OURS|TGVL_64|x200|ext+e36
OURS|TGVL_64|x200|ext+e36+p9pc
OURS|TGVL_64|x200|ext+e36+p9pc20
OURS|TGVL_64|x200|ext+e36+hpred
X4P9_EOF
put queue_R_x4_tgv.txt 7a73c17040fc4d78efc3749aada67cef27d668b795cd72febb9d7a9c759dd251
# (3) no double submit
for n in e31_X4heat e31_X4p9; do [ -n "$(squeue -u $USER -h -n $n)" ] && { echo "ABORT: $n already in squeue"; exit 5; }; done
# (4) dependency = afterany on the X3/X4 jobs 26002022:26002023:26002024:26002025 still known to squeue, plus any live
#     successor generation of those chains (same job names); purged finished ids would make sbatch refuse the flag.
DEP=$( { for j in 26002022 26002023 26002024 26002025; do squeue -h -j $j -o %i 2>/dev/null; done; squeue -u $USER -h -o '%i %j' | awk '$2=="e31_X3pc"||$2=="e31_X4hot"||$2=="e31_X3e1"||$2=="e31dhx3"{print $1}'; } | sort -u | paste -sd: )
echo "DEP afterany:${DEP:-none}"
DF=${DEP:+--dependency=afterany:$DEP}
squeue -u $USER -h -o '%i %j %T %r' | head -40
j1=$(sbatch --parsable -J e31_X4heat -p mit_normal_gpu --nice=200 $DF --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_x4_embest_dedup.txt,E31_NICE=200 e31_job_x3.slurm) || { echo "ABORT: sbatch X4heat failed"; exit 6; }
echo "SUBMITTED e31_X4heat $j1"; echo "$j1 e31_X4heat gen 1 $(date)" >> ../results/R/JOBS
j2=$(sbatch --parsable -J e31_X4p9 -p mit_normal_gpu --nice=200 $DF --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_x4_tgv.txt,E31_NICE=200 e31_job_x3.slurm) || { echo "ABORT: sbatch X4p9 failed"; exit 7; }
echo "SUBMITTED e31_X4p9 $j2"; echo "$j2 e31_X4p9 gen 1 $(date)" >> ../results/R/JOBS
squeue -u $USER -h -o '%i %j %T %r' | grep -E "e31_X4heat|e31_X4p9"
