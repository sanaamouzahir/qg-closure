# Task S1 (Sonnet helper, mechanical only) — X4 numerics lane, 2026-10-15

Repo root: C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme
Lane: experiments/X4_hem_novelty/numerics/   (call it NUM)
Inputs (untrusted, downloaded): experiments/X4_hem_novelty/inputs/novelty/   (call it IN)

Do NOT edit, write or create anything inside IN. Do not write any code of your own beyond the shell
commands below. No ORCD/ssh, no launches, no deletions, no kills, no git commits.
Before each run check free RAM: powershell -c "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB"
(GB). Each script below needs < 300 MB. If free RAM < 0.5 GB wait 2 minutes and re-check.

1. sha256 of every file in IN (sha256sum). Compare with the sha256 lines in
   experiments/X4_hem_novelty/inputs/MANIFEST.md. Write NUM/out/S1_sha_check.txt (file, manifest sha, actual sha, MATCH/MISMATCH).
2. Copy IN to a fresh scratch dir: C:\Users\mouza\AppData\Local\Temp\claude\x4_inputs_copy\ (create it; it must be empty
   first). The scripts write numerators_exact.npy into their cwd, so we run them on the COPY, never in IN.
3. Run each of c1_stiff_limit.py, c3_strict.py, c4_error_and_stability.py, c5_start_and_varstep.py with
   `python -I -c "import sys,runpy; sys.path.insert(0, r'<COPYDIR>'); runpy.run_path(r'<COPYDIR>\<script>', run_name='__main__')"`
   with cwd = a separate empty dir C:\Users\mouza\AppData\Local\Temp\claude\x4_run_cwd\ (NOT the copy dir, NOT IN).
   Capture stdout+stderr to NUM/out/S1_<script stem>.log, and record exit code + wall time in NUM/out/S1_summary.md.
   (Note: c3_strict writes numerators_exact.npy to the cwd; that is expected; leave it in x4_run_cwd.)
   Do NOT run c6_nonlinear_1d.py or c2_pr_scaling.py.
4. In NUM/out/S1_summary.md add, for each script, whether its output matches the "smoke" excerpt quoted in
   MANIFEST.md (line by line for the lines present there; report any differing number verbatim).
5. When done write NUM/tasks/S1_DONE (one line: "done <time>"). Report back in <= 10 lines.
