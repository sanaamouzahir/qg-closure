"""P3: dry check of run_chain's killed-segment recovery on a COPY of a chain's state (CPU; imports run_chain, no device use).
Copies <run>/setup/chain_state.json and <run>/tables/steps_seg*.csv into a fresh ~/scratch/stitch_<job>/{setup,tables},
applies the same recovery as run_chain.main (mark the running segment killed, re-stitch), and checks that the stitched
log contains exactly one row whose t equals the stored time of the LAST h5 (the restart point run_chain will use), that
step numbers are consecutive from 1, and reports the recovered t_last.  Nothing under the run is written.
Usage (cwd = <run>/code): python stitch_check.py
"""
import glob, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import run_chain as RC   # noqa: E402

job = os.environ.get("SLURM_JOB_ID", "local")
S = os.path.join(os.path.expanduser("~"), "scratch", f"stitch_{job}")
os.makedirs(os.path.join(S, "setup")); os.makedirs(os.path.join(S, "tables"))
shutil.copy2(os.path.join(RUN, "setup", "chain_state.json"), os.path.join(S, "setup"))
for f in glob.glob(os.path.join(RUN, "tables", "steps_seg*.csv")):
    shutil.copy2(f, os.path.join(S, "tables"))
state = json.load(open(os.path.join(S, "setup", "chain_state.json")))
if state["segments"] and state["segments"][-1]["status"] == "running":
    state["segments"][-1]["status"] = "killed_no_record (copy)"
rows, walls = RC.stitch(S, state)
h5s = RC.all_h5(RUN)                                   # read-only: the real h5 (on POOL through the symlink)
t_r = h5s[-1][0] if h5s else None
seam = [r for r in rows if r[1] == t_r]
steps_ok = [r[0] for r in rows] == list(range(1, len(rows) + 1))
print(f"== STITCH rows={len(rows)} t_last={rows[-1][1] if rows else None} last_h5_t={t_r!r} "
      f"seam_rows={len(seam)} steps_consecutive={steps_ok} walls={len(walls)}", flush=True)
ok = len(seam) == 1 and steps_ok
print(f"== STITCH_CHECK {'PASS' if ok else 'FAIL'} (scratch copy {S})", flush=True)
sys.exit(0 if ok else 1)
