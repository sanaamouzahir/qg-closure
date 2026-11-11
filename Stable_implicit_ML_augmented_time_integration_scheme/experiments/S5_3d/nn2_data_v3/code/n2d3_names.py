"""n2d3_names.py -- the ONE place for every number of the NN2 data v3 generation (spec experiments/S5_3d/spec/NN2_DATA_V3_spec.md).
stdlib only.  Every value is written into every step's DONE.json and every assembled meta.json."""

PRESET = "g10p"                      # the scheme the data comes from (rhem3.PRESETS['g10p'], spec G10_STOP_FIX_v3_TEST v1.1)
WINDOW = 2000                        # the window [t0, t0 + 2000 h_RK3] of run_ltj2's smooth-flux reference (both cases)
CASES = ("KHr_64", "TGVL_64")

# ---- Sanaa's three requirements (9 Nov)
BUDGET = 10                          # at most 10 useful passes per sampled time step
Q_LO, Q_HI = 0.4, 1.0                # a useful pass: clean q in [0.4, 1] ...
K_MIN = 2                            # ... counted from pass 2 (q of pass k = |D_k| / |D_(k-1)|, the rate of Psi)
# a pass whose |d_k| / nu is at or below the trainer's Picard-floor drop (v2.1 item 5: 3 x 3e-10) is NOT counted as useful
# (it would be dropped by the trainer's filter and waste a slot); declared, open choice in the spec
FLOOR_DROP = 3.0 * 3.0e-10          # RULING 3 (Sanaa 9 Nov night): KEEP this exclusion (|d_k| / nu <= 9e-10 not counted)
FULL_PICK = "even"                   # RULING 4 (Sanaa 9 Nov night): a full attempt with more than BUDGET useful passes
#                                      gives BUDGET of them EVENLY SPREAD over its useful passes (first and last kept),
#                                      not the first BUDGET
# RULING (Sanaa 11 Nov, SETTLED): with a net in the loop the useful-pass window [Q_LO, Q_HI] (k >= K_MIN) is evaluated on
# the GATE rate q_Phi = rhem3's uncapped gate secant q_gate (after a plain pass |d_k| / |D_(k-1)|, after a net pass
# |d_k + c_(k-1)| / |D_(k-1)|), NOT on the D-rate |D_k| / |D_(k-1)| the stop reads.  With the net off q_Phi = the plain
# rate |d_k| / |d_(k-1)| of the out-of-loop records: one population definition for both data sets.  The recording stop
# (the solve's first q > 1), the floor exclusion, the budget, the split and the label rule are unchanged (the scheme's).
SELECT_RATE_LOOP = "q_phi"
SELECT_RATE_OUT = "q (plain rate |d_k| / |d_(k-1)| = q_phi with no net)"

# ---- sampling (Sanaa 9 Nov, binding): COVER EVERY RUNG of the useful-iteration map and, per rung, every time step where
# ANY of the three old runs (MAP_RULES: old rule / smooth flux, new rule / smooth flux, old rule / production flux) had
# >= 1 useful pass (the UNION; useful_iter_map_per_step.csv, frozen into PLAN_CSV by n2d3.py makeplan).  Steps whose
# full attempt had useful passes in any of the three first, then the piece-only steps.  Step i of rung N starts at c = (3 + i) M h_RK3 (the old
# runs' ramp = 3 steps; verified from the map's step times), history at c - 2M, c - M, c.
RUNGS = {"KHr_64": (100, 80, 65, 50, 40, 33, 25, 20), "TGVL_64": (80, 65, 50, 40, 33, 25, 20)}
MAP_RULES = ("old rule, smooth flux", "new rule, smooth flux", "old rule, production flux")
MAP_RULE_MODEL = "new rule, smooth flux"      # the rule closest to g10p: its yields are the expected-record model
PLAN_CSV = "plan_map_steps.csv"      # in experiments/S5_3d/nn2_data_v3/plan/ (all 681 map steps + their map yields)
REDUCED_STRIDE = 2                   # the reduced fallback plan: every rung kept, every 2nd eligible step (even spread)
# RULING 1 (Sanaa 9 Nov night): the REDUCED set (404 steps) runs first; the full set only after Sanaa has looked at it.
# Default plan of every command = reduced; the job body refuses 'full' unless N2D3_FULL_APPROVED=1 is exported.
DEFAULT_WHICH = "reduced"
FULL_GUARD_ENV = "N2D3_FULL_APPROVED"
# RULING 5 (Sanaa 9 Nov night): held-out split ~ half of the records, split by WHOLE STEP (a step's records are never in
# two splits): the split is a property of the sampled step (its rung and the third of its start c), never of a record;
# assemble refuses a sample whose records name two splits.
SPLIT_UNIT = "step"
# held-out rungs / thirds = the v2.1 trainer's (n2v2_names.HOLDOUT_RUNGS, VAL_THIRD): the split is a LABEL of each record
HOLDOUT_RUNGS = {"KHr_64": (80, 50, 33, 20), "TGVL_64": (65, 40, 25)}
N_THIRDS = 3
N_WINDOWS = 6                        # the trainer's windows (third = window // 2)
VAL_THIRD = 2
# the pilot (8 steps, all with >= 1 useful pass in the map): per case a fine and a coarse rung, steps whose FULL attempt
# had useful passes and piece-only steps, middle / late window; each is also a step of the full plan (same sample id)
PILOT = {"KHr_64": ((100, (33, 71)), (40, (24,)), (20, (7,))), "TGVL_64": ((80, (37,)), (65, (31,)), (50, (22,)), (20, (7,)))}

# ---- targets: one per SOLVE (full attempt or piece), shared by all its recorded passes: u* = the fixed point of Psi
PICARD_TOL = 1e-12                   # converged / cut solves: the scheme's own Picard (L at the iterate every pass, FD J.f,
PICARD_CAP = 120                     # tight solves) continued to |d| / nu <= 1e-12, at most 120 passes
STALL_PASSES = 4                     # stalled: no new minimum of |d| / nu (by > 0.1 %) in 4 passes
STALL_ACCEPT = 1e-11                 # a stalled / capped continuation is accepted when its best |d| / nu <= 1e-11
DIVERGE_FACTOR = 10.0                # a continuation pass k >= 2 with |d| / nu > 10 x its best so far = diverged (-> Newton);
#                                      a q > 1 below that is the map's noise floor (the stall rule decides)
NEWTON_TOL = 1e-11                   # diverged solves: Newton-Krylov on u = Psi(u), L at u, J.f exact (v1 LOG D7)
NEWTON_JF = "exact"
NEWTON_START = "last_useful"         # RULING 6 (Sanaa 9 Nov night): Newton starts from the solve's LAST USEFUL ITERATE
#                                      (u_k of its last useful pass before the first q > 1: the smallest-residual iterate of
#                                      the contracting run), not the predictor (supersedes ruling c of 27 Oct here); no retry
# RULING 2 (Sanaa 9 Nov night): a Newton (exact-J.f) root is a label ONLY if the scheme's own FD-J.f map, continued from
# it, CONVERGES to |d| / nu <= PICARD_TOL = 1e-12 (status 'converged'; a stall accepted at 1e-11 is NOT enough);
# otherwise the solve's records are DROPPED and counted (no exact-J.f-only labels)
# RULING (Sanaa 10 Nov, supersedes ruling 2 above): NO polish requirement.  The pilot (job 28630019) kept 3 of 48 useful
# passes: the FD map stalls at ~1e-11 to 3e-11 and never polishes a Newton root to 1e-12.  Label of a Newton-routed solve:
#   polish CONVERGED (|d| / nu <= PICARD_TOL)  -> the polished root (route ...+fd_polish)
#   otherwise                                 -> the Newton ROOT itself (route ...+newton_root), never a partially
#                                                polished map iterate (a stall accepted at 1e-11 is NOT used)
#   Newton not converged (its own residual > NEWTON_TOL (1 + |u|))  -> no label, records dropped and counted
NEWTON_POLISH_REQUIRED = False
TARGET_COLUMN = "y_fd_tight"         # the trainer's column: (u* - u_k - d_tight) / max|d_k|  (d_tight = Psi(u_k) - u_k,
#                                      tight solves, L at u_k); y_fd = (u* - u_k - d_k) / max|d_k| kept beside it

# ---- records (the v2.1 trainer's loader: n2v2_data.iter_records / n2v2_train.usable_reason, format n2v2-record-4)
FORMAT = "n2v2-record-4"
FORMAT_V3 = "n2d3-record-1"
PHASE = "out"
KMAX = 60
K_BANDS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 60))
Q_STATUS = "clean: one map Psi (L re-formed at the iterate every pass, g10p); q = |D_k| / |D_(k-1)|, k >= 2"
SOLVE_FILE = True                    # per solve: u_n (full) / u0 (piece) and u*, float64, compressed (exact u_k recovery)

# ---- parallel workers on the one L40S (Sanaa 9 Nov): a shared queue of sample GROUPS (case, the stored 100 h_RK3 reference
# mark at or below the history start, chunks of <= GROUP_CHUNK samples in time order: ONE in-memory reference sweep per
# group), claimed by atomic rename, longest expected group first; P worker processes per job
GROUP_CHUNK = 8
GPU_TOTAL_GB = 46.0                  # L40S usable memory (the measured bytes_limit replaces it when the smoke reports one)
GPU_FILL = 0.82                      # fill 80-85 % of the GPU memory
PER_WORKER_FLOOR_GB = 5.5            # per-worker peak floor: Newton's Krylov basis 400 x 10.5 MB (64^3 x 5, float64) = 4.2 GB
#                                      + the working set ~1.3 GB, whatever the smoke measured
PEAK_MARGIN = 1.3                    # the smoke's measured peak x this
CONTEXT_GB = 0.6                     # CUDA context + XLA runtime per process (not in peak_bytes_in_use)
P_MAX = 8
# 10 Nov (reduced run 28640481): P sized by MEMORY over-subscribes the COMPUTE.  Measured target cost per GMRES iteration
# (the dominant work): P 4 (pilot 2) 0.43 s KH / 0.45 s TGV per worker -> ~9.1 it/s in total; P 6 (reduced) 0.93 / 0.88 s
# -> ~6.6 it/s in total (0.73 x).  P = min(memory P, P_THROUGHPUT); N2D3_P_OVERRIDE in the job env wins over this.
P_THROUGHPUT = 4
SHARED_SLOWDOWN = 0.25               # scaling assumption: each extra worker slows every worker by 25 % (64^3 kernels are
#                                      launch-bound; to be measured by the pilot)
# expected cost per sample (s, single worker) for the longest-first order: the rung's Newton wall per target solve
# (v1 job 28338129, per solve) x (1 + a full-attempt Newton when the map's full attempt had useful passes) + records
NEWTON_S = {("KHr_64", 100): 5.5, ("KHr_64", 80): 4.7, ("KHr_64", 65): 12.8, ("KHr_64", 50): 23.0, ("KHr_64", 40): 43.0,
            ("KHr_64", 33): 73.0, ("KHr_64", 25): 77.0, ("KHr_64", 20): 202.0, ("TGVL_64", 80): 6.4, ("TGVL_64", 65): 6.1,
            ("TGVL_64", 50): 8.9, ("TGVL_64", 40): 14.8, ("TGVL_64", 33): 23.0, ("TGVL_64", 25): 62.0, ("TGVL_64", 20): 70.0}

# ---- disk / cost planning (spec section 5; the pilot replaces them with measured values)
REC_MB = 34.0                        # one record (x19 + 2 target columns, float32, compressed) + its share of the solve file
MIN_FREE_GB = 30.0                   # a lane stops (rc 7) when the output file system has less free space than this
# the reference history is NOT cached: an in-memory sweep per rung (stored grid state every 100 h_RK3, then RK3 at h/4)
