"""n2v2_names.py -- the ONE place for every number of the NN2 training v2 (spec experiments/S5_3d/spec/NN2_RETRAIN_V2_spec.md;
stdlib only).  PROVISIONAL marks a value the lead / Sanaa must confirm (measured gap, floor); every value is written into
every record's meta and every model manifest.  Amendments A1-A7 of the 9 Nov audit lead are in the spec."""
import os

# ---- A6: the data runs' rule preset is a config value (hfa arms <preset>_plain / <preset>_net exist for both)
PRESETS_ALLOWED = ("g10s", "g10")
PRESET = os.environ.get("N2V2_PRESET", "g10s")
if PRESET not in PRESETS_ALLOWED:
    raise ValueError("N2V2_PRESET=%r: one of %s" % (PRESET, PRESETS_ALLOWED))
ARM_PLAIN = PRESET + "_plain"
ARM_NET = PRESET + "_net"
# ---- A4: passes k = 1 .. the pass cap (rhem3 PASS_CAP 60), stratified by k band and time window
KMAX = 60
K_BANDS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 60))
# ---- C1 draw
N_WINDOWS = 6                        # time windows of [t0, T] per run (the draw's strata); thirds = window pairs
PER_WINDOW = {"out": 55, "in": 28}   # records per window and run (330 / 168 per run)
BAND_CAP_FACTOR = 1.5                # piece reservoir per (window, k band) = ceil(factor x PER_WINDOW / n bands)
ATT_CAP_W = 12                       # the attempt reservoir per window
MAX_ATT_SHARE = 0.10                 # A4: pieces >= 90 % of the records
ELIG_GATE = 0.2                      # A2 = rhem3 pass_gate: a candidate only where the net's gate is open, min(1, q) > 0.2
SHARE_RULE = "measured"              # 'measured' (gate-open attempt passes / all gate-open passes, this run) | a float
# ---- C2 / A1 / A3 targets
PIECE_TOL = 1e-13                    # A1: the piece's own map continued on a copy until |d| <= 1e-13 (1 + |u|)
PIECE_CAP = 500                      # passes of that continuation at most
STALL_WINDOW = 25                    # no halving of the best |d| in this many passes = stalled
STALL_ACCEPT = 1e-11                 # PROVISIONAL: a stalled continuation / NK whose best residual <= this is accepted
#                                      (flag 'stalled_accepted'); above it: no target (FD J.f noise: rejected pieces
#                                      stall at |D| / nu ~ 3e-11, c_stop.md)
TARGET_TOL_FD = 1e-12                # full step: NK on the step's own map (FD J.f, tight solves) to |G| <= tol (1 + |u|)
TARGET_MAXIT = 12                    # NK iterations (data.NK_MAXIT)
TARGET_EPS_REL = 1e-5                # central-difference step of the frozen-L NK (fallback / diagnostics only)
NOISE_FLOOR = 3e-11                  # PROVISIONAL: the FD-map noise floor of |d_k| / (1 + |u^P|) (lead sends the measured gap)
DROP_K = 10.0                        # PROVISIONAL: drop a candidate with |d_k| < DROP_K x NOISE_FLOOR x (1 + |u^P|)
ACC_GATE = 0.1                       # A1: flag (and do not train on) a record with |u* - u_acc| > ACC_GATE |u* - u_k - d_k|
EXACT_DIAG = 1.0                     # fraction of solves that also get v1's exact-J.f root (the diagnostic column)
RECORD_STATES = True                 # A1: u* (float64) and the record's L point (float32) stored per record
TARGET_COLUMNS = ("y_fd_tight", "y_fd", "y_exact")
TARGET_COLUMN = "y_fd_tight"         # the trained column: (u* - u_k - d_tight) / s (A3)
# ---- C3 net / recipe
ARCH = "dil2t_w8"
EPOCHS = 120
SEED = 0
# ---- C6 / A5 splits: train (fit) / select (early stopping, selection) / test_rung + test_both (reported only)
HOLDOUT_RUNGS = {"KHr_64": (80, 50, 33, 20), "TGVL_64": (65, 40, 25), "TGV16": (5,)}    # alternate N; TGV16 = dry toy
VAL_THIRD = 2
SPLITS = ("train", "select", "test_rung", "test_both")
FIT_SPLIT, STOP_SPLIT = "train", "select"
# ---- nets compared by the one EV function (C7); dirs come from the job environment (N2V2_COMPARE_NETS)
COMPARE_SHA = {"v1_out": "8395a6bb", "v1_in": "5426eafa", "netA": "66884ca4", "netB": "14ac168d"}
RULE_LABEL = "g7 + preset %s (rhem3.PRESETS['%s'])" % (PRESET, PRESET)
FORMAT = "n2v2-record-2"             # the record file format (features ready, three target columns, u*, L point)


def k_band(k):
    for i, (a, b) in enumerate(K_BANDS):
        if a <= int(k) <= b:
            return i
    return None
