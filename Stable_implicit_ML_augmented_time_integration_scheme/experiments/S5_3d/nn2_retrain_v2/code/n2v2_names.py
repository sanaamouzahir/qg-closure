"""n2v2_names.py -- the ONE place for every number of the NN2 training v2 (spec experiments/S5_3d/spec/NN2_RETRAIN_V2_spec.md;
stdlib only).  PROVISIONAL marks a value the lead / Sanaa must confirm (measured gap, floor); every value is written into
every record's meta and every model manifest.  Amendments A1-A7 of the 9 Nov audit lead are in the spec."""
import os

# ---- A6: the data runs' rule preset is a config value (hfa arms <preset>_plain / <preset>_net exist for g10s / g10)
# Sanaa 10 Nov ruling 2: g10p is an allowed DATA label (records of nn2_data_v3, rhem3.PRESETS['g10p']).  The label of a
# training run is READ FROM THE DATA (every meta.json under the records root, n2v2_data.data_inputs); N2V2_PRESET, when
# set, must equal it (refused on mismatch).  This generator (gen / floorprobe) has hfa arms only for GEN_PRESETS: the g10p
# records come from nn2_data_v3, never from this branch's generator.
PRESETS_ALLOWED = ("g10s", "g10", "g10p")
GEN_PRESETS = ("g10s", "g10")
PRESET = os.environ.get("N2V2_PRESET") or "g10s"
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
BAND_CAP_FACTOR = 0.5                # piece reservoir per (window, k band) = ceil(factor x PER_WINDOW): any 2 non-empty bands
#                                      can fill a window; window shortfalls go to other windows' pieces (review 4)
ATT_CAP_W = 12                       # the attempt reservoir per window
MAX_ATT_SHARE = 0.10                 # A4: pieces >= 90 % of the records; attempts <= 10 % of the DRAWN records (run cap)
ELIG_GATE = 0.2                      # A2 = rhem3 pass_gate: a candidate only where the net's gate is open, min(1, q) > 0.2
SHARE_RULE = "measured"              # 'measured' (gate-open attempt passes / all gate-open passes, this run) | a float
# ---- disk (review 6): MB per record (compressed npz, float32) and per running run's spool, for the free-space check
REC_MB = 45.0
SPOOL_MB_RUN = 40000.0
MEMMAP_MB_REC = 24.0                 # one memmap row: 19 field channels + 5 target channels, float32, 64^3
# ---- C2 / A1 / A3 targets (review 1: thresholds relative to the MEASURED floor of the piece map, task floorprobe)
FLOOR_DEFAULT = 3e-11                # used only when no floor probe exists for the case (recorded as 'default')
FLOOR_PROBE_PIECES = 20              # accepted fallback pieces continued per probe run
FLOOR_PROBE_PASSES = 120             # continuation passes per probed piece
TOL_FACTOR = 1.0                     # target converged when |d| / (1 + |u|) <= TOL_FACTOR x floor
ACCEPT_FACTOR = 3.0                  # a stalled continuation / NK accepted when its best residual <= ACCEPT_FACTOR x floor
DROP_K = 10.0                        # drop a candidate with |d_k| < DROP_K x floor x (1 + |u^P|)
PIECE_CAP = 200                      # continuation passes per target at most (review 1d)
STALL_WINDOW = 25                    # stalled = no new minimum of |d| in this many passes ...
STALL_RATE = 0.999                   # ... or the measured rate (median of the last 5 ratios) >= this (review 3)
TARGET_MAXIT = 12                    # full-step NK iterations (data.NK_MAXIT)
TARGET_EPS_REL = 1e-5                # central-difference step of frozen_nk (diagnostics only)
MIN_YIELD = 0.8                      # record-only gate: usable / quota per run below this -> WARN in the meta and the log
SANITY_FACTOR = 10.0                 # review 2 (record only): |u* - u_acc| <= SANITY_FACTOR x the piece's claimed final error
EXACT_DIAG = 1.0                     # fraction of solves that also get v1's exact-J.f root (the diagnostic column)
RECORD_STATES = True                 # A1: u* - u_k and Lpt - u_k (float32) stored per record (compressed npz)
TARGET_COLUMNS = ("y_fd_tight", "y_fd", "y_exact")
TARGET_COLUMN = "y_fd_tight"         # the trained column: (u* - u_k - d_tight) / s (A3)
# ---- C3 net / recipe
ARCH = "dil2t_w8"
EPOCHS = 120
SEED = 0
# ---- C6 / A5 splits: train (fit) / select (early stopping, selection) / test_rung + test_both (reported only)
HOLDOUT_RUNGS = {"KHr_64": (80, 50, 33, 20), "TGVL_64": (65, 40, 25), "TGV16": (5,)}
PROBE_RUNG = {"KHr_64": 100, "TGVL_64": 80, "TGV16": 6}                         # the floor probe's run per case    # alternate N; TGV16 = dry toy
VAL_THIRD = 2
SPLITS = ("train", "select", "test_rung", "test_both")
HEADLINE_TEST = "test_both"          # out of rung AND out of time; test_rung is secondary (same time windows as training)
FIT_SPLIT, STOP_SPLIT = "train", "select"
# ---- nets compared by the one EV function (C7); dirs come from the job environment (N2V2_COMPARE_NETS)
COMPARE_SHA = {"v1_out": "8395a6bb", "v1_in": "5426eafa", "netA": "66884ca4", "netB": "14ac168d"}
RULE_LABEL = "g7 + preset %s (rhem3.PRESETS['%s'])" % (PRESET, PRESET)
FORMAT = "n2v2-record-4"             # v2.1: q-free target columns (/ max|d_k|), sd, raw4_clean, clean-q scalars
# ---- v2.1 (Sanaa's approved list, 9 Nov; spec NN2_RETRAIN_V2p1)
# item 1: the target is ALWAYS normalised, never by q: y = (u* - u_k - d_k) / (sigma_f max|d_k|_f), per field;
# sigma_f = the rms of (u* - u_k - d_k) / max|d_k| over the TRAINING (fit) records only (one number per field);
# the manifest carries {'rule': 'dmax', 'sigma': [...]} and rhem3._nn2_corr applies s = sigma max|d_k| (the inverse)
TARGET_NORM_RULE = "dmax"
SIGMA_MIN = 1e-30                    # floor of a fitted sigma_f (a field whose target is identically 0)
# items 2-4: the CLEAN q = the gate secant of pass k only when passes k-1 and k ran under the SAME L (same L-refresh
# index); otherwise missing -> the record is not trained on and not scored (never the cross-L secant)
CLEAN_GATE = 0.2                     # item 4: trained only where the net's gate is open on the clean q, min(1, q) > 0.2
# item 5: drop records near the Picard floor: |d_k| / nu <= FLOOR_DROP_FACTOR x PICARD_FLOOR, nu = 1 + |u^P|
PICARD_FLOOR = 3e-10                 # the agreed plain floor |D| / nu <= 3e-10
FLOOR_DROP_FACTOR = 3.0              # declared: |c_k| >= ~0.25 x 9e-10 at q 0.2 keeps the label noise (target tol ~3e-11) <~ 15 %
# item 11: q bands (clean q) of the loss-share and score tables; the last band = divergent secants
Q_BANDS = ((0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 0.97), (0.97, 1.0), (1.0, float("inf")))
SCORED_SPLITS = ("test_both", "test_rung")   # item 10: the scores are on the test records only (select is never reported)
# ---- loss E (11 Nov, design nn2_target_rescale_design_20261111 option E; ONE change: the loss only).  Job input
# N2V2_LOSS = A (default: today's loss, bit for bit) | E.  Under E each record's field f is weighted by
#   kappa_f = 5N (w_f sigma_f max|d_f|)^2 / |d_k|_S^2   (w_f = the solver's production norm weight of the record's case)
# so the record loss = w_q |e - c|_S^2 / |d_k|_S^2 exactly.  Target, net, inputs, sigma, w_q and run time unchanged.
LOSS_MODES = ("A", "E")
LOSS_DEFAULT = "A"
LOSS_E_FORMULA = "w_q . |e - c|_S^2 / |d_k|_S^2"
LOSS_E_RULE = "scheme_rel_d"
ND_CHECK_RTOL = 1e-5                 # |d_k|_S from the record's own d vs the stored scalar nd (out-of-loop records)
SOLVER_NORM_FN = "integrators.scheme.rhem3._CountedProb"   # the production problem wrapper the weights were read from
SOLVER_W_RELDIFF_MAX = 1e-6          # the weights file's production vs least-squares agreement (hq_scheme's own rc-3 rule)


def q_band(q):
    """the index of the clean-q band (Q_BANDS: (lo, hi]), None outside (q <= 0.2 or missing)"""
    if q is None:
        return None
    q = float(q)
    for i, (a, b) in enumerate(Q_BANDS):
        if a < q <= b:
            return i
    return None


def q_band_label(i):
    a, b = Q_BANDS[i]
    return "q(%g,%s]" % (a, "inf" if b == float("inf") else "%g" % b)


def k_band(k):
    for i, (a, b) in enumerate(K_BANDS):
        if a <= int(k) <= b:
            return i
    return None
