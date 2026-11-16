"""hl_cases.py -- run table and schedules of the HERMES-long campaign (spec REPRO_3D_HERMES_truth_long_spec.md v1,
sha256 50d0207c..., with Sanaa's ruling of 16 Nov: OUR HERMES operator = the truth campaign's grid_study operator
(ARK3, heat implicit via GMRES, linear upwind-5, smooth Rusanov flux with d frozen), constant dt per grid that divides
the output spacing and is <= the truth's window dt at that grid; time reference = the same grid at dt/4; rule 2 is
information only).  Pure Python (no jax).

The truth window dt at N comes from grid_study.schedule(case, N, 1.0)["dt_win"] (the truth code, imported read only);
dt_N = dt_out / ceil(dt_out / dt_win), so every output time t_k = k dt_out is hit exactly from t = 0.
"""
import math

TGV_L = 1.0 / (2.0 * math.pi)
TGV_V0 = 0.35
TGV_RHO0 = 1.0
TGV_TC = TGV_L / TGV_V0                       # t* = t / TGV_TC
DT_STAR_OUT = 0.01                            # TGV scalars every dt* = 0.01
KH_DT_OUT = 0.01
T_STAR_END_DEFAULT = 20.0                     # Sanaa: end times being confirmed; parameters (env HL_TGV_TSTAR_END,
KH_T_END_DEFAULT = 5.0                        #   HL_KH_T_END)
TRUTH_WINDOW_END = {"TGV": 2.016032557, "KH": 2.367274944}   # grid_study.CASES[...]["T"] (rule 2, information)

RUNS = {
    "HT1": dict(case="TGV", N=256, dt_div=1),
    "HT2": dict(case="TGV", N=128, dt_div=1),
    "HT3": dict(case="TGV", N=64, dt_div=1),
    "HT4": dict(case="TGV", N=128, dt_div=4),      # time reference (replaces the spec's CFL 0.25 run; ruling)
    "HK1": dict(case="KH", N=256, dt_div=1),
    "HK2": dict(case="KH", N=128, dt_div=1),
    "HK3": dict(case="KH", N=64, dt_div=1),
    "HK4": dict(case="KH", N=128, dt_div=4),
}
JOB_A = ("HT1", "HK1")
JOB_B = ("HT4", "HK4", "HT2", "HK2", "HT3", "HK3")
PLANE_RUNS = ("HT1", "HT2")
# truth-campaign recorder samples (grid_study scalars.json / spectra.npz incl. rec_fields Tier 3): every 10 outputs
# (TGV dt* = 0.1, 201 samples) and every 5 outputs (KH dt = 0.05, 101 samples); rec_steps Tier 1/2 every step
SAMPLE_EVERY = {"TGV": 10, "KH": 5}
SF_RUNS = ("HK1", "HK2")


def end_time(case, env=None):
    import os
    env = os.environ if env is None else env
    if case == "TGV":
        return float(env.get("HL_TGV_TSTAR_END", T_STAR_END_DEFAULT)) * TGV_TC
    return float(env.get("HL_KH_T_END", KH_T_END_DEFAULT))


def dt_out(case):
    return DT_STAR_OUT * TGV_TC if case == "TGV" else KH_DT_OUT


def step_plan(rid, dt_win, env=None):
    """(dt, m, K, n_steps): dt = dt_out/(m * dt_div), m = ceil(dt_out/dt_win); K outputs after t = 0"""
    r = RUNS[rid]
    do = dt_out(r["case"])
    m = int(math.ceil(do / dt_win - 1e-12))
    sub = m * int(r["dt_div"])
    K = int(round(end_time(r["case"], env) / do))
    return dict(dt=do / sub, steps_per_output=sub, m_production=m, K=K, n_steps=K * sub, dt_out=do,
                dt_truth_window=dt_win, dt_over_truth=(do / sub) / dt_win)


def tkey(x):
    s = ("%.2f" % x).rstrip("0")
    if s.endswith("."):
        s += "0"
    return "t" + s.replace(".", "p")


def schedule(rid, env=None):
    """{k: set(event)} on the output grid k = 0..K (k counts dt_out; TGV in t* = 0.01 units, KH in t = 0.01)"""
    r = RUNS[rid]
    case = r["case"]
    K = int(round(end_time(case, env) / dt_out(case)))
    ev = {k: {"scalars"} for k in range(K + 1)}

    def add(xs, name):
        for x in xs:
            k = int(round(x / 0.01))
            if k <= K:
                ev[k].add(name)
    for k in range(0, K + 1, SAMPLE_EVERY[case]):
        ev[k].add("truth_sample")
    ev[K].add("truth_sample")
    if case == "TGV":                                       # x = t*
        add([0.5 * i for i in range(41)], "spectra")        # t* = 0, 0.5, .., 20 (3, 7, 9, 10 included)
        add([float(i) for i in range(21)], "snap64")
        if rid in PLANE_RUNS:
            add([3.0], "plane_y_fig12")
            add([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], "plane_y_theta")
            add([0.0, 1.0, 2.0, 3.0, 4.0], "plane_x")
            add([2.2, 2.5], "line_x")
    else:
        halves = [0.5 * i for i in range(11)]
        add(halves, "spectra")
        add(halves, "fields")
        add(halves, "snap64")
        add([2.37, 5.0], "spectra_transverse")
        if rid in SF_RUNS:
            add([5.0], "sf")
    return ev
