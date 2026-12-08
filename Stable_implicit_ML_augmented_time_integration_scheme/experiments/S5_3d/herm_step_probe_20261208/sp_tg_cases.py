"""sp_tg_cases.py -- the Taylor-Green case table of the probe job (TRAINING_DATA_SPEC 8 Dec, sections 2b, 2c, 3b, 3c;
lead's orders of 8 Dec evening).  Pure python (no jax, no numpy): safe on the login node and in the pure tests.

Start state of every case = the STORED developed state of its census case at t0 ~ 1.2 (read only):
  2-D 0.2 / 0.317 / 0.8   big1/tg2_A_train (cases, ref_out, ref_work)        census: tg2_A_train/runs/herm_lock6
  2-D 0.4                 big1/tg2_B_val                                        census: tg2_B_val/runs/herm_lock6
  3-D 0.2 / 0.8 / 0.4     inloop1/cs16/run_1 (stage A' case_roots, bn_config_v2.json)   census: benign_v1/aprime_1
A new-law case (constant, kappa0 rho) runs on its matched kappa0 T^3 case's stored start state and setup record (same
label, same h_RK3, window and dt = W h / N), with the law swapped in memory (sp_tg_law).  DECLARED CHOICE: the state at
t0 is the kappa0 T^3 case's developed state (the flow is the same; only the conduction law changes at t0); this makes
"matched" exact at one state: rho(L_cond) at the start state is linear in the law's coefficient there.
Window: W h_RK3 of the case = 0.816 (tg2_phys.T_PHYS; the 3-D cases' window); dt = 0.816 / N."""
import os

SCR = "/orcd/scratch/orcd/010/sanaamz"
TG2_A = SCR + "/big1/tg2_A_train"
TG2_B = SCR + "/big1/tg2_B_val"
CS16 = SCR + "/inloop1/cs16/run_1"
APRIME = SCR + "/inloop1/benign_v1/aprime_1"
RUN_ROOT = SCR + "/herm_step_probe"
SPAN = 2000 * 4.0801502738578e-04                 # tg2_phys.T_PHYS = the 3-D TGV window (0.81603)
LADDER = (123, 130, 138, 147, 156, 165, 175, 184, 200, 220)
PRESENT2 = {0.2: (123, 130, 138, 147, 156, 165, 175, 184), 0.317: (123, 130, 138, 147, 156, 165, 175, 184, 200),
            0.8: (123, 130, 138, 147, 156, 165, 175, 184)}
PRESENT3 = {0.2: LADDER, 0.8: LADDER + (260,)}
SEL04 = LADDER                                   # 0.4: the census ladder of the selection case (2-D tg2_B_val, 3-D A')
LEVELS = (0.2, 0.8, 0.4)
NEWLAWS = ("const", "rho")


def tag(k):
    return repr(float(k)).replace(".", "p")


def label(dim, k):
    return ("TG2k%s_64" if dim == 2 else "TGVk%s_64") % tag(k)


def roots(dim, k):
    if dim == 2:
        r = TG2_B if float(k) == 0.4 else TG2_A
        return dict(LTJ_CASE_ROOT=r + "/cases", G10P_SRC_OUT=r + "/ref_out", G10P_SRC_WORK=r + "/ref_work")
    lab = label(3, k)
    return dict(LTJ_CASE_ROOT=CS16 + "/cases", G10P_SRC_OUT=CS16 + "/ref_out", G10P_SRC_WORK=CS16 + "/ref_work",
                HL_PRICE_TABLE=CS16 + "/tables/%s__main.json" % lab)


def census_dir(dim, k, N):
    """the stored census run of (dim, kappa0, N) (raw nof folder; read only)"""
    if dim == 2:
        r = TG2_B if float(k) == 0.4 else TG2_A
        return "%s/runs/herm_lock6/%s/N%04d/plain" % (r, label(2, k), int(N))
    return "%s/runs/herm_lock6/%s/N%04d/plain" % (APRIME, label(3, k), int(N))


def start_ladder(dim, k):
    if float(k) == 0.4:
        return SEL04
    return (PRESENT2 if dim == 2 else PRESENT3)[float(k)]


def case_id(dim, law, k):
    """probe case name: TG2_t3_k0p2_64 (3b) / TG2_const_m0p2_64 (constant, matched to kappa0 T^3 0.2) / TGV_rho_m0p4_64"""
    return "%s_%s_%s%s_64" % ("TG2" if dim == 2 else "TGV", law, "k" if law in ("orig", "t3") else "m", tag(k))


def cases():
    """[dict]: kind '3b' (present 2-D 0.2 / 0.317, up from N 123) or '3c' (new law, matched), in job order"""
    out = []
    for k in (0.2, 0.317):
        out.append(dict(id=case_id(2, "orig", k), kind="3b", dim=2, law="orig", level=k, label=label(2, k),
                        start=(123,), split="train", second_leg=(k == 0.2), prio=0))
    for dim in (2, 3):
        for k in LEVELS:
            for law in NEWLAWS:
                out.append(dict(id=case_id(dim, law, k), kind="3c", dim=dim, law=law, level=k, label=label(dim, k),
                                start=tuple(start_ladder(dim, k)), split="selection" if k == 0.4 else "train",
                                second_leg=(dim == 3 and law == "const" and k == 0.2), prio=2))
    return out


IDENTITY = ((2, 0.2, 123), (2, 0.317, 123), (3, 0.2, 220))   # census rungs rerun (record-only gate); the two 2-D ones are
#                                                           the 3b start runs themselves (their end states are needed)
MATCH = tuple((dim, k) for dim in (2, 3) for k in LEVELS)


def config_path(code_root, dim):
    if dim == 2:
        return os.path.join(code_root, "experiments/S5_3d/big1_tgv2d_20261203/tg2_config.json")
    return os.path.join(code_root, "experiments/S5_3d/nn2_inloop1/benign_v1/bn_config_v2.json")
