"""p2d.schema -- the Part II tables, defined ONCE here (spec Section 6 was not provided: the columns below are derived
from the spec text, Section 2.1 and the protocols; swap them for Section 6 by giving schema.override_file in the
config, a JSON {table: [[column, type, nullable], ...]} that REPLACES a table's definition; every writer and the
validator read the definitions through tables(cfg)).

Types: str | int | float | bool.  Writing (spec 2.2): float '%.10e' (inf written 'inf' as P15 asks; NaN is refused:
a missing value is NA), bool 'True' / 'False', NA = empty field.  Columns whose name holds '{field}' are expanded per
solver field at write time (field names come from the solver code, ml3d.g7.features.FIELDS, through the caller).

Raw data only (spec 2): no table holds a fit, a rate over tolerance, a share, lambda_max or a profile; the one derived
quantity is equal_error.C (P10, Pareto lower envelope ruling of 17 Nov)."""
import csv
import json
import math
import os

S, I, F, B = "str", "int", "float", "bool"
TYPES = (S, I, F, B)

# column: (name, type, nullable)
_ID = [("campaign", S, False), ("run_id", S, False), ("case", S, False), ("grid_n", I, False), ("variant", S, False)]

TABLES = {
    # one row per run (P1, P8, P10, P11; converted runs carry source = converted:<path>)
    "runs": _ID + [
        ("method", S, False), ("rule", S, True), ("stop_mode", S, True), ("start", S, True),
        ("N", I, False), ("dt", F, True), ("dt_over_h_rk3", F, True), ("T_window_h_rk3", F, True),
        ("L_update", S, True), ("predictor", S, True), ("error_estimate", S, True), ("piece_net", S, True),
        ("code_commit", S, True), ("net_ckpt", S, True), ("net_sha256", S, True),
        ("price_table", S, True), ("price_table_sha256", S, True), ("net_price_feq", F, True),
        ("completed", B, False), ("status", S, True), ("n_steps", I, True), ("n_full_attempted", I, True),
        ("n_full_accepted", I, True), ("n_rejected", I, True), ("n_pieces", I, True), ("n_pieces_rejected", I, True),
        ("net_calls", I, True), ("C_total", F, True), ("C_gated_total", F, True), ("eps_T_scheme", F, True),
        ("eps_T_rel", F, True), ("seed", I, True), ("job_id", S, True), ("source", S, False)],
    # one row per macro step of a run (P1, P8)
    "steps": _ID + [
        ("step", I, False), ("t_from", F, False), ("t", F, True), ("dt", F, False), ("fell_back", B, False),
        ("n_full_attempted", I, False), ("n_full_accepted", I, False), ("n_full_rejected", I, False),
        ("npass_full", I, False), ("n_pieces", I, False), ("n_pieces_rejected", I, False), ("npass_pieces", I, False),
        ("depth_max", I, True), ("net_calls", I, True), ("stop_kind", S, True), ("C_step", F, True),
        ("C_gated", F, True), ("q_reject", F, True), ("cos_reject", F, True), ("in_sdiag", B, True),
        ("acoustic_cfl", F, True), ("source", S, False)],
    # one row per full attempt: reference (shadow False) and same-state shadow attempts (P2-P5, P8, P12)
    "attempts": _ID + [
        ("rule", S, False), ("stop_mode", S, False), ("eps_min", F, True), ("shadow", B, False), ("step", I, False),
        ("attempt_id", S, False), ("t_from", F, False), ("dt", F, False), ("nu_n", F, False), ("eps_n", F, False),
        ("accepted", B, False), ("reason", S, True), ("npass", I, False), ("n_gated", I, True), ("n_corr", I, True),
        ("C_attempt", F, True), ("C_gated", F, True), ("q_ref_reject", F, True), ("cos_ref_reject", F, True),
        ("d_over_D_acc", F, True), ("ustar_newton_it", I, True), ("ustar_res_S", F, True), ("eps0_2", F, True),
        ("eps0_S", F, True), ("efinal_2", F, True), ("du_herm_S", F, True), ("du_halves_S", F, True),
        ("theta_e_n", F, True), ("replay_identical", B, True), ("source", S, False)],
    # one row per iteration of every attempt and piece (P1 HERM reference; every shadow attempt)
    "passes": _ID + [
        ("rule", S, False), ("shadow", B, False), ("step", I, False), ("attempt_id", S, False), ("piece", S, False),
        ("depth", I, False), ("h_over_dt", F, False), ("k", I, False), ("nu", F, False), ("d_S", F, False),
        ("D_S", F, False), ("c_S", F, False), ("q_gate", F, True), ("rho", F, True), ("h_gain", F, True),
        ("cos_d_dprev", F, True), ("gate_open", B, True), ("corr_on", B, False), ("act", S, True), ("test", S, True),
        ("omega", F, True), ("aa_cols", I, True), ("aa_cond", F, True), ("e_2", F, True), ("e_S", F, True),
        ("C_pass", F, True), ("source", S, False)],
    # one row per Fourier shell per iteration (P6): E(s) of e = u^(k) - u*, d_k, c_k
    "shells": _ID + [
        ("step", I, False), ("attempt_id", S, False), ("k", I, False), ("s", I, False), ("E_e", F, True),
        ("E_d", F, False), ("E_c", F, False), ("source", S, False)],
    # one row per singular value of the update history at a HERM rejection (P7)
    "svd": _ID + [
        ("step", I, False), ("attempt_id", S, False), ("k_reject", I, False), ("m", I, False), ("index", I, False),
        ("sigma", F, False), ("source", S, False)],
    # one row per (case, variant, eps*, norm) (P10); C NA <=> rule extrap_none
    "equal_error": [("campaign", S, False), ("case", S, False), ("family", S, False), ("variant", S, False),
                    ("net_ckpt", S, True), ("norm", S, False), ("eps_target", F, False), ("C", F, True),
                    ("rule", S, False), ("N_point", I, True), ("N_next", I, True), ("eps_point", F, True),
                    ("eps_next", F, True), ("all_runs_below_target", B, False), ("C_bracket_superseded", F, True),
                    ("rule_bracket_superseded", S, False), ("n_runs", I, False), ("source", S, False)],
    # P12 (only when a deployed NN1 exists)
    "nn1": _ID + [
        ("step", I, False), ("acoustic_cfl", F, False), ("q1", F, True), ("eps0_pred", F, False),
        ("eps0_nn1", F, False), ("it_pred", I, False), ("it_nn1", I, False), ("accepted_pred", B, False),
        ("accepted_nn1", B, False),
        ("band_pred_ge1e6", I, False), ("band_pred_1e4_1e6", I, False), ("band_pred_1e2_1e4", I, False),
        ("band_pred_1_1e2", I, False), ("band_nn1_ge1e6", I, False), ("band_nn1_1e4_1e6", I, False),
        ("band_nn1_1e2_1e4", I, False), ("band_nn1_1_1e2", I, False), ("source", S, False)],
    # P13: one row per stored NN2 record
    "record_stats": [("record_set", S, False), ("record_id", S, False), ("case", S, True), ("k", I, False),
                     ("piece", S, False), ("dt_ratio", F, False), ("q_in", F, True), ("rms_x[{field}]", F, False),
                     ("kurt_x[{field}]", F, True), ("prev_ratio", F, True), ("source", S, False)],
    # P14
    "training_cost": [("row_kind", S, False), ("name", S, False), ("round", S, True), ("n_epochs", I, True),
                      ("n_records", I, True), ("c_fb", F, True), ("C", F, True), ("price_table", S, True),
                      ("source", S, False)],
    # P15
    "checkpoints": [("round", S, False), ("variant", S, False), ("ckpt", S, False), ("epoch_done", I, True),
                    ("L_E", F, True), ("L_E_projected", F, True), ("S_theta", F, True), ("selected", B, False),
                    ("net_sha256", S, True), ("source", S, False)],
    # P16
    "divergence": [("campaign", S, False), ("kind", S, False), ("case", S, False), ("grid_n", I, False),
                   ("N", I, False), ("dt", F, False), ("step", I, False), ("t", F, True), ("diff_S", F, False),
                   ("ref_S", F, False), ("source", S, False)],
    # self-checks (P2 20-step bit identity, P5 floor pre-check): raw results, read by the validator
    "selfcheck": [("campaign", S, False), ("check", S, False), ("case", S, True), ("N", I, True),
                  ("step", I, True), ("value", S, True), ("passed", B, False), ("source", S, False)],
}


class SchemaError(ValueError):
    pass


def tables(cfg=None):
    """the active definitions: TABLES, with any table replaced by schema.override_file (Section 6 swap)"""
    T = {k: list(v) for k, v in TABLES.items()}
    path = cfg.get("schema.override_file", None) if cfg is not None else None
    if path:
        with open(path, encoding="utf-8") as fh:
            ov = json.load(fh)
        for t, cols in ov.items():
            cc = []
            for c in cols:
                if len(c) != 3 or c[1] not in TYPES:
                    raise SchemaError("schema override %s: table %s column %r: [name, type, nullable]" % (path, t, c))
                cc.append((str(c[0]), str(c[1]), bool(c[2])))
            T[t] = cc
    return T


def expand(cols, fields):
    out = []
    for name, ty, nl in cols:
        if "{field}" in name:
            if not fields:
                raise SchemaError("column %s needs the solver field names" % name)
            out.extend((name.replace("{field}", f), ty, nl) for f in fields)
        else:
            out.append((name, ty, nl))
    return out


def header(table, cfg=None, fields=None):
    return [c[0] for c in expand(tables(cfg)[table], fields)]


def fmt(v, ty, nullable, col=""):
    """one cell, spec 2.2"""
    if v is None or (isinstance(v, str) and v == ""):
        if not nullable:
            raise SchemaError("column %s is not nullable" % col)
        return ""
    if ty == F:
        x = float(v)
        if math.isnan(x):
            if not nullable:
                raise SchemaError("column %s: NaN in a non-nullable float column" % col)
            return ""                                  # NaN is not a value: NA
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return "%.10e" % x
    if ty == I:
        if isinstance(v, bool):
            raise SchemaError("column %s: bool given for int" % col)
        f = float(v)
        if not f.is_integer():
            raise SchemaError("column %s: %r is not an integer" % (col, v))
        return "%d" % int(f)
    if ty == B:
        if isinstance(v, str):
            if v in ("True", "False"):
                return v
            raise SchemaError("column %s: bool text %r (True/False only)" % (col, v))
        return "True" if bool(v) else "False"
    s = str(v)
    if "\n" in s or "\r" in s:
        raise SchemaError("column %s: newline in a string value" % col)
    return s


def write(path, table, rows, cfg=None, fields=None, append=False):
    """write (or append to) one table CSV with the exact header and column order; unknown keys in a row are refused"""
    cols = expand(tables(cfg)[table], fields)
    names = [c[0] for c in cols]
    known = set(names)
    out = []
    for r in rows:
        extra = sorted(k for k in r if k not in known)
        if extra:
            raise SchemaError("table %s: row has columns not in the schema: %s" % (table, extra))
        out.append([fmt(r.get(n), ty, nl, "%s.%s" % (table, n)) for n, ty, nl in cols])
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    if append and exists:
        with open(path, newline="", encoding="utf-8") as fh:
            h = next(csv.reader(fh), None)
        if h != names:
            raise SchemaError("append to %s: header on disk != schema" % path)
        mode = "a"
    else:
        mode = "w"
    tmp = path + ".tmp" if mode == "w" else path
    with open(tmp, mode, newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if mode == "w":
            w.writerow(names)
        w.writerows(out)
    if mode == "w":
        os.replace(tmp, path)
    return len(out)


def parse(text, ty):
    """inverse of fmt for the validator (None = NA); ValueError on a malformed cell"""
    if text == "":
        return None
    if ty == F:
        if text in ("inf", "-inf"):
            return float(text)
        import re
        if not re.fullmatch(r"-?\d\.\d{10}e[+-]\d{2,3}", text):
            raise ValueError("float %r not in %%.10e" % text)
        return float(text)
    if ty == I:
        if not (text.lstrip("-").isdigit()):
            raise ValueError("int %r" % text)
        return int(text)
    if ty == B:
        if text not in ("True", "False"):
            raise ValueError("bool %r" % text)
        return text == "True"
    return text


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        r = csv.reader(fh)
        h = next(r, None)
        return h, [row for row in r]
