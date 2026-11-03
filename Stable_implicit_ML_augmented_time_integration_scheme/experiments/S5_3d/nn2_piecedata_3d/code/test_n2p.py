"""test_n2p.py -- laptop tests of the NN2 piece-data / arm P job (spec experiments/S5_3d/spec/NN2_PIECE_DATA_ARMP_spec.md
v1): tiny toys, the REAL modules (ml3d/g7 data / n2p / n2rt / train / models / features, integrators/scheme/rhem3 +
march3, ml3d/toy3d, n2rt_halves -> a3c -> c3d), stages in FRESH processes with JAX_ENABLE_X64 unset, and S5_EXPERIMENTS /
INTEGRATORS_EXPERIMENTS = an OVERLAY of the laptop main tree's experiments/ carrying the ORCD copies of every main-tree
code module that differs from the laptop (fetched read-only; N2P_ORCD_FILES, default %TEMP%/claude/n2p_orcd_ovl).
Artefacts in one temp folder under %TEMP%/claude, deleted (and listed) at the end; the overlay's junctions are removed
as links only.
    <jax venv python> -B experiments/S5_3d/nn2_piecedata_3d/code/test_n2p.py     [N2P_TESTS=test_1_...,test_2_...]
(1) switches off = the data lane of the branch base (203d8e32) bit for bit: the same toy runs (out of the loop with the
    sub-step draw; in the loop with the q-quota draw) in two fresh processes, base tree vs this tree: every record file,
    candidates, steps (wall times removed), meta (wall / code hash removed; the 5 new keys None / 0 / [] only);
(2) the march is bit-identical with the piece data + polish ON and OFF: the same in-loop halves run with piece_rule set
    and with None -- steps, counters, the three-step draw (files and generator state), candidates without the piece
    tags; and a direct march with the tagging recorder vs the plain one: end state and counters bit for bit;
(3) piece data on the toy: trainph_loop / valph_loop / covx_loop generated, every check ok; every piece record an
    eligible fallback piece pass (P >= 3, 1 <= k <= P - 1), <= 2 per piece, <= 36 per run, q_in and D_(k-1) stored,
    target = polished root (kind 'polish'), e_k / q_exact identities against the stored root; the audit roots on valph
    (r <= 0.02 measured); the polish stop rule (est drop 100x, rho < 0.9) on the stored polish series; the polish root
    equals the Newton root of the same equation to r <= 0.02; failed pieces (flipped flag on real ctx files): the
    Newton target, then the ledger-spent budget = no target (L010), counted;
(4) the audit rule on fixed numbers (>= 10 records, 90 %; NaN r and unconverged roots fail; 9 records = STOP);
(5) the paired diagnostic on fixed numbers (net-called population, pairing assert, decidable 20 / 5, dEV, bootstrap
    interval brackets the estimate, NaN-safe) and the arm choice (27703749's gate x the audit);
(6) n2p train end to end on the toy: arm A's pool + the job's records; the base-pool check vs a stored pool.json (and a
    tampered one STOPs); step-0 0.0 for P / B / BP; P = A's records + new, B = A's only (aux = 27703749's), BP = 35
    channels + new; validation, piece validation, the diagnostic tables; a complete arm is skipped on a rerun;
(7) fresh-process stages (x64 unset, ORCD overlay): n2p generate / check / audit / counts / arms / costarms; the halves
    costing stand-in (c3d select + measure, part C's reference arms, the "27703749" arms A + Anderson) and n2rt_halves
    measure of this job's arms + report with the reused arms (acceptance table lists them, read from the reuse folder);
    the runtime provenance records (main chain gated and loaded, no mismatch) and a tampered main-chain sha refuses (4)."""
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(HERE))
SI = os.path.dirname(os.path.dirname(S5))
RT_CODE = os.path.join(S5, "nn2_retrain_3d", "code")
A3C_CODE = os.path.join(S5, "ark3_comparator", "code")
for _d in (SI, os.path.join(S5, "code"), os.path.join(S5, "nn12_job", "code"), os.path.join(S5, "cost_like_1d", "code"),
           os.path.join(S5, "fallback_study", "code"), A3C_CODE, RT_CODE, HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
TMPROOT = os.path.join(tempfile.gettempdir(), "claude")
TMP = tempfile.mkdtemp(prefix="n2p_test_", dir=TMPROOT)
MAINEXP = os.environ.get("C3D_MAIN_EXPERIMENTS", os.path.join(
    "C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure", "Stable_implicit_ML_augmented_time_integration_scheme",
    "experiments"))
ORCD_FILES = os.environ.get("N2P_ORCD_FILES", os.path.join(TMPROOT, "n2p_orcd_ovl"))
OVL = os.path.join(TMP, "ovl")
BASE = os.environ.get("N2P_BASE", "203d8e32")
CONSTS = [[-2.2300746529412754, 1.301324179513963, 0.13735315277486473, -0.46999426802396826],
          [0.5819412996412253, 0.389915467272832, 0.5015522498529458, 0.5597939229268585]]
WIR = {"splits": {"train": {"toyA": ["r0"]}, "val": {"toyB": ["r0"]}, "trainx": {"toyC": ["r0"]},
                  "valx": {"toyD": ["r0"]}, "trainph": {"toyC": ["r2"]}, "valph": {"toyD": ["r2"]},
                  "covx": {"toyE": ["r2"]}},
       "toy": {"N": 4, "cend_h": 30, "M": [3.0, 4.0, 6.0], "n_dt": 1}}   # r2: dt = 6 h, every formula step falls back


# ------------------------------------------------------------------------------------------------ the ORCD overlay
def junction(src, dst):
    import _winapi
    _winapi.CreateJunction(os.path.abspath(src), os.path.abspath(dst))


def make_overlay():
    """OVL/experiments mirrors MAINEXP (junctions), with the ORCD copies placed along their paths (real folders there)"""
    exp_o = os.path.join(OVL, "experiments")
    if os.path.isdir(exp_o):
        return exp_o
    src_root = os.path.join(ORCD_FILES, "experiments")
    files = []
    for d, _ds, fs in os.walk(src_root):
        files += [os.path.relpath(os.path.join(d, f), src_root) for f in fs]
    if not files:
        raise RuntimeError("no ORCD files under %s (fetch them read-only first)" % src_root)
    real = set()
    for rel in files:
        parts = rel.split(os.sep)
        real.update(os.sep.join(parts[:i]) for i in range(1, len(parts)))

    def fill(rel_dir):
        src = os.path.join(MAINEXP, rel_dir) if rel_dir else MAINEXP
        dst = os.path.join(exp_o, rel_dir) if rel_dir else exp_o
        os.makedirs(dst, exist_ok=True)
        if not os.path.isdir(src):
            return
        for e in os.listdir(src):
            r = os.path.join(rel_dir, e) if rel_dir else e
            if r in real:
                fill(r)
            elif r in files:
                continue
            elif os.path.isdir(os.path.join(src, e)):
                junction(os.path.join(src, e), os.path.join(dst, e))
            else:
                shutil.copy2(os.path.join(src, e), os.path.join(dst, e))
    fill("")
    for r in sorted(real):
        if not os.path.isdir(os.path.join(MAINEXP, r)):
            fill(r)
    for rel in files:
        os.makedirs(os.path.dirname(os.path.join(exp_o, rel)), exist_ok=True)
        shutil.copy2(os.path.join(src_root, rel), os.path.join(exp_o, rel))
    print("ORCD overlay: %d ORCD files over %s -> %s" % (len(files), MAINEXP, exp_o))
    return exp_o


def unlink_junctions(root):
    """remove every junction under root as a LINK (rmdir), never its target"""
    n = 0
    for d, ds, _fs in os.walk(root, topdown=True):
        keep = []
        for x in ds:
            p = os.path.join(d, x)
            if os.path.isjunction(p) or os.path.islink(p):
                os.rmdir(p)
                n += 1
            else:
                keep.append(x)
        ds[:] = keep
    return n


EXP = make_overlay()
os.environ["S5_EXPERIMENTS"] = EXP
os.environ["INTEGRATORS_EXPERIMENTS"] = EXP
import numpy as np  # noqa: E402

import a3c  # noqa: E402,F401  (c3d -> s5_run asserts jax is not yet imported: before any test imports jax)


def jx():
    import jax
    jax.config.update("jax_enable_x64", True)
    return jax


def sha_of(d):
    return hashlib.sha256(open(os.path.join(d, "weights.pkl"), "rb").read()).hexdigest()


def toy_net(name, scale=2e-2, where=None):
    from ml3d.g7 import models as Mo
    d = os.path.join(where or os.path.join(TMP, "models"), name)
    if os.path.isdir(d):
        return d
    net = Mo.build("N2", "dil2t", 23, 5, form="sep", name=name)
    net.set_params([(W * scale, b * 0.0) for W, b in net.params])
    Mo.save_net(d, net, dict(variant="picard", complete=True, features_version="A-N.2-g7port-3d", consts=CONSTS, loop=0))
    return d


def wiring():
    os.environ["G7_WIRING"] = json.dumps(WIR)
    import importlib
    from ml3d.g7 import data as D
    importlib.reload(D)
    import ml3d.g7.n2rt as N
    importlib.reload(N)
    import ml3d.g7.n2p as NP
    importlib.reload(NP)
    N.HELD_OUT = (("toyD", "r0"),)
    return D, N, NP


def fresh(args, env_extra=None, cwd=None):
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    env.update(env_extra or {})
    env["PYTHONPATH"] = SI
    p = subprocess.run([sys.executable, "-B"] + args, capture_output=True, text=True, env=env, cwd=cwd or SI)
    return p.returncode, p.stdout, p.stderr


def _strip_wall(o):
    if isinstance(o, dict):
        return {k: _strip_wall(v) for k, v in o.items() if not any(x in k for x in ("wall", "time", "utc", "_s"))}
    if isinstance(o, list):
        return [_strip_wall(v) for v in o]
    return o


def _gz(p):
    with gzip.open(p, "rt") as fh:
        return json.load(fh)


def _npz_equal(a, b, ignore=()):
    with np.load(a, allow_pickle=False) as za, np.load(b, allow_pickle=False) as zb:
        if sorted(za.files) != sorted(zb.files):
            return "keys %s vs %s" % (sorted(za.files), sorted(zb.files))
        for k in za.files:
            if k == "_scalars":
                sa, sb = _strip_wall(json.loads(str(za[k]))), _strip_wall(json.loads(str(zb[k])))
                sa, sb = ({x: v for x, v in q.items() if x not in ignore} for q in (sa, sb))
                if sa != sb:
                    return "scalars differ: %s" % {x: (sa.get(x), sb.get(x)) for x in set(sa) | set(sb)
                                                    if sa.get(x) != sb.get(x)}
            elif not np.array_equal(za[k], zb[k]):
                return "array %s differs" % k
    return None


def _run_dirs(root):
    out = {}
    for d, _ds, fs in os.walk(root):
        if "meta.json" in fs:
            out[os.path.relpath(d, root)] = d
    return out


# ------------------------------------------------------------------------------------------------ (1)
DRIVER_1 = r'''
import json, os, sys
sys.path.insert(0, %(si)r)
sys.dont_write_bytecode = True
from ml3d.g7 import data as D
root, net = %(root)r, %(net)r
D.generate(root, "trainx", "toyC", "picard")
D.generate(root, "trainx_loop", "toyC", "picard", net, train_draw="qquota")
print("DRIVER OK", D.__file__)
'''


def base_tree():
    d = os.path.join(TMP, "base")
    top = subprocess.run(["git", "-C", SI, "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
    rel = subprocess.run(["git", "-C", SI, "rev-parse", "--show-prefix"], capture_output=True, text=True
                         ).stdout.strip().rstrip("/")
    if not os.path.isdir(d):
        os.makedirs(d)
        tar = os.path.join(TMP, "base.tar")
        r = subprocess.run(["git", "-C", top, "archive", "-o", tar, BASE, rel + "/integrators", rel + "/ml3d"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        subprocess.run(["tar", "-xf", tar, "-C", d], check=True)
        os.remove(tar)
    return os.path.join(d, rel)


def test_1_switches_off_base():
    net = toy_net("n2_loop")
    roots = {}
    for tag, si in (("base", base_tree()), ("this", SI)):
        root = os.path.join(TMP, "t1_" + tag)
        drv = os.path.join(TMP, "t1_%s.py" % tag)
        with open(drv, "w") as fh:
            fh.write(DRIVER_1 % dict(si=si, root=root, net=net))
        rc, so, se = fresh([drv], {"G7_WIRING": json.dumps(WIR)}, cwd=TMP)
        assert rc == 0 and "DRIVER OK" in so, (tag, so[-1500:], se[-3000:])
        assert os.path.normcase(si) in os.path.normcase(so.split("DRIVER OK", 1)[1]), (tag, so[-300:])
        roots[tag] = root
    rb, rt = _run_dirs(roots["base"]), _run_dirs(roots["this"])
    assert sorted(rb) == sorted(rt) and len(rb) == 2, (sorted(rb), sorted(rt))
    NEW = {"piece_rule": None, "selected_rows_piece": [], "n_selected_piece": 0, "stats_piece": None, "piece_table": None,
           "piece_spool": None}
    nfiles = 0
    for k in sorted(rb):
        mb, mt = json.load(open(os.path.join(rb[k], "meta.json"))), json.load(open(os.path.join(rt[k], "meta.json")))
        assert {x: mt[x] for x in NEW} == NEW, {x: mt.get(x) for x in NEW}
        for m in (mb, mt):
            for x in ("wall", "wall_targets", "code_hash", "info"):
                m.pop(x, None)
        mt = {x: v for x, v in mt.items() if x not in NEW}
        assert _strip_wall(mb) == _strip_wall(mt), {x: (mb.get(x), mt.get(x)) for x in set(mb) | set(mt)
                                                    if _strip_wall(mb.get(x)) != _strip_wall(mt.get(x))}
        assert _gz(os.path.join(rb[k], "candidates.json.gz")) == _gz(os.path.join(rt[k], "candidates.json.gz")), k
        assert _strip_wall(_gz(os.path.join(rb[k], "steps.json.gz"))) == _strip_wall(
            _gz(os.path.join(rt[k], "steps.json.gz"))), k
        fb = sorted(f for f in os.listdir(rb[k]) if f.endswith(".npz"))
        assert fb == sorted(f for f in os.listdir(rt[k]) if f.endswith(".npz")), k
        for f in fb:
            e = _npz_equal(os.path.join(rb[k], f), os.path.join(rt[k], f))
            assert e is None, (k, f, e)
            nfiles += 1
    assert any(f.startswith("s_") for k in rb for f in os.listdir(rb[k])), "no sub-step draw exercised"
    print("(1) switches off = %s bit for bit: %d runs, %d record files, candidates / steps / meta equal; the 6 new meta "
          "keys None / 0 / []" % (BASE, len(rb), nfiles))


# ------------------------------------------------------------------------------------------------ (2)
def test_2_march_identity_polish_on_off():
    jx()
    D, N, NP = wiring()
    net = toy_net("n2_loop")
    sha = sha_of(net)
    opts = dict(fallback_schedule="halves", substep_net="on")
    roots = {}
    for tag, rule in (("on", NP.rule_of("covx_loop")), ("off", None)):
        root = os.path.join(TMP, "t2_" + tag)
        NP._seed_chain(D, root, "covx_loop")
        D.generate(root, "covx_loop", "toyE", "picard", net, "g7", train_draw="qquota", kmax=N.KMAX_NEW,
                   sub_per_run=0, rec_extras=True, scheme_opts=opts, piece_rule=rule)
        roots[tag] = root
    (k,) = list(_run_dirs(roots["on"]))
    don, doff = os.path.join(roots["on"], k), os.path.join(roots["off"], k)
    mon, moff = json.load(open(os.path.join(don, "meta.json"))), json.load(open(os.path.join(doff, "meta.json")))
    assert mon["n_selected_piece"] > 0 and moff["n_selected_piece"] == 0, (mon["n_selected_piece"], moff["n_selected_piece"])
    assert mon["stats_piece"]["polish_ok"] > 0, mon["stats_piece"]
    assert mon["counters"] == moff["counters"], "march counters differ"
    assert mon["chain_state_after"] == moff["chain_state_after"] and mon["selected_rows"] == moff["selected_rows"]
    assert _strip_wall(_gz(os.path.join(don, "steps.json.gz"))) == _strip_wall(_gz(os.path.join(doff, "steps.json.gz")))
    # ctx_file = the name of a temporary spool file (deleted after the draw): the tagging recorder writes the one-step
    # step equations of eligible pieces only, so the spool NUMBERING differs; it is a file label, not march data
    tags = ("piece_npass", "piece_seq", "piece_accepted", "ctx_file")
    con = [{x: v for x, v in c.items() if x not in tags} for c in _gz(os.path.join(don, "candidates.json.gz"))]
    coff = [{x: v for x, v in c.items() if x not in tags} for c in _gz(os.path.join(doff, "candidates.json.gz"))]
    bad_c = [(a_, b_) for a_, b_ in zip(con, coff) if _strip_wall(a_) != _strip_wall(b_)]
    assert len(con) == len(coff) and not bad_c, (len(con), len(coff), bad_c[:1])
    for j in range(mon["n_selected"]):
        e = _npz_equal(os.path.join(don, "r_%d.npz" % j), os.path.join(doff, "r_%d.npz" % j), ignore=("ctx_file",))
        assert e is None, (j, e)
    # the direct march: the tagging recorder vs the plain one (end state and counters bit for bit)
    from ml3d.toy3d import ToyProb3D
    from ml3d.g7 import models as Mo
    from integrators.scheme import rhem3 as R3, march3 as M3
    outs = []
    for px in ("on", None):
        P = ToyProb3D(N=4, kappa0=0.05)
        h = float(P.h_explicit())
        sch = R3.RHEM3(P, fields=P.fields(), pass_net=Mo.load_net(net), rules="g7", **opts)
        rec = D.Recorder(os.path.join(TMP, "t2_rec_%s" % bool(px)), P.fields().g, "g7", kmax=20, parent_dt=6 * h,
                         store_D_prev=True, sub_arrays=True,
                         piece_extras=(dict(pmin=3, per_piece=2, cap=18, t0=0.0, T=36.0 * h, key="toy") if px else None))
        sch.data_recorder = rec
        res = M3.march(sch, P.u0, 0.0, 6.0 * h, 6 * 6.0 * h, start="ramp1d",
                       on_start=lambda S, r_, rec=rec: rec.confirm_start(S),
                       on_step=lambda S, sr, up, rec=rec: rec.confirm(S, S, sr.get("kind") == "three_step", True, 6 * h))
        outs.append((np.asarray(res["u"]), dict(sch.cnt.d), rec))
    assert np.array_equal(outs[0][0], outs[1][0]) and outs[0][1] == outs[1][1]
    assert outs[0][2].n_piece_seq > 0 and outs[1][2].n_piece_seq == 0
    print("(2) march bit-identical with the piece data + polish on / off: counters, steps, the three-step draw (%d files, "
          "generator state), candidates; %d piece records (polish ok %d) only in the on run; direct march tagging vs "
          "plain recorder: end state and counters equal (%d solves tagged)" % (
              mon["n_selected"], mon["n_selected_piece"], mon["stats_piece"]["polish_ok"], outs[0][2].n_piece_seq))


# ------------------------------------------------------------------------------------------------ (3)
def test_3_piece_data():
    jx()
    D, N, NP = wiring()
    net = toy_net("n2_loop")
    sha = sha_of(net)
    root = os.path.join(TMP, "new_root")
    for sp, c in (("trainph_loop", "toyC"), ("valph_loop", "toyD"), ("covx_loop", "toyE")):
        NP.generate(sp, c, root, net, want_sha=sha)
        assert NP.case_done(sp, c, root)
        NP.generate(sp, c, root, net, want_sha=sha)                  # resume: drawn, skipped
    try:
        NP.generate("trainx_loop", "toyC", root, net, want_sha=sha)
        raise AssertionError("a non-job split generated")
    except SystemExit as e:
        assert "in-loop splits only" in str(e)
    rule = NP.PIECE_RULE
    n_rec, n_aud = 0, 0
    sch_c = {}
    for sp in NP.LOOP_SPLITS:
        ok, rep = NP.check(sp, root, want_sha=sha)
        assert ok, (sp, rep["problems"][:4])
        per_piece = {}
        for r in NP.iter_piece_records(root, sp):
            n_rec += 1
            P_, k = int(r["piece_npass"]), int(r["k"])
            assert r["kind"] == "one" and r["sub_kind"] == "fallback" and P_ >= 3 and 1 <= k <= P_ - 1, (P_, k)
            assert r["q_in"] is not None and r["D_prev"] is not None and r["piece_depth"] is not None
            per_piece[(r["label"], r["piece_seq"])] = per_piece.get((r["label"], r["piece_seq"]), 0) + 1
            assert r["has_target"] and r["target_kind"] == "polish", (r.get("target_kind"), r.get("polish_reason"))
            w = np.load(os.path.join(D.sdir(root, sp), r["case"], r["label"], "norm_w.npy"))
            nrm = lambda a: math.sqrt(float(np.sum((w * w) * a * a)))          # noqa: E731  the scheme norm
            e = nrm(r["u"] - r["ustar"])
            assert abs(e - r["e_k"]) <= 1e-9 * e and abs(nrm(r["u"] + r["dup"] - r["ustar"]) / e - r["q_exact"]) <= 1e-9
            d_ = r["polish_d"]
            rt = r["polish_rates"]
            assert r["polish_passes"] == len(d_) <= rule["polish"]["cap"] and r["polish_ok"] == 1
            if r["polish_reason"] == "floor":            # at the solve floor: |G1| <= abs_tol (1 + |u|)
                assert d_[-1] <= rule["polish"]["abs_tol"] * (1 + 1e3), d_[-1]
            else:
                est0 = d_[0] / (1 - rt[0])
                est = d_[-1] / (1 - rt[-1])
                assert r["polish_reason"] == "drop" and rt[-1] < 0.9 and est <= 1e-2 * est0 * (1 + 1e-12), (
                    r["polish_passes"], rt[-1], est / est0)
            if r.get("audit_r") is not None:
                n_aud += 1
                assert sp == "valph_loop" and r["audit_newton_converged"] == 1 and r["audit_r"] <= NP.AUDIT_R, r["audit_r"]
        assert per_piece and max(per_piece.values()) <= rule["per_piece"], per_piece
        for _, _, dd, m in D.runs(root, sp):
            assert m["n_selected_piece"] <= rule["per_run"] and m["piece_rule"] == NP.rule_of(sp)
            assert len(m["piece_table"]) > 0 and m["stats_piece"]["drawn"] == m["n_selected_piece"]
            ps = m["piece_spool"]
            assert ps["reservoir_cap"] == rule["per_run"] // rule["per_piece"] and ps["peak_bytes"] > 0 and ps[
                "pieces_seen"] >= m["stats_piece"]["pieces"], ps
            sch_c[sp] = m["stats_piece"]
    assert n_aud > 0 and sch_c["valph_loop"]["audit_pieces"] <= NP.AUDIT_PER_RUN, sch_c["valph_loop"]
    ok, rep = NP.check("covx_loop", root, want_sha=sha)
    assert rep["three_step"]["records"] > 0, rep["three_step"]
    aud = NP.audit(root, os.path.join(TMP, "audit.json"))
    assert aud["n_audited"] == n_aud and aud["n_ok"] == n_aud and aud["consistency"]["n"] > 0
    assert aud["ok"] is (n_aud >= NP.AUDIT_MIN), aud["verdict"]
    keep_min = NP.AUDIT_MIN                              # TEST-ONLY: the PASS path end to end on the toy's real records
    NP.AUDIT_MIN = n_aud
    try:
        aud2 = NP.audit(root, os.path.join(TMP, "audit2.json"))
        assert aud2["ok"] and aud2["verdict"] == "PASS" and aud2["n_audited"] == n_aud, aud2["verdict"]
    finally:
        NP.AUDIT_MIN = keep_min
    tab = NP.counts(root, os.path.join(TMP, "counts.json"))
    assert {r["kind"] for r in tab} == {"three", "piece"} and os.path.isfile(os.path.join(TMP, "counts.md"))
    # failed pieces (the accepted flag flipped on REAL ctx files of a fresh run): Newton target, then budget spent
    from ml3d.toy3d import ToyProb3D
    from ml3d.g7 import models as Mo
    from integrators.scheme import rhem3 as R3, march3 as M3
    P = ToyProb3D(N=4, kappa0=0.05)
    h = float(P.h_explicit())
    sch = R3.RHEM3(P, fields=P.fields(), pass_net=Mo.load_net(net), rules="g7", fallback_schedule="halves",
                   substep_net="on")
    rec = D.Recorder(os.path.join(TMP, "t3_spool"), P.fields().g, "g7", kmax=20, parent_dt=6 * h, store_D_prev=True,
                     sub_arrays=True,
                     piece_extras=dict(pmin=3, per_piece=2, cap=18, t0=0.0, T=36.0 * h, key="toy"))
    sch.data_recorder = rec
    M3.march(sch, P.u0, 0.0, 6.0 * h, 6 * 6.0 * h, start="ramp1d", on_start=lambda S, r_: rec.confirm_start(S),
             on_step=lambda S, sr, up: rec.confirm(S, S, sr.get("kind") == "three_step", True, 6 * h))
    # polish give-up on the real ctx files (cap 2 passes): no target key, the reason counted (L010)
    d = os.path.join(TMP, "t3_giveup")
    os.makedirs(d)
    st = {}
    sel = D.piece_targets(sch, rec, rec.cand, "toy/giveup", 0.0, 36 * h,
                          dict(rule, polish=dict(rule["polish"], cap=2, abs_tol=0.0), per_run=4), d, d, st)
    assert sel and st["polish_failed"] > 0 and st["polish_ok"] == 0 and st["polish_reasons"].get("cap") == st[
        "polish_failed"], st
    for j in range(len(sel)):
        r = D.read_row(os.path.join(d, "p_%d.npz" % j))
        assert r["has_target"] == 0 and "ustar" not in r and r["polish_reason"] == "cap 2", sorted(r)
    cand = [dict(c, piece_accepted=0) if c.get("sub_kind") == "fallback" else c for c in rec.cand]
    for budget, want in ((1e9, "newton"), (0.0, None)):
        d = os.path.join(TMP, "t3_failed_%s" % want)
        os.makedirs(d)
        st = {}
        r1 = dict(rule, failed_newton_budget_s=budget, per_run=4)
        sel = D.piece_targets(sch, rec, cand, "toy/failed", 0.0, 36 * h, r1, d, d, st)
        assert sel and st["failed_pieces"] > 0 and st["polish_ok"] == 0, st
        for j in range(len(sel)):
            r = D.read_row(os.path.join(d, "p_%d.npz" % j))
            assert r.get("target_kind") == want and (("ustar" in r) == (want is not None)), (want, sorted(r))
            if want is None:
                assert r["has_target"] == 0 and r["no_target_reason"] == "failed-piece Newton budget spent"
        assert (st["failed_newton_ok"] > 0) == (want is not None) and (st["failed_budget_exhausted"] > 0) == (want is None)
        assert os.path.isfile(os.path.join(d, D.LEDGER))
    # the ledger across runs: the budget another run spent is this run's budget gone
    d = os.path.join(TMP, "t3_ledger")
    os.makedirs(d)
    json.dump({"other/run": 50.0}, open(os.path.join(d, D.LEDGER), "w"))
    st = {}
    D.piece_targets(sch, rec, cand, "toy/failed", 0.0, 36 * h, dict(rule, failed_newton_budget_s=40.0, per_run=4), d, d,
                    st, ledger_key="splitX/toy/failed")
    L_ = json.load(open(os.path.join(d, D.LEDGER)))
    assert st["failed_budget_exhausted"] > 0 and st["failed_newton_ok"] == 0 and st["budget_left_at_start"] == -10.0
    assert set(L_) == {"other/run", "splitX/toy/failed"}, L_
    print("(3) piece data: %d piece records over %s, all checks ok, eligible / <= %d per piece / <= %d per run, polished "
          "roots (stop rule verified on the stored series, e_k / q_exact identities), %d audited (r <= %g), audit verdict "
          "%s on the toy (< %d records); failed pieces: Newton target, budget spent = no target, ledger written" % (
              n_rec, list(NP.LOOP_SPLITS), rule["per_piece"], rule["per_run"], n_aud, NP.AUDIT_R, aud["verdict"],
              NP.AUDIT_MIN))


# ------------------------------------------------------------------------------------------------ (4)
def test_4_audit_rule():
    D, N, NP = wiring()
    keep = NP.iter_piece_records

    def case(rs):
        NP.iter_piece_records = lambda root, sp: iter(rs)
        try:
            return NP.audit("x")
        finally:
            NP.iter_piece_records = keep

    def rec(i, r, conv=1):
        return dict(case="c", label="r2", piece_seq=i // 2, k=1 + i % 2, piece_h_over_dt=0.5, audit=1,
                    audit_newton_converged=conv, audit_r=r, audit_root_gap=1e-9, audit_target_size=1e-7,
                    polish_est=1e-9, polish_rate_last=0.5, polish_passes=5)
    a = case([rec(i, 0.001) for i in range(9)] + [rec(9, 0.5)])
    assert a["ok"] and a["n_audited"] == 10 and abs(a["share"] - 0.9) < 1e-12, a["verdict"]
    a = case([rec(i, 0.001) for i in range(8)] + [rec(8, 0.5), rec(9, float("nan"))])
    assert not a["ok"], a["share"]
    a = case([rec(i, 0.001) for i in range(9)] + [rec(9, None, conv=0)])
    assert a["ok"] and a["n_newton_unconverged"] == 1                # 9 of 10 (the unconverged one fails)
    a = case([rec(i, 0.001) for i in range(8)] + [rec(8, None, conv=0), rec(9, None, conv=0)])
    assert not a["ok"]
    a = case([rec(i, 0.001) for i in range(9)])
    assert not a["ok"] and a["verdict"] == "STOP arm P"              # 9 < AUDIT_MIN
    a = case([])
    assert not a["ok"] and not np.isfinite(a["share"])
    print("(4) audit rule: 9 of 10 = PASS; NaN / unconverged count as failures; 9 records or none = STOP")


# ------------------------------------------------------------------------------------------------ (5)
def test_5_diag_and_arms():
    D, N, NP = wiring()

    class P_:
        rows = []
    rng = np.random.default_rng(1)
    idx, rp, ra = [], [], []
    for a in range(8):                                   # cell 1: 8 attempts x 4 passes, q 0.5 (net called)
        for k in range(4):
            P_.rows.append(dict(kind="three", case="c1", label="r0", dt=0.01, k=k, q=0.5, q_phi=0.5, accepted=1,
                                split="valx", t_step=float(a), attempt="main", piece_seq=None, h=0.01, parent_dt=0.01,
                                held_out=True, att_gain=0.1 + 0.05 * a))
    for a in range(4):                                   # the same case / dt IN the loop: its own cell; 4 attempts x 5
        for k in range(5):                               # passes = 20 records from 4 attempts -> undecidable (boundary)
            P_.rows.append(dict(kind="three", case="c1", label="r0", dt=0.01, k=min(k, 3), q=0.5, q_phi=0.05,
                                accepted=1, split="valx_loop", loop=True, net_on=1, t_step=float(a), attempt="main",
                                piece_seq=None, h=0.01, parent_dt=0.01, held_out=True, att_gain=0.3))
    for a in range(3):                                   # cell 2: 3 attempts -> undecidable
        for k in range(1, 9):
            P_.rows.append(dict(kind="one", case="c2", label="r2", dt=0.02, k=k, q=0.7, q_phi=None, accepted=0,
                                split="valph_loop", t_step=float(a), attempt="one-step", piece_seq=a, h=0.01,
                                parent_dt=0.02))
    P_.rows.append(dict(kind="one", case="c2", label="r2", dt=0.02, k=0, q=0.9, q_phi=None, accepted=0, split="valph",
                        t_step=9.0, attempt="one-step", piece_seq=99, h=0.01, parent_dt=0.02))     # k = 0: not called
    P_.rows.append(dict(kind="three", case="c1", label="r0", dt=0.01, k=1, q=0.1, q_phi=0.1, accepted=1, split="valx",
                        t_step=50.0, attempt="main", piece_seq=None, h=0.01, parent_dt=0.01, held_out=True))  # gate shut
    P_.rows.append(dict(kind="three", case="c1", label="r0", dt=0.01, k=1, q=0.5, q_phi=0.5, accepted=1, split="valx_loop",
                        loop=True, net_on=0, t_step=60.0, attempt="main", piece_seq=None, h=0.01, parent_dt=0.01,
                        held_out=True))                  # in the loop, net not called (recorded): out
    P_.rows.append(dict(kind="three", case="c9", label="r0", dt=0.01, k=1, q=0.5, q_phi=0.5, accepted=1, split="val",
                        t_step=1.0, attempt="main", piece_seq=None, h=0.01, parent_dt=0.01, held_out=False))  # old val
    for i, r in enumerate(P_.rows):
        idx.append(i)
        tot = 1.0 + rng.random()
        rp.append(dict(case=r["case"], label=r["label"], k=r["k"], res=0.5 * tot, tot=tot, rho_net=0.5))
        g_ = r.get("att_gain", 0.3)
        ra.append(dict(case=r["case"], label=r["label"], k=r["k"], res=((0.5 - g_) if r["case"] != "c2" else float("nan"))
                       * tot, tot=tot, rho_net=0.3))
    dg = NP.diag(P_, idx, dict(records=rp), dict(records=ra), n_boot=300, held_out_only=True)
    assert dg["n_not_held_out"] == 1 + 3 * 8 + 1, dg["n_not_held_out"]    # old val + the pieces (no held_out flag)
    dg = NP.diag(P_, idx, dict(records=rp), dict(records=ra), n_boot=300)
    assert dg["n_not_net_called"] == 3 and dg["n_net_called"] == len(idx) - 3, (dg["n_not_net_called"], dg["n_net_called"])
    assert dg["proxy_vs_net_on"] == dict(n=21, same=0), dg["proxy_vs_net_on"]   # proxy differs on all 21 (by design)
    c1 = [r for r in dg["cells"] if r["cell"][:2] == ["valx", "c1"]]
    k3 = next(r for r in c1 if r["population"] == "k<=3")
    want = float(np.mean([0.1 + 0.05 * a for a in range(8)]))   # tot-weighted, close to the attempt mean
    assert k3["n"] == 32 and k3["n_attempts"] == 8 and k3["decidable"] and abs(k3["dEV"] - want) < 0.05, k3
    lo, hi = k3["dEV_ci90"]
    assert lo < k3["dEV"] < hi and hi - lo > 0.05 and abs(k3["drho"] + 0.2) < 1e-12, k3   # attempts differ: a real width
    cl = next(r for r in dg["cells"] if r["cell"][:2] == ["valx_loop", "c1"] and r["population"] == "k<=3")
    assert cl["n_finite"] == 20 and cl["n_attempts"] == 4 and not cl["decidable"], cl          # 20 records, 4 attempts
    lo2, hi2 = cl["dEV_ci90"]
    assert hi2 - lo2 < 1e-9, cl                                  # one gain for every attempt: no spread
    allk = next(r for r in c1 if r["population"].startswith("all k"))
    assert allk["accepting_cell"] and allk["n"] == 32
    c2 = [r for r in dg["cells"] if r["cell"][1] == "c2"]
    assert c2 and not any(r["decidable"] for r in c2) and all(r["n_finite"] == 0 for r in c2), c2
    assert next(r for r in c2 if r["population"].startswith("all k"))["n"] == 0      # not an accepting cell
    bad = [dict(x) for x in ra]
    bad[3]["k"] = 99
    try:
        NP.diag(P_, idx, dict(records=rp), dict(records=bad))
        raise AssertionError("unpaired records accepted")
    except ValueError as e:
        assert "not paired" in str(e)
    # the arm choice: 27703749's gate x the audit (missing files = STOP, never a default)
    d = os.path.join(TMP, "t5")
    os.makedirs(os.path.join(d, "train"))
    for gok, aok, want in ((False, True, ["P", "B", "BP"]), (True, True, ["P"]), (False, False, ["B"]),
                           (True, False, [])):
        json.dump(dict(ok=gok), open(os.path.join(d, "train", "gate_after_A.json"), "w"))
        json.dump(dict(ok=aok), open(os.path.join(d, "audit.json"), "w"))
        arms, notes = NP.arms_of(d, os.path.join(d, "audit.json"))
        assert arms == want, (gok, aok, arms, notes)
    os.remove(os.path.join(d, "audit.json"))
    try:
        NP.arms_of(d, os.path.join(d, "audit.json"))
        raise AssertionError("no audit file accepted")
    except SystemExit as e:
        assert "missing" in str(e)
    print("(5) diagnostic: net-called population (k = 0 piece and a closed gate excluded), pairing asserted, decidable "
          "20 / 5, dEV 0.3 inside its bootstrap interval, NaN cells finite-only; arm choice over gate x audit (4 cases), "
          "a missing audit = STOP")


# ------------------------------------------------------------------------------------------------ (6)
def _make_pools(D, N, NP, net, sha):
    old, rt = os.path.join(TMP, "old_root"), os.path.join(TMP, "rt_root")
    if not os.path.isdir(rt):
        oof = toy_net("n2_oof", 1e-3)
        for sp, c in (("train", "toyA"), ("val", "toyB")):
            D.generate(old, sp, c, "picard")
        for sp, c in (("train_loop", "toyA"), ("val_loop", "toyB")):
            D.generate(old, sp, c, "picard", oof, train_draw="qquota")
        for sp, c in (("trainx", "toyC"), ("valx", "toyD")):
            N.generate(sp, c, rt)
        for sp, c in (("trainx_loop", "toyC"), ("valx_loop", "toyD")):
            N.generate(sp, c, rt, warm=net, want_sha=sha)
    return old, rt


def test_6_train():
    jx()
    D, N, NP = wiring()
    from ml3d.g7 import models as Mo
    net = toy_net("n2_loop")
    sha = sha_of(net)
    old, rt = _make_pools(D, N, NP, net, sha)
    new = os.path.join(TMP, "new_root")
    if not NP.case_done("valph_loop", "toyD", new):
        for sp, c in (("trainph_loop", "toyC"), ("valph_loop", "toyD"), ("covx_loop", "toyE")):
            NP.generate(sp, c, new, net, want_sha=sha)
    log = open(os.devnull, "w")
    rt_out, rt_models = os.path.join(TMP, "rt_out"), os.path.join(TMP, "rt_models")
    N.train(["A"], old, rt, rt_models, net, os.path.join(rt_out, "train"), epochs=1, log=log, want_sha=sha)
    out, models = os.path.join(TMP, "n2p_train"), os.path.join(TMP, "n2p_models")
    reps = NP.train(["P", "B", "BP"], old, rt, rt_out, new, models, net, out, epochs=2, log=log, want_sha=sha)
    pool = json.load(open(os.path.join(out, "pool.json")))
    rpool = json.load(open(os.path.join(rt_out, "train", "pool.json")))
    assert pool["base_pool_check"]["aux_consts_equal"] and pool["n_train_A"] == rpool["n_train"], (pool, rpool)
    assert pool["n_by_group"]["piece train"] > 0 and pool["n_by_group"]["cov train"] > 0 and pool["n_by_group"][
        "cov piece train"] > 0 and pool["n_by_group"]["piece val"] > 0, pool["n_by_group"]
    for a in ("P", "B", "BP"):
        s0 = json.load(open(os.path.join(out, "step0_assert_arm_%s.json" % a)))
        assert s0["max_abs_difference"] == 0.0 and reps[a]["ok"], (a, s0)
        m = Mo.load_manifest(os.path.join(models, N.ARM_NAME[a]))
        assert m["cin"] == (23 if a == "P" else 35) and m["warm_start"]["weights_sha256"] == sha
        want_n = pool["n_train_A"] + (pool["n_train_new"] if a != "B" else 0)
        assert m["data"]["n_train"] == want_n, (a, m["data"]["n_train"], want_n)
        if a != "P":
            assert np.allclose(m["aux_consts"], rpool["aux_consts"], rtol=1e-12, atol=0)
        dg = json.load(open(os.path.join(out, "diagnostic_arm_%s.json" % a)))
        assert dg["pieces"] and dg["new_val"]["n_records"] == len(reps["parent"]["records"])
        assert os.path.isfile(os.path.join(out, "validation_pieces", "arm_%s.json" % a))
    assert os.path.isfile(os.path.join(out, "png", "CAPTIONS.md"))
    t0 = os.path.getmtime(os.path.join(models, N.ARM_NAME["P"], "weights.pkl"))
    NP.train(["P"], old, rt, rt_out, new, models, net, out, epochs=2, log=log, want_sha=sha)      # complete: skipped
    assert os.path.getmtime(os.path.join(models, N.ARM_NAME["P"], "weights.pkl")) == t0
    bad = dict(rpool, n_by_group=dict(rpool["n_by_group"], **{"new train": rpool["n_by_group"]["new train"] + 1}))
    tam = os.path.join(TMP, "rt_out_tampered", "train")
    os.makedirs(tam)
    json.dump(bad, open(os.path.join(tam, "pool.json"), "w"))
    try:
        NP.train(["P"], old, rt, os.path.dirname(tam), new, os.path.join(TMP, "m2"), net, os.path.join(TMP, "o2"),
                 epochs=1, log=log, want_sha=sha)
        raise AssertionError("a tampered arm-A pool record was accepted")
    except SystemExit as e:
        assert "arm A pool mismatch" in str(e), e
    print("(6) n2p train: base pool = 27703749's pool.json (counts + aux), tampered one STOPs; P / B / BP step-0 0.0, "
          "records P %d, B %d, BP %d; validations, piece validations, diagnostics, plots; complete arm skipped" % (
              pool["n_train_A"] + pool["n_train_new"], pool["n_train_A"], pool["n_train_A"] + pool["n_train_new"]))


# ------------------------------------------------------------------------------------------------ (7)
def _toy_prices(n):
    P = {"f": 1e-3, "jv": 2e-3, "hv": 4e-3, "L_apply": 5e-4, "L_form[3d]": 1e-3, "solve_r": 1e-4, "solve_c": 2e-4,
         "gmres_it_r": 5e-4, "gmres_it_c": 1e-3, "solve_setup_r": 1e-4, "solve_setup_c": 2e-4, "kappa": 3e-4,
         "speed": 3e-4, "admissible": 1e-5, "dL_apply": 2e-3, "feat[pass_channels_g7]": 7e-3,
         "feat[pass_channels_g7x]": 9e-3}
    for kind in ("axpy", "scale", "vop", "norm", "dot"):
        for div in (1, 2, 4, 8):
            P["%s[n=%d]" % (kind, n // div)] = 1e-5 + (n // div) * 1e-8
    return P


TOY = {"N": 4, "M": [6.0], "Nt": 5, "kappa0": 0.05}
CELL = "toy:toyA:0"


def test_7_fresh_stages():
    from ml3d.g7 import n2rt as N
    import n2rt_halves as NH
    net = toy_net("n2_loop")
    sha = sha_of(net)
    prov = os.path.join(TMP, "prov")
    chain = os.path.join(HERE, "n2p_mainchain.sha256")
    env = {"G7_WIRING": json.dumps(WIR), "N2P_PROV_OUT": prov, "N2P_MAIN_ROOT": OVL, "N2P_MAINCHAIN": chain,
           "N2P_MAINALL": os.path.join(HERE, "n2p_mainall.sha256"), "S5_EXPERIMENTS": EXP, "INTEGRATORS_EXPERIMENTS": EXP}
    root = os.path.join(TMP, "f_root")
    M = ["-m", "ml3d.g7.n2p"]
    for sp, c in (("valph_loop", "toyD"), ("covx_loop", "toyE")):
        rc, so, se = fresh(M + ["done", "--split", sp, "--case", c, "--root", root], env)
        assert rc == 1, (rc, se[-800:])
        rc, so, se = fresh(M + ["generate", "--split", sp, "--case", c, "--root", root, "--warm", net, "--stage",
                                "gen_" + sp, "--expect-sha", sha], env)
        assert rc == 0, (so[-1500:], se[-3000:])
        rc, so, se = fresh(M + ["check", "--split", sp, "--root", root, "--report", os.path.join(TMP, "f_%s.json" % sp),
                                "--expect-sha", sha], env)
        assert rc == 0, (so[-2000:], se[-1500:])
    rc, so, se = fresh(M + ["audit", "--root", root, "--out", os.path.join(TMP, "f_audit.json")], env)
    assert rc in (0, 3) and "n2p audit" in so, (rc, so[-500:], se[-1500:])
    rc, so, se = fresh(M + ["counts", "--root", root, "--out", os.path.join(TMP, "f_counts.json")], env)
    assert rc == 0, se[-1500:]
    rc, so, se = fresh(M + ["plan"], {})
    assert rc == 0 and "covx_loop: KH_dU1.2_a0.025_k0.0004668 rungs ['r4']" in so and "'KH': (1.2, 1.5, 1.95, 0.98)" in so         and "'TGV': (1.1, 1.75, 0.88, 1.41)" in so, so[-1500:]      # the real plan (no wiring)
    # provenance: every stage recorded, the main chain loaded from the overlay and gated, nothing changed
    recs = {f[:-5]: json.load(open(os.path.join(prov, f))) for f in os.listdir(prov) if f.endswith(".json")}
    assert {"gen_valph_loop", "check", "audit", "counts"} <= set(recs), sorted(recs)
    g = recs["gen_valph_loop"]
    assert g["mismatch"] == [] and g["main_root"] == OVL and g["n_modules"] > 0, g["mismatch"]
    # the halves costing: stand-in of 27483236, part C's reference arms, "27703749" (A + Anderson), this job's arm P
    old, partc, rtout, out = (os.path.join(TMP, x) for x in ("h_old", "h_partc", "h_rt", "h_out"))
    rtm, mym = os.path.join(TMP, "h_rt_models"), os.path.join(TMP, "h_models")
    toy_net("n2_toyA", 5e-2)
    shutil.copytree(os.path.join(TMP, "models", "n2_toyA"), os.path.join(rtm, N.ARM_NAME["A"]))
    toy_net("n2_toyP", 3e-2)
    shutil.copytree(os.path.join(TMP, "models", "n2_toyP"), os.path.join(mym, N.ARM_NAME["P"]))
    henv = dict(env, C3D_TOY=json.dumps(TOY), A3C_TEST_REPS="1")
    henv.pop("G7_WIRING")
    smoke = os.path.join(TMP, "c3d_standin.py")
    with open(smoke, "w") as fh:
        fh.write("import sys, os\nsys.path[:0] = %r\nimport c3d as C\nC.PICARD_PASSES, C.WALL_REPS, C.NEWTON_REPS, "
                 "C.REPLAY_REPS = 12, 1, 1, 1\nassert C.main(['select', '--out', %r, '--cell', %r]) == 0\n"
                 "rc = C.main(['measure', '--out', %r, '--cell', %r, '--arm', 'picard_loop1', '--net', %r, '--force', "
                 "'--all-steps'])\nsys.exit(0 if rc in (0, 1) else rc)\n" % (
                     [SI, os.path.join(S5, "code"), os.path.join(S5, "cost_like_1d", "code")], old, CELL, old, CELL, net))
    rc, so, se = fresh([smoke], henv)
    assert rc == 0, se[-3000:]
    rc, so, se = fresh([os.path.join(A3C_CODE, "a3c.py"), "halves", "--out", partc, "--old", old, "--cell", CELL,
                        "--net", net, "--expect-sha", sha, "--arms", ",".join(NH.REF_ARMS)], henv)
    assert rc == 0, (so[-2000:], se[-3000:])
    NHP = os.path.join(RT_CODE, "n2rt_halves.py")
    rc, so, se = fresh([NHP, "measure", "--out", rtout, "--old", old, "--cell", CELL, "--net", net, "--expect-sha", sha,
                        "--models", rtm, "--arms", "rtA_halves_subnet,anderson_halves"], henv)
    assert rc == 0, (so[-2000:], se[-3000:])
    rc, so, se = fresh(M + ["costarms", "--models", mym], {})
    assert rc == 0 and so.strip() == "rtP_halves_subnet", so
    rc, so, se = fresh([NHP, "measure", "--out", out, "--old", old, "--cell", CELL, "--net", net, "--expect-sha", sha,
                        "--models", mym, "--arms", so.strip()], henv)
    assert rc == 0, (so[-2000:], se[-3000:])
    mp = json.load(open(os.path.join(prov, "n2rt_halves_measure_toy_toyA_0.json")))
    loaded = [m_ for m_ in mp["modules"] if m_.get("gated_sha256")]
    assert mp["mismatch"] == [] and mp["gated_loaded"] > 0 and loaded and all(
        not m_["inside_tree"] for m_ in loaded), (mp["mismatch"], mp["gated_loaded"], mp["S5_EXPERIMENTS"],
                                                  [m_["path"] for m_ in mp["modules"] if "_lock_" in m_["path"]][:3])
    assert any("E31_lock_scheme" in m_["path"] for m_ in loaded), [m_["path"] for m_ in loaded][:5]
    # tamper: a loaded main-chain module listed with another sha -> exit 4 (the measure resumes: its items exist)
    tm = os.path.join(TMP, "tampered_chain.sha256")
    rel = os.path.relpath(loaded[0]["path"], OVL).replace(os.sep, "/")
    with open(tm, "w", newline="\n") as fh:
        fh.write("%s  %s\n" % ("0" * 64, rel))
    rc2, so2, se2 = fresh([NHP, "measure", "--out", out, "--old", old, "--cell", CELL, "--net", net, "--expect-sha", sha,
                           "--models", mym, "--arms", "rtP_halves_subnet"], dict(henv, N2P_MAINCHAIN=tm))
    assert rc2 == 4 and "changed since the gate" in se2, (rc2, se2[-800:])
    import a3c as A
    for i in range(json.load(open(os.path.join(out, "json", A.CAMPAIGN, "halves", "march", "toy__toyA__0.json")))[
            "n_formula_planned"]):
        it = json.load(open(A.c_item_path(out, "rtP_halves_subnet", CELL, i)))
        assert it["net"]["sha256"] == sha_of(os.path.join(mym, N.ARM_NAME["P"])) and it["march_net"]["sha256"] == sha
    assert not os.path.isdir(os.path.join(out, "json", A.CAMPAIGN, "halves", "anderson_halves"))   # reused, not re-run
    reuse = {"rtA_halves_subnet": rtout, "anderson_halves": rtout}
    rcr = NH.report(out, partc, old, prices_for=lambda it: _toy_prices(int(it["n_vec"])), cells=[CELL], reuse=reuse)
    assert rcr == 0
    acc = json.load(open(os.path.join(out, "json", "acceptance_halves.json")))
    meas = {a_: v["cells_measured"] for a_, v in acc["verdict"].items()}
    assert meas["rtP_halves_subnet"] == 1 and meas["rtA_halves_subnet"] == 1 and meas["anderson_halves"] == 1 and \
        meas["rtBP_halves_subnet"] == 0, meas
    assert acc["reused_arms"]["rtA_halves_subnet"] == os.path.abspath(rtout)
    t = open(os.path.join(out, "md", "n2rt_halves", "HALVES_RETRAIN.md"), encoding="utf-8").read()
    assert "REPORT FAILED" not in t and "rtP_halves_subnet" in t
    rc, so, se = fresh([NHP, "report", "--out", out, "--partc", partc, "--old", old, "--reuse-arms", "rtA_halves_subnet"],
                       henv)
    assert rc != 0 and "--reuse-arms needs --reuse" in (so + se), (rc, se[-500:])
    print("(7) fresh-process stages (x64 unset, ORCD overlay %s): generate / check / audit / counts / plan; provenance "
          "records (%d main-chain modules gated and loaded, no mismatch), tampered chain sha -> exit 4; halves: stand-in, "
          "part C arms, 27703749 stand-in (A + Anderson), this job's arm P measured (net in attempt + pieces), report with "
          "the reused arms (acceptance lists A / Anderson from the reuse folder, P measured, BP none)" % (
              EXP, mp["gated_loaded"]))


ALL = (test_4_audit_rule, test_5_diag_and_arms, test_1_switches_off_base, test_2_march_identity_polish_on_off,
       test_3_piece_data, test_6_train, test_7_fresh_stages)

if __name__ == "__main__":
    try:
        want = [x for x in os.environ.get("N2P_TESTS", "").split(",") if x]
        run = [t for t in ALL if not want or t.__name__ in want]
        for t in run:
            t()
        print("ALL PASS" if len(run) == len(ALL) else "PASS (subset: %s)" % ", ".join(t.__name__ for t in run))
    finally:
        nj = unlink_junctions(TMP)
        listing = []
        for d, _ds, fs in os.walk(TMP):
            listing += [os.path.relpath(os.path.join(d, f), TMP) for f in fs]
        shutil.rmtree(TMP, ignore_errors=True)
        print("deleted test artefacts: %s (%d files, e.g. %s; %d junctions removed as links; exists after cleanup: %s)" % (
            TMP, len(listing), ", ".join(sorted(listing)[:6]), nj, os.path.exists(TMP)))
