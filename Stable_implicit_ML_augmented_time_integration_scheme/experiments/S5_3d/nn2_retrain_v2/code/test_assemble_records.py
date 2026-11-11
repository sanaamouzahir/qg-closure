"""test_assemble_records.py -- laptop toy for assemble_records.py (numpy only, no jax).  Builds a toy main root and a toy
band root in the exact record format (n2v2-record-4, meta.json per folder, _scalars JSON + arrays) with the band records'
extra scalars, then checks: the assembled root passes the trainer's reader (n2v2_data.data_inputs, n2v2_train.select)
unchanged; band records appended after the main ones; every record a hard link of its source (sources byte- and
mtime-unchanged); untouched folders keep a byte-identical meta.json; --full exclude / include; deterministic data
manifest digest; refusals: leakage, duplicate pass, q outside the band, schema (missing scalar / array shape), split
rule, main sha mismatch, existing out with other sources; same-sources rerun reused.
    python -B test_assemble_records.py"""
import hashlib
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import n2v2_names as NM  # noqa: E402
import n2v2_data as V  # noqa: E402
import n2v2_train as TR  # noqa: E402
import assemble_records as A  # noqa: E402

TMP = tempfile.mkdtemp(prefix="assemble_test_")
OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


G = 2


def rec(path, sc, shape_x=(19, G, G, G), drop_array=None):
    arrs = dict(x19=np.ones(shape_x, np.float32), raw4=np.zeros(4), raw4_clean=np.arange(4.0), s=np.ones(5), sd=np.ones(5),
                y_fd_tight=np.full((5, G, G, G), 0.1, np.float32), y_fd=np.zeros((5, G, G, G), np.float32))
    if drop_array:
        arrs.pop(drop_array)
    arrs["_scalars"] = np.array(json.dumps(sc))
    np.savez_compressed(path, **arrs)


def base_sc(case, N, split, third, sample, k, q, solve, kind="piece", band=False):
    sc = dict(format=NM.FORMAT, usable=1, k=k, k_band=NM.k_band(k), q_clean=q, q_in_clean=q, q_gate=None, nd=1e-6,
              nu=1.5, split=split, case=case, N=N, third=third, v2kind=kind, solve_sha=solve, sample=sample, phase="out",
              preset="g10p", L_index=0, cols=["y_fd", "y_fd_tight"])
    if band:
        sc.update(q_phi=q, q_D=q, q_d=q, pass_index=k, label_ok=True, label_status=True, label_route="newton",
                  max_abs_d_f=[1.0] * 5, n_fields=5, select_rate="q", q_band_rule="0.2 < q < 0.4", q_identity="x")
    return sc


def make_root(root, folders, useful):
    """folders {(split, case, N): [scalars, ...]}"""
    for (sp, case, N), scs in folders.items():
        d = os.path.join(root, "out", sp, case, "N%04d" % N)
        os.makedirs(d, exist_ok=True)
        for j, sc in enumerate(scs):
            rec(os.path.join(d, "r_%d.npz" % j), sc)
        meta = dict(format=NM.FORMAT, case=case, N=N, phase="out", split=sp, n_records=len(scs), preset="g10p",
                    stats=dict(piece=len(scs), att=0, routes={"newton": len(scs)}), useful=useful,
                    sources=sorted(set(s["sample"] for s in scs)), finished=True, utc="2026-11-11T00:00:00Z")
        with open(os.path.join(d, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=1)


def sha_tree(root):
    out = {}
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, root)] = (hashlib.sha256(fh.read()).hexdigest(), os.stat(p).st_mtime_ns)
    return out


K = "KHr_64"


def toy_main(root):
    make_root(root, {
        ("train", K, 25): [base_sc(K, 25, "train", 0, "KHr_64__N025__s000", 3, 0.6, "aa"),
                           base_sc(K, 25, "train", 1, "KHr_64__N025__s002", 2, 0.9, "bb")],
        ("select", K, 25): [base_sc(K, 25, "select", 2, "KHr_64__N025__s014", 4, 0.5, "cc")],
        ("test_rung", K, 80): [base_sc(K, 80, "test_rung", 0, "KHr_64__N080__s000", 3, 0.7, "dd")],
        ("test_both", K, 80): [base_sc(K, 80, "test_both", 2, "KHr_64__N080__s060", 3, 0.7, "ee",
                                       kind="att")],
    }, useful=dict(q=[0.4, 1.0], k_min=2))


def toy_band(root, extra=None, override=None):
    f = {
        ("train", K, 25): [base_sc(K, 25, "train", 0, "KHr_64__N025__s000", 2, 0.3, "aa", band=True),
                           base_sc(K, 25, "train", 0, "KHr_64__N025__s000", 2, 0.25, "ff", band=True),
                           base_sc(K, 25, "train", 1, "KHr_64__N025__s002", 2, 0.35, "bb2", kind="att", band=True)],
        ("select", K, 25): [base_sc(K, 25, "select", 2, "KHr_64__N025__s014", 2, 0.21, "cc", band=True)],
        ("test_rung", K, 80): [base_sc(K, 80, "test_rung", 1, "KHr_64__N080__s050", 2, 0.3, "gg", band=True)],
    }
    if override:
        override(f)
    if extra:
        f.update(extra)
    make_root(root, f, useful=dict(q=[0.2, 0.4], k_min=2, q_open=True))


def fresh(name):
    d = os.path.join(TMP, name)
    shutil.rmtree(d, ignore_errors=True)
    return d


def refused(fn, needle):
    try:
        fn()
    except A.Refused as ex:
        print("     refused: %s" % str(ex)[:160])
        return needle in str(ex)
    return False


# ================================================================================================ the main path
M, B = fresh("main"), fresh("band")
toy_main(M)
toy_band(B)
before = sha_tree(M), sha_tree(B)
im0 = V.data_inputs(M)
O = fresh("out1")
r = A.assemble(M, B, O)
check("assembled: 5 main + 4 band piece (1 full excluded) = 9", r["assembled"]["n_records"] == 9)
check("report: 1 full-step band record excluded", r["report"]["n_band_full_excluded"] == 1)
check("report: band step s050 has no main record (placed by the split rule)", r["report"]["band_steps_new"] ==
      ["KHr_64__N080__s050"])
check("band extra scalars listed", {"q_phi", "q_D", "label_ok", "max_abs_d_f"} <= set(r["report"]["band_extra_scalars"]))
check("sources unchanged (bytes and mtimes)", (sha_tree(M), sha_tree(B)) == before)
ic = V.data_inputs(O)
check("trainer reader accepts the new root (data_inputs), label g10p", ic["preset"] == "g10p" and ic["n_records"] == 9)
check("per split", ic["per_split"] == {"train": 4, "select": 2, "test_rung": 2, "test_both": 1})
d = os.path.join(O, "out", "train", K, "N0025")
check("main records first, band appended (hard links)",
      os.path.samefile(os.path.join(d, "r_0.npz"), os.path.join(M, "out", "train", K, "N0025", "r_0.npz")) and
      os.path.samefile(os.path.join(d, "r_1.npz"), os.path.join(M, "out", "train", K, "N0025", "r_1.npz")) and
      os.path.samefile(os.path.join(d, "r_2.npz"), os.path.join(B, "out", "train", K, "N0025", "r_0.npz")) and
      os.path.samefile(os.path.join(d, "r_3.npz"), os.path.join(B, "out", "train", K, "N0025", "r_1.npz")))
check("hard links: link count 2", os.stat(os.path.join(d, "r_2.npz")).st_nlink == 2)
mt = V.D._rjson(os.path.join(d, "meta.json"))
check("merged meta: n_records 4, band range [2, 4], useful_band, no utc", mt["n_records"] == 4 and
      mt["assembled"]["band_range"] == [2, 4] and mt["useful_band"]["q"] == [0.2, 0.4] and "utc" not in mt)
untouched = os.path.join(O, "out", "test_both", K, "N0080", "meta.json")
check("folder without band records: meta.json byte-identical (same inode)",
      os.path.samefile(untouched, os.path.join(M, "out", "test_both", K, "N0080", "meta.json")))
check("new folder-less band step lands in test_rung N0080 at r_1",
      os.path.samefile(os.path.join(O, "out", "test_rung", K, "N0080", "r_1.npz"),
                       os.path.join(B, "out", "test_rung", K, "N0080", "r_0.npz")))
sel, n = TR.select(O, ("train",), NM.TARGET_COLUMN)
qs = sorted(round(float(V.q_select(sc)), 3) for _f, sc in sel)
check("n2v2_train.select keeps the band records (q 0.25, 0.3 pass the clean gate 0.2)", n == 4 and len(sel) == 4 and
      qs == [0.25, 0.3, 0.6, 0.9])
check("trainer weights of band records = q", sorted(round(TR.weight_of(sc), 3) for _f, sc in sel) == qs)
mu, sd = TR.consts_of(sel)
check("consts_of / build_memmap read the band records", np.all(np.isfinite(mu)))
X, Y, w = TR.build_memmap(os.path.join(TMP, "mm"), "fit", sel, (mu, sd), NM.TARGET_COLUMN, sigma=np.ones(5))
check("memmap built over main + band", len(X) == 4 and X[0].shape == (23, G, G, G))
tab = r["counts_case_split_kind_qband_source_trainer"]
check("count table keys case|split|kind|qband|source|trainer",
      tab.get("KHr_64|train|piece|q(0.2,0.4]|band|usable") == 2 and tab.get("KHr_64|test_both|full|q(0.6,0.8]|main|usable")
      == 1)
O2 = fresh("out2")
r2 = A.assemble(M, B, O2)
check("digest deterministic (two assemblies, same sha)", r2["assembled"]["data_manifest_sha256"] ==
      r["assembled"]["data_manifest_sha256"] and r["assembled"]["data_manifest_sha256"] != im0["data_manifest_sha256"])
r3 = A.assemble(M, B, O)
check("same sources rerun: reused", r3["assembled"]["data_manifest_sha256"] == r["assembled"]["data_manifest_sha256"])
check("out exists with other options: refused", refused(lambda: A.assemble(M, B, O, full="include"), "other sources"))
O4 = fresh("out4")
r4 = A.assemble(M, B, O4, full="include")
check("--full include: 10 records, full record at train N0025 r_4", r4["assembled"]["n_records"] == 10 and
      os.path.samefile(os.path.join(O4, "out", "train", K, "N0025", "r_4.npz"),
                       os.path.join(B, "out", "train", K, "N0025", "r_2.npz")))
check("--expect-main-sha match", A.assemble(M, B, fresh("o5"), expect_main_sha=im0["data_manifest_sha256"][:8],
                                            dry=True)["dry"])
check("--expect-main-sha mismatch refused",
      refused(lambda: A.assemble(M, B, fresh("o6"), expect_main_sha="00000000"), "does not start"))
check("dry run writes nothing", not os.path.exists(os.path.join(TMP, "o5")))
try:
    O7 = fresh("out7")
    r7 = A.assemble(M, B, O7, mode="symlink")
    check("--link symlink: reader accepts", V.data_inputs(O7)["data_manifest_sha256"] ==
          r["assembled"]["data_manifest_sha256"])
except A.Refused as ex:
    print("     (symlink not permitted on this machine: %s) -- skipped" % str(ex)[:80])


# ================================================================================================ refusals
def band_with(override=None, extra=None, name="bx"):
    b = fresh(name)
    toy_band(b, extra=extra, override=override)
    return b


# a whole-step violation that obeys split_of record by record: main has step s014 in select (third 2); a band record of
# s014 claims third 0 and sits in train (the split rule alone cannot see it; the step -> split map does)
def leak(f):
    f[("select", K, 25)] = []
    f[("train", K, 25)].append(base_sc(K, 25, "train", 0, "KHr_64__N025__s014", 2, 0.3, "zz", band=True))


check("LEAKAGE refused (main step s014 is select; band record of s014 in train)",
      refused(lambda: A.assemble(M, band_with(leak), fresh("o9")), "LEAKAGE"))
check("band-internal leak refused (one step in two band splits)",
      refused(lambda: A.assemble(M, band_with(extra={("select", K, 25): [base_sc(K, 25, "select", 2,
                                                                                    "KHr_64__N025__s002", 2, 0.3, "zz",
                                                                                    band=True)]}), fresh("o9b")),
              "band leaks"))
check("split rule refused (record third 2 in train)",
      refused(lambda: A.assemble(M, band_with(lambda f: f[("train", K, 25)].__setitem__(
          0, base_sc(K, 25, "train", 2, "KHr_64__N025__s000", 2, 0.3, "aa", band=True))), fresh("o10")),
              "whole-step rule"))
check("duplicate pass refused (band = main solve aa, k 3)",
      refused(lambda: A.assemble(M, band_with(lambda f: f[("train", K, 25)].__setitem__(
          0, base_sc(K, 25, "train", 0, "KHr_64__N025__s000", 3, 0.3, "aa", band=True))), fresh("o11")),
              "already main records"))
check("q outside the band refused (q 0.45)",
      refused(lambda: A.assemble(M, band_with(lambda f: f[("train", K, 25)].__setitem__(
          0, base_sc(K, 25, "train", 0, "KHr_64__N025__s000", 2, 0.45, "aa", band=True))), fresh("o12")),
              "outside the open band"))


def no_scalar(f):
    s = base_sc(K, 25, "train", 0, "KHr_64__N025__s000", 2, 0.3, "aa", band=True)
    s.pop("q_in_clean")
    f[("train", K, 25)][0] = s


check("missing trainer scalar refused", refused(lambda: A.assemble(M, band_with(no_scalar), fresh("o13")),
                                                "not readable by the trainer"))
bs = band_with(name="bshape")
rec(os.path.join(bs, "out", "train", K, "N0025", "r_0.npz"),
    base_sc(K, 25, "train", 0, "KHr_64__N025__s000", 2, 0.3, "aa", band=True), shape_x=(19, 3, 3, 3))
check("array shape mismatch refused", refused(lambda: A.assemble(M, bs, fresh("o14")), "array_shape_vs_main"))
bm = band_with(name="bmiss")
rec(os.path.join(bm, "out", "train", K, "N0025", "r_0.npz"),
    base_sc(K, 25, "train", 0, "KHr_64__N025__s000", 2, 0.3, "aa", band=True), drop_array="raw4_clean")
check("missing array refused", refused(lambda: A.assemble(M, bm, fresh("o15")), "not readable by the trainer"))
check("in-loop root refused", refused(lambda: (os.makedirs(os.path.join(band_with(name="bin"), "in"), exist_ok=True),
                                               A.assemble(M, os.path.join(TMP, "bin"), fresh("o16"))), "in-loop"))
check("no tmp left behind", not [x for x in os.listdir(TMP) if ".tmp." in x])
check("sources still unchanged after all refusals", (sha_tree(M), sha_tree(B)) == before)
check("CLI exit 2 on refusal", A.main(["--main", M, "--band", os.path.join(TMP, "bin"), "--out", fresh("o17")]) == 2)

nf = [n for n, c in OK if not c]
print("%d/%d passed%s" % (len(OK) - len(nf), len(OK), (": FAILED " + ", ".join(nf)) if nf else ""))
shutil.rmtree(TMP, ignore_errors=True)
sys.exit(1 if nf else 0)
