"""assemble_records.py -- ONE new records root for NN2 training = the out-of-loop main records (nn2_data_v3 run_reduced,
useful window q in [0.4, 1]) PLUS the low-band records (task b, 0.2 < q < 0.4, same generator, same steps), in the layout
the trainer reads (n2v2_data.iter_records / data_inputs): <out>/out/<split>/<case>/<rung>/{meta.json, r_<j>.npz}.

Never copies a record and never writes into a source: every record of the new root is a HARD LINK (default) or a
symlink (--link symlink) to its source file; a link that cannot be made stops the run (no copy fallback: 61 GB).
Per folder: the main records keep their names r_0 .. r_(n-1); the selected band records follow as r_n ..; a folder
with no band record links its main meta.json too (byte-identical, so its data-manifest entry is unchanged); a folder
with band records gets a NEW meta.json (main's keys, n_records / stats / sources updated, the band folder's 'useful'
under 'useful_band', 'assembled' = the provenance of every index range).  No time stamp in a meta.json: the new data
manifest digest is a pure function of the two sources and the options.  The run's record is <out>/ASSEMBLE.json.

Refuses (exit 2, nothing written) when: either root fails n2v2_data.data_inputs; either root holds phase 'in'; the
preset labels differ; the main data manifest sha does not start with --expect-main-sha; a record's scalars disagree
with its folder (split / case / rung) or its split is not n2v2_data.split_of(case, N, third, 'out') (the whole-step
rule); a step (scalar 'sample') sits in two splits (LEAKAGE: band vs main, or inside one root); a band pass is already
a main record (same sample, solve_sha, k); a band record's q (n2v2_data.q_select) is not inside the band; a band
record lacks a scalar the trainer reads or an array the trainer loads, or an array's shape differs from the main
records'; <out> exists with other sources.  Band records the trainer itself would exclude (n2v2_train.usable_reason)
are linked and COUNTED (the trainer drops them at read time, the same rule as for every record).

The band's full-step records (v2kind 'att'): --full exclude (default; Sanaa's 11 Nov ruling names the 336 piece records)
or --full include.  Extra band scalars (q_phi, q_D, q_d, pass_index, label_*, max_abs_d_f, ...) are not read by the
trainer (dict lookups by name) and are listed in ASSEMBLE.json.

    python -B assemble_records.py --main <run_reduced/trainer_root> --band <run_ab/b/trainer_root> --out <new root>
        [--full exclude|include] [--link hard|symlink] [--expect-main-sha 14ea3141] [--dry-run]
numpy only (no jax).  Prints N2V2_RECORDS=<out> and the new data_manifest_sha256 last."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import n2v2_data as V  # noqa: E402
import n2v2_names as NM  # noqa: E402
import n2v2_train as TR  # noqa: E402

BAND = (0.2, 0.4)                   # open band of the low-q records (task b, N2D3_QBAND=0.2,0.4)
ARRAYS_NEEDED = ("x19", "raw4_clean", "sd", "s", NM.TARGET_COLUMN)            # what n2v2_train loads from a record
SCALARS_NEEDED = ("format", "usable", "k", "q_clean", "q_in_clean", "nd", "nu", "split", "case", "N", "third",
                  "v2kind", "solve_sha", "sample")                            # trainer reads + the whole-step key
RULE = ("new root = main (out-of-loop, q in [0.4, 1]) + band (0.2 < q < 0.4) records of the SAME generator and plan; "
        "per folder main r_0..r_(n-1) then band r_n..; links only (never copies); a step's records in ONE split (checked "
        "against the main records' step -> split map and n2v2_data.split_of); band full-step records per --full")


class Refused(Exception):
    pass


def say(*a):
    print("[assemble]", *a, flush=True)


def npz_shapes(f, keys):
    """{key: shape} of the named arrays of an .npz from the .npy headers only (no decompression of the data)"""
    out = {}
    with zipfile.ZipFile(f) as zf:
        names = set(zf.namelist())
        for k in keys:
            if k + ".npy" not in names:
                continue
            with zf.open(k + ".npy") as fh:
                ver = np.lib.format.read_magic(fh)
                shape, _fo, _dt = (np.lib.format.read_array_header_1_0(fh) if ver == (1, 0)
                                   else np.lib.format.read_array_header_2_0(fh))
            out[k] = tuple(int(x) for x in shape)
    return out


def scan(root, what):
    """data_inputs(root) + every folder's meta and records' scalars: dict(inp, folders {rel: dict(meta, meta_sha, dir,
    recs [(name, path, sc)])})"""
    try:
        inp = V.data_inputs(root)
    except V.InputRefused as ex:
        raise Refused("%s root: %s" % (what, ex))
    rr = inp["records_root_resolved"]
    if os.path.isdir(os.path.join(rr, "in")) or any(k.endswith("_loop") for k in inp["per_split"]):
        raise Refused("%s root %s holds in-loop data (phase 'in'): this assembles out-of-loop records only" % (what, root))
    if inp["unfinished"]:
        raise Refused("%s root %s has unfinished folders (no meta.json): %s" % (what, root, inp["unfinished"][:5]))
    folders = {}
    for rel in sorted(inp["folders"]):
        d = os.path.join(rr, *rel.split("/"))
        with open(os.path.join(d, "meta.json"), "rb") as fh:
            raw = fh.read()
        meta = json.loads(raw.decode("utf-8"))
        recs = []
        for j in range(int(meta["n_records"])):
            f = os.path.join(d, "r_%d.npz" % j)
            recs.append(("r_%d.npz" % j, f, V.read_scalars(f)))
        folders[rel] = dict(meta=meta, meta_sha=hashlib.sha256(raw).hexdigest(), dir=d, recs=recs)
    return dict(inp=inp, folders=folders, root=root, resolved=rr)


def rung_of(lab):
    return int(lab.lstrip("N"))


def check_record(rel, sc, label, what):
    """folder agreement + the whole-step split rule; returns the step key"""
    _ph, sp, case, lab = rel.split("/")
    for k in ("split", "case", "N", "third", "sample"):
        if sc.get(k) is None:
            raise Refused("%s %s: record has no scalar %r" % (what, rel, k))
    if sc["split"] != sp or sc["case"] != case or int(sc["N"]) != rung_of(lab):
        raise Refused("%s %s: record scalars say %s/%s/N%s" % (what, rel, sc["split"], sc["case"], sc["N"]))
    want = V.split_of(case, int(sc["N"]), int(sc["third"]), "out")
    if want != sp:
        raise Refused("%s %s: record of step %s (third %s) is in split %s, the whole-step rule says %s" % (
            what, rel, sc["sample"], sc["third"], sp, want))
    if sc.get("preset") is not None and sc["preset"] != label:
        raise Refused("%s %s: record preset %s, data label %s" % (what, rel, sc["preset"], label))
    return (case, str(sc["sample"]))


def kind_of(sc):
    return "full" if sc.get("v2kind") == "att" else str(sc.get("v2kind"))


def qband_of(sc):
    b = NM.q_band(V.q_select(sc))
    return "none" if b is None else NM.q_band_label(b)


def plan(main, band, full="exclude", expect_main_sha=None):
    """every check; returns the build plan {rel: dict(main=[(name, path, sc)], band=[...], base meta ...)} + report"""
    im, ib = main["inp"], band["inp"]
    if im["preset"] != ib["preset"]:
        raise Refused("preset labels differ: main %s, band %s" % (im["preset"], ib["preset"]))
    if expect_main_sha and not im["data_manifest_sha256"].startswith(expect_main_sha):
        raise Refused("main data manifest %s does not start with --expect-main-sha %s" % (
            im["data_manifest_sha256"], expect_main_sha))
    label = im["preset"]
    # ---- the main records' step -> split map (records + meta 'sources': a step with zero main records is still placed)
    step_split, main_pass, ref_shapes, main_keys = {}, set(), None, set()
    for rel, fd in main["folders"].items():
        sp, case = rel.split("/")[1], rel.split("/")[2]
        for s in fd["meta"].get("sources") or ():
            k = (case, str(s))
            if step_split.setdefault(k, sp) != sp:
                raise Refused("main: step %s listed in splits %s and %s (main leaks)" % (s, step_split[k], sp))
        for _n, f, sc in fd["recs"]:
            k = check_record(rel, sc, label, "main")
            if step_split.setdefault(k, sp) != sp:
                raise Refused("main: step %s has records in splits %s and %s (main leaks)" % (k[1], step_split[k], sp))
            main_pass.add((k[0], k[1], str(sc.get("solve_sha")), int(sc.get("k", -1))))
            main_keys |= set(sc)
            if ref_shapes is None:
                ref_shapes = npz_shapes(f, ARRAYS_NEEDED)
    if ref_shapes is None or any(a not in ref_shapes for a in ARRAYS_NEEDED):
        raise Refused("main: first record lacks trainer arrays %s" % [a for a in ARRAYS_NEEDED if a not in (ref_shapes or {})])
    # ---- band records
    leaks, dups, outq, schema, extra_keys, band_steps = [], [], [], [], set(), {}
    keep, n_full_excl, trainer_drop = {}, 0, {}
    for rel, fd in band["folders"].items():
        sp = rel.split("/")[1]
        for name, f, sc in fd["recs"]:
            k = check_record(rel, sc, label, "band")
            if band_steps.setdefault(k, sp) != sp:
                raise Refused("band: step %s has records in splits %s and %s (band leaks)" % (k[1], band_steps[k], sp))
            if k in step_split and step_split[k] != sp:
                leaks.append(dict(step=k[1], case=k[0], band_split=sp, main_split=step_split[k], file=rel + "/" + name))
            pk = (k[0], k[1], str(sc.get("solve_sha")), int(sc.get("k", -1)))
            if pk in main_pass:
                dups.append(dict(step=k[1], solve_sha=pk[2][:16], k=pk[3], file=rel + "/" + name))
            q = V.q_select(sc)
            if q is None or not (BAND[0] < float(q) < BAND[1]):
                outq.append(dict(file=rel + "/" + name, q=q))
            miss = [x for x in SCALARS_NEEDED if x not in sc]
            sh = npz_shapes(f, ARRAYS_NEEDED)
            bad_sh = {a: (sh.get(a), ref_shapes[a]) for a in ARRAYS_NEEDED if sh.get(a) != ref_shapes[a]}
            if miss or bad_sh:
                schema.append(dict(file=rel + "/" + name, missing_scalars=miss, array_shape_vs_main=bad_sh))
            extra_keys |= set(sc) - main_keys
            if kind_of(sc) == "full" and full != "include":
                n_full_excl += 1
                continue
            ok, why = TR.usable_reason(sc, NM.TARGET_COLUMN)
            if not ok:
                trainer_drop[why] = trainer_drop.get(why, 0) + 1
            keep.setdefault(rel, []).append((name, f, sc))
    if leaks:
        raise Refused("LEAKAGE: %d band records sit in another split than their step's main records: %s" % (
            len(leaks), leaks[:5]))
    if dups:
        raise Refused("%d band passes are already main records (same step, solve, k): %s" % (len(dups), dups[:5]))
    if outq:
        raise Refused("%d band records have q outside the open band %s: %s" % (len(outq), BAND, outq[:5]))
    if schema:
        raise Refused("%d band records are not readable by the trainer unchanged: %s" % (len(schema), schema[:5]))
    rels = sorted(set(main["folders"]) | set(keep))
    out = {}
    for rel in rels:
        fm, fb = main["folders"].get(rel), band["folders"].get(rel)
        out[rel] = dict(main=list(fm["recs"]) if fm else [], band=keep.get(rel, []), fm=fm, fb=fb)
    rep = dict(label=label, n_main=im["n_records"], n_band_root=ib["n_records"],
               n_band_kept=sum(len(v) for v in keep.values()), n_band_full_excluded=n_full_excl,
               band_trainer_excludes=trainer_drop, band_extra_scalars=sorted(extra_keys),
               n_band_steps=len(band_steps), n_band_steps_without_main_records=len([k for k in band_steps
                                                                                  if k not in step_split]),
               band_steps_new=sorted("%s" % k[1] for k in band_steps if k not in step_split),
               ref_shapes={k: list(v) for k, v in ref_shapes.items()})
    return out, rep


def new_meta(rel, fm, fb, n_main, band_recs):
    """the merged folder's meta.json (deterministic: no time stamp)"""
    base = dict(fm["meta"] if fm else fb["meta"])
    allrecs = (fm["recs"] if fm else []) + band_recs
    st = dict(piece=0, att=0, per_third=[0, 0, 0])
    for _n, _f, sc in allrecs:
        st["att" if sc.get("v2kind") == "att" else "piece"] += 1
        st["per_third"][int(sc["third"])] += 1
    st["routes_main"] = (fm["meta"].get("stats") or {}).get("routes") if fm else None
    st["routes_band_folder"] = (fb["meta"].get("stats") or {}).get("routes") if fb else None
    srcs = sorted(set((fm["meta"].get("sources") or []) if fm else []) |
                  set(str(sc["sample"]) for _n, _f, sc in band_recs))
    base.update(n_records=len(allrecs), stats=st, sources=srcs, finished=True)
    base.pop("utc", None)
    if fb is not None:
        base["useful_band"] = fb["meta"].get("useful")
    base["assembled"] = dict(
        rule=RULE, main_meta_sha256=fm["meta_sha"] if fm else None, band_meta_sha256=fb["meta_sha"] if fb else None,
        main_range=[0, n_main], band_range=[n_main, len(allrecs)],
        band_files=[[("r_%d.npz" % (n_main + i)), rel + "/" + nm] for i, (nm, _f, _sc) in enumerate(band_recs)])
    return (json.dumps(base, indent=1) + "\n").encode("utf-8")


def link(src, dst, mode):
    try:
        if mode == "hard":
            os.link(src, dst)
        else:
            os.symlink(os.path.realpath(src), dst)
    except OSError as ex:
        raise Refused("cannot %s-link %s -> %s (%s): no copy fallback (61 GB); use the same filesystem or --link "
                      "symlink" % (mode, src, dst, ex))


def table(root):
    """{(case, split, kind, q band, source): n} of the assembled root, read back through iter_records"""
    t = {}
    for f, sc in V.iter_records(root, NM.SPLITS):
        meta = V.D._rjson(os.path.join(os.path.dirname(f), "meta.json"))
        j = int(os.path.basename(f)[2:-4])
        src = "band" if j >= (meta.get("assembled") or {}).get("band_range", [10 ** 9])[0] else "main"
        ok = TR.usable_reason(sc, NM.TARGET_COLUMN)[0]
        key = "|".join((sc["case"], sc["split"], kind_of(sc), qband_of(sc), src, "usable" if ok else "trainer-excluded"))
        t[key] = t.get(key, 0) + 1
    return dict(sorted(t.items()))


def assemble(main_root, band_root, out, full="exclude", mode="hard", expect_main_sha=None, dry=False):
    if full not in ("exclude", "include") or mode not in ("hard", "symlink"):
        raise Refused("--full exclude|include, --link hard|symlink")
    main, band = scan(main_root, "main"), scan(band_root, "band")
    src = dict(main=dict(root=main_root, resolved=main["resolved"],
                         data_manifest_sha256=main["inp"]["data_manifest_sha256"], n_records=main["inp"]["n_records"],
                         per_split=main["inp"]["per_split"]),
               band=dict(root=band_root, resolved=band["resolved"],
                         data_manifest_sha256=band["inp"]["data_manifest_sha256"], n_records=band["inp"]["n_records"],
                         per_split=band["inp"]["per_split"]),
               full=full, link=mode)
    aj = os.path.join(out, "ASSEMBLE.json")
    if os.path.exists(out):
        if not os.path.exists(aj):
            raise Refused("%s exists without ASSEMBLE.json: choose a new --out" % out)
        old = V.D._rjson(aj)
        if old.get("sources") != json.loads(json.dumps(src)):
            raise Refused("%s was assembled from other sources / options: choose a new --out" % out)
        say("%s exists with the same sources: reused (data sha %s)" % (out, old["assembled"]["data_manifest_sha256"]))
        return old
    pl, rep = plan(main, band, full, expect_main_sha)
    say("checks passed: main %d records, band %d (kept %d, full-step excluded %d), band steps %d (%d with no main "
        "record), trainer would exclude %s of the kept band records" % (
            rep["n_main"], rep["n_band_root"], rep["n_band_kept"], rep["n_band_full_excluded"], rep["n_band_steps"],
            rep["n_band_steps_without_main_records"], rep["band_trainer_excludes"] or "none"))
    if dry:
        return dict(dry=True, sources=src, report=rep)
    tmp = "%s.tmp.%d" % (out.rstrip("/\\"), os.getpid())
    shutil.rmtree(tmp, ignore_errors=True)
    nl = 0
    try:
        for rel, p in pl.items():
            d = os.path.join(tmp, *rel.split("/"))
            os.makedirs(d)
            for j, (_nm, f, _sc) in enumerate(p["main"]):
                link(f, os.path.join(d, "r_%d.npz" % j), mode)
                nl += 1
            nm_ = len(p["main"])
            for i, (_nm, f, _sc) in enumerate(p["band"]):
                link(f, os.path.join(d, "r_%d.npz" % (nm_ + i)), mode)
                nl += 1
            if not p["band"]:
                link(os.path.join(p["fm"]["dir"], "meta.json"), os.path.join(d, "meta.json"), mode)
            else:
                with open(os.path.join(d, "meta.json"), "wb") as fh:
                    fh.write(new_meta(rel, p["fm"], p["fb"], nm_, p["band"]))
        # ---- read back: the trainer's own reader on the new root
        ic = V.data_inputs(tmp)
        want = rep["n_main"] + rep["n_band_kept"]
        if ic["n_records"] != want:
            raise Refused("assembled root holds %d records, want %d" % (ic["n_records"], want))
        for rel, p in pl.items():
            d = os.path.join(tmp, *rel.split("/"))
            for j, (_nm, f, _sc) in enumerate(p["main"] + p["band"]):
                if not os.path.samefile(f, os.path.join(d, "r_%d.npz" % j)):
                    raise Refused("%s/r_%d.npz is not its source %s" % (rel, j, f))
        tab = table(tmp)
        rec = dict(rule=RULE, sources=src, report=rep, band=list(BAND), links=nl,
                   assembled=dict(data_manifest_sha256=ic["data_manifest_sha256"], data_manifest_rule=ic[
                       "data_manifest_rule"], n_records=ic["n_records"], per_split=ic["per_split"],
                                  n_folders=ic["n_folders"], preset=ic["preset"]),
                   counts_case_split_kind_qband_source_trainer=tab,
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        V.D._wjson(os.path.join(tmp, "ASSEMBLE.json"), rec)
        os.replace(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)                    # removes links only; sources untouched
        raise
    say("%d links -> %s; per split %s" % (nl, out, rec["assembled"]["per_split"]))
    for k, v in tab.items():
        say("  %-70s %5d" % (k, v))
    print("N2V2_RECORDS=%s" % out)
    print("data_manifest_sha256=%s" % rec["assembled"]["data_manifest_sha256"], flush=True)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--main", required=True)
    ap.add_argument("--band", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--full", default="exclude", choices=("exclude", "include"))
    ap.add_argument("--link", default="hard", choices=("hard", "symlink"))
    ap.add_argument("--expect-main-sha", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        assemble(a.main, a.band, a.out, a.full, a.link, a.expect_main_sha, a.dry_run)
    except Refused as ex:
        print("[assemble] REFUSED: %s" % ex, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
