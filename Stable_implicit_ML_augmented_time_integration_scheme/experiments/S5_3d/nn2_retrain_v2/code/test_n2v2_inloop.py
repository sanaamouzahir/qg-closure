"""test_n2v2_inloop.py -- laptop tests (numpy, no jax) of the in-loop round wiring of the v2.1 trainer (plan inloop, 11 Nov):
    S5_EXPERIMENTS=<main tree>/experiments python -B test_n2v2_inloop.py
(1) plan inloop: train_in -> evalnets -> report, nothing else (no generation, no out-of-loop retraining);
(2) the parent is a job input: N2V2_PARENT_NET + N2V2_PARENT_SHA256; refused when unset, missing, incomplete, weights sha
    != manifest, weights sha != the pin, a short / non-hex pin, not v2.1 (no target_norm), unlabelled; accepted otherwise;
(3) combine_roots: out-of-loop root (phase out) + in-loop root (phase in, '_loop' splits) -> one root by hard links that
    the trainer's data_inputs / iter_records read (train + train_loop, select + select_loop); refused when the out-of-loop
    data are not the parent's training data (data sha), an in-loop folder was made with another net, the stop-reads values
    are mixed, the roots carry the wrong phase, the labels differ; idempotent on the same sources, refused on others;
(4) `n2v2.py combine` / `inputs` end to end (rc, N2V2_RECORDS= line, RUN_MANIFEST.json inloop block);
(5) train --which in under plan inloop warm-starts from the PINNED parent (n2v2_train.train_in receives its dir);
(6) evalnets compares the parent as v2_out (sha pinned) with v2_in; the body's plan inloop inputs (static)."""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp(prefix="n2v2_inloop_")
for k in ("N2SF_OUT", "N2SF_POOL", "N2SF_SRC_OUT", "N2SF_SRC_WORK", "N2SF_PRICE_ROOT"):
    os.environ[k] = os.path.join(TMP, k.lower())
for k in list(os.environ):
    if k.startswith("N2V2_") or k == "N2SF_DRY":
        os.environ.pop(k)
import numpy as np  # noqa: E402
import n2v2_names as NM  # noqa: E402
import n2v2_data as V  # noqa: E402
import n2v2 as N2  # noqa: E402

OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def refused(fn, word):
    try:
        fn()
        return False
    except (V.InputRefused, N2.Refused) as ex:
        return word in str(ex)


def fake_split(root, phase, sp, net=None, n=2, preset="g10p", case="KHr_64", N=100):
    d = os.path.join(root, phase, sp, case, "N%04d" % N)
    os.makedirs(d, exist_ok=True)
    for j in range(n):
        sc = dict(split=sp, case=case, N=N, v2kind="piece", j=j, preset=preset, phase=phase)
        np.savez(os.path.join(d, "r_%d.npz" % j), x=np.zeros(2), _scalars=np.array(json.dumps(sc)))
    m = dict(format=NM.FORMAT, n_records=n, split=sp, case=case, N=N, phase=phase, preset=preset)
    if net is not None:
        m["net"] = dict(zip(("net", "net_weights_sha256", "v3_net_stop_reads"), net))
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(m, fh)


def ool_root(root):
    for sp in ("train", "select", "test_rung", "test_both"):
        fake_split(root, "out", sp)
    return root


def loop_root(root, sha, reads="D", splits=("train_loop", "select_loop", "test_rung_loop", "test_both_loop")):
    for sp in splits:
        fake_split(root, "in", sp, net=("/x/n2v2_out", sha, reads), n=3)
    return root


def parent_dir(d, data_sha, **over):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "weights.pkl"), "wb") as fh:
        fh.write(b"parent weights " + d.encode())
    sha = hashlib.sha256(b"parent weights " + d.encode()).hexdigest()
    m = dict(complete=True, weights_sha256=sha, target_norm={"rule": "dmax", "sigma": [1.0] * 5}, name="n2v2_out",
             inputs=dict(preset="g10p", data_manifest_sha256=data_sha), best_val=0.5, best_epoch=7)
    for k, v in over.items():
        if v is None:
            m.pop(k, None)
        else:
            m[k] = v
    with open(os.path.join(d, "manifest.json"), "w") as fh:
        json.dump(m, fh)
    return d, sha


def set_parent(d, sha):
    os.environ["N2V2_PARENT_NET"] = d
    os.environ["N2V2_PARENT_SHA256"] = sha


try:
    os.environ["N2V2_PLAN"] = "inloop"
    # ---- (1) plan
    cfg = N2.task_config("PY", plan_="inloop")
    check("plan inloop: tasks train_in -> evalnets -> report only (no seed / gen / train_out)",
          [t["id"] for t in cfg["tasks"]] == ["train_in", "evalnets", "report"] and cfg["tasks"][0]["deps"] == [] and
          cfg["tasks"][1]["deps"] == ["train_in"] and cfg["tasks"][0]["cmds"][0][-2:] == ["--which", "in"] and
          N2.plan() == "inloop" and "inloop" in N2.PLANS)
    # ---- (2) parent
    R_OOL = ool_root(os.path.join(TMP, "ool"))
    dsha = V.data_inputs(R_OOL)["data_manifest_sha256"]
    P, PSHA = parent_dir(os.path.join(TMP, "models", "n2v2_out"), dsha)
    check("parent unset: refused", refused(N2.parent_net, "N2V2_PARENT_NET is not set"))
    os.environ["N2V2_PARENT_NET"] = P
    check("parent without a pin: refused", refused(N2.parent_net, "N2V2_PARENT_SHA256"))
    for pin, why in ((PSHA[:16], "a prefix"), ("g" * 64, "not hex"), ("0" * 64, "another sha")):
        os.environ["N2V2_PARENT_SHA256"] = pin
        check("parent pin %s: refused" % why, refused(N2.parent_net, "N2V2_PARENT_SHA256"))
    for over, why, word in (({"complete": False}, "incomplete", "complete"),
                            ({"weights_sha256": "1" * 64}, "manifest sha != weights", "its manifest"),
                            ({"target_norm": None}, "not v2.1", "target_norm"),
                            ({"inputs": {}}, "unlabelled", "preset label")):
        d_, s_ = parent_dir(os.path.join(TMP, "bad_" + why.replace(" ", "_").replace("!=", "ne")), dsha, **over)
        set_parent(d_, s_)
        check("parent %s: refused" % why, refused(N2.parent_net, word))
    set_parent(os.path.join(TMP, "nope"), PSHA)
    check("parent dir missing: refused", refused(N2.parent_net, "no manifest.json"))
    set_parent(P, PSHA.upper())
    par = N2.parent_net()
    check("parent complete + sha == manifest == pin (case-insensitive pin): accepted, data sha recorded",
          par["weights_sha256"] == PSHA and par["data_manifest_sha256"] == dsha and par["preset"] == "g10p")
    # ---- (3) combine_roots
    R_L = loop_root(os.path.join(TMP, "loop"), PSHA)
    dst = os.path.join(TMP, "comb")
    rec = N2.combine_roots(R_OOL, R_L, dst, par, log=lambda m: None)
    ic = V.data_inputs(dst)
    fit = [sc["split"] for _f, sc in V.iter_records(dst, ["train", "train_loop"])]
    stp = [sc["split"] for _f, sc in V.iter_records(dst, ["select", "select_loop"])]
    check("combine: one root with out/ (4 splits x 2) + in/ (4 _loop splits x 3) = 20 records; the trainer reads fit = "
          "train + train_loop (%d), select = select + select_loop (%d)" % (len(fit), len(stp)),
          ic["n_records"] == 20 and rec["combined"]["n_records"] == 20 and sorted(set(fit)) == ["train", "train_loop"]
          and len(fit) == 5 and len(stp) == 5 and rec["sources"]["loop"]["v3_net_stop_reads"] == "D" and
          rec["sources"]["out"]["data_manifest_sha256"] == dsha and os.path.exists(os.path.join(dst, "COMBINE.json")))
    same = os.path.samefile(os.path.join(dst, "out", "train", "KHr_64", "N0100", "r_0.npz"),
                            os.path.join(R_OOL, "out", "train", "KHr_64", "N0100", "r_0.npz"))
    check("combine: hard links (%d links, %d copies; same file %s)" % (rec["hard_links"], rec["copies"], same),
          (rec["hard_links"] > 0 and same) or rec["copies"] > 0)
    again = N2.combine_roots(R_OOL, R_L, dst, par, log=lambda m: None)
    check("combine: idempotent on the same sources (reused)", again["combined"] == rec["combined"])
    R_L2 = loop_root(os.path.join(TMP, "loop2"), PSHA, splits=("train_loop", "select_loop"))
    check("combine: an existing dst from other sources: refused",
          refused(lambda: N2.combine_roots(R_OOL, R_L2, dst, par, log=lambda m: None), "other sources"))
    R_O2 = ool_root(os.path.join(TMP, "ool2"))
    fake_split(R_O2, "out", "train", n=3, N=50)
    check("combine: out-of-loop records that are not the parent's training data (data sha): refused",
          refused(lambda: N2.combine_roots(R_O2, R_L, os.path.join(TMP, "c2"), par, log=lambda m: None),
                  "not the parent's training data"))
    R_LX = loop_root(os.path.join(TMP, "loopx"), "2" * 64)
    check("combine: in-loop folders made with another net: refused",
          refused(lambda: N2.combine_roots(R_OOL, R_LX, os.path.join(TMP, "c3"), par, log=lambda m: None),
                  "not made with the pinned parent"))
    R_LM = loop_root(os.path.join(TMP, "loopm"), PSHA, splits=("train_loop", "select_loop"))
    loop_root(R_LM, PSHA, reads="d", splits=("test_both_loop",))
    check("combine: mixed stop-reads values in the in-loop records: refused",
          refused(lambda: N2.combine_roots(R_OOL, R_LM, os.path.join(TMP, "c4"), par, log=lambda m: None), "mix"))
    R_LO = loop_root(os.path.join(TMP, "loopo"), PSHA)
    fake_split(R_LO, "out", "train")
    check("combine: an in-loop root holding phase 'out' data: refused",
          refused(lambda: N2.combine_roots(R_OOL, R_LO, os.path.join(TMP, "c5"), par, log=lambda m: None),
                  "holds out-of-loop data"))
    check("combine: the roots swapped: refused",
          refused(lambda: N2.combine_roots(R_L, R_OOL, os.path.join(TMP, "c6"), par, log=lambda m: None), "holds"))
    R_LG = os.path.join(TMP, "loopg")
    for sp in ("train_loop", "select_loop"):
        fake_split(R_LG, "in", sp, net=("/x", PSHA, "D"), preset="g10s")
    check("combine: another preset label in the in-loop records: refused",
          refused(lambda: N2.combine_roots(R_OOL, R_LG, os.path.join(TMP, "c7"), par, log=lambda m: None),
                  "preset labels differ"))
    # ---- (4) the commands end to end
    os.environ["N2V2_RECORDS_OUT"], os.environ["N2V2_RECORDS_LOOP"] = R_OOL, R_L
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        rc_c = N2.main(["combine"])
    last = buf.getvalue().strip().splitlines()[-1]
    check("`n2v2.py combine`: rc 0 (%s), N2V2_OUT/records_combined built, last line N2V2_RECORDS=<it>" % rc_c,
          rc_c == 0 and last == "N2V2_RECORDS=%s" % N2.combined_root() and
          V.data_inputs(N2.combined_root())["n_records"] == 20)
    os.environ["N2V2_RECORDS"] = N2.combined_root()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        rc_i = N2.main(["inputs"])
    man = json.load(open(N2.run_manifest_path()))
    il = man.get("inloop") or {}
    check("`n2v2.py inputs` (plan inloop): rc 0 (%s); RUN_MANIFEST.json has the parent (pinned sha), COMBINE.json and "
          "what the round changes vs out of loop" % rc_i,
          rc_i == 0 and man["plan"] == "inloop" and il["parent"]["weights_sha256"] == PSHA and
          il["combine"]["combined"]["n_records"] == 20 and "nothing else" in il["changes_vs_outofloop"] and
          man["data"]["n_records"] == 20)
    os.environ["N2V2_PARENT_SHA256"] = "3" * 64
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        rc_bad = N2.main(["combine"])
    os.environ["N2V2_PARENT_SHA256"] = PSHA
    check("`n2v2.py combine` with a wrong pinned parent sha: rc 2 (%s)" % rc_bad, rc_bad == 2)
    need = N2.job_disk_need_mb()
    check("disk estimate (plan inloop): 2 x (train + select + train_loop + select_loop) memmaps = 2 x 10 x %g MB" %
          NM.MEMMAP_MB_REC, abs(need["total"] - 2 * 10 * NM.MEMMAP_MB_REC) < 1e-9)
    # ---- (5) train --which in: the pinned parent
    import n2v2_train as TR
    seen = {}

    def fake_train_in(root, models, name, parent_dir_, **kw):
        seen.update(root=root, name=name, parent=parent_dir_)
        return None, None
    keep_ti, keep_xla = TR.train_in, N2.train_xla_flags
    TR.train_in, N2.train_xla_flags = fake_train_in, (lambda: "0")
    keep_exit = os._exit
    os._exit = lambda c: (_ for _ in ()).throw(SystemExit(c))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                N2.train(type("A", (), {"which": "in"})())
            except SystemExit:
                pass
    finally:
        TR.train_in, N2.train_xla_flags, os._exit = keep_ti, keep_xla, keep_exit
    check("train --which in (plan inloop): train_in gets the PINNED parent dir and the combined records (%s)" %
          seen.get("parent"), seen.get("parent") == os.path.abspath(P) and seen.get("root") == N2.combined_root() and
          seen.get("name") == "n2v2_in")
    # ---- (6) evalnets nets + the body
    cn = N2.compare_nets()
    check("evalnets (plan inloop): v2_out = the parent (sha pinned: expected_sha), v2_in when trained",
          cn.get("v2_out") == os.path.abspath(P) and N2.expected_sha("v2_out") == PSHA and
          N2.expected_sha("v1_out") == NM.COMPARE_SHA["v1_out"])
    body = open(os.path.join(HERE, "n2v2_body.sh"), encoding="utf-8").read()
    check("body: plan inloop requires N2V2_PARENT_NET / _SHA256 / N2V2_RECORDS_OUT / _LOOP, refuses a set N2V2_RECORDS, "
          "runs `combine` before `inputs` and exports its N2V2_RECORDS",
          "for v in N2V2_PARENT_NET N2V2_PARENT_SHA256 N2V2_RECORDS_OUT N2V2_RECORDS_LOOP" in body and
          '[ -z "${N2V2_RECORDS+set}" ]' in body and body.index("n2v2.py combine") < body.index("n2v2.py inputs") and
          "export N2V2_RECORDS=$(sed -n 's/^N2V2_RECORDS=//p'" in body and "outofloop|full|inloop" in body)
    slurm = open(os.path.join(os.path.dirname(HERE), "n2v2_inloop.slurm"), encoding="utf-8").read()
    check("n2v2_inloop.slurm: mit_normal_gpu, 3 h, requeue + USR1, excludes node3006,node4207,node4203, plan inloop, "
          "no -o path in the header",
          "#SBATCH -p mit_normal_gpu" in slurm and "#SBATCH --time=03:00:00" in slurm and "#SBATCH --requeue" in slurm
          and "USR1" in slurm and "--exclude=node3006,node4207,node4203" in slurm and "N2V2_PLAN=inloop" in slurm and
          "#SBATCH -o" not in slurm)
    # ---- (7) Sanaa 11 Nov (settled): in-loop records are filtered / weighted / q-banded on q_Phi = q_gate, the
    #      out-of-loop records on q_clean (= q_Phi with no net); the input (raw4_clean) is not touched
    base = dict(format=NM.FORMAT, usable=1, k=3, nd=1e-6, nu=1.0, q_in_clean=0.3, v2kind="piece", case="KHr_64", N=100,
                third=0)
    oo = dict(base, phase="out", split="train", q_clean=0.5)
    il_in = dict(base, phase="in", split="train_loop", q_clean=0.6, q_gate=0.6, q_D=0.1, select_rate="q_phi")
    il_out = dict(base, phase="in", split="train_loop", q_clean=0.1, q_gate=0.1, q_D=0.6, select_rate="q_phi")
    il_stale = dict(base, phase="in", split="select_loop", q_clean=0.1, q_gate=0.7, q_D=0.1)   # q_clean != q_gate
    il_nog = dict(base, phase="in", split="train_loop", q_clean=0.6, q_D=0.6)                   # no q_gate
    check("q_select: out-of-loop -> q_clean; in-loop -> q_gate (q_Phi), never q_D; in-loop without q_gate -> None",
          V.q_select(oo) == 0.5 and V.q_select(il_in) == 0.6 and V.q_select(il_out) == 0.1 and
          V.q_select(il_stale) == 0.7 and V.q_select(il_nog) is None and V.is_loop(il_in) and not V.is_loop(oo))
    check("train_filter on q_Phi: in-loop q_D 0.1 / q_Phi 0.6 kept; q_D 0.6 / q_Phi 0.1 dropped (gate closed); "
          "out-of-loop q_clean 0.5 kept; no q_gate dropped ('no clean q')",
          V.train_filter(il_in) == (True, "ok") and V.train_filter(il_out)[1] == "gate closed on the clean q" and
          V.train_filter(oo) == (True, "ok") and V.train_filter(il_nog)[1] == "no clean q" and
          V.train_filter(il_stale) == (True, "ok"))
    check("weight_of / group_keys q band read q_select: in-loop weight min(1, q_gate) (0.7, not q_clean 0.1 or q_D); "
          "band label of q_gate 0.7 = (0.6, 0.8]",
          TR.weight_of(il_stale) == 0.7 and TR.weight_of(oo) == 0.5 and
          TR.group_keys(il_stale)[2].endswith("|" + NM.q_band_label(NM.q_band(0.7))))
finally:
    shutil.rmtree(TMP, ignore_errors=True)
n_bad = sum(1 for _n, ok in OK if not ok)
print("test_n2v2_inloop: %d / %d OK" % (len(OK) - n_bad, len(OK)))
sys.exit(1 if n_bad else 0)
