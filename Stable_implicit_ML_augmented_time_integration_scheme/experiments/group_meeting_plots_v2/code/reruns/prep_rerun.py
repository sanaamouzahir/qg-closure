"""Prepare a denser-save re-run of one archived run (group_meeting_plots_v2, 2026-09-29).

    python prep_rerun.py <case> <run> [--nint 60]

Source: experiments/<family>/cases/<case>/runs/<run>  (read-only; nothing in it is written or deleted)
Target: experiments/group_meeting_plots_v2/reruns/cases/<case>/runs/<run>/  = byte copies of the source code/ and setup/
        (without run-written state files), the ONE change: general.save_dt of setup/case_*_<N>.json = end_time/nint.
        output/ and snapshots/ are symlinks to /orcd/pool/005/sanaamz/GMv2_reruns/<case>__<run>/ (bulky data on POOL).
The run's own slurm scripts are self-contained for a scratch copy of <run>/{code,setup} (their 2026-09-25 header).
Fail-loud: every copy sha256-verified; the patched case JSON differs from the source ONLY in general.save_dt (asserted).
"""
import argparse, datetime, glob, hashlib, json, os, re, shutil, subprocess, sys

HOME = os.path.expanduser("~/Stable_implicit_ML_augmented_time_integration_scheme")
EXP = os.path.join(HOME, "experiments")
DST_ROOT = os.path.join(EXP, "group_meeting_plots_v2", "reruns", "cases")
POOL = "/orcd/pool/005/sanaamz/GMv2_reruns"
SKIP_SETUP = {"chain_state.json", "run_meta.json", "conversion.json"}      # written by the run itself


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copy_verified(src, dst):
    shutil.copy2(src, dst)
    a, b = sha(src), sha(dst)
    if a != b:
        raise SystemExit(f"FATAL sha mismatch {src} -> {dst}")
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case"); ap.add_argument("run")
    ap.add_argument("--nint", type=int, default=60, help="output intervals over [0, end_time]")
    a = ap.parse_args()
    src = glob.glob(os.path.join(EXP, "*", "cases", a.case, "runs", a.run))
    src = [s for s in src if "group_meeting_plots_v2" not in s]
    if len(src) != 1:
        raise SystemExit(f"FATAL source run not unique: {src}")
    src = src[0]
    N = int(a.run.split("_")[0][1:])
    dst = os.path.join(DST_ROOT, a.case, "runs", a.run)
    if os.path.exists(dst) and os.listdir(dst):
        raise SystemExit(f"FATAL target exists and is not empty: {dst}")
    pool = os.path.join(POOL, f"{a.case}__{a.run}")
    if os.path.exists(pool) and any(os.scandir(pool)) and any(os.scandir(os.path.join(pool, "output"))):
        raise SystemExit(f"FATAL pool target already holds output: {pool}")
    st = os.statvfs("/orcd/pool/005/sanaamz")
    free_gb = st.f_bavail * st.f_frsize / 1e9
    if free_gb < 150:
        raise SystemExit(f"FATAL pool free {free_gb:.0f} GB < 150 GB")
    os.makedirs(os.path.join(dst, "code")); os.makedirs(os.path.join(dst, "setup")); os.makedirs(os.path.join(dst, "logs"))
    os.makedirs(os.path.join(dst, "tables"))
    man = {}
    for sub in ("code", "setup"):
        for f in sorted(os.listdir(os.path.join(src, sub))):
            p = os.path.join(src, sub, f)
            if not os.path.isfile(p) or f == "__pycache__" or f.endswith(".pyc"):
                continue
            if sub == "setup" and (f in SKIP_SETUP or f.startswith("seg")):
                continue
            man[f"{sub}/{f}"] = copy_verified(p, os.path.join(dst, sub, f))
    cj = glob.glob(os.path.join(dst, "setup", f"case_*_{N}.json"))
    if len(cj) != 1:
        raise SystemExit(f"FATAL case json for N={N}: {cj}")
    cj = cj[0]
    old = json.load(open(cj))
    t_end = float(old["general"]["end_time"]); dt_old = float(old["general"]["save_dt"])
    dt_new = t_end / a.nint
    # 1) every setup/case_*.json of the copy gets the new save_dt (the lane's build_case.py --check byte-compares all of
    #    them against what the builder writes, and the builder has ONE save_dt for every N); nothing else changes
    patched = []
    for c in sorted(glob.glob(os.path.join(dst, "setup", "case_*.json"))):
        o = json.load(open(c)); n = json.loads(json.dumps(o))
        n["general"]["save_dt"] = dt_new
        o2 = json.loads(json.dumps(o)); n2 = json.loads(json.dumps(n))
        o2["general"].pop("save_dt"); n2["general"].pop("save_dt")
        assert o2 == n2, "patched case differs beyond general.save_dt"
        txt = open(c).read()
        indent = 2 if '\n  "' in txt else (1 if '\n "' in txt else None)
        with open(c, "w", newline="\n") as f:
            json.dump(n, f, indent=indent)
            if txt.endswith("\n"):
                f.write("\n")
        assert json.load(open(c))["general"]["save_dt"] == dt_new
        patched.append(os.path.basename(c))
    # 2) the lane's case builder (single source of save_dt): the same literal replaced, so its --check stays meaningful
    pat = re.compile(r'((?:"save_dt"|\bsave_dt|\bSAVE_DT)\s*[:=]\s*)' + re.escape(repr(dt_old)) + r'(?![0-9])')
    code_patch = {}
    for f in ("build_case.py", "p3_cases.py"):
        p = os.path.join(dst, "code", f)
        if not os.path.exists(p):
            continue
        s0 = open(p).read()
        s1, k = pat.subn(lambda m: m.group(1) + repr(dt_new), s0)
        pat2 = re.compile(r'(\bEND_TIME,\s*SAVE_DT\s*=\s*[0-9.eE+-]+,\s*)' + re.escape(repr(dt_old)) + r'(?![0-9])')   # C03 lanes
        s1, k2 = pat2.subn(lambda m: m.group(1) + repr(dt_new), s1)
        k += k2
        print(f"patch {f}: {k - k2} + {k2} literal(s) {dt_old!r} -> {dt_new!r}", flush=True)
        if k:
            open(p, "w", newline="\n").write(s1)
            code_patch[f] = k
    if not code_patch:
        raise SystemExit(f"FATAL no save_dt literal {dt_old!r} found in build_case.py / p3_cases.py")
    # 3) run the lane's own builder check exactly as its run slurm does (no JAX device use: json + the case module)
    rs = [f for f in os.listdir(os.path.join(dst, "code")) if re.search(rf"(run{N}|chain{N})\.slurm$", f)] or \
         [f for f in os.listdir(os.path.join(dst, "code")) if f.endswith("_run.slurm")]
    check = None
    if rs:
        line = [l for l in open(os.path.join(dst, "code", rs[0])) if "build_case.py" in l and "--check" in l and not l.lstrip().startswith("#")]
        if line:
            cmd = line[0].split("||")[0].strip().replace("$PY", os.path.join(HOME, "env", "bin", "python")).replace("$D", HOME)
            r = subprocess.run(cmd, shell=True, cwd=os.path.join(dst, "code"), capture_output=True, text=True)
            check = (r.stdout + r.stderr).strip()[-300:]
            if r.returncode != 0 or "MISMATCH" in check:
                raise SystemExit(f"FATAL build_case --check on the patched copy: rc {r.returncode}: {check}")
    for s in ("output", "snapshots"):
        os.makedirs(os.path.join(pool, s), exist_ok=True)
        os.symlink(os.path.join(pool, s), os.path.join(dst, s))
    note = dict(purpose="group_meeting_plots_v2 denser-save re-run (Sanaa 2026-09-29): same set-up, only general.save_dt changed",
                source_run=os.path.relpath(src, HOME), case_json=os.path.basename(cj), end_time=t_end,
                save_dt_old=dt_old, save_dt_new=dt_new, n_intervals=a.nint, pool=pool,
                created=datetime.datetime.now().isoformat(timespec="seconds"), copied_sha256=man,
                case_json_sha256_after_patch=sha(cj), case_jsons_patched=patched, code_literals_patched=code_patch,
                build_case_check=check)
    json.dump(note, open(os.path.join(dst, "tables", "RERUN_NOTE.json"), "w"), indent=1)
    print(f"OK {a.case}__{a.run}: save_dt {dt_old} -> {dt_new!r} ({a.nint} intervals), {len(man)} files copied, code {code_patch}, check: {check}, dst {dst}")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
