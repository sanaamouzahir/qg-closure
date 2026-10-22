"""Plots for the M=256 reference-field npz files (vis lane, Deliverable A, plotting half).

Independent of reference_fields.py: reads the npz files directly.

Input layout:  <out_root>/npz/<owner_group>/<family>/<label>.npz
Outputs:       <out_root>/png/<owner_group>/<family>/<label>__<field>_spacetime.png
               <out_root>/png/<owner_group>/<family>/<label>__u_lines.png
               <out_root>/md/<owner_group>/<family>/<label>.md          (caption; written last = done marker)
               <out_root>/video/<owner_group>/<family>/<label>__u.mp4   (only with --video and ffmpeg present)
               <out_root>/json/plot_failed/<label>.json                 (one per failure)

Plot rules: PNG only, dpi 150, imshow interpolation='gaussian', 'seismic' with symmetric limits only when the
field takes both signs, 'viridis' otherwise, raw units, axis labels + colorbar only (no titles, text, legends).
Canvas text (Sanaa rulings R1/R2, 21 Oct): no code names (no family codes, no field keys); every axis / colourbar label is
mathtext and carries its formula as the code computes it (field_labels; sources cited there). The family in words goes
to the caption md (ml/artefact_vis.family_words).

Aspect choice for the space-time maps: TRUE physical aspect, always (Sanaa 21 Oct: never stretch). imshow in data
units with aspect='equal' (one unit of t is as long as one unit of x on the page); the figure size follows T/L so a
thin (T << L) or tall map keeps its shape; the colourbar goes below a flat map (T/L < 0.5), right of the others.

CLI:
  python -m HighOrderIntegration.benchmark.reference_fields_plots plan [--out DIR] [--groups g1,g2] [--limit K]
                                                                       [--settings-file F | --all] [--force]
  python -m HighOrderIntegration.benchmark.reference_fields_plots run  [--out DIR] [--pool N] [--groups g1,g2]
                                                                       [--limit K] [--settings-file F | --all]
                                                                       [--force] [--video]
Selection = the SAME as stage 1 (reference_fields.run): subset_settings() by default, settings_from_file(F) with
--settings-file, settings() with --all; then --groups (kept when any of the setting's groups is listed, exactly as
reference_fields.run filters), then the first K (--limit) in selection order. Each row maps to its npz through
reference_fields.npz_path(out, row, 256); selected settings whose npz is missing are skipped and counted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm, colors  # noqa: E402

from ..ml.artefact_vis import family_words  # noqa: E402  (stdlib-only at module level; plain-words family names)

FIELDS = ("u", "kappa", "vel")
FIELD_DESC = {
    "u": "state u(x, t)",
    "kappa": "diffusivity kappa(u(x, t))",
    "vel": "velocity field of the family at u(x, t)",
}
DPI = 150
N_LINES = 5
FLAT = 0.5          # T/L below this: horizontal colourbar under the map (layout only; the aspect stays true)

# state symbol per family, as the equation docstrings write it: equations/lowmach.py:5 (T), equations/advection.py:4
# (theta); every other family u (equations/conduction.py:3, equations/burgers.py:3,8)
STATE_SYMBOL = {"F5": "T", "F6": r"\theta"}


def field_labels(fam):
    """mathtext labels (with formula) of the plotted fields of family `fam`; no code names (rulings R1/R2).
    u     : the state at cell centres (reference_fields.py:244)
    kappa : eq.kappa = operators.kappa_of: kappa0 u^n (equations/operators.py:15-17; reference_fields.py:247-249)
    vel   : F6 prescribed a(x,t) = A sin(x) e^{-nu t} (equations/advection.py:20 a_face), centred 0.5 (a_{i+1/2}+a_{i-1/2})
            (reference_fields.py:251-255); F5 diagnostic velocity with u_x = (gamma-1)/(gamma p0) [(kappa T_x)_x + Q - <Q>],
            zero mean (equations/lowmach.py:40-42, 69-71), centred the same way (reference_fields.py:256-260)"""
    v = STATE_SYMBOL.get(str(fam), "u")
    if fam == "F6":
        vel = r"$a(x,t)=A\sin(x)\,e^{-\nu t}$"
    elif fam == "F5":
        vel = r"$u(x,t),\ u_x=\frac{\gamma-1}{\gamma p_0}[(\kappa T_x)_x+Q-\langle Q\rangle]$"
    else:
        vel = r"$a(x,t)$"
    return {"u": r"$%s(x,t)$" % v, "kappa": r"$\kappa(%s)=\kappa_0%s^n$" % (v, v), "vel": vel,
            "x": r"$x$", "t": r"$t$"}


# ----------------------------------------------------------------------------------------------------------- io
def _s(v):
    """npz scalar/string -> python str."""
    a = np.asarray(v)
    return str(a.item()) if a.shape == () else str(a)


def _j(v, default):
    try:
        return json.loads(_s(v))
    except Exception:
        return default


def load(npz_path):
    with np.load(npz_path, allow_pickle=False) as z:
        keys = set(z.files)
        d = {k: np.asarray(z[k]) for k in ("x", "t") if k in keys}
        d["fields"] = {f: np.asarray(z[f], dtype=np.float64) for f in FIELDS if f in keys}
        meta = {}
        for k in ("label", "family", "owner_group", "M", "T", "frames"):
            if k in keys:
                meta[k] = _s(z[k])
        for k, dflt in (("groups", []), ("params", {}), ("kwargs", {}), ("fields", {}), ("ref_meta", {}),
                        ("checks", {}), ("provenance", {})):
            meta[k] = _j(z[k], dflt) if k in keys else dflt
    d["meta"] = meta
    return d


def _rel_parts(npz_path, out_root):
    rel = Path(npz_path).resolve().relative_to((Path(out_root) / "npz").resolve())
    og = rel.parts[0] if len(rel.parts) >= 3 else "unknown_group"
    fam = rel.parts[1] if len(rel.parts) >= 3 else "unknown_family"
    return og, fam, rel.stem


def outputs_for(npz_path, out_root, fields_present):
    og, fam, label = _rel_parts(npz_path, out_root)
    png = Path(out_root) / "png" / og / fam
    md = Path(out_root) / "md" / og / fam / f"{label}.md"
    pngs = {f: png / f"{label}__{f}_spacetime.png" for f in fields_present}
    if "u" in fields_present:
        pngs["u_lines"] = png / f"{label}__u_lines.png"
    return og, fam, label, pngs, md


def _descriptions(meta):
    """field descriptions from the npz 'fields' json (fallback: generic). When u is the temperature (F5), say T."""
    fj = meta.get("fields", {}) if isinstance(meta.get("fields"), dict) else {}
    desc = {f: str(fj.get(f, FIELD_DESC[f])) for f in FIELDS}
    temp = str(fj.get("u", "")).lower().startswith("temperature")
    names = {f: f for f in FIELDS}
    if temp:
        desc["kappa"] = ("transport law kappa(T) = k0 T^n (eq.kappa evaluated on the temperature T)"
                         if "kappa" in fj else desc["kappa"])
        names["u"] = "T"
    extra = [k for k in fj if k not in FIELDS and k not in ("x", "t")]
    return desc, names, extra


def _field_keys(npz_path):
    with np.load(npz_path, allow_pickle=False) as z:
        return [f for f in FIELDS if f in z.files]


def is_done(npz_path, out_root):
    """Done iff the caption md and every PNG this setting can make exist and are newer than the npz.
    PNGs skipped for non-finite data are recorded in the md, so they are not required."""
    _, _, _, pngs, md = outputs_for(npz_path, out_root, _field_keys(npz_path))
    t0 = os.path.getmtime(npz_path)
    if not md.exists() or md.stat().st_mtime < t0:
        return False
    txt = md.read_text(encoding="utf-8")
    for p in pngs.values():
        if f"SKIPPED {p.name}" in txt:
            continue
        if not p.exists() or p.stat().st_mtime < t0:
            return False
    return True


# ------------------------------------------------------------------------------------------------------ plotting
def _cmap_limits(a):
    lo, hi = float(np.min(a)), float(np.max(a))
    if lo < 0.0 < hi:
        m = max(-lo, hi)
        return "seismic", -m, m, True
    if lo == hi:
        hi = lo + (abs(lo) * 1e-12 or 1e-12)
    return "viridis", lo, hi, False


def _phys_aspect(x, t):
    L = float(x[-1] - x[0]) if x.size > 1 else 1.0
    T = float(t[-1] - t[0]) if t.size > 1 else 1.0
    return T / L if L > 0 else 1.0


def plot_spacetime(x, t, a, label, path, xlabel=r"$x$", tlabel=r"$t$"):
    """space-time map at TRUE aspect: data units, aspect='equal' (no box clip, no stretch)"""
    cmap, vmin, vmax, signed = _cmap_limits(a)
    phys = _phys_aspect(x, t)
    flat = phys < FLAT
    w = 6.0 if phys <= 2.0 else max(2.0, 12.0 / phys)     # tall maps: narrower page, same true aspect
    h = w * phys
    fig, ax = plt.subplots(figsize=(w + (0.0 if flat else 1.2), h + (1.4 if flat else 0.8)))
    im = ax.imshow(a, origin="lower", extent=[float(x[0]), float(x[-1]), float(t[0]), float(t[-1])],
                   interpolation="gaussian", aspect="equal", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(tlabel)
    # colourbar axes in fixed inches (a thin true-aspect map would otherwise make a relative pad hide the x label)
    from mpl_toolkits.axes_grid1 import make_axes_locatable, axes_size
    div = make_axes_locatable(ax)
    cax = (div.append_axes("bottom", size=axes_size.Fixed(0.15), pad=axes_size.Fixed(0.6)) if flat
           else div.append_axes("right", size=axes_size.Fixed(0.18), pad=axes_size.Fixed(0.12)))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal" if flat else "vertical")
    cb.set_label(label)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return dict(cmap=cmap, vmin=vmin, vmax=vmax, signed=signed, phys_aspect=phys, colorbar="below" if flat else "right of")


def line_indices(F, n=N_LINES):
    return sorted(set(int(round(i)) for i in np.linspace(0, F - 1, min(n, F))))


def plot_lines(x, t, u, path, ylabel=r"$u(x,t)$", xlabel=r"$x$", tlabel=r"$t$"):
    idx = line_indices(u.shape[0])
    norm = colors.Normalize(vmin=float(t[0]), vmax=float(t[-1]) if t[-1] > t[0] else float(t[0]) + 1.0)
    cmap = matplotlib.colormaps["viridis"]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for i in idx:
        ax.plot(x, u[i], color=cmap(norm(float(t[i]))), lw=1.4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax)
    cb.set_label(tlabel)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return idx


def write_video(x, t, u, path, ylabel=r"$u(x,t)$", xlabel=r"$x$"):
    """mp4 of u frames via ffmpeg (caller checks availability). Frames rendered to a temp dir."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lo, hi = float(np.min(u)), float(np.max(u))
    pad = 0.05 * (hi - lo or 1.0)
    with tempfile.TemporaryDirectory() as td:
        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        (ln,) = ax.plot(x, u[0], color="k", lw=1.4)
        ax.set_xlim(float(x[0]), float(x[-1]))
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        for i in range(u.shape[0]):
            ln.set_ydata(u[i])
            fig.savefig(os.path.join(td, f"f{i:05d}.png"), dpi=100)
        plt.close(fig)
        subprocess.run([shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-framerate", "20",
                        "-i", os.path.join(td, "f%05d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-pix_fmt", "yuv420p", str(path)], check=True)


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _code_provenance():
    me = Path(__file__).resolve()
    commit = "unknown"
    for parent in me.parents:
        c = parent / "DEPLOYED_COMMIT.txt"
        if c.exists():
            commit = c.read_text().strip()
            break
    return dict(plot_module=str(me.name), plot_module_sha256=_sha256(me), plot_deployed_commit=commit)


def plot_setting(npz_path, out_root, video=False):
    npz_path = Path(npz_path)
    d = load(npz_path)
    x, t, meta = d["x"].astype(np.float64), d["t"].astype(np.float64), d["meta"]
    og, fam, label, pngs, md = outputs_for(npz_path, out_root, list(d["fields"]))
    made, skipped, info = [], [], {}
    desc, names, _ = _descriptions(meta)
    lab = field_labels(meta.get("family", fam))
    for f, a in d["fields"].items():
        if a.ndim != 2 or a.shape != (t.size, x.size):
            skipped.append((pngs[f].name, f"shape {a.shape} != (F={t.size}, M={x.size})"))
            continue
        if not np.all(np.isfinite(a)):
            skipped.append((pngs[f].name, f"{int(np.size(a) - np.isfinite(a).sum())} non-finite values"))
            if f == "u":
                skipped.append((pngs["u_lines"].name, "u has non-finite values"))
            continue
        info[f] = plot_spacetime(x, t, a, lab[f], pngs[f], lab["x"], lab["t"])
        info[f]["label"] = lab[f]
        made.append(pngs[f].name)
        if f == "u":
            info["u_lines_idx"] = plot_lines(x, t, a, pngs["u_lines"], lab["u"], lab["x"], lab["t"])
            info["u_lines_label"] = lab["u"]
            made.append(pngs["u_lines"].name)
    vid = None
    if video and "u" in info and shutil.which("ffmpeg"):
        vid = Path(out_root) / "video" / og / fam / f"{label}__u.mp4"
        write_video(x, t, d["fields"]["u"], vid, lab["u"], lab["x"])
    _write_caption(md, npz_path, d, label, og, fam, pngs, made, skipped, info, vid)
    return dict(label=label, made=made, skipped=[s[0] for s in skipped])


def _fmt(v):
    return json.dumps(v, sort_keys=True, default=str)


def _write_caption(md, npz_path, d, label, og, fam, pngs, made, skipped, info, vid):
    x, t, meta = d["x"], d["t"], d["meta"]
    F, M = t.size, x.size
    desc, names, extra = _descriptions(meta)
    dt = float(np.mean(np.diff(t))) if F > 1 else float("nan")
    L = []
    L.append(f"# {meta.get('label', label)}\n")
    L.append(f"- Source npz: `{npz_path.name}` (sha256 `{_sha256(npz_path)}`)")
    fam_code = meta.get("family", fam)
    L.append(f"- Family: {family_words(fam_code)} (code `{fam_code}` = folder name; the canvases carry no code names); "
             f"owner group: {meta.get('owner_group', og)}; "
             f"all groups containing this setting: {', '.join(map(str, meta.get('groups', []))) or 'not recorded'}")
    L.append(f"- Grid: M = {M} points, x in [{float(x[0]):.6g}, {float(x[-1]):.6g}]")
    L.append(f"- Time sampling: F = {F} frames evenly spaced in [{float(t[0]):.6g}, {float(t[-1]):.6g}] "
             f"(T = {meta.get('T', t[-1])}), frame spacing {dt:.6g}")
    L.append(f"- Physics parameters: `{_fmt(meta.get('params', {}))}`")
    L.append(f"- Equation kwargs: `{_fmt(meta.get('kwargs', {}))}`")
    L.append(f"- Fields plotted: {', '.join(d['fields']) or 'none'}; all values in raw (solver) units, "
             f"no normalisation.")
    for f in d["fields"]:
        cl = field_labels(fam_code).get(f, names[f])
        L.append(f"  - `{f}` (colourbar label `{cl}`): {desc[f]}")
    for k in extra:
        L.append(f"  - `{k}` is stored in the npz but not plotted: {meta['fields'][k]}")
    L.append("")
    L.append("## Figures\n")
    for f in d["fields"]:
        p = pngs[f]
        if f not in info:
            continue
        i = info[f]
        cm_txt = (f"diverging 'seismic', symmetric limits +/-{i['vmax']:.6g} (field takes both signs)"
                  if i["signed"] else f"sequential 'viridis', limits [{i['vmin']:.6g}, {i['vmax']:.6g}] "
                                      f"(field does not change sign)")
        asp = (f"true physical aspect T/L = {i['phys_aspect']:.4g} (one unit of t is as long as one unit of x; "
               f"no stretch), colourbar {i['colorbar']} the map")
        L.append(f"- `{p.name}`: space-time map of {desc[f]}; horizontal axis x, vertical axis t "
                 f"(t = 0 at the bottom); colour = {i['label']} in raw units, {cm_txt}; gaussian display "
                 f"interpolation of the {F} x {M} samples; {asp}.")
    if "u_lines_idx" in info:
        idx = info["u_lines_idx"]
        ts = ", ".join(f"{float(t[k]):.6g}" for k in idx)
        L.append(f"- `{pngs['u_lines'].name}`: {info.get('u_lines_label', names['u'])} against x at {len(idx)} times t = {ts} (frame indices "
                 f"{', '.join(map(str, idx))}, evenly spread, including t = 0 and t = T); one line per time, "
                 f"line colour = t on the 'viridis' colourbar; raw units.")
    for name, why in skipped:
        L.append(f"- SKIPPED {name}: {why}")
    if vid is not None:
        L.append(f"- Video `{vid.name}` (in video/): u(x) frame by frame, 20 frames/s.")
    L.append("\n## Checks recorded by the reference builder\n")
    checks = meta.get("checks", {})
    if isinstance(checks, dict) and checks:
        for k, v in checks.items():
            if isinstance(v, bool):
                L.append(f"- {k}: {'PASSED' if v else 'FAILED'}")
            elif isinstance(v, dict) and "passed" in v:
                rest = {a: b for a, b in v.items() if a != "passed"}
                L.append(f"- {k}: {'PASSED' if v['passed'] else 'FAILED'} {_fmt(rest)}")
            else:
                L.append(f"- {k}: {_fmt(v)}")
    else:
        L.append(f"- none recorded ({_fmt(checks)})")
    L.append("\n## Reference solve metadata\n")
    L.append(f"`{_fmt(meta.get('ref_meta', {}))}`\n")
    L.append("## Provenance\n")
    prov = meta.get("provenance", {})
    commit = prov.get("commit", prov.get("deployed_commit", "not recorded")) if isinstance(prov, dict) else "?"
    L.append(f"- Reference data commit: {commit}")
    L.append(f"- Reference data provenance: `{_fmt(prov)}`")
    L.append(f"- Plot code: `{_fmt(_code_provenance())}`")
    L.append(f"- Plotted: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------------------------- driver
def _split_groups(groups):
    """--groups arrives as one comma string from the .sh, or as a list (each item may hold commas)."""
    if not groups:
        return None
    items = [groups] if isinstance(groups, str) else list(groups)
    out = [g.strip() for it in items for g in str(it).split(",") if g.strip()]
    return out or None


def selected_npz(out_root, groups=None, limit=None, settings_file=None, all_pool=False, rf=None):
    """npz paths of the SAME selection as stage 1 (reference_fields.run). Returns (present, missing)."""
    if rf is None:
        from . import reference_fields as rf  # lazy: only the selection needs it
    if all_pool:
        sel = rf.settings()
    elif settings_file:
        sel = rf.settings_from_file(settings_file)
    else:
        sel = rf.subset_settings()
    gs = _split_groups(groups)
    if gs:
        gs = set(gs)
        sel = [r for r in sel if gs & set(r["groups"])]
    if limit is not None:
        sel = sel[: int(limit)]
    present, missing = [], []
    for r in sel:
        p = Path(rf.npz_path(str(out_root), r, 256))
        if ".tmp" in p.name:
            continue
        (present if p.exists() else missing).append(p)
    return present, missing


def find_npz(out_root, groups=None, limit=None):
    """scan mode (tests / ad hoc): every npz under out_root/npz."""
    base = Path(out_root) / "npz"
    files = sorted(f for f in base.glob("*/*/*.npz") if ".tmp" not in f.name) if base.exists() else []
    groups = _split_groups(groups)
    if groups:
        g = set(groups)
        files = [f for f in files if f.relative_to(base).parts[0] in g]
    if limit is not None:
        files = files[: int(limit)]
    return files


def _job(args):
    npz, out_root, video = args
    try:
        return ("ok", str(npz), plot_setting(npz, out_root, video=video))
    except Exception as e:  # logged, never fatal
        fd = Path(out_root) / "json" / "plot_failed"
        fd.mkdir(parents=True, exist_ok=True)
        rec = dict(npz=str(npz), error=repr(e), traceback=traceback.format_exc(),
                   time=time.strftime("%Y-%m-%d %H:%M:%S"))
        (fd / f"{Path(npz).stem}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        return ("fail", str(npz), repr(e))


def _files(out_root, groups, limit, settings_file, all_pool, scan, rf):
    if scan:
        return find_npz(out_root, groups, limit), []
    return selected_npz(out_root, groups, limit, settings_file, all_pool, rf)


def plan(out_root, groups=None, limit=None, force=False, settings_file=None, all_pool=False, scan=False, rf=None):
    files, missing = _files(out_root, groups, limit, settings_file, all_pool, scan, rf)
    todo = [f for f in files if force or not is_done(f, out_root)]
    n_png = sum(len(outputs_for(f, out_root, _field_keys(f))[3]) for f in todo)
    print(f"[plan] out_root={out_root}")
    src = "scan of npz/" if scan else ("all pool" if all_pool else (settings_file or "subset_settings()"))
    print(f"[plan] selection: {src}; npz found: {len(files)}; selected but npz missing (skipped): {len(missing)}")
    print(f"[plan] to plot: {len(todo)}; already done: {len(files) - len(todo)}")
    print(f"[plan] PNGs to make: {n_png}; captions to write: {len(todo)}")
    print(f"[plan] ffmpeg: {'present' if shutil.which('ffmpeg') else 'absent (frames only)'}")
    return files, todo, missing


def run(out_root, pool=1, groups=None, limit=None, force=False, video=False, settings_file=None, all_pool=False,
        scan=False, rf=None):
    files, todo, missing = plan(out_root, groups, limit, force, settings_file, all_pool, scan, rf)
    if video and not shutil.which("ffmpeg"):
        print("no ffmpeg: frames only")
        video = False
    jobs = [(f, str(out_root), video) for f in todo]
    t0 = time.time()
    if pool and pool > 1 and len(jobs) > 1:
        with Pool(int(pool)) as p:
            res = p.map(_job, jobs, chunksize=1)
    else:
        res = [_job(j) for j in jobs]
    ok = [r for r in res if r[0] == "ok"]
    bad = [r for r in res if r[0] == "fail"]
    n_png = sum(len(r[2]["made"]) for r in ok)
    n_skip = sum(len(r[2]["skipped"]) for r in ok)
    print(f"[run] done in {time.time() - t0:.1f}s: plotted {len(ok)}, failed {len(bad)}, "
          f"skipped-as-done {len(files) - len(todo)}, skipped-npz-missing {len(missing)}; PNGs written {n_png}; PNGs skipped (non-finite/shape) {n_skip}")
    for r in bad:
        print(f"[run] FAILED {r[1]}: {r[2]} (see json/plot_failed/)")
    return dict(ok=len(ok), failed=len(bad), skipped_done=len(files) - len(todo), missing=len(missing), pngs=n_png)


def _default_out():
    from . import reference_fields as rf  # same default as stage 1
    return rf.default_out()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="reference_fields_plots")
    ap.add_argument("cmd", choices=["plan", "run"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--pool", type=int, default=1)
    ap.add_argument("--groups", nargs="*", default=None, help="comma string and/or list")
    sx = ap.add_mutually_exclusive_group()
    sx.add_argument("--settings-file", default=None)
    sx.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args(argv)
    out = a.out or _default_out()
    if a.cmd == "plan":
        plan(out, a.groups, a.limit, a.force, a.settings_file, a.all)
        return 0
    r = run(out, a.pool, a.groups, a.limit, a.force, a.video, a.settings_file, a.all)
    return 1 if r["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
