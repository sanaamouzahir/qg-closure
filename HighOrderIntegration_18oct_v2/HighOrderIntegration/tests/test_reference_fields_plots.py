"""Tiny synthetic test for benchmark/reference_fields_plots.py (2 fake npz, F=7, M=16) + static plot-rule check."""
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from HighOrderIntegration.benchmark import reference_fields_plots as rfp


def _fake(root, og, fam, label, u, kappa=None, vel=None, fields=None, p0=False):
    F, M = u.shape
    d = root / "npz" / og / fam
    d.mkdir(parents=True, exist_ok=True)
    kw = dict(x=np.linspace(0.0, 1.0, M), t=np.linspace(0.0, 0.1, F), u=u, label=label, family=fam,
              owner_group=og, groups=json.dumps([og, "T1"]), params=json.dumps({"nu": 0.01}),
              kwargs=json.dumps({}), M=M, T=0.1, frames=F, ref_meta=json.dumps({"rtol": 1e-12}),
              checks=json.dumps({"final_frame_vs_cache": {"passed": True, "max_diff": 1e-15}, "finite": True}),
              provenance=json.dumps({"commit": "abc123"}))
    if fields is not None:
        kw["fields"] = json.dumps(fields)
    if p0:
        kw["p0"] = np.ones(F)
    if kappa is not None:
        kw["kappa"] = kappa
    if vel is not None:
        kw["vel"] = vel
    p = d / f"{label}.npz"
    np.savez(p, **kw)
    return p


def test_plots_and_static_rules():
    F, M = 7, 16
    x = np.linspace(0, 1, M)
    t = np.linspace(0, 0.1, F)[:, None]
    signed = np.sin(2 * np.pi * x)[None, :] * np.exp(-t)
    pos = 1.0 + 0.5 * np.cos(2 * np.pi * x)[None, :] * np.exp(-t)
    bad_vel = signed.copy()
    bad_vel[3, 4] = np.nan
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _fake(root, "train", "F1", "F1_signed_t0.1", signed, kappa=pos, vel=bad_vel)
        _fake(root, "val", "F2", "F2_pos_t0.1", pos)
        _fake(root, "T1", "F5", "F5_temp_t0.1", pos, kappa=pos ** 2, p0=True,
              fields={"u": "temperature T(x, t) (state slots 0..M-1)", "p0": "thermodynamic pressure p0(t)",
                      "kappa": "transport law kappa(u) = kappa0 u^n (eq.kappa)"})
        (root / "npz/val/F2/F2_pos_t0.1.tmp123.npz").write_bytes(b"partial")
        r = rfp.run(root, pool=2, scan=True)
        assert r["ok"] == 3 and r["failed"] == 0, r
        md5 = (root / "md/T1/F5/F5_temp_t0.1.md").read_text(encoding="utf-8")
        assert "temperature T" in md5 and "k0 T^n" in md5 and "`p0` is stored in the npz but not plotted" in md5
        assert not list((root / "png").rglob("*p0*"))
        png = root / "png"
        for rel in ["train/F1/F1_signed_t0.1__u_spacetime.png", "train/F1/F1_signed_t0.1__kappa_spacetime.png",
                    "train/F1/F1_signed_t0.1__u_lines.png", "val/F2/F2_pos_t0.1__u_spacetime.png",
                    "val/F2/F2_pos_t0.1__u_lines.png"]:
            assert (png / rel).exists(), rel
        assert not (png / "train/F1/F1_signed_t0.1__vel_spacetime.png").exists()
        md1 = (root / "md/train/F1/F1_signed_t0.1.md").read_text(encoding="utf-8")
        md2 = (root / "md/val/F2/F2_pos_t0.1.md").read_text(encoding="utf-8")
        assert "SKIPPED F1_signed_t0.1__vel_spacetime.png" in md1
        assert "seismic" in md1 and "viridis" in md2 and "seismic" not in md2.split("## Figures")[1].split("##")[0]
        assert "PASSED" in md1 and "abc123" in md1 and "true physical aspect" in md1 and "stretched" not in md1
        assert "heated nonlinear conduction" in md1 and r"$\kappa(T)=\kappa_0T^n$" in md5
        # resume: second run plots nothing
        r2 = rfp.run(root, pool=1, scan=True)
        assert r2["ok"] == 0 and r2["skipped_done"] == 3, r2
        r3 = rfp.run(root, pool=1, force=True, limit=1, scan=True)
        assert r3["ok"] == 1
        # comma-string groups (as the .sh passes them)
        assert rfp._split_groups(["train,val"]) == ["train", "val"] and rfp._split_groups("T1") == ["T1"]
        assert len(rfp.find_npz(root, groups=["train,val"])) == 2
        # selection mode with a stand-in reference_fields: groups filter on r['groups'], first K in order, missing
        rows = [dict(owner_group="val", family="F2", key="F2_pos_t0.1", groups=["val"]),
                dict(owner_group="train", family="F1", key="F1_signed_t0.1", groups=["train", "T1"]),
                dict(owner_group="train", family="F1", key="F1_absent_t0.1", groups=["train"]),
                dict(owner_group="T1", family="F5", key="F5_temp_t0.1", groups=["T1"])]

        class RF:
            subset_settings = staticmethod(lambda: rows)
            settings = staticmethod(lambda: rows)
            settings_from_file = staticmethod(lambda f: rows[:1])

            @staticmethod
            def npz_path(out, row, M):
                return str(Path(out) / "npz" / row["owner_group"] / row["family"] / (row["key"] + ".npz"))

        pres, miss = rfp.selected_npz(root, groups="train,val", limit=3, rf=RF)
        assert [q.stem for q in pres] == ["F2_pos_t0.1", "F1_signed_t0.1"] and [q.stem for q in miss] == ["F1_absent_t0.1"]
        pres, miss = rfp.selected_npz(root, groups=["T1"], rf=RF)
        assert [q.stem for q in pres] == ["F1_signed_t0.1", "F5_temp_t0.1"] and not miss
        pres, _ = rfp.selected_npz(root, settings_file="x.json", rf=RF)
        assert [q.stem for q in pres] == ["F2_pos_t0.1"]
        r4 = rfp.run(root, pool=1, force=True, groups="train,val", rf=RF)
        assert r4["ok"] == 2 and r4["missing"] == 1, r4
    # static plot-rule check on the module source
    src = Path(rfp.__file__).read_text(encoding="utf-8")
    calls = [m.start() for m in re.finditer(r"\.imshow\(", src)]
    assert calls, "no imshow found"
    for s in calls:
        depth, i = 0, src.index("(", s)
        for j in range(i, len(src)):
            depth += {"(": 1, ")": -1}.get(src[j], 0)
            if depth == 0:
                break
        call = src[s:j + 1]
        assert re.search(r"interpolation\s*=\s*[\"']gaussian[\"']", call), call
    bad = re.findall(r"\.(set_title|suptitle|text|annotate|legend|figtext)\(", src)
    assert not bad, bad
    # true aspect (Sanaa 21 Oct): data-unit imshow with aspect='equal', no box clip / auto stretch
    assert re.search(r"aspect=\"equal\"", src) and "set_box_aspect" not in src and 'aspect="auto"' not in src
    # rulings R1/R2: mathtext labels with formulas, no code names on the canvas
    from HighOrderIntegration.ml.artefact_vis import check_label
    for fam in ("F1", "F2", "F3", "F4", "F5", "F6", "unknown_family"):
        for k, v in rfp.field_labels(fam).items():
            assert v.startswith("$") and check_label(v) and not re.search(r"F[0-9]", v), (fam, k, v)
    assert "kappa_0" in rfp.field_labels("F1")["kappa"] and "theta" in rfp.field_labels("F6")["u"]
    assert not re.findall(r"set_[xy]label\(\s*[\"'][^$]", src) and not re.findall(r"cb\.set_label\(\s*[\"']", src)


if __name__ == "__main__":
    test_plots_and_static_rules()
    print("PASS test_reference_fields_plots")
