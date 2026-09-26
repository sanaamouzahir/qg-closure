"""Negative tests of the P3 guards (each must REFUSE / FAIL; a guard that cannot fail certifies nothing, L026):
  1. a geometry profile figure overlaying runs of two geometries raises ValueError
  2. a family mixing P3 (geometry) runs and P1/P2 runs raises ValueError
  3. check_plots FAILs a copy of the toy SLAB run whose history_x_s sidecar plots a number where x_s is undefined (t = 0)
  4. check_plots FAILs a copy whose profiles_rho sidecar lacks the IC parameter T_s in its definitions block
  5. check_plots FAILs a copy whose profiles_T sidecar records another geometry

    PYTHONPATH=tools python tools/runplots/tests/p3_guards.py <p3 toy base> [<legacy toy base>]
<p3 toy base> = the base of tests/make_toy_run_p3.py after make_runjson + make_plots; exit 1 if any guard did not fire.
"""
import glob, importlib.util, json, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from runplots.loaders import Run
from runplots import figures as FIG, make_plots as MP, conventions as C

spec = importlib.util.spec_from_file_location("check_plots", os.path.join(HERE, "..", "tools", "check_plots.py"))
CP = importlib.util.module_from_spec(spec); spec.loader.exec_module(CP)

base = sys.argv[1]
legacy = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(base)), "legacy")
run = lambda lane: glob.glob(os.path.join(base, "cases", f"toy_{lane}", "runs", "N32"))[0]
fails = []


def expect_raise(name, f):
    try:
        f()
    except ValueError as e:
        print(f"PASS {name}: refused ({e})")
        return
    fails.append(name); print(f"FAIL {name}: not refused")


tmp = tempfile.mkdtemp(prefix="rp_guard_")
C.apply_style()
tgv, kh = Run(run("TGV_k2")), Run(run("KH_k1"))
expect_raise("1 mixed-geometry profile", lambda: FIG.geo_profiles_figure(tgv, "rho", C.plot_paths(os.path.join(tmp, "x")), "t", [0], overlays=[kh]))
leg = sorted(glob.glob(os.path.join(legacy, "cases", "*", "runs", "*")))
if leg:
    expect_raise("2 P3 + P1/P2 family", lambda: MP.family(os.path.join(tmp, "fam"), [run("TGV_k2"), leg[0]]))
else:
    fails.append("2 (no legacy toy found)"); print("FAIL 2: no legacy toy run to mix")


def tampered(name, rel, edit):
    src = run("SLABp_k1")
    dst = os.path.join(tmp, name, "cases", "toy_SLABp_k1", "runs", "N32")
    shutil.copytree(src, dst)
    p = os.path.join(dst, "plots", "json", rel)
    d = json.load(open(p)); edit(d); json.dump(d, open(p, "w"))
    ok = CP.check(dst)
    if ok: fails.append(name); print(f"FAIL {name}: check_plots passed a tampered sidecar")
    else: print(f"PASS {name}: check_plots failed as it must")


def plot_t0(d):
    c = d["curves"][0]; assert c["values"][0] is None, "toy SLAB x_s at t = 0 should be a gap"; c["values"][0] = 0.05


tampered("3 x_s plotted at t = 0", "history_x_s.json", plot_t0)
tampered("4 T_s missing from the block", "profiles_rho.json",
         lambda d: d.update(definitions=d["definitions"].replace("$T_s=", "$T_{\\mathrm{x}}=")))
tampered("5 profile geometry", "profiles_T.json", lambda d: d.update(geometry="shear_y"))
shutil.rmtree(tmp, ignore_errors=True)
print("guards:", "ALL FIRED" if not fails else f"NOT FIRED {fails}")
sys.exit(1 if fails else 0)
