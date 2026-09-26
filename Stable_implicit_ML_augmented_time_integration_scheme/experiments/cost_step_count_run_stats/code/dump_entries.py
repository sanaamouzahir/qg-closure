"""Login-safe (no jax): compact table of every entry file in a results store.
   python dump_entries.py [results_dir_name]"""
import glob, json, os, sys
from e2_paths import E2
d = os.path.join(E2, sys.argv[1] if len(sys.argv) > 1 else "results", "entries")
for p in sorted(glob.glob(os.path.join(d, "*.json")), key=os.path.getmtime):
    r = json.load(open(p))["row"]
    cd = r.get("count_detail")
    cd = json.dumps(cd, default=str)[:260] if cd is not None else ""
    f = lambda v: ("%.4g" % v) if isinstance(v, float) else str(v)
    print(" | ".join(f(r.get(k)) for k in ("entry_id", "status", "mean_ms", "std_ms", "compile_s", "peak_mem_GB",
                                           "count", "finished_utc")), "|", cd)
