import sys, runpy, os, shutil
SRC = r"C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\experiments\X4_hem_novelty\inputs\bundle_v4\zip_novelty_calculations_3"
sys.path.insert(0, SRC)
# scripts read pkl files by relative name: copy needed pkls into cwd (read-only use of inputs)
for f in os.listdir(SRC):
    if f.endswith('.pkl') and not os.path.exists(f): shutil.copy(os.path.join(SRC, f), f)
sys.argv = [sys.argv[1]]
runpy.run_path(os.path.join(SRC, sys.argv[0]), run_name='__main__')
