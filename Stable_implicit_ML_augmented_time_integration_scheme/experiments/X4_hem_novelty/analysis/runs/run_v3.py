import sys, runpy, os
D = r"C:/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X4_hem_novelty/inputs/novelty_v3"
sys.path.insert(0, D)
s = os.path.join(D, sys.argv[1])
sys.argv = [s]
runpy.run_path(s, run_name='__main__')
