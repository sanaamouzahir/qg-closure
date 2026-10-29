"""j2n_resume_driver.py -- test helper of test_job2N_newton_loop.py (laptop only, never run by a job).
    python -I j2n_resume_driver.py <code tree> <out.json> <stop_after> -- <train.py CLI argv ...>
Runs ml3d.g7.train._cli(argv) of the code tree <tree> (sys.path[0] = tree) with train.fit wrapped only to pass the test hook
stop_after (fit leaves after that epoch, as a preempted job would, its state saved).  Everything else -- the argv parsing,
the record loading, the arrays, the cfg built in fit, the resume check (train.py fit: S['cfg'] != cfg -> RuntimeError) --
is the tree's own code.  Writes {cfg, next_ep, state_existed, train_file, data_file} read back from the state pickle."""
import json
import os
import pickle
import sys

tree, out, stop_after = sys.argv[1], sys.argv[2], int(sys.argv[3])
assert sys.argv[4] == '--', sys.argv
argv = sys.argv[5:]
sys.path.insert(0, tree)
from ml3d.g7 import train as T  # noqa: E402
from ml3d.g7 import data as D  # noqa: E402

assert os.path.abspath(T.__file__).startswith(os.path.abspath(tree)), (T.__file__, tree)
real_fit = T.fit
seen = {}


def fit(*a, **k):
    seen['state_path'] = k.get('state_path')
    seen['state_existed'] = bool(k.get('state_path')) and os.path.exists(k['state_path'])
    if stop_after >= 0:
        k['stop_after'] = stop_after
    return real_fit(*a, **k)


T.fit = fit
rc = T._cli(argv)
with open(seen['state_path'], 'rb') as fh:
    S = pickle.load(fh)
with open(out, 'w') as fh:
    json.dump(dict(rc=rc, cfg=S['cfg'], next_ep=S['next_ep'], done=S['done'], state_existed=seen['state_existed'],
                   state_path=seen['state_path'], train_file=os.path.abspath(T.__file__),
                   data_file=os.path.abspath(D.__file__)), fh, indent=1)
print('driver: rc %s, next_ep %d, state existed %s' % (rc, S['next_ep'], seen['state_existed']))
