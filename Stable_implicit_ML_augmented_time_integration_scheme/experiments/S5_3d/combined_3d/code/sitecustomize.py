"""sitecustomize.py -- the combined 3-D job's GPU slot limit (combined_3d/PLAN.md section 5).  Scheduling only: no
number path is touched.  Copied by c3d.slurm into a folder outside the repository tree and put on PYTHONPATH for the
stage-2 processes only (C3D_SEM_DIR set); every python process of every stage-2 chain then takes ONE of C3D_SLOTS slot
locks (fcntl.flock on <dir>/slot<i>) before its first line runs and holds it until it exits.  A 'retime' process (its
command line holds the word retime) is the full jobs' "retime ALONE": it first waits until every active chain is in its
retime phase or finished (<dir>/active_<X> each have a retime_<X> or done_<X> beside them; X = C3D_CHAIN), then takes
EVERY slot (in order: no deadlock), so it runs alone on the GPU.  Without C3D_SEM_DIR this file does nothing."""
import os


def _take():
    d = os.environ.get("C3D_SEM_DIR")
    if not d or os.environ.get("C3D_SEM_HELD"):        # a child of a slot holder runs under its parent's slot
        return
    import fcntl
    import time
    n = int(os.environ.get("C3D_SLOTS", "4"))
    try:
        argv = open("/proc/self/cmdline", "rb").read().split(b"\0")
    except OSError:
        argv = []
    held = []
    if b"retime" in argv:
        me = os.environ.get("C3D_CHAIN", "")
        if me:
            open(os.path.join(d, "retime_%s" % me), "a").close()
        while True:
            act = [f[len("active_"):] for f in os.listdir(d) if f.startswith("active_")]
            if all(os.path.exists(os.path.join(d, "retime_%s" % x)) or os.path.exists(os.path.join(d, "done_%s" % x))
                   for x in act):
                break
            time.sleep(20)
        for i in range(n):
            fh = open(os.path.join(d, "slot%d" % i), "a")
            fcntl.flock(fh, fcntl.LOCK_EX)
            held.append(fh)
    else:
        while not held:
            for i in range(n):
                fh = open(os.path.join(d, "slot%d" % i), "a")
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held.append(fh)
                    break
                except OSError:
                    fh.close()
            if not held:
                time.sleep(5)
    os.environ["C3D_SEM_HELD"] = "1"
    globals()["_C3D_HELD"] = held                     # kept open (and locked) for the life of the process


_take()
