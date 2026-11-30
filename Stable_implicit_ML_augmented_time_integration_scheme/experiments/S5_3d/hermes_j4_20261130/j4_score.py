"""j4_score.py -- J4 scoring of networks on the V and H records (TO_LANE_012 A8), first gate-open and later: per record
r = |e - c|_S / |e|_S (c unprojected, as hn_eval) and the high-wavenumber shares (|m| > N/4) of e - c and of e, per field
and in total.  One GPU process; one csv per network (rec/<name>.csv, j4_common.REC_COLS); a network already scored is
skipped.  CONSISTENCY STOP (exit 7): |e|_S from the memmaps vs the prep csv (1e-5 relative, float32 on the device).

Networks:
  --net NAME=DIR                a j4_train net folder (manifest with its 'j4' row), or an hn_train net folder (J1 / J1':
                                manifest 'net' N2 | LIN+N2, target_norm.sigma, lin.sigma_L, W_lin.npy)
  --state NAME=STATE.pkl,PROV   the CURRENT parameters of an hn_train state.pkl (T1 seed 0 at step 1,000 in j1/, read
                                only) with that training's provenance.json (its normalisation)
    python j4_score.py --out O --src RUN=first --src RUN=later [--net ...] [--state ...] [--max-records n]"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_data as JD  # noqa: E402
import j4_model as M  # noqa: E402

BATCH = 8
TOL_NE = 1e-5
OFF19 = [(-1 if ax is None else ax, o) for ax, o in JC.TG.offsets()]


def say(m):
    JC.say("j4_score", m)


def load_net(d):
    m = JC.rjson(os.path.join(d, "manifest.json"))
    P = pickle.load(open(os.path.join(d, "weights.pkl"), "rb"))["params"]
    if "j4" in m:
        cfg = m["j4"]
        sigN = np.asarray(m["sigma_N"], np.float64)
        offs = [tuple(o) for o in m.get("offs", [])]
        sigL = np.asarray(m["lin"]["sigma_L"], np.float64) if m.get("lin") else np.ones(5)
    else:                                               # hn_train's manifest
        cfg = dict(M.BASE, net=m["net"], name=m["name"])
        sigN = np.asarray(m["target_norm"]["sigma"], np.float64)
        offs = OFF19
        sigL = np.asarray(m["lin"]["sigma_L"], np.float64) if m.get("lin") else np.ones(5)
    Wl = np.load(os.path.join(d, "W_lin.npy")) if cfg["net"] == "LIN+N2" else np.zeros((5, 190))
    return dict(cfg=cfg, P=P, Wl=Wl, offs=offs, sigN=sigN, sigL=sigL, meta=dict(consts=m["consts"],
                extra_inputs=m["extra_inputs"]), step=m.get("step", m.get("best_step")), wall_s=m.get("wall_s"),
                params=M.n_params(P) + (int(np.size(Wl)) if (cfg["net"] == "LIN+N2" and not cfg.get("w_frozen", True)) else 0),
                sha=m.get("weights_sha256"))


def load_state(spec):
    st, prov = spec.split(",", 1)
    S = pickle.load(open(st, "rb"))
    pv = JC.rjson(prov)
    P = S["P"]["P"] if isinstance(S["P"], dict) else S["P"]
    cfg = dict(M.BASE, net=pv["net"])
    if cfg["net"] != "N2":
        raise SystemExit("j4_score --state: only N2-alone trainings (%s)" % st)
    mt = pv["meta"]
    return dict(cfg=cfg, P=P, Wl=np.zeros((5, 190)), offs=OFF19, sigN=np.asarray(mt["target_norm"]["sigma"], np.float64),
                sigL=np.ones(5), meta=dict(consts=mt["consts"], extra_inputs=mt["extra_inputs"]), step=S["step"],
                wall_s=S.get("wall"), params=M.n_params(P), sha=None)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--src", action="append", required=True)
    p.add_argument("--net", action="append", default=[])
    p.add_argument("--state", action="append", default=[])
    p.add_argument("--shm")
    p.add_argument("--max-records", type=int, default=0)
    a = p.parse_args(argv)
    t0 = time.time()
    os.makedirs(os.path.join(a.out, "rec"), exist_ok=True)
    nets = {}
    for s in a.net:
        n, d = s.split("=", 1)
        if not os.path.exists(os.path.join(a.out, "rec", "%s.csv" % n)):
            nets[n] = load_net(d)
    for s in a.state:
        n, d = s.split("=", 1)
        if not os.path.exists(os.path.join(a.out, "rec", "%s.csv" % n)):
            nets[n] = load_state(d)
    if not nets:
        say("nothing to score")
        return 0
    sources = JD.parse_sources(a.src)
    recs = [r for r in JD.load(sources) if r["set"] in ("V", "H")]
    if a.max_records and len(recs) > a.max_records:
        recs = [recs[i] for i in np.linspace(0, len(recs) - 1, a.max_records).astype(int).tolist()]
    store = JD.open_store(sources, a.shm)
    f0, last = store.fetch, {}

    def fetch1(g):                                       # one read per batch, shared by every network
        k = tuple(r["rid"] for r in g)
        if last.get("k") != k:
            last.update(k=k, v=f0(g))
        return last["v"]
    store.fetch = fetch1
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    shp = np.load(os.path.join(sources[0].run, "x19_fit.npy"), mmap_mode="r").shape[2:]
    masks = [jnp.asarray(JC.hw_mask(shp, c)) for c in JC.HW_CUTS]

    def shares(a_, w):
        """per cut (|m| > N/4, |m| > N/8): per field (B, 5), total (B,)"""
        p_ = jnp.abs(jnp.fft.fftn(a_.astype(jnp.float64), axes=(2, 3, 4))) ** 2
        tot = jnp.sum(p_, axis=(2, 3, 4))
        w2 = w.astype(jnp.float64) ** 2
        out = []
        for mask in masks:
            hi = jnp.sum(p_ * mask[None, None], axis=(2, 3, 4))
            out += [hi / tot, jnp.sum(w2 * hi, axis=1) / jnp.sum(w2 * tot, axis=1)]
        return out

    fn, bat, rows = {}, {}, {n: [] for n in nets}
    for n, N in nets.items():
        N["Pj"] = [(jnp.asarray(W, jnp.float32), jnp.asarray(b, jnp.float32)) for W, b in N["P"]]
        N["Wj"] = jnp.asarray(N["Wl"], jnp.float32)
        bat[n] = M.Batcher(N["cfg"], store, N["meta"], N["sigN"], N["sigL"], 1.0, use_wx=False)

        def f(P, Wl, bt, cfg=N["cfg"], offs=N["offs"]):
            c = M.correction(cfg, P, Wl, offs, bt)
            res2, ne2 = M.r2_of(bt["e"], c, bt["w"])
            hf, ht, hf8, ht8 = shares(bt["e"] - c, bt["w"])
            ef, et, ef8, et8 = shares(bt["e"], bt["w"])
            nc2, _ = M.r2_of(c, jnp.zeros_like(c), bt["w"])
            return jnp.sqrt(res2 / ne2), jnp.sqrt(ne2), hf, ht, ef, et, hf8, ht8, ef8, et8, jnp.sqrt(nc2 / ne2)
        fn[n] = jax.jit(f)
    say("records %d, nets %s" % (len(recs), sorted(nets)))
    bad = []
    for i0 in range(0, len(recs), BATCH):
        g = recs[i0:i0 + BATCH]
        for n, N in nets.items():
            bt = {k: jnp.asarray(v) for k, v in bat[n].host(g).items()}
            out = [np.asarray(x, np.float64) for x in fn[n](N["Pj"], N["Wj"], bt)]
            for j, r in enumerate(g):
                if not abs(out[1][j] / r["ne"] - 1.0) <= TOL_NE:
                    bad.append((r["rid"], "ne %.10g vs prep %.10g" % (out[1][j], r["ne"])))
                row = dict(rid=r["rid"], case=r["case"], set=r["set"], iteration=r["iteration"], step=r["step"], k=r["k"],
                           q_k=r["q_k"], qhat=r["qhat"], r=float(out[0][j]), hwl=float(out[3][j]), hwe=float(out[5][j]),
                           hwl8=float(out[7][j]), hwe8=float(out[9][j]), c_over_e=float(out[10][j]))
                for i in range(5):
                    row["hwl_f%d" % i], row["hwe_f%d" % i] = float(out[2][j][i]), float(out[4][j][i])
                    row["hwl8_f%d" % i], row["hwe8_f%d" % i] = float(out[6][j][i]), float(out[8][j][i])
                rows[n].append(row)
        if (i0 // BATCH) % 50 == 0:
            say("%d / %d records (%.0f s)" % (i0 + len(g), len(recs), time.time() - t0))
    if bad:
        JC.write_csv(os.path.join(a.out, "score_consistency_failures.csv"), [dict(rid=x, why=y) for x, y in bad])
        say("CONSISTENCY FAILED on %d record evaluations (e.g. %s): STOP" % (len(bad), bad[:3]))
        return 7
    os.makedirs(os.path.join(a.out, "netinfo"), exist_ok=True)
    for n, N in nets.items():
        JC.wjson(os.path.join(a.out, "netinfo", "%s.json" % n), dict(name=n, params=N["params"], step=N["step"],
                 wall_s=N["wall_s"], weights_sha256=N["sha"], net=N["cfg"]["net"], n_records=len(rows[n])))
        JC.write_csv(os.path.join(a.out, "rec", "%s.csv" % n), rows[n], JC.REC_COLS)
    say("done: %d records x %d nets in %.0f s; consistency OK" % (len(recs), len(nets), time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
