"""p2d.retrain -- the P9 retrains (N2lin, noDt) through the PRODUCTION recipe (il_train2 / il_train3: warm parent,
records, memmaps, loss E + band term, checkpoints, selection functional), with ONE in-process change per variant:

    net_activation 'identity'  ml3d.g7.models.forward -> variants.linear_forward (the production forward applied one
                               layer at a time = tanh removed); after il_net.activate (cin-26 split kept)
    drop_channels [names]      ml3d.g7.models.forward -> the production forward on inputs with the named
                               ml3d.g7.features.N2_CHANNELS channels zeroed (the channel then carries nothing: removed)

Every recipe option (IL2_PARENT and its pins, records, memmaps, IL_EPOCHS, IL_LR, IL2_WRULE, IL2_SELECT, IL2_SEED,
IL2_FIT_LOSS, IL2_BAND, IL2_CKPT_EVERY, IL_OUT, IL_NAME, IL_DONE, solver weights, XLA flags) comes from the config
(retrain.common.env + retrain.<variant>.env) -- the il_train2 environment, nothing set here.  A sidecar
<IL_OUT>/<IL_NAME>/p2_variant.json records the change (the factory's net_activation / drop_channels must match it).

    <jax python> -B -m p2d.retrain --task TASK.json"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def patch_forward(Mo, features, activation, drop_channels):
    from p2d import variants as VA
    if activation == "identity":
        Mo.forward = VA.linear_forward(Mo)
    if drop_channels:
        names = list(features.N2_CHANNELS)
        idx = [names.index(n) for n in drop_channels]
        fwd = Mo.forward

        def forward_drop(P, x, spec, d, form="full"):
            import jax.numpy as jnp
            keep = jnp.ones((x.shape[1],), dtype=x.dtype).at[jnp.asarray(idx)].set(0.0)
            return fwd(P, x * keep.reshape((1, -1) + (1,) * (x.ndim - 2)), spec, d, form)
        Mo.forward = forward_drop
    return Mo.forward


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    a = ap.parse_args(argv)
    with open(a.task) as fh:
        task = json.load(fh)
    from p2d import config as C
    from p2d import wiring
    cfg = C.from_dict(task["config"])
    v = task["variant"]
    env = {k: str(x) for k, x in (cfg.get("retrain.common.env") or {}).items()}
    env.update({k: str(x) for k, x in (cfg.get("retrain.%s.env" % v) or {}).items()})
    os.environ.update(env)
    wiring.setup_paths(cfg)
    il_net = wiring.mod(cfg, "il_net")
    Mo = wiring.mod(cfg, "models")
    features = wiring.mod(cfg, "features")
    il_net.activate()
    spec = cfg.variant(v)
    patch_forward(Mo, features, spec.get("net_activation"), spec.get("drop_channels"))
    out = os.path.join(os.environ["IL_OUT"], os.environ["IL_NAME"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "p2_variant.json"), "w") as fh:
        json.dump(dict(variant=v, net_activation=spec.get("net_activation"), drop_channels=spec.get("drop_channels"),
                       entry=cfg.get("retrain.entry_role"), env=sorted(env),
                       utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), fh, indent=1)
    for r in cfg.get_list("retrain.preload_roles", []):  # e.g. il_train3: importing it installs its GPU smoke wrapper
        wiring.mod(cfg, r)
    entry = wiring.mod(cfg, cfg.get("retrain.entry_role"))
    return entry.main(list(task.get("argv") or [entry.__file__, "train"]))   # il_train2.main reads argv[1]


if __name__ == "__main__":
    sys.exit(main())
