"""pa_gpu_smoke.py -- the GPU smoke at the start of every segment of the paper-anchored campaign: JAX sees a GPU (ANY
model: the campaign runs on H100 / H200 / L40S), a jitted float64 kernel runs and is finite, the allocator answers.
Same checks as nn2_inloop1/wp16/wp_smoke.py except its L40S-only gate (which stopped job 32022951 on an H100; that file
is unchanged).  Exit 0 ok, 3 no GPU, 4 the kernel failed."""
import sys
import time


def main():
    t0 = time.time()
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    d = jax.devices()[0]
    print("[pa_gpu_smoke] device %s %s" % (d.platform, getattr(d, "device_kind", "?")), flush=True)
    if d.platform != "gpu":
        print("[pa_gpu_smoke] STOP: no GPU visible to JAX", flush=True)
        return 3
    try:
        x = jnp.linspace(0.0, 1.0, 64 ** 3 * 5, dtype=jnp.float64).reshape(5, 64, 64, 64)
        f = jax.jit(lambda a: jnp.fft.irfftn(jnp.fft.rfftn(a, axes=(1, 2, 3)), s=a.shape[1:], axes=(1, 2, 3)) * 2.0 - a)
        y = f(x).block_until_ready()
        err = float(jnp.max(jnp.abs(y - x)))
        ok = bool(jnp.all(jnp.isfinite(y))) and err < 1e-10
    except Exception as ex:                                     # noqa: BLE001
        print("[pa_gpu_smoke] STOP: kernel failed: %s: %s" % (type(ex).__name__, ex), flush=True)
        return 4
    ms = d.memory_stats() or {}
    print("[pa_gpu_smoke] fft round trip max err %.3g finite %s; bytes_limit %s peak %s; %.1f s" % (
        err, ok, ms.get("bytes_limit"), ms.get("peak_bytes_in_use"), time.time() - t0), flush=True)
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
