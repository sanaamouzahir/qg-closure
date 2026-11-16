"""wp_smoke.py -- the GPU smoke step at the start of every segment of the work-precision job: JAX sees an L40S, a jitted
float64 kernel runs and is finite, the allocator answers (memory_stats).  Exit 0 ok, 3 no L40S, 4 the kernel failed."""
import sys
import time


def main():
    t0 = time.time()
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    d = jax.devices()[0]
    print("[wp_smoke] device %s %s" % (d.platform, getattr(d, "device_kind", "?")), flush=True)
    if d.platform != "gpu" or "L40S" not in str(getattr(d, "device_kind", "")):
        print("[wp_smoke] STOP: no L40S visible to JAX", flush=True)
        return 3
    try:
        x = jnp.linspace(0.0, 1.0, 64 ** 3 * 5, dtype=jnp.float64).reshape(5, 64, 64, 64)
        f = jax.jit(lambda a: jnp.fft.irfftn(jnp.fft.rfftn(a, axes=(1, 2, 3)), s=a.shape[1:], axes=(1, 2, 3)) * 2.0 - a)
        y = f(x).block_until_ready()
        err = float(jnp.max(jnp.abs(y - x)))
        ok = bool(jnp.all(jnp.isfinite(y))) and err < 1e-10
    except Exception as ex:                                     # noqa: BLE001
        print("[wp_smoke] STOP: kernel failed: %s: %s" % (type(ex).__name__, ex), flush=True)
        return 4
    ms = d.memory_stats() or {}
    print("[wp_smoke] fft round trip max err %.3g finite %s; bytes_limit %s peak %s; %.1f s" % (
        err, ok, ms.get("bytes_limit"), ms.get("peak_bytes_in_use"), time.time() - t0), flush=True)
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
