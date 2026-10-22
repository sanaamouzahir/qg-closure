"""Cheap per-process JAX statistics for the S5 jobs (jax imported only inside the functions):

  CompileLog().install()   listens to jax.monitoring duration events; take() returns and clears, per event and per
                           function name when JAX reports one: {event: {fun: [count, total seconds]}}.  The compile
                           events ('/jax/compilation_cache/...', '.../backend_compile_duration', tracing / lowering) give
                           the compile seconds per jitted kernel; the scheme's own RetraceCounter gives retrace counts.
  peak_memory()            jax.devices()[0].memory_stats(): peak_bytes_in_use, bytes_in_use, bytes_limit (None on CPU)
"""


class CompileLog:
    def __init__(self):
        self.ev = {}
        self.on = False

    def install(self):
        try:
            import jax.monitoring as mon
        except ImportError:
            return self

        def cb(event, duration, **kw):
            if "compil" not in event and "trac" not in event and "lower" not in event:
                return
            fun = str(kw.get("fun_name") or kw.get("function_name") or "-")
            e = self.ev.setdefault(event, {}).setdefault(fun, [0, 0.0])
            e[0] += 1
            e[1] += float(duration)
        mon.register_event_duration_secs_listener(cb)
        self.on = True
        return self

    def take(self):
        out, self.ev = self.ev, {}
        return {ev: {f: {"count": c, "seconds": s} for f, (c, s) in d.items()} for ev, d in out.items()}


def peak_memory():
    try:
        import jax
        st = jax.devices()[0].memory_stats() or {}
    except Exception:                                        # noqa: BLE001
        return None
    return {k: st.get(k) for k in ("peak_bytes_in_use", "bytes_in_use", "bytes_limit")} if st else None
