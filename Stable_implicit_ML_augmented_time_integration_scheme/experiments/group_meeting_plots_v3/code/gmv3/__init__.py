"""gmv3 -- group-meeting animations v3 (2026-10-14), remade from the v2 set after the presentation review.

Physics fields come from the v2 animplots code (fields.py, loaders.py, imported unchanged) and the run's own
tables/diagnostics.csv through runplots (Run.history); only what the pipeline does not compute is new here
(energy spectra, dense mass above a density level, cold-gas centroids) and each such quantity is documented in BUILDLOG.md.
Modules: style (figure style, panels, curve, timing, mp4), cube (orientation inset), data (pass-1 reduction),
render3d (PyVista helpers), clouds / kh / tg (per-case videos), technical (technical slide + diagnostics stills).
"""
__version__ = "3.0"
