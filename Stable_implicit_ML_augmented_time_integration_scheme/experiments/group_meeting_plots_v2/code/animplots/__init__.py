"""animplots — animations and the step-size convergence figure for the 3D compressible runs.

animplots v1.0 (Sanaa, 2026-09-29) adapted for experiments/group_meeting_plots_v2 (see plotstyle.py / loaders.py
docstrings for every change).  Scripts write into an output folder <out>:
    <out>/frames<kind>/  PNG frames only;  <out>/animation<kind>.mp4 (2 fps) next to it;  <out>/json/ limits + symbols.
Modules
    plotstyle      figure style, equation header, definitions footer (runplots definitions), colour registry, mp4
    loaders        run access through runplots.loaders.Run
    fields         derived fields: sound speed, Mach, dilatation, Schlieren, Q, shell means
    sedov          exact Sedov similarity solution (spherical, strong shock) with a self-test
    anim3d / anim3d_surface / anim2d / anim_collapse   the four animations
    convergence    error vs dt with slope triangles (E3 RK3 ladders)
    make_synthetic_run  synthetic run for testing
"""
__version__ = "1.0-gmv2"
