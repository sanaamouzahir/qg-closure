"""Off-screen render test for pyvista/VTK in env_plots (run inside a Slurm CPU job, never on the login node)."""
import sys, os
import pyvista as pv, vtk
pv.OFF_SCREEN = True
print("vtk", vtk.vtkVersion.GetVTKVersion(), "pyvista", pv.__version__)
pl = pv.Plotter(off_screen=True, window_size=(400, 300))
pl.add_mesh(pv.Sphere(), color="orange"); pl.set_background("white")
img = pl.screenshot(sys.argv[1] if len(sys.argv) > 1 else "vtk_test.png", return_img=True)
print("render window class:", pl.ren_win.GetClassName())
pl.close()
print("image", img.shape, "non-white px:", int((img[..., :3] < 250).any(-1).sum()))
