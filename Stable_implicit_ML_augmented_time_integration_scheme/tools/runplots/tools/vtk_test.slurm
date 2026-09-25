#!/bin/bash
#SBATCH -J rp_vtktest
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/logs/runplots/slurm/%x_%j.out
# Offscreen VTK backend test.  Layout (restructure 2026-09-25): log in logs/runplots/slurm/, the test PNGs in
# logs/runplots/vtk_test_png/ (PNG only).  Slurm does not create the -o directory: mkdir -p logs/runplots/slurm first.
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
source $BASE/tools/runplots/tools/plotenv.sh
T=$BASE/tools/runplots/tools/vtk_offscreen_test.py
mkdir -p $BASE/logs/runplots/vtk_test_png
cd $BASE/logs/runplots/vtk_test_png
sha256sum $T
echo "== default wheel"; python $T vtk_default.png 2>&1 | tail -5
echo "== forced OSMesa"; VTK_DEFAULT_OPENGL_WINDOW=vtkOSOpenGLRenderWindow python $T vtk_osmesa.png 2>&1 | tail -5
echo "== forced EGL"; VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow python $T vtk_egl.png 2>&1 | tail -5
which ffmpeg && ffmpeg -hide_banner -encoders 2>/dev/null | grep -c libx264
