#!/bin/bash
#SBATCH -J rp_vtktest
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/runplots/logs/%x_%j.out
source $HOME/Stable_implicit_ML_augmented_time_integration_scheme/runplots/tools/plotenv.sh
cd $HOME/Stable_implicit_ML_augmented_time_integration_scheme/runplots/logs
echo "== default wheel"; python ../tools/vtk_offscreen_test.py vtk_default.png 2>&1 | tail -5
echo "== forced OSMesa"; VTK_DEFAULT_OPENGL_WINDOW=vtkOSOpenGLRenderWindow python ../tools/vtk_offscreen_test.py vtk_osmesa.png 2>&1 | tail -5
echo "== forced EGL"; VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow python ../tools/vtk_offscreen_test.py vtk_egl.png 2>&1 | tail -5
which ffmpeg && ffmpeg -hide_banner -encoders 2>/dev/null | grep -c libx264
