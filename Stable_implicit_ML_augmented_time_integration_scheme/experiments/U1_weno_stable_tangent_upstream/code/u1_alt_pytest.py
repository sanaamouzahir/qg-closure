import sys, types, pytest, jax
jax.config.update("jax_enable_x64", True)
import jaxfluids.stencils.reconstruction.shock_capturing.weno.weno5_z as M
src=open(M.__file__).read()
old="""    domega_z_0 = (dalpha_z_0 - omega_z_0 * dalpha_z) * one_alpha_z
    domega_z_2 = (dalpha_z_2 - omega_z_2 * dalpha_z) * one_alpha_z"""
new="""    domega_z_0 = ((omega_z_1 + omega_z_2) * dalpha_z_0 - omega_z_0 * (dalpha_z_1 + dalpha_z_2)) * one_alpha_z
    domega_z_2 = ((omega_z_0 + omega_z_1) * dalpha_z_2 - omega_z_2 * (dalpha_z_0 + dalpha_z_1)) * one_alpha_z"""
src=src.replace(old,new); m=types.ModuleType("w5alt"); exec(compile(src,"w5alt","exec"),m.__dict__)
M._weno5z_cell_face=m._weno5z_cell_face
sys.exit(pytest.main(["-q","tests","-p","no:cacheprovider"]))
