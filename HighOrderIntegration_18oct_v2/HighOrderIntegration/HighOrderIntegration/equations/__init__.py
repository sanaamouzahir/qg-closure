from .base import Equation, Problem, rel_err
from .conduction import Diffusive1D, Heater1D, HotSpot1D
from .burgers import BurgersConduction1D, BistableBurgers1D
from .lowmach import LowMachHeatedGas1D
from .advection import Advection1D
from .scalar import Linear2, ProtheroRobinson
FAMILIES = {'F1': Heater1D, 'F2': HotSpot1D, 'F3': BurgersConduction1D, 'F4': BistableBurgers1D, 'F5': LowMachHeatedGas1D, 'F6': Advection1D}
