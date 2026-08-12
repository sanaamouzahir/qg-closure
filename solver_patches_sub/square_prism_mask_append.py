

def square_prism(grid, derivative,  # add state as first argument if time-dependent
                 side=1.2566370614359172, tolerance=1e-3, **kwargs):
    """Square prism, side = charter D = 2*pi/5 (matches the cylinder D), as a
    2D Brinkman mask (new DNS geometry for the noreflection ensemble,
    2026-08-11 -- the first sharp-cornered body).

    Centered at the DOMAIN CENTER (Lx/2, Ly/2). This is the PRODUCTION FPC
    convention, verified not assumed (L014): the deployed `circular` mask
    hardcodes the domain center whatever the scenario yaml says (the yaml's
    `x_center: 0.25` is dead config -- `circular` never reads it), the
    FPC-const manifest records measured centroid 12.6091 ~= Lx/2 = 12.566,
    and reflection_AB.json gives FPC-const body_x_lo = 11.95 = Lx/2 - r.

    Same three-valued convention as `circular`: 1 inside, 0.5 within
    `tolerance` of the boundary, 0 outside; the solver's obstacle wrapper
    applies the 3x3 binomial smoothing downstream. Boundary distance is the
    Chebyshev (max-norm) distance max(|x-xc|, |y-yc|) - side/2, whose zero
    level set is exactly the square. Sharp corners concentrate penalization
    error (Schneider et al. 2014 precedent) -- expected and accepted, not a
    defect to smooth away.
    """
    Lx = grid.Lx
    Ly = grid.Ly
    Nx = grid.Nx
    Ny = grid.Ny
    x = torch.linspace(0, Lx, Nx, device=grid.device)
    y = torch.linspace(0, Ly, Ny, device=grid.device)
    x_center = Lx / 2
    y_center = Ly / 2
    half = side / 2.0
    dinf = torch.maximum((x[None, :] - x_center).abs(),
                         (y[:, None] - y_center).abs())   # yx
    mask = torch.zeros_like(dinf)
    mask[dinf < half] = 1                                 # inside the square
    mask[(dinf - half).abs() < tolerance] = 0.5           # boundary band
    return mask[None, :, :]


mask_library["square_prism"] = square_prism
