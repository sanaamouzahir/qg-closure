

def three_cylinder(grid, derivative,  # add state as first argument if time-dependent
                   r=0.6283185307179586, dx_gap=5.026548245743669,
                   y_off=6.283185307179586, tolerance=1e-3, **kwargs):
    """Three circular cylinders, each D = 2r = charter D = 2*pi/5 (the FPC
    cylinder D), as one 2D Brinkman mask (new DNS geometry FPC3, 2026-08-12).

    Layout (all lengths absolute, defaults for the 8*pi domain):
      - middle cylinder: the EXACT production FPC cylinder -- same r and the
        same DOMAIN-CENTER position (Lx/2, Ly/2). Verified not assumed (L014):
        the deployed `circular` hardcodes the domain center whatever the
        scenario yaml says (yaml `x_center: 0.25` is dead config), and the
        FPC-const DATASET_MANIFEST records x_c = y_c = 12.566370614359172 with
        r = 0.628318530717959 -- read from the manifest 2026-08-12, not guessed.
      - top/bottom pair: same r, both at x = Lx/2 + dx_gap (downstream), at
        y = Ly/2 +- y_off (symmetric about the middle cylinder's y).
        Defaults dx_gap = 4D = 1.6*pi, y_off = Ly/4 = 2*pi: the pair is
        equidistant from itself directly and through the periodic y-wrap
        (both spacings Ly/2 = 10D), and the middle wake passes between them
        (separation justification: reports/newcase_FPC3-const/PREFLIGHT.md --
        wake half-width b(4D) ~ 0.75 vs lateral clearance y_off - r = 5.66).

    chi = union of the three discs, same three-valued convention as
    `circular`: 1 inside, 0.5 within `tolerance` of a boundary, 0 outside;
    the solver's obstacle wrapper applies the 3x3 binomial smoothing
    downstream. Distance field is min over the three center distances, so the
    boundary band is exactly the union boundary (discs are disjoint by
    construction: nearest centers are sqrt(dx_gap^2 + y_off^2) = 8.05 apart
    vs 2r = 1.257).
    """
    Lx = grid.Lx
    Ly = grid.Ly
    Nx = grid.Nx
    Ny = grid.Ny
    x = torch.linspace(0, Lx, Nx, device=grid.device)
    y = torch.linspace(0, Ly, Ny, device=grid.device)
    centers = [(Lx / 2, Ly / 2),                      # middle = production FPC
               (Lx / 2 + dx_gap, Ly / 2 + y_off),     # top, downstream
               (Lx / 2 + dx_gap, Ly / 2 - y_off)]     # bottom, downstream
    dist = None
    for (xc, yc) in centers:
        d = torch.sqrt((x[None, :] - xc) ** 2 + (y[:, None] - yc) ** 2)  # yx
        dist = d if dist is None else torch.minimum(dist, d)
    mask = torch.zeros_like(dist)
    mask[dist < r] = 1                                # inside any disc
    mask[torch.abs(dist - r) < tolerance] = 0.5       # boundary band
    return mask[None, :, :]


mask_library["three_cylinder"] = three_cylinder
