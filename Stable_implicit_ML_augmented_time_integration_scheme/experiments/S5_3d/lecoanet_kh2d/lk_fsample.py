"""lk_fsample.py -- exact sampling of a band-limited periodic 2-D series (the paper's Dedalus fields, stored on the 3/2
dealiased grid) at our cell centres: point values, by FFT + per-mode phase of the target offset + fold modulo the
target count (the alias sum of point sampling).  Moved here unchanged from lk_ref.py so the offline phase-V path imports
no downloader (test_lk_nonet).  Tested by test_lk_ref.py (3e-14)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lk_phys as PH  # noqa: E402


def sample_axis(np, F, axis, coords_fine, L, n_target):
    """F = the FFT (unnormalised, numpy order) along `axis` of samples at coords_fine (uniform, spacing L / M); returns
    the band-limited series SAMPLED at the n_target cell centres (j + 1/2) L / n_target, still transformed along the
    other axes (call per axis; the last call is followed by the inverse along the remaining ones)"""
    M = F.shape[axis]
    m = np.fft.fftfreq(M, 1.0 / M)                                         # integer mode numbers, numpy order
    x0 = float(coords_fine[0])
    shift = np.exp(2j * np.pi * m * (0.5 * L / n_target - x0) / L)         # target offset relative to the fine x0
    sh = [1] * F.ndim
    sh[axis] = M
    G = F * shift.reshape(sh) / M                                          # 1/M: the forward FFT's scale
    # fold modulo n_target: sum over modes congruent to each target mode (the alias sum of point sampling)
    idx = np.mod(m.astype(np.int64), n_target)
    out_shape = list(F.shape)
    out_shape[axis] = n_target
    out = np.zeros(out_shape, dtype=complex)
    for r in range(n_target):
        sel = np.nonzero(idx == r)[0]
        if sel.size:
            out_idx = [slice(None)] * F.ndim
            out_idx[axis] = r
            out[tuple(out_idx)] = np.take(G, sel, axis=axis).sum(axis=axis)
    return out


def to_grid(np, a, xf, zf, N):
    """the 2-D field a (x, z) on the fine grid (xf, zf) -> point values at our N x 2N cell centres"""
    F = np.fft.fft2(a)
    G = sample_axis(np, F, 0, xf, PH.PAPER["Lx"], N)
    G = sample_axis(np, G, 1, zf, PH.PAPER["Ly"], 2 * N)
    return np.real(np.fft.ifft2(G) * (N * 2 * N))
