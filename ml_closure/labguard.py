"""labguard -- lessons shipped as contracts, not advice (Sanaa system spec
2026-08-03). Repo-agnostic: only numpy/torch optional. Import and decorate;
a lesson without a machine check isn't closed.

Registry: ~/.claude/lessons.yaml (ids referenced in error messages).
"""
from __future__ import annotations

import functools

import numpy as np


def requires_mask(fn):
    """L001: spectral/comparison helper must receive an explicit population.

    The wrapped function must accept a keyword `mask` (bool array or None
    is REFUSED -- pass the population explicitly, even if it is
    ones_like(field) with a stated reason).
    """
    @functools.wraps(fn)
    def wrap(*a, **kw):
        if 'mask' not in kw or kw['mask'] is None:
            raise ValueError(
                f"[labguard L001-population-mask] {fn.__name__} called "
                f"without an explicit mask= population. Pass the valid mask "
                f"(default) or an explicit population with a stated reason.")
        return fn(*a, **kw)
    return wrap


def assert_population_labeled(meta: dict, where: str = ''):
    """L001: every figure/table/summary must state its pixel population."""
    keys = ('population', 'pixel_population', 'mask')
    if not any(k in meta and meta[k] for k in keys):
        raise ValueError(
            f"[labguard L001-population-mask] {where or 'output'} metadata "
            f"lacks a population label ({'/'.join(keys)}). Label it.")


def masked_shell_spectrum(field, *, mask, shell, nsh):
    """L001-compliant shell spectrum: |FFT(field * mask)|^2 binned.
    mask is mandatory (m^2 = m indicator convention)."""
    f = np.asarray(field, dtype=np.float64) * np.asarray(mask, np.float64)
    return np.bincount(np.asarray(shell).ravel(),
                       weights=(np.abs(np.fft.fft2(f)) ** 2).ravel(),
                       minlength=nsh)[:nsh]


def assert_units(tag_expected: str, fn):
    """L002: refuse to use a function whose docstring does not declare the
    expected units tag. Usage: assert_units('Pi_hat*', model.predict_physical)
    before applying/skipping any conversion."""
    doc = (fn.__doc__ or '')
    if tag_expected not in doc:
        raise ValueError(
            f"[labguard L002-units-are-contract] {getattr(fn, '__name__', fn)}"
            f" docstring does not declare units tag {tag_expected!r} -- read "
            f"the fitted-constant units before converting.")
