"""Moved unchanged from experiments/04_surface_shape_features/surface_shape_check.py.

The code below is a character-for-character copy of the original definitions; only imports were added."""

import numpy as np


def paired_bootstrap_ci(diff, n_boot, rng):
    """Paired bootstrap mean difference and 95% CI (percentile method)."""
    diff = np.asarray(diff, dtype=float)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    return float(boot_means.mean()), float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))
