"""Independent correlated Gaussian sampling for covariance validation."""

from __future__ import annotations

import numpy as np


def correlated_normal_samples(
    mean,
    covariance,
    sample_count: int,
    seed: int = 20261203,
) -> np.ndarray:
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)

    if mean.ndim != 1:
        raise ValueError("Mean must be one-dimensional.")

    n = len(mean)

    if covariance.shape != (n, n):
        raise ValueError("Covariance shape does not match mean.")

    if isinstance(sample_count, (bool, np.bool_)) or not isinstance(
        sample_count, (int, np.integer)
    ):
        raise ValueError("Sample count must be an integer.")

    if sample_count < 4:
        raise ValueError("At least four samples are required.")

    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(covariance)):
        raise ValueError("Mean and covariance must be finite.")

    if not np.allclose(covariance, covariance.T, rtol=1e-8, atol=1e-30):
        raise ValueError("Covariance must be symmetric.")

    variances = np.diag(covariance)

    if np.any(variances <= 0):
        raise ValueError("All sampled parameters must have positive variance.")

    sigmas = np.sqrt(variances)
    correlation = covariance / np.outer(sigmas, sigmas)
    correlation = 0.5 * (correlation + correlation.T)

    eigenvalues, eigenvectors = np.linalg.eigh(correlation)

    if float(np.min(eigenvalues)) < -1e-7:
        raise ValueError("Correlation matrix is not positive semidefinite.")

    eigenvalues = np.clip(eigenvalues, 0.0, None)
    root = eigenvectors @ np.diag(np.sqrt(eigenvalues))

    # Each row is an independent multivariate Gaussian draw.
    rng = np.random.default_rng(seed)
    standard_samples = rng.standard_normal((sample_count, n))

    return mean + (standard_samples @ root.T) * sigmas
