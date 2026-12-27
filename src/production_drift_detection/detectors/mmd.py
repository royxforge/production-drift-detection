"""Maximum Mean Discrepancy (MMD) drift detector for multivariate distributions."""

from typing import Optional

import numpy as np

from production_drift_detection.detectors.base import BaseDetector
from production_drift_detection.utils.stats import compute_rbf_kernel
from production_drift_detection.utils.validation import validate_array


class MMDDetector(BaseDetector):
    """Drift detector based on Maximum Mean Discrepancy (MMD).

    MMD uses a kernel two-sample test to detect whether two distributions
    are different. Supports multivariate data with RBF kernel.

    Parameters
    ----------
    threshold : float, optional
        Alert threshold, by default 0.05.
    name : str, optional
        Detector name.
    bandwidth : float, optional
        RBF kernel bandwidth. If None, uses median heuristic.
    subsample : int, optional
        Subsample size for computing MMD (for efficiency). If None, uses all data.
    """

    def __init__(
        self,
        threshold: float = 0.05,
        name: Optional[str] = None,
        bandwidth: Optional[float] = None,
        subsample: Optional[int] = None,
        seed: int = 42,
    ):
        super().__init__(threshold=threshold, name=name or "MMD")
        self.bandwidth = bandwidth
        self.subsample = subsample
        self.seed = seed
        self._bandwidth_: Optional[float] = None
        self._reference_kernel_xx: Optional[float] = None
        self._reference_gram: Optional[np.ndarray] = None

    def fit(self, reference_data):
        data = validate_array(reference_data, name="reference_data")

        if data.ndim == 1:
            data = data.reshape(-1, 1)

        # Handle large reference sets
        if self.subsample is not None and len(data) > self.subsample:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(data), self.subsample, replace=False)
            data = data[idx]

        self._reference_data = data

        # Resolve the bandwidth ONCE at fit time on the reference sample so
        # that fit/score (and repeated score calls) all use the same kernel.
        ref_sample = data[: min(500, len(data))]
        if self.bandwidth is not None:
            self._bandwidth_ = float(self.bandwidth)
        else:
            from scipy.spatial.distance import cdist as _cdist

            dists = _cdist(ref_sample, ref_sample, metric="euclidean")
            med = float(np.median(dists[dists > 0])) if (dists > 0).any() else float("nan")
            self._bandwidth_ = med if med and med > 0 and med == med else 1.0

        # Precompute reference kernel terms for efficiency
        K_xx = compute_rbf_kernel(data, data, bandwidth=self._bandwidth_)
        n = len(data)
        # Unbiased off-diagonal mean; a single reference point has no
        # off-diagonal pairs, so fall back to the biased mean (1.0 for RBF).
        if n > 1:
            self._reference_kernel_xx = (np.sum(K_xx) - n) / (n * (n - 1))
        else:
            self._reference_kernel_xx = float(np.mean(K_xx))
        self._reference_gram = K_xx

        self._fitted = True
        self._logger.info(
            f"Fitted MMD detector with {n} reference samples, "
            f"bandwidth={'auto' if self.bandwidth is None else f'{self.bandwidth:.4f}'}"
        )
        return self

    def _compute_score(self, reference: np.ndarray, batch: np.ndarray) -> float:
        """Compute MMD^2 (biased estimator)."""
        if batch.ndim == 1:
            batch = batch.reshape(-1, 1)
        if reference.ndim == 1:
            reference = reference.reshape(-1, 1)

        # Subsample batch if needed (seeded for reproducibility)
        if self.subsample is not None and len(batch) > self.subsample:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(batch), self.subsample, replace=False)
            batch = batch[idx]

        n = len(reference)
        m = len(batch)

        # Compute kernels with the fit-time bandwidth (never re-estimate
        # per-score: the reference gram was built with self._bandwidth_).
        K_xx = self._reference_gram
        K_yy = compute_rbf_kernel(batch, batch, bandwidth=self._bandwidth_)
        K_xy = compute_rbf_kernel(reference, batch, bandwidth=self._bandwidth_)

        # Unbiased MMD^2 uses off-diagonal kernel means. For degenerate
        # one-sample inputs those denominators are zero; fall back to the
        # biased (always well-defined) estimator instead of returning NaN.
        if n > 1 and m > 1:
            mmd2 = (
                (np.sum(K_xx) - n) / (n * (n - 1))
                - 2 * np.sum(K_xy) / (n * m)
                + (np.sum(K_yy) - m) / (m * (m - 1))
            )
        else:
            mmd2 = float(
                np.mean(K_xx) - 2.0 * np.mean(K_xy) + np.mean(K_yy)
            )

        return float(max(0.0, mmd2))

    def summary(self):
        base = super().summary()
        base.update(
            {
                "bandwidth": self._bandwidth_,
                "bandwidth_explicit": self.bandwidth,
                "subsample": self.subsample,
                "reference_size": (
                    len(self._reference_data) if self._reference_data is not None else 0
                ),
            }
        )
        return base
