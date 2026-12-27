"""Confidence-Drift Correlation Module.

This is ProductionDriftDetection's novel research component. It tracks the relationship
between model confidence degradation and distribution drift over time,
providing early warning signals by determining whether confidence changes
precede drift detection.

The module implements:
- Confidence-drift cross-correlation analysis
- Lead-lag relationship estimation
- Early warning indicator generation
- Trend statistics and visualization data
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from production_drift_detection.utils.logging import get_logger


class ConfidenceDriftCorrelation:
    """Analyze the relationship between model confidence and data drift.

    This module addresses the research hypothesis that confidence degradation
    can serve as an earlier warning signal than accuracy degradation or
    drift scores alone.

    Parameters
    ----------
    max_lag : int, optional
        Maximum lag for cross-correlation analysis, by default 10.
    name : str, optional
        Module name.
    """

    def __init__(
        self,
        max_lag: int = 10,
        name: Optional[str] = None,
        drift_thresholds: Optional[Dict[str, float]] = None,
        confidence_drop_threshold: float = 0.1,
    ):
        self.max_lag = max_lag
        self.name = name or "ConfidenceDriftCorrelation"
        self.drift_thresholds = (
            dict(drift_thresholds)
            if drift_thresholds is not None
            else {"kl": 0.1, "psi": 0.1, "mmd": 0.05}
        )
        self.default_drift_threshold = 0.1
        self.confidence_drop_threshold = confidence_drop_threshold

        self._confidence_history: List[float] = []
        self._entropy_history: List[float] = []
        self._margin_history: List[float] = []
        self._drift_history: Dict[str, List[float]] = {}
        self._timestamps: List[pd.Timestamp] = []
        self._early_warnings: List[Dict[str, Any]] = []

        self._logger = get_logger(f"production_drift_detection.{self.name}")

    def add_observation(
        self,
        confidence: float,
        drift_scores: Dict[str, float],
        entropy: Optional[float] = None,
        margin: Optional[float] = None,
    ) -> None:
        """Add a single observation point.

        Parameters
        ----------
        confidence : float
            Mean confidence for the current batch.
        drift_scores : dict of str to float
            Drift scores from each detector.
        entropy : float, optional
            Mean entropy for the current batch.
        margin : float, optional
            Mean margin for the current batch.
        """
        self._confidence_history.append(float(confidence))
        self._timestamps.append(pd.Timestamp.now())
        self._entropy_history.append(float(entropy) if entropy is not None else np.nan)
        self._margin_history.append(float(margin) if margin is not None else np.nan)

        n_obs = len(self._confidence_history)
        # Keep every drift series aligned with the observation axis: pad
        # missing detectors with NaN so partial drift_scores never misalign
        # the histories (and hence never break correlation computation).
        for det_name in list(self._drift_history.keys()):
            if det_name not in drift_scores:
                self._drift_history[det_name].append(np.nan)
        for det_name, score in drift_scores.items():
            if det_name not in self._drift_history:
                self._drift_history[det_name] = [np.nan] * (n_obs - 1)
            self._drift_history[det_name].append(float(score))

        # Check for early warning
        warning = self._check_early_warning(confidence, drift_scores)
        if warning:
            self._early_warnings.append(warning)

    def _check_early_warning(
        self,
        confidence: float,
        drift_scores: Dict[str, float],
    ) -> Optional[Dict[str, Any]]:
        """Check if this observation forms an early warning signal.

        An early warning is flagged when confidence drops significantly
        while drift scores are still low, suggesting confidence may be
        a leading indicator.

        Parameters
        ----------
        confidence : float
            Current confidence.
        drift_scores : dict
            Current drift scores.

        Returns
        -------
        dict or None
            Early warning information if detected.
        """
        if len(self._confidence_history) < 3 or not drift_scores:
            return None

        # Compute baseline confidence from the earliest observations, never
        # including the current observation in its own baseline when only a
        # few points are available.
        history = self._confidence_history
        baseline = history[:3] if len(history) >= 4 else history[:1]
        baseline_conf = np.mean(baseline)
        conf_drop = (baseline_conf - confidence) / max(abs(baseline_conf), 1e-10)

        # Check if confidence dropped but drift is still low. Thresholds are
        # configurable per detector instead of a hardcoded positional list.
        drift_values = [
            float(v) for v in drift_scores.values() if v is not None and np.isfinite(v)
        ]
        if not drift_values:
            return None
        mean_drift = float(np.mean(drift_values))
        thresholds = [
            float(self.drift_thresholds.get(det_name, self.default_drift_threshold))
            for det_name in drift_scores
        ]
        avg_threshold = float(np.mean(thresholds)) if thresholds else self.default_drift_threshold

        if conf_drop > self.confidence_drop_threshold and mean_drift < avg_threshold:
            return {
                "timestamp": pd.Timestamp.now(),
                "confidence_drop_pct": float(conf_drop * 100),
                "mean_drift_score": float(mean_drift),
                "confidence": float(confidence),
                "drift_scores": drift_scores,
                "observation_index": len(self._confidence_history) - 1,
                "signal": "confidence_degrading_before_drift",
            }

        return None

    @staticmethod
    def _safe_correlation(a: np.ndarray, b: np.ndarray) -> float:
        """Compute Pearson correlation, returning 0 for degenerate inputs."""
        a_arr = np.asarray(a, dtype=float)
        b_arr = np.asarray(b, dtype=float)
        mask = np.isfinite(a_arr) & np.isfinite(b_arr)
        if int(np.sum(mask)) < 2:
            return 0.0
        a_arr = a_arr[mask]
        b_arr = b_arr[mask]
        if np.std(a_arr) <= 1e-12 or np.std(b_arr) <= 1e-12:
            return 0.0
        corr = float(np.corrcoef(a_arr, b_arr)[0, 1])
        return corr if np.isfinite(corr) else 0.0

    def compute_cross_correlation(
        self,
        drift_key: str = "kl",
        confidence_metric: str = "confidence",
    ) -> Dict[str, Any]:
        """Compute cross-correlation between confidence and drift series.

        Parameters
        ----------
        drift_key : str, optional
            Which drift detector to use, by default "kl".
        confidence_metric : str, optional
            Which confidence metric to use, by default "confidence".

        Returns
        -------
        dict
            Cross-correlation analysis results.
        """
        if drift_key not in self._drift_history:
            return {"error": f"No data for drift detector: {drift_key}"}

        metric_history = {
            "confidence": self._confidence_history,
            "entropy": self._entropy_history,
            "margin": self._margin_history,
        }
        if confidence_metric not in metric_history:
            return {
                "error": (
                    f"Unknown confidence_metric: {confidence_metric}; "
                    "choose from confidence, entropy, margin"
                )
            }
        conf = np.asarray(metric_history[confidence_metric], dtype=float)
        drift = np.asarray(self._drift_history[drift_key], dtype=float)

        # Align tails defensively in case historical data came from an older
        # partially-populated state.
        n_common = min(len(conf), len(drift))
        conf = conf[-n_common:]
        drift = drift[-n_common:]

        # Ignore observations where this detector had no score.
        valid = np.isfinite(conf) & np.isfinite(drift)
        if int(np.sum(valid)) < self.max_lag + 2:
            return {"status": "insufficient_data", "n_observations": int(np.sum(valid))}
        conf = conf[valid]
        drift = drift[valid]
        n_obs = len(conf)

        # Normalize both series (safe for zero-variance arrays)
        conf_norm = (conf - np.mean(conf)) / max(float(np.std(conf)), 1e-10)
        drift_norm = (drift - np.mean(drift)) / max(float(np.std(drift)), 1e-10)

        # Compute cross-correlation for lags
        correlations = []
        max_lag_count = min(self.max_lag, n_obs - 1)
        for lag in range(0, max_lag_count):
            if lag == 0:
                corr = self._safe_correlation(conf_norm, drift_norm)
                correlations.append({"lag": lag, "correlation": corr, "direction": "simultaneous"})
            else:
                # Confidence leads drift (confidence at t-lag correlated with drift at t)
                corr_lead = self._safe_correlation(conf_norm[:-lag], drift_norm[lag:])
                # Drift leads confidence
                corr_lag = self._safe_correlation(conf_norm[lag:], drift_norm[:-lag])
                correlations.append(
                    {
                        "lag": lag,
                        "confidence_leads_drift": corr_lead,
                        "drift_leads_confidence": corr_lag,
                    }
                )

        # Determine optimal lead-lag
        lead_corrs = [
            c.get("confidence_leads_drift", 0)
            for c in correlations
            if "confidence_leads_drift" in c
        ]
        lag_corrs = [
            c.get("drift_leads_confidence", 0)
            for c in correlations
            if "drift_leads_confidence" in c
        ]

        best_lead_lag = 0
        simultaneous_corr = abs(correlations[0].get("correlation", 0)) if correlations else 0

        # Check if confidence is a leading indicator
        if lead_corrs:
            max_lead_corr = max(abs(c) for c in lead_corrs)
            max_lag_corr = max(abs(c) for c in lag_corrs) if lag_corrs else 0

            if max_lead_corr > max_lag_corr and max_lead_corr > simultaneous_corr:
                best_idx = np.argmax([abs(c) for c in lead_corrs])
                best_lead_lag = best_idx + 1  # +1 because lag 0 is excluded

        return {
            "n_observations": len(conf),
            "confidence_trend": float(conf[-1] - conf[0]),
            "drift_trend": float(drift[-1] - drift[0]),
            "simultaneous_correlation": correlations[0] if correlations else None,
            "lead_lag_analysis": correlations,
            "confidence_is_leading_indicator": best_lead_lag > 0,
            "optimal_lag": best_lead_lag,
            "drift_std": float(np.std(drift)),
            "confidence_std": float(np.std(conf)),
        }

    def compute_early_warning_score(self) -> Dict[str, Any]:
        """Compute an early warning score based on confidence-drift dynamics.

        The early warning score combines:
        - Confidence degradation rate
        - Drift-to-confidence lag
        - Entropy increase rate (if available)
        - Margin compression (if available)

        Higher scores indicate stronger early warning signals.

        Returns
        -------
        dict
            Early warning score and components.
        """
        if len(self._confidence_history) < 4:
            return {"score": 0.0, "status": "insufficient_data"}

        conf = np.asarray(self._confidence_history, dtype=float)

        # Confidence degradation rate (negative = dropping)
        first_half = np.mean(conf[: len(conf) // 2])
        second_half = np.mean(conf[len(conf) // 2 :])
        degradation_rate = (second_half - first_half) / max(abs(first_half), 1e-10)

        # Drift acceleration (scale-normalised so near-zero baselines cannot
        # blow the ratio up to infinity)
        drift_acceleration = 0.0
        for drift_vals in self._drift_history.values():
            d = np.asarray(drift_vals, dtype=float)
            d = d[np.isfinite(d)]
            if len(d) >= 4:
                first_drift = np.mean(d[: len(d) // 2])
                second_drift = np.mean(d[len(d) // 2 :])
                scale = max(abs(first_drift), abs(second_drift), 1e-10)
                accel = (second_drift - first_drift) / scale
                drift_acceleration = max(drift_acceleration, float(accel))

        # Entropy increase (if entropy observations were supplied)
        entropy_increase = 0.0
        entropy = np.asarray(self._entropy_history, dtype=float)
        entropy = entropy[np.isfinite(entropy)]
        if len(entropy) >= 4:
            first_entropy = np.mean(entropy[: len(entropy) // 2])
            second_entropy = np.mean(entropy[len(entropy) // 2 :])
            scale = max(abs(first_entropy), abs(second_entropy), 1e-10)
            entropy_increase = float((second_entropy - first_entropy) / scale)

        # Margin compression (falling margin signals growing uncertainty)
        margin_decrease = 0.0
        margin = np.asarray(self._margin_history, dtype=float)
        margin = margin[np.isfinite(margin)]
        if len(margin) >= 4:
            first_margin = np.mean(margin[: len(margin) // 2])
            second_margin = np.mean(margin[len(margin) // 2 :])
            scale = max(abs(first_margin), abs(second_margin), 1e-10)
            margin_decrease = float((first_margin - second_margin) / scale)

        # Lead-lag advantage
        cross_corr = {}
        for det_name in self._drift_history:
            cross_corr[det_name] = self.compute_cross_correlation(drift_key=det_name)

        confidence_leads = any(
            cc.get("confidence_is_leading_indicator", False) for cc in cross_corr.values()
        )

        # Combine into early warning score (0-100)
        score = 0.0
        components = {}

        if degradation_rate < -0.05:
            conf_component = min(abs(degradation_rate) * 50, 50)
            score += conf_component
            components["confidence_degradation"] = conf_component

        if drift_acceleration > 0.1:
            drift_component = min(drift_acceleration * 30, 30)
            score += drift_component
            components["drift_acceleration"] = drift_component

        if entropy_increase > 0.05:
            entropy_component = min(entropy_increase * 20, 20)
            score += entropy_component
            components["entropy_increase"] = entropy_component

        if margin_decrease > 0.05:
            margin_component = min(margin_decrease * 20, 20)
            score += margin_component
            components["margin_decrease"] = margin_component

        if confidence_leads:
            lead_component = 20.0
            score += lead_component
            components["leading_indicator"] = lead_component

        components["early_warning_score"] = min(score, 100)
        components["degradation_rate"] = float(degradation_rate)
        components["drift_acceleration"] = float(drift_acceleration)
        components["entropy_increase"] = float(entropy_increase)
        components["margin_decrease"] = float(margin_decrease)
        components["confidence_is_leading"] = confidence_leads

        return components

    def get_visualization_data(self) -> Dict[str, Any]:
        """Get data formatted for visualization.

        Returns
        -------
        dict
            Visualization-ready data with time series and correlation data.
        """
        return {
            "timestamps": [str(t) for t in self._timestamps],
            "confidence_history": self._confidence_history,
            "entropy_history": self._entropy_history,
            "margin_history": self._margin_history,
            "drift_history": self._drift_history,
            "early_warnings": self._early_warnings,
            "n_observations": len(self._confidence_history),
        }

    def summary(self) -> Dict[str, Any]:
        """Comprehensive summary of the correlation analysis.

        Returns
        -------
        dict
            Summary with all key findings.
        """
        score = self.compute_early_warning_score()
        cross_correlations = {}
        for det_name in self._drift_history:
            cross_correlations[det_name] = self.compute_cross_correlation(drift_key=det_name)

        return {
            "name": self.name,
            "n_observations": len(self._confidence_history),
            "n_early_warnings": len(self._early_warnings),
            "early_warning_score": score.get("early_warning_score", 0),
            "confidence_trend": (
                (
                    "decreasing"
                    if self._confidence_history
                    and self._confidence_history[-1] < np.mean(self._confidence_history[:2])
                    else "stable"
                )
                if len(self._confidence_history) >= 2
                else "insufficient"
            ),
            "confidence_is_leading_indicator": any(
                cc.get("confidence_is_leading_indicator", False)
                for cc in cross_correlations.values()
            ),
            "cross_correlations": cross_correlations,
            "explanation": (
                "Confidence-drift correlation measures whether changes in model "
                "confidence can serve as early warning signals for distribution shift. "
                "When confidence degrades before drift scores increase, it suggests "
                "confidence monitoring provides leading indicators for model degradation."
            ),
        }

    def reset(self) -> None:
        """Reset all stored data."""
        self._confidence_history = []
        self._entropy_history = []
        self._margin_history = []
        self._drift_history = {}
        self._timestamps = []
        self._early_warnings = []
        self._logger.info("ConfidenceDriftCorrelation reset")
