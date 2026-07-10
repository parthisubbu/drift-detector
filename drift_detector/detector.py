import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance, gaussian_kde
from scipy.spatial.distance import jensenshannon


class DriftDetectorError(Exception):
    """Base exception for drift detector"""
    pass


class InsufficientDataError(DriftDetectorError):
    """Raised when data has too few samples"""
    pass


class InvalidDataError(DriftDetectorError):
    """Raised when data contains NaN or infinite values"""
    pass


class DriftDetector:
    """
    Multi-method data drift detection for numerical features.

    Detects statistical distribution shifts using:
    - Kolmogorov-Smirnov test
    - Wasserstein Distance
    - Jensen-Shannon Divergence
    - Summary Statistics
    """

    def __init__(self, reference_data, threshold_ks=0.05, threshold_wasserstein=0.1,
                 threshold_js=0.1, threshold_stats_std=2):
        """Initialize detector with reference (training) data."""
        reference_data = np.array(reference_data)

        if len(reference_data) < 10:
            raise InsufficientDataError("Need at least 10 samples")

        if not np.isfinite(reference_data).all():
            raise InvalidDataError("Data contains NaN or inf values")

        self.reference_data = reference_data
        self.threshold_ks = threshold_ks
        self.threshold_wasserstein = threshold_wasserstein
        self.threshold_js = threshold_js
        self.threshold_stats_std = threshold_stats_std

    def detect_ks(self, production_data):
        """Kolmogorov-Smirnov test."""
        try:
            production_data = np.array(production_data)

            if len(production_data) < 10:
                raise InsufficientDataError("Need at least 10 production samples")

            if not np.isfinite(production_data).all():
                raise InvalidDataError("Production data contains NaN or inf")

            statistic, p_value = ks_2samp(self.reference_data, production_data)

            return {
                'method': 'ks_test',
                'drift_detected': p_value < self.threshold_ks,
                'p_value': float(p_value),
                'ks_statistic': float(statistic),
                'confidence_pct': round((1 - p_value) * 100, 2),
                'error': None
            }
        except Exception as e:
            return {
                'method': 'ks_test',
                'drift_detected': False,
                'error': str(e)
            }

    def detect_wasserstein(self, production_data):
        """Wasserstein Distance."""
        try:
            production_data = np.array(production_data)

            if len(production_data) < 10:
                raise InsufficientDataError("Need at least 10 production samples")

            if not np.isfinite(production_data).all():
                raise InvalidDataError("Production data contains NaN or inf")

            distance = wasserstein_distance(self.reference_data, production_data)
            ref_range = self.reference_data.max() - self.reference_data.min()
            normalized_distance = distance / ref_range if ref_range > 0 else distance

            return {
                'method': 'wasserstein',
                'drift_detected': normalized_distance > self.threshold_wasserstein,
                'wasserstein_distance': float(distance),
                'normalized_distance': float(normalized_distance),
                'error': None
            }
        except Exception as e:
            return {
                'method': 'wasserstein',
                'drift_detected': False,
                'error': str(e)
            }

    def detect_jensen_shannon(self, production_data):
        """Jensen-Shannon Divergence."""
        try:
            production_data = np.array(production_data)

            if len(production_data) < 10:
                raise InsufficientDataError("Need at least 10 production samples")

            if not np.isfinite(production_data).all():
                raise InvalidDataError("Production data contains NaN or inf")

            x_min = min(self.reference_data.min(), production_data.min())
            x_max = max(self.reference_data.max(), production_data.max())
            x = np.linspace(x_min, x_max, 100)

            kde_ref = gaussian_kde(self.reference_data)
            kde_prod = gaussian_kde(production_data)

            p = kde_ref(x)
            q = kde_prod(x)

            p = p / p.sum()
            q = q / q.sum()

            divergence = jensenshannon(p, q)

            return {
                'method': 'jensen_shannon',
                'drift_detected': divergence > self.threshold_js,
                'jensen_shannon_divergence': float(divergence),
                'error': None
            }
        except Exception as e:
            return {
                'method': 'jensen_shannon',
                'drift_detected': False,
                'error': str(e)
            }

    def detect_summary_stats(self, production_data):
        """Summary Statistics."""
        try:
            production_data = np.array(production_data)

            if len(production_data) < 10:
                raise InsufficientDataError("Need at least 10 production samples")

            if not np.isfinite(production_data).all():
                raise InvalidDataError("Production data contains NaN or inf")

            ref_mean = self.reference_data.mean()
            ref_std = self.reference_data.std()
            prod_mean = production_data.mean()
            prod_std = production_data.std()

            lower_bound = ref_mean - (self.threshold_stats_std * ref_std)
            upper_bound = ref_mean + (self.threshold_stats_std * ref_std)

            mean_drift = prod_mean < lower_bound or prod_mean > upper_bound
            variance_ratio = prod_std / ref_std if ref_std > 0 else 1
            variance_drift = variance_ratio < 0.5 or variance_ratio > 2.0

            return {
                'method': 'summary_stats',
                'drift_detected': mean_drift or variance_drift,
                'reference_mean': float(ref_mean),
                'production_mean': float(prod_mean),
                'mean_drift': mean_drift,
                'variance_ratio': float(variance_ratio),
                'variance_drift': variance_drift,
                'error': None
            }
        except Exception as e:
            return {
                'method': 'summary_stats',
                'drift_detected': False,
                'error': str(e)
            }

    def detect_all(self, production_data):
        """Run all detection methods at once."""
        results = {
            'ks_test': self.detect_ks(production_data),
            'wasserstein': self.detect_wasserstein(production_data),
            'jensen_shannon': self.detect_jensen_shannon(production_data),
            'summary_stats': self.detect_summary_stats(production_data)
        }

        drifts = [r['drift_detected'] for r in results.values()]
        results['overall_drift_detected'] = bool(sum(drifts) >= 2)
        results['methods_agreeing'] = int(sum(drifts))

        return results
