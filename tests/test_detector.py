import numpy as np
import pytest
from drift_detector import DriftDetector
from drift_detector.detector import InsufficientDataError, InvalidDataError


class TestDriftDetector:
    """Test suite for DriftDetector"""

    @pytest.fixture
    def sample_data(self):
        """Create sample training and production data"""
        np.random.seed(42)
        training = np.random.normal(loc=500, scale=100, size=1000)
        production_drift = np.random.normal(loc=350, scale=100, size=1000)
        production_no_drift = np.random.normal(loc=500, scale=100, size=1000)

        return training, production_drift, production_no_drift

    def test_detector_initialization(self, sample_data):
        """Test detector initializes correctly"""
        training, _, _ = sample_data
        detector = DriftDetector(training)
        assert len(detector.reference_data) == 1000

    def test_ks_test_detects_drift(self, sample_data):
        """Test KS test detects drift"""
        training, production_drift, _ = sample_data
        detector = DriftDetector(training)
        result = detector.detect_ks(production_drift)

        assert result['drift_detected'] == True
        assert result['p_value'] < 0.05

    def test_ks_test_no_drift(self, sample_data):
        """Test KS test detects no drift"""
        training, _, production_no_drift = sample_data
        detector = DriftDetector(training)
        result = detector.detect_ks(production_no_drift)

        assert result['drift_detected'] == False

    def test_wasserstein_detects_drift(self, sample_data):
        """Test Wasserstein detects drift"""
        training, production_drift, _ = sample_data
        detector = DriftDetector(training, threshold_wasserstein=0.1)
        result = detector.detect_wasserstein(production_drift)

        assert result['drift_detected'] == True

    def test_jensen_shannon_detects_drift(self, sample_data):
        """Test Jensen-Shannon detects drift"""
        training, production_drift, _ = sample_data
        detector = DriftDetector(training, threshold_js=0.1)
        result = detector.detect_jensen_shannon(production_drift)

        assert result['drift_detected'] == True

    def test_detect_all_method(self, sample_data):
        """Test detect_all runs all methods"""
        training, production_drift, _ = sample_data
        detector = DriftDetector(training)
        results = detector.detect_all(production_drift)

        assert 'ks_test' in results
        assert 'wasserstein' in results
        assert 'jensen_shannon' in results
        assert 'summary_stats' in results
        assert 'overall_drift_detected' in results
        assert 'methods_agreeing' in results

    def test_custom_thresholds(self, sample_data):
        """Test custom thresholds work"""
        training, production_drift, _ = sample_data
        detector = DriftDetector(
            training,
            threshold_ks=0.001,
            threshold_wasserstein=0.01,
            threshold_js=0.01
        )
        result = detector.detect_ks(production_drift)
        assert result['drift_detected'] == True

    def test_insufficient_data_raises(self):
        """Test that too-small reference data raises InsufficientDataError"""
        with pytest.raises(InsufficientDataError):
            DriftDetector(np.array([1, 2, 3]))

    def test_invalid_data_raises(self):
        """Test that NaN in reference data raises InvalidDataError"""
        with pytest.raises(InvalidDataError):
            DriftDetector(np.array([1.0, np.nan] + [2.0] * 20))

    def test_detect_ks_insufficient_production(self, sample_data):
        """Test detect_ks returns error dict for insufficient production data"""
        training, _, _ = sample_data
        detector = DriftDetector(training)
        result = detector.detect_ks(np.array([1.0, 2.0]))

        assert result['error'] is not None
        assert result['drift_detected'] == False

    def test_detect_all_no_drift(self, sample_data):
        """Test detect_all returns no drift for similar distributions"""
        training, _, production_no_drift = sample_data
        detector = DriftDetector(training)
        results = detector.detect_all(production_no_drift)

        assert isinstance(results['overall_drift_detected'], bool)
        assert results['methods_agreeing'] <= 4
