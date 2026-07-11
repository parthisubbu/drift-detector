# Drift Detector

A production-ready Python library for detecting statistical distribution shifts in ML production data. Uses consensus voting across 4 statistical methods to ensure robust drift detection with low false positives.

## Quick Start

```bash
# Install
pip install drift-detector

# CLI usage
python cli.py training.csv production.csv --column price

# In Python
from drift_detector import DriftDetector

detector = DriftDetector(training_data)
drift_report = detector.detect(production_data)
print(drift_report)
```

## What It Does

When ML models go to production, the data distribution often shifts over time. This causes the model to make worse predictions. **Drift Detector** monitors for these shifts and alerts you.

Example:
- **Training data:** House prices 100k–500k (normal distribution)
- **Production data (6 months later):** House prices 150k–800k (shifted distribution)
- **Alert:** "Price distribution has shifted. Retrain model."

## Detection Methods (Consensus Voting)

The library uses **4 independent statistical tests**. A shift is flagged only if ≥3 agree:

1. **Kolmogorov-Smirnov Test** — Compares cumulative distributions
2. **Wasserstein Distance** — Measures "transport cost" between distributions
3. **Jensen-Shannon Divergence** — Symmetric KL divergence between distributions
4. **Summary Statistics** — Tracks changes in mean, std dev, skewness

**Why 4 methods?** No single test catches all drift types. Consensus voting is more robust than any single method.

## Features

### CLI Tool
```bash
python cli.py training.csv production.csv --column price --threshold 0.05
```

Outputs:
```
=== Drift Detection Report ===
Column: price
Drift detected: YES
Methods agreeing: 4/4
Recommendation: Retrain model
```

### Monitoring Daemon
```python
from drift_detector import DriftMonitor

monitor = DriftMonitor(
    training_data=df_train,
    check_interval=3600,  # Check every hour
    webhook_url="https://your-server.com/drift-alert"
)
monitor.start()
```

Continuously monitors production data and sends webhook alerts when drift is detected.

### Webhook Alerts
```json
{
  "timestamp": "2026-07-11T14:30:00Z",
  "column": "price",
  "drift_detected": true,
  "methods_agreeing": 4,
  "recommended_action": "retrain"
}
```

## Testing

11 unit tests covering:
- Correctness of each statistical method
- Consensus voting logic
- Edge cases (all same value, single data point, etc.)
- Integration with monitoring daemon

```bash
pytest test_drift_detector.py -v
```

All tests pass.

## API Reference

### DriftDetector

```python
detector = DriftDetector(
    reference_data,
    methods=['ks', 'wasserstein', 'js', 'stats'],
    threshold=0.05
)

report = detector.detect(test_data)
# Returns: {
#   'drift_detected': bool,
#   'methods_agreeing': int,
#   'per_method_scores': dict,
#   'recommendation': str
# }
```

### DriftMonitor

```python
monitor = DriftMonitor(
    training_data=df,
    check_interval=3600,
    webhook_url="https://..."
)
monitor.start()
monitor.stop()
```

## Examples

### Scenario 1: Detecting Price Shift
```python
training_prices = [100, 120, 150, 180, 200]  # Mean ~150
production_prices = [200, 220, 250, 280, 300]  # Mean ~250

detector = DriftDetector(training_prices)
report = detector.detect(production_prices)
print(report['drift_detected'])  # True
```

### Scenario 2: Robust to Noise
```python
# Training data with some outliers
training = [100, 105, 110, 500]  # Mostly 100-110, one outlier

# Production data with same distribution
production = [100, 106, 109, 502]  # Similar distribution

report = detector.detect(production)
print(report['drift_detected'])  # False (no real drift, just noise)
```

## Why Consensus Voting?

Each statistical method detects different types of drift:
- **KS test** — Catches shifts in distribution shape
- **Wasserstein** — Sensitive to shifts in mean/variance
- **JS divergence** — Robust to tail behavior
- **Summary stats** — Catches obvious mean/variance changes

Using all 4 ensures:
✅ Low false positives (consensus required)  
✅ High recall (catches most real drift)  
✅ Robust to edge cases

## Production Deployment

```python
# Docker example
FROM python:3.10
RUN pip install drift-detector
COPY training_data.csv .
COPY config.yaml .

CMD ["python", "-m", "drift_detector.daemon", "--config", "config.yaml"]
```

Monitor production data and alert via Slack/PagerDuty webhooks.

## Known Limitations

- Requires sufficient data samples (≥30) for statistical significance
- Univariate only (one column at a time)
- Assumes numeric data (categorical support coming)

## Why This Matters

Companies like Stripe, DoorDash, and Google deploy models that drift constantly. Catching drift early prevents bad predictions and revenue loss. This library makes that monitoring easy and robust.

## License

MIT
