# Data Drift Detection Tool

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-11/11_Passing-brightgreen)

A production-ready Python tool for detecting statistical distribution shifts in machine learning model inputs. Monitors data drift using multiple statistical methods and sends alerts when drift is detected.

## Problem Statement

Machine learning models degrade silently when production data differs from training data. **Data drift** is when the statistical properties of input features change over time, causing model predictions to become unreliable.

**Example:**
- Train house price model on 2024 data (avg: $500k)
- Deploy to production
- Market crashes in 2025 (avg: $300k)
- Model still predicts based on $500k houses → predictions are garbage
- No one notices until users complain

This tool detects that drift automatically before damage occurs.

![Distribution Comparison](visuals/01_distribution_comparison.png)

## Features

- **4 Statistical Detection Methods**
  - Kolmogorov-Smirnov Test (KS Test)
  - Wasserstein Distance
  - Jensen-Shannon Divergence
  - Summary Statistics (mean, variance)

- **Consensus Voting** — requires 2+/4 methods to agree before alerting (reduces false positives)

- **Multiple Usage Modes**
  - One-time drift check via CLI
  - Continuous monitoring daemon with configurable intervals
  - Python library for integration into existing pipelines

- **Alert Integration** — webhook support (Slack, Discord, Teams) with per-column cooldown to prevent spam

- **Production Quality** — 11 unit tests, input validation, error handling, structured logging

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/drift-detector.git
cd drift-detector
pip install -r requirements.txt
```

## Quick Start

### One-Time Drift Check

```bash
python3 cli.py training_data.csv production_data.csv --column price
```

```
Loading data...

Analyzing price...
  price: DRIFT DETECTED (4/4 methods agree)

============================================================
Columns analyzed: 1
Drift detected:   1
Drifted columns:  price
============================================================
```

### Continuous Monitoring

```bash
python3 monitor.py training_data.csv production_data.csv --interval 3600
```

```
============================================================
CONTINUOUS DRIFT MONITORING STARTED
Training data:   training_data.csv
Production data: production_data.csv
Check interval:  3600s
============================================================

CHECK #1 at 2026-07-10 17:45:30
------------------------------------------------------------
  price: DRIFT DETECTED (4/4 methods agree)
------------------------------------------------------------
SUMMARY: 1 column(s) with drift
  - price
```

## Usage

### CLI — One-Time Check

```bash
python3 cli.py <training_csv> <production_csv> [options]
```

| Option | Description |
|---|---|
| `--column COL` | Single column to analyze |
| `--columns COL1,COL2` | Multiple columns (comma-separated) |
| `--columns all` | Analyze all numeric columns |
| `--webhook URL` | Webhook URL for alerts |
| `--output FILE` | Save results to JSON |
| `--plots DIR` | Save distribution plots to directory |

```bash
# Single column
python3 cli.py training.csv production.csv --column price

# Multiple columns with JSON output
python3 cli.py training.csv production.csv --columns price,demand --output results.json

# All columns with plots and alerts
python3 cli.py training.csv production.csv --columns all --plots plots/ --webhook $SLACK_WEBHOOK
```

### CLI — Continuous Monitoring

```bash
python3 monitor.py <training_csv> <production_csv> [options]
```

| Option | Description |
|---|---|
| `--columns all` | Columns to monitor (default: all) |
| `--interval SECONDS` | Check interval (default: 3600) |
| `--webhook URL` | Webhook for alerts |
| `--cooldown SECONDS` | Min seconds between alerts per column (default: 21600) |

```bash
# Check every hour
python3 monitor.py training.csv production.csv --interval 3600

# Run in background, log to file
nohup python3 monitor.py training.csv production.csv \
  --interval 3600 \
  --webhook $SLACK_WEBHOOK > monitor.log 2>&1 &

# Watch live
tail -f monitor.log
```

### Python Library

```python
from drift_detector import DriftDetector

detector = DriftDetector(training_data)
results = detector.detect_all(production_data)

if results['overall_drift_detected']:
    print(f"Drift detected — {results['methods_agreeing']}/4 methods agree")
```

#### Individual Methods

```python
# KS Test
ks = detector.detect_ks(production_data)
print(f"p-value: {ks['p_value']}")

# Wasserstein Distance
ws = detector.detect_wasserstein(production_data)
print(f"Normalized distance: {ws['normalized_distance']}")

# Jensen-Shannon Divergence
js = detector.detect_jensen_shannon(production_data)
print(f"Divergence: {js['jensen_shannon_divergence']}")

# Summary Statistics
ss = detector.detect_summary_stats(production_data)
print(f"Mean drift: {ss['mean_drift']}")
```

#### Custom Thresholds

```python
detector = DriftDetector(
    training_data,
    threshold_ks=0.01,            # Stricter KS test
    threshold_wasserstein=0.05,
    threshold_js=0.05,
    threshold_stats_std=3         # Allow 3 std devs
)
```

## Detection Methods

![CDF Comparison](visuals/02_cdf_comparison.png)

![Methods Comparison](visuals/03_methods_comparison.png)

### Kolmogorov-Smirnov Test
Compares the CDFs of two datasets. Returns a p-value — below 0.05 means the distributions are statistically different.

### Wasserstein Distance
Measures the "work" needed to transform one distribution into another (Earth Mover's Distance). Normalized by reference range for comparability.

### Jensen-Shannon Divergence
Symmetric measure of how different two probability distributions are. Uses kernel density estimation to build smooth distributions before comparing.

### Summary Statistics
Checks if the production mean falls outside ±2 standard deviations of the reference mean, and if the variance ratio falls outside [0.5, 2.0].

### Why Consensus Voting?

No single method is perfect. Requiring 2+/4 methods to agree:
- Reduces false positives (avoids unnecessary alerts)
- Catches real drift (multiple statistical perspectives)
- Handles edge cases where one method misfires

## Configuration

`config.json` sets default thresholds:

```json
{
  "threshold_ks": 0.05,
  "threshold_wasserstein": 0.1,
  "threshold_js": 0.1,
  "threshold_stats_std": 2,
  "webhook_url": null,
  "log_file": "drift_detector.log"
}
```

## Testing

```bash
pytest tests/ -v
```

```
tests/test_detector.py::TestDriftDetector::test_detector_initialization PASSED
tests/test_detector.py::TestDriftDetector::test_ks_test_detects_drift PASSED
tests/test_detector.py::TestDriftDetector::test_ks_test_no_drift PASSED
tests/test_detector.py::TestDriftDetector::test_wasserstein_detects_drift PASSED
tests/test_detector.py::TestDriftDetector::test_jensen_shannon_detects_drift PASSED
tests/test_detector.py::TestDriftDetector::test_detect_all_method PASSED
tests/test_detector.py::TestDriftDetector::test_custom_thresholds PASSED
tests/test_detector.py::TestDriftDetector::test_insufficient_data_raises PASSED
tests/test_detector.py::TestDriftDetector::test_invalid_data_raises PASSED
tests/test_detector.py::TestDriftDetector::test_detect_ks_insufficient_production PASSED
tests/test_detector.py::TestDriftDetector::test_detect_all_no_drift PASSED

======================== 11 passed in 0.52s ========================
```

## Output JSON Format

```json
{
  "price": {
    "ks_test": {
      "drift_detected": true,
      "p_value": 0.0000036,
      "ks_statistic": 0.546,
      "confidence_pct": 100.0
    },
    "wasserstein": {
      "drift_detected": true,
      "wasserstein_distance": 144.85,
      "normalized_distance": 0.204
    },
    "jensen_shannon": {
      "drift_detected": true,
      "jensen_shannon_divergence": 0.452
    },
    "summary_stats": {
      "drift_detected": true,
      "mean_drift": true,
      "variance_ratio": 0.98
    },
    "overall_drift_detected": true,
    "methods_agreeing": 4
  }
}
```

## Project Structure

```
drift-detector/
├── drift_detector/
│   ├── __init__.py
│   ├── detector.py      # 4 detection methods + error handling
│   ├── alerts.py        # Webhook alert system
│   ├── logger.py        # Logging setup
│   └── config.py        # Configuration management
├── tests/
│   └── test_detector.py # 11 unit tests
├── visuals/             # Charts for documentation
├── cli.py               # One-time drift check CLI
├── monitor.py           # Continuous monitoring daemon
├── config.json          # Default thresholds
├── requirements.txt
└── .gitignore
```

## Data Format

Input CSVs must have numerical columns with at least 10 samples. Missing values (NaN) are dropped automatically.

```csv
price,demand,seasonality
500000,100,0.8
520000,105,0.82
480000,95,0.78
```

## Webhook Integration

Any service that accepts POST requests with JSON works. Setup examples:

**Slack:** api.slack.com/apps → Incoming Webhooks → Add Webhook to Workspace

**Discord:** Channel Settings → Integrations → Webhooks → New Webhook

```bash
python3 cli.py training.csv production.csv --column price --webhook $WEBHOOK_URL
```

## Troubleshooting

**`No module named 'drift_detector'`** — run from the project root directory.

**`InsufficientDataError`** — each CSV needs at least 10 rows per column.

**`KeyError: 'column_name'`** — verify the column exists in both CSVs with `python3 -c "import pandas as pd; print(pd.read_csv('file.csv').columns.tolist())"`.

**Webhook not firing** — alerts have a 6-hour cooldown per column by default; override with `--cooldown 0` for testing.

## License

MIT License

## Acknowledgments

- [SciPy](https://scipy.org/) for statistical methods
- [Pandas](https://pandas.pydata.org/) for data handling
- [pytest](https://pytest.org/) for testing framework
