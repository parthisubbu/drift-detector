import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drift_detector import DriftDetector, DriftAlertManager
from drift_detector.logger import logger


def save_visualizations(train_data, prod_data, column, output_dir='plots'):
    """Save distribution comparison plots for a single column."""
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(train_data, bins=30, alpha=0.6, label='Training', color='blue')
    axes[0].hist(prod_data, bins=30, alpha=0.6, label='Production', color='red')
    axes[0].set_title(f'{column} - Distribution Comparison')
    axes[0].set_xlabel('Value')
    axes[0].set_ylabel('Frequency')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    sorted_train = np.sort(train_data)
    sorted_prod = np.sort(prod_data)
    axes[1].plot(sorted_train, np.linspace(0, 1, len(sorted_train)), label='Training', linewidth=2)
    axes[1].plot(sorted_prod, np.linspace(0, 1, len(sorted_prod)), label='Production', linewidth=2)
    axes[1].set_title(f'{column} - CDF Comparison')
    axes[1].set_xlabel('Value')
    axes[1].set_ylabel('Cumulative Probability')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    filepath = f"{output_dir}/{column}_drift.png"
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"Saved plot: {filepath}")


def main():
    parser = argparse.ArgumentParser(description="Detect data drift in ML production data")

    parser.add_argument('training', help='Training data CSV file')
    parser.add_argument('production', help='Production data CSV file')
    parser.add_argument('--column', help='Single column to analyze (legacy)')
    parser.add_argument('--columns', help='Columns to analyze (comma-separated, or "all")')
    parser.add_argument('--webhook', help='Webhook URL for alerts (optional)')
    parser.add_argument('--output', help='Save results to JSON (optional)')
    parser.add_argument('--plots', help='Directory to save distribution plots (optional)')

    args = parser.parse_args()

    logger.info(f"Loading data: training={args.training}, production={args.production}")
    print("Loading data...")
    train_df = pd.read_csv(args.training)
    prod_df = pd.read_csv(args.production)

    # Resolve which columns to analyze
    if args.columns == 'all' or args.columns is None and args.column is None:
        columns = list(train_df.columns)
    elif args.columns:
        columns = [c.strip() for c in args.columns.split(',')]
    else:
        columns = [args.column]

    all_results = {}

    for col in columns:
        if col not in train_df.columns or col not in prod_df.columns:
            print(f"  Skipping {col} (not in both files)")
            logger.warning(f"Skipping column {col}: not present in both files")
            continue

        try:
            train_data = train_df[col].dropna().values.astype(float)
            prod_data = prod_df[col].dropna().values.astype(float)
        except (ValueError, TypeError) as e:
            print(f"  Skipping {col} (non-numeric): {e}")
            logger.warning(f"Skipping column {col}: {e}")
            continue

        logger.info(f"Analyzing {col}: {len(train_data)} training, {len(prod_data)} production samples")
        print(f"\nAnalyzing {col}...")

        try:
            detector = DriftDetector(train_data)
            results = detector.detect_all(prod_data)
        except Exception as e:
            print(f"  Error analyzing {col}: {e}")
            logger.error(f"Error analyzing {col}: {e}")
            continue

        all_results[col] = results

        if results['overall_drift_detected']:
            print(f"  DRIFT DETECTED ({results['methods_agreeing']}/4 methods agree)")
            logger.warning(f"DRIFT DETECTED in {col} ({results['methods_agreeing']}/4 methods)")
        else:
            print(f"  NO DRIFT ({results['methods_agreeing']}/4 methods flagged)")
            logger.info(f"No drift in {col}")

        if args.plots:
            save_visualizations(train_data, prod_data, col, args.plots)

        if args.webhook and results['overall_drift_detected']:
            alert_manager = DriftAlertManager(args.webhook)
            if alert_manager.send_alert(col, results['overall_drift_detected'], results):
                print(f"  Alert sent for {col}")
            else:
                print(f"  Failed to send alert for {col}")

    # Summary
    print("\n" + "=" * 60)
    drifted = [col for col, r in all_results.items() if r['overall_drift_detected']]
    print(f"Columns analyzed: {len(all_results)}")
    print(f"Drift detected:   {len(drifted)}")
    if drifted:
        print(f"Drifted columns:  {', '.join(drifted)}")
    print("=" * 60)

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nResults saved to {args.output}")
        logger.info(f"Results saved to {args.output}")


if __name__ == '__main__':
    main()
