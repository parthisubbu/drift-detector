import time
import pandas as pd
import argparse
import json
from datetime import datetime
from drift_detector import DriftDetector, DriftAlertManager
from drift_detector.logger import logger


class ContinuousMonitor:
    """Monitor for drift continuously"""

    def __init__(self, training_file, production_file, columns=None,
                 webhook_url=None, check_interval=3600, alert_cooldown=21600):
        """
        Args:
            training_file: Path to training data CSV
            production_file: Path to production data CSV (updates regularly)
            columns: Features to monitor (None = all)
            webhook_url: Webhook for alerts
            check_interval: Seconds between checks (default 1 hour = 3600)
            alert_cooldown: Min seconds between alerts for same column (default 6 hours)
        """
        self.training_file = training_file
        self.production_file = production_file
        self.columns = columns
        self.webhook_url = webhook_url
        self.check_interval = check_interval
        self.alert_cooldown = alert_cooldown
        self.alert_manager = DriftAlertManager(webhook_url) if webhook_url else None
        self.last_alert_times = {}
        self.check_count = 0

    def run(self):
        """Run monitoring loop"""
        logger.info("=" * 60)
        logger.info("CONTINUOUS DRIFT MONITORING STARTED")
        logger.info(f"Training data: {self.training_file}")
        logger.info(f"Production data: {self.production_file}")
        logger.info(f"Check interval: {self.check_interval} seconds")
        logger.info(f"Alert cooldown: {self.alert_cooldown} seconds")
        logger.info("=" * 60)

        print("=" * 60)
        print("CONTINUOUS DRIFT MONITORING STARTED")
        print(f"Training data:   {self.training_file}")
        print(f"Production data: {self.production_file}")
        print(f"Check interval:  {self.check_interval}s")
        print(f"Alert cooldown:  {self.alert_cooldown}s")
        print("=" * 60)

        try:
            while True:
                self.check_count += 1
                self._run_check()
                print(f"\nNext check in {self.check_interval} seconds...")
                logger.info(f"Next check in {self.check_interval} seconds...")
                time.sleep(self.check_interval)

        except KeyboardInterrupt:
            print("\nMonitoring stopped.")
            logger.info("Monitoring stopped by user")
        except Exception as e:
            logger.error(f"Fatal error: {e}")
            raise

    def _run_check(self):
        """Run a single drift detection check across all monitored columns."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\nCHECK #{self.check_count} at {timestamp}")
        print("-" * 60)
        logger.info(f"CHECK #{self.check_count} at {timestamp}")

        try:
            train_df = pd.read_csv(self.training_file)
            prod_df = pd.read_csv(self.production_file)

            if self.columns is None or self.columns == 'all':
                cols_to_check = list(train_df.columns)
            else:
                cols_to_check = [c.strip() for c in self.columns.split(',')]

            drifted_columns = []

            for col in cols_to_check:
                if col not in train_df.columns or col not in prod_df.columns:
                    print(f"  {col}: skipping (not in both files)")
                    logger.warning(f"{col}: not in both files, skipping")
                    continue

                try:
                    train_data = train_df[col].dropna().values.astype(float)
                    prod_data = prod_df[col].dropna().values.astype(float)

                    if len(train_data) < 10 or len(prod_data) < 10:
                        print(f"  {col}: skipping (insufficient data)")
                        logger.warning(f"{col}: insufficient data")
                        continue

                    detector = DriftDetector(train_data)
                    results = detector.detect_all(prod_data)

                    if results['overall_drift_detected']:
                        msg = f"{col}: DRIFT DETECTED ({results['methods_agreeing']}/4 methods)"
                        print(f"  {msg}")
                        logger.warning(msg)
                        drifted_columns.append((col, results))

                        if self._should_alert(col):
                            self._send_alert(col, results)
                            self.last_alert_times[col] = datetime.now()
                    else:
                        print(f"  {col}: OK - No drift")
                        logger.info(f"{col}: OK - No drift")

                except Exception as e:
                    print(f"  {col}: error - {e}")
                    logger.error(f"{col}: {e}")

            print("-" * 60)
            if drifted_columns:
                print(f"SUMMARY: {len(drifted_columns)} column(s) with drift")
                for col, _ in drifted_columns:
                    print(f"  - {col}")
                logger.warning(f"SUMMARY: {len(drifted_columns)} column(s) drifted: "
                               f"{[c for c, _ in drifted_columns]}")
            else:
                print("SUMMARY: All columns normal")
                logger.info("SUMMARY: All columns normal")

        except Exception as e:
            print(f"Error during check: {e}")
            logger.error(f"Error during check: {e}")

    def _should_alert(self, column):
        """Return True if cooldown has elapsed since last alert for this column."""
        if column not in self.last_alert_times:
            return True
        elapsed = (datetime.now() - self.last_alert_times[column]).total_seconds()
        return elapsed > self.alert_cooldown

    def _send_alert(self, column, results):
        """Send webhook alert for a drifted column."""
        print(f"  Sending alert for {column}...")
        logger.info(f"Sending alert for {column}")

        if self.alert_manager:
            success = self.alert_manager.send_alert(column, True, results)
            status = "sent" if success else "failed"
            print(f"  Alert {status}")
            logger.info(f"Alert {status} for {column}")
        else:
            print(f"  No webhook configured")
            logger.warning("No webhook configured, alert not sent")


def main():
    parser = argparse.ArgumentParser(description="Continuous data drift monitoring")

    parser.add_argument('training', help='Training data CSV')
    parser.add_argument('production', help='Production data CSV')
    parser.add_argument('--columns', default='all',
                        help='Columns to monitor (comma-separated or "all")')
    parser.add_argument('--interval', type=int, default=3600,
                        help='Check interval in seconds (default 3600 = 1 hour)')
    parser.add_argument('--webhook', help='Webhook URL for alerts (optional)')
    parser.add_argument('--cooldown', type=int, default=21600,
                        help='Alert cooldown in seconds (default 21600 = 6 hours)')

    args = parser.parse_args()

    monitor = ContinuousMonitor(
        training_file=args.training,
        production_file=args.production,
        columns=args.columns,
        webhook_url=args.webhook,
        check_interval=args.interval,
        alert_cooldown=args.cooldown,
    )

    monitor.run()


if __name__ == '__main__':
    main()
