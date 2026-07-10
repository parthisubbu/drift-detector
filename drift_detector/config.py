import json


class Config:
    """Load configuration from a JSON file or use defaults."""

    def __init__(self, config_file=None):
        if config_file:
            with open(config_file) as f:
                self.config = json.load(f)
        else:
            self.config = self.default_config()

    @staticmethod
    def default_config():
        return {
            "threshold_ks": 0.05,
            "threshold_wasserstein": 0.1,
            "threshold_js": 0.1,
            "threshold_stats_std": 2,
            "webhook_url": None,
            "log_file": "drift_detector.log"
        }

    def get(self, key, default=None):
        return self.config.get(key, default)
