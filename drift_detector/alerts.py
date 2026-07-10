import requests
from datetime import datetime

class DriftAlertManager:
    """Send drift alerts via webhooks"""
    
    def __init__(self, webhook_url=None):
        self.webhook_url = webhook_url
    
    def send_alert(self, feature, drift_detected, results):
        """Send drift alert"""
        if not self.webhook_url:
            return False
        
        payload = self._build_payload(feature, drift_detected, results)
        
        try:
            response = requests.post(self.webhook_url, json=payload, timeout=5)
            return response.status_code == 200
        except Exception as e:
            print(f"Alert failed: {e}")
            return False
    
    def _build_payload(self, feature, drift_detected, results):
        status = "🚨 DRIFT DETECTED" if drift_detected else "✅ NO DRIFT"
        
        return {
            "status": status,
            "feature": feature,
            "drift_detected": drift_detected,
            "timestamp": datetime.now().isoformat(),
            "methods_agreeing": results.get('methods_agreeing', 0),
            "confidence_pct": (results.get('methods_agreeing', 0) / 4) * 100
        }
