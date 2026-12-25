import json
import logging
import sys
from datetime import datetime, timezone

class JsonFormatter(logging.Formatter):
    def format(self, record):
        data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage()
        }
        event = getattr(record, "event", None)
        log_data = getattr(record, "data", None)
        if event is not None:
            data["event"] = event
        if log_data is not None:
            data["data"] = log_data
        return json.dumps(data, ensure_ascii=False)

def setup_logger(name="legal_classifier"):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger

logger = setup_logger()