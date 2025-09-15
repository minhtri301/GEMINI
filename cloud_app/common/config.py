import logging
import sys
from typing import Tuple

from loguru import logger


class AppConfigs:
    debug: bool = True
    deploy_env: str = "DEVELOPMENT"
    
    # App configuration
    app_name: str = "PPE03"
    
    # Kafka configuration
    kafka_broker: str = "localhost:9092"
    kafka_deepstream_topic: str = "deepstream_detections"
    kafka_evidence_topic: str = "evidence_events"

    # Log configs
    logging_level: int = logging.INFO
    loggers: Tuple[str, str] = ("uvicorn.asgi", "uvicorn.access")

    def configure_logging(self) -> None:
        logger.configure(
            handlers=[{"sink": sys.stderr, "level": self.logging_level}]
        )


cfg = AppConfigs()