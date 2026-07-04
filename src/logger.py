import logging
import sys
from typing import Dict, Any

def setup_global_logger(config: Dict[str, Any]) -> None:
    """
    Configures the global logging framework based on the central config.yaml file.
    Ensures that all modules share a unified, academic-standard logging format
    and output streams.
    """
    log_config = config.get("logging", {})
    level_str = log_config.get("level", "INFO").upper()
    log_format = log_config.get("format", "[%(levelname)s] %(name)s - %(message)s")
    
    # Safely resolve the logging level from the string configuration
    numeric_level = getattr(logging, level_str, logging.INFO)
    
    logging.basicConfig(
        level=numeric_level,
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout)
        ],
        force=True  # Overrides any existing default Jupyter notebook loggers
    )