"""Logging configuration module for Chess Vision."""

import logging
import logging.config
import os
from pathlib import Path
from typing import Optional

import yaml


def setup_logging(
    config_path: Optional[str] = None,
    default_level: int = logging.INFO,
    env_key: str = "CHESS_VISION_LOG_CONFIG"
) -> None:
    """
    Setup logging configuration.
    
    Args:
        config_path: Path to logging configuration YAML file
        default_level: Default logging level if config not found
        env_key: Environment variable to check for config path
    """
    # Check environment variable first
    path = os.getenv(env_key, config_path)
    
    if path is None:
        # Use default config path
        path = Path(__file__).parent.parent.parent.parent / "config" / "logging.yaml"
    else:
        path = Path(path)
    
    # Ensure logs directory exists
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    
    if path.exists():
        with open(path, "r") as f:
            try:
                config = yaml.safe_load(f)
                logging.config.dictConfig(config)
                logging.getLogger(__name__).debug(f"Loaded logging config from {path}")
            except Exception as e:
                logging.basicConfig(level=default_level)
                logging.getLogger(__name__).warning(
                    f"Failed to load logging config from {path}: {e}. Using basic config."
                )
    else:
        logging.basicConfig(level=default_level)
        logging.getLogger(__name__).info(
            f"Logging config not found at {path}. Using basic config."
        )


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with the given name, prefixed with 'chess_vision'.
    
    Args:
        name: Logger name (will be prefixed with 'chess_vision.')
        
    Returns:
        Configured logger instance
    """
    if not name.startswith("chess_vision"):
        name = f"chess_vision.{name}"
    return logging.getLogger(name)


class LogContext:
    """Context manager for temporary logging level changes."""
    
    def __init__(self, logger: logging.Logger, level: int):
        self.logger = logger
        self.new_level = level
        self.old_level = logger.level
    
    def __enter__(self):
        self.logger.setLevel(self.new_level)
        return self.logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.setLevel(self.old_level)
        return False


class TrainingLogger:
    """Specialized logger for training metrics and progress."""
    
    def __init__(self, name: str = "training"):
        self.logger = get_logger(name)
        self.epoch = 0
        self.step = 0
    
    def set_epoch(self, epoch: int) -> None:
        """Set current epoch for logging context."""
        self.epoch = epoch
    
    def set_step(self, step: int) -> None:
        """Set current step for logging context."""
        self.step = step
    
    def log_metrics(self, metrics: dict, prefix: str = "") -> None:
        """
        Log training metrics.
        
        Args:
            metrics: Dictionary of metric names and values
            prefix: Optional prefix for metric names
        """
        metrics_str = " | ".join(
            f"{prefix}{k}: {v:.4f}" if isinstance(v, float) else f"{prefix}{k}: {v}"
            for k, v in metrics.items()
        )
        self.logger.info(f"Epoch {self.epoch} Step {self.step} | {metrics_str}")
    
    def log_checkpoint(self, path: str, metrics: Optional[dict] = None) -> None:
        """
        Log checkpoint save.
        
        Args:
            path: Path where checkpoint was saved
            metrics: Optional metrics at checkpoint time
        """
        msg = f"Checkpoint saved to {path}"
        if metrics:
            metrics_str = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            msg += f" ({metrics_str})"
        self.logger.info(msg)
    
    def log_lr(self, lr: float, scheduler_name: str = "") -> None:
        """Log learning rate change."""
        msg = f"Learning rate: {lr:.2e}"
        if scheduler_name:
            msg += f" (scheduler: {scheduler_name})"
        self.logger.debug(msg)


# Initialize logging when module is imported
setup_logging()
