"""Configuration management for Chess Vision."""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


class Config:
    """Configuration manager for Chess Vision."""

    DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent.parent / "config" / "default.yaml"

    def __init__(self, config_path: Optional[Path] = None):
        """Initialize configuration from YAML file.

        Args:
            config_path: Path to configuration file. Uses default if None.
        """
        self._config: Dict[str, Any] = {}
        self._load_config(config_path or self.DEFAULT_CONFIG_PATH)

    def _load_config(self, config_path: Path) -> None:
        """Load configuration from YAML file."""
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, "r") as f:
            self._config = yaml.safe_load(f)

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation.

        Args:
            key: Configuration key (e.g., 'model.hidden_channels')
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        keys = key.split(".")
        value = self._config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def __getitem__(self, key: str) -> Any:
        """Get configuration section."""
        return self._config[key]

    def __contains__(self, key: str) -> bool:
        """Check if key exists in configuration."""
        return key in self._config

    @property
    def model(self) -> Dict[str, Any]:
        """Get model configuration."""
        return self._config.get("model", {})

    @property
    def training(self) -> Dict[str, Any]:
        """Get training configuration."""
        return self._config.get("training", {})

    @property
    def data(self) -> Dict[str, Any]:
        """Get data configuration."""
        return self._config.get("data", {})

    @property
    def visualization(self) -> Dict[str, Any]:
        """Get visualization configuration."""
        return self._config.get("visualization", {})

    def merge(self, overrides: Dict[str, Any]) -> None:
        """Merge override values into configuration.

        Args:
            overrides: Dictionary of values to override
        """
        self._deep_merge(self._config, overrides)

    def _deep_merge(self, base: Dict, updates: Dict) -> None:
        """Recursively merge updates into base dictionary."""
        for key, value in updates.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_merge(base[key], value)
            else:
                base[key] = value

    def to_dict(self) -> Dict[str, Any]:
        """Return configuration as dictionary."""
        return self._config.copy()


# Global configuration instance
_global_config: Optional[Config] = None


def get_config(config_path: Optional[Path] = None) -> Config:
    """Get or create global configuration instance.

    Args:
        config_path: Optional path to configuration file

    Returns:
        Global Config instance
    """
    global _global_config

    if _global_config is None or config_path is not None:
        _global_config = Config(config_path)

    return _global_config
