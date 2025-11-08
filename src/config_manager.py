"""
Configuration management for multivariate time series analysis.

This module provides utilities for loading and managing configuration
from YAML files and environment variables.
"""

import yaml
import os
import logging
from typing import Dict, Any, Optional, Union
from pathlib import Path

logger = logging.getLogger(__name__)


class ConfigManager:
    """Manages configuration for the time series analysis project."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path or "config.yaml"
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r') as file:
                    config = yaml.safe_load(file)
                logger.info(f"Loaded configuration from {self.config_path}")
                return config or {}
            else:
                logger.warning(f"Configuration file {self.config_path} not found, using defaults")
                return self._get_default_config()
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'data': {
                'use_real_data': False,
                'data_source': 'GOOG',
                'start_date': '2020-01-01',
                'end_date': '2023-01-01',
                'n_observations': None
            },
            'preprocessing': {
                'stationarity_method': 'diff',
                'normalize': False,
                'normalization_method': 'minmax'
            },
            'forecasting': {
                'models': ['var', 'arima'],
                'steps': 30
            },
            'anomaly_detection': {
                'methods': ['statistical']
            },
            'visualization': {
                'figsize': [12, 8],
                'dpi': 100,
                'save_plots': False
            },
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'data.use_real_data')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'data.use_real_data')
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, path: Optional[str] = None) -> None:
        """
        Save configuration to file.
        
        Args:
            path: Path to save configuration (uses current path if None)
        """
        save_path = path or self.config_path
        
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w') as file:
                yaml.dump(self.config, file, default_flow_style=False, indent=2)
            logger.info(f"Configuration saved to {save_path}")
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
    
    def update_from_env(self) -> None:
        """Update configuration from environment variables."""
        env_mappings = {
            'DATA_USE_REAL_DATA': 'data.use_real_data',
            'DATA_SOURCE': 'data.data_source',
            'DATA_START_DATE': 'data.start_date',
            'DATA_END_DATE': 'data.end_date',
            'FORECASTING_STEPS': 'forecasting.steps',
            'LOGGING_LEVEL': 'logging.level'
        }
        
        for env_var, config_key in env_mappings.items():
            env_value = os.getenv(env_var)
            if env_value is not None:
                # Convert string values to appropriate types
                if env_value.lower() in ('true', 'false'):
                    env_value = env_value.lower() == 'true'
                elif env_value.isdigit():
                    env_value = int(env_value)
                
                self.set(config_key, env_value)
                logger.info(f"Updated {config_key} from environment variable {env_var}")
    
    def get_data_config(self) -> Dict[str, Any]:
        """Get data configuration."""
        return self.get('data', {})
    
    def get_preprocessing_config(self) -> Dict[str, Any]:
        """Get preprocessing configuration."""
        return self.get('preprocessing', {})
    
    def get_forecasting_config(self) -> Dict[str, Any]:
        """Get forecasting configuration."""
        return self.get('forecasting', {})
    
    def get_anomaly_detection_config(self) -> Dict[str, Any]:
        """Get anomaly detection configuration."""
        return self.get('anomaly_detection', {})
    
    def get_visualization_config(self) -> Dict[str, Any]:
        """Get visualization configuration."""
        return self.get('visualization', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration."""
        return self.get('logging', {})


def setup_logging(config: Optional[Dict[str, Any]] = None) -> None:
    """
    Setup logging configuration.
    
    Args:
        config: Logging configuration dictionary
    """
    if config is None:
        config_manager = ConfigManager()
        config = config_manager.get_logging_config()
    
    # Set logging level
    level = getattr(logging, config.get('level', 'INFO').upper())
    
    # Set logging format
    format_str = config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Configure logging
    handlers = [logging.StreamHandler()]
    
    # Add file handler if file path is specified
    log_file = config.get('file', 'analysis.log')
    if log_file:
        # Create logs directory if it doesn't exist
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format=format_str,
        handlers=handlers
    )
    
    logger.info("Logging configured")


def load_config(config_path: Optional[str] = None) -> ConfigManager:
    """
    Load configuration from file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        ConfigManager instance
    """
    config_manager = ConfigManager(config_path)
    config_manager.update_from_env()
    return config_manager
