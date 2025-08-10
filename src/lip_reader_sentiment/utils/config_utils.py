"""
Configuration utilities
"""

import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
import logging

from .logger import get_logger

logger = get_logger(__name__)


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from file
    
    Args:
        config_path: Path to configuration file (.json or .yaml/.yml)
        
    Returns:
        Configuration dictionary
    """
    try:
        config_path = Path(config_path)
        
        if not config_path.exists():
            logger.warning(f"Configuration file not found: {config_path}")
            return {}
        
        with open(config_path, 'r', encoding='utf-8') as f:
            if config_path.suffix.lower() in ['.yaml', '.yml']:
                config = yaml.safe_load(f)
            elif config_path.suffix.lower() == '.json':
                config = json.load(f)
            else:
                raise ValueError(f"Unsupported config file format: {config_path.suffix}")
        
        logger.info(f"Configuration loaded from {config_path}")
        return config or {}
        
    except Exception as e:
        logger.error(f"Error loading configuration: {str(e)}")
        return {}


def save_config(config: Dict[str, Any], config_path: Union[str, Path]) -> bool:
    """
    Save configuration to file
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration file
        
    Returns:
        True if successful, False otherwise
    """
    try:
        config_path = Path(config_path)
        
        # Create directory if it doesn't exist
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            if config_path.suffix.lower() in ['.yaml', '.yml']:
                yaml.dump(config, f, default_flow_style=False, indent=2)
            elif config_path.suffix.lower() == '.json':
                json.dump(config, f, indent=2, ensure_ascii=False)
            else:
                raise ValueError(f"Unsupported config file format: {config_path.suffix}")
        
        logger.info(f"Configuration saved to {config_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error saving configuration: {str(e)}")
        return False


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge two configuration dictionaries
    
    Args:
        base_config: Base configuration
        override_config: Configuration to override base with
        
    Returns:
        Merged configuration
    """
    merged = base_config.copy()
    
    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            # Recursively merge nested dictionaries
            merged[key] = merge_configs(merged[key], value)
        else:
            # Override value
            merged[key] = value
    
    return merged


def get_default_config() -> Dict[str, Any]:
    """
    Get default configuration for the lip reader and sentiment analyzer
    
    Returns:
        Default configuration dictionary
    """
    return {
        "video": {
            "target_fps": 25,
            "lip_size": [128, 64],  # [width, height]
            "sequence_length": 16,
            "lip_padding": 10,
            "apply_histogram_eq": True,
            "sequence_step": 8
        },
        "lip_reader": {
            "model_type": "large_cnn_lstm",  # "cnn_lstm", "transformer", or "large_cnn_lstm"
            "sequence_length": 16,
            "vocab_size": 1000,
            "max_text_length": 50,
            "input_channels": 1,
            "cnn_features": 512,
            "lstm_hidden": 256,
            "lstm_layers": 2,
            "learning_rate": 0.0001,  # Lower LR for large model
            "dropout": 0.3,
            "weight_decay": 1e-5,
            "gradient_clip": 1.0
        },
        "sentiment": {
            "model_name": "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "use_multiple_models": True,
            "max_text_length": 512
        },
        "training": {
            "batch_size": 8,  # Smaller batch size for large model
            "epochs": 100,
            "learning_rate": 0.0001,
            "weight_decay": 1e-5,
            "patience": 15,
            "min_delta": 0.001,
            "gradient_clip": 1.0,
            "mixed_precision": True,
            "accumulation_steps": 4  # Gradient accumulation for effective larger batch
        },
        "inference": {
            "batch_size": 8,
            "beam_size": 5,
            "temperature": 1.0
        },
        "data": {
            "train_split": 0.8,
            "val_split": 0.1,
            "test_split": 0.1,
            "augmentation": {
                "enable": True,
                "rotation_range": 5,
                "brightness_range": 0.2,
                "noise_factor": 0.1
            }
        },
        "logging": {
            "level": "INFO",
            "log_file": "logs/lip_reader_sentiment.log",
            "log_to_console": True
        },
        "paths": {
            "data_dir": "data",
            "models_dir": "models",
            "checkpoints_dir": "checkpoints",
            "outputs_dir": "outputs",
            "logs_dir": "logs"
        }
    }


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate configuration parameters
    
    Args:
        config: Configuration dictionary
        
    Returns:
        True if valid, False otherwise
    """
    try:
        # Check required sections
        required_sections = ["video", "lip_reader", "sentiment"]
        for section in required_sections:
            if section not in config:
                logger.error(f"Missing required config section: {section}")
                return False
        
        # Validate video config
        video_config = config["video"]
        if video_config.get("target_fps", 0) <= 0:
            logger.error("Invalid target_fps in video config")
            return False
        
        if len(video_config.get("lip_size", [])) != 2:
            logger.error("Invalid lip_size in video config")
            return False
        
        # Validate lip reader config
        lr_config = config["lip_reader"]
        if lr_config.get("vocab_size", 0) <= 0:
            logger.error("Invalid vocab_size in lip_reader config")
            return False
        
        if lr_config.get("sequence_length", 0) <= 0:
            logger.error("Invalid sequence_length in lip_reader config")
            return False
        
        # Validate model type
        valid_model_types = ["cnn_lstm", "transformer", "large_cnn_lstm"]
        if lr_config.get("model_type") not in valid_model_types:
            logger.error(f"Invalid model_type. Must be one of: {valid_model_types}")
            return False
        
        # Validate sentiment config
        sentiment_config = config["sentiment"]
        if not sentiment_config.get("model_name"):
            logger.error("Missing model_name in sentiment config")
            return False
        
        logger.info("Configuration validation passed")
        return True
        
    except Exception as e:
        logger.error(f"Error validating configuration: {str(e)}")
        return False


def update_config(
    config: Dict[str, Any], 
    section: str, 
    key: str, 
    value: Any
) -> Dict[str, Any]:
    """
    Update a specific configuration parameter
    
    Args:
        config: Configuration dictionary
        section: Configuration section
        key: Parameter key
        value: New value
        
    Returns:
        Updated configuration
    """
    updated_config = config.copy()
    
    if section not in updated_config:
        updated_config[section] = {}
    
    updated_config[section][key] = value
    
    logger.info(f"Updated config: {section}.{key} = {value}")
    return updated_config


def get_config_value(
    config: Dict[str, Any], 
    section: str, 
    key: str, 
    default: Any = None
) -> Any:
    """
    Get a configuration value with fallback to default
    
    Args:
        config: Configuration dictionary
        section: Configuration section
        key: Parameter key
        default: Default value if not found
        
    Returns:
        Configuration value or default
    """
    return config.get(section, {}).get(key, default)


def create_config_template(output_path: Union[str, Path]) -> bool:
    """
    Create a configuration template file
    
    Args:
        output_path: Path to save the template
        
    Returns:
        True if successful, False otherwise
    """
    try:
        template_config = get_default_config()
        
        # Add comments to the template
        template_config["_comments"] = {
            "video": "Video processing configuration",
            "lip_reader": "Lip reading model configuration", 
            "sentiment": "Sentiment analysis configuration",
            "training": "Training parameters",
            "inference": "Inference parameters",
            "data": "Data processing configuration",
            "logging": "Logging configuration",
            "paths": "File and directory paths"
        }
        
        return save_config(template_config, output_path)
        
    except Exception as e:
        logger.error(f"Error creating config template: {str(e)}")
        return False


def load_config_with_defaults(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Load configuration with fallback to defaults
    
    Args:
        config_path: Path to configuration file (optional)
        
    Returns:
        Configuration dictionary
    """
    # Start with default configuration
    config = get_default_config()
    
    # Override with file configuration if provided
    if config_path:
        file_config = load_config(config_path)
        config = merge_configs(config, file_config)
    
    # Validate final configuration
    if not validate_config(config):
        logger.warning("Configuration validation failed, using defaults")
        config = get_default_config()
    
    return config
