"""
Utility functions for configuration loading and management
"""

import yaml
from pathlib import Path
import json

def load_config(config_path=None):
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file (default: config/config.yaml)
    
    Returns:
        config: Configuration dictionary
    """
    if config_path is None:
        # Find config file relative to this file
        current_file = Path(__file__).resolve()
        config_path = current_file.parent.parent.parent / 'config' / 'config.yaml'
    
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config

def save_config(config, output_path):
    """
    Save configuration to YAML file
    
    Args:
        config: Configuration dictionary
        output_path: Path to save config
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

def update_config(config, updates):
    """
    Update configuration with new values
    
    Args:
        config: Original configuration dictionary
        updates: Dictionary of updates (nested keys supported)
    
    Returns:
        Updated configuration
    """
    def recursive_update(d, u):
        for k, v in u.items():
            if isinstance(v, dict) and k in d:
                d[k] = recursive_update(d.get(k, {}), v)
            else:
                d[k] = v
        return d
    
    return recursive_update(config.copy(), updates)

def get_class_info(config):
    """
    Get class information from config
    
    Returns:
        class_names: List of class display names
        class_codes: List of class codes
        num_classes: Number of classes
    """
    classes = config['dataset']['classes']
    class_names_dict = config['dataset']['class_names']
    
    class_codes = classes
    class_names = [class_names_dict[code] for code in classes]
    num_classes = len(classes)
    
    return class_names, class_codes, num_classes

if __name__ == "__main__":
    # Test config loading
    config = load_config()
    print("Configuration loaded successfully!")
    print(f"Model architecture: {config['model']['architecture']}")
    print(f"Number of classes: {config['model']['num_classes']}")
    
    class_names, class_codes, num_classes = get_class_info(config)
    print(f"\nClasses ({num_classes}):")
    for code, name in zip(class_codes, class_names):
        print(f"  {code}: {name}")
