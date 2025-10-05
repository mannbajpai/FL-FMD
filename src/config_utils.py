import json
import os

# Path to the model configuration file
CONFIG_PATH = os.path.join(os.path.dirname(__file__), '../config/model_config.json')

def load_model_config():
    """
    Load the model configuration from the JSON file.

    Returns:
        dict: A dictionary containing the model configuration.
    """
    with open(CONFIG_PATH, 'r') as config_file:
        return json.load(config_file)
