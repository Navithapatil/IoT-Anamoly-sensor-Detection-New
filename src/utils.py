import logging
import os

def setup_logging():
    logging.basicConfig(
        filename='../logs/app.log',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

def check_file_exists(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {zzzpath}")