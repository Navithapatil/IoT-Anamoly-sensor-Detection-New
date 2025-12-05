import pandas as pd
from src.utils import check_file_exists

def load_data(path):
    try:
        check_file_exists(path)
        df = pd.read_csv(path)
        df['timestamp'] = pd.date_range(start='2020-01-01', periods=len(df), freq='T')
        df.set_index('timestamp', inplace=True)
        logging.info("Data loaded successfully")
        return df
    except Exception as e:
        logging.error(f"Data load failed: {e}")
        raise