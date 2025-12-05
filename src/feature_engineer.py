import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def create_features(df):
    try:
        sensors = ['air_temperature [K]', 'process_temperature [K]',
                  'rotational_speed [rpm]', 'torque [Nm]', 'tool_wear [min]']
        df = df[sensors].copy()

        df['temp_diff'] = df['process_temperature [K]'] - df['air_temperature [K]']
        df['power'] = df['torque [Nm]'] * (df['rotational_speed [rpm]'] * 2 * np.pi / 60)

        for col in ['temp_diff', 'power']:
            df[f'{col}_mean_10'] = df[col].rolling(window=10).mean()
            df[f'{col}_std_10'] = df[col].rolling(window=10).std()

        df['torque_lag1'] = df['torque [Nm]'].shift(1)
        df.dropna(inplace=True)

        feature_cols = [col for col in df.columns if col != 'machine_failure']
        scaler = StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])

        logging.info("Features created and scaled")
        return df, feature_cols
    except Exception as e:
        logging.error(f"Feature engineering failed: {e}")
        raise