import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, RepeatVector, TimeDistributed

# -----------------------------
# 1. Load Data
# -----------------------------
# For demo, we create synthetic data
n_points = 1000
time = pd.date_range("2025-01-01", periods=n_points, freq="T")
temp_diff = np.sin(np.linspace(0, 20, n_points)) + np.random.normal(0, 0.2, n_points)

# Inject anomalies
anomaly_idx = np.random.choice(n_points, size=20, replace=False)
temp_diff[anomaly_idx] += np.random.normal(5, 1, 20)

df = pd.DataFrame({
    "timestamp": time,
    "temp_diff": temp_diff
})

print("Data loaded. Sample:")
print(df.head())

# -----------------------------
# 2. Feature Engineering
# -----------------------------
df['roll_mean'] = df['temp_diff'].rolling(5).mean().fillna(method='bfill')
df['roll_std'] = df['temp_diff'].rolling(5).std().fillna(0)
df['lag_1'] = df['temp_diff'].shift(1).fillna(method='bfill')

feature_cols = ['temp_diff', 'roll_mean', 'roll_std', 'lag_1']
X = df[feature_cols].values

print("\nFeature engineering completed. Features:")
print(df[feature_cols].head())

# -----------------------------
# 3. Isolation Forest
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

iso_model = IsolationForest(contamination=0.02, n_estimators=100, random_state=42)
iso_pred = iso_model.fit_predict(X_scaled)
iso_scores = iso_model.decision_function(X_scaled)

df['anomaly_iso'] = iso_pred  # -1: anomaly, 1: normal
df['anomaly_score_iso'] = -iso_scores  # higher = more anomalous

print("\nIsolation Forest completed.")
print(df[['temp_diff', 'anomaly_iso']].head())

# -----------------------------
# 4. LSTM Autoencoder
# -----------------------------
# Prepare sequences
def create_sequences(data, seq_len=20):
    seqs = []
    for i in range(len(data) - seq_len):
        seqs.append(data[i:i+seq_len])
    return np.array(seqs)

seq_len = 20
X_seq = create_sequences(X_scaled, seq_len)

# Build LSTM Autoencoder
inputs = Input(shape=(seq_len, X_seq.shape[2]))
encoded = LSTM(16, activation='relu')(inputs)
decoded = RepeatVector(seq_len)(encoded)
decoded = LSTM(16, activation='relu', return_sequences=True)(decoded)
outputs = TimeDistributed(Dense(X_seq.shape[2]))(decoded)

autoencoder = Model(inputs, outputs)
autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.fit(X_seq, X_seq, epochs=10, batch_size=32, validation_split=0.1, verbose=0)

# Reconstruction and MSE
X_pred = autoencoder.predict(X_seq)
mse = np.mean((X_seq - X_pred)**2, axis=(1,2))

threshold = np.percentile(mse, 99)
anomaly_ae = np.zeros(len(df))
anomaly_ae[seq_len:] = (mse > threshold).astype(int)

df['anomaly_ae'] = anomaly_ae
df['reconstruction_error'] = 0
df.loc[seq_len:, 'reconstruction_error'] = mse

print("\nLSTM Autoencoder completed. Threshold:", threshold)

# -----------------------------
# 5. Save results
# -----------------------------
df.to_csv("outputs/results.csv", index=False)
print("\nResults saved to outputs/results.csv")

# -----------------------------
# 6. Plot anomalies
# -----------------------------
plt.figure(figsize=(12,5))
plt.plot(df.index[:500], df['temp_diff'][:500], label='Temp Diff')

# Isolation Forest anomalies
iso_points = df[df['anomaly_iso'] == -1]
plt.scatter(iso_points.index[:50], iso_points['temp_diff'][:50],
            color='orange', label='Isolation Forest', s=20)

# Autoencoder anomalies
ae_points = df[df['anomaly_ae'] == 1]
plt.scatter(ae_points.index[:50], ae_points['temp_diff'][:50],
            color='red', label='Autoencoder', s=20)

plt.title("Anomaly Detection Results")
plt.legend()
plt.savefig("outputs/anomalies_plot.png")
plt.close()
print("Plot saved to outputs/anomalies_plot.png")

print("\n✅ Anomaly detection completed. Check outputs/ folder.")
