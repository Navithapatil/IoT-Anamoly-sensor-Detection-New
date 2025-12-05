# Import necessary libraries
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np

# Function to build and train autoencoder using Sequential API
def build_and_train_autoencoder(X, encoding_dim=8, epochs=100, batch_size=32, validation_split=0.2, patience=10):
    """
    Build, train a simple autoencoder, and detect anomalies.

    Parameters:
    X : np.array - Input data
    encoding_dim : int - Number of neurons in hidden layer
    epochs : int - Number of training epochs
    batch_size : int - Training batch size
    validation_split : float - Fraction of data used for validation
    patience : int - Early stopping patience

    Returns:
    anomalies : np.array - 0 = normal, 1 = anomaly
    mse : np.array - Reconstruction error for each sample
    """
    input_dim = X.shape[1]

    # Step 1: Build autoencoder model
    autoencoder = Sequential([
        Dense(encoding_dim, activation='relu', input_shape=(input_dim,)),  # Encoder
        Dense(input_dim, activation='sigmoid')  # Decoder
    ])

    # Step 2: Compile model
    autoencoder.compile(optimizer='adam', loss='mse')

    # Step 3: Define early stopping
    early_stop = EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True)

    # Step 4: Train the autoencoder
    autoencoder.fit(
        X, X,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=[early_stop],
        verbose=1
    )

    # Step 5: Get reconstructed data
    reconstructions = autoencoder.predict(X)

    # Step 6: Compute reconstruction error (MSE)
    mse = np.mean(np.power(X - reconstructions, 2), axis=1)

    # Step 7: Detect anomalies (above 90th percentile)
    threshold = np.percentile(mse, 90)
    anomalies = (mse > threshold).astype(int)

    return anomalies, mse


# Example usage
if __name__ == "__main__":
    # Create dummy data
    X = np.random.rand(100, 10)  # 100 samples, 10 features each

    anomalies, mse = build_and_train_autoencoder(X)

    print("Reconstruction errors:", mse)
    print("Anomalies detected (1 = anomaly):", anomalies)
