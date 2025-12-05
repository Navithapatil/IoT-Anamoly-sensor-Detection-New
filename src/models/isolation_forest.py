from sklearn.ensemble import IsolationForest

def detect_anomalies_iso(X, contamination=0.1, n_estimators=100):
    try:
        model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=42
        )
        model.fit(X)
        anomalies = model.predict(X)
        scores = model.decision_function(X)
        logging.info("Isolation Forest completed")
        return anomalies, scores
    except Exception as e:
        logging.error(f"Isolation Forest failed: {e}")
        raise