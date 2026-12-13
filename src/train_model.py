
import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "normal_sensor_data.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# Configuration
FEATURES = ["temperature", "vibration", "pressure"]
WINDOW_SIZE = 50
STEP_SIZE = 10
ANOMALY_PERCENTILE = 5

RANDOM_STATE = 42


def calculate_window_scores(model, data, window_size, step_size):
    """Calculate average log-likelihood for sliding windows."""

    scores = []

    for start in range(0, len(data) - window_size + 1, step_size):
        window = data[start:start + window_size]

        score = model.score(window) / window_size
        scores.append(score)

    return np.array(scores)


def train_hmm():

    print("=" * 55)
    print("HIDDEN MARKOV MODEL TRAINING")
    print("=" * 55)

    # Load normal sensor data
    data = pd.read_csv(DATA_PATH)

    X = data[FEATURES].values

    print(f"\nLoaded normal observations: {len(X)}")

    # Split chronologically into training and validation
    split_index = int(len(X) * 0.80)

    X_train = X[:split_index]
    X_validation = X[split_index:]

    print(f"Training observations: {len(X_train)}")
    print(f"Validation observations: {len(X_validation)}")

    # Normalize sensor features
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_validation_scaled = scaler.transform(X_validation)

    # Compare different numbers of hidden states
    hidden_states = [2, 3, 4, 5]

    best_model = None
    best_states = None
    best_score = -np.inf

    model_results = []

    print("\nComparing HMM configurations...")

    for states in hidden_states:

        print(f"\nTraining HMM with {states} hidden states...")

        model = GaussianHMM(
            n_components=states,
            covariance_type="diag",
            n_iter=300,
            tol=0.001,
            random_state=RANDOM_STATE
        )

        try:
            model.fit(X_train_scaled)

            # Average validation log-likelihood per observation
            validation_score = (
                model.score(X_validation_scaled)
                / len(X_validation_scaled)
            )

            model_results.append({
                "hidden_states": states,
                "validation_log_likelihood": float(validation_score)
            })

            print(
                f"Validation log-likelihood: "
                f"{validation_score:.4f}"
            )

            if np.isfinite(validation_score) and validation_score > best_score:
                best_score = validation_score
                best_model = model
                best_states = states

        except (ValueError, FloatingPointError) as error:
            print(f"Configuration failed: {error}")

    if best_model is None:
        raise RuntimeError("No HMM configuration trained successfully.")

    print("\n" + "=" * 55)
    print(f"SELECTED HMM: {best_states} HIDDEN STATES")
    print(f"Best validation score: {best_score:.4f}")
    print("=" * 55)

    # Calibrate threshold using normal validation windows
    calibration_scores = calculate_window_scores(
        best_model,
        X_validation_scaled,
        WINDOW_SIZE,
        STEP_SIZE
    )

    if len(calibration_scores) == 0:
        raise RuntimeError("Not enough validation data for calibration.")

    threshold = float(
        np.percentile(calibration_scores, ANOMALY_PERCENTILE)
    )

    print(f"\nWindow size: {WINDOW_SIZE}")
    print(f"Calibration windows: {len(calibration_scores)}")
    print(f"Anomaly threshold: {threshold:.4f}")

    # Save model and preprocessing information
    model_artifact = {
        "model": best_model,
        "scaler": scaler,
        "features": FEATURES,
        "window_size": WINDOW_SIZE,
        "step_size": STEP_SIZE,
        "threshold": threshold,
        "hidden_states": best_states,
        "validation_score": float(best_score),
        "anomaly_percentile": ANOMALY_PERCENTILE
    }

    model_path = os.path.join(MODEL_DIR, "hmm_model.pkl")

    joblib.dump(model_artifact, model_path)

    # Save model selection results
    results_path = os.path.join(
        MODEL_DIR, "model_selection.json"
    )

    with open(results_path, "w") as file:
        json.dump(model_results, file, indent=4)

    print("\nModel training completed successfully!")
    print(f"Saved model: {model_path}")
    print(f"Saved model comparison: {results_path}")


if __name__ == "__main__":
    train_hmm()
