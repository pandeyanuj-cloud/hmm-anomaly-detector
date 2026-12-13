
import os
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "test_sensor_data.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "hmm_model.pkl"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)


def detect_anomalies():

    print("=" * 55)
    print("REAL-TIME HMM ANOMALY DETECTION")
    print("=" * 55)

    # Load trained model and preprocessing configuration
    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    scaler = artifact["scaler"]
    features = artifact["features"]

    window_size = artifact["window_size"]
    step_size = artifact["step_size"]
    threshold = artifact["threshold"]

    # Load test data
    data = pd.read_csv(DATA_PATH)

    X = data[features].values
    actual_labels = data["anomaly"].values

    # Apply the same scaler used during training
    X_scaled = scaler.transform(X)

    print(f"\nTest observations: {len(X)}")
    print(f"Window size: {window_size}")
    print(f"Step size: {step_size}")
    print(f"Anomaly threshold: {threshold:.4f}")

    # Initialize point-level scores
    point_scores = np.full(len(X), np.inf)

    window_results = []

    print("\nProcessing sensor stream...")

    # Sliding-window processing
    for window_number, start in enumerate(
        range(0, len(X_scaled) - window_size + 1, step_size),
        start=1
    ):

        end = start + window_size

        window = X_scaled[start:end]

        # Average log-likelihood per observation
        score = model.score(window) / window_size

        # Compare against normal-data threshold
        is_anomaly = score < threshold

        # Store minimum score for each covered observation
        point_scores[start:end] = np.minimum(
            point_scores[start:end],
            score
        )

        window_results.append({
            "window_number": window_number,
            "start_index": start,
            "end_index": end - 1,
            "log_likelihood": score,
            "is_anomaly": int(is_anomaly)
        })

    # Convert window-level results to point-level predictions
    predicted_labels = (
        point_scores < threshold
    ).astype(int)

    # Save window-level results
    window_df = pd.DataFrame(window_results)

    window_path = os.path.join(
        RESULTS_DIR, "window_scores.csv"
    )

    window_df.to_csv(window_path, index=False)

    # Save point-level predictions
    prediction_df = data.copy()

    prediction_df["log_likelihood"] = point_scores
    prediction_df["predicted_anomaly"] = predicted_labels

    prediction_path = os.path.join(
        RESULTS_DIR, "test_predictions.csv"
    )

    prediction_df.to_csv(prediction_path, index=False)

    # Evaluation metrics
    accuracy = accuracy_score(
        actual_labels, predicted_labels
    )

    precision = precision_score(
        actual_labels, predicted_labels, zero_division=0
    )

    recall = recall_score(
        actual_labels, predicted_labels, zero_division=0
    )

    f1 = f1_score(
        actual_labels, predicted_labels, zero_division=0
    )

    matrix = confusion_matrix(
        actual_labels, predicted_labels
    )

    report = classification_report(
        actual_labels,
        predicted_labels,
        target_names=["Normal", "Anomaly"],
        zero_division=0
    )

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": matrix.tolist(),
        "total_windows": len(window_df),
        "anomalous_windows": int(window_df["is_anomaly"].sum()),
        "actual_anomalies": int(actual_labels.sum()),
        "detected_anomalies": int(predicted_labels.sum()),
        "threshold": float(threshold),
        "window_size": window_size,
        "step_size": step_size
    }

    # Save metrics
    metrics_path = os.path.join(
        RESULTS_DIR, "evaluation_metrics.json"
    )

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    # Display results
    print("\n" + "=" * 55)
    print("ANOMALY DETECTION RESULTS")
    print("=" * 55)

    print(f"\nTotal windows processed: {len(window_df)}")
    print(
        f"Anomalous windows detected: "
        f"{metrics['anomalous_windows']}"
    )

    print(
        f"Actual anomalous observations: "
        f"{metrics['actual_anomalies']}"
    )

    print(
        f"Predicted anomalous observations: "
        f"{metrics['detected_anomalies']}"
    )

    print("\nEvaluation Metrics:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(matrix)

    print("\nSaved results:")
    print(window_path)
    print(prediction_path)
    print(metrics_path)

    print("\nAnomaly detection completed successfully!")


if __name__ == "__main__":
    detect_anomalies()
