
import os
import numpy as np
import pandas as pd

# Reproducibility
np.random.seed(42)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(DATA_DIR, exist_ok=True)


def generate_normal_data(n_samples=5000):
    """Generate normal industrial machine sensor readings."""

    time = np.arange(n_samples)

    # Normal machine behavior
    temperature = (
        70
        + 2 * np.sin(time / 100)
        + np.random.normal(0, 0.8, n_samples)
    )

    vibration = (
        5
        + 0.5 * np.sin(time / 50)
        + np.random.normal(0, 0.2, n_samples)
    )

    pressure = (
        100
        + 3 * np.sin(time / 80)
        + np.random.normal(0, 1.0, n_samples)
    )

    data = pd.DataFrame({
        "timestamp": time,
        "temperature": temperature,
        "vibration": vibration,
        "pressure": pressure
    })

    return data


def generate_test_data(n_samples=2000):
    """Generate test data with injected anomalies."""

    data = generate_normal_data(n_samples)

    data["anomaly"] = 0

    # Inject different anomalous operating patterns
    anomaly_ranges = [
        (300, 350),
        (700, 760),
        (1100, 1150),
        (1500, 1580),
        (1800, 1850)
    ]

    for start, end in anomaly_ranges:
        data.loc[start:end - 1, "anomaly"] = 1

    # Temperature spike
    data.loc[300:349, "temperature"] += np.random.uniform(
        15, 25, 50
    )

    # Abnormal vibration
    data.loc[700:759, "vibration"] += np.random.uniform(
        3, 6, 60
    )

    # Pressure drop
    data.loc[1100:1149, "pressure"] -= np.random.uniform(
        20, 30, 50
    )

    # Multiple sensor abnormalities
    data.loc[1500:1579, "temperature"] += 20
    data.loc[1500:1579, "vibration"] += 4
    data.loc[1500:1579, "pressure"] += 15

    # Sudden temperature increase
    data.loc[1800:1849, "temperature"] += 30

    return data


if __name__ == "__main__":

    print("Generating machine sensor datasets...")

    normal_data = generate_normal_data(5000)
    test_data = generate_test_data(2000)

    normal_path = os.path.join(
        DATA_DIR, "normal_sensor_data.csv"
    )

    test_path = os.path.join(
        DATA_DIR, "test_sensor_data.csv"
    )

    normal_data.to_csv(normal_path, index=False)
    test_data.to_csv(test_path, index=False)

    print("\nDataset generation completed!")

    print(f"\nNormal dataset shape: {normal_data.shape}")
    print(f"Test dataset shape: {test_data.shape}")

    print("\nAnomaly distribution:")
    print(test_data["anomaly"].value_counts())

    print("\nFiles saved successfully:")
    print(normal_path)
    print(test_path)
