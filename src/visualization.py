
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "results", "test_predictions.csv"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")

OUTPUT_PATH = os.path.join(
    RESULTS_DIR, "anomaly_detection.png"
)


def get_anomaly_regions(labels):
    """Convert consecutive anomaly labels into start/end regions."""

    labels = np.asarray(labels).astype(bool)

    changes = np.diff(
        np.concatenate(([False], labels, [False])).astype(int)
    )

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    return list(zip(starts, ends))


def plot_anomalies():

    print("=" * 55)
    print("GENERATING ANOMALY VISUALIZATION")
    print("=" * 55)

    # Load test predictions
    data = pd.read_csv(DATA_PATH)

    sensors = [
        ("temperature", "Temperature (°C)"),
        ("vibration", "Vibration"),
        ("pressure", "Pressure")
    ]

    timestamps = data["timestamp"].values

    actual = data["anomaly"].values
    predicted = data["predicted_anomaly"].values

    # Find continuous anomaly regions
    actual_regions = get_anomaly_regions(actual)
    predicted_regions = get_anomaly_regions(predicted)

    # Create three vertically arranged plots
    fig, axes = plt.subplots(
        3, 1,
        figsize=(16, 12),
        sharex=True
    )

    fig.suptitle(
        "Industrial Machine HMM Anomaly Detection",
        fontsize=18,
        fontweight="bold"
    )

    for index, (sensor, ylabel) in enumerate(sensors):

        ax = axes[index]

        # Plot original sensor readings
        ax.plot(
            timestamps,
            data[sensor],
            label="Sensor Reading",
            linewidth=1,
            color="steelblue"
        )

        # Highlight actual anomaly regions
        for region_index, (start, end) in enumerate(actual_regions):

            ax.axvspan(
                timestamps[start],
                timestamps[end - 1],
                color="green",
                alpha=0.18,
                label="Actual Anomaly" if region_index == 0 else None
            )

        # Highlight detected anomaly regions
        for region_index, (start, end) in enumerate(predicted_regions):

            ax.axvspan(
                timestamps[start],
                timestamps[end - 1],
                color="red",
                alpha=0.18,
                label="Detected Anomaly" if region_index == 0 else None
            )

        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time / Observation Index", fontsize=12)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Save visualization
    plt.savefig(
        OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nVisualization generated successfully!")
    print(f"Actual anomaly regions: {len(actual_regions)}")
    print(f"Detected anomaly regions: {len(predicted_regions)}")
    print(f"Saved image: {OUTPUT_PATH}")

    plt.show()


if __name__ == "__main__":
    plot_anomalies()
