
import os
import sys
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = [
    ("Dataset Generation", "data_generator.py"),
    ("HMM Model Training", "train_model.py"),
    ("Anomaly Detection", "anomaly_detector.py"),
    ("Anomaly Visualization", "visualization.py")
]


def run_project():

    print("=" * 60)
    print(" HMM INDUSTRIAL MACHINE ANOMALY DETECTION SYSTEM")
    print("=" * 60)

    for step, script in SCRIPTS:

        script_path = os.path.join(
            BASE_DIR, "src", script
        )

        print(f"\n\n>>> Running: {step}")
        print("-" * 60)

        result = subprocess.run(
            [sys.executable, script_path],
            cwd=BASE_DIR
        )

        if result.returncode != 0:
            print(f"\nERROR: {step} failed.")
            sys.exit(result.returncode)

        print(f"\nSUCCESS: {step} completed.")

    print("\n" + "=" * 60)
    print(" PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print("\nGenerated project outputs:")
    print("1. data/normal_sensor_data.csv")
    print("2. data/test_sensor_data.csv")
    print("3. models/hmm_model.pkl")
    print("4. models/model_selection.json")
    print("5. results/window_scores.csv")
    print("6. results/test_predictions.csv")
    print("7. results/evaluation_metrics.json")
    print("8. results/anomaly_detection.png")


if __name__ == "__main__":
    run_project()
