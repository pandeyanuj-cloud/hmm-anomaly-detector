\# Industrial Machine Anomaly Detection Using Hidden Markov Models (HMM)



An intelligent machine anomaly detection system using \*\*Gaussian Hidden Markov Models (HMMs)\*\* to identify abnormal operating patterns in industrial sensor data.



\## Project Overview



This project implements a machine learning-based anomaly detection system for predictive maintenance in industrial environments.



It trains a Gaussian Hidden Markov Model on normal machine sensor readings and identifies unusual patterns in a simulated test stream using log-likelihood scoring and a sliding-window approach.



The system monitors three sensor measurements:



\- Temperature

\- Vibration

\- Pressure



\## Objectives



\- Train a Gaussian HMM using the `hmmlearn` library.

\- Model normal machine operating behavior.

\- Detect unusual sensor patterns using log-likelihood scores.

\- Implement sliding-window anomaly detection.

\- Evaluate detection performance using classification metrics.

\- Visualize actual and detected anomaly regions.



\## Project Architecture



```text

hmm-anomaly-detector/

│

├── data/

│   ├── normal\_sensor\_data.csv

│   └── test\_sensor\_data.csv

│

├── models/

│   ├── hmm\_model.pkl

│   └── model\_selection.json

│

├── src/

│   ├── data\_generator.py

│   ├── train\_model.py

│   ├── anomaly\_detector.py

│   └── visualization.py

│

├── results/

│   ├── anomaly\_detection.png

│   ├── evaluation\_metrics.json

│   ├── test\_predictions.csv

│   └── window\_scores.csv

│

├── main.py

├── requirements.txt

├── .gitignore

└── README.md

```



\## Technologies Used



\- Python 3.12

\- NumPy

\- Pandas

\- Matplotlib

\- Scikit-learn

\- hmmlearn

\- Seaborn

\- Joblib



\## Dataset Description



Since no external dataset was provided, a simulated industrial machine sensor dataset was generated.



| Dataset | Observations | Description |

|---|---:|---|

| Normal training data | 5,000 | Normal machine operation |

| Test data | 2,000 | Normal and anomalous operation |



The test dataset contains 290 injected anomalous observations.



Anomalies include:



\- Sudden temperature increases.

\- Abnormal vibration levels.

\- Unexpected pressure drops.

\- Multiple simultaneous sensor abnormalities.



The anomaly column contains ground-truth labels:



\- `0` = Normal

\- `1` = Anomaly



\## Methodology



\### 1. Dataset Generation



Simulated normal sensor readings are generated using sinusoidal patterns and Gaussian noise.



Anomalies are injected into the test dataset to evaluate detection performance.



\### 2. Data Preprocessing



Sensor features are standardized using Scikit-learn's StandardScaler.



The scaler is fitted on training data and reused during validation and testing.



\### 3. Gaussian HMM Training



A Gaussian Hidden Markov Model is trained using `hmmlearn`.



Four configurations are evaluated:



\- 2 hidden states

\- 3 hidden states

\- 4 hidden states

\- 5 hidden states



The data is divided chronologically into:



\- 80% training data

\- 20% normal validation data



The configuration with the highest validation log-likelihood is selected.



\*\*Selected model: 5 hidden states\*\*



\### 4. Anomaly Threshold



The system calculates average log-likelihood scores for normal validation windows.



The 5th percentile of the calibration-window likelihood distribution is selected as the anomaly threshold.



Windows with likelihood scores below this threshold are classified as anomalous.



\### 5. Sliding Window Detection



The trained HMM processes the test sequence using:



\- Window size: 50 observations

\- Step size: 10 observations



Each window receives a log-likelihood score.



Detected anomalous windows are mapped back to individual sensor observations.



\### 6. Performance Evaluation



The system evaluates predictions using:



\- Accuracy

\- Precision

\- Recall

\- F1-score

\- Confusion matrix



\## Model Selection Results



| Hidden States | Validation Log-Likelihood |

|---:|---:|

| 2 | -3.7276 |

| 3 | -3.7998 |

| 4 | -3.5339 |

| 5 | -3.4592 |



The five-state model was selected because it achieved the highest validation log-likelihood among the evaluated configurations.



\## Evaluation Results



The model achieved the following results on the simulated test dataset:



| Metric | Result |

|---|---:|

| Accuracy | 77.50% |

| Precision | 39.19% |

| Recall | 100.00% |

| F1-score | 0.5631 |



\### Confusion Matrix



| | Predicted Normal | Predicted Anomaly |

|---|---:|---:|

| Actual Normal | 1260 | 450 |

| Actual Anomaly | 0 | 290 |



The detector identified all 290 injected anomalous observations.



The relatively low precision is associated with false-positive detections. Overlapping sliding windows can extend detected anomaly regions beyond the original anomalous observations.



\## Visualization



The system generates a visualization containing three sensor time-series plots:



\- Temperature

\- Vibration

\- Pressure



The visualization highlights:



\- Actual anomaly regions in green.

\- Detected anomaly regions in red.

\- Original sensor readings in blue.



The generated visualization is available at:



`results/anomaly\_detection.png`



\## Installation and Setup



\### Prerequisites



\- Python 3.12 or compatible Python version.

\- pip package manager.

\- Git.



\### 1. Clone the repository



```bash

git clone https://github.com/YOUR\_USERNAME/YOUR\_REPOSITORY.git

cd hmm-anomaly-detector

```



Replace the repository URL with your actual GitHub repository URL.



\### 2. Create a virtual environment



Windows PowerShell:



```powershell

python -m venv venv

```



\### 3. Activate the environment



```powershell

.\\venv\\Scripts\\Activate.ps1

```



\### 4. Install dependencies



```powershell

pip install -r requirements.txt

```



\## Running the Project



Execute the complete pipeline with one command:



```powershell

python main.py

```



The program automatically:



1\. Generates the sensor datasets.

2\. Trains and selects the Gaussian HMM.

3\. Calculates the anomaly threshold.

4\. Detects anomalous windows.

5\. Evaluates model performance.

6\. Generates and saves the anomaly visualization.



\## Generated Outputs



| File | Description |

|---|---|

| `models/hmm\_model.pkl` | Trained HMM and preprocessing configuration |

| `models/model\_selection.json` | Hidden-state comparison results |

| `results/window\_scores.csv` | Sliding-window likelihood scores |

| `results/test\_predictions.csv` | Sensor readings and anomaly predictions |

| `results/evaluation\_metrics.json` | Model evaluation metrics |

| `results/anomaly\_detection.png` | Anomaly visualization |



\## Real-World Applications



This project demonstrates an approach that can be applied to:



\- Industrial predictive maintenance.

\- Machine condition monitoring.

\- Equipment fault detection.

\- Manufacturing process monitoring.

\- Sensor-based anomaly detection.



Early identification of unusual machine behavior can help maintenance teams investigate potential equipment problems before they lead to costly downtime.



\## Limitations and Future Improvements



Current limitations include:



\- The dataset is simulated rather than collected from industrial equipment.

\- Sliding-window overlap can produce false-positive detections.

\- The threshold depends on the normal validation data distribution.

\- The current implementation simulates continuous stream processing using sequential sliding windows rather than deploying a live industrial sensor connection.



Potential improvements:



\- Evaluate different window sizes and anomaly thresholds.

\- Implement window-voting strategies to reduce false positives.

\- Test on real industrial sensor datasets.

\- Develop a live sensor-stream monitoring interface.

\- Deploy the detector as an API or monitoring service.



\## Conclusion



This project demonstrates how Gaussian Hidden Markov Models can learn normal sequential machine behavior and identify unusual sensor patterns using probabilistic likelihood scoring.



It combines time-series modeling, anomaly detection, model evaluation and visualization in a reproducible Python pipeline.



\---



\*\*Project Topic:\*\* Build an An


