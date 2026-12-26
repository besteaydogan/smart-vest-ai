# Smart Vest AI

An embedded fall-detection prototype that processes accelerometer data, classifies potential fall events using a Random Forest model, and prepares the trained model for deployment on an ESP32-S3.

The project combines signal preprocessing, feature engineering, subject-independent model evaluation, finite-state post-processing, and embedded model export.

> Developed as a university capstone project in collaboration with the project team.

## Overview

Falls can create serious health risks, particularly for older adults and people who require assisted living support. Conventional monitoring systems may depend on cameras, manual observation, or continuously connected infrastructure.

This project explores a wearable approach that processes inertial sensor data and identifies fall-like movement patterns locally.

The current implementation is an engineering prototype. It is not a medical device and has not undergone clinical validation.

## Proposed Solution

The system uses accelerometer data to detect potential fall events through the following pipeline:

1. Sensor signals are filtered and divided into overlapping time windows.
2. Statistical and frequency-domain features are extracted.
3. A Random Forest model classifies each window.
4. A finite-state mechanism confirms consecutive fall predictions.
5. The trained model is converted into a C++ header for ESP32-S3 integration.
6. A confirmed fall can be used to trigger an alarm or protective mechanism.

## System Architecture

```text
SisFall Dataset
       │
       ▼
Signal Filtering
       │
       ▼
1-Second Windows
50% Overlap
       │
       ▼
Feature Extraction
       │
       ▼
Random Forest Training
       │
       ▼
LOSO Evaluation
       │
       ▼
Threshold and FSM Filtering
       │
       ▼
C++ Model Export
       │
       ▼
ESP32-S3 Inference Prototype
```

## Key Features

- SisFall dataset preprocessing
- Butterworth signal filtering
- Sliding-window segmentation
- Statistical and frequency-domain feature extraction
- Random Forest classification
- Leave-One-Subject-Out cross-validation
- Confidence-threshold analysis
- Finite-state fall confirmation
- Real-time stream simulation
- Model conversion for ESP32-S3
- Stress testing and report generation

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python, C++ |
| Data Processing | pandas, NumPy, SciPy |
| Machine Learning | scikit-learn |
| Visualization | Matplotlib |
| Model Persistence | joblib |
| Embedded Model Export | micromlgen |
| Target Hardware | ESP32-S3 |
| Dataset | SisFall |

## Dataset

The project uses the SisFall dataset, which contains inertial sensor recordings collected from multiple participants performing daily activities and simulated falls.

The dataset includes:

- Activities of daily living
- Different simulated fall scenarios
- Recordings from multiple participants
- High-frequency inertial sensor measurements

The evaluation pipeline uses subject-independent validation to reduce the risk of reporting results that depend on data from the same participant appearing in both the training and test sets.

The SisFall dataset is not stored directly in this repository and must be downloaded separately.

## Data Preprocessing

Raw sensor data is processed through a reusable preprocessing pipeline.

### Signal Filtering

A Butterworth filter is applied to reduce high-frequency noise in the sensor signals.

### Windowing

The filtered signals are divided into:

- 1-second windows
- 50% overlap between consecutive windows

This produces a sequence of partially overlapping samples suitable for near-real-time classification.

### Feature Extraction

The model uses time-domain and frequency-domain features, including:

- Mean
- Standard deviation
- Minimum and maximum values
- Signal-magnitude-related features
- Skewness
- Kurtosis
- Frequency-domain characteristics

The offline experimentation pipeline uses 28 extracted features. The embedded configuration may use a reduced feature set depending on memory and processing constraints.

## Machine Learning Model

A Random Forest classifier is used because it:

- Performs well on structured numerical features
- Captures non-linear relationships
- Requires limited preprocessing
- Provides feature-importance information
- Can be converted into C++ code for embedded inference

The training pipeline includes:

- Feature preparation
- Optional normalization
- Model training
- Model persistence
- Validation
- Threshold analysis
- Embedded model export

## Evaluation

The primary evaluation method is Leave-One-Subject-Out cross-validation.

In each iteration:

1. One participant is reserved for testing.
2. The remaining participants are used for training.
3. The process is repeated for every participant.
4. The results are aggregated.

This method measures how well the system generalizes to a person who was not included in the training data.

### Archived results and score provenance

The **91.25% F1** entry first appeared in a [README-only revision](https://github.com/besteaydogan/smart-vest-ai/commit/ff5f499eea2124bd22656323e1f2c7cb62478b9f). The tracked outputs leave that value without a traceable experiment. The [first README](https://github.com/besteaydogan/smart-vest-ai/blob/ab374e74f8417e5381d62992596bc07105328770/README.md#L227-L233) reported **98.15% mean accuracy**, which matches the archived LOSO CSV.

| Archived experiment | Unit and aggregation | Accuracy | Fall F1 |
| --- | --- | ---: | ---: |
| [LOSO CSV](reports/loso_cv_sonuclari.csv) | Unweighted mean over 23 recorded group rows | 98.15% | 77.28% |
| [Fast stress-test CSV](reports/stres_testi_sonuclari_hizli.csv) | Pooled confusion counts over 3,537 recordings | 91.91% | 92.13% |

Run `python loso_testi.py --archived` to recalculate both rows from the tracked CSVs. This command uses the Python standard library. The archived LOSO CSV contains group scores only, so its pooled F1 cannot be recovered from that file.

### Reproduce the participant-held-out experiment

Install the pinned evaluation dependencies with `python -m pip install -r requirements-loso.txt`. Use Python 3.13 to match the reference run. With the [SisFall recordings](https://doi.org/10.3390/s17010198) extracted locally, run this from the repository root.

```bash
python loso_testi.py --dataset-dir veri/sisfall/SisFall_dataset
```

The command extracts 28 features per 200-sample window with a 100-sample step and uses the repository’s peak-based fall labels. Each fold fits its own scaler and a 100-tree Random Forest with seed `42` using only the training participants. The evaluation keeps full participant IDs, including `SA01` and `SE01`. It excludes recordings whose subject folder and filename disagree and lists those paths in the run summary.

The command writes one confusion-count and metric row per participant to `reports/loso-reproduction/folds.csv`. The accompanying `summary.json` records the input fingerprint, preprocessing and model settings, package versions, pooled window metrics, and mean F1 across participants with at least one fall-labeled window. Participants without fall windows still contribute false positives and true negatives to the pooled metrics. File-level stress-test scores use a different prediction unit.

### Verified full-dataset run

The run evaluated **149,392 windows from 38 participants** using 4,500 recordings. Five recordings were excluded because their filenames and subject folders disagreed.

| Metric | Result |
| --- | ---: |
| Pooled window accuracy | 98.16% |
| Pooled fall precision | 70.35% |
| Pooled fall recall | 85.22% |
| **Pooled fall F1** | **77.07%** |
| Mean F1 across the 24 participants with fall windows | 79.85% |

Use the [reference summary](reports/loso-reference/summary.json) to compare the dataset fingerprint and pooled counts, and the [per-participant results](reports/loso-reference/folds.csv) to inspect each fold.

## Real-Time Decision Pipeline

A single model prediction is not treated as a confirmed fall. The decision pipeline contains three stages.

### 1. Activity Threshold

A lightweight threshold check can be used to avoid unnecessary model inference during low-activity periods.

This strategy is intended to reduce computational workload. Hardware-level energy savings have not yet been benchmarked.

### 2. Random Forest Classification

When the activation threshold is exceeded, features are extracted from the latest sensor-data window and evaluated by the Random Forest model.

### 3. FSM-Based Confirmation

A finite-state mechanism requires multiple consecutive fall predictions before confirming an event.

This reduces the effect of isolated false positives caused by sudden but non-fall movements.

The experimental configuration uses:

- A configurable confidence threshold
- Sequential prediction confirmation
- A configurable number of consecutive fall windows

These values are experimental parameters rather than universal or clinical thresholds.

## Embedded Deployment

The trained scikit-learn model can be converted into a C++ header using `micromlgen`.

```text
best_model.pkl
      │
      ▼
micromlgen
      │
      ▼
model.h
      │
      ▼
ESP32-S3 Firmware
```

The exported model can then be included in an Arduino or ESP-IDF project.

Hardware-level validation should include:

- Inference latency
- Flash usage
- RAM usage
- Feature-extraction cost
- Sensor-sampling stability
- Energy consumption
- Offline and embedded prediction consistency

## Project Structure

```text
smart-vest-ai/
│
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── model.h
│
├── reports/
│   ├── *.csv
│   └── *.png
│
├── utils.py
├── preprocess.py
├── train_model.py
├── evaluate.py
├── loso_testi.py
├── fsm_optimize.py
├── esik_analizi.py
├── pencere_motoru.py
├── realtime_classifier.py
├── stres_testi_hizli.py
├── stres_testi.py
├── model_translator.py
├── rapor_uret.py
├── requirements-loso.txt
└── README.md
```

Generated model files, local datasets, credentials, virtual environments, and cache files should not be committed to the repository.

## Installation

### Requirements

- Python 3.10 or later
- Git
- Optional: Google Colab
- Optional: ESP32 development environment

### Clone the Repository

```bash
git clone https://github.com/besteaydogan/smart-vest-ai.git
cd smart-vest-ai
```

### Create a Virtual Environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

For the pinned LOSO evaluation:

```bash
python -m pip install -r requirements-loso.txt
```

For the other training, reporting and embedded export scripts:

```bash
pip install pandas numpy scipy scikit-learn joblib matplotlib micromlgen kaggle
```

## Dataset Setup

Obtain the raw [SisFall dataset](https://doi.org/10.3390/s17010198) and extract it locally. The following layout works with the evaluation command and the standalone preprocessing script.

Example:

```text
smart-vest-ai/
└── veri/
    └── sisfall/
        └── SisFall_dataset/
            ├── SA01/
            ├── SA02/
            └── ...
```

For the evaluation command, pass another extracted path with `--dataset-dir` if your recordings are stored elsewhere.

Do not commit:

- Kaggle credentials
- Dataset archives
- Extracted dataset files
- API tokens
- Local virtual environments
- Generated cache files
- Large generated model artifacts

Kaggle credentials should be configured using environment variables or the standard Kaggle configuration file.

macOS or Linux:

```bash
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"
```

Windows PowerShell:

```powershell
$env:KAGGLE_USERNAME="your_username"
$env:KAGGLE_KEY="your_api_key"
```

Never place real credentials directly in source files.

## Running the Pipeline

The scripts should be executed according to their dependencies.

### 1. Preprocess the Dataset

```bash
python preprocess.py
```

### 2. Train the Model

```bash
python train_model.py
```

### 3. Evaluate the Model

```bash
python evaluate.py
```

### 4. Run LOSO Validation

```bash
python loso_testi.py --dataset-dir veri/sisfall/SisFall_dataset
```

You can run this command directly from the raw recordings. It performs its own preprocessing and training. To reuse window arrays generated by the current `preprocess.py`, run `python loso_testi.py` without a dataset path. Regenerate older arrays with numeric participant IDs before reusing them.

### 5. Analyze Confidence Thresholds

```bash
python esik_analizi.py
```

### 6. Optimize FSM Parameters

```bash
python fsm_optimize.py
```

### 7. Run the Real-Time Simulation

```bash
python pencere_motoru.py
python realtime_classifier.py
```

### 8. Run Stress Tests

Quick test:

```bash
python stres_testi_hizli.py
```

Full test:

```bash
python stres_testi.py
```

### 9. Export the Model for ESP32-S3

```bash
python model_translator.py
```

### 10. Generate Reports

```bash
python rapor_uret.py
```

Some scripts depend on outputs created by previous stages. File paths and model parameters may need to be configured according to the local environment.

## Project Context

This project was developed as a university capstone project in collaboration with the project team and within the Misutech development environment.

The repository represents the machine-learning and embedded-inference preparation components of the broader smart-vest prototype.

## My Contributions

My responsibilities included work related to:

- Dataset preparation and analysis
- Signal preprocessing
- Sliding-window design
- Feature-engineering experiments
- Random Forest training and evaluation
- LOSO validation
- Confidence-threshold and false-positive analysis
- Real-time decision-flow simulation
- ESP32-S3 deployment preparation
- Technical documentation and project reporting

Hardware, interface, mechanical, and system-integration components were developed collaboratively within the project team.

## Limitations

- The reported results are primarily based on offline dataset evaluation.
- Clinical or medical validation has not been conducted.
- Performance may change with different sensor placements.
- The dataset may not represent every real-world fall pattern.
- Hardware latency and energy consumption require further measurement.
- The protective mechanism has not been validated as a certified safety system.
- Threshold and FSM parameters may require user-specific calibration.
- Offline model performance does not guarantee identical embedded performance.
- Real-world false-positive and false-negative rates require controlled hardware testing.

## Roadmap

- Validate inference directly on ESP32-S3
- Measure latency, memory usage, and energy consumption
- Integrate live IMU sensor input
- Compare offline and embedded predictions
- Evaluate quantized or smaller models
- Add BLE or LTE-M communication
- Implement remote alert delivery
- Conduct controlled hardware tests
- Improve experiment reproducibility
- Add automated tests for preprocessing and feature extraction
- Add CI checks for the model pipeline
- Standardize configuration and dataset paths

## Disclaimer

This repository contains an educational and research prototype.

It is not a medical device, a clinically validated monitoring system, a certified safety system, or a substitute for professional healthcare monitoring.

Do not rely on this prototype as the sole mechanism for detecting or responding to medical emergencies.

## License

An appropriate software license has not yet been added.

Dataset usage remains subject to the original SisFall dataset terms and licensing conditions.
