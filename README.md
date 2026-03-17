# Gait Recognition Using Hand-Crafted Features and MLPs

This project classifies human gait activities from IMU sensor signals. It builds a feature-based pipeline that converts time-series measurements into fixed-length feature vectors, then trains machine learning models (Random Forest and MLP variants) to predict one of four activity classes:

- Walk Hard
- Walk Soft
- Up Stairs
- Down Stairs

## What This Project Does

- Loads trial-based IMU data (sensor values and timestamped labels).
- Uses sliding windows to extract hand-crafted features from each signal segment.
- Uses window-wise label aggregation (mode) to align targets with extracted features.
- Trains baseline and neural network classifiers for gait recognition.
- Evaluates performance on validation labels using accuracy and balanced accuracy.

Helper functions for data loading, feature extraction, model training wrapper, and evaluation are implemented in fncs_helper.py.

## Repository Contents

- ProjC1.1 - EDA.ipynb
	Exploratory analysis of the dataset and class behavior.
- ProjC1.2 - Baseline RF.ipynb
	Baseline Random Forest classifier on extracted features.
- ProjC1.3 - Baseline MLP.ipynb
	Baseline MLP workflow with hyperparameter tuning.
- fncs_helper.py
	Shared utilities for feature extraction, label alignment, training, and metrics.
- fnc_1Layer_test.py
	Checks balanced accuracy of Data/1LayerPred.y.csv against Data/val.y.csv (> 0.75).
- fnc_2Layer_test.py
	Checks balanced accuracy of Data/2LayerPred.y.csv against Data/val.y.csv (> 0.82).
- fnc_3Layer_test.py
	Checks balanced accuracy of Data/3LayerPred.y.csv against Data/val.y.csv (> 0.82).
- Data/
	Stores validation labels and prediction CSV files.
- Models/
	Stores saved trained models.

## Setup

1. Create and activate a Python environment.
2. Install dependencies:

	 pip install -r requirements.txt

The project currently lists:

- torchsummary
- pytest

Most notebooks and scripts also rely on common scientific packages such as numpy, scipy, scikit-learn, matplotlib, and torch.

## Typical Workflow

1. Run ProjC1.1 - EDA.ipynb to understand data distribution and class behavior.
2. Run ProjC1.2 - Baseline RF.ipynb to establish a classical ML baseline.
3. Run ProjC1.3 - Baseline MLP.ipynb to train and tune MLP models.
4. Export validation predictions to Data/ as:
	 - 1LayerPred.y.csv
	 - 2LayerPred.y.csv
	 - 3LayerPred.y.csv
5. Run tests to verify balanced accuracy targets.

## Evaluation

The included tests validate balanced accuracy on the validation split:

- 1-layer model: > 0.75
- 2-layer model: > 0.82
- 3-layer model: > 0.82

Run the checks with:

pytest fnc_1Layer_test.py fnc_2Layer_test.py fnc_3Layer_test.py

## Notes

- Ensure prediction CSV files are aligned row-by-row with Data/val.y.csv.
- Balanced accuracy is used to reduce bias from class imbalance.
