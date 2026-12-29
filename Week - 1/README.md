# Multi-Disease Prediction System

## Week 01 - Dataset Collection and Verification

This project aims to predict multiple diseases using patient records, medical images and machine learning. In Week 01, the focus is on selecting datasets, understanding their features and checking data quality.

## Disease Modules

1. Diabetes
2. Heart Disease
3. Kidney Disease
4. Liver Disease
5. Pneumonia
6. Brain Tumor (provisional)

Each disease uses a separate dataset with its own input features and target values.

## Project Structure

- `datasets/` - Original disease datasets and image download information.
- `schemas.json` - Input features, target values and validation rules.
- `dataset_info.md` - Dataset sources, target definitions and eligibility rules.
- `feature_dictionary.csv` - Description of dataset features.
- `scripts/` - Dataset verification and download scripts.
- `tests/` - Tests for dataset verification.
- `reports/` - Dataset verification results and test progress.
- `requirements.txt` - Required Python libraries.

## Installation

Open the project folder in VS Code and execute the following commands:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run Dataset Verification

```powershell
.venv\Scripts\python.exe scripts/verify_datasets.py --output reports/local_verification.json
```

This script checks dataset size, missing values, duplicate records, target values and image quality.

The previous verification results are available in `reports/verification.json`.

## Download Image Datasets

The original medical image archives are not included due to their size and usage restrictions.

Review `dataset_info.md` before downloading.

### Pneumonia

```powershell
.venv\Scripts\python.exe scripts/download_images.py pneumonia --acknowledge-research-terms
```

### Brain Tumor

Only download for permitted academic auditing. Dataset permissions and patient information require further verification.

```powershell
.venv\Scripts\python.exe scripts/download_images.py brain_tumor --acknowledge-research-terms
```

If the download fails, download the permitted archive manually and place it in the corresponding dataset folder as `dataset.zip`.

## Run Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Week 01 Progress

- Selected six disease modules.
- Collected and verified four clinical datasets.
- Audited two medical image datasets.
- Defined input features, target values and eligibility rules.
- Identified missing values, duplicate records and dataset limitations.

### Dataset Verification Results

| Disease | Total Records | Negative | Positive |
|---|---:|---:|---:|
| Diabetes | 768 | 500 | 268 |
| Heart Disease | 303 | 164 | 139 |
| Kidney Disease | 400 | 150 | 250 |
| Liver Disease | 583 | 167 | 416 |
| Pneumonia | 5856 | 1583 | 4273 |
| Brain Tumor | 253 | 98 | 155 |

### Issues Identified

- Diabetes: 376 records contain missing-value indicators.
- Heart Disease: 6 incomplete records.
- Kidney Disease: 242 incomplete records.
- Liver Disease: 4 missing values and 13 duplicate records.
- Pneumonia: 32 extra duplicate images and 170 overlapping filename-based patient proxies.
- Brain Tumor: 25 extra duplicate images, unconfirmed usage rights and patient provenance.

These results are from the original Week 01 dataset audit.
Detailed verification results are available in `reports/verification.json`.

## Limitations

Some datasets contain missing values, duplicate records and possible patient overlap. These issues must be resolved before model training.

The brain tumor dataset remains provisional because its usage rights and patient provenance are unconfirmed.

The verification script may return exit code 1 when datasets are missing or quality issues remain.

This project is intended for academic research and is not a clinical diagnostic system.