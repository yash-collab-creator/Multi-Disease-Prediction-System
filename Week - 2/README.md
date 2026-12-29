# Multi-Disease Prediction System - Week 02

## Overview

Week 2 focuses on cleaning structured clinical records and preparing
independent preprocessing pipelines for diabetes, heart disease,
chronic kidney disease and liver disease.

All preprocessing pipelines are fitted only on training data to
prevent data leakage. Existing data partitions and target definitions
are preserved.

The pneumonia and brain tumor image modules remain unchanged.
No disease prediction model has been trained.

## Work Completed

- Inspected clinical units, missing values and categorical features.
- Normalized inconsistent source values.
- Preserved original datasets and existing data partitions.
- Applied median imputation for numerical features.
- Applied most-frequent imputation for categorical features.
- Applied standard scaling to numerical features.
- Applied one-hot encoding to categorical features.
- Fitted preprocessing pipelines on training data only.
- Transformed training, validation and test datasets.
- Verified feature names, dimensions and fitted parameters.
- Saved reusable preprocessing pipelines using Joblib.
- Consolidated duplicate files and simplified the project structure.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Joblib
- Pillow
- h5py

## Installation

Open the Week 2 folder in VS Code.

Python 3.12 is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the Project

Generate the clinical preprocessing outputs:

```powershell
python scripts/prepare_week02.py
```

Run the Week 2 verification tests:

```powershell
python -m unittest -v test_week02
```

Run the historical dataset verification tests:

```powershell
python -m unittest -v test_prepared_data
```

Run all 13 tests:

```powershell
python -m unittest -v test_week02 test_prepared_data
```

## Dataset Sources

| Disease | Source | Original Records |
|---------|--------|-----------------:|
| Diabetes | OpenML Pima Indians Diabetes | 768 |
| Heart Disease | UCI Heart Disease - Cleveland | 303 |
| Chronic Kidney Disease | UCI CKD Dataset | 400 |
| Liver Disease | UCI Indian Liver Patient Dataset | 583 |
| Total | | 2054 |

Detailed dataset links, target mappings, eligibility rules and usage
restrictions are available in `dataset_info.md`.

Clinical field definitions are available in `feature_dictionary.csv`.

## Preprocessing Method

Each disease follows a separate preprocessing workflow:

1. Read the original dataset.
2. Validate records using the disease schema.
3. Normalize values and identify missing data.
4. Verify source values and preserve existing data partitions.
5. Separate numerical and categorical features.
6. Fit imputers, scalers and encoders on training predictors.
7. Transform training, validation and test datasets.
8. Verify transformed feature names, dimensions and fitted parameters.
9. Save the processed datasets and fitted preprocessing pipeline.

### Numerical Features

Numerical features are processed using:

- SimpleImputer with median strategy.
- StandardScaler for feature standardization.

### Categorical Features

Categorical features are processed using:

- SimpleImputer with most-frequent strategy.
- OneHotEncoder to convert categories into numerical representations.

Unknown categories are handled without changing the number of
transformed features.

Both pipelines are combined using ColumnTransformer.

## Data Cleaning

### Diabetes

A total of 652 missing input cells were identified.

Zero values are treated as missing for:

- Glucose: 5
- Blood pressure: 35
- Skin thickness: 227
- Insulin: 374
- BMI: 11

Zero pregnancies remain valid.

Example training medians:

- Glucose: 117
- Insulin: 126
- BMI: 32.4

### Heart Disease

Six missing input cells were identified:

- ca: 4
- thal: 2

Numerically coded categorical features are treated as categories.

### Chronic Kidney Disease

A total of 1012 missing input cells were identified.

Missing values mainly occur in red blood cells, blood cell counts,
potassium and sodium fields.

Categorical values are normalized to remove inconsistent whitespace.
Zero albumin and sugar grades remain valid.

### Liver Disease

Four missing albumin/globulin ratio values were identified.

The original dataset contains 583 records. Thirteen exact same-label
duplicate records were previously excluded during baseline preparation.

The duplicate exclusions were re-verified in Week 2, leaving
570 retained records.

## Clinical Preprocessing Results

| Disease | Source Rows | Retained Rows | Input Features | Output Features |
|---------|------------:|--------------:|---------------:|----------------:|
| Diabetes | 768 | 768 | 8 | 8 |
| Heart Disease | 303 | 303 | 13 | 28 |
| Chronic Kidney Disease | 400 | 400 | 24 | 48 |
| Liver Disease | 583 | 570 | 10 | 11 |
| Total | 2054 | 2041 | 55 | 95 |

Feature counts exclude the target column. The totals of 55 and 95
are sums across independent disease modules, not dimensions of
a combined model.

## Dataset Partitions

| Disease | Training | Validation | Testing |
|---------|---------:|-----------:|--------:|
| Diabetes | 537 | 115 | 116 |
| Heart Disease | 212 | 45 | 46 |
| Chronic Kidney Disease | 280 | 60 | 60 |
| Liver Disease | 399 | 85 | 86 |
| Total | 1428 | 305 | 308 |

The original stratified data partitions were preserved.

These counts represent records, not necessarily unique patients.

## Missing Value Verification

| Disease | Missing Input Cells | Nonfinite Output Cells |
|---------|--------------------:|-----------------------:|
| Diabetes | 652 | 0 |
| Heart Disease | 6 | 0 |
| Chronic Kidney Disease | 1012 | 0 |
| Liver Disease | 4 | 0 |
| Total | 1674 | 0 |

The original verification identified:

- 33 numerical predictors.
- 22 categorical predictors.
- 55 original predictors in total.
- Zero invalid feature tokens under the existing schemas.
- Zero nonfinite values after preprocessing.

## Data Leakage Prevention

The preprocessing pipelines learn their parameters only from the
training partition.

Validation and test partitions are transformed using the same
fitted preprocessing objects without updating their parameters.

Independent verification checks include:

- Training medians and categorical modes.
- Training means and variances.
- Encoder category vocabularies.
- Exact training row identifiers.
- Unchanged fitted state after temporary validation/test perturbations.
- Consistent output feature names and dimensions.
- Agreement with the historical baseline matrices within numerical tolerance.
- No target or source row identifier included among model predictors.

Record-level separation does not establish patient-level independence.

## Project Structure

- `datasets/`: Original disease datasets and publisher documentation.
- `baseline/`: Historical clinical preparation outputs and canonical
  source-normalized records used for verification.
- `prepared/`: Latest clinical outputs and medical image manifests.
- `reports/`: Historical audits and Week 2 verification results.
- `scripts/`: Data preparation and image processing scripts.
- `schemas.json`: Disease input schemas and target definitions.
- `dataset_info.md`: Dataset sources, eligibility rules and limitations.
- `feature_dictionary.csv`: Clinical feature definitions and units.
- `test_week02.py`: Clinical preprocessing verification tests.
- `test_prepared_data.py`: Baseline dataset and image verification tests.
- `requirements.txt`: Required Python libraries.

## Generated Outputs

### Latest Clinical Outputs

Available in `prepared/<disease>/`:

- `train.csv`: Transformed training records.
- `validation.csv`: Transformed validation records.
- `test.csv`: Transformed testing records.
- `preprocessor.joblib`: Fitted preprocessing pipeline.
- `preprocessor_metadata.json`: Fitted parameters and feature ordering.
- `feature_names.txt`: Transformed feature names.
- `feature_lineage.csv`: Original-to-transformed feature mapping.

### Historical Baseline Data

Available in `baseline/<disease>/`:

- Original normalized training, validation and testing records.
- Historical transformed datasets.
- Original preprocessing pipelines and metadata.
- Dataset exclusion records.

Duplicate normalized CSV copies were removed. The canonical clean
records are retained in the baseline folder.

Load only trusted Joblib files using compatible library versions.

## Verification Reports

The `reports/` folder contains:

- `week02_verification.json`: Clinical preprocessing verification.
- `clinical_field_audit.csv`: Feature types, units and missingness.
- `categorical_raw_value_audit.csv`: Original and normalized categories.
- `tabular_preparation.json`: Historical clinical baseline evidence.
- `image_preparation.json`: Existing image preparation evidence.
- `test_results.txt`: Original Week 2 test results.
- `baseline_test_results.txt`: Historical test results.
- `combined_suite_attempt.txt`: Earlier combined test attempt.
- Original Week 1 reports and source audit evidence.

The original Week 2 execution passed all eight dedicated tests.
The combined suite contains 13 tests and should be rerun after
project restructuring to verify the current implementation.

## Image Datasets

The pneumonia and brain MRI image modules remain unchanged from
the revised Week 1 implementation.

Existing manifests are preserved in `prepared/`.

The full source image archives are not included in the project
because of their size.

Review `dataset_info.md` and the source usage terms before downloading:

```powershell
python scripts/download_images.py all --acknowledge-research-terms
```

The brain tumor module classifies three tumor types:

- Meningioma
- Glioma
- Pituitary tumor

It does not perform tumor-versus-no-tumor classification.

## Limitations

- Each disease dataset represents an independent source cohort.
- Clinical biochemical units require further provenance verification
  where source metadata is uncertain.
- Observed training minima and maxima are not clinical reference ranges.
- No numeric unit conversion was performed.
- Future cross-validation must fit preprocessing separately within
  each training fold using normalized training records.
- Source row identifiers and targets must not be used as predictors.
- The system is intended for academic research, not clinical diagnosis.
- Model training, evaluation and clinical validation have not been done.

## Next Steps

Week 3 focuses on medical image dataset preparation, grouped data
partitions, image resizing, conservative augmentation and visual
verification of prepared image samples.