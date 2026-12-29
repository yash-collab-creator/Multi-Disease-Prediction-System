# Dataset sources and provenance

Source metadata reviewed 14 December 2026. The system uses six separate collections and independent prediction tasks. Counts in the source cards are not necessarily the audited counts; consult the audit report.

## Brain Tumor

- Source: https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection
- Release: Navoneel Chakrabarty Kaggle v1 (253 source images)
- Source-reported samples: 253
- Terms: Data files © Original Authors; redistribution/training permission and patient provenance unconfirmed. HOLD before training or sharing raw data.
- Data limitations: Very small curated collection; no detailed dataset description, patient IDs, acquisition metadata or clinical ground truth documentation. Provisional module; replace with a rights-cleared, better-documented dataset if permissions cannot be established.

## Diabetes

- Source: https://www.openml.org/search?id=37&status=active&type=data
- Release: OpenML dataset 37 v1; ARFF, NIDDK / Smith et al. (1988)
- Source-reported samples: 768
- Terms: OpenML metadata: Public (not a standardized SPDX licence; confirm terms before public redistribution)
- Data limitations: Not representative of men, children or the Indian population. Historical cohort; prediction of the recorded diabetes outcome, not a modern diagnostic threshold or calibrated future risk.

## Heart Disease

- Source: https://archive.ics.uci.edu/dataset/45/heart+disease
- Release: Cleveland processed file only; DOI 10.24432/C52P4X
- Source-reported samples: 303
- Terms: CC BY 4.0
- Data limitations: Hospital referral cohort; ca and thal involve advanced tests and may be unavailable at early screening; later evaluate a reduced-feature model.

## Chronic Kidney Disease

- Source: https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease
- Release: UCI data.csv; DOI 10.24432/C5G020
- Source-reported samples: 400
- Terms: CC BY 4.0
- Data limitations: Small, single-source hospital sample with substantial missingness; not an independently confirmed diagnosis or CKD staging. comorbidity features do not link to other modules.

## Liver Disease

- Source: https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset
- Release: UCI original ILPD file; DOI 10.24432/C5D02C
- Source-reported samples: 583
- Terms: CC BY 4.0
- Data limitations: Regional Indian cohort; gender imbalance; no subtype, stage or future risk label. UCI variable table leaves biochemical units unspecified.

## Pneumonia

- Source: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- Release: Paul Mooney Kaggle distribution; Kermany et al., Cell (2018), DOI 10.1016/j.cell.2018.02.010
- Source-reported samples: 5863
- Terms: Original study data described for research; CC BY 4.0 indicated by UCF catalog. Review mirror/original terms before redistribution.
- Data limitations: Children aged 1–5 from one center in Guangzhou; labels are not adult screening or differential diagnosis. Validation split is tiny; need grouped validation derived from train only. Verify patient separation; filename-based checks are insufficient.

## Exact files obtained for the audit

- Diabetes: OpenML dataset 37 v1, [ARFF download](https://openml.org/data/v1/download/37/diabetes.arff). OpenML metadata MD5 matched: `3cbaa3e54586aa88cf6aacb4033e4470`. Same Pima cohort as the intended Kaggle CSV but different raw field names and text labels. The ARFF has the original source description and relabeling notes.
- Heart: [UCI archive](https://archive.ics.uci.edu/static/public/45/heart+disease.zip), `processed.cleveland.data` only. Source documentation `heart-disease.names` retained.
- CKD: [UCI machine-readable CSV](https://archive.ics.uci.edu/static/public/336/data.csv). UCI CSV field names `wbcc` and `rbcc` differ from `wc` and `rc` in the original description; no renaming done.
- Liver: [UCI archive](https://archive.ics.uci.edu/static/public/225/ilpd+indian+liver+patient+dataset.zip), original headerless ILPD CSV.
- Pneumonia: [Kaggle archive](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia); audit the `chest_xray` canonical tree only. The [UCF dataset description](https://complexity.cecs.ucf.edu/chest-x-ray-images-pneumonia/) identifies CC BY 4.0, and the original [Mendeley record](https://data.mendeley.com/datasets/rscbjbr9sj/3) describes research use. Review these terms and the Kaggle version before redistribution. Original study: Kermany et al. (2018), Cell, doi:10.1016/j.cell.2018.02.010.
- Brain MRI: [Kaggle v1](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection/metadata), audit the `brain_tumor_dataset` canonical tree only. The card's "Data files © Original Authors" wording and limited provenance are insufficient for unrestricted reuse. Hold model training pending rights and patient-level provenance resolution. Possible replacement: [Mendeley Data v1](https://data.mendeley.com/datasets/c9rt8d6zrf/1) with CC BY 4.0; review upstream sources, eligibility and patient split before adopting it.

## Attribution and handling

UCI dataset citations:
- Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI ML Repository. https://doi.org/10.24432/C52P4X
- Rubini, L., Soundarapandian, P., & Eswaran, P. (2015). Chronic Kidney Disease [Dataset]. UCI ML Repository. https://doi.org/10.24432/C5G020
- Ramana, B., & Venkateswarlu, N. (2022). ILPD [Dataset]. UCI ML Repository. https://doi.org/10.24432/C5D02C
- Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., & Johannes, R. S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. Proceedings of the Symposium on Computer Applications and Medical Care, 261–265. OpenML dataset 37.

UCI data: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. The raw UCI files and public OpenML ARFF are retained without alteration for this private academic package. Do not publish the OpenML copy or images until applicable rights and privacy terms are confirmed. Never include private clinical records, names, addresses, or identifiers in this academic package.


# Target definitions

A positive class is encoded as 1 and a negative class as 0 **within each module only**. Negative means the corresponding dataset label, not a general declaration of health. Preserve the source label and use the mapping only when preparing the future training dataset. Do not merge rows or interpret module predictions as probabilities of comorbidity.

## Brain Tumor

- Source label field: `parent_directory`
- Mapping: `no` → 0, `yes` → 1
- Predict the dataset-specific class; no disease stage, timeline or severity is inferred.

## Diabetes

- Source label field: `class`
- Mapping: `tested_negative` → 0, `tested_positive` → 1
- Predict the dataset-specific class; no disease stage, timeline or severity is inferred.

## Heart Disease

- Source label field: `num`
- Mapping: `0` → 0, `1` → 1, `2` → 1, `3` → 1, `4` → 1
- Predict the dataset-specific class; no disease stage, timeline or severity is inferred.

## Chronic Kidney Disease

- Source label field: `class`
- Mapping: `notckd` → 0, `ckd` → 1
- Predict the dataset-specific class; no disease stage, timeline or severity is inferred.

## Liver Disease

- Source label field: `Selector`
- Mapping: `1` → 1, `2` → 0
- Predict the dataset-specific class; no disease stage, timeline or severity is inferred.

## Pneumonia

- Source label field: `parent_directory`
- Mapping: `normal` → 0, `pneumonia` → 1
- Predict the dataset-specific class; no disease stage, timeline or severity is inferred.



# Eligibility and data-quality rules

## Shared policy

- Each source has a separate schema, label semantics, preprocessing and evaluation. There is no common patient ID; do not concatenate/join records as if the same patients.
- Reject malformed rows and unknown/missing labels (never impute a target). Flag missing predictors and invalid field values without silently altering raw data. Clinical plausibility checks are data-quality flags, not clinical diagnostic rules.
- Check exact duplicate records and label conflicts; without patient IDs, duplicates cannot automatically be interpreted as the same person. Plan patient-level grouping where known; avoid leakage when splitting.
- Fit imputation, categorical encoding, normalization and balancing using only training data in Week 02+. Never fit on test data. Do not use target field, directory name or file name as input to models.
- Accept only verified research datasets with documented rights; identify bias from source cohorts. No clinical use, treatment recommendation, diagnosis or real patient deployment.

## Brain Tumor

- Eligibility: Only readable brain MRI image(s) in no/yes folders. No tumor-type or stage inference. Inspect duplicates; establish independent patient-level splits and rights before model training. Do not infer patient identity from the folder name.
- Limits: Very small curated collection; no detailed dataset description, patient IDs, acquisition metadata or clinical ground truth documentation. Provisional module; replace with a rights-cleared, better-documented dataset if permissions cannot be established.

## Diabetes

- Eligibility: Use only the source cohort (women of Pima heritage aged at least 21); flag impossible zeros in glucose, pressure, skinfold, insulin and BMI as missing; pregnancy count zero is valid. Exclude unlabeled or malformed records.
- Limits: Not representative of men, children or the Indian population. Historical cohort; prediction of the recorded diabetes outcome, not a modern diagnostic threshold or calibrated future risk.

## Heart Disease

- Eligibility: Use the 303-row processed Cleveland subset; preserve original categories; treat ? as missing; exclude absent/invalid targets. Do not pool other hospitals or switch to 0-based recoded versions.
- Limits: Hospital referral cohort; ca and thal involve advanced tests and may be unavailable at early screening; later evaluate a reduced-feature model.

## Chronic Kidney Disease

- Eligibility: Use source hospital records only. Normalize literal escaped tabs and whitespace in coded fields; treat ?, empty and NaN as missing; reject unknown labels. Keep 0 as a valid albumin/sugar grade.
- Limits: Small, single-source hospital sample with substantial missingness; not an independently confirmed diagnosis or CKD staging. comorbidity features do not link to other modules.

## Liver Disease

- Eligibility: Retain the 10 source fields in their original order; reject unknown target; treat blank values as missing even if the repository summary reports none. Confirm laboratory units from provenance before designing patient input UI.
- Limits: Regional Indian cohort; gender imbalance; no subtype, stage or future risk label. UCI variable table leaves biochemical units unspecified.

## Pneumonia

- Eligibility: Use only pediatric frontal chest X-ray images under train/val/test and NORMAL/PNEUMONIA source folders. Decode image, reject corrupt or mislabeled files, flag duplicates across splits, preserve provided test partition. No arbitrary photos or adult inference.
- Limits: Children aged 1–5 from one center in Guangzhou; labels are not adult screening or differential diagnosis. Validation split is tiny; need grouped validation derived from train only. Verify patient separation; filename-based checks are insufficient.

## Image Dataset Download Instructions

### Pneumonia

Source:
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

- Original archive size: approximately 2.46 GB.
- Save the downloaded archive as `datasets/pneumonia/dataset.zip`.
- Use the original `chest_xray` directory containing train, val and test folders.
- Avoid duplicate directory copies.

### Brain Tumor

Source:
https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection

- Save the permitted archive as `datasets/brain_tumor/dataset.zip`.
- Use the original `brain_tumor_dataset/no` and `brain_tumor_dataset/yes` folders.
- Dataset usage permissions and patient provenance require further verification.
- Do not proceed with model training until these issues are resolved.
- An alternative dataset may be considered if the original source is unsuitable.

### Dataset Usage

All datasets belong to their respective original authors.
Review their usage and licensing terms before training or redistribution.
The datasets are intended for permitted academic research.