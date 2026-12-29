# Week 01 — Dataset issues resolved and training-input readiness

**Project:** Multi-Disease Prediction System Using Patient Records, Medical Images and Deep Learning  
**Revision date:** 14 December 2026  
**Scope:** Academic benchmark data preparation, not model training or clinical validation.

## Resolution summary

The four record datasets were kept unchanged at source level and independently cleaned using strict schemas. Missing/sentinel values were handled with train-only fitted median/mode imputers, categorical one-hot encoding and numeric scaling; all resulting matrices contain finite values. No target was imputed. Duplicate normalized predictor groups were audited before splitting. The original MRI dataset was replaced by Jun Cheng's Figshare version 8 under CC BY 4.0, with documented patient identifiers and reference folds. All four publisher ZIPs and auxiliary files matched the source MD5 checksums. As a result, the MRI module now classifies **meningioma, glioma, or pituitary tumor**; it no longer classifies tumor/no tumor. This scope change is necessary to avoid falsely implying healthy examples exist in the replacement source.

## Verified final split counts

| Module | Source samples | Retained | Excluded | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|---:|
| Diabetes | 768 | 768 | 0 | 537 | 115 | 116 |
| Heart disease | 303 | 303 | 0 | 212 | 45 | 46 |
| Chronic kidney disease | 400 | 400 | 0 | 280 | 60 | 60 |
| Liver disease | 583 | 570 | 13 | 399 | 85 | 86 |
| Pneumonia | 5,856 | 5,277 | 579 | 3,727 | 932 | 618 |
| Brain tumor type | 3,064 | 3,064 | 0 | 1,843 | 679 | 542 |
| **Total records/slices** | 10,974 | 10,382 | 592 | 6,998 | 1,916 | 1,468 |


The totals combine independent records and image slices, not unique people. The collections must never be joined as the same patient.

## Corrected issues

| Original issue | Implemented resolution | Verified result |
|---|---|---|
| Diabetes zero-as-missing values | Treat impossible source zero sentinel values as missing, not pregnancy count; train median imputation | All 768 rows retained; no missing/nonfinite model features |
| Heart missing ca/thal | Train-only category mode imputation, one-hot encoding | 303 rows retained |
| CKD widespread missing predictors | Train median/mode imputation, code normalization, categorical encoding | 400 rows retained |
| Liver duplicate rows and missing A/G ratio | Removed 13 same-label exact normalized duplicates, fit train median | 570 rows retained |
| Pneumonia 32 duplicate images and overlapping filename proxies | Excluded 32 exact duplicates (including 6 duplicate test files); quarantined 547 development images linked to the original test by filename/pixel/similarity groups | 5,277 retained; zero measured overlaps across partitions |
| Tiny pneumonia validation set | Grouped new validation from non-test-linked development only | 932 validation images, both classes present |
| Old brain MRI rights and patient-level uncertainty | Replaced with Figshare v8: CC BY 4.0 DOI rights, verified publisher source, patient IDs and official five folds | 3,064 slices, 233 patient IDs, zero patient-ID cross-split overlap |
| Brain target ambiguity | Correctly changed to 3-class tumor type; no healthy class | Final classes: 708 meningioma, 1,426 glioma, 930 pituitary |
| Cross-dataset record linkage | Separate source-specific study pipelines, split data and targets | No patient matching/joins |

### Pneumonia similarity policy

The first-pass dHash distance ≤3 produced 72,605 candidates; coarse dHash alone was too nonspecific on X-rays. A second-stage 64×64 grayscale comparison (mean absolute pixel difference ≤0.025 in [0,1] and centered correlation ≥0.995) reduced candidates to 34 high-similarity pairs. Components are formed using confirmed pairs, exact pixels and normalized filename proxies BEFORE deduplication. All development members connected to any original test group are quarantined. The 618 retained test images are all from the original test partition; no original test sample moves to train/validation. This is a transparent heuristic, not exhaustive near-duplicate detection or authoritative patient identification.

### Brain MRI partition

- Train: publisher folds 3–5 (1,843 slices from 142 patient IDs).
- Validation: fold 2 (679 slices from 46 patient IDs).
- Test: fold 1 (542 slices from 45 patient IDs).
- Exact pixel and publisher patient-ID overlap: zero. No masks or tumor borders used as input features.

## Validation evidence

- Five automated checks passed on prepared files: finite features and disjoint row membership; train-only imputer statistics; exact liver duplicate removal; split manifest consistency and disjoint groups; filename/dHash logic.
- 15 additional real source image loader smoke checks passed (each available class, each split, both modalities). Output 224×224×1 float32 in [0,1].
- The four tabular source datasets and prepared split CSVs are included. Image source archives were fully downloaded and processed for this audit, but are not included due to size/source terms; use the supplied pinned downloader and manifests. Raw images total approximately 3.34 GB.
- No estimator or neural network was trained; no accuracy, sensitivity, specificity or diagnostic validity is asserted.

## Remaining limitations and decision

**Ready for controlled academic model-development experiments in the revised scope**, not a clinically validated system. The four tabular collections have no reliable source patient IDs, so record-level split and exact-predictor non-overlap are verified, but actual patient-level independence is unproven. The pneumonia filename-derived proxies are likewise not authoritative patient IDs; actual patient-independent evaluation is not established. No expert annotation review, external validation or comprehensive near-duplicate detection was performed. Liver source biochemical units are still unspecified, so benchmark in source-native numeric units only; do not map to real-patient lab inputs without verified units. Before public redistribution of any dataset check usage terms; the original OpenML licence label is Public and not standardized. Before any clinical deployment these uncertainties and medical safety requirements require separate resolution.

The brain MRI module is a scope change. If the college requires binary tumor/no-tumor detection, it still needs a suitable documented binary MRI dataset with verified grouping, rather than converting tumor types into a misleading binary label.

## Guide explanation

Following the initial dataset audit, I implemented independent cleaning and leakage-aware partitioning for each module. I fitted imputers and feature transformations only on training records, removed duplicate source observations, screened the chest X-rays for duplicate and potentially overlapping groups, and preserved the original test holdout. I replaced the provisional MRI source with a documented, openly licensed source supporting three tumor types and patient-based folds. The resulting data and manifests have been verified for the revised academic benchmark, with known limitations documented before model development.
