# Week 01 — Completed implementation and source audit

**Project:** Multi-Disease Prediction System Using Patient Records, Medical Images and Deep Learning  
**Audit date:** 14 December 2026  
**Phase:** Dataset selection, feature and target definitions, eligibility rules, independent dataset verification.

## Scope and deliverables

Six disease modules were selected: diabetes, heart disease, chronic kidney disease, liver disease, pneumonia and brain tumor. Four independent tabular datasets and two medical-image archives were downloaded from source repositories and audited with a reproducible Python script. The tabular files remain in the package; large image archives were audited externally and are not included. These are dataset-specific research classifications, not medically validated diagnoses.

## Actual audit results

| Module | Records/images | Negative (0) | Positive (1) | Key outstanding issue |
|---|---:|---:|---:|---|
| Diabetes | 768 | 500 | 268 | 376 rows have ≥1 zero-as-missing predictor; 392 complete-case rows |
| Heart Disease | 303 | 164 | 139 | 6 incomplete rows (ca/thal missing) |
| Chronic Kidney Disease | 400 | 150 | 250 | 242 incomplete rows; only 158 complete-case rows |
| Liver Disease | 583 | 167 | 416 | 4 missing ratios; 13 extra duplicate rows |
| Pneumonia | 5,856 | 1,583 | 4,273 | 32 extra exact image duplicates; 170 filename person-ID overlaps across splits |
| Brain Tumor | 253 | 98 | 155 | 25 extra exact image duplicates; rights and patient provenance unresolved |


All four tabular datasets had two recognized target classes, zero malformed rows and zero missing/invalid targets. All 6,109 selected source images decoded successfully, excluding archive mirrors and metadata. The 6,109 figure counts source files, not unique patients or unique images.

### Medical-image audit

- Pneumonia: 5,856 images (5,216 train, 16 validation, 624 test); source card says 5,863, so the actual selected archive count is used. A second 5,856-image directory tree matched canonical entries by CRC and size and was excluded; Apple resource forks and other noncanonical files were also excluded. There were no exact pixel-duplicate groups crossing the provided splits. However, 170 filename-derived `personN` keys appeared in multiple splits. The keys may be reused or may represent shared patients; patient independence is not proven. Review provenance/patient grouping before training/evaluating, and quarantine ambiguous overlap rather than claim independent test results. The original validation set is too small for robust selection.
- Brain tumor: 253 selected images (98 no tumor, 155 tumor); the mirrored 253 files were excluded. 25 extra decoded duplicates remain within the selected tree. No dataset split or dependable patient IDs are available. The source card identifies original authors' copyright but does not establish downstream reuse rights. **Hold this module from training until permissions and provenance are validated or a better source is adopted.**
- No corrupt images were detected in the canonical files, but no expert radiologist annotation review, near-duplicate screening or clinical validation was performed.

## Week 01 deliverable checklist

| Requirement | Status |
|---|---|
| Define six candidate disease modules | Done (brain module is provisional) |
| Select independent documented sources | Done; brain provenance and permission pending |
| Obtain and audit independent datasets | Done — actual source files audited |
| Define six input schemas, roles, labels and eligibility rules | Done |
| Programmatic checks for schema, class labels, missingness, duplicates, readable images | Done |
| Unit/sanity tests for verification code | Done (see test_results.txt) |
| Include source raw data | Four patient-record datasets included; both image ZIPs available from original sources via provided downloader |
| Confirm all disease modules fit for training | Not complete — unresolved source and split issues |
| Train or validate prediction models | Not in Week 01 scope |

## Work planned for Week 02

Resolve image provenance/permissions and train/test independence before training; confirm liver biochemical units and all future input display choices; build module-specific cleaning and train-only fitted preprocessing. Review possible repeated tabular measurements and image overlap; document exclusion/deduplication and choose group-aware splits where reliable patient identifiers exist. Do not infer common patients across datasets. Use only de-identified, permitted research data and never use this academic tool to diagnose or treat patients.

## Short college guide explanation

In Week 01, I selected six independent disease modules and their source datasets: four structured patient-record datasets and two image-classification datasets. I prepared separate input schemas, feature dictionaries, target mappings and eligibility policies, then implemented a Python audit that checked record and image counts, missing data, class distributions, duplicate records, duplicate images, and corrupted image files. The audit identified missing patient features and possible image split leakage, which require resolution before model training. The brain tumor module remains provisional because original-image rights and patient provenance are not fully documented. This work provides the verified data foundation for Week 02 without incorrectly combining records from unrelated patients.
