# Source data, terms and provenance

The original four record collections were retained independently; source bytes are unchanged. The image MRI source was replaced because the previous small Kaggle collection lacked documented patient provenance and clearly established downstream rights. Nothing in this project authorizes clinical diagnosis, medical advice or real patient use.

| Module | Source | Usage terms |
|---|---|---|
| Diabetes | [OpenML dataset 37, version 1](https://www.openml.org/search?id=37&status=active&type=data); NIDDK/Smith et al. | OpenML metadata says Public, not a standardized licence. Private academic benchmark only; review rights before public redistribution. |
| Heart disease | [UCI Heart Disease](https://doi.org/10.24432/C52P4X), processed Cleveland | CC BY 4.0 |
| Kidney disease | [UCI CKD](https://doi.org/10.24432/C5G020) | CC BY 4.0 |
| Liver disease | [UCI ILPD](https://doi.org/10.24432/C5D02C) | CC BY 4.0 |
| Pneumonia | [Paul Mooney Kaggle distribution](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia); Kermany et al. research collection | Original [Mendeley v2](https://doi.org/10.17632/rscbjbr9sj.2) lists CC BY 4.0. Review Kaggle and original sources' terms; private permitted academic use. |
| Brain tumor type | [Jun Cheng, Figshare v8](https://doi.org/10.6084/m9.figshare.1512427.v8) | CC BY 4.0 per [DataCite publisher DOI rights metadata](https://api.datacite.org/dois/10.6084/m9.figshare.1512427.v8). |

## MRI source change

The Figshare original includes 3,064 T1 contrast-enhanced slices from 233 patients, numeric target, PID and reference five-fold partition. Source `README 2024.txt` and `cvind.mat` were downloaded with the four archives. All original publisher MD5 checksums and file sizes matched. DataCite rights metadata expressly records CC BY 4.0 (the Figshare JSON licence object was blank; DOI registration provides the licence record).

Cite: Cheng J. Brain tumor dataset. Figshare version 8, DOI 10.6084/m9.figshare.1512427.v8. Cheng et al., Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition, PLOS ONE 2015, DOI 10.1371/journal.pone.0140381. Contributions of the dataset creators must be attributed; this preparation generated derived manifests and a standardized image loader, not medical annotations.

## Pneumonia

Kermany et al. Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. Cell 2018; DOI 10.1016/j.cell.2018.02.010. Source records are children aged 1–5 from Guangzhou. The canonical Kaggle tree contains 5,856 decoded image files, despite the card's 5,863 claim. Duplicate directory mirrors and metadata were disregarded before auditing. The original source test is preserved except if an exact duplicate/conflicting label warrants exclusion. Source filename group proxies are not verified unique patient IDs (e.g. personN and IM-N). No claim of true clinical patient independence is made.

## Record datasets

Janosi et al. (1989), Heart Disease, UCI, doi:10.24432/C52P4X; Rubini et al. (2015), CKD, UCI, doi:10.24432/C5G020; Ramana and Venkateswarlu (2022), ILPD, UCI, doi:10.24432/C5D02C; Smith et al. (1988), Using the ADAP learning algorithm to forecast the onset of diabetes mellitus, Symposium on Computer Applications and Medical Care. OpenML dataset 37.

No common patient identifier exists across the six independent collections. Do not merge them. Four patient record datasets lack reliable explicit patient IDs, so split guarantees apply to source records/exact normalized predictors only. Liver biochemical units remain unspecified by the UCI data card; use source-native values for benchmark training. Do not interpret or relabel units in an input form until confirmed from appropriate source metadata.

Raw image archives are not redistributed in this package. Obtain from source using the provided checksum-verifying downloader. License for UCI/Cheng sources: https://creativecommons.org/licenses/by/4.0/.


---

# Target definitions

| Module | Source target | Model label |
|---|---|---|
| Diabetes | class | tested_negative=0; tested_positive=1 |
| Heart disease | num | 0=no recorded disease; 1–4=recorded disease (1) |
| Kidney disease | class | notckd=0; ckd=1 |
| Liver disease | Selector | 2=no recorded disease (0); 1=recorded disease (1) |
| Pneumonia | directory | NORMAL=0; PNEUMONIA=1 |
| Brain tumor type | cjdata.label | 1→0 meningioma; 2→1 glioma; 3→2 pituitary tumor |

Classes are meaningful only within their module. A 0 in brain tumor means meningioma, not "healthy". Never impute target labels. The brain module has three output classes (softmax if using a CNN); other modules are binary. This is a research study of dataset labels, not disease diagnosis or clinical risk estimates.


---

# Resolved eligibility and split policies

- Preserve all raw sources. Reject malformed records, invalid/missing targets and unrecognized predictor codes. Convert documented missing and implausible sentinel zero values to missing, preserving legitimate zeros. Deduplicate identical normalized predictors with same label; remove a whole conflicting exact-predictor group if labels disagree.
- Stratified, deterministic train/validation/test record splits (approximately 70/15/15, seed 42). Impute numerical values by training median, categories by training mode; numerical standardization and one-hot vocabulary fit solely on train. Hold out test; never tune hyperparameters from it. The CSVs with suffix _clean contain raw source-native values/IDs for audit only; train with prepared matrix CSVs (all columns except target). Raw source row IDs are never features.
- Diabetes eligibility remains the historical source cohort; zero pregnancy count is valid. Heart uses Cleveland only; CKD uses the UCI schema; liver uses source-native lab values and original label mapping.
- Pneumonia: retain canonical image files only, ignore mirrored directories. Group source filename proxies independently of split, plus exact decoded pixel matches and 64-bit difference-hash distance ≤3 candidate pairs confirmed by a secondary grayscale intensity check (64×64 mean absolute error ≤0.025 and centered pixel correlation ≥0.995). This avoids clustering unrelated X-rays merely for having similar coarse hashes. Keep original test group apart; quarantine *all* development samples in any component linked to test. Discard extra exact pixel duplicates and exact label conflicts. Grouped validation from remaining source train+validation. Never treat filename or image metadata as input. Proxy overlap is checked; unverifiable true patient identities and perceptual near-duplicates remain limitations. Do not treat the test performance as clinically independent.
- Brain MRI: exclude old Kaggle source from active modules. Use the original Figshare verified ZIPs and publisher patient IDs; preserve official folds 3–5 train, 2 validation, 1 test. Verify zero patient-ID and exact-pixel overlap across splits. Do not use masks, tumor borders, filenames, patient keys, labels or folds as model predictors.
- Image preprocessing is deterministic and independent per image: grayscale; MRI per-image min–max; letterbox 224×224; float values scaled to [0,1]. No statistics fitted across image splits. Any future augmentation must be training-only.
- No true patient grouping for tabular datasets, no externally validated cohorts, no clinical use. Training is an academic benchmark only.


## Image Dataset Download Instructions

### brain_tumor

# Active brain tumor type dataset
Source: Jun Cheng Figshare v8, https://doi.org/10.6084/m9.figshare.1512427.v8 (CC BY 4.0). Run scripts/download_images.py brain_tumor --acknowledge-research-terms. Four original ZIPs, cvind.mat and publisher README will be downloaded and MD5-verified here. Use only this dataset, not the prior yes/no Kaggle collection. No healthy/no-tumor class. User must agree to the revised scope before making claims about tumor detection.


### pneumonia

# Active pneumonia source
Original archive: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia. Save as dataset.zip or run the download script. Use only prepared/pneumonia/image_manifest.csv to select images; do not train on the original source train/val/test folder assignments. The revised split conservatively excludes development records linked to the original test by known filename proxies and exact pixel matches and similarity-confirmed difference-hash candidates.
