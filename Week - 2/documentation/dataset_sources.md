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
