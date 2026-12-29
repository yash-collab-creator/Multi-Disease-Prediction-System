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
