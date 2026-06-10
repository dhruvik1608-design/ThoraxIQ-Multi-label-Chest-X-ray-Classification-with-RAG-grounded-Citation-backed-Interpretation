# About ChestX-ray14

**Dataset.** NIH ChestX-ray14 contains 112,120 frontal chest radiographs from 30,805 unique patients, each labeled with up to 14 thoracic findings. It is a multi-label problem: a single image may carry several findings at once.

**Label provenance and noise.** The 14 labels were automatically text-mined from the original radiology reports using natural-language processing, not re-read by radiologists for this release. As a result the labels contain noise: some findings are missed (false negatives) and some are over-called. Treat every label, and every model prediction trained on them, as approximate.

**"No Finding".** A study marked "No Finding" has none of the 14 findings. It is not one of the 14 classes and corresponds to an all-zero target vector.

**Class imbalance.** Findings are highly imbalanced. Common labels such as Infiltration and Effusion have many positives, while Hernia and Pneumonia are rare. Rare-label metrics are unstable and should be read with caution.
