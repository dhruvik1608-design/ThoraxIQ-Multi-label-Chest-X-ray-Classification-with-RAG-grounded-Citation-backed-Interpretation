# Infiltration

**Definition.** Infiltration is a broad, non-specific term for an ill-defined opacity in the lung, covering airspace or interstitial filling. In ChestX-ray14 it is an umbrella label.

**Typical radiographic features.** Hazy or patchy increased opacity without sharp borders, which may be focal or diffuse. It does not by itself indicate a specific cause.

**Caveats and mimics.** Infiltration is one of the noisiest labels in the dataset because the term is used loosely in reports and overlaps heavily with consolidation, edema, and atelectasis. Its boundaries with those findings are not crisp, so both human labels and model predictions are uncertain.

**Model note.** A positive prediction signals a non-specific opacity pattern, not a defined disease. Because the underlying label is vague and common, interpret infiltration predictions cautiously and in combination with related findings.
