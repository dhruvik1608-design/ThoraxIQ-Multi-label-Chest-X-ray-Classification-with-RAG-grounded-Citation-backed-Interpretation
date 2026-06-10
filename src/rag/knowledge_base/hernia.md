# Hernia

**Definition.** In ChestX-ray14, Hernia refers to a diaphragmatic or hiatal hernia — protrusion of abdominal contents (most often part of the stomach) into the thorax through the diaphragm.

**Typical radiographic features.** A retrocardiac soft-tissue or air-containing structure, classically a retrocardiac air-fluid level from a hiatal hernia. Larger diaphragmatic hernias may show bowel gas in the chest.

**Caveats and mimics.** Hernia is by far the rarest label in the dataset, with very few positive examples, so any model trained on it sees little signal and its metrics are statistically unstable. Normal gastric air bubble and overlying bowel can mimic the appearance.

**Model note.** A positive prediction reflects a retrocardiac/diaphragmatic pattern associated with hernia, not a confirmed hernia. Because positives are extremely scarce, predictions for this label are the least reliable of the fourteen.
