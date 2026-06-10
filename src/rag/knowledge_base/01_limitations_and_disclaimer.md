# Model Limitations and Disclaimer

**Non-diagnostic disclaimer.** This system is an assistive research tool. It does not provide a medical diagnosis. Outputs must not be used for clinical decision-making and must always be reviewed by a qualified radiologist or physician. No definitive diagnostic language should be attached to its predictions.

**What a prediction means.** The model outputs an independent probability (0 to 1) for each of the 14 findings via a sigmoid. A probability is a statistical association learned from noisy, text-mined labels — not a measurement and not a confirmed finding.

**Thresholds and uncertainty.** Converting a probability to a yes/no decision requires a threshold. Thresholds tuned to maximize F1 on validation data trade precision against recall and are not calibrated probabilities. Predictions near the threshold are low-confidence and should be phrased tentatively.

**Known failure modes.** Performance degrades on rare findings, subtle or small lesions, portable/AP and poorly inspired films, pediatric images, and devices (tubes, lines, pacemakers) that the model may latch onto. Distribution shift across hospitals or scanners can reduce accuracy. Grad-CAM shows where the model looked, which may not be clinically correct.
