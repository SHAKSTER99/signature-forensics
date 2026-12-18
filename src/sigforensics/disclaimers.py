"""Wording shared by the CLI, the web UI, and written reports.

These sentences are part of the result, not decoration. They keep a screening
number from being read as a legal finding or a laboratory age.
"""

DISCLAIMER = (
    "This tool is a defensive screening aid for a qualified reviewer. "
    "It does not decide whether a signature is genuine, whether a page was altered, "
    "or how old a document is. A scan cannot establish physical or chemical calendar "
    "age without laboratory analysis of the paper and the ink."
)

CONDITION_DISCLAIMER = (
    "Yellowing, lightness, contrast, speckle, and grain are relative visual-condition "
    "indicators of this scan. They move with the illuminant, the scanner profile, "
    "JPEG history, and exposure. They are not a calendar age, not a chemical test, "
    "and not a comparison of two pages unless those pages were captured under similar conditions."
)

SIGNET_TRAINING_NOTE = (
    "SigNet and SigNet-F are the writer-independent stroke CNNs from Hafemann, Sabourin, "
    "and Oliveira (Pattern Recognition, 2017). The published weights were trained on "
    "Latin-script signatures from GPDS. GPDS itself is restricted to non-commercial use, "
    "and that restriction applies to those weights. The network reads ink geometry and "
    "texture. It is not an Arabic-script model, and a distance from it is not a calibrated "
    "probability for Arabic writers."
)

ARABIC_NOTE = (
    "Arabic-script result, uncalibrated. SigNet was trained on Latin-script GPDS signatures. "
    "Stroke features can transfer across scripts only in part, and no Arabic decision threshold "
    "is applied here. Treat the distance as a screening signal for a human reviewer, not as "
    "forensic proof and not as a writer-identification result."
)

UNCERTAIN_SCRIPT_NOTE = (
    "No population threshold is applied for this script. The distance is a screening signal "
    "only. Latin-script GPDS training does not supply an error rate for other scripts."
)

SYNTHETIC_NOTE = (
    "These samples are abstract pen-stroke fixtures, not a real person's signature and not Arabic writing."
)

SPREAD_RULE = (
    "Beyond-spread is reported when the nearest Euclidean distance exceeds the largest of "
    "1.10 times the farthest reference-to-reference distance, 1.25 times the mean "
    "reference-to-reference distance, and a small floor. That rule describes the uploaded "
    "references. It is not an equal-error-rate threshold and it is not calibrated on Arabic script."
)

ELA_NOTE = (
    "Error Level Analysis recompresses the image as JPEG at quality 90 and shows the absolute "
    "difference. Edges, texture, and earlier compression all light up. A bright patch is a region "
    "to review, not a finding that the page was edited."
)
