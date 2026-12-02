"""Slot names and fixed preprocessing constants shared by training, serving and the analyses."""

# Class order of the model outputs (alphabetical), as used when the classifiers were trained.
SLOTS = ["CID", "CIE", "ICS", "II", "ILCSD", "ILCSE", "MID",
         "MIE", "MSD", "MSE", "PMID", "PMIE", "PMSD", "PMSE"]

# Chart order: maxilla right to left, then mandible right to left.
MOUNT_ORDER = ["MSD", "PMSD", "ILCSD", "ICS", "ILCSE", "PMSE", "MSE",
               "MID", "PMID", "CID", "II", "CIE", "PMIE", "MIE"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

HEADLINE_BACKBONE = "convnext_tiny"
HEADLINE_RUN = "convnext_tiny__aug"
