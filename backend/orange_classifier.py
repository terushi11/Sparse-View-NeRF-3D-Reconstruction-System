from typing import Dict, List


SERIOUS_DEFECT_TYPES = {"mold", "rot"}
LARGE_DEFECT_TYPES = {"mold", "rot", "bruise", "lesion"}


def classify_defect_type(defect: Dict) -> str:
    """
    Temporary rule-based defect typing.
    This can be improved later using better thresholds/features.
    """
    area = float(defect.get("area_px", 0))
    severity = float(defect.get("severity", 0))

    if severity >= 70:
        return "rot"
    if severity >= 55:
        return "mold"
    if area >= 4000:
        return "lesion"
    if area >= 1800:
        return "bruise"
    return "speck"


def classify_orange(summary: Dict) -> str:
    defect_count = int(summary.get("defect_count", 0))
    affected_area_pct = float(summary.get("affected_area_pct", 0.0))
    defect_types = set(summary.get("defect_types", []))
    large_defect_count = int(summary.get("large_defect_count", 0))

    if defect_types & SERIOUS_DEFECT_TYPES:
        return "Reject"

    if defect_count > 15 or affected_area_pct > 15.0:
        return "Reject"

    if large_defect_count >= 2:
        return "Processing"

    if defect_count >= 11 or affected_area_pct > 10.0:
        return "Processing"

    if large_defect_count == 1:
        return "Grade B"

    if 7 <= defect_count <= 10 or affected_area_pct > 5.0:
        return "Grade B"

    if 3 <= defect_count <= 6 or affected_area_pct > 3.0:
        return "Grade A"

    return "Premium"