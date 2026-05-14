from typing import Dict, List
import cv2
import numpy as np
from orange_classifier import classify_defect_type, classify_orange


LABEL_VALUES = [60, 120, 180, 240]

def _search_nearest_label_in_radius(id_map, cx: int, cy: int, allowed_labels, radius=60, tol=20):
    h, w = id_map.shape[:2]
    x1 = max(0, cx - radius)
    y1 = max(0, cy - radius)
    x2 = min(w, cx + radius + 1)
    y2 = min(h, cy + radius + 1)

    roi = id_map[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    roi16 = roi.astype(np.int16)
    counts = {}
    for label in allowed_labels:
        counts[label] = int(np.count_nonzero(np.abs(roi16 - int(label)) <= tol))

    best_label = max(counts, key=counts.get)
    if counts[best_label] <= 0:
        return None
    return best_label

def _valid_precomputed_label(defect: Dict, allowed_labels: List[int]):
    label = defect.get("matched_label", None)
    if label is None:
        return None
    try:
        label = int(label)
    except Exception:
        return None
    return label if label in allowed_labels else None

def _label_from_centroid_patch(id_map, centroid_px, allowed_labels, patch_radius=8, tol=20):
    cx, cy = centroid_px
    H, W = id_map.shape[:2]

    cx = int(round(cx))
    cy = int(round(cy))

    x1 = max(0, cx - patch_radius)
    y1 = max(0, cy - patch_radius)
    x2 = min(W, cx + patch_radius + 1)
    y2 = min(H, cy + patch_radius + 1)

    if x2 <= x1 or y2 <= y1:
        raw_label = _sample_label(id_map, cx, cy)
        if raw_label is None:
            return None
        return _nearest_label(raw_label, allowed_labels)

    roi = id_map[y1:y2, x1:x2]
    if roi.size == 0:
        raw_label = _sample_label(id_map, cx, cy)
        if raw_label is None:
            return None
        return _nearest_label(raw_label, allowed_labels)

    roi16 = roi.astype(np.int16)
    counts = {}

    for label in allowed_labels:
        counts[label] = int(np.count_nonzero(np.abs(roi16 - int(label)) <= tol))

    best_label = max(counts, key=counts.get)

    if counts[best_label] == 0:
        raw_label = _sample_label(id_map, cx, cy)
        if raw_label is None:
            return None
        return _nearest_label(raw_label, allowed_labels)

    return best_label

def _nearest_label(value: int, allowed: List[int]) -> int:
    return min(allowed, key=lambda x: abs(int(value) - int(x)))


def _sample_label(id_map, x: int, y: int):
    h, w = id_map.shape[:2]
    x = max(0, min(w - 1, int(round(x))))
    y = max(0, min(h - 1, int(round(y))))
    value = int(id_map[y, x])
    if value <= 5:
        return None
    return value


def _build_empty_orange(batch_id: str, pos: int) -> Dict:
    return {
        "orange_id": f"{batch_id}-O{pos}",
        "marker_position": pos,
        "defect_count": 0,
        "affected_area_px": 0,
        "affected_area_pct": 0.0,
        "defect_types": [],
        "large_defect_count": 0,
        "max_severity": 0.0,
        "defects": [],
        "summary_source": "backend",
        "grouping_method": "orange_id_map",
        "classification": "Premium",
    }


def assign_defects_to_oranges_from_id_map(
    defects: List[Dict],
    batch_id: str,
    occupied_positions: List[int],
    orange_id_map_path: str,
) -> Dict:
    occupied_positions = sorted(set(occupied_positions))

    result = {
        "batch_id": batch_id,
        "oranges": [_build_empty_orange(batch_id, pos) for pos in occupied_positions],
    }

    if not defects:
        return result

    id_map = cv2.imread(orange_id_map_path, cv2.IMREAD_GRAYSCALE)
    if id_map is None:
        raise RuntimeError(f"Could not read orange identity map: {orange_id_map_path}")

    if len(occupied_positions) > len(LABEL_VALUES):
        raise RuntimeError("Too many occupied positions for current LABEL_VALUES setup.")

    label_to_position = {
        LABEL_VALUES[i]: occupied_positions[i]
        for i in range(len(occupied_positions))
    }

    allowed_labels = list(label_to_position.keys())
    orange_lookup = {o["marker_position"]: o for o in result["oranges"]}

    for defect in defects:
        defect_type = classify_defect_type(defect)
        defect["defect_type"] = defect_type

        centroid_px = defect.get("centroid_px", [0, 0])

        matched_label = _valid_precomputed_label(defect, allowed_labels)
        source = "component_overlap"

        if matched_label is None:
            matched_label = _label_from_centroid_patch(
                id_map=id_map,
                centroid_px=centroid_px,
                allowed_labels=allowed_labels,
                patch_radius=8,
                tol=20,
            )
            source = "centroid_patch_fallback"

        if matched_label is None:
            cx = int(round(centroid_px[0]))
            cy = int(round(centroid_px[1]))
            matched_label = _search_nearest_label_in_radius(
                id_map=id_map,
                cx=cx,
                cy=cy,
                allowed_labels=allowed_labels,
                radius=60,
                tol=20,
            )
            source = "radius_search_fallback"

        if matched_label is None:
            continue

        marker_position = label_to_position[matched_label]

        target_orange = orange_lookup[marker_position]

        defect["orange_id"] = target_orange["orange_id"]
        defect["marker_position"] = target_orange["marker_position"]

        target_orange["defects"].append(defect)
        target_orange["defect_types"].append(defect_type)
        target_orange["defect_count"] += 1
        target_orange["affected_area_px"] += int(defect.get("area_px", 0))
        target_orange["max_severity"] = max(
            target_orange["max_severity"],
            float(defect.get("severity", 0.0))
        )

        if defect_type in {"mold", "rot", "bruise", "lesion"}:
            target_orange["large_defect_count"] += 1

    for orange in result["oranges"]:
        if orange["defects"]:
            img_size = orange["defects"][0].get("img_size", [2048, 2048])
        else:
            img_size = [2048, 2048]

        total_surface_px = float(img_size[0] * img_size[1])
        orange["affected_area_pct"] = round(
            (orange["affected_area_px"] / total_surface_px) * 100.0,
            2
        )
        orange["defect_types"] = sorted(set(orange["defect_types"]))
        orange["classification"] = classify_orange(orange)

    return result
