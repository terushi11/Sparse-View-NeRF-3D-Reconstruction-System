from typing import List, Dict


def batch_dir_to_batch_id(batch_name: str) -> str:
    """
    Converts batch_001 -> B1
    batch_012 -> B12
    """
    if batch_name.startswith("batch_"):
        num = batch_name.split("_")[-1].lstrip("0")
        if not num:
            num = "0"
        return f"B{num}"
    return batch_name


def build_orange_slots(batch_id: str, occupied_positions: List[int]) -> List[Dict]:
    """
    Example:
    batch_id='B1', occupied_positions=[1,2,3]
    =>
    [
      {"orange_id": "B1-O1", "marker_position": 1, "status": "occupied"},
      {"orange_id": "B1-O2", "marker_position": 2, "status": "occupied"},
      {"orange_id": "B1-O3", "marker_position": 3, "status": "occupied"},
      {"orange_id": "B1-O4", "marker_position": 4, "status": "empty"},
    ]
    """
    occupied_positions = sorted(set(occupied_positions))
    out = []

    for pos in [1, 2, 3, 4]:
        out.append({
            "orange_id": f"{batch_id}-O{pos}",
            "marker_position": pos,
            "status": "occupied" if pos in occupied_positions else "empty",
        })

    return out