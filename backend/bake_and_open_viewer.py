import json
import time
from pathlib import Path

from orange_identity import batch_dir_to_batch_id, build_orange_slots
from orange_grouping import assign_defects_to_oranges_from_id_map, LABEL_VALUES

from capture_and_reconstruct import (
    DATASET_ROOT,
    ensure_dir,
    build_batch_paths,
    find_glb_in_folder,
    bake_texture_with_blender,
    run_defect_pipeline,
    ensure_viewer_running,
    sync_viewer_assets,
    open_viewer,
)

# =====================================================
# SET YOUR RECONSTRUCTION FOLDER PATH HERE
# Example:
# INPUT_RECONSTRUCTION_FOLDER = r"D:\Updated_Thesis 2_Sparse-View NeRF 3D Reconstruction System\backend\oranges_dataset\batch_001\reconstruction"
# =====================================================
INPUT_RECONSTRUCTION_FOLDER = r"D:\Updated_Thesis 2_Sparse-View NeRF 3D Reconstruction System\backend\oranges_dataset\batch_002\reconstruction"

TERMINAL_WIDTH = 68


def line(char: str = "="):
    print(char * TERMINAL_WIDTH)


def title(text: str):
    print()
    line("=")
    print(text.center(TERMINAL_WIDTH))
    line("=")


def section(step: int, text: str):
    print()
    print(f"[{step}] {text}")
    line("-")


def ok(text: str):
    print(f"[OK] {text}")


def info(text: str):
    print(f"[INFO] {text}")


def show_time(label: str, seconds: float):
    print(f"[TIME] {label}: {format_duration(seconds)}")


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    mins, secs = divmod(seconds, 60)
    hrs, mins = divmod(mins, 60)

    if hrs > 0:
        return f"{hrs}h {mins}m {secs}s"
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"


def ask_num_oranges() -> int:
    while True:
        raw = input("Enter number of oranges in this batch (3 or 4): ").strip()
        if raw in {"3", "4"}:
            return int(raw)
        print("Please enter only 3 or 4.")


def process_bake_and_viewer(reconstruction_folder: str) -> None:
    start_time = time.time()

    recon_folder = Path(reconstruction_folder)
    if not recon_folder.exists():
        raise RuntimeError(f"Reconstruction folder does not exist: {recon_folder}")
    if not recon_folder.is_dir():
        raise RuntimeError(f"Input path is not a folder: {recon_folder}")

    # Expected input: .../batch_001/reconstruction
    batch_dir = recon_folder.parent
    ensure_dir(DATASET_ROOT)
    paths = build_batch_paths(batch_dir)

    num_oranges = ask_num_oranges()
    occupied_positions = list(range(1, num_oranges + 1))

    title("BAKING AND VIEWER FROM RECONSTRUCTION")
    print(f"Batch ID      : {batch_dir.name}")
    print(f"Input Folder  : {recon_folder}")
    print(f"Orange Count  : {num_oranges}")

    # -------------------------------------------------
    # Step 1: Locate GLB model
    # -------------------------------------------------
    stage_start = time.time()
    section(1, "Locating reconstructed GLB model")
    glb_path = find_glb_in_folder(str(recon_folder))
    ok("Reconstructed GLB model found.")
    print(f"GLB Model     : {glb_path}")
    show_time("Locate GLB", time.time() - stage_start)

    # -------------------------------------------------
    # Step 2: Bake texture and orange ID map
    # -------------------------------------------------
    stage_start = time.time()
    section(2, "Baking texture and orange identity map")
    texture_path = str(paths["speck_out"] / "baked_texture.png")
    orange_id_map_path = str(paths["speck_out"] / "orange_id_map.png")
    bake_texture_with_blender(glb_path, texture_path, orange_id_map_path, num_oranges)
    ok("Texture and orange identity map baked successfully.")
    print(f"Baked Texture : {texture_path}")
    print(f"ID Map        : {orange_id_map_path}")
    show_time("Bake stage", time.time() - stage_start)

    # -------------------------------------------------
    # Step 3: Run defect detection
    # -------------------------------------------------
    stage_start = time.time()
    section(3, "Running defect detection")
    defect_outputs = run_defect_pipeline(
        texture_path,
        paths["speck_out"],
        orange_id_map_path=orange_id_map_path,
        allowed_labels=LABEL_VALUES[:num_oranges],
    )

    defects_json_path = Path(defect_outputs["defects_json"])
    with open(defects_json_path, "r", encoding="utf-8") as f:
        defects = json.load(f)

    ok(f"Defect detection finished. Found {len(defects)} defect(s).")
    print(f"Defects JSON   : {defects_json_path}")
    show_time("Defect detection", time.time() - stage_start)

    # -------------------------------------------------
    # Step 4: Group defects per orange
    # -------------------------------------------------
    stage_start = time.time()
    section(4, "Grouping defects per orange")

    batch_id = batch_dir_to_batch_id(paths["batch"].name)
    orange_slots = build_orange_slots(batch_id, occupied_positions)

    orange_summary = assign_defects_to_oranges_from_id_map(
        defects=defects,
        batch_id=batch_id,
        occupied_positions=occupied_positions,
        orange_id_map_path=orange_id_map_path,
    )
    orange_summary["orange_slots"] = orange_slots

    oranges_json_path = paths["speck_out"] / "oranges.json"
    with open(oranges_json_path, "w", encoding="utf-8") as f:
        json.dump(orange_summary, f, indent=2)

    with open(defects_json_path, "w", encoding="utf-8") as f:
        json.dump(defects, f, indent=2)

    ok("Per-orange summary created successfully.")
    print(f"Oranges JSON   : {oranges_json_path}")
    show_time("Orange grouping", time.time() - stage_start)

    # -------------------------------------------------
    # Step 5: Load results into viewer
    # -------------------------------------------------
    stage_start = time.time()
    section(5, "Loading results into viewer")
    ensure_viewer_running()
    sync_viewer_assets(glb_path, str(defects_json_path), str(oranges_json_path))
    open_viewer()
    ok("Viewer updated and opened successfully.")
    show_time("Viewer load", time.time() - stage_start)

    # -------------------------------------------------
    # Final summary
    # -------------------------------------------------
    total_time = time.time() - start_time
    title("BAKING AND VIEWER FINISHED")
    print(f"Batch ID      : {batch_dir.name}")
    print(f"Input Folder  : {recon_folder}")
    print(f"Orange Count  : {num_oranges}")
    print(f"GLB Model     : {glb_path}")
    print(f"Baked Texture : {texture_path}")
    print(f"ID Map        : {orange_id_map_path}")
    print(f"Defects JSON  : {defects_json_path}")
    print(f"Oranges JSON  : {oranges_json_path}")
    show_time("Total pipeline", total_time)


if __name__ == "__main__":
    process_bake_and_viewer(INPUT_RECONSTRUCTION_FOLDER)
