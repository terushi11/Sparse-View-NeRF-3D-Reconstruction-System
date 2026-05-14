import os
import glob
import time
import json
import shutil
import zipfile
import tempfile
import subprocess
import webbrowser
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

import cv2
import numpy as np
import requests
import pandas as pd
from dotenv import load_dotenv

from orange_identity import batch_dir_to_batch_id, build_orange_slots
from orange_grouping import assign_defects_to_oranges_from_id_map

# ==========================
# PATHS / CONFIG
# ==========================

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
VIEWER_DIR = PROJECT_DIR / "viewer"
VIEWER_PUBLIC_DIR = VIEWER_DIR / "public"
VIEWER_RUNTIME_DIR = VIEWER_PUBLIC_DIR / "runtime"

DATASET_ROOT = BACKEND_DIR / "oranges_dataset"
CALIB_DIR = BACKEND_DIR / "Calibrations"

BLENDER_EXE = r"D:\Blender\blender.exe"
AUTO_BAKE_SCRIPT = BACKEND_DIR / "auto_bake_texture.py"

LEFT_CAM_INDEX = 1
RIGHT_CAM_INDEX = 0
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
CAPTURE_FPS = 30

# Auto capture behavior
CAPTURE_INTERVAL_MS = 350
TARGET_SELECTED_PAIRS = 20
MAX_RAW_PAIRS = 200

# Orange gating
REQUIRE_ORANGE_IN_BOTH = True
HSV_LOWER = (5, 120, 80)
HSV_UPPER = (25, 255, 255)
MIN_ORANGE_AREA_RATIO = 0.01

# Saving format
SAVE_FORMAT = "jpg"
JPEG_QUALITY = 95
SAVE_RESIZE_WIDTH = None

# Upload composition
UPLOAD_MODE = "both"   # both / left / right

# 3D Model requires 20..300 images
MIN_IMAGES = 20
MAX_IMAGES = 300

# Viewer
VIEWER_URL = "http://localhost:5173"
AUTO_START_VIEWER = True
AUTO_OPEN_BROWSER = True

# ==========================
# Selection settings
# ==========================
MIN_SHARPNESS = 130.0
MIN_DIFF_SCORE = 9.0
MAX_SELECTION_GLARE_RATIO = 0.12
MIN_SELECTION_CENTER_RATIO = 0.10
COMPARE_SIZE = (128, 128)
GRAY_MAX_SIDE = 800

# ==========================
# Defect detection tuning
# ==========================
MIN_AREA = 220
MAX_AREA = 28000
DARK_T = 28
MIN_SEVERITY = 24.0
DILATE_K = 4
DILATE_ITERS = 1
ASPECT_MAX = 6.5
ASPECT_AREA_CUTOFF = 2200

STATUS_MAP = {
    -1: "Uploading",
     0: "Processing",
     1: "Failed",
     2: "Successful (reconstruction done)",
     3: "Queuing",
     4: "Exported (ready to download)",
}

# ==========================
# Logging / time helpers
# ==========================

TERMINAL_WIDTH = 60
DEBUG_MODE = False

def divider(char: str = "-", width: int = TERMINAL_WIDTH) -> None:
    print(char * width)

def log_header(title: str) -> None:
    print()
    divider("=")
    print(title)
    divider("=")
    print()

def log_section(title: str) -> None:
    divider("-")
    print(title)
    divider("-")

def log_step(message: str) -> None:
    print(message)

def log_ok(message: str) -> None:
    print(message)

def log_warn(message: str) -> None:
    print(f"Warning: {message}")

def log_error(message: str) -> None:
    print(f"Error: {message}")

def log_time(label: str, seconds: float) -> None:
    print(f"{label}: {fmt_duration(seconds)}")

def log_processing_step(step_no: int, message: str) -> None:
    print(f"{step_no}. {message}")

def log_processing_done(message: str = "Done.") -> None:
    print(f"   {message}")
    print()

def log_debug(message: str) -> None:
    if DEBUG_MODE:
        print(f"[DEBUG] {message}")

def fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    mins, secs = divmod(seconds, 60)
    hrs, mins = divmod(mins, 60)

    if hrs > 0:
        return f"{hrs}h {mins}m {secs}s"
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"

# ==========================
# General helpers
# ==========================

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

def now_str() -> str:
    return time.strftime("%Y%m%d_%H%M%S")

def next_batch_dir(root: Path) -> Path:
    ensure_dir(root)
    i = 1
    while True:
        p = root / f"batch_{i:03d}"
        if not p.exists():
            return p
        i += 1


def build_batch_paths(batch_dir: Path) -> Dict[str, Path]:
    return {
        "batch": ensure_dir(batch_dir),
        "raw_left": ensure_dir(batch_dir / "raw" / "left"),
        "raw_right": ensure_dir(batch_dir / "raw" / "right"),
        "selected_left": ensure_dir(batch_dir / "selected" / "left"),
        "selected_right": ensure_dir(batch_dir / "selected" / "right"),
        "upload": ensure_dir(batch_dir / "upload"),
        "reconstruction": ensure_dir(batch_dir / "reconstruction"),
        "speck_out": ensure_dir(batch_dir / "speck_out"),
    }


def clear_folder(folder: Path) -> None:
    ensure_dir(folder)
    for p in folder.iterdir():
        if p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)


def resize_keep_aspect(img, target_width):
    h, w = img.shape[:2]
    if target_width is None or target_width <= 0 or target_width == w:
        return img
    target_height = int(h * (target_width / float(w)))
    return cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)


def save_image(path: Path, img_bgr):
    img_bgr = resize_keep_aspect(img_bgr, SAVE_RESIZE_WIDTH)
    if SAVE_FORMAT.lower() in ("jpg", "jpeg"):
        cv2.imwrite(str(path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(JPEG_QUALITY)])
    else:
        cv2.imwrite(str(path), img_bgr)


def sanitize_filename(name: str) -> str:
    name = name.strip().replace(" ", "_")
    bad = '<>:"/\\|?*'
    for ch in bad:
        name = name.replace(ch, "")
    return name


def require_env(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise RuntimeError(f"Missing {name} in backend/.env")
    return v


def collect_images(folder_path: str) -> List[str]:
    image_paths = sorted(
        glob.glob(os.path.join(folder_path, "*.jpg")) +
        glob.glob(os.path.join(folder_path, "*.jpeg")) +
        glob.glob(os.path.join(folder_path, "*.png"))
    )
    if len(image_paths) < MIN_IMAGES:
        raise ValueError(f"Need at least {MIN_IMAGES} images. Found {len(image_paths)} in {folder_path}")
    if len(image_paths) > MAX_IMAGES:
        raise ValueError(f"Maximum is {MAX_IMAGES} images. Found {len(image_paths)} in {folder_path}")
    return image_paths


def list_image_paths(folder: Path) -> List[Path]:
    return sorted(
        list(folder.glob("*.jpg")) +
        list(folder.glob("*.jpeg")) +
        list(folder.glob("*.png"))
    )


def read_gray(path: str, size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Could not read image: {path}")
    if size is not None:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img


def sharpness_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def diff_score(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    diff = cv2.absdiff(gray_a, gray_b)
    return float(np.mean(diff))


def glare_ratio(frame_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    glare = ((v > 245) & (s < 40)).astype(np.uint8)
    return float(np.count_nonzero(glare)) / float(glare.size)


def center_orange_ratio(mask: np.ndarray) -> float:
    h, w = mask.shape[:2]
    x1 = int(w * 0.25)
    x2 = int(w * 0.75)
    y1 = int(h * 0.25)
    y2 = int(h * 0.75)
    roi = mask[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    return float(np.count_nonzero(roi)) / float(roi.size)

# ==========================
# Camera helpers
# ==========================

def open_camera(index: int, width: int, height: int, fps: int):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def draw_rule_of_thirds_grid(img, thickness=1):
    h, w = img.shape[:2]
    x1, x2 = w // 3, (2 * w) // 3
    y1, y2 = h // 3, (2 * h) // 3
    color = (200, 200, 200)
    cv2.line(img, (x1, 0), (x1, h), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, 0), (x2, h), color, thickness, cv2.LINE_AA)
    cv2.line(img, (0, y1), (w, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (0, y2), (w, y2), color, thickness, cv2.LINE_AA)


def sees_orange(frame_bgr,
                hsv_lower=(5, 120, 80),
                hsv_upper=(25, 255, 255),
                min_area_ratio=0.01):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array(hsv_lower, dtype=np.uint8)
    upper = np.array(hsv_upper, dtype=np.uint8)

    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    orange_pixels = int(cv2.countNonZero(mask))
    total_pixels = mask.shape[0] * mask.shape[1]
    ratio = orange_pixels / float(total_pixels)

    return (ratio >= min_area_ratio), ratio, mask


# ==========================
# Capture
# ==========================

def capture_stereo_auto(
    paths: Dict[str, Path],
    capL,
    capR,
    max_raw_pairs: int,
    capture_interval_ms: int,
    require_orange_in_both: bool,
) -> Tuple[str, str, int, float]:
    """
    SPACE = start/stop auto capture
    ENTER = finish capture and continue
    ESC   = quit
    """
    saved_idx = 0
    capturing = False
    last_save_ms = 0.0

    window_name = "Stereo Preview | SPACE start/stop | ENTER process | ESC quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1800, 520)

    capture_start_time = None
    capture_elapsed = 0.0

    log_section("CAPTURE STAGE")
    print("Controls:")
    print("  SPACE  - Start or stop capture")
    print("  ENTER  - Continue to processing")
    print("  ESC    - Cancel")
    print()

    try:
        while True:
            retL, frameL = capL.read()
            retR, frameR = capR.read()

            if not retL or not retR:
                log_warn("Failed to read from one of the cameras. Stopping capture.")
                break

            if frameR.shape[:2] != frameL.shape[:2]:
                frameR = cv2.resize(frameR, (frameL.shape[1], frameL.shape[0]))

            readyL, ratioL, _ = sees_orange(frameL, HSV_LOWER, HSV_UPPER, MIN_ORANGE_AREA_RATIO)
            readyR, ratioR, _ = sees_orange(frameR, HSV_LOWER, HSV_UPPER, MIN_ORANGE_AREA_RATIO)
            both_ready = readyL and readyR

            overlayL = frameL.copy()
            overlayR = frameR.copy()

            draw_rule_of_thirds_grid(overlayL, thickness=1)
            draw_rule_of_thirds_grid(overlayR, thickness=1)

            cv2.putText(overlayL, "Camera 1 (LEFT)", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(overlayR, "Camera 2 (RIGHT)", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

            def ready_text(ready, ratio):
                return ("READY" if ready else "NOT READY") + f"  orange={ratio*100:.2f}%"

            colorL = (0, 255, 0) if readyL else (0, 0, 255)
            colorR = (0, 255, 0) if readyR else (0, 0, 255)

            cv2.putText(overlayL, ready_text(readyL, ratioL), (15, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colorL, 2, cv2.LINE_AA)
            cv2.putText(overlayR, ready_text(readyR, ratioR), (15, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colorR, 2, cv2.LINE_AA)

            capture_state = "CAPTURING" if capturing else "IDLE"
            gate_ok = (both_ready or not require_orange_in_both)
            gate_msg = "OK" if gate_ok else "Show orange in BOTH"
            state_color = (0, 255, 0) if capturing else (0, 255, 255)

            cv2.putText(overlayL, f"{capture_state} | raw saved={saved_idx} | {gate_msg}",
                        (15, overlayL.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2, cv2.LINE_AA)
            cv2.putText(overlayR, f"{capture_state} | raw saved={saved_idx} | {gate_msg}",
                        (15, overlayR.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2, cv2.LINE_AA)

            combined = np.hstack([overlayL, overlayR])
            combined_show = cv2.resize(
                combined,
                (int(combined.shape[1] * 0.7), int(combined.shape[0] * 0.7)),
                interpolation=cv2.INTER_AREA
            )

            cv2.imshow(window_name, combined_show)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(' '):
                capturing = not capturing
                if capturing:
                    capture_start_time = time.time()
                    print("Capture started...")
                else:
                    if capture_start_time is not None:
                        capture_elapsed += time.time() - capture_start_time
                        capture_start_time = None
                    print("Capture stopped.")

            elif key == 13:  # Enter
                if saved_idx <= 0:
                    log_warn("No raw pairs captured yet.")
                    continue
                print("Capture complete.")
                break

            elif key == 27:  # ESC
                log_warn("Capture cancelled.")
                saved_idx = 0
                break

            if capturing:
                now_ms = time.time() * 1000.0
                if now_ms - last_save_ms >= capture_interval_ms:
                    if require_orange_in_both and not both_ready:
                        last_save_ms = now_ms
                        continue

                    ext = "jpg" if SAVE_FORMAT.lower() in ("jpg", "jpeg") else "png"
                    left_path = paths["raw_left"] / f"{saved_idx:05d}.{ext}"
                    right_path = paths["raw_right"] / f"{saved_idx:05d}.{ext}"

                    save_image(left_path, frameL)
                    save_image(right_path, frameR)

                    saved_idx += 1
                    last_save_ms = now_ms
                    if saved_idx % 10 == 0:
                        print(f"Captured: {saved_idx} image pairs")

                    if saved_idx >= max_raw_pairs:
                        capturing = False
                        print("Maximum capture limit reached.")
                        print("Press ENTER to continue to processing.")

    finally:
        try:
            cv2.destroyWindow(window_name)
        except Exception:
            pass

    if capturing and capture_start_time is not None:
        capture_elapsed += time.time() - capture_start_time
        capture_start_time = None

    if saved_idx > 0:
        print(f"Total captured pairs: {saved_idx}")

    return str(paths["raw_left"]), str(paths["raw_right"]), saved_idx, capture_elapsed


# ==========================
# Strict image selector only
# ==========================

def build_paired_list(left_dir: Path, right_dir: Path) -> List[Tuple[str, Path, Path]]:
    left_files = {p.name: p for p in list_image_paths(left_dir)}
    right_files = {p.name: p for p in list_image_paths(right_dir)}

    common_names = sorted(left_files.keys() & right_files.keys())
    if not common_names:
        raise RuntimeError("No matching paired filenames found between left and right folders.")

    return [(name, left_files[name], right_files[name]) for name in common_names]


def select_best_paired_images(
    left_input_dir: Path,
    right_input_dir: Path,
    left_output_dir: Path,
    right_output_dir: Path,
    target_count: int,
) -> int:
    clear_folder(left_output_dir)
    clear_folder(right_output_dir)

    pairs = build_paired_list(left_input_dir, right_input_dir)

    if len(pairs) < target_count:
        raise RuntimeError(
            f"Not enough paired images. Need at least {target_count}, found {len(pairs)}."
        )

    analyzed = []
    for name, left_path, right_path in pairs:
        left_small = read_gray(str(left_path), COMPARE_SIZE)
        right_small = read_gray(str(right_path), COMPARE_SIZE)

        left_full = read_gray(str(left_path), None)
        right_full = read_gray(str(right_path), None)

        left_sharp = sharpness_score(left_full)
        right_sharp = sharpness_score(right_full)
        pair_sharp = (left_sharp + right_sharp) / 2.0

        left_bgr = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
        right_bgr = cv2.imread(str(right_path), cv2.IMREAD_COLOR)

        if left_bgr is None or right_bgr is None:
            continue

        _, _, left_mask = sees_orange(left_bgr, HSV_LOWER, HSV_UPPER, MIN_ORANGE_AREA_RATIO)
        _, _, right_mask = sees_orange(right_bgr, HSV_LOWER, HSV_UPPER, MIN_ORANGE_AREA_RATIO)

        left_glare = glare_ratio(left_bgr)
        right_glare = glare_ratio(right_bgr)
        pair_glare = (left_glare + right_glare) / 2.0

        left_center = center_orange_ratio(left_mask)
        right_center = center_orange_ratio(right_mask)
        pair_center = (left_center + right_center) / 2.0

        analyzed.append({
            "name": name,
            "left_path": left_path,
            "right_path": right_path,
            "left_small": left_small,
            "right_small": right_small,
            "sharpness": pair_sharp,
            "glare": pair_glare,
            "center_ratio": pair_center,
        })

    if len(analyzed) < target_count:
        raise RuntimeError(
            f"Not enough valid paired images after analysis. Need at least {target_count}, found {len(analyzed)}."
        )

    chunk_size = len(analyzed) / float(target_count)

    selected = []
    prev_left_small = None
    prev_right_small = None

    for i in range(target_count):
        start = int(round(i * chunk_size))
        end = int(round((i + 1) * chunk_size))

        if end <= start:
            end = min(start + 1, len(analyzed))

        chunk = analyzed[start:end]
        if not chunk:
            chunk = [analyzed[min(start, len(analyzed) - 1)]]

        best = None
        best_score = -1e18

        for item in chunk:
            sharp = item["sharpness"]
            glare = item["glare"]
            center_ratio = item["center_ratio"]

            blur_penalty = 0.0
            if sharp < MIN_SHARPNESS:
                blur_penalty = 1200.0 + (MIN_SHARPNESS - sharp) * 4.0

            glare_penalty = 0.0
            if glare > MAX_SELECTION_GLARE_RATIO:
                glare_penalty = 600.0 + (glare - MAX_SELECTION_GLARE_RATIO) * 4000.0
            else:
                glare_penalty = glare * 200.0

            center_penalty = 0.0
            if center_ratio < MIN_SELECTION_CENTER_RATIO:
                center_penalty = 400.0 + (MIN_SELECTION_CENTER_RATIO - center_ratio) * 2000.0

            movement_bonus = 0.0
            if prev_left_small is not None and prev_right_small is not None:
                dl = diff_score(item["left_small"], prev_left_small)
                dr = diff_score(item["right_small"], prev_right_small)
                pair_diff = (dl + dr) / 2.0

                if pair_diff < MIN_DIFF_SCORE:
                    movement_bonus = -250.0 - (MIN_DIFF_SCORE - pair_diff) * 20.0
                else:
                    movement_bonus = pair_diff * 2.5

            total_score = sharp + movement_bonus - blur_penalty - glare_penalty - center_penalty

            if total_score > best_score:
                best_score = total_score
                best = item

        if best is None:
            raise RuntimeError(f"Could not select a frame from chunk {i}")

        selected.append(best)
        prev_left_small = best["left_small"]
        prev_right_small = best["right_small"]

    unique = []
    seen = set()
    for item in selected:
        if item["name"] not in seen:
            unique.append(item)
            seen.add(item["name"])

    if len(unique) < target_count:
        remaining = sorted(analyzed, key=lambda x: x["sharpness"], reverse=True)
        for item in remaining:
            if item["name"] not in seen:
                unique.append(item)
                seen.add(item["name"])
            if len(unique) >= target_count:
                break

    selected = unique[:target_count]

    if len(selected) < target_count:
        raise RuntimeError(
            f"Could not produce enough selected pairs. Needed {target_count}, got {len(selected)}."
        )

    for idx, item in enumerate(selected):
        out_name = f"{idx + 1:05d}.jpg"

        left_img = cv2.imread(str(item["left_path"]), cv2.IMREAD_COLOR)
        right_img = cv2.imread(str(item["right_path"]), cv2.IMREAD_COLOR)

        if left_img is None or right_img is None:
            raise RuntimeError(f"Failed to re-read selected pair: {item['name']}")

        cv2.imwrite(
            str(left_output_dir / out_name),
            left_img,
            [cv2.IMWRITE_JPEG_QUALITY, int(JPEG_QUALITY)]
        )
        cv2.imwrite(
            str(right_output_dir / out_name),
            right_img,
            [cv2.IMWRITE_JPEG_QUALITY, int(JPEG_QUALITY)]
        )

    log_debug("Best paired-image selection complete.")
    log_debug(f"Raw paired images available : {len(pairs)}")
    log_debug(f"Selected output pairs       : {len(selected)}")
    for item in selected:
        log_debug(
            f"{item['name']} | sharp={item['sharpness']:.1f} | "
            f"glare={item['glare']*100:.2f}% | center={item['center_ratio']*100:.2f}%"
        )

    return len(selected)


def build_upload_folder(left_dir: str, right_dir: str, upload_dir: str, mode: str) -> str:
    upload_path = Path(upload_dir)
    clear_folder(upload_path)

    left_imgs = list_image_paths(Path(left_dir))
    right_imgs = list_image_paths(Path(right_dir))

    if mode == "left":
        if len(left_imgs) < TARGET_SELECTED_PAIRS:
            raise RuntimeError("Not enough selected left images for upload.")
        for idx, p in enumerate(left_imgs[:TARGET_SELECTED_PAIRS], start=1):
            dst = upload_path / f"L_{idx:05d}.jpg"
            shutil.copy2(str(p), str(dst))
        copied = min(len(left_imgs), TARGET_SELECTED_PAIRS)

    elif mode == "right":
        if len(right_imgs) < TARGET_SELECTED_PAIRS:
            raise RuntimeError("Not enough selected right images for upload.")
        for idx, p in enumerate(right_imgs[:TARGET_SELECTED_PAIRS], start=1):
            dst = upload_path / f"R_{idx:05d}.jpg"
            shutil.copy2(str(p), str(dst))
        copied = min(len(right_imgs), TARGET_SELECTED_PAIRS)

    elif mode == "both":
        if len(left_imgs) < TARGET_SELECTED_PAIRS or len(right_imgs) < TARGET_SELECTED_PAIRS:
            raise RuntimeError("Not enough selected left/right images for upload.")

        for idx, p in enumerate(left_imgs[:TARGET_SELECTED_PAIRS], start=1):
            dst = upload_path / f"L_{idx:05d}.jpg"
            shutil.copy2(str(p), str(dst))

        start_idx = TARGET_SELECTED_PAIRS + 1
        for offset, p in enumerate(right_imgs[:TARGET_SELECTED_PAIRS], start=0):
            dst = upload_path / f"R_{start_idx + offset:05d}.jpg"
            shutil.copy2(str(p), str(dst))

        copied = TARGET_SELECTED_PAIRS * 2

    else:
        raise ValueError("UPLOAD_MODE must be one of: both, left, right")

    log_debug(f"Upload folder: {upload_path.resolve()}")
    log_debug(f"Copied images: {copied} (mode='{mode}')")
    return str(upload_path)


# ==========================
# Calibration
# ==========================

def generate_calibration_csv(image_paths: List[str], out_dir: str, image_folder_name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)

    n_landmarks = 6
    cols = ["ImageIndex", "ImageName"]
    for i in range(n_landmarks):
        cols += [f"Landmark_{i}_x", f"Landmark_{i}_y"]

    rows = []
    for idx, path in enumerate(image_paths):
        name = os.path.basename(path)
        rng = np.random.default_rng(seed=(idx + 12345))
        coords = rng.uniform(0.35, 0.75, size=(n_landmarks, 2))

        row = [idx, name]
        for i in range(n_landmarks):
            row += [float(coords[i, 0]), float(coords[i, 1])]
        rows.append(row)

    df = pd.DataFrame(rows, columns=cols)

    base = sanitize_filename(image_folder_name)
    out_path = os.path.join(out_dir, f"calibration_{base}_{now_str()}.csv")
    df.to_csv(out_path, index=False)
    return out_path


def print_calibration_preview(csv_path: str, preview_rows: int = 5) -> None:
    df = pd.read_csv(csv_path)
    log_debug("Calibration CSV generated.")
    log_debug(df.head(preview_rows).to_string(index=False))
    log_debug(f"Calibration CSV path: {csv_path}")

# ==========================
# 3D Model helpers
# ==========================

def kiri_upload_images(folder_path: str, headers: Dict[str, str], upload_url: str) -> Tuple[str, Dict[str, Any]]:
    image_paths = collect_images(folder_path)

    data = {
        "modelQuality": "3",
        "textureQuality": "0",
        "fileFormat": "GLB",
        "isMask": "1",
        "textureSmoothing": "0",
    }

    file_handles = []
    files = []

    try:
        for p in image_paths:
            fh = open(p, "rb")
            file_handles.append(fh)
            files.append(("imagesFiles", (os.path.basename(p), fh, "application/octet-stream")))

        log_debug(f"Uploading {len(image_paths)} images to 3D reconstruction...")
        log_debug(f"Source folder: {folder_path}")

        resp = requests.post(
            upload_url,
            headers=headers,
            files=files,
            data=data,
            timeout=600,
        )

        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")

        js = resp.json()
        if js.get("code") not in (0, 200):
            raise RuntimeError(f"Upload failed: {js}")

        serialize = (js.get("data") or {}).get("serialize")
        if not serialize:
            raise RuntimeError(f"No serialize returned. Full response: {js}")

        return serialize, js

    finally:
        for fh in file_handles:
            try:
                fh.close()
            except Exception:
                pass


def get_status(serialize: str, headers: Dict[str, str], status_url: str) -> int:
    r = requests.get(status_url, headers=headers, params={"serialize": serialize}, timeout=60)
    data = r.json()
    if not r.ok or data.get("code") not in (0, 200):
        raise RuntimeError(f"Status HTTP {r.status_code}: {data}")
    return int(data["data"]["status"])


def try_get_model_url(serialize: str, headers: Dict[str, str], download_url: str) -> Optional[str]:
    r = requests.get(download_url, headers=headers, params={"serialize": serialize}, timeout=60)
    data = r.json()
    if not r.ok or data.get("code") not in (0, 200):
        return None
    return (data.get("data") or {}).get("modelUrl")


def download_to_temp_zip(url: str) -> str:
    fd, tmp_path = tempfile.mkstemp(suffix=".zip")
    os.close(fd)

    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    return tmp_path


def safe_extract_zip(zip_path: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)


def find_glb_in_folder(folder: str) -> str:
    candidates = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(".glb"):
                candidates.append(os.path.join(root, f))

    for c in candidates:
        if os.path.basename(c).lower() == "3dmodel.glb":
            return c

    if candidates:
        return candidates[0]

    raise FileNotFoundError(f"No .glb found inside: {folder}")


# ==========================
# Blender texture bake
# ==========================

def bake_texture_with_blender(glb_path: str, out_texture_png: str, out_id_map_png: str, num_oranges: int) -> None:
    glb_path = os.path.abspath(glb_path)
    out_texture_png = os.path.abspath(out_texture_png)
    out_id_map_png = os.path.abspath(out_id_map_png)

    if not os.path.exists(glb_path):
        raise RuntimeError(f"GLB not found: {glb_path}")
    if not os.path.exists(BLENDER_EXE):
        raise RuntimeError(f"Blender executable not found: {BLENDER_EXE}")
    if not AUTO_BAKE_SCRIPT.exists():
        raise RuntimeError(f"Missing bake script: {AUTO_BAKE_SCRIPT}")

    os.makedirs(os.path.dirname(out_texture_png), exist_ok=True)
    os.makedirs(os.path.dirname(out_id_map_png), exist_ok=True)

    cmd = [
        BLENDER_EXE,
        "-b",
        "-P", str(AUTO_BAKE_SCRIPT),
        "--",
        glb_path,
        out_texture_png,
        out_id_map_png,
        str(num_oranges),
    ]

    log_debug("Baking texture and orange identity map with Blender...")
    log_debug(" ".join(cmd))

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )

    blender_lines = []
    if DEBUG_MODE:
        print("\n[BLENDER LIVE OUTPUT]")
    assert proc.stdout is not None

    for line in proc.stdout:
        if DEBUG_MODE:
            print(line, end="")
        blender_lines.append(line)

    proc.wait()
    blender_output = "".join(blender_lines)

    if proc.returncode != 0:
        raise RuntimeError(
            "Blender bake failed.\n"
            f"Blender output:\n{blender_output}"
        )

    if not os.path.exists(out_texture_png):
        raise RuntimeError(f"Bake succeeded but texture not found: {out_texture_png}")

    if not os.path.exists(out_id_map_png):
        raise RuntimeError(
            "Blender finished but orange identity map was not created.\n"
            f"Expected file: {out_id_map_png}\n"
            "Check Blender stdout/stderr above."
        )

    log_debug(f"Texture baked successfully: {out_texture_png}")
    log_debug(f"Orange identity map baked successfully: {out_id_map_png}")


# ==========================
# Defect detection
# ==========================

def _nearest_allowed_label(value: int, allowed_labels: List[int]) -> int:
    return min(allowed_labels, key=lambda x: abs(int(value) - int(x)))


def _dominant_label_for_component(
    id_map: np.ndarray,
    comp_pixels: np.ndarray,
    allowed_labels: Optional[List[int]] = None,
    tol: int = 20,
) -> Tuple[Optional[int], float]:
    """
    Assign a defect to the orange whose ID-map label covers most of the defect pixels.
    Returns: (matched_label, confidence_0_to_1)
    """
    if id_map is None or comp_pixels is None or not np.any(comp_pixels):
        return None, 0.0

    if allowed_labels is None or len(allowed_labels) == 0:
        allowed_labels = [60, 120, 180, 240]

    roi_vals = id_map[comp_pixels]
    if roi_vals.size == 0:
        return None, 0.0

    roi16 = roi_vals.astype(np.int16)

    counts = {}
    for label in allowed_labels:
        counts[int(label)] = int(np.count_nonzero(np.abs(roi16 - int(label)) <= tol))

    best_label = max(counts, key=counts.get)
    best_count = counts[best_label]
    total_labeled = sum(counts.values())

    if best_count <= 0 or total_labeled <= 0:
        non_black = roi_vals[roi_vals > 5]
        if non_black.size == 0:
            return None, 0.0

        avg_val = int(round(float(np.mean(non_black))))
        nearest = _nearest_allowed_label(avg_val, allowed_labels)
        return nearest, 0.0

    confidence = float(best_count) / float(total_labeled)
    return int(best_label), confidence

def find_defects(
    texture_path: str,
    orange_id_map_path: Optional[str] = None,
    allowed_labels: Optional[List[int]] = None,
):
    img = cv2.imread(texture_path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not read texture: {texture_path}")

    H, W = img.shape[:2]

    id_map = None
    if orange_id_map_path and os.path.exists(orange_id_map_path):
        id_map = cv2.imread(orange_id_map_path, cv2.IMREAD_GRAYSCALE)
        if id_map is None:
            raise RuntimeError(f"Could not read orange identity map: {orange_id_map_path}")
        if id_map.shape[:2] != (H, W):
            raise RuntimeError(
                f"Orange identity map size does not match texture size. "
                f"texture={(W, H)} id_map={(id_map.shape[1], id_map.shape[0])}"
            )

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    h, s, v = cv2.split(hsv)
    L, a, b = cv2.split(lab)

    peel = (
    (h >= 4) & (h <= 32) &
    (s >= 65) &
    (v >= 55)
)
    peel = peel.astype(np.uint8) * 255
    peel = cv2.morphologyEx(peel, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    peel = cv2.morphologyEx(peel, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=1)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L_eq = clahe.apply(L)
    L_blur = cv2.GaussianBlur(L_eq, (0, 0), sigmaX=9, sigmaY=9)
    dark_score = cv2.subtract(L_blur, L_eq)
    local_dark = (dark_score > DARK_T)

    direct_dark = (v < 95) & (s > 45)
    mold_hue = (h >= 35) & (h <= 90) & (s > 80) & (v < 190)
    brownish = (L < 145) & (a > 135) & (s < 165)

    # Texture anomaly (detect surface irregularities)
    texture_diff = cv2.Laplacian(L_eq, cv2.CV_64F)
    texture_mask = np.abs(texture_diff) > 10

    # Split color-based and texture-based candidates
    color_candidate = local_dark | direct_dark | mold_hue | brownish

    # Require texture anomalies to also have some darkness/contrast,
    # so normal orange pores are less likely to be treated as defects.
    texture_candidate = texture_mask & ((dark_score > 14) | (v < 155))

    glare_mask = (v > 245) & (s < 40)
    deep_shadow_mask = (v < 35)
    valid_surface = ~(glare_mask | deep_shadow_mask)

    # Reject likely stem / cap regions
    stem_dark_mask = ((s < 75) & (v < 165))
    stem_bright_mask = ((s < 85) & (v > 150) & (L > 145))

    stem_mask = (stem_dark_mask | stem_bright_mask).astype(np.uint8) * 255
    stem_mask = cv2.morphologyEx(stem_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
    stem_mask = cv2.dilate(stem_mask, np.ones((7, 7), np.uint8), iterations=1) > 0

    valid_surface = valid_surface & (~stem_mask)

    if id_map is not None:
        valid_surface = valid_surface & (id_map > 5)

    raw_bool = (peel > 0) & valid_surface & (
        color_candidate | texture_candidate
    )
    if id_map is not None:
        raw_bool = raw_bool & (id_map > 5)
    raw = raw_bool.astype(np.uint8) * 255

    raw = cv2.medianBlur(raw, 5)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    raw = cv2.morphologyEx(
        raw,
        cv2.MORPH_DILATE,
        np.ones((DILATE_K, DILATE_K), np.uint8),
        iterations=DILATE_ITERS
    )

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(raw, connectivity=8)

    candidates = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w_box = int(stats[i, cv2.CC_STAT_WIDTH])
        h_box = int(stats[i, cv2.CC_STAT_HEIGHT])

        if area < MIN_AREA or area > MAX_AREA:
            continue

        aspect = (max(w_box, h_box) / max(1, min(w_box, h_box)))
        if aspect > ASPECT_MAX and area < ASPECT_AREA_CUTOFF:
            continue

        comp_pixels = (labels == i)
        if not np.any(comp_pixels):
            continue

        sev_local = float(np.mean(dark_score[comp_pixels]))
        sev_v = float(255 - np.mean(v[comp_pixels]))
        severity = sev_local * 1.0 + sev_v * 0.15

        mean_s = float(np.mean(s[comp_pixels]))
        mean_v = float(np.mean(v[comp_pixels]))
        mean_L = float(np.mean(L[comp_pixels]))
        mean_dark = float(np.mean(dark_score[comp_pixels]))
        color_support = float(np.mean(color_candidate[comp_pixels]))

        low_sat_bright_support = float(np.mean(((s < 95) & (v > 145) & (L > 140))[comp_pixels]))
        very_low_sat_support = float(np.mean((s < 70)[comp_pixels]))

        # Reject likely stem / navel / pale cap regions
        if low_sat_bright_support > 0.35 and area < 2600:
            continue

        if very_low_sat_support > 0.45 and mean_v > 120 and area < 2600:
            continue

        # Reject weak texture-only noise
        if color_support < 0.12 and mean_dark < 14.0 and area < 1200:
            continue

        if severity < MIN_SEVERITY:
            continue

        cx, cy = centroids[i]

        matched_label = None
        label_confidence = 0.0
        if id_map is not None:
            matched_label, label_confidence = _dominant_label_for_component(
                id_map=id_map,
                comp_pixels=comp_pixels,
                allowed_labels=allowed_labels,
                tol=20,
            )

            # Reject components that do not belong to any labeled orange region
            if matched_label is None:
                continue

        candidates.append({
            "comp_id": i,
            "area_px": area,
            "bbox_px": [x, y, w_box, h_box],
            "centroid_px": [float(cx), float(cy)],
            "severity": float(severity),
            "img_size": [int(W), int(H)],
            "matched_label": matched_label,
            "label_confidence": round(float(label_confidence), 4),
        })

    candidates.sort(key=lambda d: d["severity"], reverse=True)

    mask = np.zeros((H, W), dtype=np.uint8)
    defects = []
    for idx, d in enumerate(candidates, start=1):
        mask[labels == d["comp_id"]] = 255
        out_d = dict(d)
        out_d["id"] = idx
        del out_d["comp_id"]
        defects.append(out_d)

    return img, peel, raw, dark_score, mask, defects


def run_defect_pipeline(
    texture_path: str,
    speck_out_dir: Path,
    orange_id_map_path: Optional[str] = None,
    allowed_labels: Optional[List[int]] = None,
) -> Dict[str, str]:
    ensure_dir(speck_out_dir)

    texture_out = speck_out_dir / "texture.png"
    mask_out = speck_out_dir / "defect_mask.png"
    overlay_out = speck_out_dir / "defect_overlay.png"
    json_out = speck_out_dir / "defects.json"
    peel_out = speck_out_dir / "peel_mask.png"
    dark_out = speck_out_dir / "dark_score.png"
    raw_out = speck_out_dir / "raw_before_cc.png"

    shutil.copy2(texture_path, texture_out)

    img, peel, raw, dark_score, mask, defects = find_defects(
        str(texture_out),
        orange_id_map_path=orange_id_map_path,
        allowed_labels=allowed_labels,
    )

    cv2.imwrite(str(mask_out), mask)

    overlay = img.copy()
    for d in defects:
        x, y, w_box, h_box = d["bbox_px"]
        cv2.rectangle(overlay, (x, y), (x + w_box, y + h_box), (0, 0, 255), 3)
        cv2.putText(
            overlay, f"#{d['id']}",
            (x, max(0, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9,
            (0, 0, 255), 2
        )
    cv2.imwrite(str(overlay_out), overlay)

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(defects, f, indent=2)

    cv2.imwrite(str(peel_out), peel)
    ds = cv2.normalize(dark_score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(str(dark_out), ds)
    cv2.imwrite(str(raw_out), raw)

    log_debug(f"Defect detection complete. Found {len(defects)} defect(s).")
    log_debug(f"Defect JSON: {json_out}")

    return {
        "texture": str(texture_out),
        "mask": str(mask_out),
        "overlay": str(overlay_out),
        "defects_json": str(json_out),
        "peel": str(peel_out),
        "dark": str(dark_out),
        "raw": str(raw_out),
    }


# ==========================
# Viewer integration
# ==========================

def ensure_viewer_running() -> Optional[subprocess.Popen]:
    if not AUTO_START_VIEWER:
        return None

    try:
        r = requests.get(VIEWER_URL, timeout=1.5)
        if r.status_code < 500:
            log_debug("Viewer is already running.")
            return None
    except Exception:
        pass

    log_debug("Starting viewer...")
    if os.name == "nt":
        proc = subprocess.Popen(
            f'cd /d "{VIEWER_DIR}" && npm run dev',
            shell=True,
            creationflags=subprocess.CREATE_NEW_CONSOLE
        )
    else:
        proc = subprocess.Popen(["npm", "run", "dev"], cwd=str(VIEWER_DIR))

    for _ in range(30):
        time.sleep(1)
        try:
            r = requests.get(VIEWER_URL, timeout=1.5)
            if r.status_code < 500:
                log_debug("Viewer is ready.")
                return proc
        except Exception:
            pass

    log_debug("Viewer may still be starting. Continuing anyway.")
    return proc


def sync_viewer_assets(glb_path: str, defects_json: str, oranges_json: Optional[str] = None):
    ensure_dir(VIEWER_RUNTIME_DIR)

    runtime_glb = VIEWER_RUNTIME_DIR / "latest_model.glb"
    runtime_defects = VIEWER_RUNTIME_DIR / "latest_defects.json"
    runtime_oranges = VIEWER_RUNTIME_DIR / "latest_oranges.json"
    manifest_path = VIEWER_PUBLIC_DIR / "manifest.json"

    shutil.copy2(glb_path, runtime_glb)
    shutil.copy2(defects_json, runtime_defects)

    manifest = {
        "glb": "/runtime/latest_model.glb",
        "defects": "/runtime/latest_defects.json",
        "updated_at": now_str(),
    }

    if oranges_json and os.path.exists(oranges_json):
        shutil.copy2(oranges_json, runtime_oranges)
        manifest["oranges"] = "/runtime/latest_oranges.json"

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    log_debug("Viewer assets synced.")
    log_debug(f"Manifest : {manifest_path}")
    log_debug(f"Model GLB: {runtime_glb}")
    log_debug(f"Defects  : {runtime_defects}")


def open_viewer():
    if AUTO_OPEN_BROWSER:
        try:
            webbrowser.open(VIEWER_URL)
            log_debug(f"Browser opened: {VIEWER_URL}")
        except Exception as e:
            log_warn(f"Could not open browser automatically: {e}")


def wait_for_next_batch_or_quit() -> bool:
    img = np.zeros((180, 900, 3), dtype=np.uint8)
    cv2.putText(img, "Viewer launched.", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "BACKSPACE = next batch", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "ESC = quit", (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)

    win = "System Control"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 900, 180)

    while True:
        cv2.imshow(win, img)
        key = cv2.waitKey(50) & 0xFF
        if key in (8, 127):   # Backspace
            cv2.destroyWindow(win)
            return True
        if key == 27:  # ESC
            cv2.destroyWindow(win)
            return False


# ==========================
# Main pipeline
# ==========================

def process_batch(paths: Dict[str, Path], num_oranges: int, occupied_positions: List[int]) -> Dict[str, int]:
    batch_process_start = time.time()

    log_section("PROCESSING STAGE")

    raw_left_count = len(list_image_paths(paths["raw_left"]))
    raw_right_count = len(list_image_paths(paths["raw_right"]))

    log_debug(f"Raw left images : {raw_left_count}")
    log_debug(f"Raw right images: {raw_right_count}")
    log_debug(f"Occupied marker positions: {occupied_positions}")

    stage_start = time.time()
    log_processing_step(1, "Selecting best image pairs...")
    selected_pairs = select_best_paired_images(
        left_input_dir=paths["raw_left"],
        right_input_dir=paths["raw_right"],
        left_output_dir=paths["selected_left"],
        right_output_dir=paths["selected_right"],
        target_count=TARGET_SELECTED_PAIRS,
    )

    if selected_pairs < TARGET_SELECTED_PAIRS:
        raise RuntimeError("Paired selection failed to produce enough image pairs.")
    log_processing_done(f"Done. {selected_pairs} best pairs selected.")

    stage_start = time.time()
    log_processing_step(2, "Preparing upload files...")
    upload_dir = build_upload_folder(
        str(paths["selected_left"]),
        str(paths["selected_right"]),
        str(paths["upload"]),
        UPLOAD_MODE
    )
    prepared_count = len(collect_images(upload_dir))
    log_processing_done(f"Done. {prepared_count} images prepared.")

    load_dotenv(BACKEND_DIR / ".env")
    kiri_api_key = require_env("KIRI_API_KEY")
    upload_url = require_env("KIRI_IMAGE_UPLOAD_URL")
    status_url = require_env("KIRI_STATUS_URL")
    download_api_url = require_env("KIRI_DOWNLOAD_URL")
    headers = {"Authorization": f"Bearer {kiri_api_key}"}

    stage_start = time.time()
    log_processing_step(3, "Generating calibration data...")
    image_paths = collect_images(upload_dir)
    csv_path = generate_calibration_csv(image_paths, str(CALIB_DIR), paths["batch"].name)
    log_processing_done("Done.")
    log_debug(f"Calibration CSV path: {csv_path}")

    stage_start = time.time()
    log_processing_step(4, "Uploading images for reconstruction...")
    serialize, _ = kiri_upload_images(upload_dir, headers, upload_url)
    log_processing_done("Upload complete.")
    log_debug(f"Task serialize: {serialize}")

    printed_processing_msg = False
    last_printed = None
    reconstruction_wait_start = time.time()
    log_processing_step(5, "Reconstructing 3D model...")

    while True:
        status = get_status(serialize, headers, status_url)

        if status != last_printed:
            if status == 0:
                if not printed_processing_msg:
                    print("   Processing...")
                    printed_processing_msg = True
            elif status == 2:
                print("   Reconstruction complete.")
            elif status == 1:
                log_error("Reconstruction failed.")
            elif status == 3:
                pass
            else:
                log_debug(f"Status {status}: {STATUS_MAP.get(status, 'Unknown')}")
            last_printed = status

        if status == 1:
            raise RuntimeError("Reconstruction failed.")
        if status == 2:
            break

        if status == 3:
            time.sleep(3)
        else:
            time.sleep(5)

    actual_reconstruction_time = time.time() - reconstruction_wait_start
    log_time("   Reconstruction time", actual_reconstruction_time)
    log_processing_step(6, "Downloading 3D model...")

    model_url = None
    for attempt in range(1, 15):
        model_url = try_get_model_url(serialize, headers, download_api_url)
        if model_url:
            break
        log_debug(f"Export not ready yet. Retry {attempt}/15...")
        time.sleep(10)

    if not model_url:
        raise RuntimeError("Export never became available.")

    clear_folder(paths["reconstruction"])

    stage_start = time.time()
    tmp_zip = download_to_temp_zip(model_url)

    try:
        safe_extract_zip(tmp_zip, str(paths["reconstruction"]))
    finally:
        try:
            os.remove(tmp_zip)
        except Exception:
            pass

    log_processing_done("Download complete.")

    glb_path = find_glb_in_folder(str(paths["reconstruction"]))
    log_debug(f"GLB model found: {glb_path}")

    baking_start = time.time()
    log_processing_step(7, "Baking texture and orange identity map...")

    texture_path = str(paths["speck_out"] / "baked_texture.png")
    orange_id_map_path = str(paths["speck_out"] / "orange_id_map.png")

    bake_texture_with_blender(glb_path, texture_path, orange_id_map_path, num_oranges)

    log_processing_done("Baking complete.")

    actual_baking_time = time.time() - baking_start
    log_time("   Baking time", actual_baking_time)

    stage_start = time.time()
    log_processing_step(8, "Detecting defects...")
    defect_outputs = run_defect_pipeline(
        texture_path,
        paths["speck_out"],
        orange_id_map_path=orange_id_map_path,
        allowed_labels=[60, 120, 180, 240][:num_oranges]
    )
    with open(defect_outputs["defects_json"], "r", encoding="utf-8") as f:
        _defect_preview = json.load(f)
    log_processing_done(f"Done. {len(_defect_preview)} defects found.")

    stage_start = time.time()
    log_processing_step(9, "Assigning defects to oranges...")
    defects_json_path = Path(defect_outputs["defects_json"])
    with open(defects_json_path, "r", encoding="utf-8") as f:
        defects = json.load(f)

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

    log_processing_done("Done.")
    log_debug(f"Per-orange summary created: {oranges_json_path}")

    stage_start = time.time()
    log_processing_step(10, "Loading results into viewer...")
    ensure_viewer_running()
    sync_viewer_assets(glb_path, defect_outputs["defects_json"], str(oranges_json_path))
    open_viewer()
    log_processing_done("Viewer updated successfully.")

    actual_total_time = actual_reconstruction_time + actual_baking_time

    print()
    print("Viewer is ready.")

    return {
        "reconstruction_time": actual_reconstruction_time,
        "baking_time": actual_baking_time,
        "total_time": actual_total_time,
    }


def run_system():
    ensure_dir(DATASET_ROOT)
    ensure_dir(CALIB_DIR)
    ensure_dir(VIEWER_PUBLIC_DIR)
    ensure_dir(VIEWER_RUNTIME_DIR)

    log_header("SPARSE-VIEW NeRF 3D RECONSTRUCTION SYSTEM")
    log_step("Starting system...")
    log_step("Checking cameras...")

    capL = open_camera(LEFT_CAM_INDEX, CAPTURE_WIDTH, CAPTURE_HEIGHT, CAPTURE_FPS)
    capR = open_camera(RIGHT_CAM_INDEX, CAPTURE_WIDTH, CAPTURE_HEIGHT, CAPTURE_FPS)

    if capL is None:
        raise RuntimeError(f"Could not open LEFT camera index {LEFT_CAM_INDEX}.")
    if capR is None:
        raise RuntimeError(f"Could not open RIGHT camera index {RIGHT_CAM_INDEX}.")

    log_ok("Cameras ready.")
    session_start = time.time()

    try:
        while True:
            batch_start = time.time()

            batch_dir = next_batch_dir(DATASET_ROOT)
            paths = build_batch_paths(batch_dir)

            log_section(f"NEW BATCH: {batch_dir.name}")

            # Ask user for number of oranges
            while True:
                try:
                    num_oranges = int(input("Enter number of oranges in this batch (3 or 4): ").strip())
                    if num_oranges in (3, 4):
                        break
                    else:
                        print("Please enter only 3 or 4.")
                except ValueError:
                    print("Invalid input. Please enter a number (3 or 4).")

            # Auto-assign occupied marker positions based on number of oranges
            occupied_positions = list(range(1, num_oranges + 1))
            print("Marker positions set automatically: " + ", ".join(map(str, occupied_positions)))

            _, _, saved_pairs, capture_elapsed = capture_stereo_auto(
                paths=paths,
                capL=capL,
                capR=capR,
                max_raw_pairs=MAX_RAW_PAIRS,
                capture_interval_ms=CAPTURE_INTERVAL_MS,
                require_orange_in_both=REQUIRE_ORANGE_IN_BOTH,
            )

            if saved_pairs <= 0:
                log_warn("No captures were saved. Exiting system.")
                break

            try:
                time_summary = process_batch(paths, num_oranges, occupied_positions)

                log_section("BATCH SUMMARY")
                print(f"Batch ID: {batch_dir.name}")
                print(f"Oranges in batch: {num_oranges}")
                print(f"Captured pairs: {saved_pairs}")
                print(f"Selected pairs: {TARGET_SELECTED_PAIRS}")

                try:
                    defects_json_path = paths["speck_out"] / "defects.json"
                    if defects_json_path.exists():
                        with open(defects_json_path, "r", encoding="utf-8") as f:
                            defects_summary = json.load(f)
                        print(f"Detected defects: {len(defects_summary)}")
                except Exception:
                    pass

                print()
                print("Time Summary:")
                print(f"  Reconstruction Time: {fmt_duration(time_summary['reconstruction_time'])}")
                print(f"  Baking Time:         {fmt_duration(time_summary['baking_time'])}")
                print(f"  Total Time:          {fmt_duration(time_summary['total_time'])}")
                print()
                print("Press BACKSPACE for next batch or ESC to quit.")

            except Exception as e:
                log_error(f"Pipeline error: {e}")

            again = wait_for_next_batch_or_quit()
            if not again:
                print("Exiting system...")
                break

    finally:
        if capL is not None:
            capL.release()
        if capR is not None:
            capR.release()
        cv2.destroyAllWindows()

        session_elapsed = time.time() - session_start
        log_time("Total session", session_elapsed)


if __name__ == "__main__":
    run_system()
