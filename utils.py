"""
Barcode Orientation Correction & Decoding - Utility Functions
=============================================================
Author: Saad Hassan Butt
Purpose: CV Engineer Task - Ayeron
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, List
import math


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-180, 180] degrees."""
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


def load_image(path: str) -> np.ndarray:
    """Load an image from disk. Returns BGR image."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale."""
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def preprocess_for_barcode(img: np.ndarray) -> np.ndarray:
    """
    Preprocess image for better barcode detection.
    - Convert to grayscale
    - Apply CLAHE for contrast enhancement
    - Apply light Gaussian blur to reduce noise
    """
    gray = to_grayscale(img)
    
    # CLAHE for adaptive contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Light blur to reduce noise but preserve barcode edges
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    
    return blurred


def detect_barcode_angle_hough(img: np.ndarray) -> Optional[float]:
    """
    Detect barcode orientation using Hough Line Transform.
    
    Barcode bars are parallel lines. We detect the dominant line direction,
    which gives us the bar orientation. The barcode is "upright" when bars
    are vertical (reading direction is horizontal).
    
    Returns: angle in degrees to rotate the image to make the barcode upright.
             None if detection fails.
    """
    gray = to_grayscale(img)
    
    # Edge detection
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    # Dilate edges slightly to connect broken lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1))
    edges = cv2.dilate(edges, kernel, iterations=1)
    
    # Detect lines using probabilistic Hough transform
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=30,
        minLineLength=max(img.shape[0], img.shape[1]) // 6,
        maxLineGap=5
    )
    
    if lines is None or len(lines) == 0:
        return None
    
    # Calculate angles of all detected lines
    angles = []
    weights = []  # weight by line length
    for line in lines:
        x1, y1, x2, y2 = line[0]
        length = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        angles.append(angle)
        weights.append(length)
    
    if not angles:
        return None
    
    # The bars in a barcode are vertical when upright.
    # Detected lines along the bars will be near ±90° when upright.
    # We need to find the dominant angle and compute correction.
    
    # Convert angles to 0-180 range (lines are bidirectional)
    normalized_angles = [(a % 180) for a in angles]
    
    # Use weighted circular mean to find dominant angle
    # Convert to radians, double the angle (to handle the 180° periodicity)
    doubled_radians = [2 * math.radians(a) for a in normalized_angles]
    
    sum_sin = sum(w * math.sin(r) for w, r in zip(weights, doubled_radians))
    sum_cos = sum(w * math.cos(r) for w, r in zip(weights, doubled_radians))
    
    dominant_angle_doubled = math.atan2(sum_sin, sum_cos)
    dominant_angle = math.degrees(dominant_angle_doubled) / 2  # back to 0-180 range
    
    # The bars should be vertical (90°) when upright.
    # Correction = 90 - dominant_angle
    correction = 90.0 - dominant_angle
    
    # Normalize to [-180, 180]
    while correction > 180:
        correction -= 360
    while correction < -180:
        correction += 360
    
    return correction


def detect_barcode_angle_gradient(img: np.ndarray) -> Optional[float]:
    """
    Detect barcode orientation using gradient analysis.
    
    The gradient perpendicular to barcode bars is strongest in the 
    reading direction. We find this dominant gradient direction.
    
    Returns: angle in degrees to rotate the image to make the barcode upright.
             None if detection fails.
    """
    gray = to_grayscale(img).astype(np.float32)
    
    # Compute gradients
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    
    # Compute gradient magnitude and angle
    magnitude = cv2.magnitude(grad_x, grad_y)
    angle = cv2.phase(grad_x, grad_y, angleInDegrees=True)
    
    # Only consider strong gradients (top 30%)
    threshold = np.percentile(magnitude, 70)
    mask = magnitude > threshold
    
    if mask.sum() < 50:
        return None
    
    strong_angles = angle[mask]
    strong_magnitudes = magnitude[mask]
    
    # Gradients perpendicular to bars point in the reading direction.
    # When upright, the reading direction is horizontal (0° or 180°).
    # So the dominant gradient should be near 0°/180° when upright.
    
    # Use weighted circular mean (angles are 0-360)
    radians = np.radians(strong_angles * 2)  # double for 180° periodicity
    
    sum_sin = np.sum(strong_magnitudes * np.sin(radians))
    sum_cos = np.sum(strong_magnitudes * np.cos(radians))
    
    dominant_angle = np.degrees(np.arctan2(sum_sin, sum_cos)) / 2
    
    # The gradient direction should be 0° (horizontal) when upright
    # Correction = -dominant_angle
    correction = -dominant_angle
    
    # Normalize
    while correction > 180:
        correction -= 360
    while correction < -180:
        correction += 360
    
    return correction


def detect_barcode_angle_minrect(img: np.ndarray) -> Optional[float]:
    """
    Detect barcode orientation using minimum area bounding rectangle.
    
    Threshold the image, find the largest contour (the barcode region),
    and use minAreaRect to get the orientation.
    
    Returns: angle in degrees to rotate the image to make the barcode upright.
             None if detection fails.
    """
    gray = to_grayscale(img)
    
    # Adaptive threshold
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 15, 10
    )
    
    # Morphological operations to connect barcode bars
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    
    # Close gaps between bars
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_h, iterations=2)
    closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, kernel_v, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    # Get the largest contour
    largest = max(contours, key=cv2.contourArea)
    
    if cv2.contourArea(largest) < 100:
        return None
    
    # Get minimum area rectangle
    rect = cv2.minAreaRect(largest)
    width, height = rect[1]
    rotation = rect[2]
    
    # minAreaRect returns angle in [-90, 0) range
    # If width < height, the barcode is more vertical, adjust angle
    if width < height:
        rotation = rotation + 90
    
    # Normalize to [-180, 180]
    while rotation > 180:
        rotation -= 360
    while rotation < -180:
        rotation += 360
    
    return -rotation  # negate because we want correction angle


def get_best_orientation_angle(img: np.ndarray) -> Tuple[float, str]:
    """
    Try multiple methods to detect barcode orientation.
    Returns the best angle and the method used.
    
    Strategy:
    1. Try Hough Lines (most reliable for clean barcodes)
    2. Try Gradient analysis (good for noisy images)
    3. Try MinAreaRect (fallback)
    4. If all agree within tolerance, use the consensus
    """
    results = {}
    
    angle_hough = detect_barcode_angle_hough(img)
    if angle_hough is not None:
        results['hough'] = angle_hough
    
    angle_grad = detect_barcode_angle_gradient(img)
    if angle_grad is not None:
        results['gradient'] = angle_grad
    
    angle_rect = detect_barcode_angle_minrect(img)
    if angle_rect is not None:
        results['minrect'] = angle_rect
    
    if not results:
        return 0.0, "none (defaulting to 0°)"
    
    # If Hough detected something, prefer it
    if 'hough' in results:
        return results['hough'], 'hough'
    
    # Fallback to gradient
    if 'gradient' in results:
        return results['gradient'], 'gradient'
    
    # Last resort: minAreaRect
    return results['minrect'], 'minrect'


def rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
    """
    Rotate image by the given angle (degrees) around its center.
    Expands the canvas to avoid cropping.
    Fills background with white.
    """
    h, w = img.shape[:2]
    center = (w / 2, h / 2)
    
    # Get rotation matrix
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Compute new bounding box size
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    
    # Adjust the rotation matrix for the new center
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    
    # Apply rotation with white background
    rotated = cv2.warpAffine(
        img, M, (new_w, new_h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )
    
    return rotated


def snap_to_nearest_90(angle: float, tolerance: float = 15.0) -> float:
    """
    Snap angle to nearest multiple of 90° if within tolerance.
    This handles cases where barcodes are roughly at 0, 90, 180, 270°.
    """
    for target in [-270, -180, -90, 0, 90, 180, 270]:
        if abs(angle - target) < tolerance:
            return float(target)
    return angle


def is_nearly_upright(angle: float, tolerance: float = 5.0) -> bool:
    """Check if the detected angle is close enough to 0 (already upright)."""
    snapped = snap_to_nearest_90(angle)
    return abs(snapped) < tolerance or abs(abs(snapped) - 360) < tolerance


def score_vertical_bars(gray: np.ndarray) -> float:
    """
    Score how vertical the barcode bars are (higher = more vertical).
    Vertical bars produce strong horizontal gradients (d/dx).
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sum(np.abs(gx)) / (np.sum(np.abs(gy)) + 1e-6))


def _horizontal_edge_energy(gray: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> float:
    """Sum of horizontal-edge magnitude in a rectangular ROI."""
    y0 = max(0, y0)
    y1 = min(gray.shape[0], y1)
    x0 = max(0, x0)
    x1 = min(gray.shape[1], x1)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    roi = gray[y0:y1, x0:x1]
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sum(np.abs(gy)))


def score_text_below_zones(gray: np.ndarray, rect) -> Optional[float]:
    """
    Compare horizontal-edge energy in text zones above vs below the barcode box.
    Higher ratio means text is more likely below the barcode.
    """
    h, w = gray.shape
    pad_x = max(8, int(rect.width * 0.08))
    x0 = max(0, rect.left - pad_x)
    x1 = min(w, rect.left + rect.width + pad_x)

    zone_h = max(12, int(rect.height * 0.75))
    gap = max(4, int(rect.height * 0.08))

    above_y1 = max(0, rect.top - gap)
    above_y0 = max(0, above_y1 - zone_h)

    below_y0 = min(h, rect.top + rect.height + gap)
    below_y1 = min(h, below_y0 + zone_h)

    above_energy = _horizontal_edge_energy(gray, above_y0, above_y1, x0, x1)
    below_energy = _horizontal_edge_energy(gray, below_y0, below_y1, x0, x1)
    if above_energy < 1.0 and below_energy < 1.0:
        return None
    return below_energy / (above_energy + 1e-6)


def score_text_below(gray: np.ndarray) -> float:
    """
    Fallback score when barcode rect is unavailable.
    Uses horizontal edge energy in top vs bottom image bands.
    """
    h = gray.shape[0]
    top_band = max(1, int(h * 0.28))
    bot_start = min(h - 1, int(h * 0.72))
    top_energy = _horizontal_edge_energy(gray, 0, top_band, 0, gray.shape[1])
    bot_energy = _horizontal_edge_energy(gray, bot_start, h, 0, gray.shape[1])
    return bot_energy / (top_energy + 1e-6)


def _barcode_rect_from_image(img: np.ndarray):
    """Decode once to locate the barcode bounding box (lazy import)."""
    from decode import decode_with_preprocessing

    decoded = decode_with_preprocessing(img)
    if not decoded:
        return None
    return decoded[0]["rect"]


def text_is_below_barcode(img: np.ndarray) -> Optional[bool]:
    """
    True if human-readable text sits below the barcode, False if above.
    Uses zones derived from the decoded barcode rectangle.
    """
    gray = to_grayscale(img)
    rect = _barcode_rect_from_image(img)
    if rect is None:
        return None

    ratio = score_text_below_zones(gray, rect)
    if ratio is None:
        return None
    return ratio >= 1.0


def should_flip_180(img: np.ndarray) -> Tuple[bool, str]:
    """
    Decide whether a 180-degree rotation is needed after vertical alignment.

    Compares text-zone energy above vs below the barcode box for both
    orientations and keeps the one with stronger text-below signal.

    Returns:
        (flip_180, reason)
    """
    gray = to_grayscale(img)
    flipped_img = rotate_image(img, 180)
    gray_flipped = to_grayscale(flipped_img)

    rect_up = _barcode_rect_from_image(img)
    rect_flip = _barcode_rect_from_image(flipped_img)

    up_ratio = score_text_below_zones(gray, rect_up) if rect_up else None
    flip_ratio = (
        score_text_below_zones(gray_flipped, rect_flip) if rect_flip else None
    )

    if up_ratio is None and flip_ratio is None:
        return score_text_below(gray) < 1.0, "fallback_band_ratio"

    if up_ratio is None:
        return True, "text_below_zones_flipped_only"
    if flip_ratio is None:
        return False, "text_below_zones_upright_only"

    if flip_ratio > up_ratio * 1.02:
        return True, "text_below_zones_ratio"
    return False, "text_below_zones_ratio"


def collect_rotation_candidates(img: np.ndarray) -> List[float]:
    """Build candidate rotation angles from detectors and cardinal directions."""
    candidates = {0.0, 90.0, 180.0, 270.0}

    for detector in (
        detect_barcode_angle_hough,
        detect_barcode_angle_gradient,
        detect_barcode_angle_minrect,
    ):
        detected = detector(img)
        if detected is None:
            continue
        for base in (
            detected,
            -detected,
            90.0 - detected,
            detected - 90.0,
            -(90.0 - detected),
        ):
            candidates.add(round(normalize_angle(base), 2))

    return sorted(candidates)


def find_visual_upright_rotation(img: np.ndarray) -> Tuple[float, float, str]:
    """
    Find rotation angle so barcode bars are vertical (reading direction horizontal).

    Uses structural scoring (vertical bar energy), not decode success.

    Returns:
        (angle_degrees, vertical_score, method_label)
    """
    gray = to_grayscale(img)
    candidates = collect_rotation_candidates(img)

    best_angle = 0.0
    best_score = -1.0

    for angle in candidates:
        rotated = img if angle == 0 else rotate_image(img, angle)
        score = score_vertical_bars(to_grayscale(rotated))
        if score > best_score:
            best_score = score
            best_angle = angle

    # Fine-tune around the best candidate (handles ~45° crops)
    for delta in range(-25, 26):
        angle = normalize_angle(best_angle + delta)
        if angle in candidates:
            continue
        rotated = rotate_image(img, angle)
        score = score_vertical_bars(to_grayscale(rotated))
        if score > best_score:
            best_score = score
            best_angle = angle

    return best_angle, best_score, "vertical_structure"


def correct_to_upright(img: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Rotate image so bars are vertical and human-readable text is below the barcode.

    Returns:
        (corrected_image, metadata_dict)
    """
    angle, vertical_score, method = find_visual_upright_rotation(img)

    corrected = img.copy() if angle == 0 else rotate_image(img, angle)
    was_flipped_180 = False

    flip_180, flip_reason = should_flip_180(corrected)
    if flip_180:
        corrected = rotate_image(corrected, 180)
        angle = normalize_angle(angle + 180)
        was_flipped_180 = True

    gray_final = to_grayscale(corrected)
    rect = _barcode_rect_from_image(corrected)
    if rect is not None:
        zone_ratio = score_text_below_zones(gray_final, rect)
        text_below_score = round(zone_ratio, 3) if zone_ratio is not None else round(
            score_text_below(gray_final), 3
        )
    else:
        text_below_score = round(score_text_below(gray_final), 3)

    return corrected, {
        "rotation_angle": round(angle, 2),
        "vertical_score": round(vertical_score, 3),
        "method": method,
        "was_flipped_180": was_flipped_180,
        "flip_reason": flip_reason,
        "text_below_score": text_below_score,
    }
