"""
Barcode Decoding Module
========================
Handles barcode reading with multiple strategies and 180° disambiguation.
"""

import cv2
import numpy as np
from pyzbar import pyzbar
from pyzbar.pyzbar import ZBarSymbol
from typing import Optional, List, Dict, Tuple
from utils import to_grayscale, rotate_image, preprocess_for_barcode


def decode_barcode(img: np.ndarray) -> List[Dict]:
    """
    Attempt to decode barcodes from an image using pyzbar.
    Returns list of decoded barcode dicts with type, data, and rect.
    """
    results = []
    
    # Try on original image first
    decoded = pyzbar.decode(img, symbols=[
        ZBarSymbol.CODE128,
        ZBarSymbol.CODE39,
        ZBarSymbol.EAN13,
        ZBarSymbol.EAN8,
        ZBarSymbol.UPCA,
        ZBarSymbol.UPCE,
        ZBarSymbol.I25,       # Interleaved 2 of 5
        ZBarSymbol.CODABAR,
        ZBarSymbol.CODE93,
    ])
    
    for d in decoded:
        results.append({
            'type': d.type,
            'data': d.data.decode('utf-8', errors='replace'),
            'rect': d.rect,
            'quality': d.quality if hasattr(d, 'quality') else None
        })
    
    return results


def decode_with_preprocessing(img: np.ndarray) -> List[Dict]:
    """
    Try multiple preprocessing strategies to decode the barcode.
    Returns results from the first successful strategy.
    """
    strategies = []
    
    # Strategy 1: Direct decode on original
    strategies.append(("original", img))
    
    # Strategy 2: Grayscale
    gray = to_grayscale(img)
    strategies.append(("grayscale", gray))
    
    # Strategy 3: Enhanced (CLAHE + blur)
    enhanced = preprocess_for_barcode(img)
    strategies.append(("enhanced", enhanced))
    
    # Strategy 4: Binary threshold (Otsu)
    _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    strategies.append(("otsu_binary", binary_otsu))
    
    # Strategy 5: Adaptive threshold
    adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 10
    )
    strategies.append(("adaptive_thresh", adaptive))
    
    # Strategy 6: Sharpened
    kernel_sharpen = np.array([[-1, -1, -1],
                                [-1,  9, -1],
                                [-1, -1, -1]])
    sharpened = cv2.filter2D(gray, -1, kernel_sharpen)
    strategies.append(("sharpened", sharpened))
    
    # Strategy 7: Upscaled (2x) - helps with small barcodes
    h, w = gray.shape[:2]
    upscaled = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    strategies.append(("upscaled_2x", upscaled))
    
    # Strategy 8: Upscaled + Otsu
    _, upscaled_binary = cv2.threshold(upscaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    strategies.append(("upscaled_otsu", upscaled_binary))
    
    for name, processed_img in strategies:
        results = decode_barcode(processed_img)
        if results:
            for r in results:
                r['strategy'] = name
            return results
    
    return []


def try_decode_both_orientations(img: np.ndarray) -> Tuple[List[Dict], bool]:
    """
    Try decoding in current orientation, and if it fails or for verification,
    also try the 180° rotated version.
    
    Returns: (results, was_flipped)
    - results: decoded barcode data
    - was_flipped: True if the 180° rotation yielded better results
    """
    # Try current orientation
    results_normal = decode_with_preprocessing(img)
    
    # Try 180° flipped
    flipped = rotate_image(img, 180)
    results_flipped = decode_with_preprocessing(flipped)
    
    # If both decoded, prefer the one with more results or better quality
    if results_normal and results_flipped:
        # Both work — barcode is symmetric in that sense, keep original
        return results_normal, False
    elif results_normal:
        return results_normal, False
    elif results_flipped:
        return results_flipped, True
    else:
        return [], False


def try_decode_all_rotations(img: np.ndarray) -> Tuple[List[Dict], float]:
    """
    Last resort: try decoding at 0°, 90°, 180°, 270° rotations.
    Also tries small angle adjustments around each.
    
    Returns: (results, angle_that_worked)
    """
    # Try major rotations first
    for angle in [0, 90, 180, 270]:
        if angle == 0:
            rotated = img
        else:
            rotated = rotate_image(img, angle)
        
        results = decode_with_preprocessing(rotated)
        if results:
            for r in results:
                r['decode_rotation'] = angle
            return results, float(angle)
    
    # Try fine adjustments around each major angle
    for base_angle in [0, 90, 180, 270]:
        for delta in [-5, -3, -1, 1, 3, 5, -10, 10, -15, 15]:
            angle = base_angle + delta
            rotated = rotate_image(img, angle)
            results = decode_with_preprocessing(rotated)
            if results:
                for r in results:
                    r['decode_rotation'] = angle
                return results, float(angle)
    
    return [], 0.0
