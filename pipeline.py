"""
Barcode Orientation Correction & Decoding Pipeline
====================================================
Author: Saad Hassan Butt
Purpose: CV Engineer Task - Ayeron

Usage:
    python pipeline.py --input ./cropped --output ./corrected --report ./results

This script:
1. Loads manually cropped barcode images
2. Detects and corrects their orientation (makes them upright)
3. Decodes the barcodes
4. Generates a detailed analysis report
"""

import argparse
import json
import csv
import sys
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List

import cv2
import numpy as np

from utils import (
    load_image,
    correct_to_upright,
    rotate_image,
)
from decode import (
    decode_with_preprocessing,
    try_decode_all_rotations,
)


# Supported image extensions
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}


def process_single_image(img_path: Path, output_dir: Path) -> Dict:
    """
    Process a single cropped barcode image.
    
    Steps:
    1. Load image
    2. Detect orientation angle
    3. Correct orientation
    4. Attempt to decode
    5. If decode fails, try 180° flip and all rotations
    6. Save corrected image
    
    Returns: result dict with all metadata
    """
    result = {
        'filename': img_path.name,
        'status': 'unknown',
        'orientation': {
            'detected_angle': None,
            'snapped_angle': None,
            'method': None,
            'was_already_upright': False,
            'was_flipped_180': False,
            'final_rotation_applied': None,
        },
        'decoding': {
            'success': False,
            'barcode_type': None,
            'barcode_data': None,
            'decode_strategy': None,
            'extra_rotation_needed': None,
        },
        'error': None,
        'processing_time_ms': 0,
    }
    
    start_time = time.time()
    
    try:
        # Step 1: Load image
        img = load_image(str(img_path))
        h, w = img.shape[:2]
        result['image_size'] = f"{w}x{h}"
        
        # Step 2: Correct orientation (vertical bars, text below)
        corrected, orient_meta = correct_to_upright(img)
        result['orientation']['detected_angle'] = orient_meta['rotation_angle']
        result['orientation']['snapped_angle'] = orient_meta['rotation_angle']
        result['orientation']['method'] = orient_meta['method']
        result['orientation']['was_already_upright'] = abs(orient_meta['rotation_angle']) < 3.0
        result['orientation']['was_flipped_180'] = orient_meta['was_flipped_180']
        result['orientation']['final_rotation_applied'] = orient_meta['rotation_angle']
        result['orientation']['vertical_score'] = orient_meta['vertical_score']
        result['orientation']['text_below_score'] = orient_meta['text_below_score']
        
        # Step 3: Decode the visually corrected image
        decoded = decode_with_preprocessing(corrected)
        
        if decoded:
            result['decoding']['success'] = True
            result['decoding']['barcode_type'] = decoded[0]['type']
            result['decoding']['barcode_data'] = decoded[0]['data']
            result['decoding']['decode_strategy'] = decoded[0].get('strategy', 'unknown')
            result['status'] = 'success'
        else:
            # Step 4: Decode fallback — re-apply visual upright on any angle that decodes
            decoded_all, extra_angle = try_decode_all_rotations(img)
            
            if decoded_all:
                rotated = rotate_image(img, extra_angle) if extra_angle else img
                corrected, orient_meta = correct_to_upright(rotated)
                result['decoding']['success'] = True
                result['decoding']['barcode_type'] = decoded_all[0]['type']
                result['decoding']['barcode_data'] = decoded_all[0]['data']
                result['decoding']['decode_strategy'] = decoded_all[0].get('strategy', 'unknown')
                result['decoding']['extra_rotation_needed'] = extra_angle
                result['orientation']['final_rotation_applied'] = orient_meta['rotation_angle']
                result['orientation']['was_flipped_180'] = orient_meta['was_flipped_180']
                result['orientation']['method'] = f"{orient_meta['method']} (after decode hint {extra_angle}°)"
                result['status'] = 'success (fallback rotation)'
            else:
                result['status'] = 'decode_failed'
                result['error'] = 'Could not decode barcode after trying all orientations and preprocessing strategies'
        
        # Step 5: Save corrected image
        output_path = output_dir / img_path.name
        # Save as PNG for quality
        output_png = output_path.with_suffix('.png')
        cv2.imwrite(str(output_png), corrected)
        result['output_file'] = output_png.name
        
    except FileNotFoundError as e:
        result['status'] = 'error'
        result['error'] = str(e)
    except Exception as e:
        result['status'] = 'error'
        result['error'] = f"{type(e).__name__}: {str(e)}"
    
    elapsed = (time.time() - start_time) * 1000
    result['processing_time_ms'] = round(elapsed, 1)
    
    return result


def generate_summary(results: List[Dict]) -> Dict:
    """Generate summary statistics from all results."""
    total = len(results)
    successful = sum(1 for r in results if r['decoding']['success'])
    failed_decode = sum(1 for r in results if r['status'] == 'decode_failed')
    errors = sum(1 for r in results if r['status'] == 'error')
    already_upright = sum(1 for r in results if r['orientation']['was_already_upright'])
    needed_rotation = sum(1 for r in results if not r['orientation']['was_already_upright'] and r['status'] != 'error')
    needed_180_flip = sum(1 for r in results if r['orientation']['was_flipped_180'])
    needed_fallback = sum(1 for r in results if r['status'] == 'success (fallback rotation)')
    
    # Decode strategies used
    strategies = {}
    for r in results:
        s = r['decoding'].get('decode_strategy')
        if s:
            strategies[s] = strategies.get(s, 0) + 1
    
    # Orientation methods used
    orient_methods = {}
    for r in results:
        m = r['orientation'].get('method')
        if m:
            orient_methods[m] = orient_methods.get(m, 0) + 1
    
    # Barcode types found
    barcode_types = {}
    for r in results:
        t = r['decoding'].get('barcode_type')
        if t:
            barcode_types[t] = barcode_types.get(t, 0) + 1
    
    # Average processing time
    times = [r['processing_time_ms'] for r in results]
    avg_time = round(sum(times) / len(times), 1) if times else 0
    
    # Failure analysis
    failure_reasons = []
    for r in results:
        if not r['decoding']['success']:
            failure_reasons.append({
                'filename': r['filename'],
                'reason': r.get('error', 'Unknown'),
                'detected_angle': r['orientation'].get('detected_angle'),
                'method_used': r['orientation'].get('method'),
            })
    
    return {
        'total_images': total,
        'successfully_decoded': successful,
        'decode_success_rate': f"{(successful / total * 100):.1f}%" if total > 0 else "N/A",
        'failed_decode': failed_decode,
        'errors': errors,
        'orientation_stats': {
            'already_upright': already_upright,
            'needed_rotation': needed_rotation,
            'needed_180_flip': needed_180_flip,
            'needed_fallback_rotation': needed_fallback,
        },
        'orientation_methods_used': orient_methods,
        'decode_strategies_used': strategies,
        'barcode_types_found': barcode_types,
        'avg_processing_time_ms': avg_time,
        'total_processing_time_ms': round(sum(times), 1),
        'failures': failure_reasons,
    }


def print_report(summary: Dict, results: List[Dict]):
    """Print a formatted report to console."""
    print("\n" + "=" * 70)
    print("  BARCODE ORIENTATION CORRECTION & DECODING - ANALYSIS REPORT")
    print("=" * 70)
    print(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    print(f"\n  SUMMARY")
    print(f"  {'─' * 50}")
    print(f"  Total Images Processed:    {summary['total_images']}")
    print(f"  Successfully Decoded:      {summary['successfully_decoded']}")
    print(f"  Decode Success Rate:       {summary['decode_success_rate']}")
    print(f"  Failed Decodes:            {summary['failed_decode']}")
    print(f"  Errors:                    {summary['errors']}")
    print(f"  Avg Processing Time:       {summary['avg_processing_time_ms']} ms")
    
    print(f"\n  ORIENTATION ANALYSIS")
    print(f"  {'─' * 50}")
    os_ = summary['orientation_stats']
    print(f"  Already Upright:           {os_['already_upright']}")
    print(f"  Needed Rotation:           {os_['needed_rotation']}")
    print(f"  Needed 180° Flip:          {os_['needed_180_flip']}")
    print(f"  Needed Fallback Rotation:  {os_['needed_fallback_rotation']}")
    
    print(f"\n  Orientation Detection Methods:")
    for method, count in summary['orientation_methods_used'].items():
        print(f"    - {method}: {count} images")
    
    print(f"\n  DECODING ANALYSIS")
    print(f"  {'─' * 50}")
    print(f"  Barcode Types Found:")
    for btype, count in summary['barcode_types_found'].items():
        print(f"    - {btype}: {count}")
    print(f"  Decode Strategies Used:")
    for strategy, count in summary['decode_strategies_used'].items():
        print(f"    - {strategy}: {count}")
    
    # Per-image results table
    print(f"\n  DETAILED RESULTS")
    print(f"  {'─' * 50}")
    print(f"  {'Filename':<35} {'Status':<15} {'Angle':<10} {'Decoded Data':<25}")
    print(f"  {'─' * 85}")
    
    for r in results:
        fname = r['filename'][:33]
        status = 'OK' if r['decoding']['success'] else 'FAIL'
        angle = r['orientation'].get('final_rotation_applied', 'N/A')
        angle_str = f"{angle}°" if isinstance(angle, (int, float)) else str(angle)
        data = r['decoding'].get('barcode_data', 'N/A') or 'N/A'
        data = data[:23] if len(str(data)) > 23 else data
        print(f"  {fname:<35} {status:<15} {angle_str:<10} {data:<25}")
    
    # Failures
    if summary['failures']:
        print(f"\n  FAILURE ANALYSIS")
        print(f"  {'─' * 50}")
        for f in summary['failures']:
            print(f"  File: {f['filename']}")
            print(f"    Reason: {f['reason']}")
            print(f"    Detected Angle: {f['detected_angle']}°")
            print(f"    Method: {f['method_used']}")
            print()
    
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='Barcode Orientation Correction & Decoding Pipeline'
    )
    parser.add_argument(
        '--input', '-i',
        type=str,
        default='./cropped',
        help='Directory containing cropped barcode images'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='./corrected',
        help='Directory to save corrected images'
    )
    parser.add_argument(
        '--report', '-r',
        type=str,
        default='./results',
        help='Directory to save analysis reports'
    )
    
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    report_dir = Path(args.report)
    
    # Validate input directory
    if not input_dir.exists():
        print(f"Error: Input directory '{input_dir}' does not exist.")
        sys.exit(1)
    
    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all images
    image_files = sorted([
        f for f in input_dir.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    ])
    
    if not image_files:
        print(f"Error: No images found in '{input_dir}'")
        sys.exit(1)
    
    print(f"\nFound {len(image_files)} images in '{input_dir}'")
    print(f"Output directory: '{output_dir}'")
    print(f"Report directory: '{report_dir}'")
    print(f"\nProcessing...\n")
    
    # Process each image
    all_results = []
    for i, img_path in enumerate(image_files, 1):
        print(f"  [{i:3d}/{len(image_files)}] Processing {img_path.name}...", end=" ")
        result = process_single_image(img_path, output_dir)
        all_results.append(result)
        
        if result['decoding']['success']:
            data = result['decoding']['barcode_data']
            print(f"OK Decoded: {data} ({result['processing_time_ms']}ms)")
        else:
            print(f"FAIL ({result['processing_time_ms']}ms)")
    
    # Generate summary
    summary = generate_summary(all_results)
    
    # Print report
    print_report(summary, all_results)
    
    # Save JSON report
    report_data = {
        'metadata': {
            'generated_at': datetime.now().isoformat(),
            'input_directory': str(input_dir),
            'output_directory': str(output_dir),
            'total_images': len(image_files),
        },
        'summary': summary,
        'results': all_results,
    }
    
    json_path = report_dir / 'analysis_report.json'
    
    # Custom encoder to handle numpy types
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    print(f"\n  JSON report saved to: {json_path}")
    
    # Save CSV report
    csv_path = report_dir / 'analysis_report.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Filename', 'Status', 'Detected Angle', 'Snapped Angle',
            'Final Rotation', 'Orient Method', 'Was Upright', 'Was Flipped 180',
            'Decode Success', 'Barcode Type', 'Barcode Data',
            'Decode Strategy', 'Processing Time (ms)', 'Error'
        ])
        for r in all_results:
            writer.writerow([
                r['filename'],
                r['status'],
                r['orientation']['detected_angle'],
                r['orientation']['snapped_angle'],
                r['orientation']['final_rotation_applied'],
                r['orientation']['method'],
                r['orientation']['was_already_upright'],
                r['orientation']['was_flipped_180'],
                r['decoding']['success'],
                r['decoding']['barcode_type'],
                r['decoding']['barcode_data'],
                r['decoding']['decode_strategy'],
                r['processing_time_ms'],
                r['error'],
            ])
    print(f"  CSV report saved to: {csv_path}")
    
    print(f"\n  Done! {summary['successfully_decoded']}/{summary['total_images']} barcodes decoded successfully.\n")


if __name__ == '__main__':
    main()
