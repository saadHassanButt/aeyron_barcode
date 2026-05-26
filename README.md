# Ayeron — Barcode Orientation Correction & Decoding

**Author:** Saad Hassan Butt  
**Context:** Computer Vision take-home task — correct the orientation of manually cropped barcode tags and decode their contents, without training a tag detector.

This repository implements a **classical computer vision pipeline** (OpenCV + geometric reasoning + ZBar) that:

1. Accepts **manually cropped** barcode tag images.
2. Rotates each crop so the **bars are vertical** and **human-readable text sits below** the barcode.
3. **Decodes** the barcode using multiple preprocessing strategies.
4. Writes **corrected images** and a **machine-readable report** (JSON + CSV).

---

## Table of Contents

1. [Repository layout](#repository-layout)
2. [Sample results (visual)](#sample-results-visual)
3. [Dependencies](#dependencies)
4. [Installation & usage](#installation--usage)
5. [Pipeline architecture](#pipeline-architecture)
6. [Module reference](#module-reference)
   - [utils.py](#utilspy)
   - [decode.py](#decodepy)
   - [pipeline.py](#pipelinepy)
7. [Design rationale — why this approach](#design-rationale--why-this-approach)
8. [Performance summary](#performance-summary)
9. [Known limitations](#known-limitations)

---

## Repository layout

```
ayeron/
├── tagss/              # Original full-frame photos from Google Drive (17 tags)
├── cropped/            # Manually cropped barcode regions (82 PNGs) — pipeline input
├── corrected/          # Visually upright + decoded-ready outputs (82 PNGs)
├── results/            # analysis_report.json + analysis_report.csv
├── utils.py            # Orientation detection & image geometry
├── decode.py           # Barcode decoding (pyzbar + preprocessing)
├── pipeline.py         # CLI orchestrator & reporting
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

### Directory details

| Directory / file | Role |
|------------------|------|
| **`tagss/`** | Raw photographs of physical barcode tags (JPEG), as provided in the assignment Google Drive. These are **not** processed automatically; they are the **source material** used to produce manual crops. There are **17** original images, corresponding to **17 tag sessions** in the naming scheme. |
| **`cropped/`** | **Input to the pipeline.** Each file is a hand-cropped region containing one barcode instance. Naming: `{tag_id}_{crop_index}.png` (e.g. `1_2.png` = second crop from tag session 1). **82** images total. |
| **`corrected/`** | **Output images** after orientation correction. Same filenames as `cropped/`. Barcodes should appear with **vertical bars** and **text beneath** the symbol. |
| **`results/`** | **`analysis_report.json`** — full per-image metadata + summary statistics. **`analysis_report.csv`** — flat table for spreadsheets. |
| **`utils.py`** | Core CV: rotation, orientation angles, vertical-bar scoring, 180° text-below logic. |
| **`decode.py`** | Wrapper around **pyzbar** with 8 preprocessing variants and rotation fallbacks. |
| **`pipeline.py`** | End-to-end batch processor and report generator. |

### Crop naming convention

- **`{N}_{K}.png`** — `N` identifies which original tag session (1–17), `K` is the crop index when multiple barcodes appear on the same tag or sheet.
- Duplicate sessions (e.g. `8_*` and `9_*`, `10_*` and `11_*`) reflect repeated captures of the same physical layouts.

### Mapping crops to originals (by session ID)

Originals in `tagss/` are paired to crop prefix `N` by sorted filename order (1 → first file, 17 → last):

| Tag ID | Original file in `tagss/` |
|--------|---------------------------|
| 1 | `IMG_20260520_162128_175.jpg.jpeg` |
| 5 | `IMG_20260520_162151_776.jpg.jpeg` |
| 10 | `IMG_20260520_162448_466.jpg.jpeg` |
| 17 | `IMG_20260520_162838_273.jpg.jpeg` |

*(Full list: sort `tagss/` alphabetically; line index = tag ID.)*

---

## Sample results (visual)

The table below shows the processing chain for five representative crops. Paths are relative to the repo root.

| Tag ID | Original (`tagss/`) | Manual crop (`cropped/`) | Corrected (`corrected/`) | Decode result |
|--------|----------------------|--------------------------|--------------------------|---------------|
| **1_2** | ![orig1](tagss/IMG_20260520_162128_175.jpg.jpeg) | ![crop1](cropped/1_2.png) | ![corr1](corrected/1_2.png) | **CODE128** → `01100001` |
| **1_1** | ![orig1](tagss/IMG_20260520_162128_175.jpg.jpeg) | ![crop2](cropped/1_1.png) | ![corr2](corrected/1_1.png) | **CODE128** → `01101000` |
| **5_1** | ![orig5](tagss/IMG_20260520_162151_776.jpg.jpeg) | ![crop5](cropped/5_1.png) | ![corr5](corrected/5_1.png) | **CODE128** → `01101000` |
| **10_1** | ![orig10](tagss/IMG_20260520_162448_466.jpg.jpeg) | ![crop10](cropped/10_1.png) | ![corr10](corrected/10_1.png) | **CODE128** → `120-122-10` |
| **17_1** | ![orig17](tagss/IMG_20260520_162838_273.jpg.jpeg) | ![crop17](cropped/17_1.png) | ![corr17](corrected/17_1.png) | **EAN8** → `12345878` |

**Failed example:** `2_3.png` — orientation is corrected but **decode fails** (damage/glare/low contrast); see [Known limitations](#known-limitations).

| Stage | `2_3` |
|-------|--------|
| Crop | ![crop23](cropped/2_3.png) |
| Corrected | ![corr23](corrected/2_3.png) |
| Decode | *Failed* |

---

## Dependencies

### Python packages (`requirements.txt`)

| Package | Version | Purpose in this project |
|---------|---------|-------------------------|
| **opencv-python** | ≥ 4.5 | **Core image processing:** read/write images, Canny edges, Hough lines, Sobel gradients, affine rotation, CLAHE, thresholding, morphology, contours, `minAreaRect`. Used in both `utils.py` and `decode.py`. |
| **numpy** | ≥ 1.20 | **Array math:** gradient magnitudes, percentile masks, weighted circular means, report serialization. Foundation for all OpenCV operations. |
| **pyzbar** | ≥ 0.1.9 | **Barcode decoding:** wraps the ZBar library to read CODE128, CODE39, EAN-8/13, UPC, etc. Also provides **bounding boxes** used to locate text zones for 180° disambiguation. |
| **Pillow** | ≥ 9.0 | Listed for compatibility with common imaging stacks; **not imported directly** in the current code (OpenCV handles I/O). Optional if you extend the project with PIL-based tooling. |

### System dependency (required for pyzbar)

**ZBar** must be installed on the OS (not a pip package):

- **Windows:** Install [ZBar binaries](http://zbar.sourceforge.net/) or `vcpkg install zbar`; ensure DLLs are on `PATH`.
- **Linux:** `sudo apt install libzbar0`
- **macOS:** `brew install zbar`

Without ZBar, `import pyzbar` will fail at runtime.

### Standard library (no extra install)

`argparse`, `json`, `csv`, `pathlib`, `datetime`, `time`, `math`, `typing` — CLI, reporting, and typing in `pipeline.py` / `utils.py`.

---

## Installation & usage

```bash
cd C:\Saad\ayeron
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# Run full batch
python pipeline.py --input ./cropped --output ./corrected --report ./results
```

### CLI arguments

| Flag | Default | Description |
|------|---------|-------------|
| `--input` / `-i` | `./cropped` | Folder of cropped PNGs/JPEGs |
| `--output` / `-o` | `./corrected` | Where to save upright images |
| `--report` / `-r` | `./results` | Where to write JSON + CSV reports |

### Expected console output

Progress per file (`OK Decoded: …` or `FAIL`), then a summary block: decode rate, rotation stats, barcode types, and paths to `analysis_report.json` / `.csv`.

---

## Pipeline architecture

High-level flow from crop to report:

```mermaid
flowchart TB
    subgraph input [Input]
        C[cropped/*.png]
    end

    subgraph orient [utils.py - Orientation]
        V[find_visual_upright_rotation]
        R[rotate_image]
        F[should_flip_180 - text below zones]
        U[correct_to_upright]
    end

    subgraph decode_mod [decode.py - Decoding]
        P[decode_with_preprocessing]
        FB[try_decode_all_rotations - fallback]
    end

    subgraph output [Output]
        OUT[corrected/*.png]
        JSON[results/analysis_report.json]
        CSV[results/analysis_report.csv]
    end

    C --> U
    U --> V --> R --> F
    U --> P
    P -->|fail| FB --> U
    U --> OUT
    P --> JSON
    P --> CSV
    FB --> JSON
```

**Important design choice:** **Visual correctness is decoupled from decode success.** The saved image is always the output of `correct_to_upright()`, not “whatever angle pyzbar first accepted.” Decoding only validates and, on failure, suggests a coarse rotation hint before re-applying visual correction.

---

## Module reference

### `utils.py`

Responsible for **geometry and appearance** of the tag — making bars vertical and text below.

#### Image I/O & preprocessing

| Function | What it does |
|----------|----------------|
| `load_image(path)` | Loads BGR image via `cv2.imread`; raises if missing. |
| `to_grayscale(img)` | BGR → single channel for analysis. |
| `preprocess_for_barcode(img)` | CLAHE contrast + light Gaussian blur — shared with decode path for difficult symbols. |

#### Classical orientation estimators (angle **candidates**)

Each returns a **correction angle in degrees** (or `None`):

| Function | Technique | Intuition |
|----------|-----------|-----------|
| `detect_barcode_angle_hough(img)` | Canny + **Probabilistic Hough** on bar edges | Bar lines are parallel; weighted circular mean of line angles → rotate so bars align to vertical (90°). |
| `detect_barcode_angle_gradient(img)` | **Sobel** magnitude/phase on strong gradients | Edges perpendicular to bars dominate; upright ⇒ reading direction horizontal. |
| `detect_barcode_angle_minrect(img)` | Adaptive threshold + morphology + **largest contour** `minAreaRect` | Barcode block is a bright/dark blob; rectangle angle estimates skew. |

`get_best_orientation_angle(img)` runs all three and prefers **hough → gradient → minrect** (legacy helper; candidates are also fed into the scorer below).

#### Rotation utilities

| Function | What it does |
|----------|----------------|
| `normalize_angle(angle)` | Wraps angle to **[-180, 180]**. |
| `rotate_image(img, angle)` | Center rotation, **expanded canvas**, white border — avoids clipping corners after large rotations (~45° crops). |
| `snap_to_nearest_90(angle)` | Snaps to cardinal angles within tolerance (legacy; fine-tuning replaced strict snapping). |
| `is_nearly_upright(angle)` | True if correction angle ≈ 0°. |

#### Visual upright selection (primary method)

| Function | What it does |
|----------|----------------|
| `score_vertical_bars(gray)` | Ratio **‖∂I/∂x‖ / ‖∂I/∂y‖** — high when bars are vertical (horizontal transitions dominate). |
| `collect_rotation_candidates(img)` | Union of **0/90/180/270°** plus variants (±θ, 90−θ, …) from all three detectors. |
| `find_visual_upright_rotation(img)` | Scores every candidate with `score_vertical_bars`, then **±25° fine search** — handles diagonal phone photos (~45°). Returns `(angle, score, "vertical_structure")`. |

This replaces “trust one detector sign” which often rotated the wrong way (e.g. +45° vs −45°).

#### 180° disambiguation (text below barcode)

| Function | What it does |
|----------|----------------|
| `_horizontal_edge_energy(...)` | Sobel ∂/∂y energy in a rectangle — highlights **horizontal text strokes**. |
| `score_text_below_zones(gray, rect)` | Compares text-band energy **above vs below** the pyzbar bounding box (not whole image — avoids glare on plastic). |
| `score_text_below(gray)` | Fallback: top 28% vs bottom 28% of image bands. |
| `_barcode_rect_from_image(img)` | Decodes once to get `rect` for zone layout. |
| `should_flip_180(img)` | Runs zone score on **0° and 180°**; picks orientation with **higher below/above ratio** (2% margin). |
| `correct_to_upright(img)` | **Main API:** `find_visual_upright_rotation` → rotate → `should_flip_180` → metadata dict (`rotation_angle`, `was_flipped_180`, `text_below_score`, …). |

---

### `decode.py`

Responsible for **reading** the symbol once the image is roughly upright.

| Function | What it does |
|----------|----------------|
| `decode_barcode(img)` | Single pass **pyzbar.decode** for CODE128, CODE39, EAN-8/13, UPC-A/E, I25, Codabar, CODE93. Returns `type`, `data`, `rect`, `quality`. |
| `decode_with_preprocessing(img)` | Tries **8 strategies** in order until one decodes: original, grayscale, CLAHE, Otsu, adaptive threshold, sharpen, 2× upscale, upscale+Otsu. Tags winning strategy on results. |
| `try_decode_both_orientations(img)` | Normal vs 180° decode (legacy helper; pipeline uses zone logic in `utils` instead). |
| `try_decode_all_rotations(img)` | **Fallback:** 0/90/180/270° plus ±1…±15° tweaks × all preprocess strategies — used only when upright decode fails. |

---

### `pipeline.py`

Orchestrates batch processing and reporting.

| Function | What it does |
|----------|----------------|
| `process_single_image(path, output_dir)` | Load → `correct_to_upright` → `decode_with_preprocessing` → on failure `try_decode_all_rotations` + re-`correct_to_upright` → save PNG → return rich dict. |
| `generate_summary(results)` | Aggregates success rate, rotation/flip counts, barcode types, strategies, failures. |
| `print_report(summary, results)` | Human-readable console table. |
| `main()` | argparse, directory scan, batch loop, write JSON (with `NumpyEncoder`) and CSV. |

#### Per-image result fields (JSON)

- **Orientation:** `final_rotation_applied`, `was_flipped_180`, `vertical_score`, `text_below_score`, `method`
- **Decoding:** `barcode_type`, `barcode_data`, `decode_strategy`, `success`
- **Status:** `success`, `decode_failed`, `success (fallback rotation)`, `error`

---

## Design rationale — why this approach

### 1. No trained detector (per assignment)

Tags are **manually cropped**; the code focuses on **orientation + decode**, not object detection. This matches the brief and keeps the solution auditable.

### 2. Two-stage rotation (arbitrary angle + 180°)

| Stage | Problem solved |
|-------|----------------|
| **Fine rotation** (~−45° … +45° and cardinals) | Phone photos and crops are rarely axis-aligned; a single 90° quantization is insufficient. |
| **180° flip** | Barcodes are 180° symmetric to scanners — **decode alone cannot distinguish upright vs upside-down**. Human-readable text position breaks the symmetry. |

### 3. Optimize for **visual structure**, not decode angle

Early versions rotated to whatever angle pyzbar accepted, which produced **decodable but upside-down** outputs.  
Now **`score_vertical_bars`** and **text-zone ratios** define “upright,” so saved images match human expectation (bars vertical, text below).

### 4. Multiple weak detectors + search beats one formula

Hough, gradient, and minAreaRect **disagree in sign** on skewed labels. Generating many candidates and **scoring the rendered result** is more robust than `correction = 90° − θ` from a single θ.

### 5. Preprocessing cascade for decode only

Glare, plastic wrap, and scale vary across tags. An ordered cascade (cheap → expensive) maximizes **98.8% decode rate** without running 8 transforms when the first pass succeeds.

### 6. Why not deep learning?

- No training data or GPU requirement in the brief.  
- Classical CV is **fast, explainable**, and sufficient for 1D barcodes on controlled crops.  
- A detector could be added later **upstream** of this pipeline without changing core logic.

---

## Performance summary

Latest full run on **82** crops (`results/analysis_report.json`):

| Metric | Value |
|--------|--------|
| **Decode success** | **81 / 82 (98.8%)** |
| **Failed** | `2_3.png` only |
| **Needed fine rotation** | 65 images |
| **Needed 180° flip** | 32 images |
| **Decode strategy** | 81 × `original` (after correction, raw image suffices) |
| **Barcode types** | CODE128 (45), EAN8 (19), CODE39 (14), EAN13 (3) |
| **Avg time per image** | ~1.9 s (Python + pyzbar on CPU) |

---

## Known limitations

1. **White padding after rotation** — `rotate_image` expands the canvas; corners are white. Optional post-step: crop to ink bounding box (not implemented).
2. **`2_3.png` decode failure** — likely physical damage or extreme glare; orientation is still attempted.
3. **Original ↔ crop mapping** — not stored in metadata; only implicit via tag ID and manual workflow.
4. **Single barcode per crop** — if multiple symbols appear, only the first successful decode is reported.
5. **ZBar / OS install** — environment-specific; document for anyone cloning the repo.

---

## Quick reference — file responsibilities

```
tagss/     → evidence / originals
cropped/   → YOU crop here (input)
pipeline.py → run this
corrected/ → deliverable images
results/   → metrics & tables for review
```

For questions or extensions (auto-crop, batch tag detection, GPU augmentation), the natural seam is **before** `cropped/` — this repo starts where manual crop ends.

---

*Documentation generated for the Ayeron CV barcode orientation & decoding project.*
