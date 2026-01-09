# Design2Code Gaps and Issues Status

## Resolved Critical Issues

The following critical issues identified in previous reviews have been **RESOLVED**:

1.  **[FIXED] Missing Reference HTML**
    *   **Resolution:** `swe_rl/tasks/builders/design2code.py` now implements a robust mechanism to fetch ground truth HTML. It builds a webpage ID mapping from the HuggingFace repository and uses `hf_hub_download` to retrieve the corresponding `.html` files.
    *   **Impact:** This enables the system to compute advanced Design2Code metrics (Block Match, Text, Position, Color) which require element-level comparison against the reference DOM.

2.  **[FIXED] Missing OCR Dependencies**
    *   **Resolution:** `tesseract-ocr` has been added to `Dockerfile.ray-worker`, and `pytesseract` has been added to `pyproject.toml`.
    *   **Impact:** The text matching metric (`compute_text_match`) is now fully functional, allowing evaluation of text content preservation.

3.  **[FIXED] Destructive Image Resizing (SSIM Distortion)**
    *   **Resolution:** `swe_rl/rewards/ground_truth.py` `compute_ssim` logic has been updated to respect aspect ratios. Instead of forcing a fixed 1280x720 size, it now:
        1.  Resizes images to target width (1280px) while maintaining aspect ratio.
        2.  Crops both reference and generated images to the visible viewport height (top 720px or minimum common height).
    *   **Impact:** This eliminates the vertical distortion ("squishing") of long webpages, ensuring that SSIM scores accurately reflect visual similarity in the viewport.

## Current Status

The Design2Code integration is now technically complete and aligns with the project's evaluation goals.

*   **Data Loading:** Correctly fetches both visual (PNG) and structural (HTML) ground truth.
*   **Dependencies:** All necessary system and Python packages are declared and installed.
*   **Metrics:** Ground truth metrics (SSIM, CLIP, Block/Text/Color/Position match) are implemented with correct methodology.
*   **Architecture:** Adheres to the documented sibling-container architecture for evaluation.

## Remaining Minor Notes

*   **Volume Mounts:** The system still requires `HOST_PROJECT_DIR` environment variable for sibling container volume mounts. This is a documented architectural constraint ("Gotcha 4" in `CLAUDE.md`) and functions as designed.
*   **Static Analysis:** Minor type hinting warnings may persist but do not affect runtime behavior.

**No critical gaps requiring immediate intervention remain.**
