# Design2Code Gaps and Issues Status

## All Critical Issues RESOLVED

### 1. [FIXED] Broken Data Flow for Reference HTML
**Previous Status:** CRITICAL REGRESSION
**Resolution:** Field name mismatch fixed in `swe_rl/tasks/spec.py`

The issue was:
- Builder wrote `reference_html_path` to metadata.json
- TaskSpec read `reference_html` (wrong field name)
- Evaluator expected `reference_html_path`
- Result: reference HTML path was `None` at evaluation time

**Fix Applied:**
- Changed `reference_html` to `reference_html_path` throughout TaskSpec:
  - Field declaration (line 89)
  - `to_dict()` output (line 242)
  - `from_dict()` input (line 305)

**Verification:** Tests added in `tests/test_design2code_dataflow.py`

### 2. [DOCUMENTED] Task vs TaskSpec Architecture
**Status:** Architectural debt (not a bug)

Two task classes exist for different purposes:
- `Task` (task.py) - HuggingFace data loading during build phase
- `TaskSpec` (spec.py) - Runtime execution from task directories

This separation is intentional (Build/Execute pattern) and not causing issues.

### 3. [FIXED] Missing OCR Dependencies
- `tesseract-ocr` added to Dockerfile.ray-worker
- `pytesseract` added to pyproject.toml

### 4. [FIXED] SSIM Resizing Distortion
- `compute_ssim` now crops to viewport height instead of squishing
- Preserves aspect ratio for accurate visual comparison

### 5. [FIXED] Builder HTML Download
- Builder now downloads HTML via `hf_hub_download()`
- Saves to `reference.html` in task directory

### 6. [DOCUMENTED] Volume Mounts
- `HOST_PROJECT_DIR` required for sibling container mounts
- Documented in CLAUDE.md as "Gotcha 4"

## Validation Tests

Tests are in `tests/test_design2code_dataflow.py`:
- `test_reference_html_path_field_exists` - Verify field name is correct
- `test_from_dict_loads_reference_html_path` - Verify loading from metadata
- `test_to_dict_includes_reference_html_path` - Verify dict output
- `test_roundtrip_preserves_reference_html_path` - Full data flow test
- `test_loads_real_design2code_metadata_format` - Exact builder format test

Run tests:
```bash
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
    pytest tests/test_design2code_dataflow.py -v
```

## No Critical Gaps Remaining

All identified issues have been resolved or documented.
