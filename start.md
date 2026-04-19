# Start Guide: Execute the Full Flood + DII Pipeline

This guide explains exactly how to run this project now that you already have trained models, where to get valid inputs, and how to inspect final results.

## 1) What You Need Before Running

- Python 3.10+ recommended
- Project dependencies installed
- At least one model checkpoint (CNN, CSN, or both)
- Valid Sentinel-1 VV/VH GeoTIFF input(s)

In this repository, you already have:

- CNN checkpoints in `Models/`
  - `Models/Flood_model.pt`
  - `Models/Flood_model_U.pt`
- CSN checkpoint in `Models/`
  - `Models/SiameseCSN_model.pt`
- Example input pair in `input/`
  - `input/flood_site_01_pre_2023-11-30_VVVH_2band.tif`
  - `input/flood_site_01_post_2024-01-17_VVVH_2band.tif`

## 2) Setup (One Time)

From project root:

```bash
pip install -r requirements.txt
```

Optional GPU run:

- Use `--device cuda` if your environment has a CUDA-enabled PyTorch install.
- Otherwise use `--device cpu`.

## 3) Where Inputs Come From

You have 4 practical options.

### Option A: Use Existing Local Inputs (Fastest)

Use the ready files already in `input/`.

### Option B: Export Your Own Before/After from Google Earth Engine

Use:

- `scripts/gee_s1_pre_post_export.js`

How:

1. Open https://code.earthengine.google.com/
2. Paste the script content.
3. Edit `CONFIG.aoi` and `CONFIG.eventDate`.
4. Optionally adjust windows (`preDays`, `postDays`, and fallback windows).
5. Run script.
6. In Tasks panel, click Run for pre and post export tasks.
7. Download GeoTIFFs from Google Drive folder `GEE_S1_Flood_Exports`.
8. Place them in `input/`.

### Option C: Fetch Dataset Assets from Sen1Floods11 via Pipeline

Use `fetch-sen1` / `run-all --fetch-sen1` commands if you want bulk benchmark imagery and splits.

### Option D: Manifest Download (CSV of URLs)

If you maintain URLs to TIFF files:

CSV format:

```csv
image_id,url
scene_001,https://example.com/scene_001.tif
scene_002,gs://bucket/scene_002.tif
```

Then use `fetch-manifest` or `run-all --manifest`.

## 4) Input Quality Requirements (Important)

Your model expects SAR-style values and shape conventions.

- GeoTIFF must be 2-band VV/VH (or multi-band where first two are VV,VH)
- Bands must not be duplicated RGB-style placeholders
- Values should be Sentinel-1 backscatter-like range (roughly dB-like), not styled 8-bit/16-bit visualization exports
- Before and after images must have the same spatial grid/shape for pair inference

If these are violated, inference may fail or return near-empty change.

## 5) Which Command Should You Run?

Use this decision:

- Only CNN checkpoint available: run CNN pair mode
- Only CSN checkpoint available: run CSN pair mode
- Both checkpoints available (recommended): run Hybrid (CNN+CSN fusion) and generate final DII report

## 6) Recommended Run (Hybrid, End-to-End)

This is the best command if you have both CNN and CSN models.

```bash
python run_pipeline.py run-all-hybrid \
  --cnn-checkpoint Models/Flood_model.pt \
  --csn-checkpoint Models/SiameseCSN_model.pt \
  --before-tif input/flood_site_01_pre_2023-11-30_VVVH_2band.tif \
  --after-tif input/flood_site_01_post_2024-01-17_VVVH_2band.tif \
  --output-root outputs_hybrid \
  --threshold 0.5 \
  --change-threshold 0.15 \
  --cnn-weight 0.6 \
  --distance-scale 0.3 \
  --device cpu
```

What this does:

1. Loads CNN and CSN checkpoints.
2. Runs before/after pair inference in both models.
3. Fuses change probability maps.
4. Computes fused DII from fused pre/post features.
5. Generates final report JSON + Markdown.

## 7) Single-Model Alternatives

### CNN pair only

```bash
python run_pipeline.py infer-pair \
  --before-tif input/flood_site_01_pre_2023-11-30_VVVH_2band.tif \
  --after-tif input/flood_site_01_post_2024-01-17_VVVH_2band.tif \
  --checkpoint Models/Flood_model.pt \
  --model-kind deeplab \
  --model-in-channels 2 \
  --output-dir outputs_cnn_pair \
  --threshold 0.5 \
  --change-threshold 0.15 \
  --device cpu
```

### CSN pair only

```bash
python run_pipeline.py infer-pair \
  --before-tif input/flood_site_01_pre_2023-11-30_VVVH_2band.tif \
  --after-tif input/flood_site_01_post_2024-01-17_VVVH_2band.tif \
  --checkpoint Models/SiameseCSN_model.pt \
  --model-kind siamese-csn \
  --model-in-channels 2 \
  --output-dir outputs_csn_pair \
  --threshold 0.5 \
  --change-threshold 0.15 \
  --device cpu
```

## 8) Where Results Are Saved

For hybrid run with `--output-root outputs_hybrid`:

- Inference summary:
  - `outputs_hybrid/inference/inference_results.json`
- Scene folder (name includes before and after IDs):
  - `outputs_hybrid/inference/<scene_id>/scene_result.json`
  - `outputs_hybrid/inference/<scene_id>/overlay.png`
  - `outputs_hybrid/inference/<scene_id>/before_rgb.png`
  - `outputs_hybrid/inference/<scene_id>/after_rgb.png`
  - `outputs_hybrid/inference/<scene_id>/flood_change_prob_map.npy`
  - `outputs_hybrid/inference/<scene_id>/pred_mask.npy`
- Final DII report:
  - `outputs_hybrid/report/final_report.json`
  - `outputs_hybrid/report/final_report.md`

## 9) How to View and Interpret Results

### Quick visual check

- Open `overlay.png` in VS Code.
- Red overlay indicates predicted flood-change mask on top of the after image view.

### Check final report

- Open `final_report.md` for readable summary.
- Open `final_report.json` for programmatic values.

### Check detailed hybrid diagnostics

Open scene metadata JSON:

- `pair_inference_mode` should be `hybrid_cnn_csn`
- `dii` is the fused DII used in the final report
- `hybrid.cnn_dii` and `hybrid.csn_dii` show component model DII values
- `hybrid.effective_cnn_weight` and `hybrid.effective_csn_weight` show fusion weights after CSN confidence gating
- `affected_area_ratio` gives changed-area fraction

## 10) Optional: Generate Report from Existing Inference JSON

If inference already exists and you only want the report:

```bash
python run_pipeline.py report \
  --inference-json outputs_hybrid/inference/inference_results.json \
  --output-dir outputs_hybrid/report \
  --project-name "Flood DII Final"
```

## 11) Common Issues and Fixes

- Error: band mismatch / invalid channels
  - Re-export as true VV/VH 2-band GeoTIFF (not visualization RGB)
- Error: before/after spatial mismatch
  - Reproject or clip both files to the exact same grid/resolution/extent
- Very low change output everywhere
  - Verify input dynamic range and band quality first
  - Then adjust `--change-threshold` (try 0.10 to 0.20 sweep)

## 12) Minimal Workflow Checklist

1. Confirm models exist in `Models/`.
2. Confirm input pair exists in `input/`.
3. Run hybrid command in Section 6.
4. Open `outputs_hybrid/report/final_report.md`.
5. Open `outputs_hybrid/inference/<scene_id>/overlay.png`.
6. If needed, inspect `scene_result.json` for fusion diagnostics.

## 13) Frontend App (Recommended for Daily Use)

This project now includes a full UI so you can run everything without manually typing long CLI commands.

Run from project root:

```bash
streamlit run frontend_app.py
```

What you can do in the frontend:

- Upload or select before/after GeoTIFFs
- Select CNN and/or CSN checkpoints from repository files
- Upload your own custom checkpoints
- Configure thresholds, fusion parameters, model channels, and device
- Run processing with status updates
- View overlay and report immediately in the browser
- Download `final_report.md` and `final_report.json`

Where frontend outputs are saved:

- Base folder defaults to `outputs_ui/`
- Each run creates `outputs_ui/ui_run_<timestamp>/`
- Inside each run folder:
  - `inference/inference_results.json`
  - `inference/<scene_id>/scene_result.json`
  - `inference/<scene_id>/overlay.png`
  - `report/final_report.md`
  - `report/final_report.json`
