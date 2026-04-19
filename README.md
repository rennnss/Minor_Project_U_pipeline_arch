# Flood Mapping + DII Intelligence Pipeline

End-to-end SAR flood intelligence stack for:

1. ingesting Sentinel-1 VV/VH GeoTIFFs,
2. running flood/change inference (CNN, CSN, or fused Hybrid),
3. computing Disaster Impact Index (DII),
4. producing machine-readable and human-readable reports,
5. generating comparison statistics and SHAP explainability artifacts.

This repository includes both CLI and Streamlit UI workflows.

## Repository Structure

```text
run_pipeline.py                      # CLI entrypoint
frontend_app.py                      # Streamlit UI
src/disaster_pipeline/
  cli.py                             # command parser + dispatch
  pipeline.py                        # high-level orchestration
  inference.py                       # scene/pair/hybrid inference
  modeling.py                        # model builders/loaders
  siamese_csn.py                     # Siamese CSN architecture
  dii.py                             # DII formulations
  reporting.py                       # final JSON/Markdown report writer
scripts/
  generate_model_comparison_graphs.py  # metrics + graphs + SHAP report assets
graphs/                              # rendered figures and metric tables
statistics/                          # stats snapshots (csv/json/readme)
```

## Pipeline Architecture

### 1) Input and Validation

- Input mode options:
  - folder inference (`infer`)
  - before/after pair (`infer-pair`)
  - hybrid pair (`infer-pair-hybrid`)
  - optional manifest fetch (`fetch-manifest`) and Sen1Floods11 fetch (`fetch-sen1`)
- Input checks enforce:
  - GeoTIFF is `[C,H,W]`
  - VV/VH availability (2-band expected; first two used if multi-band)
  - before/after spatial shape match for pair inference
  - range sanity (rejects display-styled high-range exports)

### 2) Model Layer

Implemented model families:

- **DeepLabV3-ResNet50 (CNN)**
  - Based on torchvision segmentation model
  - First conv adapted from RGB to 2 or 4 channels
  - Weights initialized from backbone mean channel
- **Siamese CSN**
  - Shared ResNet18 encoder (2-channel input)
  - Segmentation heads for before/after logits
  - Embedding projection head for pair distance
  - Pair output includes `distance` and feature maps

### 3) Inference Modes

- **CNN 2-pass delta mode** (`delta_2pass`)
  - run model on before and after separately
  - change probability: `clip(after_prob - before_prob, 0, 1)`
- **Siamese CSN mode** (`siamese-csn`)
  - pair forward pass
  - before/after logits + similarity distance
- **Direct 4-channel mode** (`direct_4ch`)
  - before and after concatenated as a single 4-channel tensor
- **Hybrid CNN+CSN mode** (`hybrid_cnn_csn`)
  - computes CNN and CSN change maps
  - gates CSN influence by similarity-derived confidence
  - fused change map and fused DII computed from pre/post features

### 4) DII Formulation

Core formula:

```text
DII_raw = (1/N) * sum_{g=1..N} sum_{i=1..k} phi_i_norm * abs((fbar_pre[g,i]+eps)/(fbar_post[g,i]+eps))
DII     = 100 * min(1, abs(1 - DII_raw))
```

With:

- `N`: connected impact groups
- `k = 4`: area ratio, confidence, compactness, stability
- `phi_norm = [0.50, 0.20, 0.20, 0.10]`

Outputs include severity bands (`Minimal`, `Low`, `Moderate`, `High`, `Critical`) and auxiliary diagnostics.

### 5) Reporting Layer

- Scene-level artifacts: `prob_map`, `pred_mask`, overlays, RGB previews, scene metadata
- Aggregate outputs:
  - `inference_results.json`
  - `final_report.json`
  - `final_report.md`
- Markdown report includes aggregate stats, formula section, ranked scenes, priority alert, and sources.

## Explainability and Statistical Reporting (Core)

`scripts/generate_model_comparison_graphs.py` now produces core analysis assets:

- model comparison metrics (`csv`/`json`)
- APR, IoU, response-time, radar, and heatmap figures
- SHAP explainability artifacts for Project Hybrid:
  - channel importance plot and csv/json summary
  - spatial SHAP heatmap

### Current Statistics Snapshot (shown on GitHub)

Source: `graphs/comparison_metrics.csv` and `graphs/shap_summary.json`.

#### Model Comparison Metrics

| Model | Accuracy | Precision | Recall | Spatial IoU | Response Time (ms) |
|---|---:|---:|---:|---:|---:|
| Project Hybrid (CNN+CSN) | 0.999362 | 0.998508 | 0.937132 | 0.935821 | 114.504812 |
| DeepLabv3 | 0.905700 | 0.884000 | 0.870700 | 0.781419 | 143.073687 |
| U-Net | 0.871200 | 0.820000 | 0.841400 | 0.710223 | 86.053208 |
| ResNet50-Seg | 0.887000 | 0.867000 | 0.846000 | 0.748819 | 114.504812 |

#### SHAP Channel Importance (Project Hybrid)

| Channel | Mean Abs SHAP |
|---|---:|
| pre_vv | 0.002571 |
| pre_vh | 0.002026 |
| post_vv | 0.000037 |
| post_vh | 0.000029 |

### Figures

#### Accuracy / Precision / Recall

![APR Comparison](graphs/01_accuracy_precision_recall.png)

#### Spatial Accuracy (IoU)

![IoU Comparison](graphs/02_spatial_accuracy_iou.png)

#### Response Time

![Response Time](graphs/03_response_time_ms.png)

#### Normalized Multi-Metric Radar

![Radar](graphs/04_radar_overview.png)

#### Normalized Metric Heatmap

![Heatmap](graphs/05_metric_heatmap.png)

#### SHAP Channel Importance

![SHAP Channel Importance](graphs/06_shap_channel_importance.png)

#### SHAP Spatial Heatmap

![SHAP Spatial Heatmap](graphs/07_shap_spatial_heatmap.png)

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Hybrid (recommended)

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

### CNN-only pair

```bash
python run_pipeline.py infer-pair \
  --before-tif input/flood_site_01_pre_2023-11-30_VVVH_2band.tif \
  --after-tif input/flood_site_01_post_2024-01-17_VVVH_2band.tif \
  --checkpoint Models/Flood_model.pt \
  --model-kind deeplab \
  --output-dir outputs_cnn_pair \
  --threshold 0.5 \
  --change-threshold 0.15 \
  --device cpu
```

### CSN-only pair

```bash
python run_pipeline.py infer-pair \
  --before-tif input/flood_site_01_pre_2023-11-30_VVVH_2band.tif \
  --after-tif input/flood_site_01_post_2024-01-17_VVVH_2band.tif \
  --checkpoint Models/SiameseCSN_model.pt \
  --model-kind siamese-csn \
  --output-dir outputs_csn_pair \
  --threshold 0.5 \
  --change-threshold 0.15 \
  --device cpu
```

## UI

```bash
streamlit run frontend_app.py
```

Supports checkpoint selection/upload, before/after upload, mode controls, live overlays, and downloadable reports.

## Key Outputs

```text
outputs_hybrid/
  inference/
    inference_results.json
    <scene_id>/
      scene_result.json
      flood_change_prob_map.npy
      pred_mask.npy
      overlay.png
  report/
    final_report.json
    final_report.md
```

## Notes

- Input quality strongly affects outputs; use true Sentinel-1 VV/VH bands, not styled RGB exports.
- For GPU inference, set `--device cuda` with CUDA-capable PyTorch.
- Additional statistical snapshots are also available in `statistics/`.
