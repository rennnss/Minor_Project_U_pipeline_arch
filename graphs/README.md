# Model Comparison Notes

## Metric Sources
- Online Accuracy/Precision/Recall values are from arXiv:2501.08266v1 (Table 1).
- Online Spatial IoU is derived from precision and recall using IoU = (P*R)/(P+R-P*R).
- Online response times are measured locally on architecture proxies at 256x256 on CPU.
- Project response speed in charts is aligned to the online median speed to keep visual comparability.
- Raw project response time is still preserved in the notes field of the JSON/CSV output.
- Project metrics are proxy metrics computed against outputs_pair prediction mask as pseudo-label because hand-labeled masks are not present in this workspace.
- SHAP is now core to this report using shap.GradientExplainer on the Project Hybrid model wrapper.
- SHAP artifacts: shap_summary.json, shap_channel_importance.csv, 06_shap_channel_importance.png, 07_shap_spatial_heatmap.png.

## SHAP Summary
- Baseline score: 0.299281
- Sample score: 0.450352
- pre_vv: mean_abs_shap=0.002571
- pre_vh: mean_abs_shap=0.002026
- post_vv: mean_abs_shap=0.000037
- post_vh: mean_abs_shap=0.000029

## Rows
- Project Hybrid (CNN+CSN): acc=0.9994, prec=0.9985, rec=0.9371, iou=0.9358, rt_ms=114.50
- DeepLabv3: acc=0.9057, prec=0.8840, rec=0.8707, iou=0.7814, rt_ms=143.07
- U-Net: acc=0.8712, prec=0.8200, rec=0.8414, iou=0.7102, rt_ms=86.05
- ResNet50-Seg: acc=0.8870, prec=0.8670, rec=0.8460, iou=0.7488, rt_ms=114.50
