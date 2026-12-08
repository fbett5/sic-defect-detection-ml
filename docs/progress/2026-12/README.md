# Progress report: December 7, 2026

First results on real public data from the Colab notebooks in [`colab/`](../../../colab/).
The full write-up is the [technical report (PDF)](SiC_Defect_Detection_Technical_Report.pdf).

**All MLflow runs:** [open the runs page](https://htmlpreview.github.io/?https://github.com/fbett5/sic-defect-detection-ml/blob/main/docs/progress/2026-12/mlflow_runs.html)
([source](mlflow_runs.html)). It lists every experiment and run with its status,
parameters, scores and training curves. It is a snapshot of `MyDrive/sic-defect-ml/mlruns`;
to browse the live store, see [colab/README.md](../../../colab/README.md#viewing-mlflow).

## Phase 1: WM-811K wafer-map classification

| Model | Macro-F1 | Balanced acc. | Accuracy | Worst-class recall |
|---|---|---|---|---|
| **ResNet-18** (64 px, 25 epochs) | **0.904** | **0.915** | 0.931 | 0.827 (Scratch) |
| YOLOv8n-cls (25 epochs) | 0.859 | 0.836 | 0.914 | 0.575 (Scratch) |

The CNN wins on every defect class. The gap is largest on thin or small patterns:
Scratch, Donut and Loc. After temperature scaling, ResNet-18's ECE drops from 0.103 to 0.018.

## Phase 2: MVTec AD anomaly detection (PatchCore, Wide-ResNet-50-2)

| | Image AUROC | Pixel AUROC | AUPRO@0.3 |
|---|---|---|---|
| Mean of 11 categories | 0.988 | 0.974 | 0.898 |
| Texture categories (carpet, grid, tile, wood) | 0.984 | 0.962 | 0.866 |
| Object categories | 0.991 | 0.982 | 0.916 |

Detection is near ceiling. Localization is weakest on tile (AUPRO 0.794) and wood (0.849).
Textures are the closest public analogue to SiC surfaces, so this is the area to improve.

## Not finished yet

- **Notebook 03 (YOLO detection):** trained on CPU and stopped before the first epoch.
  Re-run on a GPU.
- **Notebook 04 (SEM classifier):** not run.
- **MVTec:** 4 categories missing (hazelnut, leather, metal_nut, pill).
- **Phase 1 vs. plan:** ResNet-18 at 64 px with one seed, instead of EfficientNet-B3 / ResNet-50
  at 224 px over 5 seeds. The lot-grouped split still needs to be confirmed.

## Files

| File | Contents |
|---|---|
| `SiC_Defect_Detection_Technical_Report.pdf` | 7-page technical report |
| `mlflow_runs.html` | All MLflow experiments and runs |
| `metrics/comparison.csv` | Phase 1 summary |
| `metrics/metrics_resnet18.json`, `metrics/metrics_yolov8n_cls.json` | Phase 1 per-class test metrics |
| `metrics/yolov8n_cls_epochs.csv` | YOLOv8n-cls per-epoch training log |
| `metrics/patchcore_wide_resnet50_2.csv` | Phase 2 per-category results |
| `mlflow_screenshots/` | The MLflow dashboard for these runs |

Model weights (`.pt` files) stay on Drive; they are too large for git.
