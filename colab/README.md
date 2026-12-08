# Colab notebooks (Nov–Dec 2026)

These notebooks are the Google Colab version of the project. They run from a Drive
folder, `MyDrive/sic-defect-ml/`, and share one helper module, `fa_utils.py`.
Results and models are saved back to Drive, so they survive a Colab reset.

| # | Notebook | What it does | Status (Dec 7, 2026) |
|---|---|---|---|
| 00 | `00_setup_colab.ipynb` | GPU check, Drive folders, installs, dataset download | Ran. WM-811K ready; MVTec added by hand |
| 01 | `01_wm811k_classifier.ipynb` | ResNet-18 vs YOLOv8n-cls on WM-811K | **Done.** Macro-F1 0.904 vs 0.859 |
| 02 | `02_mvtec_patchcore.ipynb` | PatchCore anomaly detection + heatmaps on MVTec AD | **Done** (11 categories, on CPU, ~12 h). Mean image AUROC 0.988 |
| 03 | `03_yolo_defect_detection.ipynb` | YOLO box detector + PatchCore → YOLO pipeline | Not finished: ran on CPU and stopped before epoch 1 |
| 04 | `04_sem_defect_classifier.ipynb` | SEM/optical FA classifier, calibration, review gate | Not run yet |

Full write-up: [docs/progress/2026-12](../docs/progress/2026-12/).

## How to run

1. Copy this folder's files to `MyDrive/sic-defect-ml/code/`.
2. In Colab choose **Runtime → Change runtime type → A100 GPU** (or T4) *before* running anything.
   Notebooks 02 and 03 ran on CPU last time because no GPU was attached.
3. Run `00_setup_colab.ipynb`, then the notebook you want **in the same session**.
   If the runtime restarts, re-run the setup cell at the top of the notebook
   (otherwise you get `ModuleNotFoundError: fa_utils`).

## Viewing MLflow

Runs are logged to `MyDrive/sic-defect-ml/mlruns`. To open the MLflow dashboard in Colab:

```python
!pip install -q mlflow
import os; os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
get_ipython().system_raw(
  "mlflow ui --backend-store-uri /content/drive/MyDrive/sic-defect-ml/mlruns --host 0.0.0.0 --port 5000 &")
import time; time.sleep(8)
from google.colab.output import serve_kernel_port_as_window
serve_kernel_port_as_window(5000)
```

Click the link it prints, then choose **Model training** at the top left.
A static copy of all runs so far is in
[docs/progress/2026-12/mlflow_runs.html](../docs/progress/2026-12/mlflow_runs.html).

## Changes from the Drive copy

- `fa_utils.setup_mlflow` now sets `MLFLOW_EXPERIMENT_NAME`. Before, Ultralytics' MLflow
  callback created its own experiments named after folder paths
  (`.../models/yolo_det`, `.../models/wm811k/yolo_cls`), so the YOLO runs did not
  appear under `wm811k-classification` or `mvtec-yolo-detection`.
  Copy the updated `fa_utils.py` back to Drive to use the fix.
