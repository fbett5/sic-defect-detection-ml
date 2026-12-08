# SiC Defect Detection ML

Computer-vision models for semiconductor defect detection, built as a proxy
pipeline for SiC power-device inspection:

| Track | Dataset | Task | Models | Headline metrics |
|---|---|---|---|---|
| 1 | WM-811K wafer maps | 9-class pattern classification | ResNet / EfficientNet, YOLOv8-cls | macro-F1, balanced accuracy |
| 2 | MVTec AD | Unsupervised anomaly detection + localisation | PatchCore, PaDiM | image AUROC, pixel AUROC, PRO |
| 3 | DeepPCB (+ your own labelled SEM/optical images) | Defect **detection + localisation + classification** with engineer review | YOLOv8 detector + CNN second stage | mAP, P/R/F1, false alarms, misses, inference time |
| – | Your SEM images (folder per class) | Artifact classification (dirt, scratch, nanowire, ...) | ImageNet CNN fine-tuning | macro-F1 |

**Track 3 is the end-to-end pipeline:**
image → preprocessing → YOLO detection → defect localisation → CNN classification → engineer review → quantitative evaluation → automated report.
Start with [docs/DETECTION.md](docs/DETECTION.md); results and limitations are in
[docs/TECHNICAL_ANALYSIS.md](docs/TECHNICAL_ANALYSIS.md).

All runs log to MLflow so you can compare them in one dashboard.

## Latest progress (December 7, 2026)

| Phase | Result | Status |
|---|---|---|
| 1. WM-811K classification | ResNet-18 macro-F1 **0.904**, balanced acc. **0.915** (YOLOv8n-cls: 0.859 / 0.836) | First pass done |
| 2. MVTec AD anomaly detection | PatchCore mean image AUROC **0.988**, pixel AUROC 0.974, AUPRO 0.898 (11 categories) | First pass done |
| Detection pipeline (YOLO boxes) | Not trained yet: last attempt ran on CPU | To re-run on GPU |
| SEM classifier | Not run | Next |

- **[All MLflow runs](https://htmlpreview.github.io/?https://github.com/fbett5/sic-defect-detection-ml/blob/main/docs/progress/2026-12/mlflow_runs.html)**: every experiment and run, with scores, parameters and training curves
- [Technical report (PDF)](docs/progress/2026-12/SiC_Defect_Detection_Technical_Report.pdf) and [progress summary](docs/progress/2026-12/README.md)
- [Colab notebooks](colab/) that produced these results, and how to open MLflow from Colab

---

## 1. What you need

- **Python 3.11** (3.10–3.12 fine). Check with `python --version`.
- **RAM:** 16 GB recommended. Loading the full WM-811K pickle takes several GB.
- **GPU:** strongly recommended (NVIDIA + CUDA). A CPU works for the smoke test
  and for small runs, but a full ResNet-18 epoch on 120k wafers takes 20+ min
  on a laptop CPU vs. about a minute on a GPU. No GPU? Google Colab's free T4 works.
- **Disk:** ~3 GB for WM-811K, ~5 GB for MVTec AD.
- A **Kaggle account** (free) to download WM-811K.

## Run on Google Colab (free GPU)

Open `colab_runner.ipynb` in Colab: File > Open notebook > GitHub tab, search
`fbett5/sic-defect-detection-ml` (tick "Include private repos" if the repo is private).
Set Runtime > Change runtime type > **T4 GPU** and run the cells in order.

Training cells show a live dashboard while they run (progress, loss and score curves,
confusion matrix, sample predictions, GPU use), via `sicdefect.live.watch()`.

Data, MLflow history and checkpoints are saved to `MyDrive/WafferMap-811/` in
Google Drive. Put `LSWMD.pkl` there, or add `KAGGLE_USERNAME` / `KAGGLE_KEY` as
Colab secrets and the notebook downloads it. If the repo is private, also add a
`GITHUB_TOKEN` secret. The first cell of the notebook explains each one.

## Windows quick start (Festus's machine)

The data path is already set in `sicdefect/paths.py`:
`C:\Users\festu\Downloads\Sofia University\ML Projects\WafferMap-811`
(the scripts look inside that folder for `LSWMD.pkl`, including subfolders,
so extract the Kaggle zip there first).

In **PowerShell**:

```powershell
cd "C:\Users\festu\Downloads\Sofia University\ML Projects"
git clone https://github.com/fbett5/sic-defect-detection-ml.git
cd sic-defect-detection-ml

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# If activation is blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

nvidia-smi        # prints a GPU table? -> NVIDIA GPU present
# GPU:    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# No GPU: pip install torch torchvision
pip install -r requirements.txt

pytest -q tests                       # sanity check
python prepare_wm811k.py              # reads your WafferMap-811 folder
python train_cnn.py --limit 5000 --epochs 2   # quick real-data check
python train_cnn.py                   # full run
mlflow ui --backend-store-uri sqlite:///mlflow.db   # open http://127.0.0.1:5000
```

Data moved? Edit `WM811K_DEFAULT` in `sicdefect/paths.py`, set
`$env:WM811K_PATH = "D:\new\place"`, or pass `--pkl "D:\new\place"`.

## 2. Setup (one time)

```bash
git clone https://github.com/fbett5/sic-defect-detection-ml.git
cd sic-defect-detection-ml

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# NVIDIA GPU: install the CUDA build of PyTorch first (pick your CUDA version at pytorch.org)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

Check it works (takes ~10 s, no data needed):

```bash
pytest -q tests
```

## 3. Smoke test the whole pipeline on fake data (~2 min, CPU is fine)

Do this before downloading anything, so you know every script runs.

```bash
python tools/make_synthetic_wm811k.py
python prepare_wm811k.py --pkl data/raw/LSWMD_synthetic.pkl --out data/synthetic
python train_cnn.py --data data/synthetic/wm811k_64.npz --epochs 3 --experiment smoke
python train_yolo.py --data data/synthetic/yolo_64 --epochs 2 --experiment smoke
```

The synthetic patterns are easy, so near-perfect scores here only mean the
plumbing works.

## 4. Get the real WM-811K data

Download **LSWMD.pkl** from Kaggle ("WM-811K wafer map"), either in the browser
or with the Kaggle CLI:

```bash
pip install kaggle        # then put your API token in ~/.kaggle/kaggle.json
kaggle datasets download -d qingyi/wm811k-wafer-map -p data/raw --unzip
```

You should end up with `data/raw/LSWMD.pkl` (or anywhere else; see `sicdefect/paths.py`).

## 5. Run order

### Step 1 — prepare data (once)
```bash
python prepare_wm811k.py                                   # path from sicdefect/paths.py
python prepare_wm811k.py --pkl data/raw/LSWMD.pkl --size 64   # or give it explicitly
```
Keeps the ~173k labeled wafers, resizes to 64×64 (nearest-neighbour, so die
values stay 0/1/2), and splits **by lot** into train/val/test. It refuses to
continue if any lot lands in two splits. Check `data/processed/split_summary.csv`
and `data/processed/samples.png` before training.

### Step 2 — CNN baselines + imbalance ablation
```bash
python train_cnn.py --model resnet18 --imbalance weighted_sampler
python train_cnn.py --model resnet18 --imbalance focal
python train_cnn.py --model resnet18 --imbalance class_weights
python train_cnn.py --model resnet18 --imbalance none
python train_cnn.py --model efficientnet_b3 --imbalance <best one> --pretrained
python train_cnn.py --model resnet50        --imbalance <best one> --pretrained
```
Each run saves `outputs/<run>/best.pt`, a test report and a confusion matrix.

### Step 3 — YOLO on the identical split
```bash
python train_yolo.py --model yolov8n-cls.pt --epochs 30
python train_yolo.py --model yolov8s-cls.pt --epochs 30
```

### Step 4 — anomaly detection on MVTec AD
anomalib pins its own library versions, so give it its own environment:
```bash
python -m venv .venv-anomaly && source .venv-anomaly/bin/activate
pip install -r requirements-anomaly.txt
python run_anomaly.py --model patchcore                 # 5 texture categories
python run_anomaly.py --model padim
python run_anomaly.py --model patchcore --categories all
```
MVTec AD downloads automatically into `data/MVTecAD` on first run.

### Step 5 — predictions with root-cause hints
```bash
python predict.py --ckpt outputs/resnet18-weighted_sampler/best.pt \
                  --npz data/processed/wm811k_64.npz --n 10
```
Prints the predicted pattern plus candidate process causes from
`sicdefect/rootcause.py`. Edit that table as you learn what applies to your process.

## 6. View results

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open http://127.0.0.1:5000. Sort runs by `test_macro_f1` (WM-811K) or
`pixel_AUPRO` (MVTec).

**Judge WM-811K on macro-F1 and balanced accuracy, not accuracy.** About 85%
of wafers are `none`, so predicting `none` every time scores ~85% accuracy.
Choose models on **val** metrics; look at **test** only for the final comparison.

## 6b. Your own SEM images (transfer learning)

`train_sem.py` fine-tunes an ImageNet CNN on labelled SEM images of artifacts
(dirt, scratch, nanowire, ...). Put them in one folder per class:

```
SEM-artifacts/
    clean/  dirt/  scratch/  nanowire/   (.tif 8/16-bit, .png, .jpg, .bmp)
```

```bash
python train_sem.py --data SEM-artifacts --crop-bottom 0.07      # crop = SEM info bar height
python predict_sem.py --model outputs/sem-resnet18/model.pt --input new_images/ --heatmaps
```

- `model.pt` is the file to keep. It holds the weights, the class names and the
  preprocessing settings (image size, info-bar crop), so `predict_sem.py` needs nothing else.
- `model_ts.pt` is a TorchScript copy for use outside this repo:
  `torch.jit.load("model_ts.pt")`. Input: 1x3x224x224, grayscale repeated to 3 channels,
  ImageNet mean/std normalised (see `sicdefect/sem.py: preprocess`).
- `predict_sem.py` writes `predictions.csv` (class, confidence, top-3, needs_review),
  a gallery, and with `--heatmaps` Grad-CAM overlays showing where the model looked.
- Images under `--threshold` confidence (default 0.7) are flagged for human review.
  A new artifact type the model never saw will usually be flagged, but not always.
- Start from ImageNet weights, not the WM-811K model: 64 px pass/fail wafer grids carry
  nothing useful about SEM texture. Try `--model efficientnet_b0` or `convnext_tiny` once
  resnet18 works. Aim for 50+ images per class.
- Images of the same particle at several magnifications are near-duplicates: if they land
  in both train and test, the test score is too optimistic. Check `split.csv`.
- No data yet? `python tools/make_synthetic_sem.py` makes a fake set to test the pipeline.

## 6c. Track 3: detection, localisation and engineer review

```bash
bash reproduce_det.sh          # everything below, in order (QUICK=1 for a 2-epoch smoke run)
```

| step | script | config | output |
|---|---|---|---|
| curate dataset | `prepare_detection.py` | – | `data/det/deeppcb/` + `DATASET_CARD.md`, stats |
| train detector | `train_det.py` | `configs/det_deeppcb_{refdiff,gray}.yaml` | `outputs/det/<run>/weights/best.pt` |
| train classifier | `train_crop_cnn.py` | `configs/cnn_deeppcb_refdiff.yaml` | `outputs/cnn/<run>/model.pt` |
| benchmark + report | `evaluate_det.py` | – | `outputs/eval/<name>/report.html`, `metrics.json`, `cases.csv` |
| new images → review | `run_pipeline.py` | – | `review/index.html`, `batch_report.html`, `results.json` |
| review → labels | `ingest_review.py` | – | YOLO labels + `review_summary.json` |

Details, metric definitions and how to use it on your own SEM images: [docs/DETECTION.md](docs/DETECTION.md).

## 7. Layout

```
sicdefect/            library code
  wm811k.py           loading, lot-grouped split, dataset, dihedral augmentation
  metrics.py          macro-F1, balanced acc, defect recall, confusion plot
  losses.py           focal loss
  rootcause.py        pattern -> likely process causes
  utils.py            device selection, seeding, MLflow setup
  det/                Track 3: data (converters, splits, stats), preprocess, boxes, crops,
                      pipeline (YOLO -> CNN fusion), evaluate (mAP, P/R/F1, FP/FN), report, viz,
                      review_page.html (engineer review UI)
  sem.py              SEM artifact classification (train_sem.py / predict_sem.py)
  live.py             live training dashboard for notebooks
configs/              YAML configs for every detection/classification run
docs/                 DETECTION.md, TECHNICAL_ANALYSIS.md, MODEL_CARD.md, dataset-cards/
prepare_wm811k.py     Step 1
train_cnn.py          Step 2
train_yolo.py         Step 3
run_anomaly.py        Step 4
predict.py            Step 5
prepare_detection.py, train_det.py, train_crop_cnn.py, evaluate_det.py,
run_pipeline.py, ingest_review.py, reproduce_det.sh       Track 3
train_sem.py, predict_sem.py                               SEM artifact classifier
tools/make_synthetic_wm811k.py, tools/make_synthetic_sem.py   fake data for smoke tests
tests/                pytest unit tests
```

## 8. Troubleshooting

- **`LSWMD.pkl` won't load** (`No module named 'pandas.indexes'` or similar):
  the file was saved with a 2018 pandas. The loader has a compatibility shim; if
  that still fails, make a Python 3.10 env, `pip install "pandas<2"`, load it and
  re-save with `df.to_pickle("data/raw/LSWMD_v2.pkl")`, then use that file.
- **CUDA out of memory:** lower `--batch-size` (CNN) or `--batch` (YOLO).
- **DataLoader errors on Windows/macOS:** add `--workers 0`.
- **Want a quick run on real data:** `python train_cnn.py --limit 5000 --epochs 2`.
