"""
fa_utils.py — shared helpers for the sic-defect-ml Colab notebooks.

Contents
  1. Setup: seeding, device, MLflow helpers
  2. Classification: dataset helpers, training loop, metrics, calibration
  3. WM-811K: robust pickle loading + wafer-map -> PNG export
  4. MVTec AD: dataset loader
  5. PatchCore: anomaly detection (pure PyTorch + timm, no anomalib needed)
  6. Anomaly metrics: image/pixel AUROC, AUPRO (PRO up to FPR 0.3)
  7. Detection helpers: mask -> YOLO boxes
  8. Human-in-the-loop gate + HTML report
"""
from __future__ import annotations

import base64
import io
import json
import os
import random
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# 1. Setup
# --------------------------------------------------------------------------

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
    except ImportError:
        pass


def get_device():
    import torch
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"GPU: {name}")
        return torch.device("cuda")
    print("WARNING: no GPU found - Runtime > Change runtime type > A100 GPU")
    return torch.device("cpu")


def setup_kaggle(project_dir) -> bool:
    """Make the Kaggle CLI work. Checks, in order:
    1. Colab secret KAGGLE_API_TOKEN (key icon in Colab's left bar) - new-style token
    2. kaggle_token.txt in the project folder - the same token pasted into a text file
    3. kaggle.json in the project folder - legacy credentials file
    Returns True if credentials were found."""
    import shutil
    project_dir = Path(project_dir)
    token = None
    try:
        from google.colab import userdata  # only exists in Colab
        token = userdata.get("KAGGLE_API_TOKEN")
    except Exception:
        token = None
    txt = project_dir / "kaggle_token.txt"
    if not token and txt.exists():
        token = txt.read_text().strip()
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
        print("Kaggle token found (new-style API token).")
        return True
    src = project_dir / "kaggle.json"
    if src.exists():
        dst = Path.home() / ".kaggle" / "kaggle.json"
        dst.parent.mkdir(exist_ok=True)
        shutil.copy(src, dst)
        os.chmod(dst, 0o600)
        print("Kaggle legacy key (kaggle.json) installed.")
        return True
    print("No Kaggle credentials: add a Colab secret KAGGLE_API_TOKEN, or kaggle_token.txt / "
          f"kaggle.json in {project_dir}")
    return False


_MLFLOW_OK = [False]


def setup_mlflow(tracking_dir: str, experiment: str):
    """Point MLflow at a folder (e.g. on Google Drive) so runs survive Colab resets."""
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed - runs will not be tracked")
        return None
    Path(tracking_dir).mkdir(parents=True, exist_ok=True)
    # A plain folder store is the most reliable option on Google Drive (SQLite + Drive can
    # hit file-locking errors). Newer MLflow wants an explicit opt-in for folder stores.
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    uri = "file://" + str(Path(tracking_dir).resolve())
    try:
        mlflow.set_tracking_uri(uri)
        os.environ["MLFLOW_TRACKING_URI"] = uri
        mlflow.set_experiment(experiment)
        # Ultralytics' MLflow callback ignores mlflow.set_experiment() and names its
        # experiment after the training `project` folder (that is how ".../models/yolo_det"
        # and ".../models/wm811k/yolo_cls" appeared). It reads this variable first, so YOLO
        # runs now land in the same experiment as everything else.
        os.environ["MLFLOW_EXPERIMENT_NAME"] = experiment
    except Exception as e:  # never let tracking problems stop training
        print(f"MLflow disabled ({e.__class__.__name__}: {str(e)[:120]})")
        os.environ.pop("MLFLOW_TRACKING_URI", None)
        _MLFLOW_OK[0] = False
        return None
    _MLFLOW_OK[0] = True
    print(f"MLflow -> {uri}  (experiment: {experiment})")
    print(f"View runs later:  mlflow ui --backend-store-uri {uri}")
    return mlflow


@contextmanager
def mlflow_run(run_name: str, params: dict | None = None, tags: dict | None = None):
    """Context manager that works whether or not MLflow is installed."""
    try:
        import mlflow
    except ImportError:
        mlflow = None
    if mlflow is None or not _MLFLOW_OK[0]:
        yield None
        return
    with mlflow.start_run(run_name=run_name) as run:
        if params:
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        if tags:
            mlflow.set_tags(tags)
        yield run


def log_metrics(metrics: dict, step: int | None = None):
    try:
        import mlflow
        if _MLFLOW_OK[0] and mlflow.active_run():
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                                if v is not None and np.isfinite(v)}, step=step)
    except ImportError:
        pass


def log_artifact(path):
    try:
        import mlflow
        if _MLFLOW_OK[0] and mlflow.active_run():
            mlflow.log_artifact(str(path))
    except ImportError:
        pass


# --------------------------------------------------------------------------
# 2. Classification: metrics, training, calibration
# --------------------------------------------------------------------------

def classification_metrics(y_true, y_pred, class_names):
    from sklearn.metrics import (balanced_accuracy_score, classification_report,
                                 confusion_matrix, f1_score, accuracy_score)
    labels = list(range(len(class_names)))
    out = {
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }
    per_class = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    from sklearn.metrics import recall_score
    recalls = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    out["min_class_recall"] = float(np.min(recalls))
    for name, f, r in zip(class_names, per_class, recalls):
        out[f"f1_{name}"] = float(f)
        out[f"recall_{name}"] = float(r)
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                   digits=3, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return out, report, cm


def plot_confusion_matrix(cm, class_names, path=None, normalize=True, title="Confusion matrix"):
    import matplotlib.pyplot as plt
    cmn = cm.astype(float) / np.clip(cm.sum(1, keepdims=True), 1, None) if normalize else cm
    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(class_names), 0.8 + 0.6 * len(class_names)))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            v = cmn[i, j]
            ax.text(j, i, f"{v:.2f}" if normalize else int(v), ha="center", va="center",
                    color="white" if v > 0.5 * cmn.max() else "black", fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def class_weights_from_counts(counts, power: float = 0.5):
    """Inverse-frequency weights (power=0.5 -> sqrt, gentler than full inverse)."""
    counts = np.asarray(counts, dtype=float)
    w = (counts.sum() / np.clip(counts, 1, None)) ** power
    return w / w.mean()


def stratified_split(items, labels, val_frac=0.15, test_frac=0.15, seed=42):
    """Return train/val/test index arrays, stratified by label."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(items))
    tr, te = train_test_split(idx, test_size=test_frac, stratify=labels, random_state=seed)
    rel_val = val_frac / (1 - test_frac)
    tr, va = train_test_split(tr, test_size=rel_val, stratify=np.asarray(labels)[tr],
                              random_state=seed)
    return tr, va, te


def build_timm_classifier(name: str, num_classes: int, pretrained: bool = True, drop_rate=0.2):
    import timm
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes,
                             drop_rate=drop_rate)


def _batch_iter(loader, device):
    for x, y in loader:
        yield x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def amp_dtype(device):
    """bfloat16 on A100/L4/H100; float16 on older GPUs such as the T4 (no fast bf16)."""
    import torch
    if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def predict_logits(model, loader, device, amp=True):
    import torch
    model.eval()
    all_logits, all_y = [], []
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype(device),
                                         enabled=amp and device.type == "cuda"):
        for x, y in _batch_iter(loader, device):
            all_logits.append(model(x).float().cpu())
            all_y.append(y.cpu())
    return torch.cat(all_logits), torch.cat(all_y)


def train_classifier(model, train_loader, val_loader, class_names, device,
                     epochs=20, lr=1e-3, weight_decay=1e-4, class_weights=None,
                     label_smoothing=0.05, amp=True, ckpt_path="best.pt",
                     patience=6, mixup_alpha=0.0):
    """Standard fine-tuning loop. Picks the best epoch by validation macro-F1."""
    import torch
    import torch.nn as nn

    model.to(device)
    w = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * max(1, len(train_loader))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    use_amp = amp and device.type == "cuda"
    dtype = amp_dtype(device)
    # float16 needs loss scaling to avoid underflow; bfloat16 does not
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    best_f1, best_epoch, bad = -1.0, -1, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y in _batch_iter(train_loader, device):
            if mixup_alpha > 0:
                lam = np.random.beta(mixup_alpha, mixup_alpha)
                perm = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[perm]
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                out = model(x)
                if mixup_alpha > 0:
                    loss = lam * criterion(out, y) + (1 - lam) * criterion(out, y[perm])
                else:
                    loss = criterion(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * x.size(0)
            n += x.size(0)
        logits, yv = predict_logits(model, val_loader, device, amp)
        m, _, _ = classification_metrics(yv.numpy(), logits.argmax(1).numpy(), class_names)
        rec = {"epoch": epoch, "train_loss": run_loss / max(n, 1),
               "val_macro_f1": m["macro_f1"], "val_balanced_acc": m["balanced_acc"],
               "sec": time.time() - t0}
        history.append(rec)
        log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=epoch)
        flag = ""
        if m["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = m["macro_f1"], epoch, 0
            torch.save({"state_dict": model.state_dict(), "class_names": class_names,
                        "epoch": epoch, "val_macro_f1": best_f1}, ckpt_path)
            flag = "  <- best"
        else:
            bad += 1
        print(f"ep {epoch:3d} | loss {rec['train_loss']:.4f} | val F1 {m['macro_f1']:.4f} "
              f"| bal-acc {m['balanced_acc']:.4f} | {rec['sec']:.0f}s{flag}")
        if bad >= patience:
            print(f"Early stop (no val improvement for {patience} epochs)")
            break
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    print(f"Best epoch {best_epoch}: val macro-F1 {best_f1:.4f}")
    return model, history


def fit_temperature(logits, labels, max_iter=200):
    """Temperature scaling (Guo et al. 2017). Fit on VALIDATION logits only."""
    import torch
    import torch.nn.functional as F
    logits, labels = logits.float(), labels.long()
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def expected_calibration_error(probs, labels, n_bins=15):
    probs, labels = np.asarray(probs), np.asarray(labels)
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def softmax_np(logits, T=1.0):
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# --------------------------------------------------------------------------
# 3. WM-811K
# --------------------------------------------------------------------------

WM811K_CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
                  "Near-full", "Random", "Scratch", "none"]


def _patch_legacy_pandas_modules():
    """LSWMD.pkl was written with pandas 0.19 (2017). Modern pandas moved/removed
    some modules; alias them so the old pickle can find its classes."""
    import pandas as pd
    import pandas.core.indexes as idx
    import pandas.core.indexes.base as base
    import pandas.core.indexes.range as rng
    sys.modules.setdefault("pandas.indexes", idx)
    sys.modules.setdefault("pandas.indexes.base", base)
    sys.modules.setdefault("pandas.indexes.range", rng)
    try:
        import pandas.core.indexes.numeric  # noqa: F401  (pandas < 2)
    except ImportError:
        sys.modules["pandas.core.indexes.numeric"] = base
        sys.modules.setdefault("pandas.indexes.numeric", base)
        for legacy in ("Int64Index", "UInt64Index", "Float64Index"):
            if not hasattr(base, legacy):
                setattr(base, legacy, pd.Index)


def load_lswmd(path: str):
    """Load LSWMD.pkl on current pandas. Returns the raw DataFrame."""
    import pandas as pd
    try:
        return pd.read_pickle(path)
    except (ModuleNotFoundError, AttributeError, ImportError) as e:
        print(f"Standard load failed ({e!r}); applying legacy-pandas aliases...")
        _patch_legacy_pandas_modules()
        return pd.read_pickle(path)


def _label_of(ft):
    """failureType cells look like [['Center']] or [] (unlabeled)."""
    arr = np.asarray(ft, dtype=object).ravel()
    if arr.size == 0:
        return None
    v = arr[0]
    if isinstance(v, bytes):
        v = v.decode()
    return str(v)


def prepare_wm811k(df, max_none: int | None = 20000, seed=42):
    """Keep labeled maps, optionally cap the huge 'none' class. Returns (maps, labels)."""
    labels = [_label_of(x) for x in df["failureType"].values]
    keep = [i for i, l in enumerate(labels) if l in WM811K_CLASSES]
    maps = [df["waferMap"].values[i] for i in keep]
    labs = [labels[i] for i in keep]
    print("Labeled maps:", len(labs), dict(Counter(labs)))
    if max_none is not None:
        rng = np.random.default_rng(seed)
        none_idx = [i for i, l in enumerate(labs) if l == "none"]
        if len(none_idx) > max_none:
            drop = set(rng.choice(none_idx, len(none_idx) - max_none, replace=False).tolist())
            maps = [m for i, m in enumerate(maps) if i not in drop]
            labs = [l for i, l in enumerate(labs) if i not in drop]
            print(f"Capped 'none' to {max_none}:", dict(Counter(labs)))
    return maps, labs


def wafer_to_image(wmap, size=64):
    """0=outside wafer, 1=pass die, 2=fail die -> uint8 grayscale 0/127/255, resized."""
    import cv2
    m = np.asarray(wmap, dtype=np.uint8)
    img = (m * 127).clip(0, 255).astype(np.uint8)
    img[m == 2] = 255
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)


def export_wafer_folders(maps, labels, out_dir, size=64, seed=42, val_frac=0.15, test_frac=0.15):
    """Write out_dir/{train,val,test}/<class>/xxxx.png (ImageFolder + YOLO-cls layout)."""
    import cv2
    out = Path(out_dir)
    tr, va, te = stratified_split(maps, labels, val_frac, test_frac, seed)
    for split, ids in (("train", tr), ("val", va), ("test", te)):
        for c in WM811K_CLASSES:
            (out / split / c).mkdir(parents=True, exist_ok=True)
        for i in ids:
            cv2.imwrite(str(out / split / labels[i] / f"{i:06d}.png"), wafer_to_image(maps[i], size))
    counts = {s: len(i) for s, i in (("train", tr), ("val", va), ("test", te))}
    print("Exported:", counts, "->", out)
    return counts


# --------------------------------------------------------------------------
# 4. MVTec AD loader
# --------------------------------------------------------------------------

MVTEC_CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
                    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
                    "wood", "zipper"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def find_mvtec_root(search_dir):
    """Return the folder that directly contains the category folders."""
    search_dir = Path(search_dir)
    if not search_dir.exists():
        raise FileNotFoundError(f"No MVTec AD layout found under {search_dir}")
    for p in [search_dir, *search_dir.rglob("*")]:
        if p.is_dir() and any((p / c / "train" / "good").exists() for c in MVTEC_CATEGORIES):
            return p
    raise FileNotFoundError(f"No MVTec AD layout found under {search_dir}")


def prepare_mvtec(project_dir, local_dir, extra_dirs=()):
    """Get MVTec AD onto fast local disk and return its root folder. Looks for, in order:
    1. an already-prepared copy in local_dir (same Colab session)
    2. an unzipped MVTec folder on Drive (data/mvtec*, any extra_dirs, the 03_ML_Datasets copy)
    3. the zipped archive data/mvtec_anomaly_detection.tar.xz on Drive"""
    import shutil
    import tarfile
    project_dir, local_dir = Path(project_dir), Path(local_dir)
    try:
        return find_mvtec_root(local_dir)
    except FileNotFoundError:
        pass
    my_drive = project_dir.parent
    candidates = [*map(Path, extra_dirs),
                  project_dir / "data" / "mvtec", project_dir / "data" / "MVTecAD",
                  project_dir / "data" / "mvtec_anomaly_detection",
                  my_drive / "04_ML_&_Engineering_Projects" / "03_ML_Datasets" / "MVTecAD"]
    for c in candidates:
        if (c / "bottle" / "train").exists() or any((c / cat / "train").exists() for cat in MVTEC_CATEGORIES):
            cats = [x for x in MVTEC_CATEGORIES if (c / x / "train").exists()]
            print(f"Copying MVTec folder from Drive ({len(cats)} categories): {c}\n(takes ~5-15 min)...")
            dst = local_dir / "mvtec_anomaly_detection"
            for cat in cats:
                shutil.copytree(c / cat, dst / cat, dirs_exist_ok=True)
                print("  copied", cat)
            return dst
    archive = project_dir / "data" / "mvtec_anomaly_detection.tar.xz"
    if archive.exists():
        local_dir.mkdir(parents=True, exist_ok=True)
        print("Extracting MVTec archive (~5 min)...")
        with tarfile.open(archive) as tf:
            tf.extractall(local_dir)
        return find_mvtec_root(local_dir)
    raise FileNotFoundError("MVTec AD not found. Put the unzipped folder or the .tar.xz in "
                            f"{project_dir / 'data'}")


def mvtec_file_lists(root, category):
    root = Path(root) / category
    train = sorted((root / "train" / "good").glob("*.png"))
    test, masks, labels, types = [], [], [], []
    for d in sorted((root / "test").iterdir()):
        for f in sorted(d.glob("*.png")):
            test.append(f)
            types.append(d.name)
            if d.name == "good":
                masks.append(None); labels.append(0)
            else:
                masks.append(root / "ground_truth" / d.name / f"{f.stem}_mask.png")
                labels.append(1)
    return train, test, masks, labels, types


class ImageListDataset:
    """Images (+ optional masks), resize -> center crop -> ImageNet normalize."""

    def __init__(self, files, masks=None, resize=256, crop=224):
        self.files, self.masks = list(files), masks
        self.resize, self.crop = resize, crop

    def __len__(self):
        return len(self.files)

    def _prep(self, img, interp):
        import cv2
        img = cv2.resize(img, (self.resize, self.resize), interpolation=interp)
        o = (self.resize - self.crop) // 2
        return img[o:o + self.crop, o:o + self.crop]

    def __getitem__(self, i):
        import cv2
        import torch
        img = cv2.imread(str(self.files[i]), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self._prep(img, cv2.INTER_LINEAR).astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32))
        if self.masks is None:
            return x
        mp = self.masks[i]
        if mp is None or not Path(mp).exists():
            m = np.zeros((self.crop, self.crop), np.uint8)
        else:
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            m = (self._prep(m, cv2.INTER_NEAREST) > 127).astype(np.uint8)
        return x, torch.from_numpy(m)


# --------------------------------------------------------------------------
# 5. PatchCore (Roth et al., CVPR 2022) - compact implementation
# --------------------------------------------------------------------------

class PatchCore:
    """
    Trains on GOOD images only. Memory bank of locally-aware patch features from a
    frozen ImageNet backbone, reduced by greedy coreset. Test patch score = distance
    to nearest memory-bank patch. Image score = max patch score.
    """

    def __init__(self, backbone="wide_resnet50_2", out_indices=(2, 3), embed_dim=1024,
                 coreset_ratio=0.1, proj_dim=128, device=None, pretrained=True, seed=0):
        import timm
        import torch
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone_name, self.out_indices = backbone, tuple(out_indices)
        self.embed_dim, self.coreset_ratio, self.proj_dim = embed_dim, coreset_ratio, proj_dim
        self.seed = seed
        self.model = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                       out_indices=self.out_indices).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.memory_bank = None
        self.feat_hw = None

    def _embed(self, x):
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            feats = self.model(x.to(self.device))
            feats = [F.avg_pool2d(f.float(), 3, 1, 1) for f in feats]   # local neighbourhood
            h, w = feats[0].shape[-2:]
            feats = [feats[0]] + [F.interpolate(f, (h, w), mode="bilinear", align_corners=False)
                                  for f in feats[1:]]
            f = torch.cat(feats, 1)                                     # B, C, h, w
            b, c = f.shape[:2]
            f = f.permute(0, 2, 3, 1).reshape(-1, 1, c)
            f = F.adaptive_avg_pool1d(f, self.embed_dim).squeeze(1)     # B*h*w, D
        self.feat_hw = (h, w)
        return f, b

    def _greedy_coreset(self, feats):
        import torch
        n = feats.shape[0]
        k = max(1, int(n * self.coreset_ratio))
        if k >= n:
            return feats
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        proj = torch.randn(feats.shape[1], self.proj_dim, generator=g).to(feats.device) / self.proj_dim ** 0.5
        z = feats @ proj
        idx = [int(torch.randint(n, (1,), generator=g))]
        min_d = torch.cdist(z, z[idx[-1]:idx[-1] + 1]).squeeze(1)
        for _ in range(k - 1):
            i = int(torch.argmax(min_d))
            idx.append(i)
            min_d = torch.minimum(min_d, torch.cdist(z, z[i:i + 1]).squeeze(1))
        return feats[torch.tensor(idx, device=feats.device)]

    def fit(self, loader):
        import torch
        chunks = []
        for batch in loader:
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            f, _ = self._embed(x)
            chunks.append(f)
        feats = torch.cat(chunks)
        t0 = time.time()
        self.memory_bank = self._greedy_coreset(feats).contiguous()
        print(f"PatchCore memory bank: {feats.shape[0]} -> {self.memory_bank.shape[0]} patches "
              f"({time.time() - t0:.1f}s coreset)")
        return self

    def _nn_dist(self, f, chunk=4096):
        import torch
        out = []
        for i in range(0, f.shape[0], chunk):
            d = torch.cdist(f[i:i + chunk], self.memory_bank)
            out.append(d.min(1).values)
        return torch.cat(out)

    def predict(self, x, out_size=None, sigma=4.0):
        """Returns (image_scores [B], anomaly_maps [B,H,W]) as numpy arrays."""
        import torch.nn.functional as F
        from scipy.ndimage import gaussian_filter
        f, b = self._embed(x)
        s = self._nn_dist(f).reshape(b, 1, *self.feat_hw)
        out_size = out_size or tuple(x.shape[-2:])
        maps = F.interpolate(s, out_size, mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
        if sigma:
            maps = np.stack([gaussian_filter(m, sigma) for m in maps])
        img_scores = s.flatten(1).max(1).values.cpu().numpy()
        return img_scores, maps

    def save(self, path):
        import torch
        torch.save({"memory_bank": self.memory_bank.cpu(), "backbone": self.backbone_name,
                    "out_indices": self.out_indices, "embed_dim": self.embed_dim,
                    "feat_hw": self.feat_hw}, path)

    @classmethod
    def load(cls, path, device=None, pretrained=True):
        import torch
        ck = torch.load(path, map_location="cpu")
        pc = cls(ck["backbone"], ck["out_indices"], ck["embed_dim"], device=device,
                 pretrained=pretrained)
        pc.memory_bank = ck["memory_bank"].to(pc.device)
        pc.feat_hw = ck["feat_hw"]
        return pc


# --------------------------------------------------------------------------
# 6. Anomaly metrics
# --------------------------------------------------------------------------

def compute_aupro(masks, amaps, max_fpr=0.3, num_th=200):
    """Area under the PRO curve up to max_fpr, normalised to [0,1] (MVTec protocol)."""
    from skimage.measure import label as cc_label
    masks = np.asarray(masks).astype(bool)
    amaps = np.asarray(amaps, dtype=np.float32)
    if not masks.any():
        return float("nan")
    ths = np.linspace(amaps.min(), amaps.max(), num_th)[::-1]
    regions = []
    for m, a in zip(masks, amaps):
        lab = cc_label(m, connectivity=2)
        for r in range(1, lab.max() + 1):
            regions.append((a[lab == r]))
    neg = amaps[~masks]
    pros, fprs = [], []
    neg_sorted = np.sort(neg)
    for t in ths:
        fpr = 1.0 - np.searchsorted(neg_sorted, t, side="right") / neg_sorted.size
        pro = np.mean([(r > t).mean() for r in regions])
        fprs.append(fpr); pros.append(pro)
    fprs, pros = np.array(fprs), np.array(pros)
    keep = fprs <= max_fpr
    if keep.sum() < 2:
        return float("nan")
    f, p = fprs[keep], pros[keep]
    # extend to exactly max_fpr by interpolation
    nxt = np.argmax(fprs > max_fpr) if (fprs > max_fpr).any() else None
    if nxt is not None and nxt > 0:
        f0, f1, p0, p1 = fprs[nxt - 1], fprs[nxt], pros[nxt - 1], pros[nxt]
        p_end = p0 + (p1 - p0) * (max_fpr - f0) / max(f1 - f0, 1e-12)
        f, p = np.append(f, max_fpr), np.append(p, p_end)
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(_trapz(p, f) / max_fpr)


def anomaly_metrics(img_labels, img_scores, masks=None, amaps=None, pixel_subsample=2_000_000, seed=0):
    from sklearn.metrics import roc_auc_score
    out = {"image_auroc": float(roc_auc_score(img_labels, img_scores))}
    if masks is not None and amaps is not None:
        m = np.asarray(masks).astype(np.uint8).ravel()
        a = np.asarray(amaps, dtype=np.float32).ravel()
        if m.size > pixel_subsample:
            sel = np.random.default_rng(seed).choice(m.size, pixel_subsample, replace=False)
            m, a = m[sel], a[sel]
        out["pixel_auroc"] = float(roc_auc_score(m, a)) if m.any() else float("nan")
        out["aupro_0.3"] = compute_aupro(masks, amaps)
    return out


def best_f1_threshold(labels, scores):
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(labels, scores)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(t) else 0
    return float(t[i]) if len(t) else 0.5, float(f1[i])


# --------------------------------------------------------------------------
# 7. Detection helpers
# --------------------------------------------------------------------------

def mask_to_yolo_boxes(mask, cls_id=0, min_area=16, pad=2):
    """Binary mask -> list of YOLO lines 'cls cx cy w h' (normalised), one per blob."""
    import cv2
    m = (np.asarray(mask) > 0).astype(np.uint8)
    H, W = m.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    lines = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
        bw, bh = (x1 - x0) / W, (y1 - y0) / H
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


# --------------------------------------------------------------------------
# 8. Human-in-the-loop gate + HTML report
# --------------------------------------------------------------------------

def confidence_gate(probs, threshold):
    """Return (pred, conf, status) where status is AUTO or REVIEW."""
    probs = np.asarray(probs)
    conf, pred = probs.max(1), probs.argmax(1)
    status = np.where(conf >= threshold, "AUTO", "REVIEW")
    return pred, conf, status


def pick_gate_threshold(probs, labels, target_precision=0.95):
    """Lowest confidence threshold whose auto-accepted set reaches target precision."""
    probs, labels = np.asarray(probs), np.asarray(labels)
    conf, pred = probs.max(1), probs.argmax(1)
    best = None
    for t in np.linspace(0.3, 0.999, 300):
        m = conf >= t
        if m.sum() < 5:
            break
        prec = (pred[m] == labels[m]).mean()
        if prec >= target_precision:
            best = (float(t), float(prec), float(m.mean()))
            break
    if best is None:
        print(f"Target precision {target_precision} not reached - everything goes to review")
        return 1.01, float("nan"), 0.0
    print(f"Gate threshold {best[0]:.3f}: precision {best[1]:.3f}, auto-accept rate {best[2]:.1%}")
    return best


def _thumb_b64(img_or_path, max_side=160):
    import cv2
    img = cv2.imread(str(img_or_path)) if isinstance(img_or_path, (str, Path)) else img_or_path
    if img is None:
        return ""
    s = max_side / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf).decode() if ok else ""


def write_html_report(rows, out_path, title="FA Defect Report", summary: dict | None = None,
                      max_rows=300):
    """rows: list of dicts with keys image, pred, conf, status (+ optional true, heatmap)."""
    from datetime import datetime
    rows = sorted(rows, key=lambda r: (r.get("status") != "REVIEW", r.get("conf", 0)))
    counts = Counter(r["pred"] for r in rows)
    review = sum(r.get("status") == "REVIEW" for r in rows)
    head = f"""<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:system-ui,Arial;margin:24px;color:#222}}table{{border-collapse:collapse}}
td,th{{border:1px solid #ddd;padding:6px;font-size:13px;vertical-align:middle}}
.REVIEW{{background:#fff4e5}}.AUTO{{background:#eef8ee}}img{{display:block}}</style></head><body>
<h1>{title}</h1><p>Generated {datetime.now():%Y-%m-%d %H:%M} &middot; {len(rows)} images &middot;
<b>{review}</b> sent to engineer review</p>"""
    summ = ""
    if summary:
        summ = "<h2>Model / run</h2><table>" + "".join(
            f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in summary.items()) + "</table>"
    cnt = "<h2>Defect counts</h2><table><tr><th>Class</th><th>Count</th></tr>" + "".join(
        f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in counts.most_common()) + "</table>"
    body = ["<h2>Images (review queue first)</h2><table><tr><th>Image</th><th>Heatmap</th>"
            "<th>File</th><th>Prediction</th><th>Confidence</th><th>True</th><th>Status</th></tr>"]
    for r in rows[:max_rows]:
        im = _thumb_b64(r["image"])
        hm = _thumb_b64(r["heatmap"]) if r.get("heatmap") is not None else ""
        body.append(
            f"<tr class='{r.get('status','')}'><td>{'<img src=data:image/png;base64,'+im+'>' if im else ''}</td>"
            f"<td>{'<img src=data:image/png;base64,'+hm+'>' if hm else ''}</td>"
            f"<td>{Path(str(r['image'])).name}</td><td>{r['pred']}</td><td>{r.get('conf', 0):.3f}</td>"
            f"<td>{r.get('true', '')}</td><td>{r.get('status', '')}</td></tr>")
    body.append("</table></body></html>")
    Path(out_path).write_text(head + summ + cnt + "".join(body), encoding="utf-8")
    print("Report ->", out_path)
    return out_path


def overlay_heatmap(img_rgb_uint8, amap, alpha=0.45, vmax=None):
    import cv2
    a = amap.astype(np.float32)
    a = (a - a.min()) / max((vmax or a.max()) - a.min(), 1e-8)
    hm = cv2.applyColorMap((a.clip(0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    base = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(base, 1 - alpha, hm, alpha, 0)


def denormalize(x):
    """CHW ImageNet-normalized tensor -> HWC uint8 RGB."""
    a = x.detach().cpu().numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    return (a.clip(0, 1) * 255).astype(np.uint8)


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=float))
