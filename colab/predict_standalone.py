#!/usr/bin/env python
"""
predict_standalone.py — run an exported defect classifier on a folder of images, offline.

Needs only: torch, numpy, pillow (no timm, no Colab, no internet).

Usage
  python predict_standalone.py --model models/sem/sem_efficientnet_b0.torchscript.pt \
                               --images path/to/new_images --out results.csv

The JSON config written next to the model at export time (same name, .json) supplies the class
names, image size, temperature (calibration) and review-gate threshold.
Rows with status REVIEW should be checked by an engineer.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def load(model_path):
    model_path = Path(model_path)
    cfg_path = model_path.with_name(model_path.name.replace(".torchscript.pt", ".json"))
    cfg = json.loads(cfg_path.read_text())
    model = torch.jit.load(str(model_path), map_location="cpu").eval()
    return model, cfg


def preprocess(path, cfg):
    img = Image.open(path)
    img = img.convert("L").convert("RGB") if cfg.get("grayscale") else img.convert("RGB")
    resample = Image.NEAREST if cfg.get("interpolation") == "nearest" else Image.BILINEAR
    img = img.resize((cfg["img_size"], cfg["img_size"]), resample)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - np.array(cfg["mean"], np.float32)) / np.array(cfg["std"], np.float32)
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    model, cfg = load(args.model)
    files = sorted(p for p in Path(args.images).rglob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"No images found in {args.images}")
    T, gate = float(cfg.get("temperature", 1.0)), float(cfg.get("gate_threshold", 0.0))
    rows = []
    with torch.no_grad():
        for i in range(0, len(files), args.batch):
            chunk = files[i:i + args.batch]
            x = torch.stack([preprocess(p, cfg) for p in chunk])
            probs = torch.softmax(model(x) / T, 1).numpy()
            for p, pr in zip(chunk, probs):
                k = int(pr.argmax())
                rows.append({"file": str(p), "pred": cfg["classes"][k], "conf": round(float(pr[k]), 4),
                             "status": "AUTO" if pr[k] >= gate else "REVIEW"})
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    n_rev = sum(r["status"] == "REVIEW" for r in rows)
    print(f"{len(rows)} images -> {args.out}  ({n_rev} flagged for engineer review)")


if __name__ == "__main__":
    main()
