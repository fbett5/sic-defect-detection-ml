"""Build Exhibit 3.4 (Word) from a finished run of SiC_Proxy_Feasibility_2Day.ipynb.

Every number in the exhibit is read from the run folder. Nothing is typed by hand.

Usage (Colab, after the PILOT run finishes):
    !pip -q install python-docx
    !wget -q -O build_exhibit_3_4.py https://raw.githubusercontent.com/fbett5/sic-defect-detection-ml/main/tools/build_exhibit_3_4.py
    !python build_exhibit_3_4.py --run "/content/drive/MyDrive/sic-defect-ml/experiments/PILOT_<stamp>"

Optional:
    --notes notes.json        your own error-analysis prose (see NOTES_TEMPLATE below); without it
                              the exhibit keeps highlighted [brackets] where only you can write
    --prior-csv prior.csv     earlier development runs to list in the appendix
    --allow-smoke             build from a SMOKE run (watermarked, for checking layout only)

Writes <run>/Exhibit_3_4_draft.docx and <run>/exhibit_notes_template.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

NOTES_TEMPLATE = {
    "wm_observation": "One or two sentences on which classes were well separated and which were confused, "
                      "from your own reading of the confusion matrix.",
    "error_modes": ["Each failure mode you actually saw in the panels, e.g. 'defects smaller than ~15 px were missed'"],
    "panel_description": "Two or three sentences describing what the panels actually show.",
}
ACC = RGBColor(0x1F, 0x5F, 0x8B)
MUTE = RGBColor(0x5B, 0x68, 0x73)
WM_ORDER = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "none"]


# ------------------------------------------------------------------ helpers
def read_csv(p: Path):
    return pd.read_csv(p) if p.is_file() else None


def pkg_version(lock: Path, name: str) -> str | None:
    if not lock.is_file():
        return None
    for line in lock.read_text().splitlines():
        m = re.match(rf"^{re.escape(name)}==(\S+)", line.strip(), re.I)
        if m:
            return m.group(1)
    return None


def f3(v):
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return "—"


def pct(v):
    try:
        return f"{100 * float(v):.1f}%"
    except (TypeError, ValueError):
        return "—"


class Doc:
    def __init__(self, watermark: str | None):
        self.d = Document()
        st = self.d.styles["Normal"]
        st.font.name = "Calibri"
        st.font.size = Pt(10.5)
        for s, size in (("Heading 1", 14), ("Heading 2", 12)):
            self.d.styles[s].font.name = "Calibri"
            self.d.styles[s].font.size = Pt(size)
            self.d.styles[s].font.color.rgb = ACC
        sec = self.d.sections[0]
        sec.page_width, sec.page_height = Inches(8.5), Inches(11)
        for side in ("left_margin", "right_margin"):
            setattr(sec, side, Inches(1))
        sec.top_margin = sec.bottom_margin = Inches(0.9)
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = hp.add_run("Exhibit 3.4  ·  Festus Chirchir Bett" + (f"  ·  {watermark}" if watermark else ""))
        r.font.size = Pt(8)
        r.font.color.rgb = RGBColor(0xC0, 0x39, 0x2B) if watermark else MUTE
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._page_field(fp)
        self.placeholders = 0

    @staticmethod
    def _page_field(par):
        run = par.add_run("Page ")
        run.font.size = Pt(8)
        for code in ("PAGE",):
            r = par.add_run()
            r.font.size = Pt(8)
            b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin")
            i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = code
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
            r._r.append(b); r._r.append(i); r._r.append(e)

    def h1(self, s):
        self.d.add_heading(s, level=1)

    def h2(self, s):
        self.d.add_heading(s, level=2)

    def p(self, *parts, size=None, italic=False, align=None, color=None, space_after=6):
        """parts: str, or (str, 'b'|'i'|'ph') tuples. 'ph' = highlighted placeholder."""
        par = self.d.add_paragraph()
        par.paragraph_format.space_after = Pt(space_after)
        if align:
            par.alignment = align
        for part in parts:
            text, kind = (part, "") if isinstance(part, str) else part
            r = par.add_run(text)
            r.italic = italic or kind == "i"
            r.bold = kind == "b"
            if size:
                r.font.size = Pt(size)
            if color:
                r.font.color.rgb = color
            if kind == "ph":
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
                self.placeholders += 1
        return par

    def bullet(self, *parts):
        par = self.p(*parts)
        par.style = self.d.styles["List Bullet"]
        return par

    def table(self, header, rows, widths=None, font=9, numeric_from=1):
        t = self.d.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(header):
            c = t.rows[0].cells[i]
            c.text = ""
            r = c.paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(font)
            sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), "E6EEF4")
            c._tc.get_or_add_tcPr().append(sh)
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                par = cells[i].paragraphs[0]
                r = par.add_run(str(v)); r.font.size = Pt(font)
                if i >= numeric_from and numeric_from >= 0:
                    par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Inches(w)
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    def image(self, path: Path, width=6.0, caption=None):
        if path and path.is_file():
            self.d.add_picture(str(path), width=Inches(width))
            self.d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if caption:
                self.p(caption, size=8.5, italic=True, color=MUTE, align=WD_ALIGN_PARAGRAPH.CENTER)
            return True
        return False

    def page_break(self):
        self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ------------------------------------------------------------------ build
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="PILOT_<stamp> output folder")
    ap.add_argument("--notes", default=None)
    ap.add_argument("--prior-csv", default=None)
    ap.add_argument("--allow-smoke", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    env = json.loads((run / "environment.json").read_text()) if (run / "environment.json").is_file() else {}
    smoke = bool(cfg.get("smoke"))
    if smoke and not a.allow_smoke:
        sys.exit("This is a SMOKE run. Exhibit 3.4 must come from a PILOT run (SMOKE=False). "
                 "Use --allow-smoke only to preview the layout.")
    notes = json.loads(Path(a.notes).read_text()) if a.notes else {}
    (run / "exhibit_notes_template.json").write_text(json.dumps(NOTES_TEMPLATE, indent=2))
    lock = run / "requirements-lock.txt"
    v_ultra, v_mlflow = pkg_version(lock, "ultralytics"), pkg_version(lock, "mlflow")
    v_torch = env.get("torch") or pkg_version(lock, "torch")
    gpu = env.get("gpu") or "[GPU]"

    wm_runs = read_csv(run / "exhibit_3_4_wm811k_runs.csv")
    wm_rep = read_csv(run / "classification_report.csv")
    counts = read_csv(run / "class_counts.csv")
    history = read_csv(run / "wm811k" / "training_history.csv")
    preds = read_csv(run / "wm_test_predictions.csv")
    audit = json.loads((run / "wm_audit.json").read_text()) if (run / "wm_audit.json").is_file() else {}
    det = read_csv(run / "detect_summary.csv")
    panels = read_csv(run / "figures" / "panel_summary.csv")
    cats = cfg.get("categories", [])

    D = Doc("SMOKE TEST: NOT EVIDENCE" if smoke else None)
    ph = lambda s: (f"[{s}]", "ph")  # noqa: E731

    # ---------------- page 1: cover
    D.p(("EXHIBIT 3.4", "b"), size=12, color=ACC, space_after=4)
    D.p(("Preliminary Feasibility and Benchmark Results Using Public Proxy Datasets", "b"), size=18, space_after=6)
    run_date = cfg.get("created_utc", "")[:8]
    run_date = f"{run_date[:4]}-{run_date[4:6]}-{run_date[6:8]}" if len(run_date) == 8 else run_date
    D.p(f"Festus Chirchir Bett  ·  run {cfg.get('created_utc', '')}  ·  executed {run_date} (UTC)", size=10, color=MUTE,
        space_after=18)
    if smoke:
        D.p(("SMOKE TEST OUTPUT. One epoch on a small sample, to check that the code runs. These numbers are not "
             "results and must not be filed.", "b"), color=RGBColor(0xC0, 0x39, 0x2B))
    D.p(("Nature and limits of this exhibit. ", "b"),
        "The results below are preliminary, self-generated, and not peer-reviewed. They were produced using two "
        "publicly available proxy datasets, the WM-811K wafer-map dataset and the MVTec Anomaly Detection (MVTec AD) "
        "dataset, and are presented solely to demonstrate that the petitioner has implemented, instrumented, and "
        "evaluated the machine-learning pipeline described in the proposed endeavor.")
    D.p("Neither dataset is a silicon carbide failure-analysis dataset. WM-811K concerns wafer-level defect-pattern "
        "classification, not localized physical defects in device inspection imagery. MVTec AD concerns generic "
        "industrial objects and textures, not semiconductor devices. These results are not domain validation, and "
        "they are not offered as evidence that the methodology performs on silicon carbide inspection imagery. "
        "Closing that gap is the subject of the petitioner's planned future work (Petition §3.5).")
    D.page_break()

    # ---------------- page 2: purpose + datasets
    D.h1("§1 Purpose and method")
    D.p("This exhibit documents the petitioner's implementation of the baseline pipeline described in Sections 2.1 "
        "and 3.5.1 of the petition: dataset curation and splitting; training of a CNN-based classification model and "
        "YOLO-based object-detection models; systematic experiment tracking in MLflow; and evaluation against "
        "standard classification and detection metrics.")
    D.h1("§2 Datasets")
    n_lab = audit.get("labeled_rows")
    D.table(["Dataset", "What it is", "Used here for", "Not used for"], [
        ["WM-811K", "811,457 wafer maps from real fabrication; "
         + (f"{n_lab:,}" if n_lab else "about 172,950") + " with labels across eight defect patterns plus a normal class (none)",
         "Classification baseline; pipeline and MLflow instrumentation",
         "Object detection: WM-811K supplies one class label per wafer, not bounding boxes"],
        ["MVTec AD", "5,354 images across 15 object and texture categories with pixel-accurate defect masks; "
         "CC BY-NC-SA 4.0", f"Detection pilot on {len(cats)} categories ({', '.join(cats)}): mask regions converted to "
         "bounding boxes", "SiC imagery, SEM, OBIRCH, EMMI, thermal, or any device-level failure-analysis data"],
    ], widths=[0.9, 2.2, 1.7, 1.7], numeric_from=-1)
    D.p("WM-811K is a wafer-level defect-pattern classification dataset and is therefore not used for bounding-box "
        "detection. It establishes a reproducible classification baseline and validates the experiment-tracking "
        "pipeline. MVTec AD supplies pixel-level masks from which bounding boxes were derived to support a limited "
        "object-detection pilot. The distinction matters because the proposed endeavor's detection task, localizing "
        "candidate physical defects in SiC inspection imagery, is closer in structure to MVTec AD than to WM-811K, and "
        "neither is close to the target domain.")
    D.page_break()

    # ---------------- page 3: implementation
    D.h1("§3 Implementation and reproducibility")
    D.p(f"All experiments were run on a single {gpu} via Google Colab using PyTorch {v_torch or '[version]'}, "
        f"Ultralytics YOLOv8 {v_ultra or '[version]'}, and MLflow {v_mlflow or '[version]'}. Every run carries a unique "
        "MLflow run ID. Parameters and metrics are stored in the MLflow database; confusion matrices, classification "
        "reports, prediction panels and model weights are kept beside it with SHA-256 checksums "
        "(artifact_index.csv), and summaries are exported to exhibit_3_4_wm811k_runs.csv and "
        "exhibit_3_4_mvtec_runs.csv. The complete package-version list is in requirements-lock.txt.")
    if counts is not None:
        tot = counts.drop(columns=[counts.columns[0]]).sum()
        share = " / ".join(f"{100 * tot[s] / tot.sum():.1f}%" for s in ("train", "val", "test") if s in tot)
    else:
        share = "approximately 70/15/15"
    D.p(("Splits. ", "b"),
        f"WM-811K: approximately 70/15/15 (actual {share} train/validation/test), grouped so that all wafers from the "
        "same manufacturing lot, and any exact duplicate maps, fall in a single partition; seed "
        f"{cfg.get('seed')}. MVTec AD: for each category, original training-good, test-good and test-defective images "
        "were pooled, exact pixel duplicates removed, and each defect subtype (including good) split approximately "
        f"60/20/20 with seed {cfg.get('seed')}.")
    ep_wm = len(history) if history is not None else cfg.get("wm_epochs")
    D.p(("Hyperparameters. ", "b"),
        f"Classification: ImageNet-pretrained ResNet-18, {cfg.get('wm_size')}×{cfg.get('wm_size')} input (full wafer map "
        f"padded to square, nearest-neighbour resize), batch {cfg.get('wm_batch')}, {ep_wm} epochs, AdamW "
        "(learning rate 1e-4, weight decay 1e-4), class-weighted cross-entropy from training counts, checkpoint chosen "
        f"on validation macro-F1. Detection: YOLOv8n (COCO-pretrained), one class (defect), "
        f"{cfg.get('detect_size')}×{cfg.get('detect_size')} input, batch {cfg.get('detect_batch')}, up to "
        f"{cfg.get('detect_epochs')} epochs, early-stopping patience 10, one detector per category, deterministic mode.")
    D.p(("Metrics. ", "b"),
        "Classification: accuracy, macro-F1, weighted-F1, per-class precision/recall/F1, and confusion matrix. "
        "Detection: precision, recall, mAP@0.5 and mAP@0.5:0.95 per category (Ultralytics), plus counts of "
        f"true positives, false positives and false negatives at a confidence threshold of {cfg.get('conf')} fixed in "
        f"advance and one-to-one IoU matching at {cfg.get('match_iou')}, and the share of normal images that raise an "
        "alarm.")
    D.p(("Documented deviations. ", "b"),
        "First, WM-811K is a wafer-map classification dataset and is not used for object detection; the classifier is "
        "a CNN on the full rendered map rather than a YOLO classifier. Second, the MVTec AD experiments depart from the "
        "dataset's official unsupervised protocol by training on annotated defect images; they are a pipeline "
        "feasibility demonstration, not a reproduction of the published benchmark, and cannot be compared with "
        "official MVTec AD scores. Third, each connected region of a defect mask becomes one box; these are derived "
        "regions, not verified physical defect instances. Fourth, no hyperparameter search was performed and the test "
        "partitions were not used for any model or threshold selection.")
    D.page_break()

    # ---------------- page 4: WM-811K
    D.h1("§4 Classification baseline: WM-811K")
    if wm_runs is not None and len(wm_runs):
        r = wm_runs.iloc[0]
        D.table(["Model", "Test accuracy", "Macro-F1", "Weighted-F1", "Test wafers", "MLflow run ID"],
                [["ResNet-18 (ImageNet-pretrained)", pct(r.get("test_accuracy")), f3(r.get("test_macro_f1")),
                  f3(r.get("test_weighted_f1")), f"{int(r.get('test_n', 0)):,}", str(r.get("run_id", ""))[:12] + "…"]],
                widths=[1.8, 0.9, 0.8, 0.9, 0.9, 1.2])
    else:
        D.p(ph("WM-811K results missing: exhibit_3_4_wm811k_runs.csv not found in the run folder"))
    if wm_rep is not None:
        rep = wm_rep.set_index(wm_rep.columns[0])
        rows = [[c, f3(rep.loc[c, "precision"]), f3(rep.loc[c, "recall"]), f3(rep.loc[c, "f1-score"]),
                 f"{int(rep.loc[c, 'support']):,}"] for c in WM_ORDER if c in rep.index]
        D.p("Per-class results on the held-out test partition:", space_after=2)
        D.table(["Class", "Precision", "Recall", "F1", "Support"], rows, widths=[1.4, 1, 1, 1, 1])
    if counts is not None:
        c0 = counts.columns[0]
        D.p("Wafers per class and partition (class_counts.csv):", space_after=2)
        D.table([" "] + [c for c in counts.columns[1:]],
                [[r[c0]] + [f"{int(r[c]):,}" for c in counts.columns[1:]] for _, r in counts.iterrows()],
                widths=[1.4, 1, 1, 1])
    D.image(run / "confusion_matrix.png", 4.8, "Figure 3.4-1. WM-811K test confusion matrix (counts).")
    facts = []
    if preds is not None and len(preds):
        off = preds[preds.label != preds.prediction]
        top = off.groupby(["label", "prediction"]).size().sort_values(ascending=False).head(3)
        if len(top):
            facts.append("Most frequent confusions (true → predicted): " + "; ".join(
                f"{t} → {p_} ({n})" for (t, p_), n in top.items()) + ".")
    if wm_rep is not None:
        f1s = {c: float(rep.loc[c, "f1-score"]) for c in WM_ORDER if c in rep.index and c != "none"}
        if f1s:
            hi, lo = max(f1s, key=f1s.get), min(f1s, key=f1s.get)
            facts.append(f"Highest defect-class F1: {hi} ({f1s[hi]:.3f}); lowest: {lo} ({f1s[lo]:.3f}).")
    D.p("The class distribution is markedly imbalanced, and the petitioner reports macro-F1 alongside accuracy for that "
        "reason. " + " ".join(facts) + " ", notes.get("wm_observation") or ph(NOTES_TEMPLATE["wm_observation"]))
    D.page_break()

    # ---------------- page 5: MVTec
    D.h1("§5 Detection pilot: MVTec AD")
    if det is not None and len(det):
        rows = [[r.category, f3(r.ultralytics_precision), f3(r.ultralytics_recall), f3(r.map50), f3(r.map50_95)]
                for r in det.itertuples()]
        rows.append(["Mean", f3(det.ultralytics_precision.mean()), f3(det.ultralytics_recall.mean()),
                     f3(det.map50.mean()), f3(det.map50_95.mean())])
        D.table(["Category", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"], rows, widths=[1.5, 1, 1, 1, 1.1])
        D.p(f"At the predeclared confidence threshold of {cfg.get('conf')} (IoU {cfg.get('match_iou')}):", space_after=2)
        D.table(["Category", "Test images", "TP", "FP", "FN", "Precision", "Recall", "Normal images with an alarm"],
                [[r.category, int(r.test_images), int(r.tp), int(r.fp), int(r.fn), f3(r.panel_precision),
                  f3(r.panel_recall), pct(r.normal_image_alarm_rate)] for r in det.itertuples()],
                widths=[1.0, 0.7, 0.5, 0.5, 0.5, 0.75, 0.65, 1.1])
        spread = det.map50.max() - det.map50.min()
        D.p(f"mAP@0.5 ranges from {det.map50.min():.3f} ({det.loc[det.map50.idxmin(), 'category']}) to "
            f"{det.map50.max():.3f} ({det.loc[det.map50.idxmax(), 'category']}) across categories"
            + (". " if spread >= 0.1 else ", a narrow spread. ")
            + ("Performance varies substantially by category, which the petitioner considers the more informative "
               "finding: it indicates that detection difficulty depends on defect morphology, scale, and background "
               "texture rather than on the model architecture alone. This observation directly motivates the proposed "
               "endeavor's plan to evaluate the methodology separately across SiC imaging modalities rather than "
               "assuming a single model generalizes." if spread >= 0.1 else
               "With this few categories and a narrow spread, no conclusion about category dependence is drawn."))
    else:
        D.p(ph("MVTec AD results missing: run the notebook with RUN_MVTEC=True"))
    D.page_break()

    # ---------------- page 6: error analysis
    D.h1("§6 Error analysis")
    sub_facts = []
    for cat in cats:
        tp_ = read_csv(run / f"{cat}_test_predictions.csv")
        if tp_ is None or not len(tp_):
            continue
        g = tp_[tp_.subtype != "good"].groupby("subtype")[["tp", "fn"]].sum()
        g = g[g.tp + g.fn > 0]
        if len(g):
            g["recall"] = g.tp / (g.tp + g.fn)
            worst = g.recall.idxmin()
            sub_facts.append(f"{cat}: lowest recall on '{worst}' ({int(g.loc[worst, 'tp'])} of "
                             f"{int(g.loc[worst, 'tp'] + g.loc[worst, 'fn'])} regions found)")
    if sub_facts:
        D.p("Recall by defect subtype at the fixed threshold (computed from the per-image prediction files): "
            + "; ".join(sub_facts) + ".")
    modes = notes.get("error_modes")
    D.p("The petitioner reviewed model outputs across categories and identified the following failure modes:",
        space_after=2)
    if modes:
        for m in modes:
            D.bullet(m)
    else:
        D.bullet(ph("list only failure modes you actually saw, e.g. small defects missed, low-contrast defects on "
                    "textured backgrounds, spurious boxes at image borders, nearby defects merged into one box"))
    if panels is not None and len(panels):
        items = [r for r in panels.itertuples() if (run / "figures" / r.panel).is_file()]
        cols = 3
        t = D.d.add_table(rows=0, cols=cols)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for k in range(0, len(items), cols):
            cells = t.add_row().cells
            for j, r in enumerate(items[k:k + cols]):
                par = cells[j].paragraphs[0]
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                par.add_run().add_picture(str(run / "figures" / r.panel), width=Inches(1.95))
                cap = cells[j].add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cr = cap.add_run(f"Fig. 3.4-{k + j + 2}: {r.category}, {r.selection.replace('_', ' ')} "
                                 f"(TP {r.tp}, FP {r.fp}, FN {r.fn})")
                cr.italic = True; cr.font.size = Pt(7.5); cr.font.color.rgb = MUTE
        D.p("Green boxes: ground-truth defect regions. Red boxes: model predictions at the fixed threshold.",
            size=8.5, italic=True, color=MUTE, align=WD_ALIGN_PARAGRAPH.CENTER)
    D.p(notes.get("panel_description") or ph(NOTES_TEMPLATE["panel_description"]))
    D.p("These observations inform the human-in-the-loop design described in the petition: the model surfaces "
        "candidates, and a qualified engineer adjudicates. The error analysis is reported because an accurate account "
        "of where the pipeline fails is more useful to a future adopting laboratory than a headline metric alone.")
    D.page_break()

    # ---------------- page 7: limitations
    D.h1("§7 Limitations and non-claims")
    D.p("These results (i) use public proxy datasets, not SiC failure-analysis imagery; (ii) involve small-scale "
        "pilots, not production validation; (iii) have not been peer-reviewed; (iv) do not establish transfer to SEM, "
        "OBIRCH, EMMI, thermal, or SEM/EDX imagery; and (v) are offered only as evidence of implementation capability "
        "and methodological discipline. Each configuration was trained once with a single seed, so run-to-run "
        "variation is not reported here.")
    D.p("No SiC failure-analysis imagery was used. No proprietary employer data was used. The petitioner makes no claim "
        "that these results predict performance on silicon carbide inspection imagery. The proposed endeavor remains "
        "the SiC-specific work described in the petition.")

    # ---------------- page 8: appendix
    D.h1("§8 Appendix")
    allruns = read_csv(run / "all_mlflow_runs.csv")
    if allruns is not None and len(allruns):
        cols = [c for c in ("tags.mlflow.runName", "run_id", "status", "start_time") if c in allruns]
        D.p("MLflow runs in this execution (all_mlflow_runs.csv):", space_after=2)
        D.table([c.split(".")[-1] for c in cols], allruns[cols].astype(str).values.tolist(), font=7.5, numeric_from=-1)
    if a.prior_csv and Path(a.prior_csv).is_file():
        pr = pd.read_csv(a.prior_csv)
        D.p("Earlier development runs on WM-811K (separate code base and split; listed for completeness, not combined "
            "with the results above):", space_after=2)
        D.table(list(pr.columns), pr.astype(str).values.tolist(), font=7.5, numeric_from=-1)
    files = ["exhibit_3_4_wm811k_runs.csv", "exhibit_3_4_mvtec_runs.csv", "detect_summary.csv",
             "classification_report.txt", "class_counts.csv", "wm_split_manifest.csv", "figures/panel_summary.csv",
             "config.json", "environment.json", "requirements-lock.txt", "artifact_index.csv", "mlflow.db"]
    D.p("Files in the evidence package (run folder and its ZIP):", space_after=2)
    for f in files:
        D.bullet(f + ("" if (run / f).exists() else "  (not present in this run)"))
    D.bullet("Code: notebook SiC_Proxy_Feasibility_2Day.ipynb with executed outputs; repository "
             "github.com/fbett5/sic-defect-detection-ml")

    out = Path(a.out) if a.out else run / ("Exhibit_3_4_SMOKE_preview.docx" if smoke else "Exhibit_3_4_draft.docx")
    D.d.save(out)
    print(f"Wrote {out}")
    print(f"Highlighted placeholders left for you to write: {D.placeholders}"
          + ("" if a.notes else f"  (fill {run / 'exhibit_notes_template.json'} and rerun with --notes)"))


if __name__ == "__main__":
    main()
