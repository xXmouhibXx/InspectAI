"""Evaluate a model on an MVTec-style test folder and print metrics for your README.

Expected layout (same as MVTec AD):
    <category>/test/good/*.png          -> should PASS
    <category>/test/<defect_type>/*.png -> should FAIL

    python evaluate.py --model ~/InspectAI/models/screw.pt --test datasets/mvtec_ad/screw/test
    python evaluate.py ... --save-examples reports/screw   # also writes heatmap examples
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, confusion_matrix

from inspectai.engine import InspectionModel, heatmap_overlay, list_images, pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--test", required=True, help="test folder with good/ and defect sub-folders")
    ap.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    ap.add_argument("--save-examples", default=None, help="folder to save heatmap examples")
    ap.add_argument("--apply-best-threshold", action="store_true",
                    help="store the threshold that best separates good/defect test images in the model")
    args = ap.parse_args()

    model = InspectionModel.load(args.model, pick_device(args.device))
    test_root = Path(args.test)
    y_true, scores, preds, per_type = [], [], [], {}
    out_dir = Path(args.save_examples) if args.save_examples else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    for sub in sorted(p for p in test_root.iterdir() if p.is_dir()):
        label = 0 if sub.name == "good" else 1
        for i, img_path in enumerate(list_images(sub, recursive=False)):
            r = model.predict(img_path)
            y_true.append(label)
            scores.append(r.raw_score)
            preds.append(int(r.is_defect))
            stats = per_type.setdefault(sub.name, [0, 0])
            stats[0] += int(r.is_defect == bool(label))
            stats[1] += 1
            if out_dir and i < 3:
                Image.fromarray(np.hstack([r.image, heatmap_overlay(r)])).save(
                    out_dir / f"{sub.name}_{img_path.stem}_{r.label}.png")

    y_true, scores, preds = np.array(y_true), np.array(scores), np.array(preds)
    auroc = roc_auc_score(y_true, scores) if len(set(y_true)) > 1 else float("nan")
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    acc = (tp + tn) / len(y_true)
    ms = [model.predict(list_images(test_root)[0]).inference_ms for _ in range(5)]

    # Threshold that maximises balanced accuracy on this labelled test set
    best_thr, best_bacc = model.info.threshold, -1.0
    if len(set(y_true)) > 1:
        for t in np.unique(scores):
            p = scores > t - 1e-9
            bacc = 0.5 * ((p & (y_true == 1)).sum() / (y_true == 1).sum()
                          + (~p & (y_true == 0)).sum() / (y_true == 0).sum())
            if bacc > best_bacc:
                best_thr, best_bacc = float(t) - 1e-6, float(bacc)

    report = {
        "model": model.info.name,
        "images": int(len(y_true)),
        "image_AUROC": round(float(auroc), 4),
        "accuracy_at_auto_threshold": round(float(acc), 4),
        "defects_caught (recall)": f"{tp}/{tp + fn}",
        "false_alarms": f"{fp}/{fp + tn}",
        "per_type_correct": {k: f"{c}/{n}" for k, (c, n) in per_type.items()},
        "avg_inference_ms": round(float(np.median(ms)), 1),
        "device": str(model.device),
        "auto_threshold": round(model.info.threshold, 4),
        "best_threshold_on_test": round(best_thr, 4),
        "balanced_accuracy_at_best_threshold": round(best_bacc, 4),
    }
    print(json.dumps(report, indent=2))
    if args.apply_best_threshold and best_bacc >= 0:
        model.info.threshold = best_thr
        model.info.extra["threshold_source"] = f"tuned on {test_root}"
        model.save(args.model)
        print(f"Threshold {best_thr:.4f} saved into {args.model}")
    if out_dir:
        (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
        print(f"Examples and metrics saved to {out_dir}")


if __name__ == "__main__":
    main()
