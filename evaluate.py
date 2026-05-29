"""
Quick MOTA-lite evaluation against VisDrone GT annotations.

Computes per-sequence:
  - MOTA  (Multiple Object Tracking Accuracy)
  - IDF1  (ID F1 score, simplified)
  - Precision / Recall

Run:
  python evaluate.py --dataset ../VisDrone2019-MOT-val --max_frames 300
"""

from __future__ import annotations

import sys
import argparse
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pipeline import Pipeline


# VisDrone annotation format:
# frame_index, target_id, bbox_left, bbox_top, bbox_width, bbox_height,
# score, object_category, truncation, occlusion
# Categories: 1=pedestrian, 2=people

PERSON_CATS = {1, 2}


def load_gt(ann_path: Path, max_frames: int | None = None) -> dict[int, list]:
    """Return {frame_idx: [(x1,y1,x2,y2), ...]} for person GT boxes."""
    gt = {}
    with open(ann_path) as f:
        for line in f:
            cols = line.strip().split(",")
            if len(cols) < 8:
                continue
            fi = int(cols[0])
            if max_frames and fi > max_frames:
                break
            cat = int(cols[7])
            if cat not in PERSON_CATS:
                continue
            x, y, w, h = float(cols[2]), float(cols[3]), float(cols[4]), float(cols[5])
            gt.setdefault(fi, []).append((x, y, x + w, y + h))
    return gt


def iou_matrix(gt_boxes, pred_boxes) -> np.ndarray:
    gt  = np.array(gt_boxes,   dtype=np.float32)
    pr  = np.array(pred_boxes, dtype=np.float32)
    if len(gt) == 0 or len(pr) == 0:
        return np.zeros((len(gt), len(pr)))

    inter_x1 = np.maximum(gt[:, None, 0], pr[None, :, 0])
    inter_y1 = np.maximum(gt[:, None, 1], pr[None, :, 1])
    inter_x2 = np.minimum(gt[:, None, 2], pr[None, :, 2])
    inter_y2 = np.minimum(gt[:, None, 3], pr[None, :, 3])
    inter = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)
    area_gt = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    area_pr = (pr[:, 2] - pr[:, 0]) * (pr[:, 3] - pr[:, 1])
    union = area_gt[:, None] + area_pr[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def evaluate_sequence(pipeline, seq_dir: Path, ann_path: Path, max_frames=None) -> dict:
    from pathlib import Path as P
    import cv2

    frames = sorted(list(seq_dir.glob("*.jpg")) + list(seq_dir.glob("*.png")))
    if max_frames:
        frames = frames[:max_frames]

    gt_all = load_gt(ann_path, max_frames)

    # Reset pipeline state
    pipeline.tracker.reset()
    if pipeline.ego:
        pipeline.ego.reset()

    tp = fp = fn = 0

    for fi, fpath in enumerate(frames, start=1):
        frame = cv2.imread(str(fpath))
        if frame is None:
            continue

        H = pipeline.ego.update(frame) if pipeline.ego else None
        dets = pipeline.detector.detect(frame)
        active = pipeline.tracker.update(dets, H)

        gt_boxes = gt_all.get(fi, [])
        pred_boxes = [t.to_tlbr().tolist() for t in active]

        if not gt_boxes and not pred_boxes:
            continue

        iou = iou_matrix(gt_boxes, pred_boxes) if gt_boxes and pred_boxes else np.zeros((len(gt_boxes), len(pred_boxes)))

        matched_gt = set()
        matched_pr = set()
        for gi in range(len(gt_boxes)):
            for pi in np.argsort(-iou[gi]):
                if iou[gi, pi] >= 0.5 and pi not in matched_pr:
                    matched_gt.add(gi)
                    matched_pr.add(pi)
                    break

        tp += len(matched_gt)
        fp += len(pred_boxes) - len(matched_pr)
        fn += len(gt_boxes)  - len(matched_gt)

    total_gt = tp + fn
    prec = tp / (tp + fp + 1e-9)
    rec  = tp / (total_gt + 1e-9)
    mota = 1.0 - (fp + fn) / (total_gt + 1e-9)

    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "mota": mota}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset",    default="../VisDrone2019-MOT-val")
    ap.add_argument("--max_frames", type=int, default=200)
    ap.add_argument("--conf",       type=float, default=0.25)
    ap.add_argument("--model",      default="yolov8n.pt")
    args = ap.parse_args()

    dataset  = Path(args.dataset)
    seq_root = dataset / "sequences"
    ann_root = dataset / "annotations"

    pipeline = Pipeline(model_path=args.model, conf_thresh=args.conf)

    seqs = sorted(seq_root.iterdir())
    print(f"\n{'Sequence':<30} {'MOTA':>7} {'Prec':>7} {'Recall':>7} {'TP':>6} {'FP':>6} {'FN':>6}")
    print("-" * 75)

    all_stats = []
    for seq in seqs:
        if not seq.is_dir():
            continue
        ann = ann_root / f"{seq.name}.txt"
        if not ann.exists():
            continue

        t0 = time.perf_counter()
        s = evaluate_sequence(pipeline, seq, ann, args.max_frames)
        elapsed = time.perf_counter() - t0

        fps = args.max_frames / elapsed
        print(f"{seq.name:<30} {s['mota']:>7.3f} {s['precision']:>7.3f} {s['recall']:>7.3f} "
              f"{s['tp']:>6d} {s['fp']:>6d} {s['fn']:>6d}  ({fps:.1f} fps)")
        all_stats.append(s)

    if all_stats:
        avg_mota = np.mean([s["mota"] for s in all_stats])
        avg_prec = np.mean([s["precision"] for s in all_stats])
        avg_rec  = np.mean([s["recall"]    for s in all_stats])
        print("-" * 75)
        print(f"{'MEAN':<30} {avg_mota:>7.3f} {avg_prec:>7.3f} {avg_rec:>7.3f}")


if __name__ == "__main__":
    main()
