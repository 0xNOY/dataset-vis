import json
import re
import base64
import io
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__, static_folder="static", static_url_path="/static")

DATASET_DIR = Path(__file__).parent / "dataset"
LABELS_DIR = DATASET_DIR / "labels"
IMAGES_DIR = DATASET_DIR / "images"
PREDICTIONS_FILE = DATASET_DIR / "model_predictions.jsonl"

# ── data loading ────────────────────────────────────────────────────────────

def load_label(image_stem: str) -> dict:
    """Load label JSON and return one entry per shape (no label merging)."""
    p = LABELS_DIR / f"{image_stem}.json"
    if not p.exists():
        return {}
    with open(p) as f:
        d = json.load(f)
    shapes = []
    for s in d.get("shapes", []):
        pts = s["points"]
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        shapes.append({
            "label": s["label"],
            "points": pts,
            "bbox": [min(xs), min(ys), max(xs), max(ys)],
        })
    return {
        "imageWidth": d["imageWidth"],
        "imageHeight": d["imageHeight"],
        "shapes": shapes,
    }


def parse_response(response: str, img_w: int, img_h: int) -> list[dict]:
    """Parse Qwen2.5-VL response into list of {label, bbox} in original pixel coords.

    Multiple comma-separated boxes within one object_ref are merged into one
    encompassing bbox.
    """
    pattern = r"<\|object_ref_start\|>(.*?)<\|object_ref_end\|><\|box_start\|>(.*?)<\|box_end\|>"
    results = []
    for label, coords_str in re.findall(pattern, response):
        nums = re.findall(r"<(\d+)>", coords_str)
        boxes = [nums[i:i+4] for i in range(0, len(nums), 4) if len(nums[i:i+4]) == 4]
        if not boxes:
            continue
        x1s = [int(b[0]) * img_w / 999 for b in boxes]
        y1s = [int(b[1]) * img_h / 999 for b in boxes]
        x2s = [int(b[2]) * img_w / 999 for b in boxes]
        y2s = [int(b[3]) * img_h / 999 for b in boxes]
        results.append({
            "label": label,
            "bbox": [min(x1s), min(y1s), max(x2s), max(y2s)],
        })
    return results


def load_all_data() -> list[dict]:
    records = []
    with open(PREDICTIONS_FILE) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            image_path = d["image"]  # e.g. raw_data/IMG_1905.png
            stem = Path(image_path).stem  # IMG_1905

            label_data = load_label(stem)
            img_w = label_data.get("imageWidth", 1)
            img_h = label_data.get("imageHeight", 1)

            predictions = parse_response(d["response"], img_w, img_h)

            gt_shapes = label_data.get("shapes", [])
            # Fallback: use gt field from jsonl if no label file
            if not gt_shapes:
                for bbox in d.get("gt", []):
                    gt_shapes.append({"label": "object", "bbox": bbox, "points": []})

            records.append({
                "stem": stem,
                "image_path": image_path,
                "imageWidth": img_w,
                "imageHeight": img_h,
                "gt": gt_shapes,
                "predictions": predictions,
            })
    return records


# ── IoU ─────────────────────────────────────────────────────────────────────

def iou(b1, b2) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter)


# ── matching ─────────────────────────────────────────────────────────────────

def match_predictions(gt_list, pred_list, iou_thresh=0.5):
    """
    Greedy matching by label + IoU.
    Returns (matches, unmatched_gt, unmatched_pred).
    Each match: {gt_idx, pred_idx, iou, label}.
    """
    matched_gt = set()
    matched_pred = set()
    matches = []

    # Build IoU matrix
    for pi, pred in enumerate(pred_list):
        best_iou = -1
        best_gi = -1
        for gi, gt in enumerate(gt_list):
            if gi in matched_gt:
                continue
            if gt["label"].lower() != pred["label"].lower():
                continue
            v = iou(pred["bbox"], gt["bbox"])
            if v > best_iou:
                best_iou = v
                best_gi = gi
        if best_gi >= 0 and best_iou >= iou_thresh:
            matches.append({
                "gt_idx": best_gi,
                "pred_idx": pi,
                "iou": best_iou,
                "label": pred["label"],
            })
            matched_gt.add(best_gi)
            matched_pred.add(pi)

    unmatched_gt = [gi for gi in range(len(gt_list)) if gi not in matched_gt]
    unmatched_pred = [pi for pi in range(len(pred_list)) if pi not in matched_pred]
    return matches, unmatched_gt, unmatched_pred


def compute_metrics(records, iou_thresh=0.5):
    """Per-image and aggregate metrics."""
    per_image = []
    all_tp = all_fp = all_fn = 0
    class_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for rec in records:
        gt = rec["gt"]
        preds = rec["predictions"]
        matches, unmatched_gt, unmatched_pred = match_predictions(gt, preds, iou_thresh)

        tp = len(matches)
        fp = len(unmatched_pred)
        fn = len(unmatched_gt)
        all_tp += tp; all_fp += fp; all_fn += fn

        iou_vals = [m["iou"] for m in matches]
        mean_iou = float(np.mean(iou_vals)) if iou_vals else 0.0

        for m in matches:
            class_stats[m["label"]]["tp"] += 1
        for pi in unmatched_pred:
            class_stats[preds[pi]["label"]]["fp"] += 1
        for gi in unmatched_gt:
            class_stats[gt[gi]["label"]]["fn"] += 1

        per_image.append({
            "stem": rec["stem"],
            "tp": tp, "fp": fp, "fn": fn,
            "num_gt": len(gt),
            "num_pred": len(preds),
            "mean_iou": round(mean_iou, 4),
            "iou_values": [round(v, 4) for v in iou_vals],
            "matches": matches,
            "unmatched_gt": unmatched_gt,
            "unmatched_pred": unmatched_pred,
        })

    precision = all_tp / (all_tp + all_fp) if (all_tp + all_fp) > 0 else 0
    recall = all_tp / (all_tp + all_fn) if (all_tp + all_fn) > 0 else 0

    # Simple mAP: per-class AP (binary: tp/(tp+fp+fn) per class averaged)
    ap_list = []
    for cls, s in class_stats.items():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        ap = (2 * p * r) / (p + r) if (p + r) > 0 else 0
        ap_list.append(ap)
        class_stats[cls]["precision"] = round(p, 4)
        class_stats[cls]["recall"] = round(r, 4)
        class_stats[cls]["f1"] = round(ap, 4)

    mAP = float(np.mean(ap_list)) if ap_list else 0.0

    return {
        "per_image": per_image,
        "summary": {
            "total_images": len(records),
            "total_gt": all_tp + all_fn,
            "total_pred": all_tp + all_fp,
            "tp": all_tp, "fp": all_fp, "fn": all_fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "mAP": round(mAP, 4),
        },
        "class_stats": {k: v for k, v in sorted(class_stats.items())},
    }


# ── visualization ─────────────────────────────────────────────────────────────

COLORS = {
    "tp_pred": (59, 130, 246),   # blue  - correct prediction
    "fp_pred": (220, 50, 50),    # red   - false positive
    "fn_gt":   (255, 165, 0),    # orange- missed GT
    "tp_gt":   (34, 197, 94),    # green - matched GT
}

MAX_VIS_DIM = 1800  # max side length for visualization
FONT_SIZE = 16      # fixed font size at output resolution
BOX_WIDTH = 3


def _load_font(size: int):
    for path in [
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _rects_overlap(a, b) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def _place_label(
    occupied: list,
    x1: float, y1: float, x2: float, y2: float,
    lw: float, lh: float,
    img_w: int, img_h: int,
    prefer_above: bool,
) -> tuple[int, int]:
    """Greedy label placement: pick the first non-overlapping candidate position."""
    cx = (x1 + x2) / 2
    # Ordered candidate positions (prefer_above: GT above bbox, pred below)
    if prefer_above:
        base_positions = [
            (x1,      y1 - lh),        # above left
            (cx - lw/2, y1 - lh),      # above centre
            (x2 - lw, y1 - lh),        # above right
            (x1,      y2),              # below left
            (cx - lw/2, y2),           # below centre
            (x2,      y1),             # right of top-left
            (x1 - lw, y1),            # left of top-left
            (x1,      y1),             # inside top-left
            (x1,      y2 - lh),        # inside bottom-left
        ]
    else:
        base_positions = [
            (x1,      y2),             # below left
            (cx - lw/2, y2),           # below centre
            (x2 - lw, y2),            # below right
            (x1,      y1 - lh),       # above left
            (cx - lw/2, y1 - lh),     # above centre
            (x2,      y2 - lh),       # right of bottom
            (x1 - lw, y2 - lh),      # left of bottom
            (x1,      y2 - lh),       # inside bottom-left
            (x1,      y1),            # inside top-left
        ]

    # Expand with vertical offsets in case of heavy crowding
    candidates = []
    for bx, by in base_positions:
        candidates.append((bx, by))
        candidates.append((bx, by - lh))
        candidates.append((bx, by + lh))

    for tx, ty in candidates:
        tx = int(max(0, min(tx, img_w - lw)))
        ty = int(max(0, min(ty, img_h - lh)))
        rect = (tx, ty, tx + lw, ty + lh)
        if not any(_rects_overlap(rect, o) for o in occupied):
            occupied.append(rect)
            return tx, ty

    # Fallback: use first clamped position even if overlapping
    tx = int(max(0, min(base_positions[0][0], img_w - lw)))
    ty = int(max(0, min(base_positions[0][1], img_h - lh)))
    occupied.append((tx, ty, tx + lw, ty + lh))
    return tx, ty


def _draw_label_at(draw, tx: int, ty: int, lw: int, lh: int, pad: int,
                   text: str, color: tuple, font):
    draw.rectangle([tx, ty, tx + lw, ty + lh], fill=(*color, 210))
    draw.text((tx + pad, ty + pad), text, fill=(255, 255, 255), font=font)


def draw_image(
    rec,
    iou_thresh: float = 0.5,
    show_masks: bool = False,
    show_gt_tp: bool = False,
    show_gt_fn: bool = True,
    show_pred_tp: bool = True,
    show_pred_fp: bool = True,
) -> str:
    """Return base64-encoded PNG with GT and prediction overlays."""
    img_file = IMAGES_DIR / rec["image_path"]
    if not img_file.exists():
        img = Image.new("RGB", (640, 480), (30, 30, 30))
    else:
        img = Image.open(img_file).convert("RGB")

    w, h = img.size
    scale = min(MAX_VIS_DIM / w, MAX_VIS_DIM / h, 1.0)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img_w, img_h = img.size

    gt = rec["gt"]
    preds = rec["predictions"]
    matches, unmatched_gt, unmatched_pred = match_predictions(gt, preds, iou_thresh)
    matched_gt_idx = {m["gt_idx"] for m in matches}
    matched_pred_idx = {m["pred_idx"] for m in matches}

    def _visible_gt(gi):
        return show_gt_tp if gi in matched_gt_idx else show_gt_fn

    # ── GT mask overlay ───────────────────────────────────────────────────────
    if show_masks and (show_gt_tp or show_gt_fn):
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw_ov = ImageDraw.Draw(overlay)
        for gi, gt_item in enumerate(gt):
            if not _visible_gt(gi):
                continue
            color = COLORS["tp_gt"] if gi in matched_gt_idx else COLORS["fn_gt"]
            pts = gt_item.get("points", [])
            if len(pts) >= 3:
                scaled_pts = [(p[0] * scale, p[1] * scale) for p in pts]
                draw_ov.polygon(scaled_pts, fill=(*color, 55), outline=(*color, 180))
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(img, "RGBA")
    font = _load_font(FONT_SIZE)
    pad = 3

    # ── collect all labels to draw ────────────────────────────────────────────
    # Each entry: (x1, y1, x2, y2, text, color, prefer_above)
    pending: list[tuple] = []

    for gi, gt_item in enumerate(gt):
        if not _visible_gt(gi):
            continue
        color = COLORS["tp_gt"] if gi in matched_gt_idx else COLORS["fn_gt"]
        b = gt_item["bbox"]
        x1, y1, x2, y2 = b[0]*scale, b[1]*scale, b[2]*scale, b[3]*scale
        draw.rectangle([x1, y1, x2, y2], outline=(*color, 255), width=BOX_WIDTH)
        pending.append((x1, y1, x2, y2, f"GT: {gt_item['label']}", color, True))

    for pi, pred in enumerate(preds):
        is_tp = pi in matched_pred_idx
        if is_tp and not show_pred_tp:
            continue
        if not is_tp and not show_pred_fp:
            continue
        b = pred["bbox"]
        x1, y1, x2, y2 = b[0]*scale, b[1]*scale, b[2]*scale, b[3]*scale
        if is_tp:
            m = next(m for m in matches if m["pred_idx"] == pi)
            color = COLORS["tp_pred"]
            label_txt = f"TP [{m['iou']:.2f}] {pred['label']}"
        else:
            color = COLORS["fp_pred"]
            label_txt = f"FP: {pred['label']}"
        draw.rectangle([x1, y1, x2, y2], outline=(*color, 255), width=BOX_WIDTH)
        pending.append((x1, y1, x2, y2, label_txt, color, False))

    # ── greedy label placement ────────────────────────────────────────────────
    occupied: list[tuple] = []
    for x1, y1, x2, y2, text, color, prefer_above in pending:
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        lw, lh = tw + pad * 2, th + pad * 2
        tx, ty = _place_label(occupied, x1, y1, x2, y2, lw, lh, img_w, img_h, prefer_above)
        _draw_label_at(draw, tx, ty, lw, lh, pad, text, color, font)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode()


# ── cache ────────────────────────────────────────────────────────────────────

_data: list[dict] | None = None
_metrics: dict | None = None

def get_data():
    global _data, _metrics
    if _data is None:
        _data = load_all_data()
        _metrics = compute_metrics(_data)
    return _data, _metrics


# ── routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/summary")
def api_summary():
    _, metrics = get_data()
    return jsonify(metrics["summary"])


@app.route("/api/images")
def api_images():
    _, metrics = get_data()
    return jsonify(metrics["per_image"])


@app.route("/api/class_stats")
def api_class_stats():
    _, metrics = get_data()
    return jsonify(metrics["class_stats"])


@app.route("/api/image/<stem>")
def api_image_detail(stem):
    data, metrics = get_data()
    rec = next((r for r in data if r["stem"] == stem), None)
    if rec is None:
        return jsonify({"error": "not found"}), 404
    img_metrics = next((m for m in metrics["per_image"] if m["stem"] == stem), {})

    def flag(key, default="1"):
        return request.args.get(key, default) == "1"

    iou_thresh    = float(request.args.get("iou_thresh", 0.5))
    img_b64 = draw_image(
        rec,
        iou_thresh=iou_thresh,
        show_masks=flag("masks"),
        show_gt_tp=flag("show_gt_tp"),
        show_gt_fn=flag("show_gt_fn"),
        show_pred_tp=flag("show_pred_tp"),
        show_pred_fp=flag("show_pred_fp"),
    )

    matches, unmatched_gt, unmatched_pred = match_predictions(
        rec["gt"], rec["predictions"], iou_thresh
    )

    return jsonify({
        "stem": stem,
        "imageWidth": rec["imageWidth"],
        "imageHeight": rec["imageHeight"],
        "num_gt": len(rec["gt"]),
        "num_pred": len(rec["predictions"]),
        "tp": len(matches),
        "fp": len(unmatched_pred),
        "fn": len(unmatched_gt),
        "mean_iou": round(float(np.mean([m["iou"] for m in matches])), 4) if matches else 0,
        "matches": matches,
        "gt": [{"label": g["label"], "bbox": [round(v, 1) for v in g["bbox"]]} for g in rec["gt"]],
        "predictions": [{"label": p["label"], "bbox": [round(v, 1) for v in p["bbox"]]} for p in rec["predictions"]],
        "image_b64": img_b64,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
