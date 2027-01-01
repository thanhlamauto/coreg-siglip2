#!/usr/bin/env python3
"""GenEval scorer with the rules of djghosh13/geneval/evaluation/evaluate_images.py.

Detector: facebook/mask2former-swin-small-coco-instance from transformers (the original uses the mmdetection copy of the
same model), colours: open_clip ViT-L-14. The backend name is written into every summary.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]
TAGS = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]

# Exact 80 COCO object names from djghosh13/geneval/evaluation/object_names.txt
COCO_OBJECT_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "computer mouse",
    "tv remote", "computer keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def _normalize_label(name: str) -> str:
    n = name.strip().lower()
    aliases = {
        "mouse": "computer mouse",
        "remote": "tv remote",
        "keyboard": "computer keyboard",
        "couch": "couch",
        "sofa": "couch",
        "dining table": "dining table",
        "potted plant": "potted plant",
        "hair dryer": "hair drier",
    }
    return aliases.get(n, n)


def compute_iou(box_a, box_b) -> float:
    def _area(box):
        return max(box[2] - box[0] + 1.0, 0.0) * max(box[3] - box[1] + 1.0, 0.0)

    inter = _area([
        max(box_a[0], box_b[0]),
        max(box_a[1], box_b[1]),
        min(box_a[2], box_b[2]),
        min(box_a[3], box_b[3]),
    ])
    union = _area(box_a) + _area(box_b) - inter
    return inter / union if union > 0 else 0.0


def relative_position(obj_a, obj_b, position_threshold: float = 0.1) -> set[str]:
    boxes = np.array([obj_a[0][:4], obj_b[0][:4]], dtype=np.float64).reshape(2, 2, 2)
    center_a, center_b = boxes.mean(axis=-2)
    dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
    offset = center_a - center_b
    revised = np.maximum(np.abs(offset) - position_threshold * (dim_a + dim_b), 0.0) * np.sign(offset)
    if np.all(np.abs(revised) < 1e-3):
        return set()
    norm = float(np.linalg.norm(offset))
    if norm < 1e-9:
        return set()
    dx, dy = revised / norm
    rels: set[str] = set()
    if dx < -0.5:
        rels.add("left of")
    if dx > 0.5:
        rels.add("right of")
    if dy < -0.5:
        rels.add("above")
    if dy > 0.5:
        rels.add("below")
    return rels


def evaluate_rules(
    image: Image.Image | None,
    objects: dict[str, list[tuple[np.ndarray, np.ndarray | None]]],
    metadata: dict,
    color_fn,
    position_threshold: float = 0.1,
) -> tuple[bool, str]:
    """Pure GenEval rule checker matching djghosh13/geneval evaluate_images.py."""
    correct = True
    reasons: list[str] = []
    matched_groups: list = []

    for req in metadata.get("include", []):
        cname = req["class"]
        matched = True
        found = objects.get(cname, [])[: req["count"]]
        if len(found) < req["count"]:
            correct = matched = False
            reasons.append(f"expected {cname}>={req['count']}, found {len(found)}")
        else:
            if "color" in req:
                colors = color_fn(image, found, cname)
                if colors.count(req["color"]) < req["count"]:
                    correct = matched = False
                    reasons.append(
                        f"expected {req['color']} {cname}>={req['count']}, found {colors.count(req['color'])}"
                    )
            if "position" in req and matched:
                expected_rel, target_group = req["position"]
                if matched_groups[target_group] is None:
                    correct = matched = False
                    reasons.append(f"no target for {cname} to be {expected_rel}")
                else:
                    for obj in found:
                        for target_obj in matched_groups[target_group]:
                            true_rels = relative_position(obj, target_obj, position_threshold=position_threshold)
                            if expected_rel not in true_rels:
                                correct = matched = False
                                reasons.append(
                                    f"expected {cname} {expected_rel} target, found {' and '.join(sorted(true_rels))}"
                                )
                                break
                        if not matched:
                            break
        matched_groups.append(found if matched else None)

    for req in metadata.get("exclude", []):
        cname = req["class"]
        if len(objects.get(cname, [])) >= req["count"]:
            correct = False
            reasons.append(f"expected {cname}<{req['count']}, found {len(objects[cname])}")
    return correct, "\n".join(reasons)


def summarize_results(results_jsonl: Path, backend: str, out_json: Path) -> dict:
    rows = [json.loads(ln) for ln in results_jsonl.read_text().splitlines() if ln.strip()]
    by_tag: dict[str, list[bool]] = {t: [] for t in TAGS}
    for r in rows:
        t = r.get("tag", "")
        if t in by_tag:
            by_tag[t].append(bool(r["correct"]))
    scores = {}
    for t in TAGS:
        vals = by_tag[t]
        scores[t] = round(float(np.mean(vals)), 5) if vals else 0.0
    present = [scores[t] for t in TAGS if by_tag[t]]
    overall = round(float(np.mean(present)), 5) if present else 0.0
    summary = {
        "backend": backend,
        "n_images": len(rows),
        "overall": overall,
        "by_tag": scores,
        "counts": {t: len(by_tag[t]) for t in TAGS},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[geneval:{backend}] overall={overall:.4f} | " + " ".join(f"{t}={scores[t]:.3f}" for t in TAGS))
    return summary


def _run_hf_backend(
    imagedir: Path,
    outfile: Path,
    threshold: float = 0.3,
    counting_threshold: float = 0.9,
    max_objects: int = 16,
    nms_threshold: float = 1.0,
    position_threshold: float = 0.1,
    det_model_id: str = "facebook/mask2former-swin-small-coco-instance",
) -> None:
    import open_clip
    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[geneval:hf] loading {det_model_id} + open_clip ViT-L-14 on {dev} ...")
    proc = AutoImageProcessor.from_pretrained(det_model_id)
    det = Mask2FormerForUniversalSegmentation.from_pretrained(det_model_id).to(dev).eval()
    id2label = {int(k): _normalize_label(v) for k, v in det.config.id2label.items()}

    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device=dev)
    clip_model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    color_clf_cache: dict[str, torch.Tensor] = {}

    def _get_color_clf(cname: str) -> torch.Tensor:
        if cname not in color_clf_cache:
            feats = []
            with torch.no_grad():
                for c in COLORS:
                    prompts = [
                        f"a photo of a {c} {cname}",
                        f"a photo of a {c}-colored {cname}",
                        f"a photo of a {c} object",
                    ]
                    toks = tokenizer(prompts).to(dev)
                    tf = clip_model.encode_text(toks).float()
                    tf = tf / tf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    avg = tf.mean(dim=0)
                    avg = avg / avg.norm().clamp_min(1e-6)
                    feats.append(avg)
            color_clf_cache[cname] = torch.stack(feats, dim=0)  # (10, D)
        return color_clf_cache[cname]

    def _color_fn(image: Image.Image, objs, cname: str) -> list[str]:
        clf = _get_color_clf(cname)
        blank = Image.new("RGB", image.size, color="#999")
        crops = []
        for box, mask in objs:
            if mask is not None:
                m_u8 = (mask.astype(np.uint8) * 255) if mask.max() <= 1 else mask.astype(np.uint8)
                im = Image.composite(image, blank, Image.fromarray(m_u8))
            else:
                im = image
            x0, y0, x1, y1 = [int(round(v)) for v in box[:4]]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = max(x0 + 1, min(image.size[0], x1)), max(y0 + 1, min(image.size[1], y1))
            crops.append(clip_preprocess(im.crop((x0, y0, x1, y1))))
        batch = torch.stack(crops, dim=0).to(dev)
        with torch.no_grad():
            imf = clip_model.encode_image(batch).float()
            imf = imf / imf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            logits = imf @ clf.T
            idx = logits.argmax(dim=-1).cpu().tolist()
        return [COLORS[i] for i in idx]

    results = []
    subfolders = sorted(
        d for d in imagedir.iterdir() if d.is_dir() and d.name.isdigit()
    )
    for folder in subfolders:
        meta = json.loads((folder / "metadata.jsonl").read_text())
        conf_th = threshold if meta["tag"] != "counting" else counting_threshold
        samples_dir = folder / "samples"
        for img_p in sorted(samples_dir.iterdir()):
            if not (img_p.is_file() and re.match(r"\d+\.png$", img_p.name)):
                continue
            image = ImageOps.exif_transpose(Image.open(img_p)).convert("RGB")
            inputs = proc(images=image, return_tensors="pt").to(dev)
            with torch.no_grad():
                outputs = det(**inputs)
            inst = proc.post_process_instance_segmentation(
                outputs, threshold=conf_th, target_sizes=[image.size[::-1]], return_binary_maps=True
            )[0]
            maps = inst["segmentation"].cpu().numpy() if inst["segments_info"] else None  # (instances, H, W), may overlap
            detected_raw: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = {}
            for info in inst["segments_info"]:
                cname = id2label.get(int(info["label_id"]), "")
                if cname not in COCO_OBJECT_NAMES:
                    continue
                score = float(info["score"])
                if score <= conf_th:
                    continue
                mask = maps[int(info["id"])] > 0
                ys, xs = np.where(mask)
                if len(xs) == 0:
                    continue
                box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, score], dtype=np.float32)
                detected_raw.setdefault(cname, []).append((score, box, mask.astype(np.uint8) * 255))

            detected: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
            for cname, entries in detected_raw.items():
                entries.sort(key=lambda e: e[0], reverse=True)
                entries = entries[:max_objects]
                kept = []
                while entries:
                    _, box, mask = entries.pop(0)
                    kept.append((box, mask))
                    if nms_threshold < 1.0:
                        entries = [e for e in entries if compute_iou(box, e[1]) < nms_threshold]
                if kept:
                    detected[cname] = kept

            ok, reason = evaluate_rules(image, detected, meta, _color_fn, position_threshold=position_threshold)
            results.append({
                "filename": str(img_p),
                "tag": meta["tag"],
                "prompt": meta["prompt"],
                "correct": bool(ok),
                "reason": reason,
            })

    outfile.parent.mkdir(parents=True, exist_ok=True)
    with open(outfile, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("imagedir", type=Path)
    ap.add_argument("--outfile", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path, required=True)
    ap.add_argument("--backend", choices=["hf"], default="hf")
    args = ap.parse_args()

    _run_hf_backend(args.imagedir, args.outfile)

    summarize_results(args.outfile, args.backend, args.summary_json)


if __name__ == "__main__":
    main()
