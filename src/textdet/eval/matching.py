from shapely.ops import unary_union
from textdet.shapes import to_shape
# Per-image matching of detections to ground-truth words.

IOU_THRESHOLD = 0.5  # minimum IoU for a detection to match a GT word
DONT_CARE_OVERLAP = 0.5  # detections more than this inside don't-care regions are ignored


# Intersection over union of two shapely shapes.
def iou(a, b):
    inter = a.intersection(b).area
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


# Score one image: ignore don't-care detections, then greedy one-to-one IoU matching.
# Returns the counts plus each scored GT word's orientation, match and IoU.
def evaluate_image(detections, gt_words, iou_threshold=IOU_THRESHOLD):
    care, dont_care = [], []
    for w in gt_words:
        shape = to_shape(w["polygon"])
        if shape is None:
            continue
        (dont_care if w["dont_care"] else care).append((w, shape))
    dont_care_union = unary_union([s for _, s in dont_care]) if dont_care else None

    # Step 1: drop invalid detections and those mostly inside don't-care regions.
    dets, n_ignored, n_invalid = [], 0, 0
    for points in detections:
        shape = to_shape(points)
        if shape is None:
            n_invalid += 1
            continue
        if dont_care_union is not None and \
                shape.intersection(dont_care_union).area / shape.area > DONT_CARE_OVERLAP:
            n_ignored += 1
            continue
        dets.append(shape)

    # Step 2: all candidate pairs at or above the IoU threshold.
    pairs = []
    for di, d in enumerate(dets):
        for gi, (_, g) in enumerate(care):
            if d.intersects(g):  # cheap test first; skips most pairs
                value = iou(d, g)
                if value >= iou_threshold:
                    pairs.append((value, di, gi))

    # Step 3: greedy one-to-one matching, best IoU first.
    pairs.sort(reverse=True)
    used_det, gt_iou = set(), {}
    for value, di, gi in pairs:
        if di not in used_det and gi not in gt_iou:
            used_det.add(di)
            gt_iou[gi] = value

    return {
        "n_det": len(dets),
        "n_gt": len(care),
        "n_matched": len(gt_iou),
        "n_ignored_det": n_ignored,
        "n_invalid_det": n_invalid,
        "gt": [{"orientation": w["orientation"],
                "matched": gi in gt_iou,
                "iou": gt_iou.get(gi, 0.0)}
               for gi, (w, _) in enumerate(care)],
    }
