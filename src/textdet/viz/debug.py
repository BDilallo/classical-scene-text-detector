import cv2
# Save per-stage debug images and prediction overlays.


GT_COLOUR = (0, 200, 0)  # green: ground-truth words
DONT_CARE_COLOUR = (128, 128, 128)  # grey: don't-care words
PRED_COLOUR = (0, 0, 255)  # red: detections


# Copy of img with the ground truth and the detections drawn on it.
def draw_overlay(img, polygons, gt_words=None):
    out = img.copy()
    thickness = max(2, round(max(img.shape[:2]) / 500))
    for w in gt_words or []:
        colour = DONT_CARE_COLOUR if w["dont_care"] else GT_COLOUR
        cv2.polylines(out, [w["polygon"].reshape(-1, 1, 2)], True, colour, thickness)
    for p in polygons:
        cv2.polylines(out, [p.reshape(-1, 1, 2)], True, PRED_COLOUR, thickness)
    return out


# Write each stage image as <image_id>_<nn>_<stage>.png in pipeline order, plus the overlay.
def save_debug(out_dir, image_id, stages, overlay):
    out_dir.mkdir(parents=True, exist_ok=True)
    for n, (name, image) in enumerate(stages.items()):
        cv2.imwrite(str(out_dir / f"{image_id}_{n:02d}_{name}.png"), image)
    cv2.imwrite(str(out_dir / f"{image_id}_overlay.jpg"), overlay)
