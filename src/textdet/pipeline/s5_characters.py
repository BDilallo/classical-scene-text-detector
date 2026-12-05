import cv2
import numpy as np
from skimage.morphology import skeletonize
# Stage 5 (once per polarity): connected components -> characters.


# 8-connected components; returns (labels image, component dicts).
def label_components(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = []
    for i in range(1, n):  # 0 is the background
        x, y, w, h, area = stats[i]
        comps.append({"label": i, "x": int(x), "y": int(y), "w": int(w), "h": int(h),
                      "area": int(area)})
    return labels, comps


# Size and aspect-ratio rules from the bounding box alone.
def passes_box_rules(c, image_h, cfg):
    lo, hi = cfg["aspect_range"]
    return (c["area"] >= cfg["min_area"]
            and c["h"] >= cfg["min_height"]
            and c["h"] <= cfg["max_height_ratio"] * image_h
            and lo <= c["w"] / c["h"] <= hi)


# Boolean mask of one component, cropped to its bounding box.
def crop_mask(labels, comp):
    x, y, w, h = comp["x"], comp["y"], comp["w"], comp["h"]
    return labels[y:y + h, x:x + w] == comp["label"]


# Component area / convex-hull area.
def solidity(mask):
    pts = cv2.findNonZero(mask.astype(np.uint8))
    hull_area = cv2.contourArea(cv2.convexHull(pts))
    return mask.sum() / hull_area if hull_area > 0 else 1.0


# Stroke widths: 2 x distance to the background, sampled on the skeleton.
def stroke_widths(mask):
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)
    skel = skeletonize(padded.astype(bool))
    return 2 * dist[skel]


# Fraction of the component's boundary (A - erode(A)) that lies on an edge pixel.
def edge_support(mask, edges):
    m = mask.astype(np.uint8)
    boundary = m - cv2.erode(m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT,
                             borderValue=0)
    n = cv2.countNonZero(boundary)
    return cv2.countNonZero(cv2.bitwise_and(boundary, boundary, mask=edges)) / n if n else 0.0


# Add the mask, edge support, fill, solidity and stroke-width stats to a component.
def measure_shape(labels, comp, edges, cfg):
    mask = crop_mask(labels, comp)
    comp["mask"] = mask
    x, y, w, h = comp["x"], comp["y"], comp["w"], comp["h"]
    comp["edge_support"] = edge_support(mask, edges[y:y + h, x:x + w])
    comp["fill"] = comp["area"] / (comp["w"] * comp["h"])
    comp["solidity"] = solidity(mask) if cfg["min_solidity"] > 0 else 1.0  # slow: skip if off
    widths = stroke_widths(mask)
    mean = float(widths.mean()) if len(widths) else 0.0
    comp["stroke_mean"] = mean
    comp["stroke_cv"] = float(widths.std() / mean) if mean > 0 else 0.0
    return comp


# Fill, solidity and stroke-width consistency rules.
def passes_shape_rules(c, cfg):
    lo, hi = cfg["fill_range"]
    return (lo <= c["fill"] <= hi
            and c["solidity"] >= cfg["min_solidity"]
            and c["stroke_cv"] <= cfg["max_stroke_cv"]
            and c["stroke_mean"] <= cfg["max_stroke_ratio"] * c["h"])


# Components that pass the cheap box rules, then the shape rules.
def characters(mask, edges, cfg, debug=None, tag=""):
    labels, comps = label_components(mask)
    image_h = mask.shape[0]
    chars = []
    for c in comps:
        if passes_box_rules(c, image_h, cfg):
            measure_shape(labels, c, edges, cfg)
            if passes_shape_rules(c, cfg):
                chars.append(c)
    if debug is not None:
        debug[f"chars{tag}"] = _paint(chars, mask.shape)
    return chars


# Binary image of the kept characters (debug).
def _paint(chars, shape):
    out = np.zeros(shape, np.uint8)
    for c in chars:
        region = out[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]]
        region[c["mask"]] = 255
    return out
