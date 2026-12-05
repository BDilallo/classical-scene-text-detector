import cv2
import numpy as np
# Stage 4 (once per polarity): candidate text pixels from the stroke cue (and optionally edges).


TOPHAT_OPS = {"bright": cv2.MORPH_TOPHAT, "dark": cv2.MORPH_BLACKHAT}  # top-hat per text polarity


# Top-hat with an elliptical SE
def tophat_response(gray, polarity, size):
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(gray, TOPHAT_OPS[polarity], se)


# Otsu threshold
def binarize(response, floor):
    otsu, _ = cv2.threshold(response, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return np.where(response > max(otsu, floor), 255, 0).astype(np.uint8)


# Reconstruction by dilation
def reconstruct(marker, mask):
    _, labels = cv2.connectedComponents(mask, connectivity=8)
    hit = np.unique(labels[(marker > 0) & (mask > 0)])
    return np.where(np.isin(labels, hit[hit > 0]), 255, 0).astype(np.uint8)


# Join the stroke and edge cues (candidates.combine; default tophat = stroke cue only).
def combine(stroke, edges, mode):
    if mode == "reconstruct":
        return reconstruct(edges, stroke)
    if mode == "and":
        return cv2.bitwise_and(stroke, edges)
    if mode == "or":
        return cv2.bitwise_or(stroke, edges)
    if mode == "tophat":
        return stroke
    if mode == "edge":
        return edges
    raise ValueError(f"unknown combine mode {mode!r}")


# Binary candidate mask for one polarity.
def candidates(gray, edges, polarity, cfg, debug=None, tag=""):
    stroke = binarize(tophat_response(gray, polarity, cfg["tophat_size"]), cfg["min_tophat"])
    mask = combine(stroke, edges, cfg["combine"])
    if debug is not None:
        debug[f"tophat{tag}"] = stroke
        debug[f"candidates{tag}"] = mask
    return mask
