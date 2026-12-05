import cv2
import numpy as np
# Stage 3 (once per pyramid level): the edge cue, shared by both polarities.


# Gaussian blur, Canny, then dilate so the edges cover each stroke's boundary.
def edges(gray, cfg, debug=None, tag=""):
    c = cfg["canny"]
    blurred = cv2.GaussianBlur(gray, (0, 0), c["blur_sigma"])
    mask = cv2.Canny(blurred, c["low"], c["high"])
    k = cfg["edge_dilate"]
    mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
    if debug is not None:
        debug[f"edges{tag}"] = mask
    return mask
