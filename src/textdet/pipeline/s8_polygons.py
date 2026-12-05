import cv2
import numpy as np
from textdet.pipeline.helpers import in_order, word_direction, word_mask
from textdet.pipeline.s7_words import letter_heights
from textdet.pipeline.s7b_extend import letter_gap
# Stage 8 (once per polarity): one polygon per word, padded to match the GT margin.


# Curved if the word's rotated rectangle is much thicker than one character.
def is_curved(word, cfg):
    mask, _, _ = word_mask(word)
    char_h = float(np.median([c["h"] for c in word]))
    return min(cv2.minAreaRect(cv2.findNonZero(mask))[1]) > cfg["curve_thickness"] * char_h


# Outline that bends with a curved word: per-character boxes along the local direction,
# joined, padded and traced. None if the boxes do not form one piece.
def curved_polygon(word, cfg):
    mask, x0, y0 = word_mask(word)
    char_h = float(np.median([c["h"] for c in word]))
    pad = int(round(cfg["pad_ratio"] * char_h))
    margin = pad + int(np.ceil(char_h)) + 2
    band = np.pad(mask, margin)
    fallback = word_direction(word)
    for c in word:
        a = np.radians(c.get("angle") if c.get("angle") is not None else fallback)
        u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        ys, xs = np.nonzero(c["mask"])
        pts = np.stack([xs + c["x"] - x0 + margin, ys + c["y"] - y0 + margin], 1).astype(float)
        pu, pn = pts @ u, pts @ n
        bridge = cfg["bridge_ratio"] * c["h"]
        u0, u1 = pu.min() - bridge, pu.max() + bridge
        nc = (pn.min() + pn.max()) / 2.0
        half = max((pn.max() - pn.min()) / 2.0, char_h / 2.0)
        corners = [u0 * u + (nc - half) * n, u1 * u + (nc - half) * n,
                   u1 * u + (nc + half) * n, u0 * u + (nc + half) * n]
        cv2.fillPoly(band, [np.round(corners).astype(np.int32)], 1)
    if pad > 0:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
        band = cv2.dilate(band, se)
    contours, _ = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        return None
    pts = cv2.approxPolyDP(contours[0], 0.02 * char_h + 1, True).reshape(-1, 2)
    if len(pts) < 3:
        return None
    return (pts + [x0 - margin, y0 - margin]).astype(np.int32)


# One word's polygon (geometry.shape): curved outline, rotated rectangle or closed contour.
def word_polygon(word, cfg):
    if cfg["shape"] == "curved":
        poly = curved_polygon(word, cfg) if is_curved(word, cfg) else None
        if poly is not None:
            return poly
        cfg = {**cfg, "shape": "rect"}  # straight word (or outline failed)
    mask, x0, y0 = word_mask(word)
    char_h = float(np.median([c["h"] for c in word]))
    pad = int(round(cfg["pad_ratio"] * char_h))
    if cfg["shape"] == "contour":
        # Closing radius ~ half a character height bridges letter gaps.
        pad = max(pad, int(0.5 * char_h))
    mask = np.pad(mask, pad)
    if pad > 0:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
        mask = cv2.dilate(mask, se)

    if cfg["shape"] == "rect":
        pts = np.round(cv2.boxPoints(cv2.minAreaRect(cv2.findNonZero(mask))))
    elif cfg["shape"] == "contour":
        # Undo the extra growth beyond the requested padding (closing).
        extra = pad - int(round(cfg["pad_ratio"] * char_h))
        if extra > 0:
            se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * extra + 1, 2 * extra + 1))
            mask = cv2.erode(mask, se)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = max(contours, key=cv2.contourArea)
        pts = cv2.approxPolyDP(outline, 0.02 * char_h + 1, True).reshape(-1, 2)
    else:
        raise ValueError(f"unknown shape {cfg['shape']!r}")
    return (pts + [x0 - pad, y0 - pad]).astype(np.int32)


# How good a word looks: more letters and more even gaps score higher.
def word_score(word):
    letters = in_order(word)
    h = float(np.median(letter_heights(word)))
    gaps = [letter_gap(a, b) / h for a, b in zip(letters, letters[1:])]
    uneven = max(gaps) - np.median(gaps) if gaps else 0.0
    return len(word) * float(np.exp(-uneven))


# Mean of one measurement over the letters that have it (grown letters have fewer).
def _mean(word, key, default):
    return float(np.mean([c[key] for c in word if key in c] or [default]))


# What stages 9 and 9b need to know about a word.
def word_info(word):
    heights = np.array(letter_heights(word))
    strokes = np.array([c["stroke_mean"] for c in word])
    return {"score": word_score(word), "n": len(word), "h": float(np.median(heights)),
            "height_cv": float(heights.std() / heights.mean()),
            "stroke_width_cv": float(strokes.std() / max(strokes.mean(), 1e-6)),
            "mean_stroke_cv": _mean(word, "stroke_cv", 0.0),
            "mean_edge_support": _mean(word, "edge_support", 1.0),
            "short": any(c.get("short") for c in word)}  # short word from a small-text pass


# (polygon, word_info) per word.
def polygons(words, cfg):
    return [(word_polygon(w, cfg), word_info(w)) for w in words]
