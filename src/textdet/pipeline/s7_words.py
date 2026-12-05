import cv2
import numpy as np
from textdet.pipeline.helpers import (aligned, centre, in_order, ratio, word_direction,
                                      word_mask)
# Stage 7 (once per polarity): keep only the groups that look like words.


MIN_TALL, MAX_TALL = 1.15, 2.1  # height of a word's tall letters, x its short ones
SAME_HEIGHT = 1.25  # neighbours differing by more than this must line up


# Coefficient of variation (std / mean).
def _cv(values):
    values = np.asarray(values, float)
    return float(values.std() / values.mean()) if values.mean() > 0 else 0.0


# Height of each character measured across the word, following its curve (a character's box
# height is wrong if the word is tilted).
def letter_heights(word):
    ctr = np.array([centre(c) for c in word])
    a = np.radians(word_direction(word))
    order = np.argsort(ctr @ np.array([np.cos(a), np.sin(a)]))
    line = ctr[order]
    heights = []
    for k, i in enumerate(order):
        # Direction between the previous and the next character.
        d = line[min(k + 1, len(line) - 1)] - line[max(k - 1, 0)]
        d = d / max(np.hypot(*d), 1e-6)
        across = word[i]["hull"] @ np.array([-d[1], d[0]])
        heights.append(float(across.max() - across.min()) + 1)
    return heights


# Height variation of a word that mixes short and tall letters, e.g. "and": each letter is compared
# with its own kind. None if the word does not look like that.
def two_height_cv(word, cfg):
    heights = np.array(letter_heights(word))
    s = np.sort(heights)
    k = max(range(1, len(s)),  # Otsu's method: best split into short and tall
            key=lambda i: i * (len(s) - i) * (s[i:].mean() - s[:i].mean()) ** 2)
    short, tall = s[:k].mean(), s[k:].mean()
    if not MIN_TALL <= tall / short <= MAX_TALL:
        return None
    letters = in_order(word)
    for a, b, ha, hb in zip(letters, letters[1:], heights, heights[1:]):
        if ratio(ha, hb) > SAME_HEIGHT and not aligned(a, b, cfg["align_tol"] * min(ha, hb)):
            return None
    return float(np.std(np.where(heights < (short + tall) / 2, heights / short, heights / tall)))


# Word measurements: letter count, height/stroke consistency, edge support, thickness, density.
def word_features(word, cfg):
    heights = letter_heights(word)
    char_h = float(np.median(heights))
    mask, _, _ = word_mask(word)
    pts = cv2.convexHull(cv2.findNonZero(mask)).astype(np.float32)
    area = cv2.contourArea(pts)
    height_cv = _cv(heights)
    if cfg["two_heights"] and len(word) >= cfg["two_heights_min_chars"] and height_cv > 0.08:
        mixed = two_height_cv(word, cfg)
        height_cv = height_cv if mixed is None else min(height_cv, mixed)
    return {
        "n_chars": len(word),
        "height_cv": height_cv,
        "stroke_width_cv": _cv([c["stroke_mean"] for c in word]),
        "mean_stroke_cv": float(np.mean([c["stroke_cv"] for c in word])),
        "mean_edge_support": float(np.mean([c["edge_support"] for c in word])),
        # Short side of the minimum-area rectangle, in character heights.
        "thickness": min(cv2.minAreaRect(pts)[1]) / char_h,
        # Character pixels / hull area.
        "density": sum(c["area"] for c in word) / area if area > 0 else 0.0,
    }


# Every word rule, applied to the word_features measurements.
def passes_word_rules(f, cfg):
    lo, hi = cfg["thickness_range"]
    return (f["n_chars"] >= cfg["min_chars"]
            and f["height_cv"] <= cfg["max_height_cv"]
            and f["stroke_width_cv"] <= cfg["max_stroke_width_cv"]
            and f["mean_stroke_cv"] <= cfg["max_mean_stroke_cv"]
            and f["mean_edge_support"] >= cfg["min_edge_support"]
            and lo <= f["thickness"] <= hi
            and f["density"] >= cfg["min_density"])


# Quality rules that still make sense for one or two letters.
def passes_short_rules(group, cfg):
    ok = (np.mean([c["edge_support"] for c in group]) >= cfg["min_edge_support"]
          and np.mean([c["stroke_cv"] for c in group]) <= cfg["max_mean_stroke_cv"])
    if ok and len(group) > 1:
        ok = (_cv([c["h"] for c in group]) <= cfg["max_height_cv"]
              and _cv([c["stroke_mean"] for c in group]) <= cfg["max_stroke_width_cv"])
    return bool(ok)


# Range of the characters' box corners along u, and their mean centre along n.
def _extent(chars, u, n):
    corners = np.array([(c["x"] + dx, c["y"] + dy) for c in chars
                        for dx in (0, c["w"]) for dy in (0, c["h"])], float)
    along = corners @ u
    across = np.mean([np.dot(centre(c), n) for c in chars])
    return along.min(), along.max(), across


# Text line of an accepted word: direction, size and extent.
def line_frame(word):
    a = np.radians(word_direction(word))
    u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    u0, u1, across = _extent(word, u, n)
    return {"u": u, "n": n, "u0": u0, "u1": u1, "across": across,
            "h": float(np.median([c["h"] for c in word])),
            "stroke": float(np.median([c["stroke_mean"] for c in word]))}


# Does a short group sit on an accepted word's text line, one word space away?
def on_line(group, line, cfg):
    h = float(np.median([c["h"] for c in group]))
    stroke = float(np.median([c["stroke_mean"] for c in group]))
    if ratio(h, line["h"]) > cfg["short_height_ratio"] or \
            ratio(stroke, line["stroke"]) > cfg["short_stroke_ratio"]:
        return False
    g0, g1, across = _extent(group, line["u"], line["n"])
    if abs(across - line["across"]) > cfg["short_line_tol"] * line["h"]:
        return False
    gap = max(g0 - line["u1"], line["u0"] - g1)
    return cfg["short_min_gap"] * line["h"] <= gap <= cfg["short_max_gap"] * line["h"]


# Full words must pass every rule; short words (1-2 letters) are kept only if they pass
# the quality rules and sit on a full word's text line.
def words(groups, cfg):
    # Letter count first: it is free, and most groups are single characters.
    full = [g for g in groups
            if len(g) >= cfg["min_chars"] and passes_word_rules(word_features(g, cfg), cfg)]
    if cfg["short_min_chars"] >= cfg["min_chars"] or not full:
        return full
    lines = [line_frame(w) for w in full]
    short = [g for g in groups
             if cfg["short_min_chars"] <= len(g) < cfg["min_chars"]
             and passes_short_rules(g, cfg) and any(on_line(g, l, cfg) for l in lines)]
    return full + short
