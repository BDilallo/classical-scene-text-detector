import cv2
import numpy as np
from textdet.pipeline.helpers import centre, in_order, ratio
from textdet.pipeline.s5_characters import stroke_widths
from textdet.pipeline.s7_words import letter_heights
# Stage 7b (once per polarity): grow words from both ends, one letter at a time.
# The word's own height, spacing, stroke width and lightness say what to look for, so this
# finds letters that were too faint or too messy for stages 4-6.


MAX_LETTERS = 12  # most letters added at one end
WINDOW_HALF_HEIGHT = 0.9  # search window, x the letter height
MAX_LETTER_WIDTH = 1.6  # x the letter height


# Space between two letters along the line joining their centres, in pixels.
def letter_gap(a, b):
    u = np.subtract(centre(b), centre(a))
    u = u / max(np.hypot(*u), 1e-6)
    return max((b["hull"] @ u).min() - (a["hull"] @ u).max(), 0.0)


# Typical lightness of some letters and of the background around them; None if too similar.
def lightness(letters, light, h, cfg):
    margin = int(0.4 * h) + 2
    x0 = max(min(c["x"] for c in letters) - margin, 0)
    y0 = max(min(c["y"] for c in letters) - margin, 0)
    x1 = max(c["x"] + c["w"] for c in letters) + margin
    y1 = max(c["y"] + c["h"] for c in letters) + margin
    crop = light[y0:y1, x0:x1]
    text = np.zeros(crop.shape, np.uint8)
    for c in letters:
        ys, xs = c["y"] - y0, c["x"] - x0
        text[ys:ys + c["h"], xs:xs + c["w"]] |= c["mask"].astype(np.uint8)
    k = 2 * max(int(0.25 * h), 2) + 1
    around = (cv2.dilate(text, np.ones((k, k), np.uint8)) > 0) \
        & (cv2.dilate(text, np.ones((3, 3), np.uint8)) == 0)
    if around.sum() < 10:
        return None
    ink, paper = float(np.median(crop[text > 0])), float(np.median(crop[around]))
    return (ink, paper) if abs(ink - paper) >= cfg["min_contrast"] else None


# Unit direction from the last letter to the next one, carrying on the word's bend.
def heading(word):
    ctr = np.array([centre(c) for c in word])[-6:]
    if len(ctr) < 4:
        u = ctr[-1] - ctr[-3]
        return u / max(np.hypot(*u), 1e-6)
    steps = np.diff(ctr, axis=0)
    angles = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
    bend, start = np.polyfit(np.arange(len(angles)), angles, 1)
    a = start + bend * (len(angles) - 1) + np.clip(bend, -0.45, 0.45)
    return np.array([np.cos(a), np.sin(a)])


# Shapes ahead of the last letter that are closer to the text lightness than to the background.
# Returns the labels image, its offset and (start, end, top, bottom, labels) per shape, measured
# along and across the text direction. Shapes cut off by the window are background.
def shapes_ahead(word, u, h, max_gap, light, ink, paper):
    last = word[-1]
    n = np.array([-u[1], u[0]])
    c0 = np.array(centre(last))
    edge = (last["hull"] @ u).max() - c0 @ u  # where the last letter ends
    near, far = edge - 0.15 * h, edge + max_gap + 1.7 * h
    side = WINDOW_HALF_HEIGHT * h
    corners = np.array([c0 + a * u + b * n for a in (near, far) for b in (-side, side)])
    x0, y0 = np.maximum(np.floor(corners.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(corners.max(axis=0)).astype(int) + 1, light.shape[::-1])
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None, (x0, y0), []

    ys, xs = np.mgrid[y0:y1, x0:x1]
    along = (xs - c0[0]) * u[0] + (ys - c0[1]) * u[1]
    across = (xs - c0[0]) * n[0] + (ys - c0[1]) * n[1]
    crop = light[y0:y1, x0:x1]
    mask = (np.abs(crop - ink) < np.abs(crop - paper)) \
        & (along > near) & (along < far) & (np.abs(across) < side)
    for c in word:  # leave out the word's own letters
        xa, ya = max(c["x"], x0), max(c["y"], y0)
        xb, yb = min(c["x"] + c["w"], x1), min(c["y"] + c["h"], y1)
        if xa < xb and ya < yb:
            own = cv2.dilate(c["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            mask[ya - y0:yb - y0, xa - x0:xb - x0] &= \
                ~own[ya - c["y"]:yb - c["y"], xa - c["x"]:xb - c["x"]]

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    shapes = []
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < max(0.01 * h * h, 4):
            continue
        a, b = along[labels == i], across[labels == i]
        if np.abs(b).max() <= side - 1.5 and a.max() <= far - 1.5:
            shapes.append((a.min() - edge, a.max() - edge, b.min(), b.max(), [i]))
    return labels, (x0, y0), sorted(shapes, key=lambda s: s[0])


# Shapes above or below each other, taken together (the dot on an i, stencil letters).
def stacked(shapes):
    out = []
    for s in shapes:
        if out:
            q = out[-1]
            if min(q[1], s[1]) - s[0] > 0.3 * min(s[1] - s[0], q[1] - q[0]):
                out[-1] = (q[0], max(q[1], s[1]), min(q[2], s[2]), max(q[3], s[3]), q[4] + s[4])
                continue
        out.append(s)
    return [s for s in out if len(s[4]) > 1]


# The next letter after the end of the word, or None.
def next_letter(word, h, stroke, max_gap, light, ink, paper, cfg):
    u = heading(word)
    labels, (x0, y0), shapes = shapes_ahead(word, u, h, max_gap, light, ink, paper)
    lo, hi = cfg["height_range"]
    # Nearest first; single shapes before stacked ones.
    options = sorted(shapes + stacked(shapes),
                     key=lambda s: (round(s[0] / (0.25 * h)), len(s[4])))
    for start, end, top, bottom, ids in options:
        height = bottom - top + 1
        if start > max_gap or not lo * h <= height <= hi * h \
                or abs(top + bottom) / 2 > cfg["max_offset"] * h \
                or end - start > MAX_LETTER_WIDTH * h:
            continue
        ys, xs = np.nonzero(np.isin(labels, ids))
        mask = np.isin(labels, ids)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        widths = stroke_widths(mask)
        if not len(widths) or ratio(float(widths.mean()), stroke) > cfg["max_stroke_ratio"]:
            continue
        x, y = int(x0 + xs.min()), int(y0 + ys.min())
        outline = cv2.convexHull(cv2.findNonZero(mask.astype(np.uint8))).reshape(-1, 2)
        return {"x": x, "y": y, "w": mask.shape[1], "h": mask.shape[0], "mask": mask,
                "area": int(mask.sum()), "stroke_mean": float(widths.mean()),
                "hull": outline + [x, y], "angle": float(np.degrees(np.arctan2(u[1], u[0])))}
    return None


# Grow every word of three or more letters from both ends until nothing matches.
def extend(words, light, cfg):
    if not cfg["enabled"]:
        return words
    out = []
    for word in words:
        if len(word) >= 3:
            word = in_order(word)
            h = float(np.median(letter_heights(word)))
            stroke = float(np.median([c["stroke_mean"] for c in word]))
            gap = float(np.median([letter_gap(a, b) for a, b in zip(word, word[1:])]))
            max_gap = min(max(cfg["gap_ratio"] * gap, cfg["min_gap"] * h), 0.9 * h)
            for _ in range(2):  # grow the end, then turn the word round and grow the start
                levels = lightness(word[-4:], light, h, cfg)
                for _ in range(MAX_LETTERS if levels else 0):
                    letter = next_letter(word, h, stroke, max_gap, light, *levels, cfg)
                    if letter is None:
                        break
                    word = word + [letter]
                word = word[::-1]
        out.append(word)
    return out
