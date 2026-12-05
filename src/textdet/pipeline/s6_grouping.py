import cv2
import numpy as np
from textdet.pipeline.helpers import aligned, centre, ratio
# Stage 6 (once per polarity): link characters into lines by directional dilation, then split
# the lines into words at unusually large gaps.


# 2v + 1: odd SE side for half-length v.
def _odd(v):
    return 2 * int(v) + 1


# Rectangle SE (half-length rx along angle, half-width ry across), centred in a square array.
def rotated_se(rx, ry, angle):
    r = int(np.ceil(np.hypot(rx, ry)))
    se = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
    box = cv2.boxPoints(((r, r), (2 * rx + 1, 2 * ry + 1), angle))
    cv2.fillPoly(se, [np.round(box).astype(np.int32)], 1)
    return se, r


# How far a character's SE extends along and across the text direction.
def se_reach(c, cfg):
    return int(cfg["gap_ratio"] * c["text_h"]), int(cfg["vgap_ratio"] * c["text_h"])


# Box (y0, x0, y1, x1) that grow() would give, without the slow dilation.
def grown_box(c, cfg, angle=None):
    rx, ry = se_reach(c, cfg)
    if angle is not None:
        rx = ry = int(np.ceil(np.hypot(rx, ry)))
    return c["y"] - ry, c["x"] - rx, c["y"] + c["h"] + ry, c["x"] + c["w"] + rx


# Dilate a character by its own SE, sized from its height; returns (mask, y0, x0).
def grow(c, cfg, angle=None):
    rx, ry = se_reach(c, cfg)
    if angle is None:
        se = np.ones((_odd(ry), _odd(rx)), np.uint8)
        grown = cv2.dilate(np.pad(c["mask"], ((ry, ry), (rx, rx))).astype(np.uint8), se)
        return grown, c["y"] - ry, c["x"] - rx
    se, r = rotated_se(rx, ry, angle)
    padded = cv2.copyMakeBorder(c["mask"].astype(np.float32), r, r, r, r, cv2.BORDER_CONSTANT)
    # Same result as cv2.dilate, but faster for a large rotated SE.
    hits = cv2.filter2D(padded, -1, se.astype(np.float32), borderType=cv2.BORDER_CONSTANT)
    grown = (hits > 0.5).astype(np.uint8)
    return grown, c["y"] - r, c["x"] - r


# Direction of a line (not a vector) in degrees, in [-90, 90).
def _axis_angle(dx, dy):
    a = np.degrees(np.arctan2(dy, dx))
    return float((a + 90.0) % 180.0 - 90.0)


# Difference between two line directions, in [0, 90] degrees.
def angle_diff(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


# Local text direction of each character: the line through its nearest similar neighbours
# on either side, or None if it has no neighbour.
def local_directions(chars, cfg):
    if not chars:
        return []
    ctr = np.array([centre(c) for c in chars])
    h = np.array([c["h"] for c in chars], float)
    dist = np.hypot(ctr[:, None, 0] - ctr[None, :, 0], ctr[:, None, 1] - ctr[None, :, 1])
    reach = cfg["neighbour_ratio"] * (h[:, None] + h[None, :]) / 2.0
    np.fill_diagonal(dist, np.inf)
    angles = []
    for i, c in enumerate(chars):
        near = np.nonzero(dist[i] <= reach[i])[0]
        near = near[np.argsort(dist[i][near], kind="stable")]  # closest first
        near = [j for j in near if similar(c, chars[j], cfg)]
        if not near:
            angles.append(None)
            continue
        n1 = near[0]
        v1 = ctr[n1] - ctr[i]
        other = [j for j in near[1:] if np.dot(ctr[j] - ctr[i], v1) < 0]
        d = ctr[other[0]] - ctr[n1] if other else v1
        angles.append(_axis_angle(d[0], d[1]))
    return angles


# Add each character's mean hue vector (see s1_prepare.to_hue).
def measure_hue(chars, hue):
    for c in chars:
        region = hue[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]]
        c["hue"] = region[c["mask"]].mean(axis=0)


# Are two characters' hues close? Nearly grey characters match any hue.
def similar_hue(a, b, cfg):
    ha, hb = a["hue"], b["hue"]
    na, nb = np.hypot(*ha), np.hypot(*hb)
    if min(na, nb) < cfg["min_colour"]:
        return True
    diff = np.degrees(np.arccos(np.clip(np.dot(ha, hb) / (na * nb), -1, 1)))
    return bool(diff <= cfg["max_hue_diff"])


# Similar heights; or a short and a tall letter ("a" and "h") whose tops or bottoms line up.
def similar_height(a, b, cfg):
    ha, hb = a["text_h"], b["text_h"]
    r = ratio(ha, hb)
    return r <= cfg["max_height_ratio"] or bool(
        cfg["align"] and r <= cfg["align_height_ratio"]
        and aligned(a, b, cfg["align_tol"] * min(ha, hb)))


# Characters of one word have similar height, stroke width and (if grouping.hue is on) hue.
def similar(a, b, cfg):
    return (similar_height(a, b, cfg)
            and ratio(a["stroke_mean"], b["stroke_mean"]) <= cfg["max_stroke_ratio"]
            and (not cfg["hue"] or similar_hue(a, b, cfg)))


# Do two positioned masks (mask, y0, x0) share a pixel?
def overlap(ga, gb):
    (ma, ya, xa), (mb, yb, xb) = ga, gb
    y0, x0 = max(ya, yb), max(xa, xb)
    y1 = min(ya + ma.shape[0], yb + mb.shape[0])
    x1 = min(xa + ma.shape[1], xb + mb.shape[1])
    if y0 >= y1 or x0 >= x1:
        return False
    return bool((ma[y0 - ya:y1 - ya, x0 - xa:x1 - xa]
                 & mb[y0 - yb:y1 - yb, x0 - xb:x1 - xb]).any())


# Union-find root of i, with path halving.
def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


# Height of a character measured across the text direction (its box height is wrong if tilted).
def text_height(c, angle):
    a = np.radians(angle)
    across = c["hull"] @ np.array([-np.sin(a), np.cos(a)])
    return float(across.max() - across.min()) + 1


# Space between two characters along the line joining their centres, in character heights.
def char_gap(a, b):
    u = np.subtract(centre(b), centre(a))
    u = u / max(np.hypot(*u), 1e-6)
    space = (b["hull"] @ u).min() - (a["hull"] @ u).max()
    return max(space / ((a["text_h"] + b["text_h"]) / 2.0), 0.0)


# Split lines into words. links = (gap, i, j) per linked pair; returns the word root of each
# character. Only the smallest gaps that connect a line are used, i.e. those between neighbours.
def split_lines(links, n, cfg):
    line = list(range(n))
    neighbours = []
    for gap, i, j in sorted(links):
        ri, rj = _find(line, i), _find(line, j)
        if ri != rj:
            line[ri] = rj
            neighbours.append((gap, i, j))
    lines = {}
    for link in neighbours:
        lines.setdefault(_find(line, link[1]), []).append(link)

    word = list(range(n))
    for line_links in lines.values():
        if len(line_links) >= 3:
            median = np.median([gap for gap, _, _ in line_links])
            limit = max(cfg["split_ratio"] * median, cfg["min_split_gap"])
        else:  # too few gaps to tell what is usual
            limit = cfg["short_line_gap"]
        for gap, i, j in line_links:
            if gap <= limit:
                word[_find(word, i)] = _find(word, j)
    return [_find(word, i) for i in range(n)]


# Link similar characters whose grown masks reach each other, then split the lines into words.
# Adaptive orientation rotates each SE to the local text direction; fixed keeps it horizontal.
# Clusters with fewer than min_chars characters are never linked, which saves time.
def group(chars, hue, cfg, debug=None, tag="", min_chars=1):
    if cfg["orientation"] not in ("fixed", "adaptive"):
        raise ValueError(f"unknown orientation {cfg['orientation']!r}")
    if cfg["hue"]:
        measure_hue(chars, hue)
    for c in chars:
        c["text_h"] = c["h"]  # box height until the text direction is known
        c["angle"] = None
        outline = cv2.convexHull(cv2.findNonZero(c["mask"].astype(np.uint8))).reshape(-1, 2)
        c["hull"] = outline + [c["x"], c["y"]]
    adaptive = cfg["orientation"] == "adaptive"
    angles = local_directions(chars, cfg) if adaptive else [None] * len(chars)
    for c, a in zip(chars, angles):
        c["angle"] = a  # local text direction (or None); stage 8 uses it for curved outlines
        if a is not None:
            c["text_h"] = text_height(c, a)
    own = [(c["mask"].astype(np.uint8), c["y"], c["x"]) for c in chars]
    # Bounding boxes of the grown masks, to skip pairs that cannot touch.
    boxes = np.array([grown_box(c, cfg, a) for c, a in zip(chars, angles)]).reshape(-1, 4)
    grown = {}  # grown masks, made only when needed (growing is the slowest step)

    def grown_mask(i):
        if i not in grown:
            grown[i] = grow(chars[i], cfg, angles[i])
        return grown[i]

    # Could character i, once grown, touch character j? (quick check on their boxes)
    def may_reach(i, j):
        y0, x0, y1, x1 = boxes[i]
        c = chars[j]
        return c["y"] < y1 and c["y"] + c["h"] > y0 and c["x"] < x1 and c["x"] + c["w"] > x0

    def reaches(i, j):
        return may_reach(i, j) and overlap(grown_mask(i), own[j])

    pairs = []
    for i in range(len(chars)):
        y0, x0, y1, x1 = boxes[i]
        near = np.nonzero((boxes[i + 1:, 0] < y1) & (boxes[i + 1:, 2] > y0) &
                          (boxes[i + 1:, 1] < x1) & (boxes[i + 1:, 3] > x0))[0] + i + 1
        for j in near:
            ai, aj = angles[i], angles[j]
            if ai is not None and aj is not None and \
                    angle_diff(ai, aj) > cfg["max_angle_diff"]:
                continue
            if similar(chars[i], chars[j], cfg) and \
                    (may_reach(i, j) or may_reach(j, i)):
                pairs.append((i, j))

    # Size of the cluster each character could belong to.
    cluster = list(range(len(chars)))
    for i, j in pairs:
        cluster[_find(cluster, i)] = _find(cluster, j)
    roots = [_find(cluster, i) for i in range(len(chars))]
    size = np.bincount(roots, minlength=1)
    links = [(char_gap(chars[i], chars[j]), i, j) for i, j in pairs
             if size[roots[i]] >= min_chars and (reaches(i, j) or reaches(j, i))]

    groups = {}
    for c, root in zip(chars, split_lines(links, len(chars), cfg)):
        groups.setdefault(root, []).append(c)
    groups = list(groups.values())

    if debug is not None:
        linked = {id(c) for g in groups if len(g) > 1 for c in g}
        debug[f"groups{tag}"] = _paint_grown([grown_mask(i) for i, c in enumerate(chars)
                                              if id(c) in linked], hue.shape[:2])
    return groups


# Binary image of the grown masks of linked characters (debug).
def _paint_grown(grown, shape):
    out = np.zeros(shape, np.uint8)
    H, W = shape
    for m, y0, x0 in grown:
        ys, xs = max(y0, 0), max(x0, 0)
        ye, xe = min(y0 + m.shape[0], H), min(x0 + m.shape[1], W)
        out[ys:ye, xs:xe] |= m[ys - y0:ye - y0, xs - x0:xe - x0] * 255
    return out
