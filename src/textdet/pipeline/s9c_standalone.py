import cv2
import numpy as np
from textdet.pipeline.helpers import ratio
# Stage 9c (once per image, last step): drop doubtful standalone words.
# Words usually line up with other words, so one on its own needs more evidence.


SIMILAR = 2.0  # boxes can only line up if their heights differ by less than this
LINE_TOL = 0.5  # same line: centre at most this x the height away from the line
MAX_GAP = 1.5  # directly above or below: at most this x the height away


# Centre, length, height and direction of a box.
def frame(poly):
    centre, (w, h), angle = cv2.minAreaRect(np.asarray(poly, np.float32))
    a = np.radians(angle if w >= h else angle + 90)
    return np.array(centre), max(w, h), max(min(w, h), 1.0), np.array([np.cos(a), np.sin(a)])


# Is box b on the same line as box a (at any distance), or directly above or below it?
def lines_up(a, b):
    (ca, la, ha, u), (cb, lb, hb, _) = a, b
    if ratio(ha, hb) > SIMILAR:
        return False
    along, across = abs((cb - ca) @ u), abs((cb - ca) @ np.array([-u[1], u[0]]))
    beside = across <= LINE_TOL * max(ha, hb)
    stacked = along < (la + lb) / 2 and across - (ha + hb) / 2 <= MAX_GAP * ha
    return beside or stacked


# Keep a standalone word if another pass found it too, or it is long, even and has clear edges.
def keep_standalone(b, box, cfg):
    _, length, height, _ = box
    return b["votes"] >= 1 or (length >= cfg["min_aspect"] * height
                               and b["height_cv"] <= cfg["max_height_cv"]
                               and b["mean_stroke_cv"] <= cfg["max_mean_stroke_cv"]
                               and b["mean_edge_support"] >= cfg["min_edge_support"])


def drop_standalone(boxes, cfg):
    if not cfg["enabled"]:
        return boxes
    frames = [frame(b["poly"]) for b in boxes]
    return [b for i, b in enumerate(boxes)
            if any(lines_up(frames[i], f) for j, f in enumerate(frames) if j != i)
            or keep_standalone(b, frames[i], cfg)]
