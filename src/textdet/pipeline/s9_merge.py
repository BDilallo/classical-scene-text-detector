import numpy as np
from textdet.shapes import to_shape
# Stage 9 (once per image): map back to original pixels and remove duplicates.


SAME_BOX = 0.6  # boxes with at least this IoU count as the same one


# Level pixels -> original image pixels.
def to_original(poly, level, scale):
    return np.round(poly * (2 ** level / scale)).astype(np.int32)


# Number of other passes that found nearly the same box. Short words from the small-text passes
# are too unreliable to count.
def count_votes(boxes):
    for b in boxes:
        sources = set()
        for o in boxes:
            if not o["short"] and o["source"] != b["source"] and o["source"] not in sources \
                    and b["shape"].intersects(o["shape"]):
                inter = b["shape"].intersection(o["shape"]).area
                if inter >= SAME_BOX * (b["shape"].area + o["shape"].area - inter):
                    sources.add(o["source"])
        b["votes"] = len(sources)


# All boxes in original image pixels, with their votes. Detections are (polygon, word_info, level,
# name of the pass); h (the letter height) is also converted to original pixels.
def collect(detections, extra, scale):
    boxes = []
    for is_extra, found in ((False, detections), (True, extra)):
        for poly, info, level, source in found:
            poly = to_original(poly, level, scale)
            shape = to_shape(poly)
            if shape is not None:
                boxes.append({**info, "h": info["h"] * 2 ** level / scale, "poly": poly,
                              "shape": shape, "source": source, "extra": is_extra})
    count_votes(boxes)
    return boxes


# The same word is often found by several passes (image sizes, polarities, small-text passes).
# Keep the boxes that most passes agree on, then those with the best score (see s8_polygons), and
# drop any that mostly overlap a kept one. Extra detections come last, so they never replace a
# normal one.
def merge(boxes, cfg):
    kept = []
    for b in sorted(boxes, key=lambda b: (b["extra"], -b["votes"], -b["score"])):
        shape = b["shape"]
        duplicate = any(shape.intersects(k["shape"])
                        and shape.intersection(k["shape"]).area
                        > cfg["merge_overlap"] * min(shape.area, k["shape"].area) for k in kept)
        if not duplicate:
            kept.append(b)
    return kept
