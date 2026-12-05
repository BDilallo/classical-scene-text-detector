from textdet.pipeline.helpers import ratio
# Stage 9b (once per image, before duplicates are removed): drop doubtful short words.
# Three or four similar shapes in a row are often not text, so these words need more evidence.


NEAR = 2.5  # a longer word counts as nearby within this x the letter height
SIMILAR = 1.5  # ... if its letter height differs by less than this
MAX_OVERLAP = 0.3  # ... and it is a separate word, not a longer version of the same box


# Is there a longer word of similar size next to this one?
def longer_word_near(b, boxes):
    return any(o["n"] >= 4
               and ratio(o["h"], b["h"]) <= SIMILAR
               and o["shape"].distance(b["shape"]) <= NEAR * b["h"]
               and o["shape"].intersection(b["shape"]).area < MAX_OVERLAP * b["shape"].area
               for o in boxes)


# Very even letters with clear edges.
def very_even(b, cfg):
    return (b["height_cv"] <= cfg["max_height_cv"]
            and b["stroke_width_cv"] <= cfg["max_stroke_width_cv"]
            and b["mean_stroke_cv"] <= cfg["max_mean_stroke_cv"]
            and b["mean_edge_support"] >= cfg["min_edge_support"])


# Keep a 3-letter word if another pass found it too, a longer word is nearby, or it is very even.
def keep_three(b, boxes, cfg):
    return b["votes"] >= 1 or very_even(b, cfg) or longer_word_near(b, boxes)


# Short words from the small-text passes: keep one if a longer word is nearby, or it is extremely even.
def drop_small_short(boxes, cfg):
    normal = [b for b in boxes if not b["short"]]
    return [b for b in boxes if not b["short"]
            or (cfg["enabled"] and (very_even(b, cfg) or longer_word_near(b, normal)))]


def drop_doubtful(boxes, cfg):
    boxes = drop_small_short(boxes, cfg["small_short"])
    three, four = cfg["three_letters"], cfg["four_letters"]
    kept = []
    for b in boxes:
        if b["n"] == 3 and three["enabled"] and not keep_three(b, boxes, three):
            continue
        if b["n"] == 4 and four["enabled"] and b["mean_edge_support"] < four["min_edge_support"]:
            continue
        kept.append(b)
    return kept
