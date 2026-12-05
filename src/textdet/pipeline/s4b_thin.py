import cv2
import numpy as np
from textdet.pipeline.s4_candidates import combine, tophat_response
from textdet.pipeline.s7_words import letter_heights
# Stage 4b (once per polarity): extra passes for small text, on the full-size image (thin_pass)
# and on an enlarged one (upscaled_pass). t is that pass's section of the config.
# A smaller top-hat and a local threshold find thin, faint strokes that stage 4 misses. They also
# find more clutter, so stages 5-7 run on this mask with stricter rules.


PEAK_WINDOW = 15  # px: neighbourhood of the local threshold
FEW_LETTERS = 5  # words with fewer letters than this need extra evidence (stage 9b)


# Candidate mask: pixels above a fraction of the strongest top-hat response nearby.
def candidates(gray, edges, polarity, cfg, t, debug=None, tag=""):
    c = cfg["candidates"]
    response = tophat_response(gray, polarity, t["tophat_size"])
    peak = cv2.dilate(response, np.ones((PEAK_WINDOW, PEAK_WINDOW), np.uint8))
    peak = cv2.blur(peak, (PEAK_WINDOW, PEAK_WINDOW)).astype(np.float32)
    limit = np.maximum(t["threshold"] * peak, c["min_tophat"])
    mask = combine(np.where(response > limit, 255, 0).astype(np.uint8), edges, c["combine"])
    if debug is not None:
        debug[f"candidates{tag}"] = mask
    return mask


# Config for stages 5-7 of the pass: small letters only, longer and more even words.
def strict_config(cfg, t, image_h):
    return {**cfg,
            "components": {**cfg["components"], "min_height": t["min_letter_height"],
                           "max_height_ratio": t["max_blob_height"] / image_h},
            "words": {**cfg["words"], "min_chars": t["min_chars"],
                      "short_min_chars": t["min_chars"],  # no short words
                      "max_height_cv": min(t["max_height_cv"], cfg["words"]["max_height_cv"])}}


# Keep only small text; stage 4 already handles the rest. The letters of short words are marked
# now, because the word may still grow.
def small_words(words, t):
    words = [w for w in words if np.median(letter_heights(w)) <= t["max_letter_height"]]
    for w in words:
        if len(w) < FEW_LETTERS:
            for c in w:
                c["short"] = True
    return words
