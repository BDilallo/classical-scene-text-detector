import numpy as np
from textdet.pipeline.helpers import centre, in_order
from textdet.pipeline.s7_words import letter_heights
from textdet.pipeline.s7b_extend import letter_gap, lightness
# Stage 7c (once per polarity): split words that were joined across a space.
# Otsu's method sorts a word's letter gaps into small and large ones; the word is cut at the large
# ones if they clearly stand out.


MIN_STEP = 0.05  # smallest difference between the two kinds of gap, x the letter height


# Smallest gap that counts as a space (x the letter height), or None if no gap stands out.
def space_limit(gaps, cfg):
    s = np.sort(gaps)
    if len(s) < 3:
        return None
    k = max(range(1, len(s)),
            key=lambda i: i * (len(s) - i) * (s[i:].mean() - s[:i].mean()) ** 2)
    if k < 2 or s[k] - s[k - 1] < MIN_STEP \
            or s[k] < max(cfg["min_ratio"] * np.median(s[:k]), cfg["min_gap"]):
        return None
    return s[k]


# Share of the gap between two letters that has the text's lightness (a missed letter).
def ink_between(a, b, light, h, ink, paper):
    c0 = np.array(centre(a))
    u = np.array(centre(b)) - c0
    u = u / max(np.hypot(*u), 1e-6)
    start, end = (a["hull"] @ u).max() - c0 @ u, (b["hull"] @ u).min() - c0 @ u
    if end - start < 2:
        return 0.0
    along = np.arange(start + 1, end)[:, None]
    across = np.arange(-0.4 * h, 0.4 * h + 0.1)[None]
    xs = np.rint(c0[0] + along * u[0] - across * u[1]).astype(int)
    ys = np.rint(c0[1] + along * u[1] + across * u[0]).astype(int)
    values = light[ys.clip(0, light.shape[0] - 1), xs.clip(0, light.shape[1] - 1)]
    return float((np.abs(values - ink) < np.abs(values - paper)).mean()) if values.size else 0.0


# Cut one word at its spaces; single letters left over are dropped.
def split_word(word, light, cfg):
    letters = in_order(word)
    h = float(np.median(letter_heights(letters)))
    pairs = list(zip(letters, letters[1:]))
    gaps = np.array([letter_gap(a, b) for a, b in pairs]) / h
    limit = space_limit(gaps, cfg)
    if limit is None:
        return [word]
    levels = lightness(letters, light, h, cfg)
    cuts = [i + 1 for i, (a, b) in enumerate(pairs) if gaps[i] >= limit
            and (levels is None or ink_between(a, b, light, h, *levels) <= cfg["max_ink"])]
    if not cuts:
        return [word]
    ends = [0] + cuts + [len(letters)]
    return [letters[i:j] for i, j in zip(ends, ends[1:]) if j - i >= 2]


def split(words, light, cfg):
    if not cfg["enabled"]:
        return words
    return [part for word in words
            for part in (split_word(word, light, cfg) if len(word) >= 4 else [word])]
