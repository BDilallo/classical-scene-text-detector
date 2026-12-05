import cv2
import numpy as np

# Centre (x, y) of a character's bounding box.
def centre(c):
    return c["x"] + c["w"] / 2.0, c["y"] + c["h"] / 2.0


# Larger / smaller of two positive values (1.0 = equal).
def ratio(u, v):
    return max(u, v) / max(min(u, v), 1e-6)


# Word direction in degrees, from a line fitted through the character centres.
def word_direction(word):
    ctr = np.array([centre(c) for c in word], np.float32)
    if len(ctr) < 2:
        return 0.0
    vx, vy, _, _ = cv2.fitLine(ctr, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return float(np.degrees(np.arctan2(vy, vx)))


# Letters sorted along the word.
def in_order(word):
    a = np.radians(word_direction(word))
    position = np.array([centre(c) for c in word]) @ np.array([np.cos(a), np.sin(a)])
    return [word[i] for i in np.argsort(position)]


# Do the tops or the bottoms of two characters line up, within tol px? ("a" and "h" share a
# baseline, "a" and "y" share a top.) Measured across the text direction of either, or upright.
def aligned(a, b, tol):
    for angle in {a.get("angle") or 0.0, b.get("angle") or 0.0, 0.0}:
        r = np.radians(angle)
        n = np.array([-np.sin(r), np.cos(r)])
        pa, pb = a["hull"] @ n, b["hull"] @ n
        if min(abs(pa.min() - pb.min()), abs(pa.max() - pb.max())) <= tol:
            return True
    return False


# Union of a word's character masks, cropped; returns (mask, x0, y0).
def word_mask(word):
    x0 = min(c["x"] for c in word)
    y0 = min(c["y"] for c in word)
    x1 = max(c["x"] + c["w"] for c in word)
    y1 = max(c["y"] + c["h"] for c in word)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for c in word:
        ys, xs = c["y"] - y0, c["x"] - x0
        mask[ys:ys + c["h"], xs:xs + c["w"]] |= c["mask"].astype(np.uint8)
    return mask, x0, y0
