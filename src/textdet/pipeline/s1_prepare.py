import cv2
import numpy as np
# Stage 1 (once per image): resize, grayscale, hue and lightness, Gaussian pyramids.


# Resize so the long side equals long_side
def resize_long_side(img, long_side):
    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=interp), scale


# Grayscale
def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# cos and sin of every OpenCV hue value (0-179, in steps of 2 degrees).
HUE_ANGLE = np.radians(np.arange(256, dtype=np.float32) * 2)
HUE_COS, HUE_SIN = np.cos(HUE_ANGLE), np.sin(HUE_ANGLE)


# Hue as a 2-channel image (cos, sin), weighted by colour strength (max - min of B, G, R).
# This avoids the jump from 360 to 0 degrees, and grey pixels become (0, 0).
def to_hue(img):
    hue = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 0]
    b, g, r = cv2.split(img)
    strength = cv2.subtract(cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r))
    strength = strength.astype(np.float32)
    return cv2.merge([strength * cv2.LUT(hue, HUE_COS), strength * cv2.LUT(hue, HUE_SIN)])


# Lightness (0-100): how bright a colour looks to the eye. Used by stage 7b.
def to_lightness(img):
    return cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[..., 0]


# Gaussian pyramid (full size, half, quarter, ...) so large text shrinks to a size the SEs can detect.
def gaussian_pyramid(img, levels):
    pyramid = [img]
    for _ in range(levels - 1):
        pyramid.append(cv2.pyrDown(pyramid[-1]))
    return pyramid


# Resize, then build the grayscale, hue and lightness pyramids; returns them and the scale.
def prepare(img, preprocess_cfg, multiscale_cfg, debug=None):
    resized, scale = resize_long_side(img, preprocess_cfg["long_side"])
    gray = to_gray(resized)
    if debug is not None:
        debug["gray"] = gray
    n = multiscale_cfg["levels"]
    return (gaussian_pyramid(gray, n), gaussian_pyramid(to_hue(resized), n),
            gaussian_pyramid(to_lightness(resized), n), scale)
