import cv2
# Stage 2 (once per pyramid level): denoise, then local contrast enhancement.


# Bilateral filter
def denoise(gray, cfg):
    return cv2.bilateralFilter(gray, cfg["d"], cfg["sigma_color"], cfg["sigma_space"])


# CLAHE: contrast-limited local histogram equalization.
def local_contrast(gray, cfg):
    clahe = cv2.createCLAHE(clipLimit=cfg["clip_limit"],
                            tileGridSize=(cfg["tiles"], cfg["tiles"]))
    return clahe.apply(gray)


# Denoise then enhance
def enhance(gray, cfg, debug=None, tag=""):
    if cfg["bilateral"] is not None:
        gray = denoise(gray, cfg["bilateral"])
    if cfg["clahe"] is not None:
        gray = local_contrast(gray, cfg["clahe"])
    if debug is not None:
        debug[f"enhanced{tag}"] = gray
    return gray
