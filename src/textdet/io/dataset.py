from pathlib import Path
import cv2
from textdet.io.gt_parser import parse_groundtruth
# Locate and load Total-Text images, ground truth and image sets.

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # the project folder
TOTALTEXT_DIR = PROJECT_ROOT / "data" / "totaltext"  # dataset images and ground truth
SUBSETS_DIR = PROJECT_ROOT / "data" / "subsets"  # image ID lists such as dev50.txt

SPLITS = ("Train", "Test")  # dataset folders
SETS = ("dev50", "val", "test")  # image sets main.py accepts
IMAGE_EXTENSIONS = (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG")  # case varies by image


# Raise if split is not Train or Test.
def _check_split(split):
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


# 'img123' -> 123, for numeric sorting (img2 before img10).
def _image_number(image_id):
    return int(image_id[3:])


# Image IDs (e.g. 'img11') of a split, sorted numerically.
def list_image_ids(split):
    _check_split(split)
    gt_dir = TOTALTEXT_DIR / "Groundtruth" / split
    ids = [p.stem.removeprefix("poly_gt_") for p in gt_dir.glob("poly_gt_*.txt")]
    return sorted(ids, key=_image_number)


# Image IDs listed in data/subsets/<name>.txt, one per line.
def load_subset(name):
    path = SUBSETS_DIR / f"{name}.txt"
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


# (split, image IDs) for dev50 (tuning), val (rest of Train) or test (Test split).
def image_set(name):
    if name not in SETS:
        raise ValueError(f"image set must be one of {SETS}, got {name!r}")
    if name == "test":
        return "Test", list_image_ids("Test")
    dev50 = load_subset("dev50")
    if name == "val":
        exclude = set(dev50)
        return "Train", [i for i in list_image_ids("Train") if i not in exclude]
    return "Train", dev50


# Path of an image file; extensions vary in case (e.g. img61.JPG).
def image_path(split, image_id):
    _check_split(split)
    for ext in IMAGE_EXTENSIONS:
        p = TOTALTEXT_DIR / "Images" / split / (image_id + ext)
        if p.exists():
            return p
    raise FileNotFoundError(f"No image for {split}/{image_id}")


# Path of an image's ground-truth file.
def gt_path(split, image_id):
    _check_split(split)
    return TOTALTEXT_DIR / "Groundtruth" / split / f"poly_gt_{image_id}.txt"


# Load an image as BGR uint8, ignoring EXIF rotation (the GT is drawn on the raw pixels).
def load_image(split, image_id):
    img = cv2.imread(str(image_path(split, image_id)),
                     cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise IOError(f"OpenCV could not read {split}/{image_id}")
    return img


# Word dicts for one image (see parse_groundtruth).
def load_groundtruth(split, image_id):
    return parse_groundtruth(gt_path(split, image_id))
