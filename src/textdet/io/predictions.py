from pathlib import Path
import numpy as np
from textdet.io.dataset import PROJECT_ROOT
# Read and write predictions: one polygon per line as x1,y1,x2,y2,...,xn,yn.

PREDICTIONS_DIR = PROJECT_ROOT / "outputs" / "predictions"  


# Path of one image's prediction file.
def prediction_path(run_dir, split, image_id):
    return Path(run_dir) / split / f"{image_id}.txt"


# Write one image's polygons, one per line (empty file = no detections).
def write_predictions(run_dir, split, image_id, polygons):
    path = prediction_path(run_dir, split, image_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(str(int(v)) for v in np.asarray(p).reshape(-1)) for p in polygons]
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


# Read one image's polygons; a missing file raises, so an incomplete run is never scored.
def read_predictions(run_dir, split, image_id):
    path = prediction_path(run_dir, split, image_id)
    polygons = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            values = np.array(line.split(","), dtype=np.int32)
            if len(values) % 2:
                raise ValueError(f"{path}: odd number of coordinates")
            polygons.append(values.reshape(-1, 2))
    return polygons
