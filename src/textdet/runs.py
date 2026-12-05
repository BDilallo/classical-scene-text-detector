import json
from textdet.eval.matching import evaluate_image
from textdet.eval.metrics import recall_by_orientation, summarize
from textdet.io.dataset import PROJECT_ROOT, image_set, load_groundtruth, load_image
from textdet.io.predictions import PREDICTIONS_DIR, read_predictions, write_predictions
from textdet.viz.debug import draw_overlay, save_debug
# Run a detector on an image set, save its predictions, and score them.


RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"  
DEBUG_DIR = PROJECT_ROOT / "outputs" / "debug"


# Run the detector on every image of the set and save its predictions.
# The first n_debug images also save per-stage images and an overlay.
def predict(detector, run_name, set_name, n_debug=0):
    split, ids = image_set(set_name)
    run_dir = PREDICTIONS_DIR / run_name
    print(f"Running {run_name} on {set_name}...", flush=True)
    for n, image_id in enumerate(ids, 1):
        img = load_image(split, image_id)
        if n <= n_debug:
            stages = {}
            polygons = detector.detect(img, stages)
            overlay = draw_overlay(img, polygons, load_groundtruth(split, image_id))
            save_debug(DEBUG_DIR / run_name, image_id, stages, overlay)
        else:
            polygons = detector.detect(img)
        write_predictions(run_dir, split, image_id, polygons)


# Score a run's saved predictions against the ground truth.
def score(run_name, set_name):
    split, ids = image_set(set_name)
    run_dir = PREDICTIONS_DIR / run_name
    results = [evaluate_image(read_predictions(run_dir, split, i), load_groundtruth(split, i))
               for i in ids]
    return _report(run_name, set_name, results)


# Score the ground truth (don't-care included) against itself; anything below 1.0 is a bug.
def check(set_name):
    split, ids = image_set(set_name)
    print(f"Checking scoring on {set_name}...", flush=True)
    results = []
    for image_id in ids:
        words = load_groundtruth(split, image_id)
        results.append(evaluate_image([w["polygon"] for w in words], words))
    summary = _report("groundtruth", set_name, results)
    if summary["precision"] != 1.0 or summary["recall"] != 1.0:
        raise RuntimeError("Ground truth does not score 1.0 against itself: "
                           "the evaluation code is broken.")


# Save the scores to results/<run>/<set>.json
def _report(run_name, set_name, results):
    summary = summarize(results)
    by_orientation = recall_by_orientation(results)

    out_dir = RESULTS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{set_name}.json"
    out.write_text(json.dumps({"run": run_name, "set": set_name, "summary": summary,
                               "recall_by_orientation": by_orientation}, indent=2))
    print(f"{run_name}: P {summary['precision']:.4f}  R {summary['recall']:.4f}  "
          f"F1 {summary['f1']:.4f}", flush=True)
    return summary
