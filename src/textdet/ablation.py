import csv
from concurrent.futures import ProcessPoolExecutor
import cv2
from textdet.config import apply_overrides
from textdet.eval.matching import evaluate_image
from textdet.eval.metrics import recall_by_orientation, summarize
from textdet.io.dataset import image_set, load_groundtruth, load_image
from textdet.pipeline.detector import TextDetector
from textdet.runs import RESULTS_DIR
# Ablation study: remove or swap one pipeline component at a time.


ABLATION_DIR = RESULTS_DIR / "ablation"  # ablation tables: <set>.csv
WORKERS = 2  # kept low to limit CPU load
INF = ".inf"  # YAML infinity: disables a "max" rule


# (name, stage, description, config overrides); "full" is the unchanged pipeline
VARIANTS = [  
    ("full", "-", "Final pipeline (configs/default.yaml)", []),

    ("no_bilateral", "2", "No bilateral filter",
     ["preprocess.bilateral=null", "upscaled_pass.bilateral=null"]),
    ("no_clahe", "2", "No local contrast enhancement",
     ["preprocess.clahe=null"]),

    ("with_edge_cue", "4", "Strokes must also touch an edge (reconstruction)",
     ["candidates.combine=reconstruct"]),
    ("edge_only", "4", "Edge cue only (no top-hat)",
     ["candidates.combine=edge"]),
    ("pixel_and", "4", "Pixel-wise AND of the stroke and edge cues",
     ["candidates.combine=and"]),
    ("pixel_or", "4", "Pixel-wise OR of the stroke and edge cues",
     ["candidates.combine=or"]),
    ("bright_only", "4", "Bright text only (white top-hat)",
     ["candidates.polarities=[bright]"]),
    ("dark_only", "4", "Dark text only (black top-hat)",
     ["candidates.polarities=[dark]"]),

    ("no_thin_pass", "4b", "No extra pass for small text (full-size image)",
     ["thin_pass.enabled=off"]),
    ("no_upscaled_pass", "4b", "No extra pass for small text (enlarged image)",
     ["upscaled_pass.enabled=off"]),

    ("no_stroke_rules", "5", "No stroke-width rules on characters",
     [f"components.max_stroke_cv={INF}", f"components.max_stroke_ratio={INF}"]),

    ("fixed_grouping", "6", "Horizontal SE only (no local direction)",
     ["grouping.orientation=fixed"]),
    ("no_similarity", "6", "Group by distance only (no height/stroke/hue similarity)",
     [f"grouping.max_height_ratio={INF}", f"grouping.max_stroke_ratio={INF}",
      "grouping.hue=off"]),

    ("no_alignment", "6-7", "Short and tall letters are not matched by alignment",
     ["grouping.align=off", "words.two_heights=off"]),
    ("no_hue", "6", "No hue similarity between linked characters",
     ["grouping.hue=off"]),

    ("no_word_filters", "7", "No word filters (letter count only)",
     [f"words.max_height_cv={INF}", f"words.max_stroke_width_cv={INF}",
      f"words.max_mean_stroke_cv={INF}", "words.min_edge_support=0",
      f"words.thickness_range=[0,{INF}]", "words.min_density=0"]),
    ("no_short_words", "7", "No short (2-letter) words accepted from context",
     ["words.short_min_chars=3"]),

    ("no_extend", "7b", "Words not grown from their ends",
     ["extend.enabled=off"]),

    ("no_split", "7c", "Words joined across a space are not split",
     ["split.enabled=off"]),

    ("no_small_short_words", "9b", "Enlarged-image pass finds no words under 5 letters",
     ["small_short.enabled=off"]),
    ("no_three_letter_rules", "9b", "3-letter words need no extra evidence",
     ["three_letters.enabled=off"]),
    ("no_four_letter_rule", "9b", "4-letter words do not need clearer edges",
     ["four_letters.enabled=off"]),
    ("no_standalone_rules", "9c", "Standalone words need no extra evidence",
     ["standalone.enabled=off"]),

    ("rect_shape", "8", "Rotated rectangle for every word (no curved outline)",
     ["geometry.shape=rect"]),
    ("contour", "8", "Closed contour for every word (no curved outline)",
     ["geometry.shape=contour"]),
    ("no_padding", "8", "No padding around the word",
     ["geometry.pad_ratio=0"]),

    ("single_scale", "1", "Single scale (no pyramid)",
     ["multiscale.levels=1", "upscaled_pass.enabled=off"]),
]


# Use one OpenCV thread per worker process (the default is one per core).
def init_worker():
    cv2.setNumThreads(1)


# Detect and score one image (runs in a worker process).
def run_image(job):
    cfg, split, image_id = job
    polygons = TextDetector(cfg).detect(load_image(split, image_id))
    return evaluate_image(polygons, load_groundtruth(split, image_id))


# Score one variant on every image of the set.
def run_variant(base_cfg, overrides, split, ids, pool):
    cfg = apply_overrides(base_cfg, overrides)
    results = list(pool.map(run_image, [(cfg, split, i) for i in ids], chunksize=4))
    return summarize(results), recall_by_orientation(results)


# Run every variant on the set and write the table to results/ablation/<set>.csv.
def run_ablation(base_cfg, set_name):
    split, ids = image_set(set_name)
    print(f"Running ablation on {set_name}...", flush=True)
    rows = []
    with ProcessPoolExecutor(WORKERS, initializer=init_worker) as pool:
        for n, (name, stage, description, overrides) in enumerate(VARIANTS, 1):
            print(f"  {n}/{len(VARIANTS)} {name}", flush=True)
            s, o = run_variant(base_cfg, overrides, split, ids, pool)
            rows.append({"name": name, "stage": stage, "description": description,
                         "precision": s["precision"], "recall": s["recall"], "f1": s["f1"],
                         "n_det": s["n_det"], "n_matched": s["n_matched"], "n_gt": s["n_gt"],
                         "recall_h": o["h"]["recall"], "recall_m": o["m"]["recall"],
                         "recall_c": o["c"]["recall"]})

    full = next(r["f1"] for r in rows if r["name"] == "full")
    for r in rows:
        r["delta_f1"] = r["f1"] - full

    ABLATION_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = ABLATION_DIR / f"{set_name}.csv"
    fields = ["name", "stage", "description", "precision", "recall", "f1", "delta_f1",
              "n_det", "n_matched", "n_gt", "recall_h", "recall_m", "recall_c"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"ablation: {len(VARIANTS)} variants saved to {out_csv.relative_to(RESULTS_DIR.parent.parent)}",
          flush=True)
