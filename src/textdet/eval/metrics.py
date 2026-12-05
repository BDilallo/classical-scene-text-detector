from textdet.io.gt_parser import ORIENTATIONS, UNKNOWN
# Combine per-image results into precision, recall and F1.

# num / den, or 0 when den is 0.
def _ratio(num, den):
    return num / den if den else 0.0


# Harmonic mean of precision and recall.
def f1(precision, recall):
    return _ratio(2 * precision * recall, precision + recall)


# Sum the per-image counts over all images, then compute P, R and F1.
def summarize(results):
    n_det = sum(r["n_det"] for r in results)
    n_gt = sum(r["n_gt"] for r in results)
    n_matched = sum(r["n_matched"] for r in results)
    precision = _ratio(n_matched, n_det)
    recall = _ratio(n_matched, n_gt)
    return {
        "n_images": len(results),
        "n_det": n_det,
        "n_gt": n_gt,
        "n_matched": n_matched,
        "n_ignored_det": sum(r["n_ignored_det"] for r in results),
        "n_invalid_det": sum(r["n_invalid_det"] for r in results),
        "precision": precision,
        "recall": recall,
        "f1": f1(precision, recall),
    }


# Recall per orientation tag (unmatched detections have no tag, so precision can't be split).
def recall_by_orientation(results):
    out = {}
    for tag in ORIENTATIONS + (UNKNOWN,):
        words = [w for r in results for w in r["gt"] if w["orientation"] == tag]
        matched = sum(w["matched"] for w in words)
        out[tag] = {"n_gt": len(words), "n_matched": matched,
                    "recall": _ratio(matched, len(words))}
    return out
