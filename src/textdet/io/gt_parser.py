import re
import numpy as np
# Parse Total-Text ground-truth files (poly_gt_imgN.txt).

ORIENTATIONS = ("h", "m", "c")  # horizontal, multi-oriented, curved
DONT_CARE = "#"  # label for unreadable text
UNKNOWN = "unknown"  # orientation for labels that match no tag (typos)

X_RE = re.compile(r"x:\s*\[\[(.*?)\]\]")  
Y_RE = re.compile(r"y:\s*\[\[(.*?)\]\]") 
ORNT_RE = re.compile(r"ornt:\s*\[\s*(?:u?(['\"])(.*?)\1)?\s*\]")  
TRANS_RE = re.compile(r"transcriptions:\s*\[\s*(?:u?(['\"])(.*)\1)?\s*\]")  


# Join wrapped lines so each record is one line starting with 'x:'.
def join_wrapped_lines(lines):
    records = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("x:") or not records:
            records.append(line)
        else:
            records[-1] += " " + line
    return records


# Map a raw label with typos.
def normalize_orientation(raw):
    label = (raw or "").strip(" '\"").lower()
    if label in ORIENTATIONS or label == DONT_CARE:
        return label
    return UNKNOWN


# Parse one record into a word dict.
def parse_record(record):
    xs = np.array(X_RE.search(record).group(1).split(), dtype=np.int32)
    ys = np.array(Y_RE.search(record).group(1).split(), dtype=np.int32)
    ornt = ORNT_RE.search(record)
    trans = TRANS_RE.search(record)

    orientation = normalize_orientation(ornt.group(2) if ornt else "")
    transcription = (trans.group(2) or "") if trans else ""
    return {
        "polygon": np.stack([xs, ys], axis=1),
        "orientation": orientation,
        "transcription": transcription,
        "dont_care": orientation == DONT_CARE or transcription == DONT_CARE,
    }


# Word dicts for one file: polygon (N, 2) int32, orientation, transcription, dont_care.
def parse_groundtruth(gt_path):
    with open(gt_path, encoding="utf-8") as f:
        return [parse_record(r) for r in join_wrapped_lines(f.readlines())]
