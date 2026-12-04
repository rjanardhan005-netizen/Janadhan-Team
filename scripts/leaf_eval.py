"""Experimental CitrusUAT foreground model. Never estimates lesion severity.

Run with Python, NumPy and OpenCV from PhytoSim-AI. Original data are read only.
Reference masks are source-provided automated leaf silhouettes.
"""
import csv
from hashlib import sha256
import json
from pathlib import Path
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data"
OUT = ROOT / "reports/severity_improvement"
SIZE = (256, 192)


def features(image):
    bgr = cv.resize(image, SIZE, interpolation=cv.INTER_AREA)
    lab = cv.cvtColor(bgr, cv.COLOR_BGR2LAB)
    y, x = np.indices(bgr.shape[:2])
    return np.dstack((bgr, lab, abs(x - SIZE[0]/2), abs(y - SIZE[1]/2))).astype(np.float32).reshape(-1, 8)


def silhouette(model, image, cleanup=True):
    mask = model.predict(features(image))[1].reshape(SIZE[::-1]).astype(np.uint8)
    if cleanup:
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        mask.fill(0)
        if contours:
            cv.drawContours(mask, [max(contours, key=cv.contourArea)], -1, 1, cv.FILLED)
    return mask.astype(bool)


def read_pair(row):
    image = ROOT.parent / row["image"]
    assert sha256(image.read_bytes()).hexdigest() == row["processed_sha256"]
    mask = cv.imread(str(row["mask"]), cv.IMREAD_GRAYSCALE)
    assert mask is not None and mask.shape == (int(row["orig_height"]), int(row["orig_width"]))
    target = cv.resize(mask, SIZE, interpolation=cv.INTER_NEAREST) > 127
    return cv.imread(str(image)), target


def evaluate(model, rows, cleanup):
    scores = []
    for row in rows:
        image, truth = read_pair(row)
        predicted = silhouette(model, image, cleanup)
        intersection = int((predicted & truth).sum())
        union = int((predicted | truth).sum())
        assert union > 0
        scores.append(dict(id=row["id"], disease=row["raw_disease"], iou=intersection/union,
                           dice=2*intersection/(union+intersection)))
    return dict(n=len(rows), mean_iou=float(np.mean([r["iou"] for r in scores])),
                mean_dice=float(np.mean([r["dice"] for r in scores])), rows=scores)


def main():
    cv.setNumThreads(1)
    cv.setRNGSeed(4050)
    rng = np.random.default_rng(4050)
    OUT.mkdir(parents=True, exist_ok=True)
    source = DATA / "raw/images/zenodo_orange_citrusuat/extracted/CitrusUAT_dataset/CitrusUAT_dataset"
    masks = {sha256(p.read_bytes()).hexdigest(): source / "Masks" / (p.stem + "_mask.png")
             for p in sorted((source / "Images").glob("*.jpg"))}
    splits = {}
    used = set()
    for split in ("train", "val", "test"):
        with (DATA / f"manifests/images_{split}.csv").open(encoding="utf8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["source_dataset"] == "Zenodo_CitrusUAT"]
        for row in rows:
            key = row["sha256"]
            assert row["split"] == split and key not in used
            used.add(key)
            row["mask"] = masks[key]
            assert row["mask"].is_file()
        splits[split] = rows
    assert len(used) == len(masks) == 953
    train = rng.choice(splits["train"], size=96, replace=False)
    x, y = [], []
    for row in train:
        image, truth = read_pair(row)
        indices = rng.choice(truth.size, 512, replace=False)
        x.append(features(image)[indices])
        y.append(truth.ravel()[indices])
    model = cv.ml.RTrees_create()
    model.setMaxDepth(10)
    model.setMinSampleCount(12)
    model.setTermCriteria((cv.TERM_CRITERIA_MAX_ITER, 20, 0))
    assert model.train(np.vstack(x), cv.ml.ROW_SAMPLE, np.concatenate(y).astype(np.int32))
    path = OUT / "leaf_citrus_experimental.xml"
    model.save(str(path))
    model = cv.ml.RTrees_load(str(path))
    val = {key: evaluate(model, splits["val"], key == "largest_filled")
           for key in ("raw", "largest_filled")}
    choice = max(val, key=lambda k: val[k]["mean_iou"])
    result = dict(reference="CitrusUAT automated leaf masks, DOI 10.1016/j.dib.2023.109908",
                  scope="Orange leaf silhouette only, no lesion or severity validation",
                  resolution=SIZE, training_ids=[row["id"] for row in train],
                  validation=val, selected=choice, model_sha256=sha256(path.read_bytes()).hexdigest(),
                  test=evaluate(model, splits["test"], choice == "largest_filled"))
    (OUT / "leaf_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(choice, [(k, v["mean_iou"], v["mean_dice"]) for k, v in val.items()],
          result["test"]["mean_iou"], result["test"]["mean_dice"])


if __name__ == "__main__":
    main()
