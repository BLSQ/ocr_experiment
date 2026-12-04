"""Decide whether a form photo is good enough to read, without changing the photo.

Run from the project root, on photos or folders of photos:
    python preprocessing/quality_gate.py data/images_selection
    python preprocessing/quality_gate.py data/images --random 500 --sample 40   # 500 random photos; pick 40 to mark
    python preprocessing/quality_gate.py data/images --random 500 --labels marked.csv  # suggest thresholds

Measures, all on the original photo (↑ = higher is better, ↓ = lower is better):
- sharpness ↑: variance of the Laplacian (strength of the edges). Blurry photos score low.
- noise ↓: estimated standard deviation of the noise, in grey levels (see denoise.noise()).
- lines ↑: number of long ruled lines (horizontal + vertical). A photo with no table, or too blurry for the lines
  to survive the threshold, has few.
- text_boxes ↑, text_score ↑: number of text boxes the PP-OCRv5 detector finds, and their mean confidence. This is
  the most direct answer to "can text be detected in this photo?".

A photo passes if every measure is past its threshold in THRESHOLDS; otherwise the reasons are listed. The
thresholds are first guesses until photos marked by hand are available: with --labels (a CSV with columns photo and
readable, 1 = readable, 0 = not), it prints for each measure the threshold that best separates the two groups.

Only OpenCV, numpy and the PP-OCRv5 detector (ONNX) are used, so the same checks can run in a browser or on a phone.
The cheap measures (sharpness, noise, lines) take milliseconds and could even run on the live camera preview.

Saves to results/debug_check_quality/: measures.json (every photo's measures and result), and with --sample
to_label.csv (photos to mark by hand, spread from the lowest to the highest text score).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from denoise import noise
from table_crop import line_masks
from text_boxes import detect_text

OUT_DIR = Path("results/debug_check_quality")
PHOTO_SUFFIXES = {".png", ".jpg", ".jpeg"}
RANDOM_SEED = 0  # --random always picks the same photos, so photos marked by hand stay in the sample
MIN_LINE_LENGTH = 1 / 8  # share of the photo's width (or height) a ruled line must cover to be counted

# measure: (threshold, True if higher is better, reason given when the photo fails it). First guesses: set them
# with --labels once photos have been marked by hand.
THRESHOLDS = {
    "sharpness": (100.0, True, "blurry"),
    "noise": (10.0, False, "noisy"),
    "lines": (4, True, "no table lines"),
    "text_boxes": (5, True, "no text found"),
    "text_score": (0.6, True, "text unclear"),
}


def count_lines(gray: np.ndarray) -> int:
    """Count the long horizontal and vertical ruled lines of an image.

    Args:
        gray: Grayscale image.

    Returns:
        Number of line pieces at least MIN_LINE_LENGTH of the image's width (horizontal) or height (vertical).
    """
    h, w = gray.shape
    total = 0
    sizes = [(w, cv2.CC_STAT_WIDTH), (h, cv2.CC_STAT_HEIGHT)]  # horizontal lines by width, vertical by height
    for mask, (axis_length, size_index) in zip(line_masks(gray), sizes, strict=True):
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        total += int((stats[1:, size_index] >= MIN_LINE_LENGTH * axis_length).sum())  # row 0 is the background
    return total


def check_quality(image: np.ndarray, boxes: list[dict] | None = None) -> dict:
    """Measure a photo and decide whether it is good enough to read.

    Args:
        image: BGR photo, as it was taken.
        boxes: Text boxes already found by detect_text() on this photo, so the detector (the slow part) runs only
            once when the caller needs the boxes too. None runs the detector here.

    Returns:
        {"ok": bool, "reasons": [...], the measures (see the top of this file), "seconds": {"cheap", "detector"}}.
    """
    start = time.perf_counter()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    measures = {
        "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
        "noise": round(noise(gray), 2),
        "lines": count_lines(gray),
    }
    cheap_seconds = time.perf_counter() - start

    start = time.perf_counter()
    if boxes is None:
        boxes = detect_text(image)
    measures["text_boxes"] = len(boxes)
    measures["text_score"] = round(float(np.mean([box["score"] for box in boxes])), 3) if boxes else 0.0
    detector_seconds = time.perf_counter() - start

    reasons = [
        reason
        for name, (threshold, higher_is_better, reason) in THRESHOLDS.items()
        if (measures[name] < threshold if higher_is_better else measures[name] > threshold)
    ]
    return {
        "ok": not reasons,
        "reasons": reasons,
        **measures,
        "seconds": {"cheap": round(cheap_seconds, 3), "detector": round(detector_seconds, 3)},
    }


def photo_paths(paths: list[Path]) -> list[Path]:
    """List the photos given on the command line, opening folders.

    Args:
        paths: Photo files and/or folders of photos.

    Returns:
        The photo files, sorted within each folder.
    """
    found = []
    for path in paths:
        if path.is_dir():
            found += sorted(p for p in path.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
        else:
            found.append(path)
    return found


def best_threshold(values: np.ndarray, readable: np.ndarray, higher_is_better: bool) -> tuple[float, float]:
    """Find the threshold of one measure that best separates readable photos from unreadable ones.

    Balanced accuracy is used (the mean of the share of readable photos kept and of unreadable photos rejected), so
    a threshold is not rewarded for keeping everything when most photos are readable.

    Args:
        values: The measure for each marked photo.
        readable: True for each photo marked readable.
        higher_is_better: True if readable photos should have the higher values.

    Returns:
        The best threshold (a photo passes at or past it) and its balanced accuracy, from 0 to 1.
    """
    best = (float(values.min()), 0.0)
    for threshold in np.unique(values):
        passes = values >= threshold if higher_is_better else values <= threshold
        kept = passes[readable].mean() if readable.any() else 0.0
        rejected = (~passes[~readable]).mean() if (~readable).any() else 0.0
        accuracy = float((kept + rejected) / 2)
        if accuracy > best[1]:
            best = (float(threshold), accuracy)
    return best


def suggest_thresholds(results: dict[str, dict], labels_path: Path) -> None:
    """Print, for each measure, the medians of the two groups of marked photos and the best threshold.

    Args:
        results: check_quality() result of each photo, by file name.
        labels_path: CSV with columns photo (file name) and readable (1 or 0); rows with an empty readable are
            skipped.
    """
    with labels_path.open(newline="", encoding="utf-8") as file:
        marks = {
            row["photo"]: row["readable"].strip() == "1" for row in csv.DictReader(file) if row["readable"].strip()
        }
    marked = [name for name in marks if name in results]
    readable = np.array([marks[name] for name in marked], bool)
    print(f"\n{len(marked)} marked photos measured: {readable.sum()} readable, {(~readable).sum()} not")
    if not marked:
        return

    print(f"{'measure':<12}{'readable':>10}{'not':>10}{'threshold':>11}{'balanced acc':>14}  (median of each group)")
    for name, (_, higher_is_better, _) in THRESHOLDS.items():
        values = np.array([results[photo][name] for photo in marked], float)
        threshold, accuracy = best_threshold(values, readable, higher_is_better)
        sign = ">=" if higher_is_better else "<="
        medians = [
            f"{np.median(values[group]):>10.2f}" if group.any() else f"{'-':>10}" for group in (readable, ~readable)
        ]
        print(f"{name:<12}{''.join(medians)}{sign:>5}{threshold:>6.2f}{accuracy:>14.0%}")


def write_sample(results: dict[str, dict], n: int, out_path: Path) -> None:
    """Write a CSV of photos to mark by hand, spread from the lowest to the highest text score.

    A random sample would be mostly good photos; spreading over the text score includes the doubtful ones.

    Args:
        results: check_quality() result of each photo, by file name.
        n: Number of photos to pick.
        out_path: CSV to write, with columns photo and readable (left empty, to fill with 1 or 0).
    """
    names = sorted(results, key=lambda name: (results[name]["text_score"], results[name]["sharpness"]))
    picks = sorted({names[int(i)] for i in np.linspace(0, len(names) - 1, min(n, len(names)))})
    with out_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["photo", "readable"])
        writer.writerows([name, ""] for name in picks)


def main() -> None:
    """Check every photo given, print one line per photo and a summary, and save the measures."""
    parser = argparse.ArgumentParser(description="Decide whether form photos are good enough to read.")
    parser.add_argument("paths", nargs="+", type=Path, help="Photos and/or folders of photos")
    parser.add_argument("--labels", type=Path, help="CSV with columns photo, readable (1/0): suggest thresholds")
    parser.add_argument("--sample", type=int, help="Write this many photos to mark by hand to to_label.csv")
    parser.add_argument("--quiet", action="store_true", help="Don't print one line per photo")
    parser.add_argument("--random", type=int, help="Only measure this many photos, picked at random (same each run)")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    columns = ["sharpness", "noise", "lines", "text_boxes", "text_score"]
    if not args.quiet:
        print(f"{'photo':<45}{'ok':>4}" + "".join(f"{name:>12}" for name in columns) + "  reasons")
    results: dict[str, dict] = {}
    paths = photo_paths(args.paths)
    if args.random and args.random < len(paths):
        picks = np.random.default_rng(RANDOM_SEED).choice(len(paths), args.random, replace=False)
        paths = [paths[i] for i in sorted(picks)]
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"{path.name:<45}could not read")
            continue
        result = check_quality(image)
        results[path.name] = result
        if not args.quiet:
            values = "".join(f"{result[name]:>12}" for name in columns)
            print(f"{path.name:<45}{'yes' if result['ok'] else 'NO':>4}{values}  {', '.join(result['reasons'])}")

    if not results:
        return
    n_ok = sum(result["ok"] for result in results.values())
    cheap = np.mean([result["seconds"]["cheap"] for result in results.values()])
    detector = np.mean([result["seconds"]["detector"] for result in results.values()])
    print(f"\n{n_ok}/{len(results)} photos pass ({n_ok / len(results):.0%})")
    print(f"Mean seconds per photo: {cheap:.3f} cheap measures + {detector:.3f} text detector")
    for reason in [reason for _, _, reason in THRESHOLDS.values()]:
        n = sum(reason in result["reasons"] for result in results.values())
        if n:
            print(f"  {reason}: {n} photos")
    print("Spread of each measure (5th, 25th, 50th, 75th, 95th percentile):")
    for name in columns:
        percentiles = np.percentile([result[name] for result in results.values()], [5, 25, 50, 75, 95])
        print(f"  {name:<12}" + "".join(f"{value:>10.2f}" for value in percentiles))

    (OUT_DIR / "measures.json").write_text(
        json.dumps({"thresholds": THRESHOLDS, "photos": results}, indent=2), encoding="utf-8"
    )
    if args.sample:
        write_sample(results, args.sample, OUT_DIR / "to_label.csv")
        print(f"Wrote {OUT_DIR / 'to_label.csv'}: fill readable with 1 or 0, then run again with --labels")
    if args.labels:
        suggest_thresholds(results, args.labels)
    print(f"Saved results to {OUT_DIR}/")


if __name__ == "__main__":
    main()
