"""Read the table of a form photo into JSON: every cell's position in the photo, its row and column names and value.

Usage (from the project root):
    python extract_table.py data/images_selection           # every photo in the folder
    python extract_table.py data/images_selection/<photo>.png

Steps, all on the photo as it was taken (nothing is straightened, cropped or enhanced):
1. Quality gate: check_quality() from preprocessing/quality_gate.py. A photo that fails stops here; its JSON only
   says why.
2. Grid: find_grid() from preprocessing/grid_lines.py: fitted row and column lines, and 4-corner cells in photo
   pixels. Every line runs from border to border of the table, so cells are never merged.
3. Text in cells: a cell holds text if enough of its inside (away from its ruled lines) is ink. The text detector's
   boxes are not used for this, because on real photos it often returns one box for a whole table row.
4. Read: every cell with text is cut out along its 4 corners, enlarged to READ_HEIGHT pixels tall and read by the
   PP-OCRv5 mobile recognizer (ONNX, run directly with onnxruntime at the crop's own width, which is ~4x faster
   than through rapidocr). Only Latin letters, digits and punctuation can be read (see ALLOWED).
5. Names: the top rows whose filled cells mostly contain letters are header rows, and the left columns of the
   same kind are header columns. A cell's column name is the text of the header cells above it, its row name the
   text of the header cells to its left. Values are not checked against any form version yet.

Only OpenCV, numpy and two small ONNX models (PP-OCRv5 mobile detector and recognizer) are used, so the same steps
can run in a browser (OpenCV.js + onnxruntime-web) or on a phone.

Saves results/extract_table/<photo>.json, and results/debug_extract_table/<photo>_extract.png: the photo with the
cells (green), the text detector's boxes (blue) and the values read (red).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import rapidocr

# The step scripts import each other by file name (e.g. `from table_crop import line_masks`), so their folder must
# be on the import path before importing them.
sys.path.insert(0, str(Path(__file__).parent / "preprocessing"))

# Imported by file name, like the step scripts import each other, so each module (and the text detector it loads)
# exists only once.
from grid_lines import EXPECTED_CSV, draw_grid, find_grid, load_expected
from quality_gate import check_quality, photo_paths
from table_crop import line_masks
from text_boxes import detect_text

OUT_DIR = Path("results/extract_table")
DEBUG_DIR = Path("results/debug_extract_table")
REC_MODEL = Path(rapidocr.__file__).parent / "models" / "ch_PP-OCRv5_rec_mobile.onnx"  # downloaded by rapidocr
READ_HEIGHT = 48  # the recognizer reads text lines 48 pixels tall
INK_MARGIN = 0.15  # share of each cell side left out when looking for ink (ruled lines, their blur)
READ_MARGIN = 0.06  # share of each cell side left out of the crop that is read (so the lines are not read as "1")
MIN_INK = 0.03  # share of dark pixels in a cell's inside for the cell to hold text
LOW_CONFIDENCE = 0.5  # a value read with less confidence than this is flagged
HEADER_SHARE = 0.6  # a row (column) is a header if at least this share of its filled cells contain letters

# The recognizer and its characters. The list is stored in the model file; index 0 is the CTC "blank" (no
# character) and a space is added at the end, as PaddleOCR does.
REC = ort.InferenceSession(str(REC_MODEL), providers=["CPUExecutionProvider"])
REC_INPUT = REC.get_inputs()[0].name
CHARACTERS = ["", *REC.get_modelmeta().custom_metadata_map["character"].splitlines(), " "]
# The model knows 18,000 characters, mostly Chinese. Only these can be read, so a smudged digit is not taken for a
# Chinese character: printable ASCII and accented Latin letters, plus the blank.
ALLOWED = np.array([i for i, char in enumerate(CHARACTERS) if i == 0 or (len(char) == 1 and 32 <= ord(char) < 0x250)])


def ink_mask(gray: np.ndarray) -> np.ndarray:
    """Find the dark pixels of a photo that are not part of a ruled line (writing, printed text, stains).

    Args:
        gray: Grayscale photo.

    Returns:
        Binary mask, 255 = ink that is not a line.
    """
    # Same local threshold as line_masks() in table_crop.py, so ink and lines are measured alike.
    block = max(15, min(gray.shape) // 50) | 1
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 10)
    horizontal, vertical = line_masks(gray)
    lines = cv2.dilate(horizontal | vertical, np.ones((3, 3), np.uint8))
    return binary & ~lines


def shrink(corners: np.ndarray, margin: float) -> np.ndarray:
    """Move the 4 corners of a cell towards its centre.

    Args:
        corners: (4, 2) array: top-left, top-right, bottom-right, bottom-left.
        margin: Share of the cell's width and height removed on each side.

    Returns:
        The new corners, as a (4, 2) float32 array.
    """
    centre = corners.mean(axis=0)
    return (centre + (corners - centre) * (1 - 2 * margin)).astype(np.float32)


def ink_share(ink: np.ndarray, corners: np.ndarray) -> float:
    """Measure the share of ink inside a cell, away from its sides.

    Args:
        ink: Mask from ink_mask().
        corners: (4, 2) array of the cell's corners.

    Returns:
        The share of ink pixels, from 0 to 1.
    """
    inside = shrink(corners, INK_MARGIN).round().astype(np.int32)
    x0, y0 = np.maximum(inside.min(axis=0), 0)
    x1, y1 = inside.max(axis=0) + 1
    if x1 <= x0 or y1 <= y0:
        return 0.0
    region = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(region, inside - [x0, y0], 255)
    window = ink[y0:y1, x0:x1]
    region = region[: window.shape[0], : window.shape[1]]
    return float((window[region > 0] > 0).mean()) if (region > 0).any() else 0.0


def cell_crop(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Cut a cell out along its 4 corners and flatten it to a rectangle READ_HEIGHT pixels tall.

    Args:
        image: BGR photo.
        corners: (4, 2) array of the cell's corners.

    Returns:
        The BGR crop, only used as the recognizer's input.
    """
    tl, tr, br, bl = shrink(corners, READ_MARGIN)
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr), 1.0)
    out_width = max(round(float(READ_HEIGHT * width / height)), 16)
    target = np.array([[0, 0], [out_width, 0], [out_width, READ_HEIGHT], [0, READ_HEIGHT]], np.float32)
    matrix = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl]), target)
    return cv2.warpPerspective(image, matrix, (out_width, READ_HEIGHT), flags=cv2.INTER_CUBIC, borderValue=(255,) * 3)


def read_crop(crop: np.ndarray) -> tuple[str, float]:
    """Read the text of a crop with the PP-OCRv5 mobile recognizer.

    Args:
        crop: BGR image READ_HEIGHT pixels tall (the model was trained on BGR images, as OpenCV loads them).

    Returns:
        The text and its confidence: the mean probability of its characters (0 if nothing was read).
    """
    x = (crop.astype(np.float32) / 255 - 0.5) / 0.5
    probs = REC.run(None, {REC_INPUT: x.transpose(2, 0, 1)[None]})[0][0][:, ALLOWED]  # (time steps, characters)
    best, best_prob = probs.argmax(axis=1), probs.max(axis=1)
    # CTC decoding: repeated characters are one character, and the blank (index 0) separates or means nothing.
    keep = (best != 0) & np.concatenate([[True], best[1:] != best[:-1]])
    text = "".join(CHARACTERS[ALLOWED[i]] for i in best[keep]).strip()
    return text, round(float(best_prob[keep].mean()), 3) if keep.any() else 0.0


def has_letters(text: str | None) -> bool:
    """Tell whether a text contains a letter (so it is a name, not only a number).

    Args:
        text: Text read in a cell, or None.

    Returns:
        True if it contains at least one letter.
    """
    return bool(text) and any(char.isalpha() for char in text)


def name_cells(cells: list[dict], n_rows: int, n_cols: int) -> None:
    """Find the header rows and columns, and give every other cell its row and column name (in place).

    Args:
        cells: Cells with "value" (None if empty), from extract_table().
        n_rows: Number of grid rows.
        n_cols: Number of grid columns.
    """

    def is_header(group: list[dict]) -> bool:
        filled = [cell for cell in group if cell["value"]]
        return bool(filled) and np.mean([has_letters(cell["value"]) for cell in filled]) >= HEADER_SHARE

    header_rows = 0
    while header_rows < n_rows - 1 and is_header([cell for cell in cells if cell["row"] == header_rows]):
        header_rows += 1
    header_cols = 0
    while header_cols < n_cols - 1 and is_header(
        [cell for cell in cells if cell["col"] == header_cols and cell["row"] >= header_rows]
    ):
        header_cols += 1

    for cell in cells:
        cell["header"] = cell["row"] < header_rows or cell["col"] < header_cols
        cell["row_name"] = cell["col_name"] = None
        if cell["header"]:
            continue  # header cells are names themselves
        # The header cells above this cell (same column) and to its left (same row), in order.
        col_names = [c["value"] for c in cells if c["row"] < header_rows and c["col"] == cell["col"] and c["value"]]
        row_names = [c["value"] for c in cells if c["col"] < header_cols and c["row"] == cell["row"] and c["value"]]
        cell["col_name"] = " / ".join(dict.fromkeys(col_names)) or None
        cell["row_name"] = " / ".join(dict.fromkeys(row_names)) or None


def extract_table(image: np.ndarray) -> dict:
    """Read the table of a form photo: quality gate, grid, text in cells, values and names.

    Args:
        image: BGR photo, as it was taken.

    Returns:
        {"quality", "n_rows", "n_cols", "row_lines", "col_lines", "cells", "seconds"}, with every position in photo
        pixels; only "quality" and "seconds" if the photo fails the quality gate. Each cell has its row, column,
        corners, box, row and column names, whether it is a header, has_text, value, confidence and flags.
    """
    seconds = {}
    start = time.perf_counter()
    boxes = detect_text(image)
    seconds["detector"] = time.perf_counter() - start

    start = time.perf_counter()
    quality = check_quality(image, boxes)
    quality.pop("seconds")
    seconds["gate"] = time.perf_counter() - start
    if not quality["ok"]:
        seconds["total"] = sum(seconds.values())
        return {"quality": quality, "seconds": {key: round(value, 3) for key, value in seconds.items()}}

    start = time.perf_counter()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grid = find_grid(gray)
    seconds["grid"] = time.perf_counter() - start

    start = time.perf_counter()
    ink = ink_mask(gray)
    cells = []
    for cell in grid["cells"]:
        corners = np.array(cell["corners"], np.float32)
        share = ink_share(ink, corners)
        cells.append({**cell, "ink": round(share, 3), "has_text": share >= MIN_INK, "value": None, "confidence": None})
    seconds["ink"] = time.perf_counter() - start

    start = time.perf_counter()
    for cell in cells:
        if cell["has_text"]:
            cell["value"], cell["confidence"] = read_crop(cell_crop(image, np.array(cell["corners"], np.float32)))
    seconds["read"] = time.perf_counter() - start

    start = time.perf_counter()
    name_cells(cells, grid["n_rows"], grid["n_cols"])
    for cell in cells:
        flags = []
        if cell["has_text"] and not cell["value"]:
            flags.append("ink but nothing read")
        if cell["value"] and cell["confidence"] < LOW_CONFIDENCE:
            flags.append("low confidence")
        cell["flags"] = flags
    seconds["names"] = time.perf_counter() - start

    order = ["id", "row", "col", "corners", "box", "row_name", "col_name", "header"]
    order += ["has_text", "ink", "value", "confidence", "flags"]
    return {
        "quality": quality,
        "n_rows": grid["n_rows"],
        "n_cols": grid["n_cols"],
        "row_lines": grid["row_lines"],
        "col_lines": grid["col_lines"],
        "cells": [{key: cell[key] for key in order} for cell in cells],
        "seconds": {key: round(value, 3) for key, value in seconds.items()}
        | {"total": round(sum(seconds.values()), 3)},
        "boxes": boxes,  # only for the debug image; removed before saving
    }


def draw_result(image: np.ndarray, result: dict, scale: int = 2) -> np.ndarray:
    """Draw the cells, the text detector's boxes and the values read on an enlarged copy of the photo.

    Args:
        image: BGR photo.
        result: Result of extract_table() (with its "boxes").
        scale: Enlargement, so the values stay readable on small photos.

    Returns:
        The annotated image.
    """
    grid = {"table_corners": None, "cells": result.get("cells", [])}
    out = draw_grid(image, grid, scale)
    for box in result.get("boxes", []):
        corners = (np.array(box["corners"]) * scale).astype(np.int32)
        cv2.polylines(out, [corners], isClosed=True, color=(230, 120, 0), thickness=1)
    for cell in result.get("cells", []):
        if cell["value"]:
            x, y = (np.array(cell["corners"][3]) * scale).astype(int)  # bottom-left corner
            cv2.putText(out, cell["value"], (int(x) + 3, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 1)
    return out


def main() -> None:
    """Read the table of every photo given, save one JSON per photo and print a summary."""
    parser = argparse.ArgumentParser(description="Read the table of form photos into JSON.")
    parser.add_argument("paths", nargs="+", type=Path, help="Photos and/or folders of photos")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    expected = load_expected(EXPECTED_CSV)

    header = f"{'photo':<45}{'gate':>5}{'rows':>6}{'exp':>5}{'cols':>6}{'exp':>5}{'cells':>7}{'text':>6}"
    print(header + f"{'read':>6}{'conf':>7}{'names':>9}{'seconds':>9}")
    totals: list[dict] = []
    for path in photo_paths(args.paths):
        image = cv2.imread(str(path))
        if image is None:
            print(f"{path.name:<45}could not read")
            continue
        result = extract_table(image)
        cv2.imwrite(str(DEBUG_DIR / f"{path.stem}_extract.png"), draw_result(image, result))
        result.pop("boxes", None)
        (OUT_DIR / f"{path.stem}.json").write_text(json.dumps({"photo": str(path), **result}, indent=2))

        exp_rows, exp_cols = expected.get(path.name, (None, None))
        cells = result.get("cells", [])
        with_text = [cell for cell in cells if cell["has_text"]]
        read = [cell for cell in with_text if cell["value"]]
        named = [cell for cell in read if not cell["header"] and (cell["row_name"] or cell["col_name"])]
        values = [cell for cell in read if not cell["header"]]
        confidence = np.mean([cell["confidence"] for cell in read]) if read else 0.0
        found = {"rows": (result.get("n_rows"), exp_rows), "cols": (result.get("n_cols"), exp_cols)}
        totals.append({"result": result, **found})
        gate = "ok" if result["quality"]["ok"] else "NO"
        print(
            f"{path.name:<45}{gate:>5}{result.get('n_rows', '-'):>6}{exp_rows if exp_rows is not None else '-':>5}"
            f"{result.get('n_cols', '-'):>6}{exp_cols if exp_cols is not None else '-':>5}{len(cells):>7}"
            f"{len(with_text):>6}{len(read):>6}{confidence:>7.2f}{f'{len(named)}/{len(values)}':>9}"
            f"{result['seconds']['total']:>9.2f}"
        )

    if not totals:
        return
    print("\ntext = cells with ink, read = cells where something was read, conf = mean confidence of the values read,")
    print("names = value cells that got a row or column name / value cells read (header cells left out)")
    n_ok = sum(total["result"]["quality"]["ok"] for total in totals)
    print(f"Gate: {n_ok}/{len(totals)} photos pass")
    for key in ("rows", "cols"):
        checked = [found == wanted for found, wanted in (total[key] for total in totals) if wanted is not None]
        if checked:
            print(f"{key}: {sum(checked)}/{len(checked)} right")
    steps = {}
    for total in totals:
        for step, value in total["result"]["seconds"].items():
            steps.setdefault(step, []).append(value)
    print("Mean seconds per photo: " + ", ".join(f"{step} {np.mean(values):.3f}" for step, values in steps.items()))
    print(f"Saved JSON to {OUT_DIR}/ and debug images to {DEBUG_DIR}/")


if __name__ == "__main__":
    main()
