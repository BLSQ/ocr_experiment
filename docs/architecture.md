# Architecture

How the current approach reads a form photo, and why it is built this way. The details of each function are in the
docstrings of the scripts; open problems are in [next_steps.md](next_steps.md).

## Constraints that shape it

- **On the device, offline, about 1 s per photo** (web client or phone app). Python is only the prototype, so every
  step has a direct equivalent there:

  | Prototype (Python) | Web | Phone |
  |---|---|---|
  | `cv2` (OpenCV), `numpy` | OpenCV.js, typed arrays | OpenCV for Android / iOS |
  | `onnxruntime` with the PP-OCRv5 mobile models | onnxruntime-web | onnxruntime-mobile |

  `rapidocr` is only used to load the PP-OCRv5 detector in `preprocessing/text_boxes.py`; in an app the detector's
  ONNX file would be run directly, as `extract_table.py` already does for the recognizer.
- **The photo as taken:** nothing is straightened, cropped or enhanced, and every position is in the photo's pixels.
- **Pretrained models only**, no training.

## Pipeline

```
photo ─► quality gate ─► grid lines ─► cells ─► ink check ─► read ─► names ─► JSON
```

| Step | Function (file) | Seconds per photo |
|---|---|---|
| Text detector | `detect_text()` (`preprocessing/text_boxes.py`) | ~0.5 |
| Quality gate | `check_quality()` (`preprocessing/quality_gate.py`) | < 0.01 |
| Grid lines and cells | `find_grid()` (`preprocessing/grid_lines.py`) | ~0.08 |
| Ink check | `extract_table.py` | ~0.01 |
| Read | `extract_table.py` | ~1.0 |
| Names | `name_cells()` (`extract_table.py`) | < 0.01 |

`extract_table.py` runs them all and writes `results/extract_table/<photo>.json` (format in the README).

### 1. Quality gate

Measures sharpness (variance of the Laplacian), noise (`denoise.noise()`), the number of long ruled lines
(`table_crop.line_masks()`), and the number of boxes the PP-OCRv5 mobile text detector finds and their mean score.
Each measure has a threshold in `THRESHOLDS`; a photo that misses one fails with its reason (`blurry`, `noisy`,
`no table lines`, `no text found`, `text unclear`). The detector is the slow part, because it enlarges the short
side to at least 736 px. The cheap measures could run on the live camera preview, to ask for a new photo.

### 2. Grid lines and cells

1. **Line pixels:** `line_masks()` keeps the long horizontal and vertical strokes (adaptive threshold, then an
   opening with long thin kernels). `LINE_OFFSET` is low (3 grey levels) so faint lines are kept.
2. **Lines:** each line grows from its longest piece. The pieces lying on its fitted line (`cv2.fitLine`) are added,
   the line is fitted again, and so on. Every line keeps its own slope, so a skewed photo (one corner closer to the
   camera) works. Lines closer than `MIN_LINE_GAP` are one line (thick or double lines).
3. **Table:** the lines drawn through at least `MIN_CROSSINGS` (2) lines of the other direction, pruned until
   nothing changes, then only lines running along at least `MIN_LINE_COVERAGE` (30%) of the table. This leaves out
   header text that lines up like a dashed line and lines elsewhere on the page.
4. **Completion** (`complete_lines()`): a left-out line is added back if it lies between two table lines, follows
   them, runs along at least 10% of the table, crosses at least 1 line and sits in a band at least 1.5× wider than
   usual. It is marked `completed` and drawn in blue in the debug image.
5. **Cells:** every line runs from border to border of the table, so the corners of each cell are where consecutive
   lines cross, and each cell is a 4-corner shape. Cells are never merged.

### 3. Ink check

A cell holds text if enough of its inside, away from its ruled lines, is ink (`MIN_INK`). Empty cells are not read.

### 4. Read

Each cell with ink is cut out along its 4 corners (which also undoes the perspective), enlarged to `READ_HEIGHT`
(48 px) tall and read by the PP-OCRv5 mobile recognizer. Its ONNX file is run directly with onnxruntime at the crop's
own width: 7–14 ms per cell, against about 38 ms through `rapidocr`, which pads every crop to 320 px. The output is
decoded greedily (CTC) and only Latin letters, digits and punctuation are allowed. Values below `LOW_CONFIDENCE`
are flagged.

### 5. Names

The top rows whose read cells mostly (`HEADER_SHARE`) contain letters are header rows; the left columns of the same
kind are header columns. A cell's column name is the text of the header cells in its column, its row name the text
of the header cells in its row.

## Design decisions

- **No image enhancement.** Improving the photo first (page crop, deskew, flatten, contrast, sharpen: 11
  combinations) had no clear target, and the quality measures disagreed. The gate decides instead whether a photo
  can be read.
- **Fitted lines, not pixel rows and columns.** On a tilted photo a line spreads over several pixel rows, so every
  line is fitted as a straight line of its own.
- **Lines run from border to border, cells are never merged** (user decision). A detected line is a line across the
  whole table. A header over several columns is split into one cell per column.
- **The text detector is only used in the gate.** On real photos it often returns one box per table row, not per
  cell, so its boxes can't be given to cells.
- **Rows without ruled lines are not handled** (user decision: not critical). They should look clearly wrong in the
  debug image.

**Tried and dropped:** line masks that average darkness along the line, and ridge masks (both turned rows of text
into lines); removing line pieces that overlap text boxes (it removed real lines); rows found from text positions;
one global slope corrected for perspective (replaced by growing each line from its longest piece).

## Files

- `extract_table.py`: the whole pipeline.
- `preprocessing/grid_lines.py`, `preprocessing/quality_gate.py`: grid and gate, each runnable on its own.
- Helpers from older scripts: `table_crop.line_masks()`, `text_boxes.detect_text()`, `denoise.noise()`. The other
  scripts in `preprocessing/` are earlier experiments, kept as a record.
- `templates/`: a per-form-version template (line positions and field names); no script uses it yet.
