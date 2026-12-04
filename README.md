# OCR experiment: reading handwritten tables from photos

The goal is an **OCR system that reads photos of paper forms whose values are
written in a table, usually by hand**. Photos can be blurry or unevenly lit, and
there are several versions of the form.

The system has to run **offline on a phone or in a web browser, and fast**
(like a phone camera's text feature). So the pipeline only uses plain OpenCV
calls and small ONNX models, which exist in OpenCV.js / onnxruntime-web and their
mobile versions.

**Current approach** (`extract_table.py`, see "Reading a table into JSON"
below): don't try to improve the photo. Check that it's good enough to read, find
the table's grid of ruled lines on the photo as it is, read the cells that
contain ink, and write one JSON per photo with every cell's position (in photo
pixels), row and column names and value.

Earlier work tried to clean up the photo first (page crop, deskew, contrast,
sharpening; see "The preprocessing steps" and "Image quality only"). Those
scripts stay as a record.

## What's in the repo

```
ocr_experiment/
├── data/                      not in git (may contain patient data)
│   ├── images/                all real form photos, also as images.tar.gz
│   └── images_selection/      10 photos for testing the preprocessing, and expected.csv
├── preprocessing/             one script per preprocessing step (see below)
├── pipelines.py               combinations of steps to compare
├── evaluate_preprocessing.py  runs the combinations and scores them against expected.csv
├── evaluate_quality.py        runs the image-quality combinations and saves them side by side
├── extract_table.py           current approach: reads the table of each photo into JSON
├── report.py                  builds the HTML report (run automatically by evaluate_preprocessing.py)
├── evaluate.py                for step 2: scores an OCR approach (not in use yet)
├── make_demo_data.py          for step 2: draws fake forms to try a reader on
├── requirements.txt           libraries the scripts use
├── pyproject.toml             candidate libraries for later, and ruff settings
└── results/                   not in git
    ├── debug_<step>/          images and JSON saved by each step script
    ├── preprocessing/         one JSON file per run of a combination
    ├── quality/               one folder per run of evaluate_quality.py
    └── reports/               preprocessing.html
```

## Setup

Use Python 3.12 or newer, in a virtual environment of your choice, and install
the libraries from the project folder:

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

With conda instead: `conda create -n <name> python=3.13`, `conda activate <name>`,
then the same `pip install`.

`rapidocr` downloads its models the first time it runs, so that needs internet.
The photos in `data/` are not in git and have to be shared separately.

Run every command **from the project folder**, so the scripts find `data/` and
`results/`.

## Reading a table into JSON

```
photo ─► quality gate ─► grid lines ─► cells ─► ink check ─► read ─► names ─► JSON
```

Every step works on the photo as it was taken: nothing is straightened,
cropped or enhanced, and every position in the JSON is in the photo's pixels.

| Step | Where | What it does |
|---|---|---|
| Quality gate | `preprocessing/quality_gate.py` | Measures sharpness, noise, the number of ruled lines and what the PP-OCRv5 text detector finds. Pass, or fail with the reasons (e.g. "blurry"). |
| Grid lines, cells | `preprocessing/grid_lines.py` | Finds faint lines too, and grows each ruled line from its longest piece, so every line keeps its own slope and a tilted or skewed table (one corner closer to the camera) still works. The table is made of the lines drawn through at least 2 lines of the other direction, which leaves out header text that lines up like a dashed line. A faint line left out of the table is added back (drawn in blue in the debug image) if it lies between two table lines, follows them and sits in a band at least 1.5× wider than usual. Every line runs from border to border of the table, so each cell is a 4-corner shape where the lines cross; cells are never merged (a header over several columns is split into one cell per column). Rows with no lines between them (marked only by their text) are not found. |
| Ink check | `extract_table.py` | A cell holds text if enough of its inside (away from its lines) is dark. Empty cells are not read. |
| Read | `extract_table.py` | Each cell with ink is cut out along its corners, enlarged to 48 px tall and read by the PP-OCRv5 mobile recognizer (ONNX). |
| Names | `extract_table.py` | Top rows and left columns whose cells mostly contain letters are headers; they give every other cell its column and row name. |

```
python extract_table.py data/images_selection
python preprocessing/quality_gate.py data/images_selection
python preprocessing/grid_lines.py data/images_selection
```

`extract_table.py` prints one line per photo (gate, rows and columns found vs
`expected.csv`, cells with text, cells read, mean confidence, seconds) and
saves `results/extract_table/<photo>.json`:

```json
{
  "photo": "data/images_selection/xxx.png",
  "quality": {"ok": true, "reasons": [], "sharpness": 2100.0, "noise": 3.1, "lines": 30, "text_boxes": 84, "text_score": 0.69},
  "n_rows": 11, "n_cols": 13,
  "row_lines": [[[12, 40], [380, 30]]], "col_lines": [[[15, 42], [20, 300]]],
  "cells": [
    {"id": 20, "row": 3, "col": 5,
     "corners": [[110, 95], [140, 94], [141, 120], [111, 121]], "box": [110, 94, 141, 121],
     "row_name": "0-11 months", "col_name": "Tested", "header": false,
     "has_text": true, "ink": 0.12, "value": "12", "confidence": 0.91, "flags": []}
  ],
  "seconds": {"detector": 0.42, "gate": 0.01, "grid": 0.04, "ink": 0.01, "read": 0.4, "names": 0.0, "total": 0.88}
}
```

`corners` are top-left, top-right, bottom-right, bottom-left. `row_lines` and
`col_lines` are given by their two ends on the table's borders. A photo that fails
the gate only gets `quality` and `seconds`. Debug images (the photo with cells,
text boxes and values drawn) go to `results/debug_extract_table/`.

**Setting the gate's thresholds.** The thresholds in `quality_gate.py` are first
guesses. To set them from real photos:

1. `python preprocessing/quality_gate.py data/images --random 500 --quiet --sample 40`
   measures 500 photos picked at random (the same 500 every run; about 3
   minutes) and writes `results/debug_check_quality/to_label.csv`: 40 of them
   spread from the lowest to the highest text score.
2. Look at those photos and fill in `readable` with 1 or 0.
3. `python preprocessing/quality_gate.py data/images --random 500 --quiet --labels <that csv>`
   prints, for each measure, the threshold that best separates the two groups.

Debug output of each new function goes to `results/debug_<function name>/`
(e.g. `results/debug_check_quality/`, `results/debug_find_grid/`).

## The preprocessing steps

```
photo ─► page crop ─► deskew ─► colour channel ─► contrast ─► deblur ─► table crop ─► cells
```

Every step is optional except cells. A combination picks the steps it uses, in
this order.

| Step | Script | What it does |
|---|---|---|
| Page crop | `page_crop.py` | Cuts the sheet of paper out of the background, flattened to a rectangle. Two methods: `mask` finds the paper pixels (bright, colourless, smooth), for a page on wood or fabric; `edges` finds the page's straight borders, which also works for a page lying on another sheet or running off the photo. |
| Deskew | `deskew.py` | Measures the small tilt from the long straight lines and rotates it away, so table lines are horizontal and vertical. With `shear`, it then also straightens vertical lines that still lean (a photo taken at an angle). |
| Orientation | `orientation.py` | Deskews, then turns the page by 90° or 180° using the OCR text detector. Photos are expected upright, so it is not used in the current combinations. |
| Colour channel | `channel.py` | Keeps the colour channel (grey, red, green or blue) where the ink stands out most from the paper. Needs a colour image, so it goes before contrast and deblur. |
| Contrast | `contrast.py` | Evens out the lighting (removes shadows) and/or raises the contrast with CLAHE, so faint table lines are not lost. |
| Deblur | `deblur.py` | Sharpens a blurry photo (unsharp mask, CLAHE + unsharp mask, or deconvolution). |
| Denoise | `denoise.py` | Removes noise (median, bilateral or non-local means). Used in the image-quality combinations. |
| Table crop | `table_crop.py` | Finds the group of ruled lines with the most crossings (the table) and cuts it out, flattened to a rectangle. |
| Cells | `build_cell_grids.py` | Finds the row and column lines of the table and every cell, including merged cells. |

Two more scripts help with tuning: `page_params.py` compares page-crop settings
side by side, and `text_boxes.py` shows where the PP-OCRv5 detector finds text.
`preprocessing/example.py` is a teaching example for step 2 (it only reads the
fake demo forms).

The result of the cells step is a grid like this, with pixel boxes in the table
crop. A cell spanning several rows or columns is a merged cell:

```json
{
  "n_rows": 8, "n_cols": 5,
  "cells": [
    {"id": 0, "row": 0, "col": 0, "row_span": 2, "col_span": 1, "x0": 20, "y0": 30, "x1": 160, "y1": 115}
  ]
}
```

## Running the tests

### One step at a time

Each step script takes one or more images, prints a few numbers per image, and
saves images to look at in `results/debug_<step>/`. The steps chain through
those files:

```
python preprocessing/page_crop.py data/images_selection/*.png
python preprocessing/contrast.py data/images_selection/*.png
python preprocessing/denoise.py data/images_selection/*.png
python preprocessing/table_crop.py data/images_selection/*.png
python preprocessing/build_cell_grids.py results/debug_table/*_table.png
```

`deskew.py` and `deblur.py` take one image each.

### Comparing combinations of steps

1. **Define the combinations** in `pipelines.py`. Each is a list of steps run in
   order; a step is its name, or `(name, {settings})`. The settings of each step
   are listed at the top of the file.

   ```python
   PIPELINES = {
       "deskew_table": ["deskew", "table_crop"],
       "deskew_clahe_join": ["deskew", ("contrast", {"method": "clahe"}), ("table_crop", {"join": 9})],
   }
   ```

2. **Give the expected grid** of each test photo in
   `data/images_selection/expected.csv`. Leave a value empty to skip that check
   (`turn` is only checked when the combination uses orientation).

   ```
   photo,n_rows,n_cols,turn
   form_001.png,12,6,
   ```

3. **Run** all combinations, or only the ones named:

   ```
   python evaluate_preprocessing.py
   python evaluate_preprocessing.py table_only page_edges_table
   python evaluate_preprocessing.py --images     # also save each photo's final image and drawn grid
   ```

   Every run ends by rebuilding the HTML report (see below), so there is nothing
   else to run.

### Image quality only

`QUALITY_PIPELINES` in `pipelines.py` lists combinations of the simple steps
that only improve the image (page crop, deskew, colour channel, contrast,
sharpen), with no table crop or grid. Nothing is scored against expected values;
the results are meant to be compared by eye:

```
python evaluate_quality.py
python evaluate_quality.py deskew_page_flatten page_deskew_flatten
```

It prints one line per combination, plus the original photos for reference, with
the mean over the photos of (↑ higher is better, ↓ lower is better):

| Column | Meaning |
|---|---|
| `sharp↑` | variance of the Laplacian; noise raises it too, so read it with `noise` |
| `noise↓` | estimated noise, in grey levels |
| `lines↑` | how much darker the ruled lines are than the paper, in units of paper noise |
| `separ↑` | how well one threshold splits ink from paper (0 to 1) |
| `ink` | share of the image that is ink; clearly less than the others means thinner or lost strokes |
| `tilt↓` | the worse of the horizontal lines' tilt and the vertical lines' lean, in degrees |
| `cropped↑` | share of photos where the page crop cut out the page |
| `s/photo`, `failed` | mean seconds per photo, photos where a step crashed |

In `results/quality/<time>/` it saves one `<photo>_strip.png` per photo
(the original and every combination side by side), each result at full size,
`summary.json` with what each step did, and `report.html`, the table above
in a page (hover a column for its meaning, a combination for its steps). To
rebuild the report of an earlier run: `python evaluate_quality.py --report results/quality/<time>`.

## Reading the results

**In the terminal**, `evaluate_preprocessing.py` prints one line per combination,
best first:

| Column | Meaning |
|---|---|
| `grid` | share of photos where both the number of rows and of columns are right |
| `rows`, `cols` | share of photos where that count is right |
| `turn` | share of photos turned the right way (only with orientation) |
| `off r/c` | how many rows / columns the grid is off by on average (lower is better) |
| `failed` | photos where a step crashed (they count as wrong) |
| `s/photo` | mean seconds per photo |

**In `results/preprocessing/<combination>_<time>.json`**, the same summary, plus
for every photo what each step did (e.g. the tilt found, the share of the image
the table covers), how long it took, the grid found and which checks passed.
With `--images`, the folder of the same name has each photo's final image and
its grid drawn on it (green = single cell, orange = merged cell), to check by
eye.

**In the HTML report**, all runs side by side. `evaluate_preprocessing.py`
rebuilds it after every run (`python report.py` rebuilds it by hand, e.g. after
deleting old runs). Open `results/reports/preprocessing.html` in a browser (the
charts load Plotly from the internet). It shows a sortable table of the runs, the accuracy
per combination, accuracy against time, and the time spent in each step. By
default it shows the latest run of each combination; a switch shows every run,
and a menu picks which measure (grid, rows, columns) the charts use.

## Good to know

- **Patient data:** photos, expected values and results may contain patient
  information. They are excluded from git, and they shouldn't be sent to online
  services.
- **Adding a step:** write the step script in `preprocessing/`, then a small
  `step_<name>(image, **settings) -> (image, info)` function in
  `evaluate_preprocessing.py`, and add it to `STEPS`.
- **Libraries:** `requirements.txt` lists what the scripts use. Candidates for
  step 2 are grouped in `pyproject.toml` (install one group with
  `pip install --group <name>`, pip 25.1 or newer). When a script starts using a
  new library, also add it to `requirements.txt`.
- **Code checks:** `ruff check .` finds problems, and `ruff format .` fixes the
  layout.
