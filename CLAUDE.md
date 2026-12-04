# CLAUDE.md

Guard rails for working in this repository. More detail is in two files:

- [docs/architecture.md](docs/architecture.md): how the pipeline works step by step, and the design decisions
  behind it. Read it before changing a step.
- [docs/next_steps.md](docs/next_steps.md): open problems and next steps, in order. It is loaded with this file:

@docs/next_steps.md

The docstring at the top of each script explains its step in detail; the results of each change are in its pull
request description.

## Goal

An exploratory experiment to find a **lightweight way to read photos of paper forms filled in by hand**: ruled
tables, mostly handwritten digits, at least 3 form versions, text outside the table to ignore. Photos can be
blurry, skewed or unevenly lit, and are at most **512 px** on the longest side. Target: about **85–90% of cells
read correctly**. Where the extracted data goes is not decided, so don't assume a destination system.

## Constraints

- **On the device, offline and fast:** the result must run like a phone camera's text feature, in a web client or
  a phone app, at about **1 s per photo** on a laptop CPU (a stand-in for a mid-range phone). Python is only the
  prototype, so everything in the pipeline needs a direct equivalent there:
  - Image steps: plain OpenCV calls and numpy only (they exist in OpenCV.js and OpenCV for Android/iOS). No
    scikit-image or SciPy in the pipeline.
  - Models: small ONNX models only (PP-OCRv5 mobile detector and recognizer, a tiny digit CNN), runnable in
    onnxruntime-web and onnxruntime-mobile. Large models (TrOCR, Florence-2) only if quantized to a comparable size.
  - No server or cloud calls at run time. Every script records seconds per step.
- **Pretrained models only, no training.** Reconsider only if no pretrained model is accurate enough.
- **Read cells, not whole pages:** find the table's grid, then read each small cell crop.
- **No image enhancement** (user decision): work on the photo as taken; every position is in original photo pixels.

## Privacy

- Forms may contain patient-level health data.
- Don't open real photos or their debug images with the Read tool (that sends them to Anthropic) unless the user
  approves. Run real photos locally and print numbers only. To look at a result, draw a synthetic look-alike in the
  scratchpad and open that.
- Never commit photos (except the shared test selection), values read from photos or results, and never send them
  to external services or APIs without explicit approval.

## Keep it simple

The user wants a **simple setup, not a framework**. An earlier version with packages, registries, shared data
types and tests was removed as too complicated. Don't reintroduce that kind of structure:

- One script per step, results as JSON files. Scripts reuse each other's functions with plain sibling imports
  (`from table_crop import line_masks`), which works because the script's folder is on `sys.path`.
- Add a shared helper file only once two scripts need the same code.
- Clear, short, well-commented code over abstractions.

## Current approach

`extract_table.py`: quality gate (`preprocessing/quality_gate.py`, pass or fail with reasons) → grid of fitted lines
and 4-corner cells (`preprocessing/grid_lines.py`) → ink check per cell → PP-OCRv5 mobile recognizer on cells with
ink → header rows and columns give row and column names → one JSON per photo.

- **User decisions:** every detected or completed line runs from border to border of the table, so cells are never
  merged. Forms whose rows have no ruled lines are not critical: they should just look clearly wrong in the debug
  image. The other decisions and what was tried and dropped are in `docs/architecture.md`; don't retry those without
  a new reason.
- The other scripts in `preprocessing/` (`build_cell_grids`, `channel`, `contrast`, `deblur`, `deskew`,
  `orientation`) are earlier image clean-up experiments, kept as a record. Don't build on them. The current approach
  only uses `table_crop.line_masks()`, `text_boxes.detect_text()` and `denoise.noise()` from the older files.

## Keeping the docs current

In the same change as the code, not later:

- **`docs/next_steps.md`:** remove a step when it is done, and add a new problem when one shows up. Keep the order
  of what to do next.
- **`docs/architecture.md`:** update it when a step works differently, a design decision changes or an idea is tried
  and dropped.
- **This file and the README:** only when a rule, a command or the setup changes.
- Numbers of a change (rows and columns right, seconds) go in its pull request description, not in these files:
  they would go stale.

## Testing

- **Test set:** `data/images_selection/` (12 real photos) and its `expected.csv` (`photo,n_rows,n_cols,turn`,
  filled by hand; an empty value is not checked). All photos: `data/images/` (4175, also `data/images.tar.gz`).
- **Commands**, from the project root:

  ```
  python preprocessing/grid_lines.py data/images_selection   # rows and columns vs expected.csv
  python extract_table.py data/images_selection               # the whole pipeline, one JSON per photo
  python preprocessing/quality_gate.py data/images --random 500 --quiet   # gate measures (--sample, --labels)
  ```

- **Judge a change by numbers:** rows and columns right, mean error and seconds on the 12 photos, before and
  after, plus synthetic look-alikes in the scratchpad (faint lines, perspective, missing rows, rows without lines).
- **Debug output** of each new function goes to `results/debug_<function name>/` (e.g. `find_grid()` →
  `results/debug_find_grid/`). Older scripts keep their `debug_<step>/` folders.

## Environment

- **Python:** conda environment `env_test` (Python 3.13). Always run code and ruff with
  `/home/esteban/miniconda3/envs/env_test/bin/python`, never another environment; ask before installing anything
  in it. VS Code terminals and the debugger use it too. The user's shell is fish.
- **Installed:** OpenCV (headless build: no `cv2.imshow`, so compare settings with saved images), numpy, Pillow,
  scikit-image, ruff, `onnxruntime` 1.31, `rapidocr` 3.10, polars and pytest.
- **`rapidocr` 3.10 quirks:**
  - The default models are PP-OCRv6 `small`. PP-OCRv5 only comes in `mobile` and `server`, so set
    `Det.model_type`/`Rec.model_type` together with `*.ocr_version`, or it fails with "Invalid OCR configuration".
  - The engine keeps `use_det`/`use_cls`/`use_rec` from its previous call: always pass all three.
  - The recognizer pads every crop to 320 px wide (about 38 ms per crop). `extract_table.py` runs its ONNX file
    directly with onnxruntime at the crop's own width (7–14 ms per cell); the character list is in the model's
    metadata (`character`).
  - The detector enlarges the short side to at least 736 px (`limit_type: min`), about 0.4–0.7 s per photo.
- Run scripts from the project root, so the relative `data/` and `results/` paths resolve.
- **Checks:** `ruff check .` and `ruff format .`

## Commits and pull requests

The rules are in the README's "Commits and pull requests" section. When asked:

- **Commit message:** `type(scope): description` (Conventional Commits), the subject line alone or with one or two
  short body lines. No `Co-Authored-By` or other Claude attribution line. Commit only when asked.
- **PR description:** follow `.github/pull_request_template.md`, written for reviewers. Give the title and the
  description as raw markdown in code blocks (four-backtick fence around the description, so inner code blocks
  survive) so it can be copied, and also save it to a file in the scratchpad. Use the latest numbers from the
  scripts' output, not from memory. Look at `git log main..HEAD`, so every commit on the branch is covered.
- Check what is staged before suggesting a commit. New photos in `data/images_selection/` are real photos: mention
  them, so the user decides.

## Code Style

- Line length: 120 characters (ruff enforced)
- Python 3.12+
- Ruff rules enabled: `E`, `W`, `F`, `I` (isort), `UP`, `B`, `SIM`, `NPY`, `PTH`, `D` (pydocstyle, Google
  convention), `PL` (pylint), `RUF` (see `pyproject.toml`). Import order, complexity limits (`PLR09xx`),
  magic-value comparisons and several docstring/style rules are deliberately ignored.
- No Jupyter notebooks: experiments are plain Python scripts.
- **Docstrings:** Google-style. Every function and method docstring follows the same structure: a brief one-line
  description, an `Args:` section briefly describing each parameter, and a `Returns:` section if the function
  returns a value.
