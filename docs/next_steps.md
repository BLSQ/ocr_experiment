# Next steps

Open problems of the current approach, in the order to work on them. How the pipeline works is in
[architecture.md](architecture.md).

Keep this file current: in the same change, remove a step when it is done (its results go in the pull request
description) and add new problems when they show up.

1. **Darkness check on completed lines** (`complete_lines()` in `grid_lines.py`). Completed lines also land in bands
   that are wide on purpose: a taller header row, a wide column of names, the gap left by a stray line below the
   table. On the 12 test photos completion fixes as much as it breaks. Idea: keep a completed line only if the photo
   is slightly darker along most of it than just beside it; a faint real line is, header text only where there are
   words.
2. **Fill rows that have no line pixels at all.** A band about k times the usual row height gets k − 1 lines, evenly
   spaced and following its two neighbours, with the same darkness check, marked `completed`. Rows only.
3. **Counts off by one.** Many photos have one row or column too many or too few (border, title box or double line?).
   Look at the debug images of the photos that are off by one to see which line is extra or missing.
4. **Faint columns in the far part of skewed photos.** Faint, broken lines are lost before the lines are fitted,
   because the pieces are shorter than the long thin kernel of `line_masks()`.
5. **Header names.** On 3 of the 12 test photos no header row is found, so cells get no names; check again after the
   grid fixes. A header over several columns is split, so its name can be partial.
6. **Gate thresholds.** Mark about 40 photos readable or not (`results/debug_check_quality/to_label.csv`), then run
   `quality_gate.py` with `--labels` (see the README).
7. **Measure accuracy.** Fill in true values for a few test photos (kept out of git) and add a small script that
   scores the share of cells read correctly. The recognizer's mean confidence is only 0.4–0.6 on most test photos;
   check whether low confidence goes with wrong values, and whether a threshold could flag them.
8. **Speed:** about 1.6 s per photo against a 1 s target. Reading takes about 1 s: read fewer cells (the ink check
   doesn't yet separate empty cells well) or batch them. The detector takes about 0.5 s: a smaller input, or leave it
   out of the gate if the cheap measures are enough.

## Later

- **Templates per form version** (`templates/`): match the grid found to a template, to name the cells and check
  the counts.
- **Checks with known data:** match names against known lists (e.g. villages), and rules between values (e.g.
  positive ≤ tested).
- **A tiny digit model** (ONNX, e.g. an MNIST CNN) for cells that only hold digits, compared with PP-OCRv5.
- **Higher-resolution photos**, if they exist.
