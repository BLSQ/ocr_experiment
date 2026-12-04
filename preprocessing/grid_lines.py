"""Find the grid of a ruled table directly on the original photo: fitted lines and 4-corner cells.

Unlike build_cell_grids.py, the photo is not straightened or cropped first. A tilted or skewed table (photographed at
an angle, one corner closer to the camera) is handled by fitting each ruled line as its own straight line, so every
cell is a 4-corner shape in the photo's own pixels. Run from the project root, on photos or folders of photos:
    python preprocessing/grid_lines.py data/images_selection

Steps:
1. Line pieces: keep the long horizontal and vertical strokes (line_masks() from table_crop.py, with a low LINE_OFFSET
   so faint lines are kept). A tilted, faint or broken line gives several pieces.
2. Lines: each line grows from its longest piece: the pieces lying on its fitted line are added, the line is fitted
   again, and so on. Every line keeps its own slope, so lines that are not parallel (perspective) are still joined.
3. Table: the lines that are drawn through at least MIN_CROSSINGS lines of the other direction. Header text and
   handwriting can line up like a dashed line, but they stop before the column lines, so they are left out, and so
   are lines elsewhere on the page. A line must also run along at least MIN_LINE_COVERAGE of the table.
4. Completion: a line that was left out in step 3 but lies between two table lines, follows them (its pixels lie
   on a line in between theirs) and has some evidence (MIN_COMPLETE_COVERAGE, MIN_COMPLETE_CROSSINGS) is added back
   and drawn from border to border, e.g. a faint or broken line in the far part of a skewed photo. It is marked as
   completed in the JSON and drawn in blue.
5. Cells: every line found runs from border to border of the table, so the corners of each cell are where
   consecutive row and column lines cross, and every cell is one row tall and one column wide. Cells are never
   merged: a header over several columns is split into one cell per column.

If the photo is listed in data/images_selection/expected.csv, the number of rows and columns is compared with it.
For each photo it saves to results/debug_find_grid/: a JSON file with the lines and cells, and the photo with the
cells outlined and numbered (completed lines in blue). Only OpenCV and numpy are used.

Not handled: forms whose rows have no lines between them (rows marked only by their text). Their grid has a few very
tall rows, which is easy to spot in the debug image.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from table_crop import line_masks

OUT_DIR = Path("results/debug_find_grid")
EXPECTED_CSV = Path("data/images_selection/expected.csv")
PHOTO_SUFFIXES = {".png", ".jpg", ".jpeg"}
LINE_OFFSET = 3  # grey levels darker than its surroundings a pixel must be to be a line pixel (faint lines too)
LINE_TOLERANCE = 0.01  # share of the shorter side: pieces this close to a line are part of it (at least 3 px)
MIN_LINE_GAP = 0.015  # share of the shorter side: lines closer than this are one line (thick or double lines)
CROSSING_MARGIN = 0.02  # share of the shorter side a line may stop short of a crossing and still cross (at least 6 px)
MIN_CROSSINGS = 2  # a line belongs to the table if it is drawn through at least this many lines of the other direction
MIN_LINE_COVERAGE = 0.3  # share of the table's width (or height) a line must run along to be a row (column) line
MIN_COMPLETE_COVERAGE = 0.1  # share of the table a left-out line must run along to be completed
MIN_COMPLETE_CROSSINGS = 1  # lines of the other direction a left-out line must be drawn through to be completed
MIN_COMPLETE_BAND = 1.5  # a line is completed only in a band this many times wider than the median one (0 = any band)


def line_pieces(mask: np.ndarray, vertical: bool) -> list[np.ndarray]:
    """Split a line mask into its connected pieces, each as its pixel coordinates.

    Args:
        mask: Binary mask of horizontal or vertical lines (255 = line).
        vertical: True for vertical lines. Their coordinates are swapped to (y, x), so that every line is handled
            as "position along the line, position across it", like a horizontal one.

    Returns:
        One (n, 2) float32 array per piece: (along, across) coordinates of its pixels.
    """
    n_labels, labels = cv2.connectedComponents(mask)
    ys, xs = np.nonzero(mask)
    along, across = (ys, xs) if vertical else (xs, ys)
    points = np.column_stack([along, across]).astype(np.float32)
    piece_of = labels[ys, xs]
    order = np.argsort(piece_of, kind="stable")
    counts = np.bincount(piece_of, minlength=n_labels)[1:]  # label 0 is the background
    return np.split(points[order], np.cumsum(counts)[:-1]) if counts.size else []


def fit_line(points: np.ndarray) -> tuple[float, float]:
    """Fit a straight line across = slope * along + offset through some line pixels.

    Args:
        points: (n, 2) array of (along, across) coordinates.

    Returns:
        The slope and the offset (the line's position across, where along = 0).
    """
    vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    slope = float(vy / vx) if abs(vx) > 1e-6 else 0.0
    return slope, float(y0 - slope * x0)


def grow_lines(pieces: list[np.ndarray], centre: float, tolerance: float, min_gap: float) -> list[np.ndarray]:
    """Join the pieces that lie on the same straight line, growing each line from its longest piece.

    The longest piece not used yet starts a line. Every piece whose pixels lie on average within the tolerance of
    that line's fitted position (where the piece is, so nothing is extrapolated) is added, the line is fitted again
    through all its pixels, and this repeats until no piece is added. Lines that are still closer than min_gap in
    the middle of the photo are then joined (e.g. the two edges of a thick line).

    Args:
        pieces: Pixel coordinates of each piece, from line_pieces().
        centre: Position along the lines where lines are compared (the middle of the photo).
        tolerance: Largest mean distance, in pixels, between a piece and the line it is part of.
        min_gap: Smallest distance, in pixels, between two separate lines at the centre.

    Returns:
        The pixels of each line, sorted from top to bottom (or left to right).
    """
    if not pieces:
        return []
    lengths = np.array([np.ptp(piece[:, 0]) + 1 for piece in pieces])
    free = np.ones(len(pieces), bool)
    lines = []
    for seed in np.argsort(-lengths):
        if not free[seed]:
            continue
        free[seed] = False
        members = [seed]
        while True:
            slope, offset = fit_line(np.vstack([pieces[i] for i in members]))
            added = [
                i
                for i in np.flatnonzero(free)
                if np.abs(pieces[i][:, 1] - (slope * pieces[i][:, 0] + offset)).mean() <= tolerance
            ]
            if not added:
                break
            free[added] = False
            members += added
        points = np.vstack([pieces[i] for i in members])
        slope, offset = fit_line(points)
        lines.append((slope * centre + offset, points))

    lines.sort(key=lambda line: line[0])
    joined: list[tuple[float, np.ndarray]] = []
    for position, points in lines:
        if joined and position - joined[-1][0] < min_gap:
            both = np.vstack([joined[-1][1], points])
            slope, offset = fit_line(both)
            joined[-1] = (slope * centre + offset, both)
        else:
            joined.append((position, points))
    return [points for _, points in joined]


def crossing(row: tuple[float, float], col: tuple[float, float]) -> tuple[float, float]:
    """Find where a row line and a column line cross.

    Args:
        row: (slope, offset) of a row line: y = slope * x + offset.
        col: (slope, offset) of a column line: x = slope * y + offset.

    Returns:
        The (x, y) of the crossing.
    """
    (a, b), (c, d) = row, col
    x = (c * b + d) / (1 - a * c)
    return x, a * x + b


def drawn_crossings(
    rows: list[np.ndarray], cols: list[np.ndarray], horizontal: np.ndarray, vertical: np.ndarray, margin: float
) -> np.ndarray:
    """Tell which row lines and column lines are drawn through each other.

    Two lines are drawn through each other if they meet within both their extents (up to the margin) and both
    masks have line pixels where they meet.

    Args:
        rows: Pixels of each row line, from grow_lines().
        cols: Pixels of each column line.
        horizontal: Horizontal line mask, thickened a little.
        vertical: Vertical line mask, thickened a little.
        margin: Pixels a line may stop short of a crossing and still cross.

    Returns:
        A (rows, cols) boolean array: True where row line i and column line j are drawn through each other.
    """
    height, width = horizontal.shape
    row_fits, col_fits = [fit_line(points) for points in rows], [fit_line(points) for points in cols]
    drawn = np.zeros((len(rows), len(cols)), bool)
    for i, (row, row_fit) in enumerate(zip(rows, row_fits, strict=True)):
        for j, (col, col_fit) in enumerate(zip(cols, col_fits, strict=True)):
            x, y = crossing(row_fit, col_fit)
            within_row = row[:, 0].min() - margin <= x <= row[:, 0].max() + margin
            within_col = col[:, 0].min() - margin <= y <= col[:, 0].max() + margin
            if within_row and within_col and 0 <= x < width and 0 <= y < height:
                drawn[i, j] = horizontal[int(y), int(x)] > 0 and vertical[int(y), int(x)] > 0
    return drawn


def select_table(
    rows: list[np.ndarray], cols: list[np.ndarray], horizontal: np.ndarray, vertical: np.ndarray, margin: float
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Keep the lines of the table: those drawn through at least MIN_CROSSINGS lines of the other direction.

    Lines are left out one round at a time, since leaving out a line can leave another with too few crossings.

    Args:
        rows: Pixels of each row line, from grow_lines().
        cols: Pixels of each column line.
        horizontal: Horizontal line mask, thickened a little.
        vertical: Vertical line mask, thickened a little.
        margin: Pixels a line may stop short of a crossing and still cross.

    Returns:
        The row lines and column lines of the table.
    """
    drawn = drawn_crossings(rows, cols, horizontal, vertical, margin)
    keep_rows, keep_cols = np.ones(len(rows), bool), np.ones(len(cols), bool)
    while True:
        new_rows = keep_rows & (drawn[:, keep_cols].sum(axis=1) >= MIN_CROSSINGS)
        new_cols = keep_cols & (drawn[keep_rows, :].sum(axis=0) >= MIN_CROSSINGS)
        if (new_rows == keep_rows).all() and (new_cols == keep_cols).all():
            break
        keep_rows, keep_cols = new_rows, new_cols
    rows = [points for points, keep in zip(rows, keep_rows, strict=True) if keep]
    cols = [points for points, keep in zip(cols, keep_cols, strict=True) if keep]
    if not rows or not cols:
        return [], []

    # A line must run along enough of the table: count the distinct pixel positions it covers along its length.
    x_low, x_high = min(col[:, 1].min() for col in cols), max(col[:, 1].max() for col in cols)
    y_low, y_high = min(row[:, 1].min() for row in rows), max(row[:, 1].max() for row in rows)
    rows = [row for row in rows if np.unique(row[:, 0].astype(int)).size >= MIN_LINE_COVERAGE * (x_high - x_low)]
    cols = [col for col in cols if np.unique(col[:, 0].astype(int)).size >= MIN_LINE_COVERAGE * (y_high - y_low)]
    return rows, cols


def complete_lines(
    lines: list[dict],
    candidates: list[np.ndarray],
    crossings: np.ndarray,
    extent: tuple[float, float],
    *,
    gap: float,
    tolerance: float,
) -> list[dict]:
    """Add back the left-out lines that lie between two table lines and follow them.

    A candidate lies in the band between two neighbouring table lines. Each of its pixels gets its share t of the
    way across that band (0 = upper line, 1 = lower line), and the candidate's line is the one in between at the
    median share, so it follows both neighbours (a line in a skewed photo is not parallel to them). The candidate
    is added if its pixels lie on that line (within the tolerance), it is not too close to a neighbour, it runs along
    at least MIN_COMPLETE_COVERAGE of the table, it is drawn through at least MIN_COMPLETE_CROSSINGS lines of the
    other direction and its band is at least MIN_COMPLETE_BAND times wider than the median band (a missing line
    leaves a wide band). Candidates with the most coverage are tried first, and every added line is a neighbour for
    the next ones, so two candidates cannot complete the same line.

    Args:
        lines: Table lines of one direction, from as_line(), sorted.
        candidates: Pixels of the lines of that direction that were left out of the table, from grow_lines().
        crossings: For each candidate, the number of table lines of the other direction it is drawn through.
        extent: (low, high) of the table along the lines (x for row lines, y for column lines).
        gap: Smallest distance, in pixels, between two separate lines.
        tolerance: Largest mean distance, in pixels, between a candidate's pixels and its line.

    Returns:
        The table lines with the completed ones (marked "completed": True), sorted.
    """
    lines = list(lines)
    low, high = extent
    # Usual distance between neighbouring table lines, in the middle of the table: a missing line leaves a band
    # about twice as wide, so a candidate in a band of usual width is text or a stray stroke, not a missing line.
    positions = [line["slope"] * (low + high) / 2 + line["offset"] for line in lines]
    usual_band = float(np.median(np.diff(positions))) if len(lines) > 1 else 0.0
    covered = [np.unique(points[:, 0].astype(int)) for points in candidates]  # distinct positions along each line
    coverage = [((along >= low) & (along <= high)).sum() / max(high - low, 1) for along in covered]
    for index in np.argsort(coverage)[::-1]:
        points = candidates[index]
        if coverage[index] < MIN_COMPLETE_COVERAGE or crossings[index] < MIN_COMPLETE_CROSSINGS:
            continue
        along, across = points[:, 0], points[:, 1]
        middle = float(np.median(along))
        positions = [line["slope"] * middle + line["offset"] for line in lines]
        above = [i for i, position in enumerate(positions) if position < np.median(across)]
        if not above or above[-1] + 1 >= len(lines):
            continue  # not between two table lines
        top, bottom = lines[above[-1]], lines[above[-1] + 1]
        top_at = top["slope"] * along + top["offset"]
        bottom_at = bottom["slope"] * along + bottom["offset"]
        share = float(np.median((across - top_at) / (bottom_at - top_at)))
        fitted = (1 - share) * top_at + share * bottom_at
        band = (bottom["slope"] - top["slope"]) * middle + bottom["offset"] - top["offset"]
        if np.abs(across - fitted).mean() > tolerance or min(share, 1 - share) * band < gap:
            continue
        if band < MIN_COMPLETE_BAND * usual_band:
            continue
        line = {key: (1 - share) * top[key] + share * bottom[key] for key in ("slope", "offset")}
        lines.insert(above[-1] + 1, {**line, "completed": True})
    return lines


def as_line(points: np.ndarray) -> dict:
    """Describe a fitted line by its slope and offset.

    Args:
        points: (along, across) pixels of the line.

    Returns:
        {"slope", "offset", "completed": False}: across = slope * along + offset.
    """
    slope, offset = fit_line(points)
    return {"slope": slope, "offset": offset, "completed": False}


def find_grid(gray: np.ndarray, complete: bool = True) -> dict:
    """Find the grid of the ruled table in a photo: its row and column lines and its cells, in photo pixels.

    Args:
        gray: Grayscale photo, as it was taken (not straightened or cropped).
        complete: Add back left-out lines that follow the table's lines (see complete_lines()).

    Returns:
        {"n_rows", "n_cols", "table_corners", "row_lines", "col_lines", "completed_rows", "completed_cols", "cells"}.
        A line is given by its two end points [[x, y], [x, y]] on the table's borders; completed_rows (completed_cols)
        lists the row (column) lines that were completed, numbered from 0. Each cell has its id, row, column, 4 corners
        (top-left, top-right, bottom-right, bottom-left) and bounding box [x0, y0, x1, y1]. An empty grid if no table
        is found.
    """
    horizontal, vertical = line_masks(gray, offset=LINE_OFFSET)
    height, width = gray.shape
    shorter = min(height, width)
    tolerance, min_gap = max(3.0, LINE_TOLERANCE * shorter), max(4.0, MIN_LINE_GAP * shorter)
    all_rows = grow_lines(line_pieces(horizontal, vertical=False), width / 2, tolerance, min_gap)
    all_cols = grow_lines(line_pieces(vertical, vertical=True), height / 2, tolerance, min_gap)

    thick = np.ones((5, 5), np.uint8)
    horizontal, vertical = cv2.dilate(horizontal, thick), cv2.dilate(vertical, thick)
    margin = max(6.0, CROSSING_MARGIN * shorter)
    rows, cols = select_table(all_rows, all_cols, horizontal, vertical, margin)
    row_lines, col_lines = [as_line(points) for points in rows], [as_line(points) for points in cols]

    if complete and rows and cols:
        # The lines left out of the table, and how many table lines of the other direction each is drawn through.
        left_rows = [points for points in all_rows if not any(points is kept for kept in rows)]
        left_cols = [points for points in all_cols if not any(points is kept for kept in cols)]
        row_crossings = drawn_crossings(left_rows, cols, horizontal, vertical, margin).sum(axis=1)
        col_crossings = drawn_crossings(rows, left_cols, horizontal, vertical, margin).sum(axis=0)
        x_extent = (min(col[:, 1].min() for col in cols), max(col[:, 1].max() for col in cols))
        y_extent = (min(row[:, 1].min() for row in rows), max(row[:, 1].max() for row in rows))
        row_lines = complete_lines(row_lines, left_rows, row_crossings, x_extent, gap=min_gap, tolerance=tolerance)
        col_lines = complete_lines(col_lines, left_cols, col_crossings, y_extent, gap=min_gap, tolerance=tolerance)

    n_rows, n_cols = max(len(row_lines) - 1, 0), max(len(col_lines) - 1, 0)
    if not n_rows or not n_cols:
        empty = {"n_rows": 0, "n_cols": 0, "table_corners": None, "row_lines": [], "col_lines": []}
        return {**empty, "completed_rows": [], "completed_cols": [], "cells": []}

    # corner[r][c] = (x, y) where row line r crosses column line c. Every line runs from border to border of the
    # table (from the first to the last line of the other direction), even where it is faint or not drawn.
    row_fits = [(line["slope"], line["offset"]) for line in row_lines]
    col_fits = [(line["slope"], line["offset"]) for line in col_lines]
    corner = [[[round(value) for value in crossing(row, col)] for col in col_fits] for row in row_fits]
    cells = []
    for r in range(n_rows):
        for c in range(n_cols):
            quad = [corner[r][c], corner[r][c + 1], corner[r + 1][c + 1], corner[r + 1][c]]
            xs, ys = [x for x, _ in quad], [y for _, y in quad]
            box = [min(xs), min(ys), max(xs), max(ys)]
            cells.append({"id": len(cells), "row": r, "col": c, "corners": quad, "box": box})
    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "table_corners": [corner[0][0], corner[0][-1], corner[-1][-1], corner[-1][0]],
        "row_lines": [[points[0], points[-1]] for points in corner],
        "col_lines": [[corner[0][c], corner[-1][c]] for c in range(n_cols + 1)],
        "completed_rows": [i for i, line in enumerate(row_lines) if line["completed"]],
        "completed_cols": [i for i, line in enumerate(col_lines) if line["completed"]],
        "cells": cells,
    }


def draw_grid(image: np.ndarray, grid: dict, scale: int = 2) -> np.ndarray:
    """Draw every cell's outline and number on an enlarged copy of the photo.

    Args:
        image: BGR photo the grid was found on.
        grid: Grid from find_grid().
        scale: Enlargement, so the numbers stay readable on small photos.

    Returns:
        The annotated image.
    """
    out = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if grid.get("table_corners"):
        table = (np.array(grid["table_corners"]) * scale).astype(np.int32)
        cv2.polylines(out, [table], isClosed=True, color=(200, 0, 200), thickness=1)
    colour = (0, 180, 0)  # green
    for cell in grid["cells"]:
        quad = (np.array(cell["corners"]) * scale).astype(np.int32)
        cv2.polylines(out, [quad], isClosed=True, color=colour, thickness=2)
        x, y = quad[0]
        cv2.putText(out, str(cell["id"]), (int(x) + 4, int(y) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)
    # Completed lines in blue, over the cells.
    for key, lines_key in (("completed_rows", "row_lines"), ("completed_cols", "col_lines")):
        for index in grid.get(key, []):
            start, end = (np.array(grid[lines_key][index]) * scale).astype(int)
            cv2.line(out, (int(start[0]), int(start[1])), (int(end[0]), int(end[1])), (230, 120, 0), 1)
    return out


def load_expected(path: Path) -> dict[str, tuple[int | None, int | None]]:
    """Read the expected number of rows and columns of the test photos.

    Args:
        path: CSV with columns photo, n_rows, n_cols (an empty value = not checked).

    Returns:
        (n_rows, n_cols) for each photo file name.
    """
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        return {
            row["photo"]: tuple(int(row[key]) if row[key].strip() else None for key in ("n_rows", "n_cols"))
            for row in csv.DictReader(file)
        }


def main() -> None:
    """Find the grid of every photo given, print the counts (and how they compare with expected.csv) and save them."""
    parser = argparse.ArgumentParser(description="Find the grid of ruled tables on the original photos.")
    parser.add_argument("paths", nargs="+", type=Path, help="Photos and/or folders of photos")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    expected = load_expected(EXPECTED_CSV)

    paths = []
    for path in args.paths:
        paths += sorted(p for p in path.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES) if path.is_dir() else [path]

    print(f"{'photo':<45}{'rows':>6}{'exp':>5}{'cols':>6}{'exp':>5}{'cells':>7}{'+rows':>7}{'+cols':>7}{'seconds':>9}")
    checks: dict[str, list[int]] = {"rows": [], "cols": []}  # error (found - expected) of each checked photo
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"{path.name:<45}could not read")
            continue
        start = time.perf_counter()
        grid = find_grid(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        seconds = time.perf_counter() - start

        (OUT_DIR / f"{path.stem}_grid.json").write_text(json.dumps({"photo": str(path), **grid}, indent=2))
        cv2.imwrite(str(OUT_DIR / f"{path.stem}_grid.png"), draw_grid(image, grid))

        exp_rows, exp_cols = expected.get(path.name, (None, None))
        for key, found, wanted in [("rows", grid["n_rows"], exp_rows), ("cols", grid["n_cols"], exp_cols)]:
            if wanted is not None:
                checks[key].append(found - wanted)
        print(
            f"{path.name:<45}{grid['n_rows']:>6}{exp_rows if exp_rows is not None else '-':>5}"
            f"{grid['n_cols']:>6}{exp_cols if exp_cols is not None else '-':>5}"
            f"{len(grid['cells']):>7}{len(grid['completed_rows']):>7}{len(grid['completed_cols']):>7}"
            f"{seconds:>9.3f}"
        )

    for key, errors in checks.items():
        if errors:
            right = sum(error == 0 for error in errors)
            mean = np.mean(np.abs(errors))
            print(f"{key}: {right}/{len(errors)} right, off by {mean:.1f} on average (errors {errors})")
    print(f"Saved results to {OUT_DIR}/")


if __name__ == "__main__":
    main()
