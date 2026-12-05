"""
BeanHealth CLR — Nine-photo examination: a 3 × 3 composite → nine photos
========================================================================

Clinics often save the nine gaze photos as one 3 × 3 montage. It is split
into nine equal tiles (a uniform border round the montage is trimmed
first). The usual layout is the examiner's view of the patient: the top row
is up-gaze, and the LEFT column is the patient's RIGHT gaze (their eyes
move toward the image left).

The layout is then checked against the photos themselves: after
measurement, if the eyes in the side columns moved the opposite way to that
layout (a montage arranged from the patient's view), the columns are
swapped and the swap is reported. Nothing is assumed silently.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

# Rows top → bottom, columns left → right, examiner's view.
EXAMINER_LAYOUT: Tuple[Tuple[str, str, str], ...] = (
    ("up_right", "up", "up_left"),
    ("right", "primary", "left"),
    ("down_right", "down", "down_left"),
)
MIRROR = {"right": "left", "left": "right", "up_right": "up_left", "up_left": "up_right",
          "down_right": "down_left", "down_left": "down_right"}
BORDER_STD = 6.0          # a row / column this flat (grey levels) is border, not photo
PAPER_LEVEL = 235         # a pixel this bright in every channel is page, not photo
PHOTO_FRACTION = 0.5      # a row / column with more photo pixels than this is part of the grid


def _trim(img: np.ndarray) -> np.ndarray:
    gray = img.mean(axis=2)
    rows = np.where(gray.std(axis=1) > BORDER_STD)[0]
    cols = np.where(gray.std(axis=0) > BORDER_STD)[0]
    if len(rows) < 3 or len(cols) < 3:
        return img
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def _grid(img: np.ndarray) -> np.ndarray:
    """
    The photo grid without the page around it. Apps such as 9Gaze put a white
    footer with a date and a logo under the grid; the text makes those rows
    uneven, so _trim keeps them, and splitting the page into thirds then cuts
    every tile across two photos. The grid is the span from the first to the
    last row (column) that is mostly photo; gaps between tiles inside it stay.
    """
    photo = img.min(axis=2) < PAPER_LEVEL
    rows = np.where(photo.mean(axis=1) > PHOTO_FRACTION)[0]
    cols = np.where(photo.mean(axis=0) > PHOTO_FRACTION)[0]
    if len(rows) < 3 or len(cols) < 3:
        return img
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def split_composite(img: np.ndarray) -> Dict[str, np.ndarray]:
    """Nine tiles keyed by gaze position, assuming the examiner's-view layout."""
    img = _grid(_trim(img))
    h, w = img.shape[:2]
    out: Dict[str, np.ndarray] = {}
    for r, row in enumerate(EXAMINER_LAYOUT):
        for c, pos in enumerate(row):
            tile = img[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3]
            out[pos] = np.ascontiguousarray(_trim(tile))
    return out


def mirrored(votes: List[float]) -> bool:
    """True when the side-column photos moved, on balance, opposite to their labels (signed excursions)."""
    return bool(votes) and sum(1 for v in votes if v < 0) > len(votes) / 2


def mirror_labels(tiles: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {MIRROR.get(k, k): v for k, v in tiles.items()}
