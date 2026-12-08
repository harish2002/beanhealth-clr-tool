"""Corneal reflexes in photos: top-hat spots, light arrangements, and resolving them by iris position."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from exam.photos.optics import EyeView, find_spots, highlight_level, resolve_lights

R_PX = 20.0
CENTRES = {"R": (60.0, 60.0), "L": (180.0, 60.0)}
MM = 11.5 / (2 * R_PX)


def eyes(spots: Dict[str, List[Tuple[float, float, float]]], sclera: int = 200, iris: int = 25) -> np.ndarray:
    """Two dark irises on bright sclera; spots = (dx, dy) in iris radii from the centre, and peak grey."""
    img = np.full((120, 240), sclera, np.uint8)
    for e, (cx, cy) in CENTRES.items():
        cv2.circle(img, (int(cx), int(cy)), int(R_PX), iris, -1, lineType=cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 0.8).astype(np.float32)
    yy, xx = np.mgrid[0:120, 0:240]
    for e, lst in spots.items():
        cx, cy = CENTRES[e]
        for dx, dy, peak in lst:
            x, y = cx + dx * R_PX, cy + dy * R_PX
            blob = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.2 ** 2))
            img = np.maximum(img, iris + (peak - iris) * blob)
    return np.clip(img, 0, 255).astype(np.uint8)


def views(gray: np.ndarray) -> Dict[str, EyeView]:
    hl = max(highlight_level(gray), 250.0)
    return {e: EyeView(gray=gray, centre=c, radius=R_PX, mm_per_px=MM, highlight=hl) for e, c in CENTRES.items()}


def run(gray: np.ndarray):
    v = views(gray)
    spots = {e: find_spots(gray, v[e].centre, v[e].radius, v[e].highlight)[0] for e in v}
    return spots, resolve_lights(spots, v)


class TestSpots:
    def test_single_light_is_unambiguous(self):
        _, out = run(eyes({"R": [(0.1, 0.0, 250)], "L": [(-0.1, 0.0, 250)]}))
        for e, dx in (("R", 0.1), ("L", -0.1)):
            assert not out[e].ambiguous and out[e].light == "single"
            assert out[e].point[0] == pytest.approx(CENTRES[e][0] + dx * R_PX, abs=0.3)

    def test_dim_glint_is_not_a_flash(self):
        """A lamp glint that barely rises over the iris is not a camera flash: no reflex at all."""
        spots, out = run(eyes({"R": [(0.1, 0.0, 70)], "L": [(-0.1, 0.0, 70)]}, sclera=250))
        assert not spots["R"] and not spots["L"]
        assert out["R"].point is None and out["L"].point is None

    def test_lid_margin_highlight_is_left_out(self):
        gray = eyes({"R": [(0.0, 0.0, 250), (0.0, -0.85, 250)], "L": [(0.0, 0.0, 250)]})
        v = views(gray)

        def lids(pts: np.ndarray, margin: float) -> np.ndarray:      # opening 0.7 r above and below the centre
            return np.abs(np.asarray(pts)[:, 1] - 60.0) <= 0.7 * R_PX - margin
        spots, _ = find_spots(gray, v["R"].centre, R_PX, v["R"].highlight, lids)
        assert len(spots) == 1 and spots[0].y == pytest.approx(60.0, abs=0.5)


class TestLights:
    def test_twin_flash_gives_every_arrangement(self):
        """Two lights in both eyes at the same spacing: the camera is either light or midway (twin flash)."""
        _, out = run(eyes({"R": [(-0.3, 0.0, 250), (0.3, 0.0, 250)], "L": [(-0.3, 0.0, 250), (0.3, 0.0, 250)]}))
        for e in "RL":
            assert out[e].ambiguous
            twins = [h for h in out[e].hypotheses if h.light == "twin"]
            assert len(twins) == 1 and twins[0].point[0] == pytest.approx(CENTRES[e][0], abs=0.3)
        assert {h.config for h in out["R"].hypotheses} == {h.config for h in out["L"].hypotheses}

    def test_twin_hidden_on_the_sclera_is_accepted(self):
        """One eye shows both lights; in the other the twin lands past the limbus on the sclera."""
        _, out = run(eyes({"R": [(0.15, 0.0, 250)], "L": [(-0.45, 0.0, 250), (0.45, 0.0, 250)]}))
        # R's spot is the left light (twin at 0.15 + 0.9 = 1.05 r, on the sclera) — never the right one
        # (twin at −0.75 r, on the dark iris, where it would show).
        twins = [h for h in out["R"].hypotheses if h.light == "twin"]
        assert len(twins) == 1 and twins[0].point[0] == pytest.approx(CENTRES["R"][0] + 0.6 * R_PX, abs=0.5)

    def test_room_glint_does_not_make_a_second_light(self):
        _, out = run(eyes({"R": [(0.0, 0.0, 250), (-0.4, -0.3, 120)], "L": [(0.0, 0.0, 250)]}))
        assert not out["R"].ambiguous and out["R"].light == "single"
