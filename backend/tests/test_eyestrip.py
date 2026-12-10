"""
Method B — eye-strip reader (exam.photos.eyestrip).

Synthetic eye-only strips (skin, white of the eye, dark iris, reflex spot)
with known geometry: the reader must find both irises, take the fixing eye
from the iris position, read the reflex difference with the right sign, and
refuse rather than guess when there is nothing to read.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from exam.kb import load_kb
from exam.photos.eyestrip import _pair, read_eye_strips
from exam.photos.measure import PhotoKB

W, H = 320, 100
IRIS_R = 14                       # px → 11.5 mm / 28 px ≈ 0.41 mm per px
EYE_X = {"R": 90, "L": 230}       # image-left = the patient's right eye
SKIN, WHITE, IRIS = (190, 140, 110), (236, 236, 232), (55, 38, 32)


@pytest.fixture(scope="module")
def pkb() -> PhotoKB:
    return PhotoKB(load_kb())


@pytest.fixture(scope="module")
def canthal() -> float:
    return float(load_kb().scalar("photo_canthal_midpoint_error_mm").value)


def strip(iris_dx: dict, reflex_dx: dict, twin: float = 0.0, reflex: bool = True) -> np.ndarray:
    """iris_dx / reflex_dx: image-x offsets (px) of each iris from its eye's centre, and of each reflex from its iris."""
    img = np.full((H, W, 3), SKIN, np.uint8)
    for e, x in EYE_X.items():
        cv2.ellipse(img, (x, 50), (42, 15), 0, 0, 360, WHITE, -1, cv2.LINE_AA)
    for e, x in EYE_X.items():
        cx = x + iris_dx[e]
        cv2.circle(img, (cx, 50), IRIS_R, IRIS, -1, cv2.LINE_AA)
        rx = cx + reflex_dx[e]
        for dx in () if not reflex else ((-twin / 2, twin / 2) if twin else (0.0,)):
            cv2.circle(img, (int(round(rx + dx)), 47), 2, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def read(img: np.ndarray, pkb: PhotoKB, canthal: float, **extra: np.ndarray):
    return read_eye_strips({"primary": img, **extra}, {}, pkb, canthal, with_image=True)


def primary(res):
    return next(g for g in res.gazes if g.position == "primary")


def test_straight_eyes_read_straight(pkb, canthal):
    res = read(strip({"R": 0, "L": 0}, {"R": 1, "L": -1}), pkb, canthal)   # both reflexes 0.4 mm nasal
    p = primary(res)
    assert res.status == "READ" and p.method == "reflex"
    assert abs(p.deviation_pd.value) <= 2 * p.deviation_pd.error
    assert p.deviation_pd.confidence == "LOW"           # method B never refers
    assert res.image and res.image.startswith("data:image/jpeg;base64,")


def test_left_exotropia_sign_and_size(pkb, canthal):
    # Left eye turned out: its iris sits temporally (image right) and its reflex nasal of the iris centre (image left).
    shift = 8                                             # px ≈ 3.3 mm
    res = read(strip({"R": 0, "L": 10}, {"R": 1, "L": -shift}), pkb, canthal)
    p = primary(res)
    mm_px = pkb.iris_mm / (2 * IRIS_R)
    expected = pkb.ratio * (1 - shift) * mm_px            # fixing R (0.4 mm nasal) − deviating L
    assert p.deviation_pd.value < 0
    assert abs(p.deviation_pd.value - expected) < 2 * p.deviation_pd.error


def test_right_esotropia_sign(pkb, canthal):
    # Right eye turned in: its iris sits nasally (image right), its reflex temporal of the centre (image left).
    res = read(strip({"R": 11, "L": 0}, {"R": -8, "L": -1}), pkb, canthal)
    assert primary(res).deviation_pd.value > 0


def test_fixing_eye_from_iris_position_not_kappa(pkb, canthal):
    """A light off the camera axis shifts both reflexes: the eye with the centred iris still fixes."""
    # Both reflexes shifted 3 px toward the image left; right eye turned in (iris nasal, image right).
    res = read(strip({"R": 12, "L": 0}, {"R": -3 - 8, "L": -3}), pkb, canthal)
    assert primary(res).deviation_pd.value > 0               # eso, not a flipped exo


def test_twin_light_reads_pair_midpoints(pkb, canthal):
    res = read(strip({"R": 0, "L": 0}, {"R": 0, "L": 0}, twin=8), pkb, canthal)
    p = primary(res)
    assert p.method == "reflex"
    assert abs(p.deviation_pd.value) <= 2 * p.deviation_pd.error


def test_pair_needs_two_level_comparable_spots():
    assert _pair([(10, 10, 100), (18, 10, 90)], 14) == pytest.approx((14, 10, 8 / 14))
    assert _pair([(10, 10, 100), (18, 30, 90)], 14) is None    # not level
    assert _pair([(10, 10, 100), (18, 10, 20)], 14) is None    # second spot too faint
    assert _pair([(10, 10, 100)], 14) is None


def test_no_reflex_falls_back_to_iris_position_with_wide_error(pkb, canthal):
    img = strip({"R": 0, "L": 0}, {"R": 0, "L": 0}, reflex=False)
    p = primary(read(img, pkb, canthal))
    assert p.method == "iris_position"
    assert p.deviation_pd.error > 10                          # corner anatomy: far less precise than a reflex


def test_side_gaze_iris_in_the_corner_reaches_it(pkb, canthal):
    look_right = strip({"R": -27, "L": -27}, {"R": 0, "L": 0})   # both irises pushed to the image-left corners
    res = read(strip({"R": 0, "L": 0}, {"R": 1, "L": -1}), pkb, canthal, right=look_right)
    g = next(x for x in res.gazes if x.position == "right")
    assert g.eyes["R"].reaches_corner and g.eyes["L"].reaches_corner
    assert g.deviation_pd is None and "movement only" in (g.note or "")


def test_nothing_to_read_is_refused(pkb, canthal):
    res = read(np.full((H, W, 3), SKIN, np.uint8), pkb, canthal)
    assert res.status == "NOT_READ"
    assert all(g.deviation_pd is None for g in res.gazes)


def test_no_primary_photo_is_refused(pkb, canthal):
    res = read_eye_strips({"up": strip({"R": 0, "L": 0}, {"R": 0, "L": 0})}, {}, pkb, canthal)
    assert res.status == "NOT_READ" and "straight-ahead" in (res.reason or "")


def test_face_photo_without_a_face_is_not_cropped_blind(pkb, canthal):
    tall = np.full((400, 300, 3), SKIN, np.uint8)            # portrait photo, no face observation
    res = read_eye_strips({"primary": tall}, {}, pkb, canthal)
    assert res.status == "NOT_READ"


def test_every_value_carries_an_error(pkb, canthal):
    res = read(strip({"R": 0, "L": 10}, {"R": 1, "L": -8}), pkb, canthal)
    for g in res.gazes:
        if g.deviation_pd is not None:
            assert g.deviation_pd.error > 0 and math.isfinite(g.deviation_pd.value)


def test_low_resolution_photo_carries_a_larger_error(pkb, canthal):
    """The KB pixel error is in the photo's own pixels: a photo enlarged to the strip width is less precise."""
    full = strip({"R": 0, "L": 10}, {"R": 1, "L": -8})
    small = cv2.resize(full, (W // 3, H // 3), interpolation=cv2.INTER_AREA)
    sharp, coarse = primary(read(full, pkb, canthal)), primary(read(small, pkb, canthal))
    assert coarse.deviation_pd is not None and sharp.deviation_pd is not None
    assert coarse.deviation_pd.error > 1.5 * sharp.deviation_pd.error


def test_straight_eyes_looking_beside_the_light_are_not_called(pkb, canthal):
    """IN02: irises centred, both reflexes shifted toward the image left (a look just beside the light).
    With no iris evidence of a turned eye, the fixing-eye and population-kappa readings disagree, and
    that spread is part of the error: no deviation is called."""
    p = primary(read(strip({"R": 0, "L": 0}, {"R": -1, "L": -3}), pkb, canthal))
    assert p.method == "reflex"
    assert abs(p.deviation_pd.value) <= 2 * p.deviation_pd.error


def test_iris_evidence_keeps_a_clear_turn_precise(pkb, canthal):
    """A turned eye (iris covering a corner) names the fixing eye: no choice term is added."""
    clear = primary(read(strip({"R": 0, "L": 27}, {"R": 1, "L": -8}), pkb, canthal))   # L iris in its outer corner
    assert clear.deviation_pd.value < 0
    assert abs(clear.deviation_pd.value) > 2 * clear.deviation_pd.error
