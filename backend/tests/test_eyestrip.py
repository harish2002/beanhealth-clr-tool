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
from exam.photos.eyestrip import _Eye, _pair, _pd, read_eye_strips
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


# ── refuse rather than guess (eyestrip 1.3.0) ──────────────────────────────

SHADOW = (150, 112, 100)          # a shadowed corner of the white: too dark and pink to count as white


def test_shadowed_corner_is_not_evidence_of_a_turned_eye(pkb, canthal):
    """XX01 (healthy eyes): a light well off the camera axis moves both reflexes ~2.9 mm toward the image
    left, and the right eye's nasal white is in shadow but for a sliver beside the iris. That sliver is not
    a covered corner: no eye is known to be turned, neither reflex is near kappa, so nothing is read —
    not 'Eso 71' from taking the left eye to fix."""
    img = strip({"R": 0, "L": 0}, {"R": -7, "L": -7})
    nasal_r = np.zeros(img.shape[:2], bool)
    nasal_r[:, EYE_X["R"] + IRIS_R + 1:EYE_X["R"] + 50] = True
    white = np.all(img == WHITE, axis=2)
    img[nasal_r & white] = SHADOW
    img[47:53, EYE_X["R"] + IRIS_R + 1:EYE_X["R"] + IRIS_R + 4] = WHITE      # the sliver: 3 × 6 px, < seen
    res = read(img, pkb, canthal)
    p = primary(res)
    eye_r = p.eyes["R"]
    assert eye_r.found and "image_right" in eye_r.corner_hidden         # the corner is not seen …
    assert p.deviation_pd is None                                        # … nor taken as covered
    assert "light not at the camera" in (p.note or "")
    assert "Straight ahead: not read" in res.summary


def test_turned_needs_a_covered_corner_and_white_at_the_other():
    assert _Eye(0, 0, 1, 0, 0, seen_l=True, seen_r=False, covered_l=False, covered_r=True).turned
    assert _Eye(0, 0, 1, 0, 0, seen_l=False, seen_r=True, covered_l=True, covered_r=False).turned
    assert not _Eye(0, 0, 1, 0, 0, seen_l=True, seen_r=False).turned       # a little white: not covered
    assert not _Eye(0, 0, 1, 0, 0, seen_l=False, seen_r=False, covered_l=True, covered_r=True).turned  # no white at all


def test_iris_far_beyond_any_eye_turn_is_not_an_eye(pkb, canthal):
    """XX16 (lettered montage): beside a white overlay the left 'iris' was a dark patch at the tile edge,
    its 'opening' 12 iris radii wide. An iris with white on both sides farther from the middle of its
    corners than the globe can turn it (KB rotation radius) is not found — never read as −2675 ± 345400."""
    img = strip({"R": 0, "L": 0}, {"R": 1, "L": -1})
    img[:, 160:] = SKIN
    cv2.rectangle(img, (170, 35), (318, 65), WHITE, -1)                 # a white bar, not an eye
    cv2.circle(img, (296, 50), IRIS_R, IRIS, -1, cv2.LINE_AA)           # dark disc near its far end
    res = read(img, pkb, canthal)
    p = primary(res)
    assert not p.eyes["L"].found
    assert p.deviation_pd is None and "iris not found in the left eye" in (p.note or "")
    assert res.status == "NOT_READ"


def test_iris_position_inside_the_turn_limit_is_still_found(pkb, canthal):
    """The gate is the KB rotation radius, not a tighter guess: a centred iris in its own eye is kept."""
    p = primary(read(strip({"R": 0, "L": 0}, {"R": 0, "L": 0}, reflex=False), pkb, canthal))
    assert p.eyes["R"].found and p.eyes["L"].found


def test_unbounded_error_is_refused_not_reported():
    """A k × error band that reaches a right angle bounds nothing (PD = 100 tan θ runs off there)."""
    assert _pd(0.0, 44.0, 2.0) is not None                  # 88° band: wide, but still a reading
    assert _pd(0.0, 45.0, 2.0) is None                      # 90°: refused
    assert _pd(-80.0, 6.0, 2.0) is None
    assert _pd(float("nan"), 1.0, 2.0) is None
    m = _pd(10.0, 3.0, 2.0)
    assert m is not None and m.error > 0 and m.confidence == "LOW"


def test_iris_position_near_the_turn_limit_is_not_read(pkb, canthal):
    """No reflex, an iris 1.7 radii off the middle of its long opening, white still on both sides: asin is
    steep there, the corner error swells past a right angle and the reading is refused, not reported."""
    img = np.full((H, W, 3), SKIN, np.uint8)
    for x in EYE_X.values():
        cv2.ellipse(img, (x, 50), (50, 16), 0, 0, 360, WHITE, -1, cv2.LINE_AA)
    cv2.circle(img, (EYE_X["R"] + 24, 50), IRIS_R, IRIS, -1, cv2.LINE_AA)
    cv2.circle(img, (EYE_X["L"], 50), IRIS_R, IRIS, -1, cv2.LINE_AA)
    res = read(img, pkb, canthal)
    p = primary(res)
    assert p.eyes["R"].found and p.eyes["R"].nasal_mm is not None       # a position, inside the limit …
    assert p.deviation_pd is None and "error is too large" in (p.note or "")   # … but no reading
    for g in res.gazes:
        if g.deviation_pd is not None:
            assert math.isfinite(g.deviation_pd.value) and g.deviation_pd.error < 1e3


@pytest.mark.parametrize("reflex_l, why", [
    (6, "IN13: the left iris covers its outer corner (exo), the reflexes read eso"),
    (-1, "IN14: an iris turned fully into a corner, the reflexes read no deviation"),
])
def test_reflexes_must_show_the_turn_the_iris_shows(pkb, canthal, reflex_l, why):
    """Iris evidence names the turned eye and its direction, and lets the reading skip the kappa check.
    Reflexes that do not show that turn beyond their error contradict it: nothing is read (not the
    iris position either) rather than a guess either way."""
    res = read(strip({"R": 0, "L": 27}, {"R": 1, "L": reflex_l}), pkb, canthal)
    p = primary(res)
    assert p.deviation_pd is None, why
    assert "do not show the exo turn" in (p.note or "")
