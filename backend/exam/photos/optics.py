"""
BeanHealth CLR — Nine-photo examination: optical features (corneal light reflexes)
==================================================================================

The corneal light reflex is the first Purkinje image: a small specular spot,
brighter than anything round it, on the cornea. Two things make it hard to
find in photos that were not taken with this app:

  * Contrast. A journal figure or a clinic photo is small, re-compressed and
    dimmer than a live torch; Module 3's whole-crop percentile and fixed peak
    level miss the spot or take the sclera.
  * Two lights. Clinical cameras often fire twin flashes (or a flash plus a
    lamp), so each cornea shows two spots. Taking one at random reads the
    light's spacing as a squint — a published exotropia once read as a
    17 PD esotropia this way.

Per eye (task-specific enhancement, then segmentation):

  1. White top-hat of the eye region with a disc larger than any reflex
     (TOPHAT_DIAMETER_RADII iris radii): the iris and sclera fall to zero, a
     small bright spot keeps its full height wherever it sits.
  2. Threshold at the top-hat's CLR_PERCENTILE_THRESHOLD percentile inside
     the cornea (adaptive, never a fixed grey level), then the 3-way filter
     on each connected spot: location (on the cornea AND inside the lid
     opening — the tear film on a lid margin shines too), area (a fraction
     of the iris area) and shape (not a streak).
  3. Specular test: the spot must rise over the iris by at least
     SPECULAR_MIN_FRACTION of the photo's own highlight-to-iris range. Iris
     texture and a dim lamp glint do not; a flash or torch reflex does.

Across both eyes (the light model):

A spot's strength is its integrated top-hat (area × height): a flash or
torch reflex is both bright and sizeable; a window or lamp glint is small.

  * One strong spot in each eye → one light, that spot is the reflex.
  * Otherwise the spots are ambiguous. Each eye carries every reading it
    could be: each strong spot (one light at the camera, the others room
    lights), and — where both eyes show the same spacing (the same two
    lights reflect off both corneas alike) — each pair's midpoint (twin
    flashes; the reflex sits where one light midway between them would). An
    eye with one strong spot opposite a pair gets the midpoints half a
    spacing either side (its twin hidden at the limbus or under a lid). A
    matching spacing alone does not prove twin flashes — a room lamp shows in
    both eyes too — so the measurement decides: it keeps only readings that
    leave a fixing eye at kappa and agree with the iris position
    (exam.photos.measure.resolve_primary).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from exam.landmarks.eye import refine_reflex
from utils.constants import CLR_MAX_DIST_IRIS_RADII_EDGE, CLR_PERCENTILE_THRESHOLD

Point = Tuple[float, float]

PHOTO_OPTICS_VERSION = "1.0.0"

TOPHAT_DIAMETER_RADII = 1.2      # top-hat disc: wider than the largest reflex (area ≤ 0.25 of the iris)
SPOT_MIN_AREA_RATIO = 0.0003     # spot area / iris area (the photo-upload route's bounds)
SPOT_MAX_AREA_RATIO = 0.25
SPOT_MAX_ELONGATION = 3.0        # major / minor axis: a lash or lid-edge streak is longer
SPECULAR_MIN_FRACTION = 0.4      # rise over the iris / (photo highlight − iris)
HIGHLIGHT_PERCENTILE = 99.9      # the photo's own highlight level
STRONG_FRACTION = 0.4            # energy vs the eye's strongest: room glints measured ≤ 0.28, a second flash ≥ 0.48
PAIR_MATCH_MM = 0.3              # twin-light spacing may differ between the eyes by this …
PAIR_MATCH_FRACTION = 0.25       # … or this fraction of the spacing, whichever is larger
REFINE_MAX_SHIFT_RADII = 0.15    # sub-pixel refinement may not jump to another spot
LID_MARGIN_RADII = 0.05          # a spot must sit this far inside the lid opening
SEEN_RADII = 0.1                 # a bright peak this close to where a light's reflection should be
SEEN_SPACING_FRACTION = 0.3      # … plus this fraction of the spacing (it stretches near the limbus) …
SEEN_PEAK_FRACTION = 0.75        # … rising at least this fraction of the visible reflection's rise …
SEEN_OVER_SCLERA = 0.05          # … and above the sclera by this fraction of the highlight range: it is there
SCLERA_RING_RADII = (1.15, 1.6)  # where the sclera's own brightness is read (inside the lid opening)
SCLERA_PERCENTILE = 90.0
BACKGROUND_RADII = 0.12          # window round a predicted reflection for the background it would sit on
MAX_STRONG_SPOTS = 4             # more strong spots than this: not a reflex pattern

LightModel = str                 # "single" | "twin"


@dataclass(frozen=True)
class Spot:
    """One candidate reflex, image pixels."""
    x: float
    y: float
    area_px: int
    rise: float                  # peak over the iris median, grey levels
    elongation: float
    energy: float                # integrated top-hat: the spot's strength


@dataclass(frozen=True)
class ReflexHypothesis:
    """One reading an eye's reflex could be. Readings of the two eyes with the
    same config describe one arrangement of the lights; only those pair up."""
    point: Point
    light: LightModel
    config: int


@dataclass
class EyeReflex:
    """What the photo says about one eye's reflex."""
    point: Optional[Point] = None              # the reflex when the light model is unambiguous
    refusal: Optional[str] = None              # why there is none ("no_flash", "no_reflex")
    light: Optional[LightModel] = None
    ambiguous: bool = False
    hypotheses: Optional[List[ReflexHypothesis]] = None   # every reading it could be, when ambiguous
    spots: Optional[List[Spot]] = None


@dataclass
class EyeView:
    """What resolve_lights needs to know about one eye besides its spots."""
    gray: np.ndarray
    centre: Point
    radius: float
    mm_per_px: float
    highlight: float
    inside_lids: Optional[Callable[[np.ndarray, float], np.ndarray]] = None

    @property
    def iris_level(self) -> float:
        h, w = self.gray.shape[:2]
        r = self.radius
        x0, y0 = max(0, int(self.centre[0] - r)), max(0, int(self.centre[1] - r))
        x1, y1 = min(w, int(self.centre[0] + r) + 1), min(h, int(self.centre[1] + r) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disc = np.hypot(xx - self.centre[0], yy - self.centre[1]) <= r
        roi = self.gray[y0:y1, x0:x1]
        return float(np.median(roi[disc])) if disc.any() else 0.0

    @property
    def sclera_level(self) -> float:
        """A bright level of the visible sclera round the iris (its SCLERA_PERCENTILE), or the iris level."""
        h, w = self.gray.shape[:2]
        r, (cx, cy) = self.radius, self.centre
        x0, y0 = max(0, int(cx - SCLERA_RING_RADII[1] * r)), max(0, int(cy - SCLERA_RING_RADII[1] * r))
        x1, y1 = min(w, int(cx + SCLERA_RING_RADII[1] * r) + 1), min(h, int(cy + SCLERA_RING_RADII[1] * r) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - cx, yy - cy)
        ring = (d >= SCLERA_RING_RADII[0] * r) & (d <= SCLERA_RING_RADII[1] * r)
        if self.inside_lids is not None and ring.any():
            pts = np.stack([xx[ring], yy[ring]], axis=1).astype(float)
            keep = self.inside_lids(pts, 0.0)
            ring[ring] = keep
        level = self.iris_level
        vals = self.gray[y0:y1, x0:x1][ring].astype(float)
        vals = vals[vals > level + 0.5 * (self.highlight - level)]
        return float(np.percentile(vals, SCLERA_PERCENTILE)) if vals.size else level


def highlight_level(gray: np.ndarray) -> float:
    return float(np.percentile(gray, HIGHLIGHT_PERCENTILE))


def find_spots(gray: np.ndarray, centre: Point, radius: float, highlight: float,
               inside_lids: Optional[Callable[[np.ndarray, float], np.ndarray]] = None
               ) -> Tuple[List[Spot], Optional[str]]:
    """Specular spots on one cornea, strongest first, and why there are none.

    inside_lids(points, margin_px) → bool per point: the lid opening (LidAperture.contains).
    """
    h, w = gray.shape[:2]
    half = int(math.ceil(1.3 * radius)) + 2
    x0, y0 = max(0, int(centre[0]) - half), max(0, int(centre[1]) - half)
    x1, y1 = min(w, int(centre[0]) + half + 1), min(h, int(centre[1]) + half + 1)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return [], "no_reflex"
    roi = gray[y0:y1, x0:x1].astype(np.float32)
    k = max(3, int(round(TOPHAT_DIAMETER_RADII * radius)) | 1)
    tophat = cv2.morphologyEx(roi, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    cornea = np.hypot(xx - centre[0], yy - centre[1]) <= CLR_MAX_DIST_IRIS_RADII_EDGE * radius
    if cornea.sum() < 5:
        return [], "no_reflex"
    iris_level = float(np.median(roi[cornea]))
    min_rise = SPECULAR_MIN_FRACTION * (highlight - iris_level)
    if min_rise <= 0 or float(roi[cornea].max()) - iris_level < min_rise:
        return [], "no_flash"
    level = float(np.percentile(tophat[cornea], CLR_PERCENTILE_THRESHOLD))
    mask = ((tophat > level) & (tophat > 0.5 * min_rise)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    iris_area = math.pi * radius * radius
    spots: List[Spot] = []
    for i in range(1, n):
        sel = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        wts = tophat[sel]
        cx, cy = float((xx[sel] * wts).sum() / wts.sum()), float((yy[sel] * wts).sum() / wts.sum())
        # ① location: on the cornea
        if math.hypot(cx - centre[0], cy - centre[1]) > CLR_MAX_DIST_IRIS_RADII_EDGE * radius:
            continue
        if inside_lids is not None and not bool(inside_lids(np.array([[cx, cy]]), LID_MARGIN_RADII * radius)[0]):
            continue
        # ② area: a fraction of the iris
        if not SPOT_MIN_AREA_RATIO * iris_area <= area <= SPOT_MAX_AREA_RATIO * iris_area:
            continue
        # ③ shape: not a streak (second moments; defined for a one-pixel spot too)
        dx, dy = xx[sel] - cx, yy[sel] - cy
        cov = np.array([[np.mean(dx * dx) + 1 / 12, np.mean(dx * dy)], [np.mean(dx * dy), np.mean(dy * dy) + 1 / 12]])
        ev = np.linalg.eigvalsh(cov)
        elong = math.sqrt(ev[1] / max(ev[0], 1e-9))
        if elong > SPOT_MAX_ELONGATION:
            continue
        rise = float(roi[sel].max()) - iris_level
        if rise < min_rise:
            continue
        fine = refine_reflex(gray, (cx, cy), radius)
        if fine is not None and math.hypot(fine[0] - cx, fine[1] - cy) <= REFINE_MAX_SHIFT_RADII * radius:
            cx, cy = fine
        spots.append(Spot(x=cx, y=cy, area_px=area, rise=rise, elongation=elong, energy=float(wts.sum())))
    spots.sort(key=lambda s: -s.energy)
    return spots, (None if spots else "no_reflex")


def _strong(spots: List[Spot]) -> List[Spot]:
    if not spots:
        return []
    return [s for s in spots if s.energy >= STRONG_FRACTION * spots[0].energy][:MAX_STRONG_SPOTS + 1]


def _spacing_mm(a: Spot, b: Spot, mm: float) -> np.ndarray:
    """The pair's spacing in mm, with a fixed sign so that the same two lights give the same vector."""
    v = np.array([b.x - a.x, b.y - a.y]) * mm
    if v[0] < 0 or (v[0] == 0 and v[1] < 0):
        v = -v
    return v


def _mid(a: Spot, b: Spot) -> Point:
    return ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)


def _accounted(view: EyeView, p: Point, spacing_px: float, seen_rise: float) -> bool:
    """Is a light's reflection at p accounted for — there (perhaps merged with the sclera at the limbus,
    where the cornea flattens and spacings stretch), or able to go unseen (past the limbus, under a lid,
    on a bright background)? A reflection that would stand out on the dark iris and is absent is not."""
    r = view.radius
    if math.hypot(p[0] - view.centre[0], p[1] - view.centre[1]) > CLR_MAX_DIST_IRIS_RADII_EDGE * r:
        return True
    if view.inside_lids is not None and not bool(view.inside_lids(np.array([p]), 0.0)[0]):
        return True
    level = view.iris_level
    bright = level + SPECULAR_MIN_FRACTION * (view.highlight - level)
    h, w = view.gray.shape[:2]

    def window(half: float) -> np.ndarray:
        x0, y0 = max(0, int(p[0] - half)), max(0, int(p[1] - half))
        x1, y1 = min(w, int(p[0] + half) + 1), min(h, int(p[1] + half) + 1)
        return view.gray[y0:y1, x0:x1]

    near = window(SEEN_RADII * r + SEEN_SPACING_FRACTION * spacing_px)
    # As bright as the light's reflection the eye does show (not merely sclera or skin): it is there.
    need = max(bright, level + SEEN_PEAK_FRACTION * seen_rise,
               view.sclera_level + SEEN_OVER_SCLERA * (view.highlight - level))
    if near.size == 0 or float(near.max()) >= need:
        return True
    return float(np.median(window(max(1.5, BACKGROUND_RADII * r)))) >= bright


def resolve_lights(spots: Dict[str, List[Spot]], views: Dict[str, EyeView]) -> Dict[str, EyeReflex]:
    """Both eyes' spots → each eye's reflex, or every reading it could be (one per light arrangement)."""
    strong = {e: _strong(s) for e, s in spots.items()}
    out = {e: EyeReflex(spots=spots[e]) for e in spots}
    if any(len(strong[e]) > MAX_STRONG_SPOTS for e in strong):
        for e in strong:
            out[e].refusal = "no_reflex"           # a sparkle of highlights, not a reflex pattern
        return out
    if all(len(strong[e]) <= 1 for e in strong):
        for e in strong:
            if strong[e]:
                out[e].point, out[e].light = (strong[e][0].x, strong[e][0].y), "single"
        return out

    hyps: Dict[str, List[ReflexHypothesis]] = {"R": [], "L": []}
    config = itertools.count()

    def add(points: Dict[str, Tuple[Point, LightModel]]) -> None:
        k = next(config)
        for e, (pt, light) in points.items():
            hyps[e].append(ReflexHypothesis(pt, light, k))

    two = [e for e in strong if len(strong[e]) == 2]
    one = [e for e in strong if len(strong[e]) == 1]
    v_mm = {e: _spacing_mm(*strong[e], views[e].mm_per_px) for e in two}

    def ordered(e: str) -> Tuple[Point, Point]:
        """The eye's two spots as (A, B) with B − A along the spacing _spacing_mm reports (x ≥ 0)."""
        a, b = sorted(strong[e], key=lambda t: (t.x, t.y))
        return (a.x, a.y), (b.x, b.y)

    def arrangements(A: Dict[str, Point], B: Dict[str, Point]) -> None:
        """The camera is light A, light B, or midway between them (twin flashes)."""
        add({e: (A[e], "single") for e in A})
        add({e: (B[e], "single") for e in B})
        add({e: (((A[e][0] + B[e][0]) / 2, (A[e][1] + B[e][1]) / 2), "twin") for e in A})

    if len(two) == 2:
        miss = float(np.hypot(*(v_mm["R"] - v_mm["L"])))
        if miss <= max(PAIR_MATCH_MM, PAIR_MATCH_FRACTION * float(np.hypot(*((v_mm["R"] + v_mm["L"]) / 2)))):
            A, B = {}, {}
            for e in two:
                A[e], B[e] = ordered(e)
            arrangements(A, B)
    elif len(two) == 1 and len(one) == 1:
        e2, e1 = two[0], one[0]
        a, b = ordered(e2)
        s0 = (strong[e1][0].x, strong[e1][0].y)
        v = v_mm[e2] / views[e1].mm_per_px
        # The single spot is light A (B unseen at s + v) or light B (A unseen at s − v).
        for A1, B1 in ((s0, (s0[0] + v[0], s0[1] + v[1])), ((s0[0] - v[0], s0[1] - v[1]), s0)):
            missing = B1 if A1 == s0 else A1
            if _accounted(views[e1], missing, float(np.hypot(*v)), strong[e1][0].rise):
                arrangements({e2: a, e1: A1}, {e2: b, e1: B1})
    if not any(hyps.values()):
        # No arrangement of two lights explains both eyes: any strong spot may be the camera's.
        for sR, sL in itertools.product(strong.get("R") or [None], strong.get("L") or [None]):
            pts = {e: ((s.x, s.y), "single") for e, s in (("R", sR), ("L", sL)) if s is not None}
            add(pts)                                                            # type: ignore[arg-type]
    for e in strong:
        if not strong[e]:
            continue
        out[e].ambiguous = True
        out[e].hypotheses = hyps[e]
    return out
