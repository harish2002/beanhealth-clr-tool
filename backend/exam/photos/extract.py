"""
BeanHealth CLR — Nine-photo examination: one photo → PhotoObservation
=====================================================================

Per photo (head still, eyes on a target, light at the camera):

  1. Face mesh on the photo (retried on a border-padded copy when the face
     touches the edge) → iris hints, lid contours, canthi, head pose.
  2. Iris edge, per eye: the screening pipeline's Module 2b trace — the
     left and right arcs only, where the lids rarely reach, on the
     full-resolution photo — gives the reference centre and radius. The
     eye's own region is first stretched to the full grey range (a linear
     map, so no edge moves): Module 2b's step threshold is absolute, and a
     small or low-contrast iris (a journal figure, a dim clinic photo)
     otherwise never clears it. The two irises must agree in size (a
     hidden edge otherwise).
  3. Corneal light reflexes (exam.photos.optics): specular spots on each
     cornea from a top-hat of the eye region, percentile threshold and the
     3-way filter, then one light model for both eyes — one spot each, or a
     twin-flash pair each (reflex = the pair's midpoint). Spots that fit more
     than one model are kept as hypotheses (ambiguous_reflex) for the
     measurement to test against the iris position.
  4. Millimetres from each eye's own iris diameter (KB iris_diameter_mm):
     the reflex offset from the iris centre in the head's frame, the iris
     centre's position against the eye's own canthi (eye-in-orbit), the
     palpebral fissure, scleral show and the pupil (when it separates from
     the iris).

Nothing is guessed: a value that cannot be measured stays None and the
photo carries the reason. Images are processed in memory and never stored.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from exam.capture.session import Ellipse
from exam.kb import load_kb
from exam.kb.loader import KnowledgeBase
from exam.kb.schema import Eye
from exam.landmarks.eye import LidAperture, find_pupil, lid_metrics, refine_reflex
from exam.landmarks.extract import CANTHI, IRIS, LOWER_LID, UPPER_LID, aperture_for, face_landmarks
from exam.landmarks.head_pose import head_pose
from exam.photos.models import (COVERED, LIDS_CLOSED_POSITION, PhotoEye, PhotoFlag, PhotoObservation, ReflexReading,
                               reflex_eyes)
from exam.photos.optics import EyeReflex, EyeView, find_spots, highlight_level, resolve_lights
from pipeline.module2_iris_edge import IrisEdgeFit, _accept, edge_image, fit_iris_edge
from utils.constants import IRIS_EDGE_MAX_RADIUS_MISMATCH

logger = logging.getLogger(__name__)

PHOTO_EXTRACT_VERSION = "1.6.0"   # 1.6.0: eyes-closed photo (lid gap only, no iris required); 1.5.0: cover photos (one eye covered: only the open eye is read); 1.4.0: mismatched irises retraced round their shared size; 1.3.0: bottom-heavy and upscaled padding for eye-only tiles; 1.1.0: per-eye contrast stretch before the iris-edge trace;
                                  # 1.2.0: reflexes from exam.photos.optics (top-hat, twin lights)

# Border padding tried when the face touches the photo edge, in order:
# (upscale, top, bottom, left, right) as fractions of the side. The
# symmetric pads suit a face cut at the frame; the bottom-heavy ones suit an
# eye-only strip (a 9-gaze tile cropped above the nose, or a masked face),
# where the missing lower face is what the face detector needs room for.
PADDINGS = ((1, .3, .3, .3, .3), (1, .5, .5, .5, .5),
            (1, .2, 1.2, .3, .3), (1, .3, 2.0, .4, .4), (3, .3, 2.0, .4, .4))
_LABEL = {"R": "right", "L": "left"}
OUTER_CANTHUS = {"R": 33, "L": 263}
# Eye region the contrast stretch spans (landmark iris radii round the hint) and
# the grey-level percentiles mapped to 0 and 255.
STRETCH_HALF_WIDTH_RADII = 2.0
STRETCH_PERCENTILES = (2.0, 98.0)


@dataclass
class EyeTrace:
    """Drawing data the observation does not carry (edge points)."""
    edge_points: Optional[np.ndarray] = None


@dataclass
class PhotoTrace:
    eyes: Dict[str, EyeTrace] = field(default_factory=dict)


def _mesh(rgb: np.ndarray) -> Tuple[Optional[np.ndarray], bool]:
    """Face-mesh points in `rgb`'s pixels, and whether padding was needed."""
    pts = face_landmarks(rgb)
    if pts is not None:
        return pts, False
    h, w = rgb.shape[:2]
    for scale, top, bottom, left, right in PADDINGS:
        im = cv2.resize(rgb, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC) if scale > 1 else rgb
        t, b, l, r = int(h * scale * top), int(h * scale * bottom), int(w * scale * left), int(w * scale * right)
        padded = cv2.copyMakeBorder(im, t, b, l, r, cv2.BORDER_CONSTANT, value=(128, 128, 128))
        pts = face_landmarks(padded)
        if pts is not None:
            pts = pts.copy()
            pts[:, 0] = (pts[:, 0] - l) / scale
            pts[:, 1] = (pts[:, 1] - t) / scale
            if pts.shape[1] > 2:
                pts[:, 2] = pts[:, 2] / scale
            return pts, True
    return None, False


def _roll_deg(points: np.ndarray) -> float:
    """Roll of the line from the right eye's outer canthus to the left eye's (image coordinates)."""
    (ax, ay), (bx, by) = points[OUTER_CANTHUS["R"], :2], points[OUTER_CANTHUS["L"], :2]
    return math.degrees(math.atan2(by - ay, bx - ax))


def _head_frame(dx: float, dy: float, roll_deg: float) -> Tuple[float, float]:
    """Image offset → the head's frame (x from the right eye to the left, y down)."""
    r = math.radians(roll_deg)
    return dx * math.cos(r) + dy * math.sin(r), -dx * math.sin(r) + dy * math.cos(r)


def _trace_edge(edge_gray: np.ndarray, hint: Tuple[float, float], hint_r: float) -> Optional[IrisEdgeFit]:
    """Module 2b's iris-edge trace on the eye's own region, linearly stretched to 0–255.

    A linear map keeps every edge where it is (the strongest step on a ray
    stays the strongest); it only lifts a faint iris–sclera step over the
    tracer's absolute threshold.
    """
    h, w = edge_gray.shape[:2]
    half = int(math.ceil(STRETCH_HALF_WIDTH_RADII * hint_r)) + 2
    x0, y0 = max(0, int(hint[0]) - half), max(0, int(hint[1]) - half)
    x1, y1 = min(w, int(hint[0]) + half + 1), min(h, int(hint[1]) + half + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    roi = edge_gray[y0:y1, x0:x1].astype(np.float32)
    lo, hi = np.percentile(roi, STRETCH_PERCENTILES)
    if hi - lo < 1.0:
        return None
    stretched = np.clip((roi - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    fit = fit_iris_edge(stretched, (hint[0] - x0, hint[1] - y0), hint_r)
    if fit is None:
        return None
    return IrisEdgeFit(centre=(fit.centre[0] + x0, fit.centre[1] + y0), radius=fit.radius, n_points=fit.n_points,
                       residual=fit.residual, points=fit.points + np.array([x0, y0], dtype=float))


def _pts(points: np.ndarray, idx) -> List[Tuple[float, float]]:
    return [(float(points[i, 0]), float(points[i, 1])) for i in idx]


def _landmark_radius(points: np.ndarray, eye: str) -> float:
    iris = points[list(IRIS[eye]), :2]
    return float(np.mean(np.hypot(*(iris[1:] - iris[0]).T)))


def _eye(gray: np.ndarray, edge_gray: np.ndarray, points: np.ndarray, eye: str,
         iris_mm: float, trace_r: Optional[float] = None) -> Tuple[PhotoEye, EyeTrace]:
    """
    Iris, eye-in-orbit and lids of one eye; the reflex is added once both eyes
    are traced (_with_reflex). trace_r: the radius the edge trace searches
    round, when not the face mesh's own for this eye.
    """
    iris = points[list(IRIS[eye]), :2]
    hint = (float(iris[0, 0]), float(iris[0, 1]))
    hint_r = _landmark_radius(points, eye)
    aperture = aperture_for(points, eye)          # type: ignore[arg-type]
    base: Dict[str, object] = dict(landmark_centre_px=hint, landmark_radius_px=hint_r,
                                   canthi_px=tuple(aperture.canthi),
                                   upper_lid_px=_pts(points, UPPER_LID[eye]), lower_lid_px=_pts(points, LOWER_LID[eye]))
    if hint_r > 0:
        # Eye-in-orbit from the face-mesh iris alone: needs no traced edge and no reflex.
        lm_mm = iris_mm / (2.0 * hint_r)
        lm_local = aperture.to_local(np.asarray([hint]))[0]
        base["landmark_in_orbit_right_mm"] = -float(lm_local[0]) * lm_mm
        base["landmark_in_orbit_up_mm"] = -float(lm_local[1]) * lm_mm
    search_r = hint_r if trace_r is None else trace_r
    fit: Optional[IrisEdgeFit] = _trace_edge(edge_gray, hint, search_r)
    why = _accept(fit, hint, search_r)
    trace = EyeTrace(edge_points=fit.points if fit is not None else None)
    if why is not None or fit is None:
        return PhotoEye(**base, edge_refusal=why), trace

    centre, r = fit.centre, fit.radius
    mm = iris_mm / (2.0 * r)
    out: Dict[str, object] = dict(base, iris_centre_px=centre, iris_radius_px=r, edge_points=fit.n_points,
                                  edge_residual_px=fit.residual, mm_per_px=mm)

    local = aperture.to_local(np.asarray([centre]))[0]
    out["in_orbit_right_mm"] = -float(local[0]) * mm    # canthal x points image-right = patient's left
    out["in_orbit_up_mm"] = -float(local[1]) * mm

    circle = Ellipse(centre_px=centre, semi_major_px=r, semi_minor_px=r, angle_deg=0.0)
    lids = lid_metrics(aperture, circle)
    if lids.fissure_height_px is not None:
        out["fissure_height_mm"] = lids.fissure_height_px * mm
    if lids.scleral_show_px is not None:
        out["scleral_show_mm"] = lids.scleral_show_px * mm
    return PhotoEye(**out), trace      # type: ignore[arg-type]


def lid_gap_ratio(aperture: LidAperture, samples: int = 41) -> Optional[float]:
    """
    Widest gap between the upper and lower lid contours, across the middle
    80% of the canthus-to-canthus line, as a fraction of that width. 0 when
    the contours meet or cross (lids closed).
    """
    (ax, ay), (bx, by) = aperture.canthi
    width = math.hypot(bx - ax, by - ay)
    if width <= 0:
        return None
    xs = np.linspace(-0.4 * width, 0.4 * width, samples)
    up, dn = aperture.lid_y(xs)
    gap = dn - up
    if not np.any(np.isfinite(gap)):
        return None
    return float(max(0.0, np.nanmax(gap)) / width)


def _offset_mm(e: PhotoEye, point: Tuple[float, float], eye: str, roll: float) -> Tuple[float, float]:
    """A reflex position → (nasal, down) mm from the limbus centre in the head's frame."""
    mm, (cx, cy) = float(e.mm_per_px), e.iris_centre_px                     # type: ignore[arg-type,misc]
    x_head, y_head = _head_frame((point[0] - cx) * mm, (point[1] - cy) * mm, roll)
    # The right eye's nose side is the patient's left = head-frame +x; the left eye's is −x.
    return (x_head if eye == "R" else -x_head), y_head


def _with_reflex(e: PhotoEye, eye: str, rx: EyeReflex, gray: np.ndarray, roll: float) -> PhotoEye:
    """The eye with its reflex (or its reflex hypotheses) and the pupil found round it."""
    upd: Dict[str, object] = {"reflex_px": rx.point, "reflex_light": rx.light}
    if rx.point is not None:
        upd["reflex_nasal_mm"], upd["reflex_down_mm"] = _offset_mm(e, rx.point, eye, roll)
    elif rx.ambiguous and rx.hypotheses:
        readings = []
        for hyp in rx.hypotheses:
            n, d = _offset_mm(e, hyp.point, eye, roll)
            readings.append(ReflexReading(point_px=hyp.point, nasal_mm=n, down_mm=d, light=hyp.light,  # type: ignore[arg-type]
                                          config=hyp.config))
        upd["reflex_hypotheses"] = readings
    else:
        upd["reflex_refusal"] = rx.refusal or "no_reflex"
    circle = Ellipse(centre_px=e.iris_centre_px, semi_major_px=e.iris_radius_px,   # type: ignore[arg-type]
                     semi_minor_px=e.iris_radius_px, angle_deg=0.0)                 # type: ignore[arg-type]
    pupil = find_pupil(gray, circle, rx.point or (rx.hypotheses[0].point if rx.hypotheses else None))
    if pupil is not None:
        upd["pupil_px"], upd["pupil_diameter_mm"] = pupil[0], pupil[1] * float(e.mm_per_px)  # type: ignore[arg-type]
    return e.model_copy(update=upd)


def extract_photo(rgb: np.ndarray, position: str, kb: Optional[KnowledgeBase] = None
                  ) -> Tuple[PhotoObservation, PhotoTrace]:
    """
    Landmarks and millimetre measures of one unmirrored RGB photo.

    Raises nothing for a bad photo: a photo that cannot be read comes back
    REFUSED with the reason.
    """
    kb = kb or load_kb()
    h, w = rgb.shape[:2]
    points, padded = _mesh(rgb)
    if points is None:
        return PhotoObservation(position=position, status="REFUSED", refusal="no_face", width_px=w, height_px=h,
                                refusal_detail="No face found. Use a photo of the whole face, both eyes open."), \
            PhotoTrace()
    flags: List[PhotoFlag] = ["face_found_after_padding"] if padded else []
    iris_mm = float(kb.scalar("iris_diameter_mm").value)     # type: ignore[arg-type]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edge_gray = edge_image(rgb)
    roll = _roll_deg(points)
    trace = PhotoTrace()
    eyes: Dict[Eye, PhotoEye] = {}
    for eye in ("R", "L"):
        eyes[eye], trace.eyes[eye] = _eye(gray, edge_gray, points, eye, iris_mm)        # type: ignore[index]
    pose = head_pose(points)
    common = dict(position=position, width_px=w, height_px=h, head_pose=pose, roll_deg=roll, eyes=eyes)

    if position == LIDS_CLOSED_POSITION:
        # Eyes closed: no iris or reflex to read, only how far the lids meet.
        for eye in ("R", "L"):
            eyes[eye] = eyes[eye].model_copy(update={"lid_gap_ratio": lid_gap_ratio(aperture_for(points, eye))})  # type: ignore[index,arg-type]
        return PhotoObservation(**common, status="OK", flags=flags), trace        # type: ignore[arg-type]

    covered = COVERED.get(position)
    read = reflex_eyes(position)
    missing = [e for e in read if eyes[e].iris_centre_px is None]            # type: ignore[index]
    if missing:
        detail = "; ".join(f"{'right' if e == 'R' else 'left'} eye: {eyes[e].edge_refusal}" for e in missing)  # type: ignore[index]
        return PhotoObservation(**common, status="REFUSED", refusal="iris_edge_not_found",          # type: ignore[arg-type]
                                refusal_detail=f"The iris edge could not be traced ({detail}).",
                                flags=flags), trace
    def mismatch_of(es: Dict[Eye, PhotoEye]) -> float:
        r_r, r_l = es["R"].iris_radius_px, es["L"].iris_radius_px          # type: ignore[index]
        return abs(r_r - r_l) / max(r_r, r_l)                               # type: ignore[operator]

    # With one eye covered there is no second iris to compare sizes with.
    mismatch = 0.0 if covered else mismatch_of(eyes)
    if mismatch > IRIS_EDGE_MAX_RADIUS_MISMATCH:
        # The two irises are the same size; the face mesh often sizes them
        # unequally on a small or tilted face, and the trace searches round its
        # size. Retrace both round their mean; the same agreement check applies.
        shared = float(np.mean([_landmark_radius(points, e) for e in ("R", "L")]))
        again: Dict[Eye, PhotoEye] = {}
        again_trace = PhotoTrace()
        for eye in ("R", "L"):
            again[eye], again_trace.eyes[eye] = _eye(gray, edge_gray, points, eye, iris_mm, trace_r=shared)  # type: ignore[index]
        if all(again[e].iris_centre_px is not None for e in ("R", "L")) \
                and mismatch_of(again) <= IRIS_EDGE_MAX_RADIUS_MISMATCH:          # type: ignore[index]
            eyes, trace, mismatch = again, again_trace, mismatch_of(again)
            common["eyes"] = eyes
            flags = [*flags, "iris_retraced_shared_size"]
    if mismatch > IRIS_EDGE_MAX_RADIUS_MISMATCH:
        return PhotoObservation(**common, status="REFUSED", refusal="iris_size_mismatch",           # type: ignore[arg-type]
                                refusal_detail=(f"The two irises differ in size by {mismatch:.0%}; part of one "
                                                "iris edge is hidden, so neither centre can be trusted."),
                                flags=flags), trace

    # Reflexes: specular spots per cornea, then one light model for both eyes.
    highlight = highlight_level(gray)
    spots, why_none, views = {}, {}, {}
    seen = [*read, covered] if covered and eyes[covered].iris_centre_px is not None else list(read)  # type: ignore[index]
    for e in seen:
        eye_e = eyes[e]                                                       # type: ignore[index]
        views[e] = EyeView(gray=gray, centre=eye_e.iris_centre_px, radius=float(eye_e.iris_radius_px),  # type: ignore[arg-type]
                           mm_per_px=float(eye_e.mm_per_px), highlight=highlight,                         # type: ignore[arg-type]
                           inside_lids=aperture_for(points, e).contains)       # type: ignore[arg-type]
        spots[e], why_none[e] = find_spots(gray, views[e].centre, views[e].radius, highlight, views[e].inside_lids)
    if covered and spots.get(covered):
        # An iris edge with the light on it where the covered eye should be:
        # the eye was not covered, so the open eye need not be the fixing one.
        return PhotoObservation(**common, status="REFUSED", refusal="covered_eye_visible",           # type: ignore[arg-type]
                                refusal_detail=(f"The {'right' if covered == 'R' else 'left'} eye should be covered, "
                                                "but its iris and the light's reflex are visible. Cover it fully "
                                                "(a hand or card) and retake, the other eye looking at the light."),
                                flags=flags), trace
    lights = resolve_lights({e: spots[e] for e in read}, {e: views[e] for e in read})
    for e in read:
        if lights[e].point is None and not lights[e].ambiguous and lights[e].refusal is None:
            lights[e].refusal = why_none[e]
        eyes[e] = _with_reflex(eyes[e], e, lights[e], gray, roll)                          # type: ignore[index]
    if covered:
        eyes[covered] = eyes[covered].model_copy(update={"reflex_refusal": "covered"})     # type: ignore[index]
    if len(read) == 2 and all(lights[e].light == "twin" for e in read):
        flags.append("twin_light_reflex")
    for e in read:
        if lights[e].ambiguous:
            # The spots fit more than one light model: which spot is the camera light's is not known here.
            flags.append(f"ambiguous_reflex_{e}")                             # type: ignore[arg-type]
        elif eyes[e].reflex_px is None:                                       # type: ignore[index]
            flags.append(f"no_reflex_{e}")                                    # type: ignore[arg-type]
        if eyes[e].pupil_diameter_mm is None:                                 # type: ignore[index]
            flags.append(f"pupil_not_found_{e}")                              # type: ignore[arg-type]
    if min(float(eyes[e].iris_radius_px) for e in read) < float(kb.scalar("photo_min_iris_radius_px").value):  # type: ignore[arg-type,index]
        flags.append("small_iris")
    return PhotoObservation(**common, status="OK", flags=flags), trace        # type: ignore[arg-type]
