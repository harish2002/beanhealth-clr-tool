"""
BeanHealth CLR — Nine-photo examination: one mm scale per eye for the set
=========================================================================

Each photo's own scale is the KB iris diameter over the iris diameter traced
in that photo. In an eccentric gaze the traced iris comes out small (it is
foreshortened and the lids cover part of it): 41 px against 66 px straight
ahead was seen, which made every mm reading of that photo — eye in orbit,
reflex offset, lids — 1.6× too large (a 12 mm iris shift between the eye
corners, more than an eye can turn).

The camera's scale does not change with gaze; the eye's fissure (canthus to
canthus, face-mesh landmarks) barely does. So the fissure is measured in mm
once, in the straight-ahead photos where the iris scale is trustworthy, and
every photo's scale is that length over its own fissure in px — which also
follows small changes of distance between photos.

Everything in a PhotoEye that is in mm is linear in the scale, so a photo is
rescaled by multiplying those fields. Photos without a straight-ahead
reference for an eye are left as they are.
"""

from __future__ import annotations

import math
import statistics
from typing import Dict, Iterable, List, Optional

from exam.photos.models import PhotoEye, PhotoObservation

EYES = ("R", "L")

# Fields read with the traced-iris scale (mm_per_px).
_EDGE_MM_FIELDS = ("in_orbit_right_mm", "in_orbit_up_mm", "reflex_nasal_mm", "reflex_down_mm",
                   "fissure_height_mm", "scleral_show_mm", "pupil_diameter_mm")
# Fields read with the face-mesh iris scale (iris_mm / landmark diameter).
_LANDMARK_MM_FIELDS = ("landmark_in_orbit_right_mm", "landmark_in_orbit_up_mm")


def fissure_px(eye: PhotoEye) -> Optional[float]:
    """Canthus-to-canthus length of the eye in the photo (px)."""
    (x0, y0), (x1, y1) = eye.canthi_px
    d = math.hypot(x1 - x0, y1 - y0)
    return d if d > 0 else None


def _own_scale(eye: PhotoEye, iris_mm: float) -> Optional[float]:
    """mm per px from the photo's own iris: the traced edge, else the face-mesh iris."""
    if eye.mm_per_px is not None:
        return float(eye.mm_per_px)
    if eye.landmark_radius_px and eye.landmark_radius_px > 0:
        return iris_mm / (2.0 * eye.landmark_radius_px)
    return None


def reference_fissure_mm(primaries: Iterable[PhotoObservation], iris_mm: float) -> Dict[str, float]:
    """
    Each eye's fissure length in mm, from the straight-ahead photos (median
    over them). Photos with a traced iris edge for that eye are used when
    there are any; the face-mesh iris only when none was traced.
    """
    out: Dict[str, float] = {}
    shots = list(primaries)
    for e in EYES:
        traced: List[float] = []
        landmark: List[float] = []
        for o in shots:
            eye = o.eyes.get(e)                                            # type: ignore[call-overload]
            if eye is None:
                continue
            f = fissure_px(eye)
            if f is None:
                continue
            if eye.mm_per_px is not None:
                traced.append(f * float(eye.mm_per_px))
            elif eye.landmark_radius_px and eye.landmark_radius_px > 0:
                landmark.append(f * iris_mm / (2.0 * eye.landmark_radius_px))
        vals = traced or landmark
        if vals:
            out[e] = statistics.median(vals)
    return out


def _scaled(value: Optional[float], factor: float) -> Optional[float]:
    return None if value is None else float(value) * factor


def rescale_eye(eye: PhotoEye, ref_mm: float, iris_mm: float) -> PhotoEye:
    """The eye's mm readings at the set's scale (ref_mm / its fissure in px)."""
    f = fissure_px(eye)
    if f is None:
        return eye
    scale = ref_mm / f
    upd: Dict[str, object] = {}
    if eye.mm_per_px is not None:
        k = scale / float(eye.mm_per_px)
        upd.update({name: _scaled(getattr(eye, name), k) for name in _EDGE_MM_FIELDS})
        upd["mm_per_px"] = scale
        if eye.reflex_hypotheses:
            upd["reflex_hypotheses"] = [h.model_copy(update={"nasal_mm": h.nasal_mm * k, "down_mm": h.down_mm * k})
                                        for h in eye.reflex_hypotheses]
    if eye.landmark_radius_px and eye.landmark_radius_px > 0:
        k = scale / (iris_mm / (2.0 * eye.landmark_radius_px))
        upd.update({name: _scaled(getattr(eye, name), k) for name in _LANDMARK_MM_FIELDS})
    return eye.model_copy(update=upd)


def rescale_to_primary(photos: Dict[str, List[PhotoObservation]], iris_mm: float
                       ) -> Dict[str, List[PhotoObservation]]:
    """Every photo's mm readings at the scale carried from the straight-ahead photos."""
    ref = reference_fissure_mm(photos.get("primary", []), iris_mm)
    if not ref:
        return photos

    def one(o: PhotoObservation) -> PhotoObservation:
        eyes = {e: (rescale_eye(eye, ref[e], iris_mm) if e in ref else eye)
                for e, eye in o.eyes.items()}
        return o.model_copy(update={"eyes": eyes})

    return {pos: [one(o) for o in takes] for pos, takes in photos.items()}
