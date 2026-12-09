"""
BeanHealth CLR — Nine-photo examination: several photos of one position
=======================================================================

A single photo per gaze leaves the photo-to-photo error (fixation, blink,
landmark placement) at full size, so a 5 PD comitance difference needs a
~9 PD measured difference before it is called (KB photo_method_error_pd,
k = 2). Up to three photos of each position are therefore averaged here,
before measurement, into one observation per position:

  • reflex offsets — over the usable photos with a reflex in both eyes;
    photos whose reflex was ambiguous (2+ bright spots) are left out when
    any unambiguous photo of the position exists;
  • iris-edge eye-in-orbit positions, iris scale, lids, pupils — over the
    usable (OK) photos;
  • face-mesh iris positions — over every photo with both eyes found.

The averaged observation records how many photos each part rests on
(takes, landmark_takes) and their spread (scatter_mm). The measurement
divides the per-photo error by √n, but never below what the photos' own
spread shows (exam.photos.measure): two photos that disagree are not more
precise than one KB photo error. Photos are only independent when the
patient re-fixates between them; the page asks for that, and a burst of
near-identical frames shows up as a small scatter, which the KB floor caps.
"""

from __future__ import annotations

import statistics
from typing import Callable, Dict, List, Optional, Sequence

from exam.capture.session import HeadPose
from exam.photos.models import PhotoEye, PhotoObservation, reflex_eyes

EYES = ("R", "L")

# Spread across the averaged photos, SD in mm (present only with 2+ photos):
SCATTER_KEYS = {
    "reflex_sum_h": "n_R + n_L — a gaze cell's own horizontal reading",
    "reflex_diff_h": "n_R − n_L — the primary cell's horizontal reading",
    "reflex_n_R": "right-eye reflex, nasal — κ when the right eye fixes",
    "reflex_n_L": "left-eye reflex, nasal — κ when the left eye fixes",
    "reflex_d_R": "right-eye reflex, down — its vertical kappa in a cover photo",
    "reflex_d_L": "left-eye reflex, down",
    "reflex_diff_v": "d_R − d_L — the vertical reading",
    "orbit_R": "right iris-edge centre between the canthi (RMS of right and up SDs)",
    "orbit_L": "left iris-edge centre between the canthi",
    "landmark_orbit_R": "right face-mesh iris centre between the canthi",
    "landmark_orbit_L": "left face-mesh iris centre between the canthi",
}

_MEAN_EYE_FIELDS = ("mm_per_px", "fissure_height_mm", "scleral_show_mm", "pupil_diameter_mm", "lid_gap_ratio")


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _sd(values: Sequence[float]) -> Optional[float]:
    return statistics.stdev(values) if len(values) >= 2 else None


def _both(t: PhotoObservation, get: Callable[[PhotoEye], Optional[float]]) -> bool:
    return all(e in t.eyes and get(t.eyes[e]) is not None for e in EYES)      # type: ignore[index]


def _hypotheses(t: PhotoObservation) -> bool:
    return any(t.eyes[e].reflex_hypotheses for e in EYES if e in t.eyes)                     # type: ignore[index]


def _ambiguous(t: PhotoObservation) -> bool:
    return any(f.startswith("ambiguous_reflex") for f in t.flags)


def fuse_takes(takes: List[PhotoObservation]) -> PhotoObservation:
    """The photos of one position (each with its take number) → one observation to measure."""
    if not takes:
        raise ValueError("fuse_takes needs at least one photo")
    # A copy of a photo is not a second measurement: averaging it would shrink
    # the error with no new information.
    takes = [t for t in takes if "duplicate_photo" not in t.flags] or takes[:1]
    ok = [t for t in takes if t.status == "OK"]
    with_eyes = [t for t in takes if all(e in t.eyes for e in EYES)]
    if len(takes) == 1:
        t = takes[0]
        return t.model_copy(update={"takes": 1 if ok else 0, "orbit_takes": 1 if ok else 0,
                                    "landmark_takes": 1 if with_eyes else 0})
    base = ok[0] if ok else (with_eyes[0] if with_eyes else takes[0])
    source = ok or with_eyes
    scatter: Dict[str, float] = {}

    def put(key: str, value: Optional[float]) -> None:
        if value is not None:
            scatter[key] = value

    # A cover photo reads the open eye's reflex only (the other is covered).
    read = reflex_eyes(base.position)

    def has_reflex(t: PhotoObservation) -> bool:
        return all(e in t.eyes and t.eyes[e].reflex_nasal_mm is not None              # type: ignore[index]
                   and t.eyes[e].reflex_down_mm is not None for e in read)            # type: ignore[index]

    reflex = [t for t in ok if has_reflex(t)]
    clear = [t for t in reflex if not _ambiguous(t)]
    reflex = clear or reflex
    orbit = [t for t in ok if _both(t, lambda e: e.in_orbit_right_mm) and _both(t, lambda e: e.in_orbit_up_mm)]
    landmark = [t for t in with_eyes if _both(t, lambda e: e.landmark_in_orbit_right_mm)
                and _both(t, lambda e: e.landmark_in_orbit_up_mm)]

    eyes: Dict[str, PhotoEye] = {}
    for e in EYES:
        if e not in base.eyes:
            continue
        upd: Dict[str, Optional[float]] = {}
        if reflex and e in read:
            upd["reflex_nasal_mm"] = _mean([t.eyes[e].reflex_nasal_mm for t in reflex])   # type: ignore[index]
            upd["reflex_down_mm"] = _mean([t.eyes[e].reflex_down_mm for t in reflex])     # type: ignore[index]
            upd["reflex_hypotheses"] = []          # readings were averaged: the hypotheses of one photo no longer apply
        if orbit:
            upd["in_orbit_right_mm"] = _mean([t.eyes[e].in_orbit_right_mm for t in orbit])  # type: ignore[index]
            upd["in_orbit_up_mm"] = _mean([t.eyes[e].in_orbit_up_mm for t in orbit])        # type: ignore[index]
        if landmark:
            upd["landmark_in_orbit_right_mm"] = _mean([t.eyes[e].landmark_in_orbit_right_mm for t in landmark])  # type: ignore[index]
            upd["landmark_in_orbit_up_mm"] = _mean([t.eyes[e].landmark_in_orbit_up_mm for t in landmark])        # type: ignore[index]
        for f in _MEAN_EYE_FIELDS:
            m = _mean([getattr(t.eyes[e], f) for t in ok if e in t.eyes])                   # type: ignore[index]
            if m is not None:
                upd[f] = m
        eyes[e] = base.eyes[e].model_copy(update=upd)                                          # type: ignore[index]

        for key, group, fx, fy in (("orbit", orbit, "in_orbit_right_mm", "in_orbit_up_mm"),
                                   ("landmark_orbit", landmark, "landmark_in_orbit_right_mm", "landmark_in_orbit_up_mm")):
            sx = _sd([float(getattr(t.eyes[e], fx)) for t in group])                          # type: ignore[index]
            sy = _sd([float(getattr(t.eyes[e], fy)) for t in group])                          # type: ignore[index]
            if sx is not None and sy is not None:
                scatter[f"{key}_{e}"] = ((sx ** 2 + sy ** 2) / 2.0) ** 0.5
        if e in read:
            put(f"reflex_n_{e}", _sd([float(t.eyes[e].reflex_nasal_mm) for t in reflex]))   # type: ignore[index,arg-type]
            put(f"reflex_d_{e}", _sd([float(t.eyes[e].reflex_down_mm) for t in reflex]))    # type: ignore[index,arg-type]

    def n(t: PhotoObservation, e: str) -> float:
        return float(t.eyes[e].reflex_nasal_mm)                                               # type: ignore[index,arg-type]

    def d(t: PhotoObservation, e: str) -> float:
        return float(t.eyes[e].reflex_down_mm)                                                # type: ignore[index,arg-type]

    if len(read) == 2:
        put("reflex_sum_h", _sd([n(t, "R") + n(t, "L") for t in reflex]))
        put("reflex_diff_h", _sd([n(t, "R") - n(t, "L") for t in reflex]))
        put("reflex_diff_v", _sd([d(t, "R") - d(t, "L") for t in reflex]))

    poses = [t.head_pose for t in source if t.head_pose is not None]
    head = None if not poses else HeadPose(
        yaw_deg=_mean([p.yaw_deg for p in poses]) or 0.0,
        pitch_deg=_mean([p.pitch_deg for p in poses]) or 0.0,
        roll_deg=_mean([p.roll_deg for p in poses]) or 0.0)

    # Flags: the union over the photos used, re-deciding the reflex ones from what was averaged.
    flags = [f for t in source for f in t.flags if not f.startswith(("no_reflex", "ambiguous_reflex"))]
    for e in EYES:
        if not reflex and _hypotheses(base):
            flags += [f for f in base.flags if f == f"ambiguous_reflex_{e}"]
        elif not reflex:
            flags += [f for t in source for f in t.flags if f == f"no_reflex_{e}"]
        elif any(f"ambiguous_reflex_{e}" in t.flags for t in reflex):
            flags.append(f"ambiguous_reflex_{e}")

    return base.model_copy(update={
        "eyes": eyes or base.eyes,
        "head_pose": head if head is not None else base.head_pose,
        "roll_deg": _mean([t.roll_deg for t in source]) if source else base.roll_deg,
        "flags": list(dict.fromkeys(flags)),
        "take": 1,
        # Reflex hypotheses (ambiguous photos only) come from one photo, never an average.
        "takes": len(reflex) if reflex else (1 if ok and _hypotheses(base) else len(ok)),
        "orbit_takes": len(orbit) if orbit else len(ok),
        "landmark_takes": len(landmark) if landmark else len(with_eyes),
        "scatter_mm": scatter,
    })
