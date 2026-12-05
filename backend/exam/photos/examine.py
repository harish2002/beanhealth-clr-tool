"""
BeanHealth CLR — Nine-photo examination, end to end
===================================================

    photos (9 gaze + optional 2 head tilt, or one 3 × 3 composite)
      → per photo: face, iris edge, reflex, lids, pupil        (extract)
      → label check against the primary photo                  (measure)
      → deviation grid, ductions, muscle actions, lids, tilt   (measure)
      → rules engine: findings, Parks 3-step, referral         (exam.engine)
      → plain-language classification                          (interpret)
      → step pictures                                          (annotate)

The engine, the KB and the referral gate are the live exam's, unchanged:
LOW confidence never refers. Photos are processed in memory and discarded
with the request; only measurements leave this function.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from exam.engine import ENGINE_VERSION, evaluate
from exam.kb import load_kb
from exam.kb.loader import KnowledgeBase
from exam.photos.annotate import step_images
from exam.photos.composite import MIRROR, mirror_labels, mirrored, split_composite
from exam.photos.extract import PHOTO_EXTRACT_VERSION, PhotoTrace, extract_photo
from exam.photos.interpret import classify, draft_entries
from exam.photos.measure import (
    PHOTO_MEASUREMENT_VERSION,
    PhotoKB,
    apply_label_checks,
    measure_photos,
)
from exam.models import Measured
from exam.photos.models import (ALL_POSITIONS, GAZE_DIRECTION, PhotoExamResult, PhotoObservation, PhotoResult,
                                 StepImages)
from utils.constants import FULL_RES_MAX_DIMENSION
from utils.image_utils import downscale_if_needed

PHOTO_EXAM_VERSION = "1.0.0"

MEASUREMENT_KB_IDS = (
    "iris_diameter_mm", "hirschberg_ratio_deg_per_mm", "hirschberg_ratio_default_sd_pd_per_mm",
    "photo_method_error_pd", "photo_landmark_error_px", "interocular_kappa_difference_sd_mm",
    "kappa_population_nasal_mm", "photo_excursion_error_mm", "photo_head_still_tolerance_deg",
    "photo_min_iris_radius_px", "photo_min_excursion_mm", "photo_lid_error_mm",
    "kappa_plausible_max_offset_mm", "photo_orbit_consistency_mm", "photo_landmark_excursion_error_mm",
)

LIMITATIONS = [
    "One photo per gaze: fixation on each target is not verified; a photo taken mid-movement reads wrong.",
    "Near fixation; no 6 m distance measurement.",
    "No cover test: latent (phoria) and intermittent deviations that are controlled in the photo are not seen.",
    "Kappa is assumed equal in both eyes; a difference between them shifts every horizontal reading.",
    "The KB default Hirschberg ratio is used (no per-patient calibration from photos); "
    "photographic calibrations in the literature are higher — pending clinician review.",
    "Ductions are read against the fellow eye in the same photo: a limitation equal in both eyes "
    "(e.g. bilateral or age-related) is not detected.",
    "Torsion is not measured; paralytic and restrictive causes cannot be separated.",
    "Clinical thresholds are defined at distance and are not validated at near.",
]


def _side_votes(obs: Dict[str, PhotoObservation]) -> List[float]:
    """Signed horizontal excursion of each side-column photo along its labelled direction."""
    p = obs.get("primary")
    votes = []
    if p is None or p.status != "OK":
        return votes
    for pos, o in obs.items():
        ux = GAZE_DIRECTION.get(pos, (0.0, 0.0))[0]
        if ux == 0 or o.status != "OK":
            continue
        moves = [o.eyes[e].in_orbit_right_mm - p.eyes[e].in_orbit_right_mm for e in ("R", "L")   # type: ignore[operator]
                 if o.eyes[e].in_orbit_right_mm is not None and p.eyes[e].in_orbit_right_mm is not None]
        if moves:
            votes.append(sum(moves) / len(moves) * ux)
    return votes


def examine_photos(images: Dict[str, np.ndarray], composite: Optional[np.ndarray] = None,
                   kb: Optional[KnowledgeBase] = None, with_images: bool = True) -> PhotoExamResult:
    """
    images:    {position: RGB photo}; positions from ALL_POSITIONS (any subset — at least "primary").
    composite: one 3 × 3 montage instead of the nine gaze photos (head-tilt photos still come in `images`).
    """
    kb = kb or load_kb()
    pkb = PhotoKB(kb)
    layout_note = None
    photos = dict(images)
    if composite is not None:
        photos.update(split_composite(composite))
        layout_note = "Composite split into 9 tiles, read as the examiner's view (left column = patient's right gaze)."
    unknown = set(photos) - set(ALL_POSITIONS)
    if unknown:
        raise ValueError(f"unknown positions {sorted(unknown)}; expected {list(ALL_POSITIONS)}")
    full = {pos: downscale_if_needed(img, max_dim=FULL_RES_MAX_DIMENSION) for pos, img in photos.items()}

    obs: Dict[str, PhotoObservation] = {}
    traces: Dict[str, PhotoTrace] = {}
    for pos, img in full.items():
        obs[pos], traces[pos] = extract_photo(img, pos, kb)

    if composite is not None and mirrored(_side_votes(obs)):
        obs = {MIRROR.get(k, k): v.model_copy(update={"position": MIRROR.get(k, k)}) for k, v in obs.items()}
        traces = {MIRROR.get(k, k): v for k, v in traces.items()}
        full = mirror_labels(full)
        layout_note = ("Composite split into 9 tiles. The side columns moved opposite to the examiner's-view "
                       "layout, so the montage was read as the patient's view (left column = patient's left gaze).")

    obs = apply_label_checks(obs, pkb)
    measurements, fix, cells, excursions, actions = measure_photos(obs, pkb)
    engine = evaluate(measurements, kb)
    drafts = draft_entries(engine, kb, MEASUREMENT_KB_IDS)
    classification = classify(measurements, engine, actions, fix, kb, drafts)

    order = [p for p in ALL_POSITIONS if p in obs]
    results = []
    for pos in order:
        imgs = step_images(full[pos], obs[pos], traces[pos]) if with_images else None
        results.append(PhotoResult(observation=obs[pos], images=imgs or StepImages()))
    ratio = pkb.ratio
    return PhotoExamResult(
        photos=results, layout_note=layout_note, fixing_eye=fix, cells=cells, excursions=excursions,
        muscle_actions=actions, measurements=measurements, engine=engine, classification=classification,
        hirschberg_pd_per_mm=Measured(value=ratio, error=pkb.ratio_sd, confidence="MODERATE"),
        limitations=LIMITATIONS,
        versions={"photo_exam": PHOTO_EXAM_VERSION, "photo_extract": PHOTO_EXTRACT_VERSION,
                  "photo_measurement": PHOTO_MEASUREMENT_VERSION, "engine": ENGINE_VERSION,
                  "kb": kb.version, "kb_sha256": kb.sha256},
    )
