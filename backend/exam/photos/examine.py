"""
BeanHealth CLR — Nine-photo examination, end to end
===================================================

    photos (9 gaze + optional 2 head tilt + optional 2 cover, up to 3 of each; or one 3 × 3 composite)
      → per photo: face, iris edge, reflex, lids, pupil        (extract)
      → per position: average its photos                       (fuse)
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

import hashlib
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from exam.engine import ENGINE_VERSION, evaluate
from exam.kb import load_kb
from exam.kb.loader import KnowledgeBase
from exam.photos.annotate import step_images
from exam.photos.composite import MIRROR, mirror_labels, mirrored, split_composite
from exam.photos.extract import PHOTO_EXTRACT_VERSION, PhotoTrace, extract_photo
from exam.photos.eyestrip import read_eye_strips
from exam.photos.fuse import fuse_takes
from exam.photos.interpret import classify, draft_entries
from exam.photos.measure import (
    PHOTO_MEASUREMENT_VERSION,
    PhotoKB,
    apply_label_checks,
    eyelid_closure,
    head_posture,
    protrusion,
    measure_photos,
)
from exam.models import Measured
from exam.photos.scale import rescale_to_primary
from exam.photos.compare import snapshot
from exam.photos.models import (ALL_POSITIONS, GAZE_DIRECTION, GAZE_POSITIONS, HEAD_TURN_GAZE, PhotoExamResult, PhotoObservation, PhotoResult,
                                 StepImages)
from utils.constants import FULL_RES_MAX_DIMENSION
from utils.image_utils import downscale_if_needed

# 1.2.0: every photo read at the straight-ahead mm scale (exam.photos.scale) —
# the traced iris shrinks in eccentric gaze and inflated their mm readings.
PHOTO_EXAM_VERSION = "1.11.0"   # 1.11.0: method B eye-strip reading beside method A; 1.10.0: exam snapshot for before / after comparison; 1.9.0: protrusion view; 1.8.0: five-direction head turns stand in for gazes; 1.7.0: eyelid-closure photo; 1.6.0: head posture photo; 1.5.0: cover photos (each eye's kappa)
# Photos averaged per position at most (engineering limit: upload size and time).
MAX_PHOTOS_PER_POSITION = 3

MEASUREMENT_KB_IDS = (
    "iris_diameter_mm", "hirschberg_ratio_deg_per_mm", "hirschberg_ratio_default_sd_pd_per_mm",
    "photo_method_error_pd", "photo_landmark_error_px", "interocular_kappa_difference_sd_mm",
    "kappa_population_nasal_mm", "photo_excursion_error_mm", "photo_head_still_tolerance_deg",
    "photo_min_iris_radius_px", "photo_min_excursion_mm", "photo_lid_error_mm",
    "kappa_plausible_max_offset_mm", "photo_orbit_consistency_mm", "photo_landmark_excursion_error_mm",
    "head_pose_excursion_error_deg", "photo_canthal_midpoint_error_mm",
)

KAPPA_ASSUMED = "Kappa is assumed equal in both eyes; a difference between them shifts every horizontal reading."
KAPPA_MEASURED = ("Kappa was measured in each eye from the cover photos (one still photo per eye, the open eye "
                  "looking at the light); a fixation error in a cover photo shifts every reading alike.")

POSTURE_LIMITATION = ("Head posture is measured against the straight-ahead photo (face-mesh head rotation, "
                      "KB error); whether it compensates for an eye movement problem, or has another cause, is "
                      "not decided.")

LIDS_LIMITATION = ("Eyelid closure is read from the face mesh's lid contours, which are not validated on closed "
                   "eyes (LOW confidence); no lagophthalmos threshold is applied.")

PROTRUSION_LIMITATION = ("Protrusion is the difference between the eyes only (no absolute exophthalmometry), "
                         "from face-mesh canthi and iris centres in a tilted-head photo; it assumes both eyes "
                         "look at the light and is not validated against an exophthalmometer (LOW confidence).")

LIMITATIONS = [
    "At most three photos per gaze are averaged; fixation on each target is not verified, and photos "
    "taken in a burst without re-fixating share their fixation error (the KB per-photo error is the floor).",
    "Near fixation; no 6 m distance measurement.",
    "No cover test: latent (phoria) and intermittent deviations that are controlled in the photo are not seen. "
    "Cover photos, when taken, measure each eye's kappa only; they are not read as a cover test.",
    KAPPA_ASSUMED,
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


Images = Dict[str, Union[np.ndarray, Sequence[np.ndarray]]]


def examine_photos(images: Images, composite: Optional[np.ndarray] = None,
                   kb: Optional[KnowledgeBase] = None, with_images: bool = True) -> PhotoExamResult:
    """
    images:    {position: RGB photo, or a list of up to MAX_PHOTOS_PER_POSITION photos of it};
               positions from ALL_POSITIONS (any subset — at least "primary").
    composite: one 3 × 3 montage instead of the nine gaze photos (head-tilt photos still come in `images`).
    """
    kb = kb or load_kb()
    pkb = PhotoKB(kb)
    layout_note = None
    photos: Dict[str, List[np.ndarray]] = {
        pos: [v] if isinstance(v, np.ndarray) else list(v) for pos, v in images.items()}
    if composite is not None:
        photos.update({pos: [tile] for pos, tile in split_composite(composite).items()})
        layout_note = "Composite split into 9 tiles, read as the examiner's view (left column = patient's right gaze)."
    unknown = set(photos) - set(ALL_POSITIONS)
    if unknown:
        raise ValueError(f"unknown positions {sorted(unknown)}; expected {list(ALL_POSITIONS)}")
    photos = {pos: imgs for pos, imgs in photos.items() if imgs}
    too_many = sorted(pos for pos, imgs in photos.items() if len(imgs) > MAX_PHOTOS_PER_POSITION)
    if too_many:
        raise ValueError(f"at most {MAX_PHOTOS_PER_POSITION} photos per position; too many for {too_many}")
    # A head turn stands in for the gaze the eyes hold in the orbit, unless that gaze was photographed too.
    turned: Dict[str, str] = {}
    for head, gaze in HEAD_TURN_GAZE.items():
        if head in photos and gaze not in photos:
            photos[gaze] = photos.pop(head)
            turned[gaze] = head
    full = {pos: [downscale_if_needed(img, max_dim=FULL_RES_MAX_DIMENSION) for img in imgs]
            for pos, imgs in photos.items()}

    raw: Dict[str, List[PhotoObservation]] = {}
    traces: Dict[str, List[PhotoTrace]] = {}
    for pos, imgs in full.items():
        raw[pos], traces[pos] = [], []
        seen: Dict[str, int] = {}
        for i, img in enumerate(imgs):
            digest = hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()
            if digest in seen:
                # The same image again: shown, flagged, never averaged (it adds no information).
                first = raw[pos][seen[digest]]
                raw[pos].append(first.model_copy(update={"take": i + 1, "flags": [*first.flags, "duplicate_photo"]}))
                traces[pos].append(traces[pos][seen[digest]])
                continue
            seen[digest] = i
            o, t = extract_photo(img, pos, kb)
            raw[pos].append(o.model_copy(update={"take": i + 1}))
            traces[pos].append(t)
    for gaze in turned:
        raw[gaze] = [o.model_copy(update={"flags": [*o.flags, "from_head_turn"]}) for o in raw[gaze]]
    raw = rescale_to_primary(raw, float(kb.scalar("iris_diameter_mm").value))
    obs = {pos: fuse_takes(takes) for pos, takes in raw.items()}

    if composite is not None and mirrored(_side_votes(obs)):
        def flip(o: PhotoObservation) -> PhotoObservation:
            return o.model_copy(update={"position": MIRROR.get(o.position, o.position)})
        obs = {MIRROR.get(k, k): flip(v) for k, v in obs.items()}
        raw = {MIRROR.get(k, k): [flip(o) for o in v] for k, v in raw.items()}
        traces = {MIRROR.get(k, k): v for k, v in traces.items()}
        full = mirror_labels(full)
        layout_note = ("Composite split into 9 tiles. The side columns moved opposite to the examiner's-view "
                       "layout, so the montage was read as the patient's view (left column = patient's left gaze).")

    def pictures(pos: str, take: int, o: PhotoObservation) -> Optional[StepImages]:
        return step_images(full[pos][take], o, traces[pos][take]) if with_images else None

    result = examine_observations(obs, kb, raw=raw, pictures=pictures, turned=turned, layout_note=layout_note)
    # Method B: the same gaze photos read from the eyes alone, always, shown beside method A.
    strip = read_eye_strips({p: full[p][0] for p in GAZE_POSITIONS if p in full}, obs, pkb,
                            float(kb.scalar("photo_canthal_midpoint_error_mm").value), with_image=with_images)
    return result.model_copy(update={"eye_strip": strip})


def examine_observations(obs: Dict[str, PhotoObservation], kb: Optional[KnowledgeBase] = None,
                         raw: Optional[Dict[str, List[PhotoObservation]]] = None,
                         pictures: Optional[Callable[[str, int, PhotoObservation], Optional[StepImages]]] = None,
                         turned: Optional[Dict[str, str]] = None, layout_note: Optional[str] = None,
                         taken_at: Optional[str] = None) -> PhotoExamResult:
    """
    The exam from per-position observations onward (label checks, measurement,
    engine, classification). examine_photos reads the observations from photos;
    a caller with observations already (exam.sim demo cases) starts here.
    raw: every take per position (default: the one observation); pictures(pos,
    take index, observation) → its step images.
    """
    kb = kb or load_kb()
    pkb = PhotoKB(kb)
    raw = raw if raw is not None else {pos: [o] for pos, o in obs.items()}
    turned = turned or {}
    obs = apply_label_checks(obs, pkb)
    # Each uploaded photo is shown with the same checks, against the averaged primary.
    if "primary" in obs:
        raw = {pos: takes if pos == "primary" else
               [apply_label_checks({"primary": obs["primary"], pos: t}, pkb)[pos] for t in takes]
               for pos, takes in raw.items()}
    measurements, fix, cells, excursions, actions = measure_photos(obs, pkb)
    posture = head_posture(obs, pkb)
    lids = eyelid_closure(obs, pkb)
    prom = protrusion(obs, pkb)
    engine = evaluate(measurements, kb)
    drafts = draft_entries(engine, kb, MEASUREMENT_KB_IDS)
    classification = classify(measurements, engine, actions, fix, kb, drafts, photographed=list(obs), turned=list(turned))

    order = [p for p in ALL_POSITIONS if p in obs]
    results = []
    for pos in order:
        for i, o in enumerate(raw[pos]):
            pics = pictures(pos, i, o) if pictures is not None else None
            results.append(PhotoResult(observation=o, images=pics or StepImages()))
    ratio = pkb.ratio
    result = PhotoExamResult(
        photos=results, positions=[obs[p] for p in order], layout_note=layout_note, fixing_eye=fix,
        head_posture=posture, eyelid_closure=lids, protrusion=prom, cells=cells, excursions=excursions,
        muscle_actions=actions, measurements=measurements, engine=engine, classification=classification,
        hirschberg_pd_per_mm=Measured(value=ratio, error=pkb.ratio_sd, confidence="MODERATE"),
        limitations=[KAPPA_MEASURED if (t == KAPPA_ASSUMED and fix.kappa_difference_h is not None) else t
                     for t in LIMITATIONS] + ([POSTURE_LIMITATION] if posture is not None else [])
                    + ([LIDS_LIMITATION] if lids is not None else [])
                    + ([PROTRUSION_LIMITATION] if prom is not None else []),
        versions={"photo_exam": PHOTO_EXAM_VERSION, "photo_extract": PHOTO_EXTRACT_VERSION,
                  "photo_measurement": PHOTO_MEASUREMENT_VERSION, "engine": ENGINE_VERSION,
                  "kb": kb.version, "kb_sha256": kb.sha256},
    )
    return result.model_copy(update={"snapshot": snapshot(result, taken_at)})
