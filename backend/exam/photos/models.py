"""
BeanHealth CLR — Nine-photo examination: data models
====================================================

What exam.photos reads off each uploaded photo, and what it derives from the
set. Conventions follow exam.models:

  • "R" / "L" is always the PATIENT's eye; photos are unmirrored.
  • A gaze position is named from the patient's side: "right" = the patient
    looks to their own right (their eyes move toward the image LEFT).
  • Reflex offsets are in the head's frame (de-rotated by head roll), in mm
    by each eye's own iris scale: nasal + = toward the nose, down + = below
    the limbus centre (the eye is turned UP).
  • Eye-in-orbit position: the limbus centre relative to the midpoint of the
    eye's own canthi, in mm: right + = toward the patient's right, up + = up.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple

from pydantic import Field

from exam.capture.session import HeadPose
from exam.engine.findings import EngineResult
from exam.kb.schema import Eye
from exam.models import Confidence, ExamMeasurements, Measured, Strict

Point = Tuple[float, float]

GAZE_POSITIONS: Tuple[str, ...] = ("primary", "right", "left", "up", "down",
                                   "up_right", "up_left", "down_right", "down_left")
TILT_POSITIONS: Tuple[str, ...] = ("tilt_right", "tilt_left")
# Monocular fixation: one eye covered, the other looking at the light. The
# open eye's reflex is then that eye's own kappa (it is fixing, whichever eye
# fixes with both open). Named by the COVERED eye: cover_R = right eye covered.
COVER_POSITIONS: Tuple[str, ...] = ("cover_R", "cover_L")
COVERED: Dict[str, Eye] = {"cover_R": "R", "cover_L": "L"}
# The patient's own head posture: taken BEFORE the head is straightened for
# the straight-ahead photo, the patient looking at the light as they please.
POSTURE_POSITION = "head_posture"
# Eyelid closure: both eyes gently closed, head facing the camera. Lids only;
# no iris or reflex is read.
LIDS_CLOSED_POSITION = "lids_closed"
# Five-direction head position: the eyes stay on the light while the head
# turns, so the eyes rotate in the orbit opposite to the head. Each turn
# stands in for the gaze the eyes then hold in the orbit (face turned to the
# patient's right → eyes to their left in the orbit; chin up → eyes down).
HEAD_TURN_POSITIONS: Tuple[str, ...] = ("head_turn_right", "head_turn_left", "head_turn_up", "head_turn_down")
# Protrusion view: the head tilted back (chin up), eyes on the light. Seen at
# an angle, a globe that sits further forward moves further up the image
# against its canthi: the R − L difference is a relative protrusion.
PROTRUSION_POSITION = "protrusion_view"
HEAD_TURN_GAZE: Dict[str, str] = {"head_turn_right": "left", "head_turn_left": "right",
                                  "head_turn_up": "down", "head_turn_down": "up"}
ALL_POSITIONS: Tuple[str, ...] = (GAZE_POSITIONS + TILT_POSITIONS + COVER_POSITIONS
                                  + (POSTURE_POSITION, LIDS_CLOSED_POSITION, PROTRUSION_POSITION) + HEAD_TURN_POSITIONS)


def reflex_eyes(position: str) -> Tuple[Eye, ...]:
    """The eyes whose reflex a photo of this position is read for (both, the open one, or none)."""
    if position == LIDS_CLOSED_POSITION:
        return ()
    covered = COVERED.get(position)
    return tuple(e for e in ("R", "L") if e != covered)          # type: ignore[misc]

FIVE_GAZE: Tuple[str, ...] = ("primary", "right", "left", "up", "down")


def protocol_name(positions, turned=()) -> str:
    """The capture protocol the uploaded gaze photos amount to (turned: gazes that came from head turns)."""
    gaze = {p for p in positions if p in GAZE_POSITIONS}
    turned = set(turned) & gaze
    if gaze == set(FIVE_GAZE) and turned == set(FIVE_GAZE) - {"primary"}:
        return "five-direction head-turn"
    if len(gaze) == len(GAZE_POSITIONS):
        name = "nine-gaze"
    elif gaze == set(FIVE_GAZE):
        name = "five-gaze"
    else:
        name = f"custom {len(gaze)}-gaze"
    return f"{name}, {len(turned)} by head turn" if turned else name


# Unit direction each gaze asks of the eyes, as (right, up) in the patient's frame.
GAZE_DIRECTION: Dict[str, Point] = {
    "primary": (0.0, 0.0),
    "right": (1.0, 0.0), "left": (-1.0, 0.0), "up": (0.0, 1.0), "down": (0.0, -1.0),
    "up_right": (0.7071, 0.7071), "up_left": (-0.7071, 0.7071),
    "down_right": (0.7071, -0.7071), "down_left": (-0.7071, -0.7071),
}

PhotoStatus = Literal["OK", "REFUSED"]
PhotoFlag = Literal[
    "face_found_after_padding",   # the face touched the photo edge; found on a padded copy
    "no_reflex_R", "no_reflex_L", # no corneal light reflex: no deviation from this photo
    "ambiguous_reflex_R", "ambiguous_reflex_L",   # the spots fit more than one light model → LOW, resolved by iris position or not read
    "twin_light_reflex",          # two lights (twin flash): each eye's reflex is its pair's midpoint
    "small_iris",                 # iris radius below photo_min_iris_radius_px → LOW confidence
    "head_moved",                 # head yaw / pitch differs from the primary photo's
    "gaze_not_reached",           # the eyes moved less than photo_min_excursion_mm
    "gaze_opposite_to_label",     # the eyes moved away from the labelled gaze — mislabelled or mirrored
    "pupil_not_found_R", "pupil_not_found_L",
    "duplicate_photo",            # the same image as an earlier photo of this position — not averaged again
    "iris_retraced_shared_size",  # the face mesh sized the irises unequally; both were retraced from their mean size
    "from_head_turn",             # this gaze came from a head turn, the eyes kept on the light
]


class ReflexReading(Strict):
    """One reading an eye's reflex could be (exam.photos.optics), in the PhotoEye's mm frame."""
    point_px: Point
    nasal_mm: float
    down_mm: float
    light: Literal["single", "twin"]
    config: int = 0              # readings of the two eyes with the same config are one arrangement of the lights


class PhotoEye(Strict):
    """One eye in one photo. Every pixel value is in the uploaded photo's frame (after any downscale)."""
    landmark_centre_px: Point                 # face-mesh iris centre (the hint)
    landmark_radius_px: float
    iris_centre_px: Optional[Point] = None    # traced iris edge (Module 2b) — the reference point
    iris_radius_px: Optional[float] = None
    edge_points: int = 0
    edge_residual_px: Optional[float] = None
    edge_refusal: Optional[str] = None        # why the traced edge was not used
    reflex_px: Optional[Point] = None
    reflex_refusal: Optional[str] = None
    mm_per_px: Optional[float] = None         # iris_diameter_mm / traced diameter
    reflex_nasal_mm: Optional[float] = None
    reflex_down_mm: Optional[float] = None
    reflex_light: Optional[Literal["single", "twin"]] = None   # the light model the reflex was read under
    # Every reading the reflex could be when the spots fit more than one light
    # model (ambiguous_reflex); the measurement keeps the ones the iris position agrees with.
    reflex_hypotheses: List[ReflexReading] = Field(default_factory=list)
    canthi_px: Tuple[Point, Point]            # (image-left, image-right)
    in_orbit_right_mm: Optional[float] = None
    in_orbit_up_mm: Optional[float] = None
    # The same from the face-mesh iris centre and radius, whenever a face was
    # found: eye movement when the iris edge cannot be traced (LOW confidence).
    landmark_in_orbit_right_mm: Optional[float] = None
    landmark_in_orbit_up_mm: Optional[float] = None
    fissure_height_mm: Optional[float] = None
    scleral_show_mm: Optional[float] = None   # + = sclera visible above the limbus
    lid_gap_ratio: Optional[float] = None     # lids_closed: widest gap between the lids ÷ canthus-to-canthus width
    pupil_px: Optional[Point] = None
    pupil_diameter_mm: Optional[float] = None
    upper_lid_px: List[Point] = Field(default_factory=list)
    lower_lid_px: List[Point] = Field(default_factory=list)


class PhotoObservation(Strict):
    position: str
    status: PhotoStatus
    refusal: Optional[str] = None             # code when REFUSED
    refusal_detail: Optional[str] = None
    width_px: int
    height_px: int
    head_pose: Optional[HeadPose] = None
    roll_deg: Optional[float] = None          # outer-canthus line; reflex offsets are de-rotated by it
    eyes: Dict[Eye, PhotoEye] = Field(default_factory=dict)
    flags: List[PhotoFlag] = Field(default_factory=list)
    # Up to three photos of one position are averaged (exam.photos.fuse).
    # On an uploaded photo: take = which one (1-based). On the averaged
    # observation the measurement reads: takes = photos averaged for the
    # reflex values, orbit_takes = for the iris-edge eye-in-orbit positions,
    # landmark_takes = for the face-mesh iris positions, scatter_mm = their
    # spread (SD, mm) — see fuse.SCATTER_KEYS.
    take: int = 1
    takes: int = 1
    orbit_takes: int = 1
    landmark_takes: int = 1
    scatter_mm: Dict[str, float] = Field(default_factory=dict)


# ─────────────────────────────────────────────────────────────
# Derived values, with the working shown
# ─────────────────────────────────────────────────────────────

class CellDerivation(Strict):
    """How one gaze cell's deviation was computed from its photo (and the primary photo)."""
    position: str
    status: Literal["OK", "INSUFFICIENT_DATA"]
    reason: Optional[str] = None
    n_right_mm: Optional[float] = None        # right-eye reflex, nasal mm
    n_left_mm: Optional[float] = None
    d_right_mm: Optional[float] = None        # reflex, down mm
    d_left_mm: Optional[float] = None
    kappa_mm: Optional[float] = None          # both eyes' kappa, taken from the fixing eye in primary
    kappa_difference_mm: Optional[float] = None    # Δκ: other eye's κ − fixing eye's (cover photos), 0 if assumed
    kappa_difference_v_mm: Optional[float] = None  # Δδ = δ_R − δ_L, 0 if assumed
    horizontal_mm: Optional[float] = None     # 2κ + Δκ − n_R − n_L  (+ = eso)
    vertical_mm: Optional[float] = None       # d_R − d_L − Δδ       (+ = right hyper)
    horizontal_pd: Optional[Measured] = None
    vertical_pd: Optional[Measured] = None
    error_terms_pd: Dict[str, float] = Field(default_factory=dict)   # horizontal error budget
    # Cross-check against where the irises sit between the eye corners (nasal + = convergent):
    orbit_nasal_mm: Optional[float] = None    # the two limbus centres' combined nasal shift, from the canthi
    orbit_expected_mm: Optional[float] = None # what the reflex reading's deviation implies
    confidence: Optional[Confidence] = None
    confidence_reasons: List[str] = Field(default_factory=list)
    takes: int = 1                            # photos averaged for this position
    primary_takes: int = 1                    # photos averaged for the primary position (κ)


class EyeExcursion(Strict):
    """One eye's movement from the primary photo to a gaze photo."""
    right_mm: float
    up_mm: float
    along_mm: float                           # along the gaze direction asked for
    degrees: float                            # along_mm as an angle (display only)


class GazeExcursion(Strict):
    position: str
    status: Literal["OK", "NOT_READ"]
    reason: Optional[str] = None
    eyes: Dict[Eye, EyeExcursion] = Field(default_factory=dict)
    head_change_deg: Optional[float] = None
    # iris_edge: traced limbus centres (MODERATE). face_mesh: the iris edge was
    # not traced in one of the two photos, so both are read from the face-mesh
    # iris landmarks, with a larger error, at LOW confidence (never refers).
    source: Optional[Literal["iris_edge", "face_mesh"]] = None
    takes: int = 1                            # gaze photos averaged
    primary_takes: int = 1
    error_mm: Optional[float] = None          # one excursion's error after averaging


class MuscleAction(Strict):
    """A muscle's eye excursion in its field of action over its yoke's (1 = equal to the yoke)."""
    muscle: str                               # e.g. "R-LR"
    name: str
    nerve: str
    gaze: str                                 # field of action
    yoke: str
    axis: Literal["horizontal", "vertical"]
    ratio: Optional[Measured] = None
    state: Literal["UNDERACTING", "OVERACTING", "NORMAL", "INCONCLUSIVE", "NOT_READ"]
    detail: str


class EyeKappa(Strict):
    """One eye's own kappa, read from the photo with its fellow eye covered (monocular fixation)."""
    eye: Eye
    position: str                             # the cover photo it is read from (cover_L for the right eye)
    status: Literal["OK", "NOT_MEASURED"]
    reason: Optional[str] = None              # why not: not_uploaded, photo_refused:…, no_reflex, ambiguous_reflex, not_fixating_light
    nasal_mm: Optional[Measured] = None       # reflex nasal of the limbus centre while this eye fixes the light
    down_mm: Optional[Measured] = None        # reflex below the limbus centre while it fixes
    takes: int = 0


class HeadPosture(Strict):
    """
    The patient's own head posture against the straight-ahead photo (head
    straightened to face the camera): the face mesh's constant offset cancels
    between the two photos, so the error is the KB head-rotation error.
    Measured, not interpreted: whether it compensates for an eye movement
    problem is not decided here.
    """
    status: Literal["OK", "NOT_MEASURED"]
    reason: Optional[str] = None              # no_face, no_straight_ahead_photo
    face_turn_deg: Optional[Measured] = None  # + = face turned toward the patient's right
    head_tilt_deg: Optional[Measured] = None  # + = head tilted toward the patient's right shoulder
    chin_deg: Optional[Measured] = None       # + = chin up
    beyond_error: List[str] = Field(default_factory=list)   # face_turn / head_tilt / chin past k × error
    summary: str = ""
    takes: int = 0


class FixingEye(Strict):
    eye: Optional[Eye] = None
    kappa_mm: Optional[float] = None
    detail: str
    # Monocular fixation (cover photos). Each eye's own kappa, and the
    # difference between the eyes every cell uses in place of assuming none:
    # horizontal = κ of the other eye − κ of the fixing eye, vertical = δ_R − δ_L
    # (mm). Without both cover photos it is the KB prior, 0 ± interocular SD.
    eye_kappa: Dict[Eye, EyeKappa] = Field(default_factory=dict)
    kappa_difference_h: Optional[Measured] = None
    kappa_difference_v: Optional[Measured] = None
    kappa_difference_detail: Optional[str] = None
    # Set when no eye can be taken as fixing although both reflexes were found
    # (light_not_at_camera), or when the primary reflexes fit more than one
    # light model and the iris position cannot tell which (ambiguous_reflex):
    # no deviation is read from any photo.
    refusal: Optional[str] = None
    # When the primary reflexes were ambiguous and resolved by the iris
    # position: how far κ moves across the readings that agreed (mm, ≥ 0).
    kappa_choice_mm: float = 0.0


class Classification(Strict):
    """The plain-language reading of the engine's findings — decision support, not a diagnosis."""
    headline: str
    deviation_type: str                       # e.g. "Exotropia" / "No manifest deviation"
    deviating_eye: Optional[Eye] = None
    primary_horizontal: Optional[Measured] = None
    primary_vertical: Optional[Measured] = None
    size_tier: Optional[str] = None           # severity from the screening KB (deg)
    comitance: str
    patterns: List[str] = Field(default_factory=list)
    suspected: List["SuspectedCause"] = Field(default_factory=list)
    icd10: List[str] = Field(default_factory=list)
    referral_tier: Literal["URGENT", "ROUTINE", "MONITOR", "REPEAT", "NORMAL"]
    referral_text: str
    timeframe: str
    draft_values_used: List[str] = Field(default_factory=list)
    # How much of the exam was measured, beside the result: an empty list of
    # patterns from two measured gazes is "not assessed", not "none found".
    positions_measured: int = 0               # gaze cells with a deviation reading, of positions_total
    positions_total: int = 9
    positions_photographed: int = 9           # gaze positions with a photo (the protocol used)
    protocol: str = "nine-gaze"               # nine-gaze / five-gaze / custom N-gaze, from the photos given
    muscles_read: int = 0                     # muscle actions read, of muscles_total
    muscles_total: int = 12
    patterns_note: str = ""                   # shown when patterns is empty
    suspected_note: str = ""                  # shown when suspected is empty


class SuspectedCause(Strict):
    label: str                                # e.g. "Right lateral rectus underaction"
    structure: str                            # muscle / nerve / mechanism
    nerve: Optional[str] = None
    eye: Optional[Eye] = None
    basis: List[str]                          # the findings it rests on
    confidence: Confidence
    status: Literal["SUPPORTED", "POSSIBLE"]


Classification.model_rebuild()


class StepImages(Strict):
    """JPEG data URLs for the step-by-step view."""
    overview: Optional[str] = None            # whole photo, eye boxes and canthi
    strip: Optional[str] = None               # both eyes, every overlay
    zoom_raw: Dict[Eye, str] = Field(default_factory=dict)
    zoom: Dict[Eye, str] = Field(default_factory=dict)


class PhotoResult(Strict):
    observation: PhotoObservation
    images: StepImages


class EyelidClosure(Strict):
    """
    The gap left between the lids with both eyes gently closed, per eye, in mm:
    the widest face-mesh lid gap as a fraction of the closed photo's canthal
    width, times that eye's palpebral fissure width from the straight-ahead
    photo. LOW confidence: face-mesh lids are not validated on closed eyes.
    Measured, not interpreted (no lagophthalmos threshold is applied).
    """
    status: Literal["OK", "NOT_MEASURED"]
    reason: Optional[str] = None              # no_face, no_straight_ahead_photo, no_fissure_width
    gap_mm: Dict[Eye, Measured] = Field(default_factory=dict)
    beyond_error: List[Eye] = Field(default_factory=list)   # eyes whose gap exceeds k × error
    summary: str = ""
    takes: int = 0


class Protrusion(Strict):
    """
    Relative eye protrusion (exophthalmos asymmetry), right minus left, mm:
    from how far each globe moves against its canthi between the
    straight-ahead photo and a photo with the head tilted (chin up), the eyes
    on the light. Only the difference between the eyes is measured (no
    absolute Hertel value). LOW confidence: not validated against an
    exophthalmometer; no clinical threshold is applied.
    """
    status: Literal["OK", "NOT_MEASURED"]
    reason: Optional[str] = None      # no_face, no_straight_ahead_photo, head_not_tilted, no_fissure_width
    source: Optional[str] = None      # the photo it was read from
    difference_mm: Optional[Measured] = None   # + = right eye more prominent
    pitch_change_deg: Optional[Measured] = None
    beyond_error: bool = False
    summary: str = ""


SNAPSHOT_KIND = "beanhealth-photo-exam-snapshot"
SNAPSHOT_VERSION = "1.0.0"


class ExamSnapshot(Strict):
    """
    An exam's measured values, each with its error, for a later before / after
    comparison (exam.photos.compare). No images, no name, no birth date: the
    person keeps it on their own device.
    """
    kind: Literal["beanhealth-photo-exam-snapshot"] = SNAPSHOT_KIND
    snapshot_version: str = SNAPSHOT_VERSION
    taken_at: str                              # ISO 8601, when the exam was analysed
    protocol: str = ""
    referral_tier: str = ""
    headline: str = ""
    values: Dict[str, Measured] = Field(default_factory=dict)   # e.g. cell.primary.horizontal_pd, lids.R
    versions: Dict[str, str] = Field(default_factory=dict)


class EyeStripEye(Strict):
    """Method B, one eye in one photo (photo pixels; R / L = the patient's eye)."""
    found: bool
    iris_centre_px: Optional[Point] = None
    iris_radius_px: Optional[float] = None
    corners_px: Optional[Tuple[Point, Point]] = None      # ends of the eye opening (image-left, image-right)
    corner_hidden: List[Literal["image_left", "image_right"]] = Field(default_factory=list)   # no white beside the iris
    nasal_mm: Optional[Measured] = None                   # iris centre from the corners' midpoint, + toward the nose
    reflex_px: Optional[Point] = None                     # straight-ahead photo only
    reflex_nasal_mm: Optional[float] = None
    reaches_corner: Optional[bool] = None                 # side gazes: True = the iris covers the corner it moves toward; None = not judged


class EyeStripGaze(Strict):
    position: str
    read: bool
    note: Optional[str] = None                            # why the deviation was not read
    deviation_pd: Optional[Measured] = None               # horizontal, + eso / − exo
    method: Optional[Literal["reflex", "iris_position", "reflex_plus_iris_change", "iris_change"]] = None
    eyes: Dict[str, EyeStripEye] = Field(default_factory=dict)


class EyeStripResult(Strict):
    """Method B (exam.photos.eyestrip): the eyes read without a face model. Shown, never referred on."""
    status: Literal["READ", "NOT_READ"]
    reason: Optional[str] = None
    summary: str
    iris_radius_px: Optional[float] = None                # strip pixels, one size for every photo
    gazes: List[EyeStripGaze] = Field(default_factory=list)
    image: Optional[str] = None                           # annotated grid, data URL
    limitations: List[str] = Field(default_factory=list)
    version: str


class PhotoExamResult(Strict):
    photos: List[PhotoResult]                 # every uploaded photo (several per position possible)
    positions: List[PhotoObservation] = Field(default_factory=list)   # averaged per position — what was measured
    layout_note: Optional[str] = None         # how a composite was split / re-oriented
    fixing_eye: FixingEye
    head_posture: Optional[HeadPosture] = None
    eyelid_closure: Optional[EyelidClosure] = None
    protrusion: Optional[Protrusion] = None
    snapshot: Optional[ExamSnapshot] = None    # the measured values alone, to save for a later comparison
    cells: List[CellDerivation]
    excursions: List[GazeExcursion]
    muscle_actions: List[MuscleAction]
    measurements: ExamMeasurements
    engine: EngineResult
    classification: Classification
    hirschberg_pd_per_mm: Measured
    limitations: List[str]
    versions: Dict[str, str]
    eye_strip: Optional[EyeStripResult] = None   # method B, read beside method A
