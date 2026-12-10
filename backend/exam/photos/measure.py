"""
BeanHealth CLR — Nine-photo examination: photos → measurements
==============================================================

Turns the per-photo observations into the ExamMeasurements the rules engine
reads, showing the working for every number.

Deviation (photographic Hirschberg, both eyes in the same photo)
---------------------------------------------------------------
Each eye's reflex sits at kappa when the eye points at the light and moves
opposite to the eye by 1 mm per `ratio` degrees (KB hirschberg_ratio_deg_per_mm).
With n = the reflex's nasal offset from the iris centre (mm), an eye's nasal
(eso-ward) turn from the light is ratio × (κ − n) degrees. The deviation in
any photo is the sum over both eyes; a version (both eyes turning the same
way, as every gaze photo asks) cancels in the sum, so eccentric photos need
no target angle:

    H = ratio × (2κ − n_R − n_L)  deg  → PD = 100 tan H     + = eso, − = exo
    V = ratio × (d_R − d_L)       deg  → PD                  + = right hyper (d = reflex below centre, mm)

The angle is formed first and converted to PD last: converting each eye's
rotation to PD and subtracting would read a 20 PD squint as ~22 PD in a
25° gaze, because PD are not additive.

κ is not known from photos. In the primary photo one eye fixes the light,
so its reflex IS at kappa: the fixing eye is taken as the one whose reflex
sits nearer the population kappa (KB kappa_population_nasal_mm), and both
eyes are assumed to share its kappa (KB interocular_kappa_difference_sd_mm
carries the error of that assumption). Vertical kappa is assumed equal in
both eyes, so V needs no fixing eye.

That holds only when the light is at the camera. When neither eye's reflex
sits within KB kappa_plausible_max_offset_mm of the usual kappa, no eye is
fixing the light — daylight or a lamp to one side, no flash — and taking the
nearer one as κ would turn the light's offset into a deviation (a straight-
eyed patient once read 110 PD this way). Then no deviation is read at all.

Errors (one sigma, PD), added in quadrature — none dropped:
    photo          photo_method_error_pd per photo set used (primary + gaze set
                   for an eccentric horizontal cell: κ comes from primary).
                   Up to three photos per position are averaged first
                   (exam.photos.fuse): a set's error is the per-photo error
                   or the photos' own spread, whichever is larger, over √n
    landmarks      photo_landmark_error_px on the reflex and the iris centre,
                   in mm by each eye's own scale, × ratio
    kappa          interocular_kappa_difference_sd_mm × ratio
    Hirschberg     |value| × relative error of the KB default ratio
Shared parts (Measured.shared): the ratio and kappa terms move every cell
together, and every horizontal cell reads κ from the primary photo, so
those parts cancel when the engine compares two gazes — comitance, A / V
and the Parks steps rest on what differs between photos, not on what they
share. Each cell's own error still carries every term.

Cross-check: a horizontal deviation must also show in where the irises sit
between the eye corners (their combined nasal shift ≈ rotation radius ×
sin H; a version cancels). Off by more than KB photo_orbit_consistency_mm,
a reflex was mislocated and the cell is not read.

Confidence: MODERATE (the KB default Hirschberg ratio is always in use; at
most three photos per gaze); LOW when the photo is small, the head moved, or more
than one bright spot could have been the reflex — LOW never refers.
A gaze photo whose eyes did not reach the gaze (or moved the other way) is
not a reading of that gaze: its cell is INSUFFICIENT_DATA.

Ductions and muscle actions (eyes move, head still — Kang 2022)
---------------------------------------------------------------
Each eye's excursion is its iris centre's movement against its own canthi
from the primary photo, in mm. A duction is the eye's excursion along the
asked direction over its yoke's in the same photo (1 = equal); the error is
photo_excursion_error_mm propagated through the ratio. When the iris edge
could not be traced in either photo of the pair (lid shading, the iris tucked
into a corner — common in exactly these photos), both are read from the
face-mesh iris landmarks instead, with photo_landmark_excursion_error_mm, at
LOW confidence: shown, never referred on. Every muscle's
action is read the same way in its own field of action (horizontal recti
on the horizontal axis, cyclovertical muscles on the vertical), against its
yoke — the photographic counterpart of version grading.

Lids and pupils come from the primary photo; the fissure ratio from the
adducting gaze photo.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple

from exam.kb.derive import derive_yoke_pairs, eye_muscle_id, field_of_action, fellow
from exam.kb.loader import KnowledgeBase
from exam.kb.schema import Eye
from exam.models import (
    PROTOCOL_POSITIONS,
    Confidence,
    DuctionDirection,
    EyeMeasures,
    ExamMeasurements,
    GazeCell,
    GazeGrid,
    Measured,
    TiltMeasurements,
    degrees_to_pd,
)
from exam.photos.models import (
    GAZE_DIRECTION,
    LIDS_CLOSED_POSITION,
    PROTRUSION_POSITION,
    POSTURE_POSITION,
    CellDerivation,
    EyeExcursion,
    EyeKappa,
    FixingEye,
    EyelidClosure,
    Protrusion,
    HeadPosture,
    GazeExcursion,
    MuscleAction,
    PhotoEye,
    PhotoObservation,
)

PHOTO_MEASUREMENT_VERSION = "1.7.0"   # 1.7.0: relative protrusion from a tilted-head photo; 1.6.0: eyelid closure (lid gap × straight-ahead fissure width); 1.5.0: head posture against the straight-ahead photo; 1.4.0: each eye's own kappa from cover photos; 1.3.0: palpebral fissure width; 1.2.0: a reflex reading is ruled out only when clearly worse than the best; 1.1.0: kappa and orbit gates allow k × the photo's pixel error; reflex choice spread
EYES = ("R", "L")

# Which gaze photo reads which duction, per eye (the same map as the live exam's).
DUCTION_GAZE: Dict[str, Dict[DuctionDirection, str]] = {
    "R": {"abduction": "right", "adduction": "left", "elevation": "up", "depression": "down"},
    "L": {"abduction": "left", "adduction": "right", "elevation": "up", "depression": "down"},
}
ADDUCTING_GAZE = {"R": "left", "L": "right"}


class PhotoKB:
    """The KB values the photo measurement reads, looked up once."""

    def __init__(self, kb: KnowledgeBase):
        def v(entry_id: str) -> float:
            value = kb.scalar(entry_id).value
            if value is None:
                raise ValueError(f"KB entry {entry_id!r} has no value; the photo exam needs it")
            return float(value)
        self.deg_per_mm = v("hirschberg_ratio_deg_per_mm")
        self.ratio = degrees_to_pd(self.deg_per_mm)                         # PD per mm near zero
        self.ratio_sd = v("hirschberg_ratio_default_sd_pd_per_mm")
        self.photo_pd = v("photo_method_error_pd")
        self.landmark_px = v("photo_landmark_error_px")
        self.kappa_sd_mm = v("interocular_kappa_difference_sd_mm")
        self.kappa_pop_mm = v("kappa_population_nasal_mm")
        self.kappa_max_mm = v("kappa_plausible_max_offset_mm")
        self.orbit_tolerance_mm = v("photo_orbit_consistency_mm")
        self.landmark_excursion_mm = v("photo_landmark_excursion_error_mm")
        self.excursion_mm = v("photo_excursion_error_mm")
        self.rotation_radius_mm = v("globe_limbus_rotation_radius_mm")
        self.head_still_deg = v("photo_head_still_tolerance_deg")
        self.min_excursion_mm = v("photo_min_excursion_mm")
        self.lid_mm = v("photo_lid_error_mm")
        self.head_pose_deg = v("head_pose_excursion_error_deg")
        self.iris_mm = v("iris_diameter_mm")
        self.k = v("decision_margin_k")
        self.limit = kb.threshold("duction_limit_fraction").value
        self.kb = kb

    @property
    def ratio_rel(self) -> float:
        return self.ratio_sd / self.ratio


def _pd_per_deg(deg: float) -> float:
    """d(PD)/d(degrees) at an angle: PD = 100 tan θ."""
    return 100.0 * math.radians(1.0) / math.cos(math.radians(deg)) ** 2


def _ok(o: Optional[PhotoObservation]) -> bool:
    return o is not None and o.status == "OK"


def _loc_mm(e: PhotoEye, kb: PhotoKB) -> float:
    """One eye's reflex-to-centre localisation error, mm (reflex and centre each landmark_px)."""
    return math.sqrt(2.0) * kb.landmark_px * float(e.mm_per_px)        # type: ignore[arg-type]


def _orbit_error_mm(eR: PhotoEye, eL: PhotoEye, kb_landmark_px: float) -> float:
    """
    The orbit cross-check's pixel error on this photo, mm: the two limbus
    centres' localisation (KB photo_landmark_error_px at each eye's scale).
    The KB tolerance covers canthal asymmetry and the ratio's uncertainty, but
    was set on a sharp photo; this part grows as the iris gets fewer pixels.
    """
    return kb_landmark_px * math.hypot(float(eR.mm_per_px), float(eL.mm_per_px))  # type: ignore[arg-type]


def _orbit_gate_mm(eR: PhotoEye, eL: PhotoEye, kb: PhotoKB) -> float:
    """How far the reflexes' deviation may miss the irises' position before it is not read."""
    return kb.orbit_tolerance_mm + kb.k * _orbit_error_mm(eR, eL, kb.landmark_px)


def head_change_deg(o: PhotoObservation, primary: PhotoObservation) -> Optional[float]:
    if o.head_pose is None or primary.head_pose is None:
        return None
    return max(abs(o.head_pose.yaw_deg - primary.head_pose.yaw_deg),
               abs(o.head_pose.pitch_deg - primary.head_pose.pitch_deg))


# ─────────────────────────────────────────────────────────────
# Fixing eye and kappa
# ─────────────────────────────────────────────────────────────

def fixing_eye(primary: Optional[PhotoObservation], kb: PhotoKB) -> FixingEye:
    if not _ok(primary):
        return FixingEye(detail="no usable primary photo")
    n = {e: primary.eyes[e].reflex_nasal_mm for e in EYES}             # type: ignore[union-attr]
    if any(v is None for v in n.values()):
        return FixingEye(detail="the primary photo has no reflex in both eyes")
    d = {e: float(primary.eyes[e].reflex_down_mm or 0.0) for e in EYES}  # type: ignore[union-attr]
    # Distance of each eye's reflex from where kappa puts a fixing eye's reflex
    # (KB kappa_population_nasal_mm across, the limbus centre vertically).
    off = {e: math.hypot(n[e] - kb.kappa_pop_mm, d[e]) for e in EYES}  # type: ignore[operator]
    eye = min(EYES, key=lambda e: off[e])
    other = fellow(eye)
    # Refused only when the offset is clearly past the bound: by more than k ×
    # its own localisation error, which on a low-resolution photo (≈0.7 mm a
    # pixel) is as large as the bound itself.
    allow = kb.k * _loc_mm(primary.eyes[eye], kb)                     # type: ignore[index]
    if off[eye] > kb.kappa_max_mm + allow:
        return FixingEye(refusal="light_not_at_camera", detail=_light_detail(primary, n, off, kb, allow))  # type: ignore[arg-type]
    return FixingEye(eye=eye, kappa_mm=n[eye],                          # type: ignore[arg-type]
                     detail=(f"{'Right' if eye == 'R' else 'Left'} eye taken as fixing: its reflex sits "
                             f"{n[eye]:+.2f} mm nasal, {off[eye]:.2f} mm from where the usual kappa "
                             f"({kb.kappa_pop_mm:+.1f} mm nasal) puts it (at most {kb.kappa_max_mm:.1f} mm, "
                             f"+{allow:.1f} mm for this photo's pixel error); the "
                             f"{'left' if eye == 'R' else 'right'} eye's sits {n[other]:+.2f} mm nasal."))


def _light_detail(primary: PhotoObservation, n: Dict[str, float], off: Dict[str, float], kb: PhotoKB,
                  allow: float = 0.0) -> str:
    """Why no eye could be taken as fixing, in words."""
    base = (f"Neither eye's light reflex is where a fixing eye's would be: the right eye's sits {off['R']:.1f} mm "
            f"and the left eye's {off['L']:.1f} mm from it (at most {kb.kappa_max_mm:.1f} mm, "
            f"+{allow:.1f} mm for this photo's pixel error). ")
    # In the head's frame the right eye's nasal is +x and the left eye's −x, so a
    # shift to the same side of the face reads as nasal in one eye, temporal in the other.
    if n["R"] * n["L"] < 0 and min(abs(n["R"]), abs(n["L"])) > kb.kappa_max_mm:
        side = "right" if n["R"] < 0 else "left"
        return base + (f"Both reflexes sit toward the patient's {side}: the light was to one side of the camera "
                       "(daylight or a lamp, no flash). Retake the straight-ahead photo with the flash or torch on, "
                       "in a dim room, the patient looking at the light.")
    return base + ("The light was not at the camera, or the patient was not looking at it. Retake the "
                   "straight-ahead photo with the flash or torch on, the patient looking at the light.")


# ─────────────────────────────────────────────────────────────
# Monocular fixation: each eye's own kappa
# ─────────────────────────────────────────────────────────────

def eye_kappa(o: Optional[PhotoObservation], eye: Eye, kb: PhotoKB) -> EyeKappa:
    """
    One eye's kappa from the photo with its fellow covered: the open eye is
    looking at the light, so its reflex sits at its own kappa. Its error is
    one photo's reading error (the KB per-photo error, in mm by the ratio —
    a single eye's reading, so fixation error does not cancel) with the
    landmark localisation, both over √takes, never below the photos' spread.
    """
    pos = f"cover_{fellow(eye)}"
    if o is None:
        return EyeKappa(eye=eye, position=pos, status="NOT_MEASURED", reason="not_uploaded")
    if not _ok(o):
        return EyeKappa(eye=eye, position=pos, status="NOT_MEASURED", reason=f"photo_refused:{o.refusal}")
    e = o.eyes.get(eye)                                                   # type: ignore[call-overload]
    if e is None or e.reflex_nasal_mm is None or e.reflex_down_mm is None:
        ambiguous = e is not None and bool(e.reflex_hypotheses)
        return EyeKappa(eye=eye, position=pos, status="NOT_MEASURED",
                        reason="ambiguous_reflex" if ambiguous else "no_reflex")
    for flag, reason in (("small_iris", "small_iris"), (f"ambiguous_reflex_{eye}", "ambiguous_reflex")):
        if flag in o.flags:
            return EyeKappa(eye=eye, position=pos, status="NOT_MEASURED", reason=reason)
    nasal, down = float(e.reflex_nasal_mm), float(e.reflex_down_mm)
    # The open eye must be looking at the light: its reflex where a kappa can
    # be, the same bound (and pixel allowance) as the primary fixing eye's.
    allow = kb.k * _loc_mm(e, kb)
    if math.hypot(nasal - kb.kappa_pop_mm, down) > kb.kappa_max_mm + allow:
        return EyeKappa(eye=eye, position=pos, status="NOT_MEASURED", reason="not_fixating_light", takes=o.takes)
    n = max(o.takes, 1)
    sc = o.scatter_mm
    loc = _loc_mm(e, kb) / math.sqrt(n)
    one_photo_mm = kb.photo_pd / kb.ratio
    err_n = math.hypot(_set_error(one_photo_mm, sc.get(f"reflex_n_{eye}", 0.0), n), loc)
    err_d = math.hypot(_set_error(one_photo_mm, sc.get(f"reflex_d_{eye}", 0.0), n), loc)
    return EyeKappa(eye=eye, position=pos, status="OK", takes=n,
                    nasal_mm=Measured(value=nasal, error=err_n, confidence="MODERATE"),
                    down_mm=Measured(value=down, error=err_d, confidence="MODERATE"))


def _combine_with_prior(measured: float, err: float, prior_sd: float, k: float) -> Tuple[float, float, bool]:
    """
    The interocular kappa difference from its measurement and the KB prior
    (0 ± interocular SD): their inverse-variance mean, which is never less
    precise than either. When the measurement is further from 0 than k × the
    two errors combined, this patient's kappas differ beyond the population
    spread: the measurement alone is used. Returns (value, error, prior_overruled).
    """
    if abs(measured) > k * math.hypot(prior_sd, err):
        return measured, err, True
    w = prior_sd ** 2 / (prior_sd ** 2 + err ** 2)
    return w * measured, prior_sd * err / math.hypot(prior_sd, err), False


def with_eye_kappas(fix: FixingEye, photos: Dict[str, PhotoObservation], kb: PhotoKB) -> FixingEye:
    """The fixing eye with each eye's own kappa (cover photos) and the difference every cell uses."""
    kappas = {e: eye_kappa(photos.get(f"cover_{fellow(e)}"), e, kb) for e in EYES}
    if not any(f"cover_{e}" in photos for e in EYES):
        return fix
    upd: Dict[str, object] = {"eye_kappa": kappas}
    prior = kb.kappa_sd_mm
    ok = all(kappas[e].status == "OK" for e in EYES)
    if fix.eye is None or not ok:
        missing = [f"{'right' if e == 'R' else 'left'} eye ({kappas[e].reason})" for e in EYES
                   if kappas[e].status != "OK"]
        why = (f"no kappa for the {', '.join(missing)}" if missing else "no fixing eye in the straight-ahead photo")
        upd["kappa_difference_detail"] = (f"Kappa assumed equal in both eyes (0 ± {prior:.2f} mm): {why}. "
                                          "Both cover photos, each with the open eye looking at the light, "
                                          "measure it.")
        return fix.model_copy(update=upd)
    F, D = fix.eye, fellow(fix.eye)
    kF, kD = kappas[F].nasal_mm, kappas[D].nasal_mm                        # type: ignore[index]
    dR, dL = kappas["R"].down_mm, kappas["L"].down_mm
    h_meas, h_err = kD.value - kF.value, math.hypot(kD.error, kF.error)    # type: ignore[union-attr]
    v_meas, v_err = dR.value - dL.value, math.hypot(dR.error, dL.error)    # type: ignore[union-attr]
    h, h_e, h_over = _combine_with_prior(h_meas, h_err, prior, kb.k)
    v, v_e, v_over = _combine_with_prior(v_meas, v_err, prior, kb.k)
    upd["kappa_difference_h"] = Measured(value=h, error=h_e, confidence="MODERATE")
    upd["kappa_difference_v"] = Measured(value=v, error=v_e, confidence="MODERATE")

    def said(name: str, meas: float, err: float, val: float, val_err: float, over: bool) -> str:
        if over:
            return (f"{name} {meas:+.2f} ± {err:.2f} mm — further from equal than the population spread "
                    f"({prior:.2f} mm) allows, so the measurement is used alone")
        return (f"{name} {meas:+.2f} ± {err:.2f} mm measured, {val:+.2f} ± {val_err:.2f} mm combined with the "
                f"population spread (0 ± {prior:.2f} mm)")

    eye_word = {"R": "right", "L": "left"}
    upd["kappa_difference_detail"] = (
        f"Kappa measured in each eye with the other covered: right {kappas['R'].nasal_mm.value:+.2f} mm nasal, "  # type: ignore[union-attr]
        f"left {kappas['L'].nasal_mm.value:+.2f} mm nasal. "                                                     # type: ignore[union-attr]
        + said(f"Horizontal difference ({eye_word[D]} − {eye_word[F]})", h_meas, h_err, h, h_e, h_over) + "; "
        + said("vertical difference (right − left)", v_meas, v_err, v, v_e, v_over) + ".")
    return fix.model_copy(update=upd)


# ─────────────────────────────────────────────────────────────
# Head posture
# ─────────────────────────────────────────────────────────────

def head_posture(photos: Dict[str, PhotoObservation], kb: PhotoKB) -> Optional[HeadPosture]:
    """The head-posture photo's yaw, roll and pitch minus the straight-ahead photo's, ± the KB head-rotation error."""
    o = photos.get(POSTURE_POSITION)
    if o is None:
        return None
    primary = photos.get("primary")
    if o.head_pose is None:
        return HeadPosture(status="NOT_MEASURED", reason="no_face",
                           summary="Head posture not measured: no face was found in the head-posture photo.")
    if primary is None or primary.head_pose is None:
        return HeadPosture(status="NOT_MEASURED", reason="no_straight_ahead_photo",
                           summary="Head posture not measured: it is read against the straight-ahead photo, "
                                   "which has no face reading.")
    err = kb.head_pose_deg
    parts = {
        "face_turn": o.head_pose.yaw_deg - primary.head_pose.yaw_deg,
        "head_tilt": o.head_pose.roll_deg - primary.head_pose.roll_deg,
        "chin": o.head_pose.pitch_deg - primary.head_pose.pitch_deg,
    }
    m = {k: Measured(value=v, error=err, confidence="MODERATE") for k, v in parts.items()}
    beyond = [k for k, v in parts.items() if abs(v) > kb.k * err]

    def words(k: str, v: float) -> str:
        a = f"{abs(v):.0f}° ± {err:.1f}°"
        if k == "face_turn":
            return f"face turned {a} to the patient's {'right' if v > 0 else 'left'}"
        if k == "head_tilt":
            return f"head tilted {a} toward the {'right' if v > 0 else 'left'} shoulder"
        return f"chin {'up' if v > 0 else 'down'} {a}"

    found = [words(k, parts[k]) for k in beyond]
    summary = ("Head posture, against the straight-ahead photo: " + "; ".join(found) + "." if found else
               f"Head posture within measurement error of the straight-ahead photo (±{kb.k * err:.0f}° on each axis).")
    return HeadPosture(status="OK", face_turn_deg=m["face_turn"], head_tilt_deg=m["head_tilt"], chin_deg=m["chin"],
                       beyond_error=beyond, summary=summary, takes=max(o.takes, 1))


def eyelid_closure(photos: Dict[str, PhotoObservation], kb: PhotoKB) -> Optional[EyelidClosure]:
    """
    Gap between the lids with the eyes gently closed, per eye: the closed
    photo's lid-gap fraction × that eye's fissure width in the straight-ahead
    photo. Error: the lid landmark error (KB photo_lid_error_mm) with the
    fissure width's error scaled by the fraction. LOW confidence.
    """
    o = photos.get(LIDS_CLOSED_POSITION)
    if o is None:
        return None
    if not o.eyes:
        return EyelidClosure(status="NOT_MEASURED", reason="no_face",
                             summary="Eyelid closure not measured: no face was found in the eyes-closed photo.")
    primary = photos.get("primary")
    if not _ok(primary):
        return EyelidClosure(status="NOT_MEASURED", reason="no_straight_ahead_photo",
                             summary="Eyelid closure not measured: its scale is the eye's width in the "
                                     "straight-ahead photo, which could not be read.")
    gaps: Dict[str, Measured] = {}
    for e in EYES:
        ratio = o.eyes[e].lid_gap_ratio if e in o.eyes else None                 # type: ignore[union-attr]
        width = fissure_width(primary.eyes[e], kb) if e in primary.eyes else None  # type: ignore[union-attr]
        if ratio is None or width is None:
            continue
        err = math.hypot(kb.lid_mm, ratio * width.error)
        gaps[e] = Measured(value=ratio * width.value, error=err, confidence="LOW")
    if not gaps:
        return EyelidClosure(status="NOT_MEASURED", reason="no_fissure_width",
                             summary="Eyelid closure not measured: the eye corners could not be read.")
    beyond = [e for e, g in gaps.items() if g.value > kb.k * g.error]
    name = {"R": "right", "L": "left"}
    parts = [f"{name[e]} eye: gap {g.value:.1f} ± {g.error:.1f} mm" if e in beyond
             else f"{name[e]} eye: closed within measurement error (±{kb.k * g.error:.1f} mm)"
             for e, g in gaps.items()]
    return EyelidClosure(status="OK", gap_mm=gaps, beyond_error=beyond,             # type: ignore[arg-type]
                         summary="Eyes gently closed — " + "; ".join(parts) + ".", takes=max(o.takes, 1))


def _below_canthi_mm(eye: PhotoEye, ref_width_mm: float) -> Optional[float]:
    """Iris centre's distance below the canthus-to-canthus line, mm (scaled by the eye's straight-ahead width)."""
    (ax, ay), (bx, by) = eye.canthi_px
    w = math.hypot(bx - ax, by - ay)
    c = eye.iris_centre_px or eye.landmark_centre_px
    if w <= 0 or c is None:
        return None
    mx, my = (ax + bx) / 2.0, (ay + by) / 2.0
    # Unit normal to the canthal line, pointing down the image.
    nx, ny = -(by - ay) / w, (bx - ax) / w
    return ((c[0] - mx) * nx + (c[1] - my) * ny) * ref_width_mm / w


def protrusion(photos: Dict[str, PhotoObservation], kb: PhotoKB) -> Optional[Protrusion]:
    """
    Relative protrusion R − L from a tilted-head photo (protrusion_view, else a
    chin-up head turn). With the eyes on the light each iris centre projects
    its globe centre, so with y0 / y the iris centre below the canthal line in
    the straight-ahead / tilted photo and Δθ the chin-up pitch change:
        (d_R − d_L) = [(y0_R − y0_L)·cos Δθ − (y_R − y_L)] / sin Δθ
    Error: canthus and iris-centre landmark error in all four readings, the
    fissure-width scale, and the pitch error (propagated numerically).
    """
    o = photos.get(PROTRUSION_POSITION)
    source = PROTRUSION_POSITION
    if o is None:
        turned = photos.get("down")
        if turned is not None and "from_head_turn" in turned.flags:
            o, source = turned, "head_turn_up"
        elif photos.get("head_turn_up") is not None:
            o, source = photos["head_turn_up"], "head_turn_up"
    if o is None:
        return None
    primary = photos.get("primary")
    if not o.eyes or o.head_pose is None:
        return Protrusion(status="NOT_MEASURED", reason="no_face", source=source,
                          summary="Protrusion not measured: no face was found in the tilted-head photo.")
    if not _ok(primary) or primary.head_pose is None:                       # type: ignore[union-attr]
        return Protrusion(status="NOT_MEASURED", reason="no_straight_ahead_photo", source=source,
                          summary="Protrusion not measured: it is read against the straight-ahead photo, "
                                  "which could not be read.")
    dtheta = o.head_pose.pitch_deg - primary.head_pose.pitch_deg            # type: ignore[union-attr]
    pitch = Measured(value=dtheta, error=kb.head_pose_deg, confidence="MODERATE")
    if abs(dtheta) <= kb.k * kb.head_pose_deg:
        return Protrusion(status="NOT_MEASURED", reason="head_not_tilted", source=source, pitch_change_deg=pitch,
                          summary=(f"Protrusion not measured: the head tilted {dtheta:+.0f}° against the "
                                   f"straight-ahead photo, within {kb.k:g} × its ±{kb.head_pose_deg:.1f}° error. "
                                   "Tilt the head back further, eyes on the light."))
    widths = {e: fissure_width(primary.eyes[e], kb) for e in EYES if e in primary.eyes}  # type: ignore[union-attr]
    if any(widths.get(e) is None for e in EYES) or any(e not in o.eyes for e in EYES):
        return Protrusion(status="NOT_MEASURED", reason="no_fissure_width", source=source, pitch_change_deg=pitch,
                          summary="Protrusion not measured: the eye corners could not be read in both photos.")
    y0 = {e: _below_canthi_mm(primary.eyes[e], widths[e].value) for e in EYES}  # type: ignore[union-attr]
    y1 = {e: _below_canthi_mm(o.eyes[e], widths[e].value) for e in EYES}        # type: ignore[union-attr]
    if any(v is None for v in (*y0.values(), *y1.values())):
        return Protrusion(status="NOT_MEASURED", reason="no_fissure_width", source=source, pitch_change_deg=pitch,
                          summary="Protrusion not measured: an iris centre could not be placed.")

    def diff(theta_deg: float) -> float:
        t = math.radians(theta_deg)
        return ((y0["R"] - y0["L"]) * math.cos(t) - (y1["R"] - y1["L"])) / math.sin(t)  # type: ignore[operator]

    value = diff(dtheta)
    s = abs(math.sin(math.radians(dtheta)))
    c = math.cos(math.radians(dtheta))

    def px_mm(obs: PhotoObservation, e: str) -> float:
        (ax, ay), (bx, by) = obs.eyes[e].canthi_px                       # type: ignore[index]
        return widths[e].value / max(math.hypot(bx - ax, by - ay), 1e-6)  # type: ignore[union-attr]

    # Each reading: the canthal line (two canthi) and the iris centre, each landmark_px.
    e_y0 = [math.sqrt(1.5) * kb.landmark_px * px_mm(primary, e) for e in EYES]   # type: ignore[arg-type]
    e_y1 = [math.sqrt(1.5) * kb.landmark_px * px_mm(o, e) for e in EYES]
    landmark = math.sqrt(c * c * sum(v * v for v in e_y0) + sum(v * v for v in e_y1)) / s
    tilt = abs(diff(dtheta + kb.head_pose_deg) - diff(dtheta - kb.head_pose_deg)) / 2.0
    scale = abs(value) * max(widths[e].error / widths[e].value for e in EYES)  # type: ignore[union-attr]
    err = math.sqrt(landmark ** 2 + tilt ** 2 + scale ** 2)
    m = Measured(value=value, error=err, confidence="LOW")
    beyond = abs(value) > kb.k * err
    side = "right" if value > 0 else "left"
    summary = (f"The {side} eye sits {abs(value):.1f} ± {err:.1f} mm further forward than the other "
               f"(head tilted {dtheta:+.0f}°; relative only, LOW confidence)." if beyond else
               f"No protrusion difference between the eyes beyond {kb.k:g} × its error "
               f"(R − L {value:+.1f} ± {err:.1f} mm, head tilted {dtheta:+.0f}°).")
    return Protrusion(status="OK", source=source, difference_mm=m, pitch_change_deg=pitch,
                      beyond_error=beyond, summary=summary)


# ─────────────────────────────────────────────────────────────
# Deviation cells
# ─────────────────────────────────────────────────────────────

def _confidence(o: PhotoObservation, primary: PhotoObservation, kb: PhotoKB) -> Tuple[Confidence, List[str]]:
    reasons = ["kb_default_hirschberg"]
    low = []
    if "small_iris" in o.flags or "small_iris" in primary.flags:
        low.append("small_iris")
    # Every cell reads κ from the primary photo, so an ambiguous primary reflex touches them all.
    if any(f.startswith("ambiguous_reflex") for f in (*o.flags, *primary.flags)):
        low.append("ambiguous_reflex")
    change = head_change_deg(o, primary) if o.position != "primary" else 0.0
    if change is not None and change > kb.head_still_deg:
        low.append("head_moved")
    return ("LOW" if low else "MODERATE"), reasons + low


def cell(o: Optional[PhotoObservation], primary: Optional[PhotoObservation], fix: FixingEye,
         kb: PhotoKB, position: str, choice_pd: Tuple[float, float] = (0.0, 0.0),
         orbit_gate: bool = True) -> CellDerivation:
    """
    One gaze cell. choice_pd: how far (H, V PD) the reading moves across the
    reflex readings the iris position allowed (resolve_reflexes) — an error
    term of its own, so a resolved ambiguity never reads more precise than it is.
    """
    if not _ok(o):
        reason = "not_uploaded" if o is None else f"photo_refused:{o.refusal}"
        return CellDerivation(position=position, status="INSUFFICIENT_DATA", reason=reason)
    assert o is not None
    for flag in ("gaze_opposite_to_label", "gaze_not_reached"):
        # Eyes that did not move to the gaze measured another position, not this one.
        if flag in o.flags:
            return CellDerivation(position=position, status="INSUFFICIENT_DATA", reason=flag)
    if not _ok(primary) or fix.kappa_mm is None:
        return CellDerivation(position=position, status="INSUFFICIENT_DATA",
                              reason=fix.refusal or "primary_not_measured")
    assert primary is not None
    eR, eL = o.eyes["R"], o.eyes["L"]
    if eR.reflex_nasal_mm is None or eL.reflex_nasal_mm is None:
        ambiguous = any(e.reflex_hypotheses for e in (eR, eL))
        return CellDerivation(position=position, status="INSUFFICIENT_DATA",
                              reason="ambiguous_reflex" if ambiguous else "no_reflex")
    nR, nL = eR.reflex_nasal_mm, eL.reflex_nasal_mm
    dR, dL = float(eR.reflex_down_mm), float(eL.reflex_down_mm)        # type: ignore[arg-type]
    kappa = fix.kappa_mm
    # The two eyes' kappa differ by Δκ (cover photos), else 0 ± the KB interocular SD.
    dk_h, dk_v = fix.kappa_difference_h, fix.kappa_difference_v
    dkh, dkv = (dk_h.value if dk_h else 0.0), (dk_v.value if dk_v else 0.0)
    sd_h = dk_h.error if dk_h else kb.kappa_sd_mm
    sd_v = dk_v.error if dk_v else kb.kappa_sd_mm
    kappa_key = "kappa_difference" if dk_h else "kappa_assumption"
    h_mm = 2.0 * kappa + dkh - nR - nL
    v_mm = dR - dL - dkv
    # The KB ratio is linear in degrees (deg/mm); the deviation's angle converts
    # to PD at the end (PD = 100 tan θ), so a large version does not inflate it.
    h_deg, v_deg = kb.deg_per_mm * h_mm, kb.deg_per_mm * v_mm
    h, v = degrees_to_pd(h_deg), degrees_to_pd(v_deg)

    # Cross-check: a horizontal deviation also moves the irises between the eye
    # corners. A version cancels in the two eyes' combined nasal shift, so it
    # should be ≈ rotation radius × sin(deviation) plus a small anatomical
    # offset. Far off means a reflex was mislocated (a glint, a second light).
    if eR.in_orbit_right_mm is None or eL.in_orbit_right_mm is None:
        return CellDerivation(position=position, status="INSUFFICIENT_DATA", reason="orbit_check_unavailable")
    # Nasal is toward the patient's left for the right eye, toward their right for the left eye.
    orbit = float(eL.in_orbit_right_mm) - float(eR.in_orbit_right_mm)
    expected = kb.rotation_radius_mm * math.sin(math.radians(h_deg))
    if orbit_gate and abs(orbit - expected) > _orbit_gate_mm(eR, eL, kb):
        return CellDerivation(position=position, status="INSUFFICIENT_DATA",
                              reason="reflex_disagrees_with_iris_position", n_right_mm=nR, n_left_mm=nL,
                              kappa_mm=kappa, horizontal_mm=h_mm, orbit_nasal_mm=orbit, orbit_expected_mm=expected)
    slope_h, slope_v = _pd_per_deg(h_deg) * kb.deg_per_mm, _pd_per_deg(v_deg) * kb.deg_per_mm   # PD per mm here

    # Several photos of a position were averaged (exam.photos.fuse): the
    # per-photo parts of the error fall by √n, but never below the spread
    # the photos themselves show.
    n_o, n_p = max(o.takes, 1), max(primary.takes, 1)
    sc_o, sc_p = o.scatter_mm, primary.scatter_mm
    loc_R, loc_L = _loc_mm(eR, kb), _loc_mm(eL, kb)
    is_primary = position == "primary"
    fix_loc = _loc_mm(primary.eyes[fix.eye], kb)                       # type: ignore[index]
    # κ is the fixing eye's primary reading: in the primary cell it cancels that eye's own term.
    if is_primary:
        h_loc_mm = math.hypot(loc_R, loc_L) / math.sqrt(n_o)
        primary_part = photo_h = _set_error(kb.photo_pd, slope_h * sc_o.get("reflex_diff_h", 0.0), n_o)
    else:
        h_loc_mm = math.sqrt(4 * fix_loc ** 2 / n_p + (loc_R ** 2 + loc_L ** 2) / n_o)
        primary_part = _set_error(kb.photo_pd, slope_h * 2.0 * sc_p.get(f"reflex_n_{fix.eye}", 0.0), n_p)
        photo_h = math.hypot(_set_error(kb.photo_pd, slope_h * sc_o.get("reflex_sum_h", 0.0), n_o), primary_part)
    terms_h = {
        "photo": photo_h,
        "landmarks": slope_h * h_loc_mm,
        kappa_key: slope_h * sd_h,
        "hirschberg_ratio": slope_h * abs(h_mm) * kb.ratio_rel,
    }
    terms_v = {
        "photo": _set_error(kb.photo_pd, slope_v * sc_o.get("reflex_diff_v", 0.0), n_o),
        "landmarks": slope_v * math.hypot(loc_R, loc_L) / math.sqrt(n_o),
        "kappa_assumption" if dk_v is None else "kappa_difference": slope_v * sd_v,
        "hirschberg_ratio": slope_v * abs(v_mm) * kb.ratio_rel,
    }
    # A resolved reflex ambiguity: κ chosen among primary readings (every
    # horizontal cell reads it), and this photo's own choice.
    kappa_choice = 0.0 if is_primary else slope_h * 2.0 * fix.kappa_choice_mm
    if kappa_choice > 0 or choice_pd[0] > 0:
        terms_h["reflex_choice"] = math.hypot(kappa_choice, choice_pd[0])
    if choice_pd[1] > 0:
        terms_v["reflex_choice"] = choice_pd[1]
    conf, reasons = _confidence(o, primary, kb)
    err_h = math.sqrt(sum(t ** 2 for t in terms_h.values()))
    err_v = math.sqrt(sum(t ** 2 for t in terms_v.values()))
    # Error parts every cell shares (signed): the ratio scales all cells alike,
    # the kappa assumption shifts all alike, and every horizontal cell reads κ
    # from the primary photo (its photo error and the fixing eye's landmarks).
    shared_h = {
        "hirschberg_ratio": math.copysign(terms_h["hirschberg_ratio"], h_mm),
        "kappa_assumption": math.hypot(terms_h[kappa_key], kappa_choice),
        "primary_photo": primary_part,
        "primary_fixing_eye_landmarks": slope_h * (1.0 if is_primary else 2.0) * fix_loc / math.sqrt(n_p),
    }
    shared_v = {
        "hirschberg_ratio_v": math.copysign(terms_v["hirschberg_ratio"], v_mm),
        "kappa_assumption_v": slope_v * sd_v,
    }
    return CellDerivation(
        position=position, status="OK", n_right_mm=nR, n_left_mm=nL, d_right_mm=dR, d_left_mm=dL,
        kappa_mm=kappa, kappa_difference_mm=dkh, kappa_difference_v_mm=dkv, horizontal_mm=h_mm, vertical_mm=v_mm,
        horizontal_pd=Measured(value=h, error=err_h, confidence=conf, shared=shared_h),
        vertical_pd=Measured(value=v, error=err_v, confidence=conf, shared=shared_v),
        error_terms_pd={k: round(t, 3) for k, t in terms_h.items()},
        confidence=conf, confidence_reasons=reasons, orbit_nasal_mm=orbit, orbit_expected_mm=expected,
        takes=n_o, primary_takes=n_p,
    )


# ─────────────────────────────────────────────────────────────
# Ambiguous reflexes: keep the readings the iris position agrees with
# ─────────────────────────────────────────────────────────────

def _readings(e: PhotoEye) -> List[Tuple[float, float, Optional[int]]]:
    """(nasal, down, light arrangement) an eye's reflex could be; arrangement None = fits any."""
    if e.reflex_nasal_mm is not None and e.reflex_down_mm is not None:
        return [(float(e.reflex_nasal_mm), float(e.reflex_down_mm), None)]
    return [(h.nasal_mm, h.down_mm, h.config) for h in e.reflex_hypotheses]


def _hypothetical(o: PhotoObservation) -> bool:
    return _ok(o) and any(o.eyes[e].reflex_nasal_mm is None and o.eyes[e].reflex_hypotheses
                          for e in EYES if e in o.eyes)


def _combos(o: PhotoObservation) -> List[PhotoObservation]:
    """Copies of the photo with one reading per eye, both from the same arrangement of the lights."""
    out = []
    for (nR, dR, cR), (nL, dL, cL) in itertools.product(_readings(o.eyes["R"]), _readings(o.eyes["L"])):
        if cR is not None and cL is not None and cR != cL:
            continue                   # each eye read under a different arrangement of the lights
        eyes = {"R": o.eyes["R"].model_copy(update={"reflex_nasal_mm": nR, "reflex_down_mm": dR}),
                "L": o.eyes["L"].model_copy(update={"reflex_nasal_mm": nL, "reflex_down_mm": dL})}
        out.append(o.model_copy(update={"eyes": eyes}))
    return out


def _agree(cells: List[CellDerivation], axis: str) -> bool:
    """The readings agree on direction: none points the other way by more than its own error."""
    vals = [getattr(c, axis) for c in cells]
    best = vals[0]
    return all(not (v.value * best.value < 0 and abs(v.value) > v.error and abs(best.value) > best.error)
               for v in vals)


def _spread(cells: List[CellDerivation], axis: str) -> float:
    vals = [getattr(c, axis).value for c in cells]
    return max(abs(v - vals[0]) for v in vals)


def _orbit_miss(c: CellDerivation) -> float:
    return abs(float(c.orbit_nasal_mm) - float(c.orbit_expected_mm))      # type: ignore[arg-type]


def _plausible(cands: List[Tuple[float, ...]], gate_mm: float) -> List[Tuple[float, ...]]:
    """
    The readings the iris position cannot tell apart from the best one. The
    best must pass the orbit gate itself; another is ruled out only when it
    misses the irises by more than the gate's own width beyond the best —
    passing or just failing the gate is not by itself evidence between them.
    """
    cands = sorted(cands, key=lambda k: k[0])
    if not cands or cands[0][0] > gate_mm:
        return []
    return [k for k in cands if k[0] <= cands[0][0] + gate_mm]


def resolve_primary(primary: Optional[PhotoObservation], kb: PhotoKB
                    ) -> Tuple[Optional[PhotoObservation], FixingEye, Tuple[float, float]]:
    """
    The primary photo with one reflex reading per eye, and its fixing eye.

    When the spots fit more than one light model, every combination is read
    and only those the iris position agrees with (and that leave a fixing eye
    at kappa) are kept. They must agree on the direction of the deviation;
    the one the iris position fits best is used, and how far the others move
    κ is carried as an error term (kappa_choice_mm), and how far they move the
    primary reading itself as the third value (H, V PD). Otherwise nothing is read.
    """
    if primary is None or not _hypothetical(primary):
        return primary, fixing_eye(primary, kb), (0.0, 0.0)
    cands = []
    for c in _combos(primary):
        fx = fixing_eye(c, kb)
        if fx.kappa_mm is None:
            continue
        derived = cell(c, c, fx, kb, "primary", orbit_gate=False)
        if derived.status == "OK":
            cands.append((_orbit_miss(derived), c, fx, derived))
    kept = _plausible(cands, _orbit_gate_mm(primary.eyes["R"], primary.eyes["L"], kb))   # type: ignore[arg-type]
    if not kept:
        return primary, FixingEye(refusal="ambiguous_reflex", detail=(
            "More than one bright spot on the cornea (two lights, or a light and a reflection), and no reading of "
            "them agrees with where the irises sit. Retake the straight-ahead photo with one light at the camera.")), \
            (0.0, 0.0)
    derived = [k[3] for k in kept]
    if not (_agree(derived, "horizontal_pd") and _agree(derived, "vertical_pd")):
        return primary, FixingEye(refusal="ambiguous_reflex", detail=(
            f"More than one bright spot on the cornea, and {len(kept)} readings of them agree with the iris "
            "position but point opposite ways. Retake the straight-ahead photo with one light at the camera.")), \
            (0.0, 0.0)
    _, chosen, fx, _ = kept[0]
    kappas = [k[2].kappa_mm for k in kept]
    spread = max(abs(float(k) - float(fx.kappa_mm)) for k in kappas)       # type: ignore[arg-type]
    return chosen, fx.model_copy(update={
        "kappa_choice_mm": spread,
        "detail": fx.detail + (f" The spots fit {len(kept)} reading(s) that agree with the iris position; "
                               "the closest was used, and the others' spread is in the error.")}), \
        (_spread(derived, "horizontal_pd"), _spread(derived, "vertical_pd"))


def resolved_cell(o: Optional[PhotoObservation], primary: Optional[PhotoObservation], fix: FixingEye,
                  kb: PhotoKB, position: str) -> CellDerivation:
    """cell(), choosing among an ambiguous photo's reflex readings the way resolve_primary does."""
    if o is None or not _hypothetical(o) or fix.kappa_mm is None:
        return cell(o, primary, fix, kb, position)
    cands = [(_orbit_miss(d), c, d) for c, d in ((c, cell(c, primary, fix, kb, position, orbit_gate=False))
                                                 for c in _combos(o)) if d.status == "OK"]
    kept = [(c, d) for _, c, d in _plausible(cands, _orbit_gate_mm(o.eyes["R"], o.eyes["L"], kb))]
    if not kept:
        return CellDerivation(position=position, status="INSUFFICIENT_DATA", reason="ambiguous_reflex")
    derived = [d for _, d in kept]
    if not (_agree(derived, "horizontal_pd") and _agree(derived, "vertical_pd")):
        return CellDerivation(position=position, status="INSUFFICIENT_DATA", reason="ambiguous_reflex")
    return cell(kept[0][0], primary, fix, kb, position,
                choice_pd=(_spread(derived, "horizontal_pd"), _spread(derived, "vertical_pd")))


def _set_error(per_photo: float, observed: float, n: int) -> float:
    """One position's photo error after averaging n photos: the KB per-photo
    error or the photos' own spread, whichever is larger, over √n."""
    return max(per_photo, observed) / math.sqrt(max(n, 1))


# ─────────────────────────────────────────────────────────────
# Excursions, ductions, muscle actions
# ─────────────────────────────────────────────────────────────

Positions = Dict[str, Tuple[float, float]]


def orbit_positions(o: Optional[PhotoObservation], primary: Optional[PhotoObservation]
                    ) -> Optional[Tuple[str, Positions, Positions]]:
    """
    Each eye's (right, up) position between its eye corners in the gaze photo
    and in the primary photo, read the same way in both: from the traced iris
    edges when both photos were measured, else from the face-mesh iris
    landmarks (the edge is often hidden in exactly the eccentric photos that
    test a muscle). None when neither is available.
    """
    if o is None or primary is None or not o.eyes or not primary.eyes:
        return None

    def read(obs: PhotoObservation, right: str, up: str) -> Optional[Positions]:
        out = {}
        for e in EYES:
            eye = obs.eyes.get(e)                                          # type: ignore[call-overload]
            x, y = (getattr(eye, right), getattr(eye, up)) if eye is not None else (None, None)
            if x is None or y is None:
                return None
            out[e] = (float(x), float(y))
        return out

    if _ok(o) and _ok(primary):
        a, p = read(o, "in_orbit_right_mm", "in_orbit_up_mm"), read(primary, "in_orbit_right_mm", "in_orbit_up_mm")
        if a is not None and p is not None:
            return "iris_edge", a, p
    a = read(o, "landmark_in_orbit_right_mm", "landmark_in_orbit_up_mm")
    p = read(primary, "landmark_in_orbit_right_mm", "landmark_in_orbit_up_mm")
    if a is not None and p is not None:
        return "face_mesh", a, p
    return None


def label_check(o: PhotoObservation, primary: Optional[PhotoObservation], kb: PhotoKB) -> List[str]:
    """Flags for a gaze photo whose eyes did not move the way its label says."""
    if o.position not in GAZE_DIRECTION or o.position == "primary":
        return []
    pos = orbit_positions(o, primary)
    if pos is None:
        return []
    _, now, before = pos
    ux, uy = GAZE_DIRECTION[o.position]
    along = [(now[e][0] - before[e][0]) * ux + (now[e][1] - before[e][1]) * uy for e in EYES]
    mean = sum(along) / 2.0
    if mean <= -kb.min_excursion_mm:
        return ["gaze_opposite_to_label"]
    if mean < kb.min_excursion_mm:
        return ["gaze_not_reached"]
    return []


def excursion(o: Optional[PhotoObservation], primary: Optional[PhotoObservation], kb: PhotoKB,
              position: str) -> GazeExcursion:
    pos = orbit_positions(o, primary)
    if pos is None:
        return GazeExcursion(position=position, status="NOT_READ",
                             reason="not_uploaded" if o is None else "photo_not_measured")
    assert o is not None and primary is not None
    source, now, before = pos
    ux, uy = GAZE_DIRECTION[position]
    eyes: Dict[str, EyeExcursion] = {}
    for e in EYES:
        dx = now[e][0] - before[e][0]
        dy = now[e][1] - before[e][1]
        along = dx * ux + dy * uy
        s = max(-1.0, min(1.0, along / kb.rotation_radius_mm))
        eyes[e] = EyeExcursion(right_mm=dx, up_mm=dy, along_mm=along, degrees=math.degrees(math.asin(s)))
    change = head_change_deg(o, primary)
    reason = None
    if "gaze_opposite_to_label" in o.flags:
        reason = "gaze_opposite_to_label"
    elif "gaze_not_reached" in o.flags:
        reason = "gaze_not_reached"
    elif change is not None and change > kb.head_still_deg:
        reason = "head_moved"
    # Averaged photos: one excursion's error over √n on each side, never below the photos' own spread.
    if source == "iris_edge":
        n_o, n_p, per, key = max(o.orbit_takes, 1), max(primary.orbit_takes, 1), kb.excursion_mm, "orbit"
    else:
        n_o, n_p, per, key = max(o.landmark_takes, 1), max(primary.landmark_takes, 1), kb.landmark_excursion_mm, "landmark_orbit"
    err = per * math.sqrt((1.0 / n_o + 1.0 / n_p) / 2.0)
    for e in EYES:
        so, sp = o.scatter_mm.get(f"{key}_{e}", 0.0), primary.scatter_mm.get(f"{key}_{e}", 0.0)
        err = max(err, math.sqrt(so ** 2 / n_o + sp ** 2 / n_p))
    return GazeExcursion(position=position, status="NOT_READ" if reason else "OK", reason=reason,
                         eyes=eyes, head_change_deg=change, source=source,  # type: ignore[arg-type]
                         takes=n_o, primary_takes=n_p, error_mm=err)


def _ratio(a: float, b: float, kb: PhotoKB, source: Optional[str] = "iris_edge",
           error_mm: Optional[float] = None) -> Optional[Measured]:
    """a / b with the excursion error on both, or None when the yoke barely moved."""
    if b < kb.min_excursion_mm:
        return None
    f = a / b
    # Face-mesh positions carry a larger error and are LOW confidence: shown, never referred on.
    e_mm, conf = (kb.landmark_excursion_mm, "LOW") if source == "face_mesh" else (kb.excursion_mm, "MODERATE")
    if error_mm is not None:
        e_mm = error_mm
    err = math.sqrt(e_mm ** 2 + (f * e_mm) ** 2) / b
    return Measured(value=f, error=max(err, 1e-6), confidence=conf)      # type: ignore[arg-type]


def ductions(excursions: Dict[str, GazeExcursion], kb: PhotoKB) -> Dict[str, Dict[DuctionDirection, Measured]]:
    out: Dict[str, Dict[DuctionDirection, Measured]] = {e: {} for e in EYES}
    for e in EYES:
        for direction, gaze in DUCTION_GAZE[e].items():
            g = excursions.get(gaze)
            if g is None or g.status != "OK":
                continue
            m = _ratio(g.eyes[e].along_mm, g.eyes[fellow(e)].along_mm, kb, g.source, g.error_mm)
            if m is not None:
                out[e][direction] = m                                    # type: ignore[index]
    return out


def muscle_actions(excursions: Dict[str, GazeExcursion], kb: PhotoKB) -> List[MuscleAction]:
    muscles = kb.kb.muscles
    yokes = derive_yoke_pairs(muscles)
    limit = kb.limit
    out: List[MuscleAction] = []
    for eye in EYES:
        for code, m in muscles.items():
            gaze = field_of_action(eye, m)
            pair = yokes.get(gaze)
            em = eye_muscle_id(eye, code)
            yoke = next((x for x in (pair or ()) if x != em), "")
            axis = "horizontal" if code in ("MR", "LR") else "vertical"
            base = dict(muscle=em, name=m.name, nerve=m.nerve, gaze=gaze, yoke=yoke, axis=axis)
            g = excursions.get(gaze)
            if g is None or g.status != "OK":
                why = "no photo" if g is None or g.reason in ("not_uploaded", "photo_not_measured") else g.reason
                out.append(MuscleAction(**base, state="NOT_READ", detail=f"{gaze} gaze not read ({why})"))  # type: ignore[arg-type]
                continue
            ux, uy = GAZE_DIRECTION[gaze]
            def comp(x: str) -> float:
                ex = g.eyes[x]                                            # type: ignore[union-attr]
                return ex.right_mm * math.copysign(1, ux) if axis == "horizontal" else ex.up_mm * math.copysign(1, uy)
            r = _ratio(comp(eye), comp(fellow(eye)), kb, g.source, g.error_mm)
            if r is None:
                out.append(MuscleAction(**base, state="NOT_READ",                                       # type: ignore[arg-type]
                                        detail=f"the yoke eye moved too little in {gaze} gaze to compare"))
                continue
            if limit is None:
                out.append(MuscleAction(**base, ratio=r, state="INCONCLUSIVE",                         # type: ignore[arg-type]
                                        detail="KB threshold duction_limit_fraction has no value yet"))
                continue
            lo, hi = limit, 1.0 / limit
            if r.value < lo and (lo - r.value) > kb.k * r.error:
                state, word = "UNDERACTING", f"below {lo:.2f}"
            elif r.value > hi and (r.value - hi) > kb.k * r.error:
                state, word = "OVERACTING", f"above {hi:.2f}"
            elif lo <= r.value <= hi:
                # Only a ratio inside the band is normal. A ratio outside it whose error also reaches 1.0
                # is still undecided: it cannot tell a weak muscle from a normal one.
                state, word = "NORMAL", f"within {lo:.2f}–{hi:.2f}"
            else:
                state, word = "INCONCLUSIVE", "beyond the limit but within k × error"
            out.append(MuscleAction(**base, ratio=r, state=state,                                       # type: ignore[arg-type]
                                    detail=(f"{eye} excursion {r.value:.2f} ± {r.error:.2f} × the yoke's ({word})"
                                            + (" — face-mesh iris, LOW confidence" if g.source == "face_mesh" else ""))))
    return out


# ─────────────────────────────────────────────────────────────
# Lids, pupils, tilt
# ─────────────────────────────────────────────────────────────

def _mm(value: Optional[float], err: float) -> Optional[Measured]:
    return None if value is None else Measured(value=value, error=err, confidence="MODERATE")


def fissure_width(eye: PhotoEye, kb: PhotoKB) -> Optional[Measured]:
    """
    Horizontal palpebral fissure (canthus to canthus, mm) in the straight-ahead
    photo. The scale is the traced iris (after rescale_to_primary it is the
    set's scale), else the face-mesh iris at LOW confidence. Error: the lid
    measure's (KB photo_lid_error_mm) with both canthi's landmark error
    (KB photo_landmark_error_px) in mm.
    """
    (x0, y0), (x1, y1) = eye.canthi_px
    px = math.hypot(x1 - x0, y1 - y0)
    if px <= 0:
        return None
    if eye.mm_per_px is not None:
        mm, conf = float(eye.mm_per_px), "MODERATE"
    elif eye.landmark_radius_px and eye.landmark_radius_px > 0:
        mm, conf = kb.iris_mm / (2.0 * eye.landmark_radius_px), "LOW"
    else:
        return None
    err = math.hypot(kb.lid_mm, math.sqrt(2.0) * kb.landmark_px * mm)
    return Measured(value=px * mm, error=err, confidence=conf)       # type: ignore[arg-type]


def eye_measures(photos: Dict[str, PhotoObservation], kb: PhotoKB,
                 ducts: Dict[str, Dict[DuctionDirection, Measured]]) -> Dict[str, EyeMeasures]:
    primary = photos.get("primary")
    out: Dict[str, EyeMeasures] = {}
    for e in EYES:
        fields: Dict[str, object] = {"ductions": ducts.get(e, {})}
        if _ok(primary):
            pe = primary.eyes[e]                                          # type: ignore[union-attr]
            lid_err = kb.lid_mm
            fields["fissure_height_mm"] = _mm(pe.fissure_height_mm, lid_err)
            fields["scleral_show_mm"] = _mm(pe.scleral_show_mm, lid_err)
            fields["pupil_diameter_mm"] = _mm(pe.pupil_diameter_mm, lid_err)
            fields["fissure_width_mm"] = fissure_width(pe, kb)
            add = photos.get(ADDUCTING_GAZE[e])
            if _ok(add) and pe.fissure_height_mm and add.eyes[e].fissure_height_mm is not None:  # type: ignore[union-attr]
                f0, f1 = pe.fissure_height_mm, float(add.eyes[e].fissure_height_mm)              # type: ignore[union-attr]
                ratio = f1 / f0
                err = math.sqrt((lid_err / f0) ** 2 + (ratio * lid_err / f0) ** 2)
                fields["fissure_ratio_adduction"] = Measured(value=ratio, error=err, confidence="MODERATE")
        out[e] = EyeMeasures(**{k: v for k, v in fields.items() if v is not None})   # type: ignore[arg-type]
    return out


def tilt(photos: Dict[str, PhotoObservation], primary: Optional[PhotoObservation], fix: FixingEye,
         kb: PhotoKB) -> Tuple[Optional[TiltMeasurements], List[CellDerivation]]:
    cells = []
    values = {}
    for side in ("right", "left"):
        pos = f"tilt_{side}"
        o = photos.get(pos)
        c = resolved_cell(o, primary, fix, kb, pos) if o is not None else None
        if c is not None:
            cells.append(c)
            if c.status == "OK":
                values[side] = c.vertical_pd
    if not values:
        return None, cells
    return TiltMeasurements(**values), cells


# ─────────────────────────────────────────────────────────────
# All of it
# ─────────────────────────────────────────────────────────────

def measure_photos(photos: Dict[str, PhotoObservation], kb: PhotoKB
                   ) -> Tuple[ExamMeasurements, FixingEye, List[CellDerivation], List[GazeExcursion],
                              List[MuscleAction]]:
    primary, fix, choice = resolve_primary(photos.get("primary"), kb)
    fix = with_eye_kappas(fix, photos, kb)
    if primary is not None:
        photos = {**photos, "primary": primary}
    cells = [cell(primary, primary, fix, kb, p, choice_pd=choice) if p == "primary" and fix.kappa_mm is not None
             else resolved_cell(photos.get(p), primary, fix, kb, p) for p in PROTOCOL_POSITIONS["nine_gaze"]]
    grid = GazeGrid(protocol="nine_gaze", cells={
        c.position: (GazeCell(horizontal_pd=c.horizontal_pd, vertical_pd=c.vertical_pd, valid_frames=1)
                     if c.status == "OK" else GazeCell(status="INSUFFICIENT_DATA"))
        for c in cells})
    excursions = [excursion(photos.get(p), primary, kb, p) for p in PROTOCOL_POSITIONS["nine_gaze"] if p != "primary"]
    by_pos = {g.position: g for g in excursions}
    ducts = ductions(by_pos, kb)
    actions = muscle_actions(by_pos, kb)
    tilt_m, tilt_cells = tilt(photos, primary, fix, kb)
    m = ExamMeasurements(grid=grid, tilt=tilt_m, eyes=eye_measures(photos, kb, ducts))   # type: ignore[arg-type]
    return m, fix, cells + tilt_cells, excursions, actions


def apply_label_checks(photos: Dict[str, PhotoObservation], kb: PhotoKB) -> Dict[str, PhotoObservation]:
    """Add gaze_not_reached / gaze_opposite_to_label / head_moved flags against the primary photo."""
    primary = photos.get("primary")
    out = {}
    for pos, o in photos.items():
        extra = label_check(o, primary, kb) if pos in GAZE_DIRECTION else []
        # Any photo with a face is checked: its eye movement may still be read from the face mesh.
        if o.eyes and primary is not None and primary.eyes and pos != "primary":
            change = head_change_deg(o, primary)                          # type: ignore[arg-type]
            # Tilt and head-posture photos move the head on purpose.
            # Head turns move the head on purpose (the eyes stay on the light).
            if change is not None and change > kb.head_still_deg and not pos.startswith(("tilt", "head_turn")) \
                    and pos not in (POSTURE_POSITION, LIDS_CLOSED_POSITION, PROTRUSION_POSITION) \
                    and "from_head_turn" not in o.flags:
                extra.append("head_moved")
        out[pos] = o.model_copy(update={"flags": list(dict.fromkeys([*o.flags, *extra]))}) if extra else o
    return out


def seq(values: Sequence[Optional[float]]) -> List[float]:
    return [v for v in values if v is not None]
