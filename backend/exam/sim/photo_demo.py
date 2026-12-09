"""
Synthetic demo exams for the photo (nine-gaze) mode — one per feature.

Each case is a set of synthetic per-photo observations (eye positions made
up to show a pattern, not physiology) run through the real measurement,
rules engine and classification (exam.photos.examine.examine_observations).
The step images are schematic drawings of those observations, stamped
SYNTHETIC. Fixture numbers only: never read anything here into the KB.

    python -m exam.sim.photo_demo ../frontend/public/demo
"""

from __future__ import annotations

import base64
import io
import json
import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from exam.capture.session import HeadPose
from exam.kb import load_kb
from exam.models import pd_to_degrees
from exam.photos.compare import compare
from exam.photos.examine import examine_observations
from exam.photos.measure import PhotoKB
from exam.photos.models import (GAZE_DIRECTION, GAZE_POSITIONS, PhotoEye, PhotoExamResult, PhotoObservation,
                                StepImages)

ECC = 25.0            # degrees of gaze asked by each eccentric photo
KAPPA = 0.4           # mm, both eyes
IRIS_PX = 40.0        # iris radius in the synthetic frame
MM_PER_PX = 11.5 / (2 * IRIS_PX)
TAKEN_AT = {"before": "2026-09-02T10:00:00+05:30", "after": "2026-12-02T10:00:00+05:30"}

Deviation = Callable[[str, float, float], Tuple[float, float, float, float]]


# ─────────────────────────────────────────────────────────────
# Observations
# ─────────────────────────────────────────────────────────────

def _eye(right_deg: float, up_deg: float, eye: str, pkb: PhotoKB, kappa: float = KAPPA) -> PhotoEye:
    """An eye rotated right_deg toward the patient's right and up_deg up, seen from the light."""
    right_mm, up_mm = right_deg / pkb.deg_per_mm, up_deg / pkb.deg_per_mm
    nasal_turn_mm = -right_mm if eye == "R" else right_mm
    r = pkb.rotation_radius_mm
    orbit_r, orbit_u = r * math.sin(math.radians(right_deg)), r * math.sin(math.radians(up_deg))
    # Image frame: the patient's right eye sits on the image left; patient's right = image left.
    cx = (-110.0 if eye == "R" else 110.0) - orbit_r / MM_PER_PX
    cy = -orbit_u / MM_PER_PX
    canthi = ((-170.0, 0.0), (-50.0, 0.0)) if eye == "R" else ((50.0, 0.0), (170.0, 0.0))
    nasal_px = (1.0 if eye == "R" else -1.0)
    rx = cx + nasal_px * (kappa - nasal_turn_mm) / MM_PER_PX
    ry = cy + up_mm / MM_PER_PX
    return PhotoEye(
        landmark_centre_px=(cx, cy), landmark_radius_px=IRIS_PX, iris_centre_px=(cx, cy), iris_radius_px=IRIS_PX,
        edge_points=60, mm_per_px=MM_PER_PX, reflex_px=(rx, ry),
        reflex_nasal_mm=kappa - nasal_turn_mm, reflex_down_mm=up_mm, canthi_px=canthi,
        in_orbit_right_mm=orbit_r, in_orbit_up_mm=orbit_u,
        landmark_in_orbit_right_mm=orbit_r, landmark_in_orbit_up_mm=orbit_u,
        fissure_height_mm=9.0, scleral_show_mm=-2.0)


def _obs(pos: str, eyes: Dict[str, PhotoEye], yaw=0.0, pitch=0.0, roll=0.0, flags=()) -> PhotoObservation:
    return PhotoObservation(position=pos, status="OK", width_px=1000, height_px=750, flags=list(flags),
                            head_pose=HeadPose(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll), roll_deg=roll,
                            eyes=eyes)


def gazes(pkb: PhotoKB, dev: Deviation, positions=GAZE_POSITIONS) -> Dict[str, PhotoObservation]:
    out = {}
    for pos in positions:
        ux, uy = GAZE_DIRECTION[pos]
        rr, ru, lr, lu = dev(pos, ux, uy)
        out[pos] = _obs(pos, {"R": _eye(rr, ru, "R", pkb), "L": _eye(lr, lu, "L", pkb)})
    return out


def cover(pkb: PhotoKB, covered: str, kappa_open: float) -> PhotoObservation:
    open_eye = "L" if covered == "R" else "R"
    seen = _eye(0, 0, open_eye, pkb, kappa=kappa_open)
    hidden = _eye(0, 0, covered, pkb).model_copy(update={
        "iris_centre_px": None, "iris_radius_px": None, "mm_per_px": None, "reflex_px": None,
        "reflex_nasal_mm": None, "reflex_down_mm": None, "in_orbit_right_mm": None, "in_orbit_up_mm": None,
        "reflex_refusal": "covered"})
    return _obs(f"cover_{covered}", {open_eye: seen, covered: hidden})


def ortho(pos, ux, uy):
    return ECC * ux, ECC * uy, ECC * ux, ECC * uy


def left_exo(pd: float) -> Deviation:
    d = pd_to_degrees(pd)
    return lambda pos, ux, uy: (ECC * ux, ECC * uy, ECC * ux - d, ECC * uy)


def right_cn6(pos, ux, uy):
    """Small esotropia; in right gaze the right eye's abduction stops at 30 %."""
    r, u = ECC * ux, ECC * uy
    eso = pd_to_degrees(8)
    return (0.3 * r - eso, u, r, u) if ux > 0 else (r - eso, u, r, u)


def right_so(pos, ux, uy):
    """Right hypertropia, larger in left and down-left gaze (a superior-oblique pattern)."""
    r, u = ECC * ux, ECC * uy
    hyper = pd_to_degrees(10 + (8 if ux < 0 else 0) + (4 if ux < 0 and uy < 0 else 0))
    return r, u + hyper, r, u


# ─────────────────────────────────────────────────────────────
# Schematic step images
# ─────────────────────────────────────────────────────────────

SKIN, SCLERA, IRIS, PUPIL = (214, 176, 150), (246, 244, 240), (84, 110, 150), (18, 20, 26)
CYAN, AMBER, LINE = (38, 198, 218), (255, 176, 32), (255, 255, 255)


def _font(size: int):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _draw_eye(d: ImageDraw.ImageDraw, e: PhotoEye, ox: float, oy: float, s: float, closed_gap: Optional[float]):
    (ax, ay), (bx, by) = e.canthi_px
    ax, bx, ay, by = ox + ax * s, ox + bx * s, oy + ay * s, oy + by * s
    h = 34 * s
    almond = [(ax + (bx - ax) * t, oy - h * math.sin(math.pi * t)) for t in [i / 30 for i in range(31)]] + \
             [(ax + (bx - ax) * t, oy + h * 0.8 * math.sin(math.pi * t)) for t in [i / 30 for i in range(30, -1, -1)]]
    if closed_gap is not None:
        g = max(closed_gap * (bx - ax) / 2, 1.5)
        d.line([(ax + (bx - ax) * t, oy + 4 * s * math.sin(math.pi * t)) for t in [i / 30 for i in range(31)]],
               fill=(120, 80, 70), width=max(2, int(3 * s)))
        if closed_gap > 0.03:
            mid = (ax + bx) / 2
            d.ellipse([mid - 0.25 * (bx - ax), oy + 4 * s - g, mid + 0.25 * (bx - ax), oy + 4 * s + g], fill=SCLERA)
        return
    d.polygon(almond, fill=SCLERA)
    if e.iris_centre_px is None:                         # covered: a hand over it
        d.polygon(almond, fill=(170, 135, 115))
        d.text(((ax + bx) / 2 - 22 * s, oy - 8 * s), "covered", fill=(70, 50, 40), font=_font(int(12 * s)))
        return
    cx, cy = ox + e.iris_centre_px[0] * s, oy + e.iris_centre_px[1] * s
    r = (e.iris_radius_px or IRIS_PX) * s
    mask = Image.new("L", d.im.size, 0)
    md = ImageDraw.Draw(mask)
    md.polygon(almond, fill=255)
    layer = Image.new("RGB", d.im.size, SCLERA)
    ld = ImageDraw.Draw(layer)
    ld.ellipse([cx - r, cy - r, cx + r, cy + r], fill=IRIS)
    ld.ellipse([cx - r * 0.42, cy - r * 0.42, cx + r * 0.42, cy + r * 0.42], fill=PUPIL)
    ld.ellipse([cx - r, cy - r, cx + r, cy + r], outline=CYAN, width=max(1, int(2 * s)))
    d._image.paste(layer, (0, 0), mask)                  # type: ignore[attr-defined]
    d.line(almond + [almond[0]], fill=(120, 80, 70), width=max(1, int(2 * s)))
    if e.reflex_px is not None:
        x, y = ox + e.reflex_px[0] * s, oy + e.reflex_px[1] * s
        d.ellipse([x - 4 * s, y - 4 * s, x + 4 * s, y + 4 * s], fill=LINE, outline=AMBER, width=max(1, int(2 * s)))
        d.line([(cx, cy), (x, y)], fill=AMBER, width=max(1, int(s)))
    for px, py in ((ax, ay), (bx, by)):
        d.line([(px - 5 * s, py), (px + 5 * s, py)], fill=CYAN, width=max(1, int(s)))


def _stamp(img: Image.Image):
    d = ImageDraw.Draw(img)
    d.text((8, 6), "SYNTHETIC", fill=(255, 255, 255), font=_font(12))


def pictures(pos: str, take: int, o: PhotoObservation) -> StepImages:
    closed = {e: o.eyes[e].lid_gap_ratio for e in o.eyes} if pos == "lids_closed" else {}
    strip = Image.new("RGB", (640, 180), SKIN)
    d = ImageDraw.Draw(strip)
    tilt = o.head_pose.roll_deg if o.head_pose else 0.0
    for e in ("R", "L"):
        if e in o.eyes:
            _draw_eye(d, o.eyes[e], 320, 92, 1.3, closed.get(e) if closed else None)
    strip_raw = strip.copy()
    if abs(tilt) > 1:
        strip = strip.rotate(-tilt * 0.6, fillcolor=SKIN)
    _stamp(strip)
    zoom: Dict[str, str] = {}
    for e in ("R", "L"):
        if e not in o.eyes:
            continue
        z = Image.new("RGB", (300, 200), SKIN)
        zx = 150 - (sum(c[0] for c in o.eyes[e].canthi_px) / 2) * 2.0
        _draw_eye(ImageDraw.Draw(z), o.eyes[e], zx, 104, 2.0, closed.get(e) if closed else None)
        _stamp(z)
        zoom[e] = _uri(z)
    return StepImages(overview=_uri(_overview(strip_raw, o)), strip=_uri(strip), zoom=zoom, zoom_raw=zoom)


def _overview(strip: Image.Image, o: PhotoObservation) -> Image.Image:
    """A schematic face around the eye strip, turned and tilted by the photo's head pose."""
    img = Image.new("RGB", (480, 360), (232, 236, 242))
    hp = o.head_pose
    yaw, pitch = (hp.yaw_deg, hp.pitch_deg) if hp else (0.0, 0.0)
    face = Image.new("RGBA", (480, 360), (0, 0, 0, 0))
    fd = ImageDraw.Draw(face)
    cx, cy = 240 - yaw * 2.2, 190 - pitch * 1.6
    fd.ellipse([cx - 130, cy - 160, cx + 130, cy + 170], fill=SKIN + (255,))
    eyes = strip.crop((70, 20, 570, 160)).resize((236, 66))
    face.paste(eyes, (int(cx - 118), int(cy - 62)))
    fd.line([(cx, cy - 10), (cx - 6, cy + 45), (cx + 6, cy + 48)], fill=(150, 110, 90), width=3)
    fd.arc([cx - 45, cy + 70, cx + 45, cy + 110], 20, 160, fill=(150, 90, 80), width=3)
    if hp and abs(hp.roll_deg) > 1:
        face = face.rotate(-hp.roll_deg, center=(cx, cy))
    img.paste(face, (0, 0), face)
    _stamp(img)
    return img


# ─────────────────────────────────────────────────────────────
# Cases
# ─────────────────────────────────────────────────────────────

def _with(o: PhotoObservation, pos: str, **pose) -> PhotoObservation:
    hp = o.head_pose
    return o.model_copy(update={"position": pos, "head_pose": HeadPose(
        yaw_deg=pose.get("yaw", hp.yaw_deg), pitch_deg=pose.get("pitch", hp.pitch_deg),
        roll_deg=pose.get("roll", hp.roll_deg)), "roll_deg": pose.get("roll", o.roll_deg)})


def cases(pkb: PhotoKB) -> Dict[str, Tuple[str, str, Dict[str, PhotoObservation], Dict[str, str]]]:
    """id → (title, what it shows, observations, turned)."""
    out: Dict[str, Tuple[str, str, Dict[str, PhotoObservation], Dict[str, str]]] = {}

    normal = gazes(pkb, ortho)
    normal.update({"cover_L": cover(pkb, "L", 0.35), "cover_R": cover(pkb, "R", 0.45)})
    out["normal"] = ("Straight eyes — nine gazes + cover photos",
                     "Nine-gaze grid, each eye's own kappa from the cover photos, no referral.", normal, {})

    exo = gazes(pkb, left_exo(30))
    out["exotropia_before"] = ("Left exotropia, comitant (before)",
                               "Same deviation in every gaze; deviating eye named; referral tier.", exo, {})
    out["exotropia_after"] = ("Left exotropia (after)", "Follow-up exam for the before / after comparison.",
                              gazes(pkb, left_exo(4)), {})

    cn6 = gazes(pkb, right_cn6)
    cn6["head_posture"] = _with(cn6["primary"], "head_posture", yaw=14.0)
    out["sixth_nerve"] = ("Right abduction limit + face turn",
                          "Incomitant: larger in right gaze; right eye's abduction short; face turned right.", cn6, {})

    so = gazes(pkb, right_so)
    p = so["primary"]
    tr = _obs("tilt_right", {"R": _eye(0, pd_to_degrees(20), "R", pkb), "L": _eye(0, 0, "L", pkb)}, roll=25.0)
    tl = _obs("tilt_left", {"R": _eye(0, pd_to_degrees(4), "R", pkb), "L": _eye(0, 0, "L", pkb)}, roll=-25.0)
    so.update({"tilt_right": tr, "tilt_left": tl})
    del p
    out["superior_oblique"] = ("Right hypertropia + head tilts",
                               "Vertical deviation larger in left / down-left gaze and on right head tilt.", so, {})

    turns = gazes(pkb, left_exo(12), positions=("primary", "right", "left", "up", "down"))
    turned = {"left": "head_turn_right", "right": "head_turn_left", "down": "head_turn_up", "up": "head_turn_down"}
    pose = {"left": dict(yaw=25.0), "right": dict(yaw=-25.0), "down": dict(pitch=25.0), "up": dict(pitch=-25.0)}
    for g in turned:
        turns[g] = _with(turns[g], g, **pose[g]).model_copy(update={"flags": ["from_head_turn"]})
    out["head_turns"] = ("Five head directions", "Head turns with the eyes on the light stand in for the gazes.",
                         turns, turned)

    lp = gazes(pkb, ortho)
    o = lp["primary"]
    eyes = {"R": o.eyes["R"].model_copy(update={"lid_gap_ratio": 0.14}),
            "L": o.eyes["L"].model_copy(update={"lid_gap_ratio": 0.0})}
    lp["lids_closed"] = o.model_copy(update={"position": "lids_closed", "eyes": eyes})
    view = dict(o.eyes)
    c = view["R"].iris_centre_px
    view["R"] = view["R"].model_copy(update={"iris_centre_px": (c[0], c[1] - 8.0)})   # type: ignore[index]
    lp["protrusion_view"] = o.model_copy(update={"position": "protrusion_view", "eyes": view,
                                                 "head_pose": HeadPose(yaw_deg=0, pitch_deg=30, roll_deg=0)})
    out["lids_protrusion"] = ("Eyelid closure + protrusion view",
                              "Right lids leave a gap on closing; right eye sits further forward (relative, LOW).",
                              lp, {})
    return out


def build(out_dir: Path) -> List[dict]:
    kb = load_kb()
    pkb = PhotoKB(kb)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    results: Dict[str, PhotoExamResult] = {}
    for cid, (title, shows, obs, turned) in cases(pkb).items():
        taken = TAKEN_AT["after"] if cid.endswith("_after") else TAKEN_AT["before"]
        r = examine_observations(obs, kb, pictures=pictures, turned=turned, taken_at=taken)
        results[cid] = r
        (out_dir / f"{cid}.json").write_text(r.model_dump_json())
        index.append({"id": cid, "title": title, "shows": shows, "headline": r.classification.headline,
                      "referral_tier": r.classification.referral_tier})
    cmp = compare(results["exotropia_before"].snapshot, results["exotropia_after"].snapshot, kb)  # type: ignore[arg-type]
    (out_dir / "comparison.json").write_text(cmp.model_dump_json())
    index.append({"id": "comparison", "title": "Before / after (left exotropia)",
                  "shows": "Every value before and after, change ± error, beyond k × error flagged.",
                  "headline": cmp.summary, "referral_tier": ""})
    (out_dir / "index.json").write_text(json.dumps({"synthetic": True, "cases": index}, indent=1))
    return index


if __name__ == "__main__":
    for row in build(Path(sys.argv[1] if len(sys.argv) > 1 else "demo_out")):
        print(f"{row['id']:<18} {row['referral_tier']:<8} {row['headline']}")
