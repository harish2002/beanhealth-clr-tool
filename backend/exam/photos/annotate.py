"""
BeanHealth CLR — Nine-photo examination: step-by-step pictures
==============================================================

Draws what each step measured on the photo itself, so a clinician can check
every landmark:

  overview   the whole photo (≤ 640 px), each eye's search box and canthi
  strip      both eyes: canthal axis, lid contours, traced iris edge points
             and circle, iris centre, reflex and the centre→reflex vector
  zoom_raw / zoom   each eye alone, before and after the overlays

Colours (RGB): iris edge points cyan, fitted circle green, iris centre blue,
reflex amber, vector white, canthi and axis yellow, lids magenta. Images go
back in the response as JPEG data URLs and are never stored.
"""

from __future__ import annotations

import base64
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from exam.photos.extract import PhotoTrace
from exam.photos.models import PhotoEye, PhotoObservation, StepImages

CYAN, GREEN, BLUE, AMBER = (0, 220, 255), (40, 200, 90), (60, 120, 255), (255, 180, 0)
WHITE, YELLOW, MAGENTA, RED = (255, 255, 255), (255, 230, 0), (230, 60, 200), (235, 60, 60)
OVERVIEW_MAX = 640
STRIP_WIDTH = 960
ZOOM_SIZE = 260
JPEG_QUALITY = 82


def data_url(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _p(pt, s: float, off: Tuple[float, float] = (0.0, 0.0)) -> Tuple[int, int]:
    return int(round((pt[0] - off[0]) * s)), int(round((pt[1] - off[1]) * s))


def _draw_eye(img: np.ndarray, e: PhotoEye, edge: Optional[np.ndarray], s: float, off: Tuple[float, float],
              thick: int) -> None:
    lw = max(1, thick)
    for lid in (e.upper_lid_px, e.lower_lid_px):
        if lid:
            pts = np.array([_p(q, s, off) for q in lid], dtype=np.int32)
            cv2.polylines(img, [pts], False, MAGENTA, lw, cv2.LINE_AA)
    a, b = e.canthi_px
    cv2.line(img, _p(a, s, off), _p(b, s, off), YELLOW, lw, cv2.LINE_AA)
    for q in (a, b):
        cv2.circle(img, _p(q, s, off), 2 + lw, YELLOW, -1, cv2.LINE_AA)
    if edge is not None:
        for q in edge:
            cv2.circle(img, _p(q, s, off), max(1, lw), CYAN, -1, cv2.LINE_AA)
    if e.iris_centre_px is not None and e.iris_radius_px:
        c = _p(e.iris_centre_px, s, off)
        cv2.circle(img, c, int(round(e.iris_radius_px * s)), GREEN, lw, cv2.LINE_AA)
        cv2.drawMarker(img, c, BLUE, cv2.MARKER_CROSS, 6 + 3 * lw, lw + 1, cv2.LINE_AA)
        if e.reflex_px is not None:
            r = _p(e.reflex_px, s, off)
            cv2.line(img, c, r, WHITE, lw, cv2.LINE_AA)
            cv2.circle(img, r, 2 + lw, AMBER, -1, cv2.LINE_AA)
    if e.pupil_px is not None:
        cv2.circle(img, _p(e.pupil_px, s, off), 2, RED, -1, cv2.LINE_AA)


def _box(eyes: Dict[str, PhotoEye], w: int, h: int, margin: float) -> Tuple[int, int, int, int]:
    xs, ys = [], []
    for e in eyes.values():
        for q in (*e.canthi_px, *e.upper_lid_px, *e.lower_lid_px):
            xs.append(q[0])
            ys.append(q[1])
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    span = x1 - x0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half_w = span * (0.5 + margin)
    half_h = max(y1 - y0, span * 0.18) * (0.5 + 2 * margin)
    return (max(0, int(cx - half_w)), max(0, int(cy - half_h)), min(w, int(cx + half_w)), min(h, int(cy + half_h)))


def _resize(img: np.ndarray, width: int) -> Tuple[np.ndarray, float]:
    s = width / img.shape[1]
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (width, max(1, int(round(img.shape[0] * s)))), interpolation=interp), s


def step_images(rgb: np.ndarray, obs: PhotoObservation, trace: PhotoTrace) -> StepImages:
    h, w = rgb.shape[:2]
    out: Dict[str, object] = {}
    s = min(1.0, OVERVIEW_MAX / max(w, h))
    ov = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb.copy()
    if obs.eyes:
        x0, y0, x1, y1 = _box(obs.eyes, w, h, 0.15)
        cv2.rectangle(ov, _p((x0, y0), s), _p((x1, y1), s), YELLOW, 2, cv2.LINE_AA)
        for e in obs.eyes.values():
            c = _p(e.iris_centre_px or e.landmark_centre_px, s)
            cv2.circle(ov, c, max(3, int((e.iris_radius_px or e.landmark_radius_px) * s)), GREEN, 1, cv2.LINE_AA)
    out["overview"] = data_url(ov)
    if not obs.eyes:
        return StepImages(**out)                                         # type: ignore[arg-type]

    x0, y0, x1, y1 = _box(obs.eyes, w, h, 0.12)
    strip, ss = _resize(rgb[y0:y1, x0:x1], STRIP_WIDTH)
    for name, e in obs.eyes.items():
        _draw_eye(strip, e, trace.eyes.get(name).edge_points if name in trace.eyes else None,   # type: ignore[union-attr]
                  ss, (x0, y0), 2)
    out["strip"] = data_url(strip)

    zr: Dict[str, str] = {}
    za: Dict[str, str] = {}
    for name, e in obs.eyes.items():
        c = e.iris_centre_px or e.landmark_centre_px
        r = e.iris_radius_px or e.landmark_radius_px
        half = int(2.0 * r) + 2
        cx, cy = int(c[0]), int(c[1])
        bx0, by0, bx1, by1 = max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half)
        crop = rgb[by0:by1, bx0:bx1]
        if crop.size == 0:
            continue
        raw, zs = _resize(crop, ZOOM_SIZE)
        zr[name] = data_url(raw)
        ann = raw.copy()
        _draw_eye(ann, e, trace.eyes.get(name).edge_points if name in trace.eyes else None,      # type: ignore[union-attr]
                  zs, (bx0, by0), 1)
        za[name] = data_url(ann)
    out["zoom_raw"], out["zoom"] = zr, za
    return StepImages(**out)                                             # type: ignore[arg-type]
