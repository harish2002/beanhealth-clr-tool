"""
BeanHealth CLR — Eye-strip reader (method B)
=============================================

A second, independent reading of the nine gaze photos that needs no face
model. Clinic composites are often eye-only strips, where the face mesh
misplaces the iris and method A (exam.photos.extract) refuses every photo.
Method B reads the eyes from the image itself:

  1. white of the eye: bright, colourless pixels (Lab: L − 2·chroma)
  2. each iris: the circle that is dark inside and bright just outside on its
     left and right arcs (the lids cover the top and bottom), one eye in each
     half of the strip (image-left half = the patient's right eye)
  3. one iris size for every photo: the median of a free first pass, then
     each photo searched again within ±10 % of it (a camera distance change)
  4. eye corners: the two ends of the eye opening (white of the eye + iris);
     a corner counts as seen when enough white shows beside the iris, and as
     covered when no white at all does — the eye is turned fully into it. A
     little white is neither: that corner is no reference and no evidence of
     a turn. An iris with both corners seen but farther from their middle
     than an eye can turn (the KB globe rotation radius) is not an eye.
  5. corneal reflex in the straight-ahead photo: the brightest small spot in
     the iris

Readings
  straight ahead   light reflex (photographic Hirschberg). Fixing eye: the
                   other one when an iris shows a turned eye — the reflexes
                   must then show that turn, or nothing is read — else the
                   one nearer the usual kappa. No usable reflex: iris
                   position between the corners (anatomical, wide error)
  other gazes      straight-ahead deviation + the change in iris position
                   from the straight-ahead photo (the corners' anatomy cancels)
  side gazes       whether each iris covers the corner it moves toward (the
                   eye turned fully into it); white still showing is not
                   judged — the end of the white is not the corner of the eye

A reading whose k × error band reaches a right angle either side is not read:
no eye turns that far, so it says nothing about where the eyes point.

Method B is shown beside method A and never feeds the rules engine or the
referral: it is LOW confidence until validated. Every value carries its
error; every clinical number comes from the KB.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from exam.models import Measured
from exam.photos.annotate import data_url
from exam.photos.measure import PhotoKB, _pd_per_deg
from exam.photos.models import (GAZE_DIRECTION, GAZE_POSITIONS, EyeStripEye, EyeStripGaze, EyeStripResult,
                                PhotoObservation)

EYESTRIP_VERSION = "1.3.0"   # 1.3.0: covered corner = no white at all, reflexes must show the turn the iris shows, impossible iris positions and unbounded errors not read; 1.2.0: fixing-eye choice error without iris evidence; 1.1.0: reflex pixel error in photo pixels

# Image processing (not clinical values).
STRIP_WIDTH = 320              # px a strip is resampled to before the search
STRIP_MAX_ASPECT = 0.6         # height / width at or below this: the photo is already an eye strip
CROP_SIDE_EYES = 0.6           # face photo → strip: margin beyond the outer corners, in eye widths
CROP_HALF_HEIGHT_EYES = 0.6    # half the strip height, in eye widths
FIRST_PASS_RADII = (0.03, 0.11)   # iris radius search range, fraction of the strip width
LOCK_RADII = (0.9, 1.1)        # second pass: ±10 % of the montage iris radius
MIN_ARC_CONTRAST = 8.0         # L units: each lateral arc must be an edge on its own
CORNER_SCLERA = 0.25           # white pixels beside the iris (× r²) for a corner to count as visible
REFLEX_TOPHAT = 7              # px: reflex spot size window
REFLEX_MIN_CONTRAST = 25.0     # grey levels above the local background
TWIN_STRENGTH = 0.6            # twin light: the second spot at least this bright relative to the first
TWIN_MAX_DY = 0.3              # … level with it (× iris radius)
TWIN_SEPARATION = (0.15, 1.2)  # … and this far beside it (× iris radius)
DISPLAY_SCALE = 3              # annotated grid magnification

ANG = np.deg2rad(np.r_[np.arange(-50, 51, 5), np.arange(130, 231, 5)])   # lateral arcs only
SIDE = np.r_[np.ones(21), -np.ones(21)]                                  # +1 image-right arc

LIMITATIONS = [
    "Second reading (method B), from the eyes alone: not used for findings or referral.",
    "Head position is not checked: a head turn reads as an eye turn.",
    "Up / down deviation is not read (eye corners are not a reliable vertical reference).",
    "Down-gaze photos often have the lids held open; the corners found there can be the lid, not the corner of the eye.",
]


# ── image helpers ──────────────────────────────────────────────────────────

def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def _prepare(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Lightness (lightly blurred) and the white-of-the-eye mask."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    white = L - 2.0 * chroma
    sclera = (white >= (np.median(white) + np.percentile(white, 99.5)) / 2).astype(np.uint8)
    tall = sclera.mean(axis=0) > 0.6          # divider lines / page edges, not sclera
    sclera[:, cv2.dilate(tall.astype(np.uint8)[None], np.ones((1, 5), np.uint8))[0] > 0] = 0
    sclera = cv2.morphologyEx(sclera, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return cv2.GaussianBlur(L, (0, 0), 0.8), sclera


def _iris_search(L: np.ndarray, radii: np.ndarray, region: np.ndarray
                 ) -> Optional[Tuple[float, float, float, float, float]]:
    """Best lateral-arc circle in `region`: (score, cx, cy, r, weaker arc's contrast)."""
    ys, xs = np.nonzero(region)
    if len(xs) == 0:
        return None
    c, s = np.cos(ANG), np.sin(ANG)
    X, Y = xs[:, None], ys[:, None]
    best = None
    for r in radii:
        d = max(1.5, 0.15 * r)
        diff = _bilinear(L, X + (r + d) * c, Y + (r + d) * s) - _bilinear(L, X + (r - d) * c, Y + (r - d) * s)
        core = _bilinear(L, X + 0.5 * r * c, Y + 0.5 * r * s).mean(axis=1)
        weaker = np.minimum(diff[:, SIDE > 0].mean(axis=1), diff[:, SIDE < 0].mean(axis=1))
        score = diff.mean(axis=1) + 0.5 * weaker - 0.3 * core
        k = int(np.argmax(score))
        if best is None or score[k] > best[0]:
            best = (float(score[k]), float(xs[k]), float(ys[k]), float(r), float(weaker[k]))
    return best


def _refine(L: np.ndarray, cx: float, cy: float, r: float) -> Tuple[float, float]:
    """Sub-pixel centre: strongest edge on each lateral ray, circle fit with r fixed."""
    pts = []
    for a in ANG:
        rr = np.linspace(0.6 * r, 1.4 * r, 41)
        prof = _bilinear(L, cx + rr * np.cos(a), cy + rr * np.sin(a))
        g = np.gradient(cv2.GaussianBlur(prof[None].astype(np.float32), (1, 5), 1.0)[0])
        k = int(np.argmax(g))
        if g[k] > 3:
            pts.append((cx + rr[k] * np.cos(a), cy + rr[k] * np.sin(a)))
    if len(pts) < 8:
        return cx, cy
    P = np.array(pts)
    c = np.array([cx, cy])
    for _ in range(20):
        v = P - c
        dist = np.hypot(v[:, 0], v[:, 1])
        step, *_ = np.linalg.lstsq(-v / dist[:, None], -(dist - r), rcond=None)
        c = c + step
        if np.hypot(*step) < 1e-3:
            break
    if np.hypot(c[0] - cx, c[1] - cy) > 0.5 * r:     # the fit ran off: keep the search centre
        return cx, cy
    return float(c[0]), float(c[1])


def _two_irises(L: np.ndarray, sclera: np.ndarray, radii: np.ndarray, r_hint: float
                ) -> List[Optional[Tuple[float, float, float, float, float]]]:
    """[patient's right eye (image-left half), left eye (image-right half)] — None where not found."""
    near = cv2.dilate(sclera, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(3 * r_hint) | 1,) * 2)) > 0
    dark = (L < np.percentile(L[sclera > 0], 5) * 0.7) if sclera.sum() > 10 else (L < np.percentile(L, 15))
    xx = np.arange(L.shape[1])[None, :].repeat(L.shape[0], axis=0)
    out = []
    for half in (xx < L.shape[1] / 2, xx >= L.shape[1] / 2):
        q = _iris_search(L, radii, near & dark & half)
        if q is None:                                # iris tucked away from any white: drop that rule
            q = _iris_search(L, radii, (L < np.percentile(L, 15)) & half)
        out.append(q if q is not None and q[4] > MIN_ARC_CONTRAST else None)
    return out


@dataclass
class _Eye:
    cx: float
    cy: float
    r: float
    xl: float               # opening ends (px, strip)
    xr: float
    seen_l: bool            # enough white beside the iris on the image-left / image-right side to be a corner
    seen_r: bool
    covered_l: bool = False  # no white at all beside the iris on that side: the iris covers that corner
    covered_r: bool = False
    reflex: Optional[Tuple[float, float]] = None

    @property
    def turned_toward(self) -> int:
        """+1 / −1: the iris covers the image-right / image-left corner while the other shows (the eye is
        turned fully into that corner); 0: no such evidence."""
        return 1 if (self.covered_r and self.seen_l) else -1 if (self.covered_l and self.seen_r) else 0

    @property
    def turned(self) -> bool:
        return self.turned_toward != 0


def _opening(sclera: np.ndarray, cx: float, cy: float, r: float, lo: float, hi: float) -> _Eye:
    H, W = sclera.shape
    yy, xx = np.mgrid[0:H, 0:W]
    disc = np.hypot(xx - cx, yy - cy) <= r
    band = (xx >= lo) & (xx <= hi) & (np.abs(yy - cy) < 2.2 * r)
    op = (((sclera > 0) | disc) & band).astype(np.uint8)
    _, lab, _, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(op, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    k = lab[int(np.clip(round(cy), 0, H - 1)), int(np.clip(round(cx), 0, W - 1))]
    if k == 0:
        return _Eye(cx, cy, r, cx - r, cx + r, False, False, True, True)
    ox = np.nonzero(lab == k)[1]
    s = (sclera > 0) & (lab == k)
    need = CORNER_SCLERA * r * r
    white_l, white_r = int(s[:, :max(int(cx - r), 0)].sum()), int(s[:, int(cx + r) + 1:].sum())
    # A little white beside the iris (≤ need) is neither a corner to measure from nor a covered corner.
    return _Eye(cx, cy, r, float(ox.min()), float(ox.max()), white_l > need, white_r > need,
                white_l == 0, white_r == 0)


def _reflex_spots(rgb: np.ndarray, cx: float, cy: float, r: float) -> List[Tuple[float, float, float]]:
    """Bright small spots inside the iris: (x, y, contrast), strongest first."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    th = g - cv2.morphologyEx(g, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (REFLEX_TOPHAT,) * 2))
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    inside = np.hypot(xx - cx, yy - cy) < 0.9 * r
    if inside.sum() < 10:
        return []
    m = (inside & (th >= max(REFLEX_MIN_CONTRAST, float(np.percentile(th[inside], 99))))).astype(np.uint8)
    n, lab, _, _ = cv2.connectedComponentsWithStats(m)
    spots = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        w = th[ys, xs]
        spots.append((float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum()), float(w.max())))
    return sorted(spots, key=lambda q: -q[2])


def _pair(spots: List[Tuple[float, float, float]], r: float) -> Optional[Tuple[float, float, float]]:
    """Two comparable spots side by side (twin light): (midpoint x, y, spacing), else None."""
    if len(spots) < 2:
        return None
    a, b = spots[0], spots[1]
    if (b[2] >= TWIN_STRENGTH * a[2] and abs(a[1] - b[1]) < TWIN_MAX_DY * r
            and TWIN_SEPARATION[0] * r <= abs(a[0] - b[0]) <= TWIN_SEPARATION[1] * r):
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, abs(a[0] - b[0]) / r)
    return None


def _reflexes(rgb: np.ndarray, eyes: Dict[str, Optional["_Eye"]]
              ) -> Tuple[Dict[str, Tuple[float, float]], Optional[str], float]:
    """
    Each eye's reflex under one light model for both eyes: a single light (strongest spot) or a twin
    light (each eye's pair midpoint). Twins in one eye only → ambiguous, not read. Third value: the
    difference between the two eyes' pair spacings (iris radii) — the same two lights should be the
    same distance apart in both eyes, so a difference is how far a midpoint can be off.
    """
    spots = {e: _reflex_spots(rgb, ev.cx, ev.cy, ev.r) for e, ev in eyes.items() if ev is not None}
    if len(spots) < 2 or not all(spots.values()):
        return {}, None, 0.0
    pairs = {e: _pair(sp, eyes[e].r) for e, sp in spots.items()}   # type: ignore[union-attr]
    if all(pairs.values()):
        sep = [p[2] for p in pairs.values() if p is not None]
        return {e: (p[0], p[1]) for e, p in pairs.items() if p is not None}, "twin", abs(sep[0] - sep[1])
    if any(pairs.values()):
        return {}, "ambiguous", 0.0
    return {e: (sp[0][0], sp[0][1]) for e, sp in spots.items()}, "single", 0.0


# ── strips ─────────────────────────────────────────────────────────────────

@dataclass
class _Strip:
    rgb: np.ndarray          # resampled strip
    scale: float             # strip px per photo px
    x0: float                # strip origin in the photo
    y0: float


def _strip(photo: np.ndarray, obs: Optional[PhotoObservation]) -> Optional[_Strip]:
    """The eye region at STRIP_WIDTH px wide: an eye-only photo as it is, a face photo cropped at its eyes."""
    h, w = photo.shape[:2]
    x0 = y0 = 0.0
    if h / w > STRIP_MAX_ASPECT:
        eyes = obs.eyes if obs is not None else {}
        if "R" not in eyes or "L" not in eyes:
            return None
        pts = np.array([p for e in ("R", "L") for p in eyes[e].canthi_px], dtype=float)
        ew = float(np.mean([abs(eyes[e].canthi_px[1][0] - eyes[e].canthi_px[0][0]) for e in ("R", "L")]))
        if ew <= 0:
            return None
        xa, xb = pts[:, 0].min() - CROP_SIDE_EYES * ew, pts[:, 0].max() + CROP_SIDE_EYES * ew
        yc, half = pts[:, 1].mean(), CROP_HALF_HEIGHT_EYES * ew
        xa, xb = int(max(0, xa)), int(min(w, xb))
        ya, yb = int(max(0, yc - half)), int(min(h, yc + half))
        if xb - xa < 20 or yb - ya < 10:
            return None
        photo, x0, y0 = photo[ya:yb, xa:xb], float(xa), float(ya)
    s = STRIP_WIDTH / photo.shape[1]
    rgb = cv2.resize(photo, (STRIP_WIDTH, max(8, int(round(photo.shape[0] * s)))),
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return _Strip(rgb, s, x0, y0)


def _read_strip(st: _Strip, radii: np.ndarray, r_hint: float, max_offset_r: float) -> Dict[str, Optional[_Eye]]:
    """
    max_offset_r: the farthest an iris with white showing on both sides can sit from the middle of its
    eye corners, in iris radii (KB globe rotation radius ÷ iris radius: its limbus centre would be turned
    a right angle). Farther, the circle and opening found are not an eye — a dark patch beside a lettered
    overlay or a page edge (XX16) — and that eye is not found. An iris covering a corner is not tested:
    that end of its opening is the iris edge, not a corner, and a long eye turned fully can pass it.
    """
    L, scl = _prepare(st.rgb)
    found = _two_irises(L, scl, radii, r_hint)
    out: Dict[str, Optional[_Eye]] = {"R": None, "L": None}
    if found[0] is not None and found[1] is not None:
        mid = (found[0][1] + found[1][1]) / 2
        bounds = {"R": (0.0, mid), "L": (mid, float(L.shape[1]))}
    else:
        bounds = {"R": (0.0, L.shape[1] / 2), "L": (L.shape[1] / 2, float(L.shape[1]))}
    for e, q in zip(("R", "L"), found):
        if q is None:
            continue
        cx, cy = _refine(L, q[1], q[2], q[3])
        ev = _opening(scl, cx, cy, q[3], *bounds[e])
        if not (ev.seen_l and ev.seen_r) or abs(ev.cx - (ev.xl + ev.xr) / 2) < max_offset_r * ev.r:
            out[e] = ev
    return out


# ── measurement ────────────────────────────────────────────────────────────

def _nasal(e: str) -> float:
    """+1 where the nose is toward image right (patient's right eye in an unmirrored photo)."""
    return 1.0 if e == "R" else -1.0


def _deg(mm: float, pkb: PhotoKB) -> float:
    return math.degrees(math.asin(max(-1.0, min(1.0, mm / pkb.rotation_radius_mm))))


def _deg_err(mm: float, err_mm: float, pkb: PhotoKB) -> float:
    """Error of asin(mm / R) in degrees."""
    c = math.sqrt(max(1e-3, 1 - min(0.999, (mm / pkb.rotation_radius_mm) ** 2)))
    return math.degrees(err_mm / (pkb.rotation_radius_mm * c))


RIGHT_ANGLE_DEG = 90.0         # geometry, not a clinical value: PD = 100 tan θ has no value there

UNBOUNDED = "the reading's error is too large to tell where the eyes point"


def _pd(deg: float, err_deg: float, k: float) -> Optional[Measured]:
    """
    The deviation in PD, or None when the reading bounds nothing: its k × error band reaches a right
    angle either side (no eye turns that far, and PD = 100 tan θ runs off to infinity there).
    """
    if not (math.isfinite(deg) and math.isfinite(err_deg)) or abs(deg) + k * err_deg >= RIGHT_ANGLE_DEG:
        return None
    return Measured(value=round(100 * math.tan(math.radians(deg)), 1),
                    error=round(max(0.1, _pd_per_deg(deg) * err_deg), 1), confidence="LOW")


def _photo_pt(st: _Strip, x: float, y: float) -> Tuple[float, float]:
    return (round(st.x0 + x / st.scale, 1), round(st.y0 + y / st.scale, 1))


def read_eye_strips(photos: Mapping[str, np.ndarray], observations: Mapping[str, PhotoObservation],
                    pkb: PhotoKB, canthal_mm: float, with_image: bool = True) -> EyeStripResult:
    """
    photos:        {gaze position: RGB photo} (one per position; the straight-ahead one is needed)
    observations:  method A's per-position observation (its face-mesh eye corners crop a face photo)
    canthal_mm:    KB photo_canthal_midpoint_error_mm
    """
    gazes = [p for p in GAZE_POSITIONS if p in photos]

    def not_read(reason: str) -> EyeStripResult:
        return EyeStripResult(status="NOT_READ", reason=reason, summary=f"Not read: {reason}", gazes=[],
                              limitations=LIMITATIONS, version=EYESTRIP_VERSION)

    if "primary" not in gazes:
        return not_read("no straight-ahead photo")
    strips = {p: _strip(photos[p], observations.get(p)) for p in gazes}
    first: List[float] = []
    for p, st in strips.items():
        if st is None:
            continue
        L, scl = _prepare(st.rgb)
        w = st.rgb.shape[1]
        first += [q[3] for q in _two_irises(L, scl, np.arange(FIRST_PASS_RADII[0] * w, FIRST_PASS_RADII[1] * w, 0.5),
                                            0.06 * w) if q is not None]
    if not first:
        return not_read("no iris found in any photo")
    r0 = float(np.median(first))
    radii = np.arange(LOCK_RADII[0] * r0, LOCK_RADII[1] * r0 + 1e-6, 0.25)
    max_offset_r = pkb.rotation_radius_mm / (pkb.iris_mm / 2)
    eyes = {p: (_read_strip(st, radii, r0, max_offset_r) if st is not None else {"R": None, "L": None})
            for p, st in strips.items()}

    k = pkb.k
    out: Dict[str, EyeStripGaze] = {}
    prim = eyes["primary"]
    pst = strips["primary"]

    # Straight ahead: the reflex reading (preferred), else the iris position between the corners.
    reflex_nasal: Dict[str, float] = {}
    light: Optional[str] = None
    twin_mismatch = 0.0
    if pst is not None:
        found_reflex, light, twin_mismatch = _reflexes(pst.rgb, prim)
        for e, pt in found_reflex.items():
            ev = prim[e]
            assert ev is not None
            ev.reflex = pt
            reflex_nasal[e] = _nasal(e) * (pt[0] - ev.cx) * pkb.iris_mm / (2 * ev.r)

    def nasal_mm(ev: Optional[_Eye], e: str) -> Optional[float]:
        if ev is None or not (ev.seen_l and ev.seen_r):
            return None
        return _nasal(e) * (ev.cx - (ev.xl + ev.xr) / 2) * pkb.iris_mm / (2 * ev.r)

    def lim_deg(cell: Dict[str, Optional[_Eye]]) -> Optional[Tuple[float, Dict[str, float]]]:
        n = {e: nasal_mm(cell[e], e) for e in ("R", "L")}
        if n["R"] is None or n["L"] is None:
            return None
        return _deg(n["R"], pkb) + _deg(n["L"], pkb), {e: v for e, v in n.items() if v is not None}

    primary_deg: Optional[Tuple[float, float, str]] = None      # (value, error, method)
    p_note: Optional[str] = None
    contradicted = False          # iris evidence and reflexes disagree: no straight-ahead reading at all
    lp = lim_deg(prim)
    if len(reflex_nasal) == 2:
        # The fixing eye (its reflex is its kappa). By iris position first: an eye whose iris covers a
        # corner straight ahead (no white at all beside it, white at the other corner) is the turned
        # one, when the fellow's iris sits between two seen corners; else the eye nearer the middle of
        # its opening, when clearly so. Only then by the reflex nearer the usual kappa — a light off the
        # camera axis moves both reflexes and can pick the wrong eye, which flips eso and exo. A little
        # white beside the iris is not evidence: in a shadowed nasal corner it read a straight eye as
        # turned and the off-axis light as eso (XX01).
        turned = {e: prim[e] is not None and prim[e].turned for e in ("R", "L")}  # type: ignore[union-attr]
        between = {e: prim[e] is not None and prim[e].seen_l and prim[e].seen_r for e in ("R", "L")}  # type: ignore[union-attr]
        fix: Optional[str] = None
        expect = 0                    # the turn the iris evidence shows: +1 eso, −1 exo
        t = "R" if turned["R"] and between["L"] else "L" if turned["L"] and between["R"] else None
        if t is not None:             # one eye turned fully, the fellow's iris between two seen corners
            fix = "L" if t == "R" else "R"
            expect = int(_nasal(t)) * prim[t].turned_toward              # type: ignore[union-attr]
        elif lp is not None and abs(abs(lp[1]["R"]) - abs(lp[1]["L"])) > k * math.sqrt(2) * canthal_mm:
            fix = min(("R", "L"), key=lambda e: abs(lp[1][e]))
            expect = 1 if lp[1]["L" if fix == "R" else "R"] > 0 else -1   # iris toward the nose: eso
        by_iris = fix is not None
        if fix is None:
            fix = min(reflex_nasal, key=lambda e: abs(reflex_nasal[e] - pkb.kappa_pop_mm))
        dev = "L" if fix == "R" else "R"
        if by_iris or abs(reflex_nasal[fix] - pkb.kappa_pop_mm) <= pkb.kappa_max_mm:
            mm_px = pkb.iris_mm / (2 * r0)
            d = reflex_nasal[fix] - reflex_nasal[dev]
            # reflex and centre, both eyes; KB pixel error is in the PHOTO's pixels — an enlarged strip
            # (a small photo) spreads each photo pixel over `scale` strip pixels
            loc = 2 * pkb.landmark_px * max(1.0, pst.scale) * mm_px
            # twin light: each midpoint can be off by half the eyes' pair-spacing difference
            loc = math.hypot(loc, math.sqrt(2) * 0.5 * twin_mismatch * pkb.iris_mm / 2)
            v = pkb.ratio * d
            # Neither iris shows which eye is turned: the reflex nearer the usual kappa is only taken to
            # fix. Reading it as that eye's kappa assumes the patient looks exactly at the light; a look
            # just beside it moves both reflexes alike, which the population-kappa reading
            # (2κ − n_R − n_L) cancels. Without iris evidence neither is preferred: half their spread
            # is an error term (straight eyes looking slightly off the light read as a deviation).
            choice = 0.0
            if not by_iris:
                v_pop = pkb.ratio * (2 * pkb.kappa_pop_mm - reflex_nasal["R"] - reflex_nasal["L"])
                choice = abs(v - v_pop) / 2
            e = math.sqrt((pkb.ratio * loc) ** 2 + (pkb.ratio_sd * abs(d)) ** 2 + pkb.photo_pd ** 2
                          + (pkb.ratio * pkb.kappa_sd_mm) ** 2 + choice ** 2)
            # Iris evidence names the turned eye AND its direction, and the reading skips the kappa check
            # on its word: the reflexes must then show that turn beyond their error. When they do not
            # (a reflex from the lid or the wrong highlight — IN13's exotropic left eye has reflexes that
            # read eso), the two disagree and neither is read — not the iris position either.
            if by_iris and not expect * v > k * e:
                contradicted = True
                p_note = (f"the light reflexes do not show the {'eso' if expect > 0 else 'exo'} turn the iris "
                          f"position shows")
            else:
                deg = math.degrees(math.atan(v / 100))
                primary_deg = (deg, e / _pd_per_deg(deg), "reflex")
        else:
            p_note = "no reflex near the usual position in either eye (light not at the camera?)"
    elif light == "ambiguous":
        p_note = "two reflex spots in one eye and one in the other: the light cannot be told"
    elif pst is not None and any(prim[e] is not None for e in ("R", "L")):
        p_note = "no corneal light reflex in " + ("either eye" if not reflex_nasal else "one eye")
    if primary_deg is None and lp is not None and not contradicted:
        err = math.hypot(*(_deg_err(lp[1][e], canthal_mm, pkb) for e in ("R", "L")))
        primary_deg = (lp[0], err, "iris_position")

    def eye_out(p: str, e: str, ev: Optional[_Eye]) -> EyeStripEye:
        st = strips[p]
        if ev is None or st is None:
            return EyeStripEye(found=False)
        hidden = [s for s, seen in (("image_left", ev.seen_l), ("image_right", ev.seen_r)) if not seen]
        n = nasal_mm(ev, e)
        ux = GAZE_DIRECTION[p][0]
        reaches = None
        if ux != 0:   # patient's right gaze → eyes move toward the image left (unmirrored)
            reaches = (not ev.seen_l and ev.seen_r) if ux > 0 else (not ev.seen_r and ev.seen_l)
            reaches = True if reaches else None      # white still showing: not judged (the end of the white is not the canthus)
        return EyeStripEye(
            found=True, iris_centre_px=_photo_pt(st, ev.cx, ev.cy), iris_radius_px=round(ev.r / st.scale, 1),
            corners_px=(_photo_pt(st, ev.xl, ev.cy), _photo_pt(st, ev.xr, ev.cy)), corner_hidden=hidden,
            nasal_mm=(Measured(value=round(n, 2), error=round(canthal_mm, 2), confidence="LOW") if n is not None else None),
            reflex_px=_photo_pt(st, *ev.reflex) if ev.reflex is not None else None,
            reflex_nasal_mm=round(reflex_nasal[e], 2) if (p == "primary" and e in reflex_nasal) else None,
            reaches_corner=reaches)

    for p in gazes:
        cell = eyes[p]
        dev: Optional[Measured] = None
        method = None
        note = None
        if strips[p] is None:
            note = "eyes not located (no face found to crop the eyes from)"
        elif cell["R"] is None or cell["L"] is None:
            note = "iris not found in " + ("either eye" if cell["R"] is None and cell["L"] is None else
                                           ("the right eye" if cell["R"] is None else "the left eye"))
        elif p == "primary":
            if primary_deg is not None:
                dev, method = _pd(primary_deg[0], primary_deg[1], k), primary_deg[2]
                if dev is None:
                    note, method = UNBOUNDED, None
            else:
                note = p_note or "an iris covers an eye corner and there is no usable reflex"
        else:
            lg = lim_deg(cell)
            if lg is None:
                note = "an iris covers an eye corner: movement only"
            elif primary_deg is not None and lp is not None:
                # anchored: straight-ahead deviation + this photo's change in iris position (corner anatomy cancels)
                ch = math.sqrt(sum(_deg_err(m[e], pkb.landmark_excursion_mm, pkb) ** 2 for m in (lg[1], lp[1]) for e in ("R", "L")))
                dev = _pd(primary_deg[0] + lg[0] - lp[0], math.hypot(primary_deg[1], ch), k)
                method = "reflex_plus_iris_change" if primary_deg[2] == "reflex" else "iris_change"
            else:
                err = math.hypot(*(_deg_err(lg[1][e], canthal_mm, pkb) for e in ("R", "L")))
                dev, method = _pd(lg[0], err, k), "iris_position"
            if lg is not None and dev is None:
                note, method = UNBOUNDED, None
        out[p] = EyeStripGaze(position=p, read=dev is not None, note=note, deviation_pd=dev, method=method,
                              eyes={e: eye_out(p, e, cell[e]) for e in ("R", "L")})

    result = [out[p] for p in gazes]
    image = _grid(strips, eyes, gazes) if with_image else None
    return EyeStripResult(status="READ" if any(g.read for g in result) else "NOT_READ",
                          reason=None if any(g.read for g in result) else "no gaze could be read",
                          summary=_summary(out, k), iris_radius_px=round(r0, 2), gazes=result, image=image,
                          limitations=LIMITATIONS, version=EYESTRIP_VERSION)


# ── wording and picture ────────────────────────────────────────────────────

LABEL = {"primary": "straight ahead", "right": "right", "left": "left", "up": "up", "down": "down",
         "up_right": "up-right", "up_left": "up-left", "down_right": "down-right", "down_left": "down-left"}


def describe(m: Measured, k: float) -> str:
    """'Exo 37 ± 9 PD', or 'Straight (within ± 9 PD)' when |value| ≤ k × error."""
    if abs(m.value) <= k * m.error:
        return f"No clear deviation ({m.value:+.0f} ± {m.error:.0f} PD)"
    return f"{'Eso' if m.value > 0 else 'Exo'} {abs(m.value):.0f} ± {m.error:.0f} PD"


def _summary(out: Dict[str, EyeStripGaze], k: float) -> str:
    p = out.get("primary")
    parts = []
    if p is not None and p.deviation_pd is not None:
        how = "light reflex" if p.method == "reflex" else "iris position"
        parts.append(f"Straight ahead: {describe(p.deviation_pd, k)} ({how}).")
    else:
        parts.append("Straight ahead: not read" + (f" — {p.note}." if p is not None and p.note else "."))
    side = [g for g in out.values() if GAZE_DIRECTION[g.position][0] != 0]
    full = [f"{'right' if e == 'R' else 'left'} eye looking {LABEL[g.position]}"
            for g in side for e in ("R", "L") if g.eyes[e].reaches_corner]
    if side:
        parts.append(f"Reaches the corner: {len(full)} of {2 * len(side)} side-gaze eye movements"
                     + (" (the rest not judged)." if len(full) < 2 * len(side) else "."))
    return " ".join(parts)


def _grid(strips: Dict[str, Optional[_Strip]], eyes: Dict[str, Dict[str, Optional[_Eye]]],
          gazes: Sequence[str]) -> Optional[str]:
    layout = (("up_right", "up", "up_left"), ("right", "primary", "left"), ("down_right", "down", "down_left"))
    tiles = {}
    for p in gazes:
        st = strips[p]
        if st is None:
            continue
        S = DISPLAY_SCALE
        v = cv2.resize(st.rgb, (st.rgb.shape[1] * S, st.rgb.shape[0] * S), interpolation=cv2.INTER_CUBIC)
        for e, col in (("R", (0, 150, 255)), ("L", (255, 150, 0))):
            ev = eyes[p][e]
            if ev is None:
                continue
            c = (int(ev.cx * S), int(ev.cy * S))
            cv2.circle(v, c, int(ev.r * S), col, 2, cv2.LINE_AA)
            cv2.drawMarker(v, c, col, cv2.MARKER_CROSS, 10, 2)
            for x, seen in ((ev.xl, ev.seen_l), (ev.xr, ev.seen_r)):
                cv2.circle(v, (int(x * S), c[1]), 5, (0, 200, 0), -1 if seen else 1, cv2.LINE_AA)
            if ev.reflex is not None:
                cv2.circle(v, (int(ev.reflex[0] * S), int(ev.reflex[1] * S)), 4, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.rectangle(v, (0, 0), (v.shape[1], 22), (20, 20, 20), -1)
        cv2.putText(v, LABEL[p], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles[p] = v
    if not tiles:
        return None
    H = max(t.shape[0] for t in tiles.values())
    W = max(t.shape[1] for t in tiles.values())
    blank = np.full((H, W, 3), 245, np.uint8)
    pad = lambda t: cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, W - t.shape[1], cv2.BORDER_CONSTANT, value=(245, 245, 245))
    rows = [np.hstack([pad(tiles[p]) if p in tiles else blank for p in row]) for row in layout
            if any(p in tiles for p in row)]
    return data_url(np.vstack(rows))
