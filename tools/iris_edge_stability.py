"""
Re-crop stability test for the photo tool's iris-edge centre (Module 2b).

Re-frames each photo 12 ways and runs Modules 1–5 on every crop. The
exposure never changes, so any spread in the horizontal reading across crops
is software scatter. Runs once per iris-edge colour channel, so a channel can
be chosen on evidence (see IRIS_EDGE_CHANNEL in backend/utils/constants.py).

Photos are read from a folder outside the repo; nothing is written back to
the repo (patient images never enter it).

usage (from backend/):
    PYTHONPATH=. venv/bin/python ../tools/iris_edge_stability.py <photo_dir> [channel ...]
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

logging.disable(logging.CRITICAL)

from pipeline.module1_detection import detect_and_crop_eyes          # noqa: E402
from pipeline.module2_iris_edge import EDGE_CHANNELS, refine_with_iris_edge  # noqa: E402
from pipeline.module2_pupil import localise_pupils                   # noqa: E402
from pipeline.module3_clr import detect_clr                          # noqa: E402
from pipeline.module4_displacement import compute_displacement       # noqa: E402
from pipeline.module5_asymmetry import compute_asymmetry_and_angle   # noqa: E402
from utils.constants import CLR_MAX_DIST_IRIS_RADII_EDGE, FULL_RES_MAX_DIMENSION  # noqa: E402
from utils.image_utils import downscale_if_needed                    # noqa: E402

CROPS = [  # fractions trimmed off (left, top, right, bottom)
    (0, 0, 0, 0), (.05, 0, 0, 0), (0, .05, 0, 0), (0, 0, .05, 0), (0, 0, 0, .05), (.1, .1, 0, 0),
    (0, 0, .1, .1), (.08, 0, .08, 0), (0, .1, 0, .1), (.12, .05, .03, .1), (.03, .12, .1, .05),
    (.15, .15, .15, .15),
]
# The photo-upload route's reflex settings (main.py, test calibration): saved
# photos show a smaller, dimmer reflex than a live torch.
UPLOAD_CLR = dict(min_area_ratio=0.0003, max_area_ratio=0.25, min_peak_brightness=180.0)


def horizontal_pd(img: np.ndarray, channel: str) -> float:
    """Signed horizontal reading (PD, + nasal BAV) for one framing, as the upload route computes it."""
    full = downscale_if_needed(img, max_dim=FULL_RES_MAX_DIMENSION)
    work = downscale_if_needed(full)
    det = detect_and_crop_eyes(work)
    pr = localise_pupils(left_crop=det.left_crop, right_crop=det.right_crop,
                         left_iris_landmarks_orig=det.left_iris_landmarks,
                         right_iris_landmarks_orig=det.right_iris_landmarks,
                         left_crop_box=det.left_crop_box, right_crop_box=det.right_crop_box)
    c = refine_with_iris_edge(full, full.shape[1] / work.shape[1], det, pr, channel=channel)
    clr = detect_clr(left_crop=det.left_crop, right_crop=det.right_crop,
                     left_iris_radius=c.left_iris_radius, right_iris_radius=c.right_iris_radius,
                     left_pupil=c.left_pupil, right_pupil=c.right_pupil,
                     max_dist_iris_radii=CLR_MAX_DIST_IRIS_RADII_EDGE, **UPLOAD_CLR)
    d = compute_displacement(left_pupil=c.left_pupil, right_pupil=c.right_pupil,
                             left_clr=clr.left_clr, right_clr=clr.right_clr,
                             left_iris_radius=c.left_iris_radius, right_iris_radius=c.right_iris_radius,
                             upstream_flags=c.flags + clr.flags, head_roll_deg=det.head_roll_deg or 0.0)
    a = compute_asymmetry_and_angle(d.left_displacement_norm, d.right_displacement_norm,
                                    upstream_flags=d.flags, left_dx=d.left_dx, left_dy=d.left_dy,
                                    right_dx=d.right_dx, right_dy=d.right_dy,
                                    left_iris_radius=c.left_iris_radius, right_iris_radius=c.right_iris_radius,
                                    horizontal_only=True)
    return math.copysign(a.asymmetry_pd, a.bav_nasal)


def main() -> None:
    photo_dir = Path(sys.argv[1])
    channels = sys.argv[2:] or list(EDGE_CHANNELS)
    photos = sorted(p for p in photo_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    sds: dict = {ch: [] for ch in channels}
    for photo in photos:
        img0 = np.asarray(Image.open(photo).convert("RGB"))
        h, w = img0.shape[:2]
        for ch in channels:
            pds, refusals = [], []
            for (l, t, r, b) in CROPS:
                crop = np.ascontiguousarray(img0[int(t * h):h - int(b * h), int(l * w):w - int(r * w)])
                try:
                    pds.append(horizontal_pd(crop, ch))
                except Exception as e:                      # a refusal is reported, not hidden
                    refusals.append(str(getattr(e, "code", type(e).__name__)))
            if pds:
                sds[ch].append(float(np.std(pds)))
                print(f"{photo.stem:12s} {ch:11s} {len(pds):2d}/{len(CROPS)} median {np.median(pds):6.1f} PD"
                      f"  range {max(pds) - min(pds):4.1f}  sd {np.std(pds):4.2f}", flush=True)
            else:
                print(f"{photo.stem:12s} {ch:11s} refused on every crop: {sorted(set(refusals))}", flush=True)
    print("\nmean SD across measured photos:")
    for ch in channels:
        print(f"  {ch:11s} {np.mean(sds[ch]):.2f} PD" if sds[ch] else f"  {ch:11s} -")


if __name__ == "__main__":
    main()
