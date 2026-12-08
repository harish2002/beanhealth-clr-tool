"""exam.photos.scale: every photo read at the straight-ahead mm scale."""

from exam.photos.models import PhotoEye, PhotoObservation
from exam.photos.scale import reference_fissure_mm, rescale_to_primary

IRIS_MM = 11.7


def _eye(fissure_px: float, iris_r_px: float, orbit_mm: float) -> PhotoEye:
    return PhotoEye(landmark_centre_px=(0.0, 0.0), landmark_radius_px=iris_r_px, iris_radius_px=iris_r_px,
                    mm_per_px=IRIS_MM / (2 * iris_r_px), canthi_px=((0.0, 0.0), (fissure_px, 0.0)),
                    in_orbit_right_mm=orbit_mm, landmark_in_orbit_right_mm=orbit_mm, reflex_nasal_mm=orbit_mm)


def _obs(pos: str, eye: PhotoEye) -> PhotoObservation:
    return PhotoObservation(position=pos, status="OK", width_px=1000, height_px=800, eyes={"R": eye, "L": eye})


def test_eccentric_photo_takes_the_primary_scale():
    # Straight ahead: iris radius 66 px, fissure 300 px. Side gaze: the traced
    # iris shrinks to 41 px but the fissure (same camera, same distance) does not.
    primary = _obs("primary", _eye(300.0, 66.0, 0.0))
    side_scale = IRIS_MM / (2 * 41.0)
    true_shift_px = 80.0
    side = _obs("right", _eye(300.0, 41.0, true_shift_px * side_scale))
    out = rescale_to_primary({"primary": [primary], "right": [side]}, IRIS_MM)
    e = out["right"][0].eyes["R"]
    expected = true_shift_px * IRIS_MM / (2 * 66.0)
    assert abs(e.in_orbit_right_mm - expected) < 1e-9
    assert abs(e.reflex_nasal_mm - expected) < 1e-9
    assert abs(e.landmark_in_orbit_right_mm - expected) < 1e-9
    assert abs(e.mm_per_px - IRIS_MM / 132.0) < 1e-12
    # The primary itself is unchanged.
    assert out["primary"][0].eyes["R"].mm_per_px == primary.eyes["R"].mm_per_px


def test_scale_follows_distance_through_the_fissure():
    primary = _obs("primary", _eye(300.0, 66.0, 0.0))
    closer = _obs("up", _eye(330.0, 50.0, 1.0))     # 10% larger in the frame
    out = rescale_to_primary({"primary": [primary], "up": [closer]}, IRIS_MM)
    ref = reference_fissure_mm([primary], IRIS_MM)["R"]
    assert abs(out["up"][0].eyes["R"].mm_per_px - ref / 330.0) < 1e-12


def test_no_primary_leaves_photos_unchanged():
    side = _obs("right", _eye(300.0, 41.0, 5.0))
    out = rescale_to_primary({"right": [side]}, IRIS_MM)
    assert out["right"][0] is side
