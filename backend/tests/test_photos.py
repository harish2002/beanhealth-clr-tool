"""
Tests for the nine-photo examination (exam.photos).

The measurement maths is tested on synthetic observations built from a
simple eye model (each eye's rotation → reflex offset and eye-in-orbit
position), so the expected deviation and ductions are known exactly:

  • an orthotropic patient reads ~0 in every gaze and refers no one;
  • a comitant left exotropia reads the same in every gaze, names the left
    eye and refers;
  • a right CN VI palsy (limited right abduction) is found by the engine,
    and the right lateral rectus is the suspected muscle;
  • a version cancels in the eccentric cells (no target angle needed);
  • a photo whose eyes moved opposite to its label is not measured.

Extraction is tested on a real frontal photo from the test library.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from exam.engine import evaluate
from exam.kb import load_kb
from exam.models import pd_to_degrees
from exam.photos.interpret import classify, draft_entries
from exam.photos.measure import PhotoKB, apply_label_checks, measure_photos
from exam.photos.models import GAZE_DIRECTION, GAZE_POSITIONS, PhotoEye, PhotoObservation
from exam.capture.session import HeadPose

pytestmark = pytest.mark.unit

ECC = 25.0          # degrees of gaze asked by each eccentric photo
KAPPA = 0.4         # mm, both eyes


@pytest.fixture(scope="module")
def kb():
    return load_kb()


@pytest.fixture(scope="module")
def pkb(kb):
    return PhotoKB(kb)


def _eye(right_deg: float, up_deg: float, eye: str, deg_per_mm: float, rot_r: float) -> PhotoEye:
    """An eye rotated right_deg toward the patient's right and up_deg up, seen from the light."""
    right_mm = right_deg / deg_per_mm
    up_mm = up_deg / deg_per_mm
    nasal_turn_mm = -right_mm if eye == "R" else right_mm
    return PhotoEye(
        landmark_centre_px=(0.0, 0.0), landmark_radius_px=40.0, iris_centre_px=(0.0, 0.0), iris_radius_px=40.0,
        edge_points=60, mm_per_px=11.5 / 80.0, reflex_px=(1.0, 1.0),
        reflex_nasal_mm=KAPPA - nasal_turn_mm, reflex_down_mm=up_mm,
        canthi_px=((-60.0, 0.0), (60.0, 0.0)),
        in_orbit_right_mm=rot_r * math.sin(math.radians(right_deg)),
        in_orbit_up_mm=rot_r * math.sin(math.radians(up_deg)),
        landmark_in_orbit_right_mm=rot_r * math.sin(math.radians(right_deg)),
        landmark_in_orbit_up_mm=rot_r * math.sin(math.radians(up_deg)),
        fissure_height_mm=9.0, scleral_show_mm=-2.0)


Deviation = Callable[[str, float, float], Tuple[float, float, float, float]]


def photos(pkb: PhotoKB, deviation: Deviation, mislabel: str = "") -> Dict[str, PhotoObservation]:
    """deviation(position, ux, uy) → (R right°, R up°, L right°, L up°) for each photo."""
    out = {}
    for pos in GAZE_POSITIONS:
        ux, uy = GAZE_DIRECTION[pos]
        rr, ru, lr, lu = deviation(pos, ux, uy)
        if pos == mislabel:
            rr, lr = -rr, -lr
        eyes = {"R": _eye(rr, ru, "R", pkb.deg_per_mm, pkb.rotation_radius_mm),
                "L": _eye(lr, lu, "L", pkb.deg_per_mm, pkb.rotation_radius_mm)}
        out[pos] = PhotoObservation(position=pos, status="OK", width_px=1000, height_px=750,
                                    head_pose=HeadPose(yaw_deg=0, pitch_deg=0, roll_deg=0), roll_deg=0.0, eyes=eyes)
    return out


def ortho(pos, ux, uy):
    return ECC * ux, ECC * uy, ECC * ux, ECC * uy


def left_exo_20(pos, ux, uy):
    d = pd_to_degrees(20)                    # the left eye turned out = toward the patient's left
    return ECC * ux, ECC * uy, ECC * ux - d, ECC * uy


def right_cn6(pos, ux, uy):
    """Right eye fixes in left gaze; in right gaze its abduction stops at 30% (left eye fixes)."""
    r, u = ECC * ux, ECC * uy
    eso = pd_to_degrees(8)                   # small esotropia in primary
    if ux > 0:                               # right gaze: the paretic right eye lags
        return 0.3 * r - eso, u, r, u
    return r - eso, u, r, u


def run(kb, pkb, obs):
    obs = apply_label_checks(obs, pkb)
    m, fix, cells, exc, actions = measure_photos(obs, pkb)
    engine = evaluate(m, kb)
    return m, fix, cells, exc, actions, engine


class TestDeviation:

    def test_orthotropic_reads_zero_everywhere(self, kb, pkb):
        m, fix, cells, *_, engine = run(kb, pkb, photos(pkb, ortho))
        for c in cells:
            assert c.status == "OK"
            assert abs(c.horizontal_pd.value) < 0.2 and abs(c.vertical_pd.value) < 0.2
        assert engine.referral.decision == "NO_REFERRAL"

    def test_version_cancels_in_eccentric_cells(self, kb, pkb):
        cells = run(kb, pkb, photos(pkb, ortho))[2]
        right = next(c for c in cells if c.position == "right")
        assert right.n_right_mm != pytest.approx(right.n_left_mm)     # each eye's reflex moved a lot
        assert right.horizontal_pd.value == pytest.approx(0.0, abs=1e-6)

    def test_comitant_left_exotropia(self, kb, pkb):
        m, fix, cells, exc, actions, engine = run(kb, pkb, photos(pkb, left_exo_20))
        assert fix.eye == "R"
        for c in cells:
            assert c.horizontal_pd.value == pytest.approx(-20.0, abs=0.3)
        cl = classify(m, engine, actions, fix, kb, [])
        assert cl.deviation_type.startswith("Exotropia") and cl.deviating_eye == "L"
        assert engine.referral.decision == "REFER" and cl.referral_tier in ("ROUTINE", "URGENT")
        # One photo per gaze cannot prove two gazes agree within 5 PD: comitance is left open, not claimed.
        comitance = next(f for f in engine.findings if f.rule_id == "comitance")
        assert comitance.status == "INCONCLUSIVE" and not any(
            f.rule_id == "comitance" and f.abnormal and f.status == "REPORTED" for f in engine.findings)

    def test_shared_error_cancels_in_differences(self, kb, pkb):
        from exam.engine.decide import Quantity
        m = run(kb, pkb, photos(pkb, left_exo_20))[0]
        a, b = m.grid.cells["primary"].horizontal_pd, m.grid.cells["right"].horizontal_pd
        q = Quantity.diff("d", a, b, "PD")
        assert q.error < math.hypot(a.error, b.error) * 0.7
        assert q.error >= pkb.photo_pd            # the gaze photo's own error never cancels

    def test_errors_keep_every_term(self, kb, pkb):
        cells = run(kb, pkb, photos(pkb, left_exo_20))[2]
        right = next(c for c in cells if c.position == "right")
        assert set(right.error_terms_pd) == {"photo", "landmarks", "kappa_assumption", "hirschberg_ratio"}
        assert right.error_terms_pd["photo"] == pytest.approx(pkb.photo_pd * math.sqrt(2), rel=1e-3)
        assert right.horizontal_pd.confidence == "MODERATE"


class TestDuctions:

    def test_orthotropic_ductions_are_one(self, kb, pkb):
        m = run(kb, pkb, photos(pkb, ortho))[0]
        for e in ("R", "L"):
            for d in ("abduction", "adduction", "elevation", "depression"):
                assert m.eyes[e].ductions[d].value == pytest.approx(1.0, abs=1e-6)

    def test_right_cn6(self, kb, pkb):
        m, fix, cells, exc, actions, engine = run(kb, pkb, photos(pkb, right_cn6))
        assert m.eyes["R"].ductions["abduction"].value < 0.75
        lr = next(a for a in actions if a.muscle == "R-LR")
        assert lr.state == "UNDERACTING" and lr.nerve == "CN VI"
        found = [f for f in engine.findings if f.rule_id == "cn6_palsy" and f.status == "REPORTED"]
        assert [f.affected_eye for f in found] == ["R"]
        cl = classify(m, engine, actions, fix, kb, draft_entries(engine, kb, ["photo_method_error_pd"]))
        assert any(s.structure == "R-LR" and s.nerve == "CN VI" for s in cl.suspected)
        assert any("duction_limit_fraction" in d for d in cl.draft_values_used)


class TestLabels:

    def test_opposite_gaze_is_not_measured(self, kb, pkb):
        obs = apply_label_checks(photos(pkb, ortho, mislabel="right"), pkb)
        assert "gaze_opposite_to_label" in obs["right"].flags
        cells = measure_photos(obs, pkb)[2]
        assert next(c for c in cells if c.position == "right").status == "INSUFFICIENT_DATA"

    def test_unmoved_eyes_are_not_a_gaze_reading(self, kb, pkb):
        """Nine copies of a straight-ahead photo: every gaze is missing, so the result asks for retakes."""
        still = photos(pkb, lambda pos, ux, uy: (0.0, 0.0, 0.0, 0.0))
        m, fix, cells, exc, actions, engine = run(kb, pkb, still)
        assert {c.reason for c in cells if c.position != "primary"} == {"gaze_not_reached"}
        cl = classify(m, engine, actions, fix, kb, [])
        assert cl.referral_tier == "REPEAT" and "retake" in cl.headline

    def test_primary_only_runs(self, kb, pkb):
        obs = {"primary": photos(pkb, left_exo_20)["primary"]}
        m, fix, cells, exc, actions, engine = run(kb, pkb, obs)
        assert m.grid.cells["primary"].status == "OK"
        assert sum(c.status == "OK" for c in cells) == 1
        assert all(a.state == "NOT_READ" for a in actions)


def side_light(obs: Dict[str, PhotoObservation], shift_mm: float) -> Dict[str, PhotoObservation]:
    """Every reflex moved shift_mm toward the patient's right, as a light beside the camera moves it."""
    out = {}
    for pos, o in obs.items():
        eyes = {e: o.eyes[e].model_copy(update={
            # toward the patient's right is temporal for the right eye, nasal for the left
            "reflex_nasal_mm": o.eyes[e].reflex_nasal_mm + (-shift_mm if e == "R" else shift_mm)})
            for e in ("R", "L")}
        out[pos] = o.model_copy(update={"eyes": eyes})
    return out


class TestLight:
    """No light at the camera: no eye fixes it, so no deviation is read (the 2026-12-05 110 PD false referral)."""

    def test_side_light_reads_no_deviation(self, kb, pkb):
        m, fix, cells, exc, actions, engine = run(kb, pkb, side_light(photos(pkb, ortho), 3.4))
        assert fix.eye is None and fix.kappa_mm is None and fix.refusal == "light_not_at_camera"
        assert "patient's right" in fix.detail and "flash" in fix.detail
        assert {c.reason for c in cells} == {"light_not_at_camera"}
        cl = classify(m, engine, actions, fix, kb, [])
        assert cl.referral_tier == "REPEAT" and "flash" in cl.headline
        assert engine.referral.decision != "REFER"

    def test_small_kappa_shift_still_reads(self, kb, pkb):
        """A light just off the camera axis moves both reflexes a little: the eyes still read straight."""
        fix, cells = run(kb, pkb, side_light(photos(pkb, ortho), 0.3))[1:3]
        assert fix.eye is not None
        assert next(c for c in cells if c.position == "primary").status == "OK"

    def test_squint_keeps_its_fixing_eye(self, kb, pkb):
        """A large deviation moves only the deviating eye's reflex; the fixing eye's stays at kappa."""
        def right_eso_40(pos, ux, uy):
            return ECC * ux - pd_to_degrees(40), ECC * uy, ECC * ux, ECC * uy
        m, fix, cells, *_ = run(kb, pkb, photos(pkb, right_eso_40))
        assert fix.eye == "L" and fix.refusal is None
        assert m.grid.cells["primary"].horizontal_pd.value == pytest.approx(40.0, abs=0.5)


class TestReflexChecks:

    def test_glint_disagreeing_with_iris_position_is_not_read(self, kb, pkb):
        """Straight eyes, but the right eye's 'reflex' is a glint 4 mm temporal: ~53 PD that the irises do not show."""
        obs = photos(pkb, ortho)
        p = obs["primary"]
        eyes = dict(p.eyes)
        eyes["R"] = eyes["R"].model_copy(update={"reflex_nasal_mm": KAPPA - 4.0})
        obs["primary"] = p.model_copy(update={"eyes": eyes})
        m, fix, cells, exc, actions, engine = run(kb, pkb, obs)
        c = next(c for c in cells if c.position == "primary")
        assert fix.eye == "L"
        assert c.status == "INSUFFICIENT_DATA" and c.reason == "reflex_disagrees_with_iris_position"
        assert abs(c.orbit_nasal_mm) < 0.1 and c.orbit_expected_mm > pkb.orbit_tolerance_mm
        assert engine.referral.decision != "REFER"

    @staticmethod
    def _low_res(obs, mm_per_px):
        """The same eyes on a photo with few pixels across the iris."""
        return {pos: o.model_copy(update={"eyes": {e: v.model_copy(update={"mm_per_px": mm_per_px})
                                                   for e, v in o.eyes.items()}}) for pos, o in obs.items()}

    def test_kappa_gate_allows_for_pixel_error(self, kb, pkb):
        """Both reflexes 1.3 mm from kappa (a lid-biased limbus): refused on a sharp photo, read on a coarse one."""
        obs = photos(pkb, ortho)
        p = obs["primary"]
        off = pkb.kappa_max_mm + 0.3
        eyes = {e: v.model_copy(update={"reflex_nasal_mm": pkb.kappa_pop_mm, "reflex_down_mm": -off})
                for e, v in p.eyes.items()}
        obs["primary"] = p.model_copy(update={"eyes": eyes})
        assert run(kb, pkb, obs)[1].refusal == "light_not_at_camera"
        coarse = self._low_res(obs, 0.7)            # 0.5 px is 0.35 mm here: 1.3 mm is within k × error
        assert run(kb, pkb, coarse)[1].eye is not None

    def test_orbit_gate_allows_for_pixel_error(self, kb, pkb):
        """A miss just past the tolerance is refused on a sharp photo, read when a pixel is 0.75 mm."""
        obs = photos(pkb, ortho)
        p = obs["primary"]
        eyes = dict(p.eyes)
        eyes["R"] = eyes["R"].model_copy(update={"reflex_nasal_mm": KAPPA - 3.8})   # expected ≈ 4.6 mm, orbit 0
        obs["primary"] = p.model_copy(update={"eyes": eyes})
        c = next(c for c in run(kb, pkb, obs)[2] if c.position == "primary")
        assert c.reason == "reflex_disagrees_with_iris_position"
        c = next(c for c in run(kb, pkb, self._low_res(obs, 0.75))[2] if c.position == "primary")
        assert c.status == "OK"

    def test_real_deviation_agrees_with_iris_position(self, kb, pkb):
        cells = run(kb, pkb, photos(pkb, left_exo_20))[2]
        for c in cells:
            assert c.status == "OK"
            assert abs(c.orbit_nasal_mm - c.orbit_expected_mm) < 0.5

    def test_ambiguous_primary_reflex_never_refers(self, kb, pkb):
        """Two bright spots in the primary photo: every cell reads κ from it, so all go LOW and nothing refers."""
        obs = photos(pkb, left_exo_20)
        obs["primary"] = obs["primary"].model_copy(update={"flags": ["ambiguous_reflex_L"]})
        m, fix, cells, exc, actions, engine = run(kb, pkb, obs)
        assert all(c.confidence == "LOW" and "ambiguous_reflex" in c.confidence_reasons for c in cells)
        assert engine.referral.decision != "REFER"


class TestCoverageWording:
    """An empty pattern list from a few measured gazes is 'not assessed', never 'none found'."""

    def test_full_exam_says_none_found(self, kb, pkb):
        m, fix, cells, exc, actions, engine = run(kb, pkb, photos(pkb, ortho))
        cl = classify(m, engine, actions, fix, kb, [])
        assert cl.positions_measured == 9 and cl.muscles_read == 12
        assert cl.patterns == [] and cl.patterns_note in ("None found",
                                                          "None confirmed — some stay inconclusive within measurement error")
        assert cl.suspected_note == "None indicated by the measurements."

    def test_primary_only_says_not_assessed(self, kb, pkb):
        obs = {"primary": photos(pkb, ortho)["primary"]}
        m, fix, cells, exc, actions, engine = run(kb, pkb, obs)
        cl = classify(m, engine, actions, fix, kb, [])
        assert cl.positions_measured == 1 and cl.muscles_read == 0
        assert cl.patterns_note == "Not assessed — only 1 of 9 gaze positions measured"
        assert "1 of 9" in cl.suspected_note and "None found" not in cl.suspected_note

    def test_unread_primary_is_not_called_no_deviation(self, kb, pkb):
        m, fix, cells, exc, actions, engine = run(kb, pkb, side_light(photos(pkb, ortho), 3.4))
        cl = classify(m, engine, actions, fix, kb, [])
        assert cl.positions_measured == 0 and cl.size_tier is None
        assert cl.deviation_type.startswith("Not measured")
        assert cl.patterns_note.startswith("Not assessed")


def edge_not_traced(o: PhotoObservation) -> PhotoObservation:
    """The photo refused because the iris edge could not be traced: only the face-mesh landmarks remain."""
    keep = ("landmark_centre_px", "landmark_radius_px", "canthi_px",
            "landmark_in_orbit_right_mm", "landmark_in_orbit_up_mm")
    eyes = {e: PhotoEye(**{k: getattr(o.eyes[e], k) for k in keep}, edge_refusal="too few edge points")
            for e in ("R", "L")}
    return o.model_copy(update={"status": "REFUSED", "refusal": "iris_edge_not_found", "eyes": eyes, "flags": []})


class TestFaceMeshMovement:
    """The iris edge is often hidden in exactly the photos that test a muscle: read the movement from the face mesh."""

    def test_untraced_photo_still_gives_eye_movement(self, kb, pkb):
        obs = photos(pkb, ortho)
        obs["right"] = edge_not_traced(obs["right"])
        m, fix, cells, exc, actions, engine = run(kb, pkb, obs)
        g = next(x for x in exc if x.position == "right")
        assert g.status == "OK" and g.source == "face_mesh"
        assert next(c for c in cells if c.position == "right").status == "INSUFFICIENT_DATA"   # no deviation from it
        d = m.eyes["R"].ductions["abduction"]
        assert d.value == pytest.approx(1.0, abs=1e-6) and d.confidence == "LOW"
        assert d.error > m.eyes["R"].ductions["elevation"].error                     # the larger face-mesh error
        assert next(c for c in cells if c.position == "up").status == "OK"          # traced pairs stay MODERATE
        assert m.eyes["R"].ductions["elevation"].confidence == "MODERATE"

    def test_face_mesh_palsy_is_shown_but_never_refers(self, kb, pkb):
        obs = photos(pkb, right_cn6)
        obs["right"] = edge_not_traced(obs["right"])
        m, fix, cells, exc, actions, engine = run(kb, pkb, obs)
        lr = next(a for a in actions if a.muscle == "R-LR")
        assert lr.state == "UNDERACTING" and lr.ratio.confidence == "LOW" and "face-mesh" in lr.detail
        assert not any(f.rule_id == "cn6_palsy" and f.status == "REPORTED" and f.confidence != "LOW"
                       for f in engine.findings)
        cl = classify(m, engine, actions, fix, kb, [])
        assert all(s.confidence == "LOW" for s in cl.suspected if s.structure == "R-LR")


FIXTURE = Path(__file__).parent / "fixtures" / "photos_daylight_no_flash_2026-12-05.json"


def test_daylight_9gaze_composite_never_refers(kb, pkb):
    """Regression: straight eyes, daylight, no flash (9Gaze composite) once read 109.8 PD eso and URGENT."""
    import json
    raw = json.loads(FIXTURE.read_text())["observations"]
    obs = {pos: PhotoObservation.model_validate(o) for pos, o in raw.items()}
    m, fix, cells, exc, actions, engine = run(kb, pkb, obs)
    assert fix.refusal == "light_not_at_camera" and "patient's right" in fix.detail
    assert engine.referral.decision != "REFER"
    cl = classify(m, engine, actions, fix, kb, [])
    assert cl.referral_tier == "REPEAT" and "flash" in cl.headline
    assert cl.positions_measured == 0 and cl.patterns_note.startswith("Not assessed")


class TestComposite:

    @staticmethod
    def montage(footer: int, gap_rgb=(170, 210, 240)):
        """A 3 × 3 grid of 120 × 100 noise tiles with 3 px light-blue gaps, then a white footer with text and a logo."""
        import numpy as np
        rng = np.random.default_rng(0)
        th, tw, g = 120, 100, 3
        h, w = 3 * th + 4 * g, 3 * tw + 4 * g
        img = np.empty((h + footer, w, 3), np.uint8)
        img[:h] = gap_rgb
        for r in range(3):
            for c in range(3):
                y, x = g + r * (th + g), g + c * (tw + g)
                img[y:y + th, x:x + tw] = rng.integers(20, 200, (th, tw, 3), dtype=np.uint8)
        img[h:] = 255
        if footer:
            img[h + 20:h + 34, w - 160:w - 20] = 30          # "Date: Dec 05, 2026"
            img[h + 50:h + 90, w - 60:w - 20] = (40, 120, 200)   # logo
        return img, th, tw

    def test_footer_is_not_split_into_the_tiles(self):
        import numpy as np
        from exam.photos.composite import PAPER_LEVEL, split_composite
        img, th, tw = self.montage(footer=110)
        tiles = split_composite(img)
        for pos, t in tiles.items():
            assert abs(t.shape[0] - th) <= 4 and abs(t.shape[1] - tw) <= 4, (pos, t.shape)
            assert (t.min(axis=2) >= PAPER_LEVEL).mean() < 0.01, pos     # no page or footer in any tile

    def test_plain_grid_unchanged(self):
        from exam.photos.composite import split_composite
        img, th, tw = self.montage(footer=0)
        tiles = split_composite(img)
        assert all(abs(t.shape[0] - th) <= 4 and abs(t.shape[1] - tw) <= 4 for t in tiles.values())


TEST_IMAGE = Path(__file__).parent / "test_images" / "success_reference" / "clr_both_eyes.jpg"


@pytest.mark.skipif(not TEST_IMAGE.exists(), reason="reference photo not available")
def test_extract_real_photo(kb):
    import numpy as np
    from PIL import Image
    from exam.photos import examine_photos
    try:
        img = np.asarray(Image.open(TEST_IMAGE).convert("RGB"))
    except PermissionError:
        pytest.skip("reference photo not readable here")
    r = examine_photos({"primary": img}, kb=kb)
    o = r.photos[0].observation
    assert o.status == "OK", o.refusal_detail
    for e in ("R", "L"):
        assert o.eyes[e].iris_radius_px and o.eyes[e].reflex_px is not None
    assert r.photos[0].images.strip.startswith("data:image/jpeg;base64,")
    assert r.cells[0].status == "OK"


def test_api_needs_a_primary_photo():
    from fastapi.testclient import TestClient
    from main import app
    r = TestClient(app).post("/exam/photos/analyse")
    assert r.status_code == 422 and "primary" in r.json()["detail"]


# ─────────────────────────────────────────────────────────────
# Several photos per gaze, averaged (exam.photos.fuse)
# ─────────────────────────────────────────────────────────────

def nudge(o: PhotoObservation, take: int, nasal_mm: float = 0.0, flags=()) -> PhotoObservation:
    """Another photo of the same position: the right eye's reflex moved by nasal_mm (photo noise)."""
    eyes = dict(o.eyes)
    eyes["R"] = eyes["R"].model_copy(update={"reflex_nasal_mm": eyes["R"].reflex_nasal_mm + nasal_mm})
    return o.model_copy(update={"take": take, "eyes": eyes, "flags": [*o.flags, *flags]})


def fused(obs: Dict[str, PhotoObservation], spread_mm: float, n: int = 3, flags_on: Tuple[int, ...] = ()
          ) -> Dict[str, PhotoObservation]:
    from exam.photos.fuse import fuse_takes
    offsets = [0.0, spread_mm, -spread_mm][:n]
    return {pos: fuse_takes([nudge(o, i + 1, d, ("ambiguous_reflex_R",) if i in flags_on else ())
                             for i, d in enumerate(offsets)]) for pos, o in obs.items()}


class TestRepeatPhotos:

    def test_average_keeps_the_reading(self, kb, pkb):
        one = run(kb, pkb, photos(pkb, left_exo_20))[2]
        three = run(kb, pkb, fused(photos(pkb, left_exo_20), 0.05))[2]
        for a, b in zip(one, three):
            assert b.takes == 3 and b.primary_takes == 3
            assert b.horizontal_pd.value == pytest.approx(a.horizontal_pd.value, abs=0.05)

    def test_three_consistent_photos_shrink_the_photo_error(self, kb, pkb):
        one = {c.position: c for c in run(kb, pkb, photos(pkb, ortho))[2]}
        three = {c.position: c for c in run(kb, pkb, fused(photos(pkb, ortho), 0.01))[2]}
        for pos in ("primary", "right", "up_left"):
            assert three[pos].error_terms_pd["photo"] == pytest.approx(one[pos].error_terms_pd["photo"] / math.sqrt(3), abs=1e-3)
            assert three[pos].horizontal_pd.error < one[pos].horizontal_pd.error
            # every term is still there
            assert set(three[pos].error_terms_pd) == set(one[pos].error_terms_pd)

    def test_scattered_photos_are_not_more_precise_than_they_look(self, kb, pkb):
        """Photos that disagree set the error themselves: the KB floor is not used when the spread is larger."""
        three = {c.position: c for c in run(kb, pkb, fused(photos(pkb, ortho), 0.5))[2]}
        from exam.photos.fuse import fuse_takes
        o = photos(pkb, ortho)["right"]
        f = fuse_takes([nudge(o, 1), nudge(o, 2, 0.5), nudge(o, 3, -0.5)])
        spread_pd = pkb.ratio * f.scatter_mm["reflex_sum_h"]
        assert spread_pd > pkb.photo_pd
        assert three["right"].error_terms_pd["photo"] >= spread_pd / math.sqrt(3) - 1e-9

    def test_ambiguous_photo_is_left_out_when_a_clear_one_exists(self, kb, pkb):
        obs = photos(pkb, ortho)
        from exam.photos.fuse import fuse_takes
        o = obs["primary"]
        f = fuse_takes([nudge(o, 1, 3.0, ("ambiguous_reflex_R",)), nudge(o, 2), nudge(o, 3)])
        assert f.takes == 2 and "ambiguous_reflex_R" not in f.flags
        assert f.eyes["R"].reflex_nasal_mm == pytest.approx(o.eyes["R"].reflex_nasal_mm)
        g = fuse_takes([nudge(o, 1, 0.0, ("ambiguous_reflex_R",)), nudge(o, 2, 0.0, ("ambiguous_reflex_R",))])
        assert "ambiguous_reflex_R" in g.flags          # only ambiguous photos: still LOW

    def test_duplicate_photo_is_not_averaged(self, kb, pkb):
        from exam.photos.fuse import fuse_takes
        o = photos(pkb, ortho)["primary"]
        dup = o.model_copy(update={"take": 2, "flags": ["duplicate_photo"]})
        assert fuse_takes([nudge(o, 1), dup]).takes == 1

    def test_refused_photo_does_not_enter_the_average(self, kb, pkb):
        from exam.photos.fuse import fuse_takes
        o = photos(pkb, ortho)["primary"]
        refused = o.model_copy(update={"status": "REFUSED", "refusal": "iris_edge_not_found", "take": 2})
        f = fuse_takes([nudge(o, 1), refused])
        assert f.status == "OK" and f.takes == 1

    def test_excursion_error_shrinks_with_repeats(self, kb, pkb):
        one = {g.position: g for g in run(kb, pkb, photos(pkb, ortho))[3]}
        three = {g.position: g for g in run(kb, pkb, fused(photos(pkb, ortho), 0.0))[3]}
        assert three["right"].error_mm == pytest.approx(one["right"].error_mm / math.sqrt(3))

    def test_five_pd_incomitance_needs_less_with_three_photos(self, kb, pkb):
        """The point of the change: the gaze-to-gaze margin (k × own error) is smaller."""
        def diff_error(cells):
            c = {x.position: x for x in cells}
            a, b = c["right"].horizontal_pd, c["left"].horizontal_pd
            own = lambda m: math.sqrt(max(m.error ** 2 - sum(v ** 2 for v in m.shared.values()), 0.0))
            return math.hypot(own(a), own(b))
        one = diff_error(run(kb, pkb, photos(pkb, ortho))[2])
        three = diff_error(run(kb, pkb, fused(photos(pkb, ortho), 0.01))[2])
        assert three < 0.7 * one


def test_api_refuses_more_than_three_photos_per_position():
    from fastapi.testclient import TestClient
    from main import app
    f = ("p.png", b"\x89PNG\r\n\x1a\n" + b"0" * 10, "image/png")
    r = TestClient(app).post("/exam/photos/analyse", files=[("primary", f)] * 4)
    assert r.status_code == 422 and "At most 3" in r.json()["detail"]


def test_api_does_not_average_a_photo_with_itself():
    """The same photo uploaded twice: both shown, counted once."""
    from fastapi.testclient import TestClient
    from main import app
    try:
        data = TEST_IMAGE.read_bytes()
    except PermissionError:
        pytest.skip("reference photo not readable here")
    f = ("p.jpg", data, "image/jpeg")
    r = TestClient(app).post("/exam/photos/analyse?images=false", files=[("primary", f), ("primary", f)])
    assert r.status_code == 200, r.text[:300]
    body = r.json()
    assert [p["observation"]["take"] for p in body["photos"]] == [1, 2]
    # The same file twice is one measurement, not two: flagged, and the error does not shrink.
    assert "duplicate_photo" in body["photos"][1]["observation"]["flags"]
    assert body["positions"][0]["takes"] == 1 and body["cells"][0]["takes"] == 1


class TestEdgeStretch:
    """A faint, small iris (a journal figure, a dim clinic photo) is traced once its region is stretched."""

    @staticmethod
    def _faint_eye(r: float = 10.0, iris: int = 96, sclera: int = 112):
        import cv2
        img = np.full((80, 80), sclera, np.uint8)
        cv2.circle(img, (40, 40), int(r), iris, -1, lineType=cv2.LINE_AA)
        return cv2.GaussianBlur(img, (0, 0), 1.2)

    def test_faint_edge_needs_the_stretch(self):
        from exam.photos.extract import _trace_edge
        from pipeline.module2_iris_edge import _accept, fit_iris_edge
        g = self._faint_eye()
        assert _accept(fit_iris_edge(g, (40.0, 40.0), 10.0), (40.0, 40.0), 10.0) is not None
        fit = _trace_edge(g, (41.0, 39.0), 10.0)
        assert _accept(fit, (41.0, 39.0), 10.0) is None
        assert abs(fit.centre[0] - 40.0) < 0.5 and abs(fit.centre[1] - 40.0) < 0.5   # the edge did not move
        assert abs(fit.radius - 10.0) < 0.8

    def test_flat_region_gives_no_edge(self):
        from exam.photos.extract import _trace_edge
        assert _trace_edge(np.full((80, 80), 100, np.uint8), (40.0, 40.0), 10.0) is None


def ambiguous_primary(obs: Dict[str, PhotoObservation], wrong: Tuple[float, float]) -> Dict[str, PhotoObservation]:
    """The primary photo's reflexes as two light arrangements: config 0 the true one, config 1 = (R, L) nasal mm."""
    from exam.photos.models import ReflexReading
    p = obs["primary"]
    eyes = {}
    for e, n_wrong in zip("RL", wrong):
        t = p.eyes[e]
        hyps = [ReflexReading(point_px=(0.0, 0.0), nasal_mm=t.reflex_nasal_mm, down_mm=t.reflex_down_mm, light="single", config=0),
                ReflexReading(point_px=(1.0, 0.0), nasal_mm=n_wrong, down_mm=t.reflex_down_mm, light="single", config=1)]
        eyes[e] = t.model_copy(update={"reflex_nasal_mm": None, "reflex_down_mm": None, "reflex_px": None,
                                       "reflex_hypotheses": hyps})
    return {**obs, "primary": p.model_copy(update={"eyes": eyes, "flags": ["ambiguous_reflex_R", "ambiguous_reflex_L"]})}


class TestAmbiguousReflexes:
    """Two lights on the cornea (a twin flash, a lamp): read only what the iris position agrees with."""

    def test_iris_position_picks_the_true_light(self, kb, pkb):
        """A left exotropia whose second light would read as a large esotropia: the irises say exo."""
        obs = ambiguous_primary(photos(pkb, left_exo_20), wrong=(KAPPA, -4.0))
        m, fix, cells, exc, actions, engine = run(kb, pkb, obs)
        primary = cells[0]
        assert fix.eye == "R" and primary.status == "OK"
        assert primary.horizontal_pd.value == pytest.approx(-20, abs=1.0)
        assert primary.confidence == "LOW"
        assert engine.referral.decision != "REFER"

    def test_opposite_readings_the_iris_cannot_split_are_not_read(self, kb, pkb):
        """Both arrangements fit the iris position but point opposite ways: no deviation, no type named."""
        obs = ambiguous_primary(photos(pkb, ortho), wrong=(KAPPA, KAPPA + 0.25))
        obs = {**obs, "primary": obs["primary"].model_copy(update={"eyes": {
            e: o.model_copy(update={"reflex_hypotheses": [
                o.reflex_hypotheses[0].model_copy(update={"nasal_mm": KAPPA + (0.0 if e == "R" else -0.25)}),
                o.reflex_hypotheses[1]]}) for e, o in obs["primary"].eyes.items()}})}
        m, fix, cells, exc, actions, engine = run(kb, pkb, obs)
        assert fix.refusal == "ambiguous_reflex" and fix.kappa_mm is None
        assert all(c.status == "INSUFFICIENT_DATA" for c in cells)

    def test_a_reading_just_past_the_gate_is_not_ruled_out(self, kb, pkb):
        """
        Straight irises; one arrangement reads eso and misses them by 3.8 mm
        (inside the gate), the other reads exo and misses by 4.4 mm (just
        outside). The irises cannot tell them apart: not read, rather than
        eso by default (a low-resolution CVI exotropia read +32 PD this way).
        """
        def h_mm(miss):                      # the left reflex shift whose deviation misses straight irises by `miss`
            return math.degrees(math.asin(miss / pkb.rotation_radius_mm)) / pkb.deg_per_mm
        obs = ambiguous_primary(photos(pkb, ortho), wrong=(KAPPA, KAPPA + h_mm(4.4)))
        obs = {**obs, "primary": obs["primary"].model_copy(update={"eyes": {
            e: o.model_copy(update={"reflex_hypotheses": [
                o.reflex_hypotheses[0].model_copy(update={"nasal_mm": KAPPA - (h_mm(3.8) if e == "L" else 0.0)}),
                o.reflex_hypotheses[1]]}) for e, o in obs["primary"].eyes.items()}})}
        m, fix, cells, exc, actions, engine = run(kb, pkb, obs)
        assert fix.refusal == "ambiguous_reflex"
        assert all(c.status == "INSUFFICIENT_DATA" for c in cells)

    def test_choice_spread_is_an_error_term(self, kb, pkb):
        """Two arrangements that agree in direction: the closer one is read, the other's distance is in the error."""
        obs = ambiguous_primary(photos(pkb, left_exo_20), wrong=(KAPPA, KAPPA + 1.2))
        m, fix, cells, exc, actions, engine = run(kb, pkb, obs)
        primary = cells[0]
        assert primary.status == "OK" and primary.horizontal_pd.value < 0
        assert "reflex_choice" in primary.error_terms_pd and primary.error_terms_pd["reflex_choice"] > 0


class TestEyeStripPadding:

    def test_points_map_back_from_an_upscaled_padded_strip(self, monkeypatch):
        """A face found only after the last fallback (×3, bottom-heavy pad) lands on the strip's own pixels."""
        from exam.photos import extract as X
        strip = np.zeros((40, 100, 3), np.uint8)
        scale, top, bottom, left, right = X.PADDINGS[-1]
        seen = []

        def fake(img):
            seen.append(img.shape[:2])
            if len(seen) < len(X.PADDINGS) + 1:
                return None
            t, l = int(40 * scale * top), int(100 * scale * left)
            return np.array([[l + 30.0 * scale, t + 20.0 * scale, 6.0 * scale]])
        monkeypatch.setattr(X, "face_landmarks", fake)
        pts, padded = X._mesh(strip)
        assert padded and pts[0].tolist() == pytest.approx([30.0, 20.0, 6.0])
        assert seen[-1][0] > 40 * scale                    # the strip was upscaled and padded


class TestFissureWidth:

    def test_width_is_canthus_to_canthus_at_the_iris_scale(self, kb, pkb):
        m = run(kb, pkb, photos(pkb, ortho))[0]
        w = m.eyes["R"].fissure_width_mm
        assert w is not None
        assert w.value == pytest.approx(120.0 * 11.5 / 80.0)            # 120 px between the canthi
        assert w.error > pkb.lid_mm                                     # lid error plus both canthi's pixel error
        assert w.confidence == "MODERATE"

    def test_face_mesh_scale_is_low_confidence(self, pkb):
        from exam.photos.measure import fissure_width
        eye = _eye(0, 0, "R", pkb.deg_per_mm, pkb.rotation_radius_mm).model_copy(update={"mm_per_px": None})
        w = fissure_width(eye, pkb)
        assert w is not None and w.confidence == "LOW"
        assert w.value == pytest.approx(120.0 * pkb.iris_mm / 80.0)


# ─────────────────────────────────────────────────────────────
# Monocular fixation: each eye's kappa from a cover photo
# ─────────────────────────────────────────────────────────────

def with_kappas(obs: Dict[str, PhotoObservation], kR: float, kL: float) -> Dict[str, PhotoObservation]:
    """The same patient whose eyes' kappas are kR and kL (mm nasal) instead of KAPPA."""
    shift = {"R": kR - KAPPA, "L": kL - KAPPA}
    return {pos: o.model_copy(update={"eyes": {
        e: eye.model_copy(update={"reflex_nasal_mm": eye.reflex_nasal_mm + shift[e]}) for e, eye in o.eyes.items()}})
        for pos, o in obs.items()}


def cover(pkb: PhotoKB, covered: str, kappa_open: float, down_open: float = 0.0, takes: int = 1) -> PhotoObservation:
    """A cover photo: `covered` eye behind a hand, the other looking at the light (its reflex at its kappa)."""
    open_eye = "L" if covered == "R" else "R"
    eye = _eye(0, 0, open_eye, pkb.deg_per_mm, pkb.rotation_radius_mm).model_copy(
        update={"reflex_nasal_mm": kappa_open, "reflex_down_mm": down_open})
    hidden = eye.model_copy(update={"iris_centre_px": None, "iris_radius_px": None, "mm_per_px": None,
                                    "reflex_px": None, "reflex_nasal_mm": None, "reflex_down_mm": None,
                                    "in_orbit_right_mm": None, "in_orbit_up_mm": None, "reflex_refusal": "covered"})
    return PhotoObservation(position=f"cover_{covered}", status="OK", width_px=1000, height_px=750,
                            head_pose=HeadPose(yaw_deg=0, pitch_deg=0, roll_deg=0), roll_deg=0.0,
                            eyes={open_eye: eye, covered: hidden}, takes=takes)


class TestCoverPhotos:

    def test_each_eyes_kappa_is_read_from_its_cover_photo(self, kb, pkb):
        obs = {**photos(pkb, ortho), "cover_L": cover(pkb, "L", 0.35), "cover_R": cover(pkb, "R", 0.45)}
        fix = run(kb, pkb, obs)[1]
        assert fix.eye_kappa["R"].status == "OK" and fix.eye_kappa["R"].position == "cover_L"
        assert fix.eye_kappa["R"].nasal_mm.value == pytest.approx(0.35)
        assert fix.eye_kappa["L"].nasal_mm.value == pytest.approx(0.45)
        assert fix.eye_kappa["R"].nasal_mm.error > pkb.photo_pd / pkb.ratio      # one photo + landmarks

    def test_equal_kappas_tighten_the_kappa_term(self, kb, pkb):
        """The measurement and the population prior together are more precise than the prior alone."""
        obs = {**photos(pkb, ortho), "cover_L": cover(pkb, "L", KAPPA), "cover_R": cover(pkb, "R", KAPPA)}
        fix, cells = run(kb, pkb, obs)[1:3]
        assert fix.kappa_difference_h.value == pytest.approx(0.0, abs=1e-9)
        assert fix.kappa_difference_h.error < pkb.kappa_sd_mm
        right = next(c for c in cells if c.position == "right")
        assert set(right.error_terms_pd) == {"photo", "landmarks", "kappa_difference", "hirschberg_ratio"}
        plain = next(c for c in run(kb, pkb, photos(pkb, ortho))[2] if c.position == "right")
        assert right.error_terms_pd["kappa_difference"] < plain.error_terms_pd["kappa_assumption"]
        assert all(abs(c.horizontal_pd.value) < 0.2 for c in cells)

    def test_unequal_kappas_no_longer_read_as_a_squint(self, kb, pkb):
        """Straight eyes, kappa 0.3 / 0.9 mm: assumed equal it reads ≈ 7 PD exo; measured it reads ≈ 0."""
        straight = with_kappas(photos(pkb, ortho), 0.3, 0.9)
        assumed = run(kb, pkb, straight)[2][0]
        assert assumed.horizontal_pd.value < -5
        obs = {**straight, "cover_L": cover(pkb, "L", 0.3, takes=2), "cover_R": cover(pkb, "R", 0.9, takes=2)}
        fix, cells = run(kb, pkb, obs)[1:3]
        assert fix.kappa_difference_h.value == pytest.approx(0.6)                # beyond the prior: used alone
        assert "used alone" in fix.kappa_difference_detail
        for c in cells:
            assert abs(c.horizontal_pd.value) < 0.3
            assert abs(c.horizontal_pd.value) < 2 * c.horizontal_pd.error       # within its own error of 0

    def test_open_eye_not_on_the_light_is_not_a_kappa(self, kb, pkb):
        obs = {**photos(pkb, ortho), "cover_L": cover(pkb, "L", 2.5), "cover_R": cover(pkb, "R", KAPPA)}
        fix, cells = run(kb, pkb, obs)[1:3]
        assert fix.eye_kappa["R"].status == "NOT_MEASURED" and fix.eye_kappa["R"].reason == "not_fixating_light"
        assert fix.kappa_difference_h is None and "assumed equal" in fix.kappa_difference_detail
        assert "kappa_assumption" in next(c for c in cells if c.position == "right").error_terms_pd

    def test_one_cover_photo_is_shown_not_used(self, kb, pkb):
        obs = {**photos(pkb, ortho), "cover_R": cover(pkb, "R", KAPPA)}
        fix = run(kb, pkb, obs)[1]
        assert fix.eye_kappa["L"].status == "OK" and fix.eye_kappa["R"].reason == "not_uploaded"
        assert fix.kappa_difference_h is None

    def test_no_cover_photos_changes_nothing(self, kb, pkb):
        fix = run(kb, pkb, photos(pkb, ortho))[1]
        assert fix.eye_kappa == {} and fix.kappa_difference_h is None and fix.kappa_difference_detail is None

    def test_vertical_kappa_difference_is_removed(self, kb, pkb):
        """The left eye's reflex sits 0.5 mm lower even when it fixes: not a vertical squint."""
        straight = {pos: o.model_copy(update={"eyes": {**o.eyes, "L": o.eyes["L"].model_copy(
            update={"reflex_down_mm": o.eyes["L"].reflex_down_mm + 0.5})}}) for pos, o in photos(pkb, ortho).items()}
        three = {"cover_L": cover(pkb, "L", KAPPA, 0.0, takes=3), "cover_R": cover(pkb, "R", KAPPA, 0.5, takes=3)}
        cells = run(kb, pkb, {**straight, **three})[2]
        assert all(abs(c.vertical_pd.value) < 0.3 for c in cells)
        # One photo per eye is too noisy to overrule the population prior: mostly shrunk back to "equal".
        one = {"cover_L": cover(pkb, "L", KAPPA, 0.0), "cover_R": cover(pkb, "R", KAPPA, 0.5)}
        fix = run(kb, pkb, {**straight, **one})[1]
        assert -0.5 < fix.kappa_difference_v.value < -0.0 and "combined" in fix.kappa_difference_detail

    def test_repeat_cover_photos_average_the_open_eye(self, pkb):
        from exam.photos.fuse import fuse_takes
        a, b = cover(pkb, "L", 0.3), cover(pkb, "L", 0.5).model_copy(update={"take": 2})
        f = fuse_takes([a, b])
        assert f.takes == 2 and f.eyes["R"].reflex_nasal_mm == pytest.approx(0.4)
        assert f.eyes["L"].reflex_nasal_mm is None
        assert f.scatter_mm["reflex_n_R"] == pytest.approx(math.sqrt(0.02))

    def test_visible_eye_labelled_covered_is_refused(self, kb):
        from PIL import Image
        from exam.photos.extract import extract_photo
        try:
            img = np.asarray(Image.open(TEST_IMAGE).convert("RGB"))
        except PermissionError:
            pytest.skip("reference photo not readable here")
        o, _ = extract_photo(img, "cover_R", kb)
        assert o.status == "REFUSED" and o.refusal == "covered_eye_visible"


# ─────────────────────────────────────────────────────────────
# Head posture (habitual, against the straightened straight-ahead photo)
# ─────────────────────────────────────────────────────────────

def posture_photo(obs: Dict[str, PhotoObservation], yaw: float, pitch: float, roll: float,
                  primary_pose=(0.0, 0.0, 0.0)) -> Dict[str, PhotoObservation]:
    """The patient's own posture as a head_posture photo; the primary photo's pose is primary_pose."""
    py, pp, pr = primary_pose
    primary = obs["primary"].model_copy(update={"head_pose": HeadPose(yaw_deg=py, pitch_deg=pp, roll_deg=pr)})
    posture = obs["primary"].model_copy(update={"position": "head_posture",
                                                "head_pose": HeadPose(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)})
    return {**obs, "primary": primary, "head_posture": posture}


class TestHeadPosture:

    def test_face_turn_and_tilt_are_read_against_straight_ahead(self, kb, pkb):
        from exam.photos.measure import head_posture
        obs = posture_photo(photos(pkb, ortho), yaw=-14.0, pitch=1.0, roll=9.0, primary_pose=(2.0, 6.0, 1.0))
        hp = head_posture(apply_label_checks(obs, pkb), pkb)
        assert hp.status == "OK"
        assert hp.face_turn_deg.value == pytest.approx(-16.0)       # toward the patient's left
        assert hp.head_tilt_deg.value == pytest.approx(8.0)         # toward the right shoulder
        assert hp.chin_deg.value == pytest.approx(-5.0)             # the mesh's pitch offset cancels
        assert hp.face_turn_deg.error == pytest.approx(pkb.head_pose_deg)
        assert hp.beyond_error == ["face_turn", "head_tilt"]        # 5° chin is within 2 × 2.5°
        assert "face turned 16°" in hp.summary and "patient's left" in hp.summary and "right shoulder" in hp.summary

    def test_straight_posture_is_within_error(self, kb, pkb):
        from exam.photos.measure import head_posture
        hp = head_posture(posture_photo(photos(pkb, ortho), 1.0, -2.0, 0.5), pkb)
        assert hp.beyond_error == [] and "within measurement error" in hp.summary

    def test_posture_photo_is_not_flagged_head_moved(self, kb, pkb):
        obs = apply_label_checks(posture_photo(photos(pkb, ortho), 20.0, 0.0, 0.0), pkb)
        assert "head_moved" not in obs["head_posture"].flags

    def test_without_primary_it_is_not_measured(self, pkb):
        from exam.photos.measure import head_posture
        obs = posture_photo(photos(pkb, ortho), 10.0, 0.0, 0.0)
        hp = head_posture({"head_posture": obs["head_posture"]}, pkb)
        assert hp.status == "NOT_MEASURED" and hp.reason == "no_straight_ahead_photo"

    def test_no_posture_photo_gives_none(self, pkb):
        from exam.photos.measure import head_posture
        assert head_posture(photos(pkb, ortho), pkb) is None


class TestProtocolCoverage:
    """The report names the protocol the photos amount to, not always 'of 9'."""

    def test_protocol_name(self):
        from exam.photos.models import GAZE_POSITIONS, protocol_name
        assert protocol_name(GAZE_POSITIONS) == "nine-gaze"
        assert protocol_name(["primary", "right", "left", "up", "down", "tilt_right"]) == "five-gaze"
        assert protocol_name(["primary", "right", "left"]) == "custom 3-gaze"

    def test_five_gaze_note_says_not_photographed(self):
        from exam.engine.findings import EngineResult
        from exam.photos.interpret import _coverage_notes
        engine = EngineResult.model_construct(findings=[])
        patterns, suspected = _coverage_notes(engine, 5, 9, 4, 12, shot=5, protocol="five-gaze")
        assert "five-gaze" in patterns and "4 gaze position(s) were not photographed" in patterns
        assert "5 of 5 photographed (five-gaze)" in suspected

    def test_nine_gaze_note_unchanged(self):
        from exam.engine.findings import EngineResult
        from exam.photos.interpret import _coverage_notes
        engine = EngineResult.model_construct(findings=[])
        patterns, _ = _coverage_notes(engine, 7, 9, 12, 12)
        assert patterns == "Not assessed — only 7 of 9 gaze positions measured"


# ─────────────────────────────────────────────────────────────
# Eyelid closure (eyes gently closed)
# ─────────────────────────────────────────────────────────────

def lids_photo(obs: Dict[str, PhotoObservation], ratio_r: float, ratio_l: float) -> Dict[str, PhotoObservation]:
    """An eyes-closed photo with the given lid gap ÷ canthal width per eye."""
    o = obs["primary"]
    eyes = {"R": o.eyes["R"].model_copy(update={"lid_gap_ratio": ratio_r}),
            "L": o.eyes["L"].model_copy(update={"lid_gap_ratio": ratio_l})}
    return {**obs, "lids_closed": o.model_copy(update={"position": "lids_closed", "eyes": eyes})}


class TestEyelidClosure:

    def test_closed_and_open_gap(self, kb, pkb):
        from exam.photos.measure import eyelid_closure, fissure_width
        obs = lids_photo(photos(pkb, ortho), ratio_r=0.01, ratio_l=0.25)
        lc = eyelid_closure(obs, pkb)
        width = fissure_width(obs["primary"].eyes["L"], pkb)
        assert lc.status == "OK"
        assert lc.gap_mm["L"].value == pytest.approx(0.25 * width.value)
        assert lc.gap_mm["L"].confidence == "LOW"
        assert lc.gap_mm["R"].error >= pkb.lid_mm                 # never below the lid landmark error
        assert lc.beyond_error == ["L"]
        assert "right eye: closed within measurement error" in lc.summary
        assert "left eye: gap" in lc.summary

    def test_needs_the_straight_ahead_photo(self, kb, pkb):
        from exam.photos.measure import eyelid_closure
        obs = lids_photo(photos(pkb, ortho), 0.0, 0.0)
        del obs["primary"]
        lc = eyelid_closure(obs, pkb)
        assert lc.status == "NOT_MEASURED" and lc.reason == "no_straight_ahead_photo"

    def test_absent_without_photo(self, kb, pkb):
        from exam.photos.measure import eyelid_closure
        assert eyelid_closure(photos(pkb, ortho), pkb) is None

    def test_reads_no_reflex(self):
        from exam.photos.models import reflex_eyes
        assert reflex_eyes("lids_closed") == ()

    def test_lid_gap_ratio_from_contours(self):
        from exam.landmarks.eye import LidAperture
        from exam.photos.extract import lid_gap_ratio
        canthi = ((0.0, 0.0), (30.0, 0.0))
        xs = [0.0, 7.5, 15.0, 22.5, 30.0]
        open_ = LidAperture(upper=tuple((x, -5 + abs(15 - x) / 3) for x in xs),
                            lower=tuple((x, 5 - abs(15 - x) / 3) for x in xs), canthi=canthi)
        shut = LidAperture(upper=tuple((x, 0.5) for x in xs), lower=tuple((x, 0.0) for x in xs), canthi=canthi)
        assert lid_gap_ratio(open_) == pytest.approx(10.0 / 30.0, abs=0.01)
        assert lid_gap_ratio(shut) == 0.0                          # crossed contours count as closed


# ─────────────────────────────────────────────────────────────
# Five-direction head turns (eyes on the light, head turns)
# ─────────────────────────────────────────────────────────────

class TestHeadTurns:

    def test_each_turn_stands_in_for_the_gaze_the_eyes_hold(self):
        from exam.photos.models import HEAD_TURN_GAZE
        assert HEAD_TURN_GAZE == {"head_turn_right": "left", "head_turn_left": "right",
                                  "head_turn_up": "down", "head_turn_down": "up"}

    def test_protocol_name(self):
        from exam.photos.models import protocol_name
        five = ["primary", "right", "left", "up", "down"]
        assert protocol_name(five, ["right", "left", "up", "down"]) == "five-direction head-turn"
        assert protocol_name(five, ["left"]) == "five-gaze, 1 by head turn"
        assert protocol_name(five) == "five-gaze"

    def test_turned_gaze_is_not_flagged_for_head_movement(self, kb, pkb):
        obs = photos(pkb, ortho)
        left = obs["left"].model_copy(update={"head_pose": HeadPose(yaw_deg=25.0, pitch_deg=0, roll_deg=0),
                                             "flags": ["from_head_turn"]})
        moved = obs["right"].model_copy(update={"head_pose": HeadPose(yaw_deg=-25.0, pitch_deg=0, roll_deg=0)})
        out = apply_label_checks({**obs, "left": left, "right": moved}, pkb)
        assert "head_moved" not in out["left"].flags
        assert "head_moved" in out["right"].flags


@pytest.mark.skipif(not TEST_IMAGE.exists(), reason="reference photo not available")
def test_head_turn_photo_is_read_as_its_gaze(kb):
    import numpy as np
    from PIL import Image
    from exam.photos import examine_photos
    try:
        img = np.asarray(Image.open(TEST_IMAGE).convert("RGB"))
    except PermissionError:
        pytest.skip("reference photo not readable here")
    r = examine_photos({"primary": img, "head_turn_right": img[:, ::-1].copy()}, kb=kb, with_images=False)
    by_pos = {p.position: p for p in r.positions}
    assert "head_turn_right" not in by_pos and "left" in by_pos
    assert "from_head_turn" in by_pos["left"].flags
    assert "head_moved" not in by_pos["left"].flags


# ─────────────────────────────────────────────────────────────
# Relative protrusion (tilted-head photo)
# ─────────────────────────────────────────────────────────────

def protrusion_photo(obs: Dict[str, PhotoObservation], pitch: float, lift_r_px: float) -> Dict[str, PhotoObservation]:
    """Primary facing the camera; a chin-up photo with the right iris lifted by lift_r_px against its canthi."""
    p = obs["primary"]
    eyes = dict(p.eyes)
    r = eyes["R"]
    c = r.iris_centre_px or r.landmark_centre_px
    eyes["R"] = r.model_copy(update={"iris_centre_px": (c[0], c[1] - lift_r_px)})
    view = p.model_copy(update={"position": "protrusion_view", "eyes": eyes,
                                "head_pose": HeadPose(yaw_deg=0, pitch_deg=pitch, roll_deg=0)})
    return {**obs, "protrusion_view": view}


class TestProtrusion:

    def test_lifted_right_iris_reads_right_more_prominent(self, kb, pkb):
        from exam.photos.measure import protrusion, fissure_width
        import math as m
        obs = protrusion_photo(photos(pkb, ortho), pitch=30.0, lift_r_px=40.0)
        pr = protrusion(obs, pkb)
        assert pr.status == "OK" and pr.source == "protrusion_view"
        r = obs["primary"].eyes["R"]
        (ax, ay), (bx, by) = r.canthi_px
        mm = 40.0 * fissure_width(r, pkb).value / m.hypot(bx - ax, by - ay)
        assert pr.difference_mm.value == pytest.approx(mm / m.sin(m.radians(30.0)), rel=0.02)
        assert pr.difference_mm.confidence == "LOW" and pr.difference_mm.error > 0
        assert pr.beyond_error and "right eye sits" in pr.summary

    def test_equal_eyes_are_within_error(self, kb, pkb):
        from exam.photos.measure import protrusion
        pr = protrusion(protrusion_photo(photos(pkb, ortho), pitch=30.0, lift_r_px=0.0), pkb)
        assert pr.status == "OK" and abs(pr.difference_mm.value) < 1e-6 and not pr.beyond_error

    def test_needs_a_real_tilt(self, kb, pkb):
        from exam.photos.measure import protrusion
        pr = protrusion(protrusion_photo(photos(pkb, ortho), pitch=2.0, lift_r_px=10.0), pkb)
        assert pr.status == "NOT_MEASURED" and pr.reason == "head_not_tilted"

    def test_absent_without_photo(self, kb, pkb):
        from exam.photos.measure import protrusion
        assert protrusion(photos(pkb, ortho), pkb) is None


# ─────────────────────────────────────────────────────────────
# Before / after comparison
# ─────────────────────────────────────────────────────────────

class TestCompare:

    @staticmethod
    def snap(values, taken="2026-01-01T00:00:00+00:00", version="1.10.0"):
        from exam.photos.models import ExamSnapshot
        from exam.models import Measured
        return ExamSnapshot(taken_at=taken, values={k: Measured(value=v, error=e, confidence="MODERATE")
                                                    for k, (v, e) in values.items()},
                            versions={"photo_exam": version})

    def test_change_beyond_k_error_counts(self, kb):
        from exam.photos.compare import compare
        before = self.snap({"cell.primary.horizontal_pd": (30.0, 3.0), "cell.primary.vertical_pd": (0.0, 2.0)})
        after = self.snap({"cell.primary.horizontal_pd": (4.0, 3.0), "cell.primary.vertical_pd": (1.0, 2.0)})
        r = compare(before, after, kb)
        h = next(c for c in r.changes if c.key == "cell.primary.horizontal_pd")
        assert h.change.value == pytest.approx(-26.0) and h.change.error == pytest.approx(math.hypot(3, 3))
        assert h.beyond_error and "Straight ahead" in h.label and h.unit == "PD"
        v = next(c for c in r.changes if c.key == "cell.primary.vertical_pd")
        assert not v.beyond_error
        assert "1 of 2 values changed" in r.summary

    def test_value_in_one_exam_only_has_no_change(self, kb):
        from exam.photos.compare import compare
        r = compare(self.snap({"lids.R": (1.0, 0.5)}), self.snap({"protrusion.difference": (2.0, 1.0)}, version="1.11.0"), kb)
        assert all(c.change is None for c in r.changes) and len(r.changes) == 2
        assert "share no measured value" in r.summary
        assert any("different versions" in n for n in r.notes)

    def test_snapshot_holds_no_images_or_identity(self, kb, pkb):
        from exam.photos.models import ExamSnapshot
        fields = set(ExamSnapshot.model_fields)
        assert not fields & {"name", "patient", "images", "photos", "birth_date", "age"}


def test_compare_endpoint_stores_nothing_and_returns_changes():
    from fastapi.testclient import TestClient
    from main import app
    snap = lambda v: {"kind": "beanhealth-photo-exam-snapshot", "taken_at": "2026-01-01T00:00:00+00:00",
                      "values": {"cell.primary.horizontal_pd": {"value": v, "error": 2.0, "confidence": "MODERATE"}}}
    r = TestClient(app).post("/exam/photos/compare", json={"before": snap(20.0), "after": snap(2.0)})
    assert r.status_code == 200, r.text
    c = r.json()["changes"][0]
    assert c["beyond_error"] and c["change"]["value"] == pytest.approx(-18.0)
    bad = TestClient(app).post("/exam/photos/compare", json={"before": {"kind": "other"}, "after": snap(1.0)})
    assert bad.status_code == 422


def test_a_muscle_ratio_outside_the_band_is_never_normal(pkb: PhotoKB):
    """A wide error that reaches 1.0 does not make a short movement normal (XX20: 0.38 ± 0.36 was NORMAL)."""
    from exam.photos.measure import muscle_actions
    from exam.photos.models import EyeExcursion, GazeExcursion

    def gaze(r_down: float, l_down: float, error_mm: float) -> Dict[str, GazeExcursion]:
        eyes = {"R": EyeExcursion(right_mm=-1.0, up_mm=-r_down, along_mm=0.0, degrees=0.0),
                "L": EyeExcursion(right_mm=-1.0, up_mm=-l_down, along_mm=0.0, degrees=0.0)}
        return {"down_left": GazeExcursion(position="down_left", status="OK", eyes=eyes,
                                           source="iris_edge", error_mm=error_mm)}

    def row(ex: Dict[str, GazeExcursion]):
        return next(m for m in muscle_actions(ex, pkb) if m.muscle == "R-SO")

    wide = row(gaze(0.9, 2.36, 0.75))                  # ratio ≈ 0.38, error ≈ 0.34
    assert wide.ratio.value < pkb.limit
    assert wide.state == "INCONCLUSIVE" and "within 0.75" not in wide.detail
    assert row(gaze(2.3, 2.36, 0.05)).state == "NORMAL"
    assert row(gaze(0.9, 2.36, 0.05)).state == "UNDERACTING"
