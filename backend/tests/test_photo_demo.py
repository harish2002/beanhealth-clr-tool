"""The synthetic demo exams (exam.sim.photo_demo) read as each case is meant to."""

import json

from exam.sim.photo_demo import build


def test_demo_cases_read_as_designed(tmp_path):
    rows = {r["id"]: r for r in build(tmp_path)}
    assert rows["normal"]["referral_tier"] == "NORMAL"
    assert rows["exotropia_before"]["referral_tier"] == "ROUTINE"
    assert rows["exotropia_after"]["referral_tier"] == "NORMAL"
    assert "lateral rectus" in rows["sixth_nerve"]["headline"]
    assert "superior oblique" in rows["superior_oblique"]["headline"]
    assert rows["head_turns"]["referral_tier"] == "ROUTINE"
    r = json.loads((tmp_path / "lids_protrusion.json").read_text())
    assert r["eyelid_closure"]["status"] == "OK" and r["protrusion"]["beyond_error"]
    assert r["protrusion"]["difference_mm"]["confidence"] == "LOW"
    t = json.loads((tmp_path / "head_turns.json").read_text())
    assert t["classification"]["protocol"] == "five-direction head-turn"
    c = json.loads((tmp_path / "comparison.json").read_text())
    assert any(ch["beyond_error"] for ch in c["changes"])
    assert json.loads((tmp_path / "index.json").read_text())["synthetic"] is True
