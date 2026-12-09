"""
Before / after comparison of two photo exams (e.g. before and after surgery,
or a follow-up).

An exam's snapshot holds its measured values only (each with its error) —
no images, no name, no date of birth — so the person can keep it on their
own device and load it again later; nothing is stored on the server.

A change is after − before; its error is both errors combined as
independent (conservative: a systematic term both exams share, such as the
Hirschberg ratio, would partly cancel). A change counts only beyond
decision_margin_k × its error, the same rule the engine uses.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

from pydantic import Field

from exam.kb.loader import KnowledgeBase
from exam.models import Measured, Strict
from exam.photos.models import ExamSnapshot, PhotoExamResult

POSITION_LABEL = {
    "primary": "Straight ahead", "right": "Right gaze", "left": "Left gaze", "up": "Up gaze", "down": "Down gaze",
    "up_right": "Up-right gaze", "up_left": "Up-left gaze", "down_right": "Down-right gaze",
    "down_left": "Down-left gaze",
}


class Change(Strict):
    key: str
    label: str
    unit: str
    before: Optional[Measured] = None
    after: Optional[Measured] = None
    change: Optional[Measured] = None          # after − before
    beyond_error: bool = False


class ExamComparison(Strict):
    before_taken_at: str
    after_taken_at: str
    decision_margin_k: float
    changes: List[Change]
    summary: str
    notes: List[str] = Field(default_factory=list)


def _label(key: str) -> tuple[str, str]:
    """Human label and unit of a snapshot key."""
    head, _, field = key.partition(".")
    if head == "cell":
        pos, _, axis = field.partition(".")
        name = POSITION_LABEL.get(pos, pos)
        return (f"{name} — {'horizontal' if axis == 'horizontal_pd' else 'vertical'} deviation", "PD")
    fixed = {
        "tilt.right": ("Head tilt right — vertical deviation", "PD"),
        "tilt.left": ("Head tilt left — vertical deviation", "PD"),
        "posture.face_turn": ("Head posture — face turn", "°"),
        "posture.head_tilt": ("Head posture — head tilt", "°"),
        "posture.chin": ("Head posture — chin up / down", "°"),
        "protrusion.difference": ("Relative protrusion (R − L)", "mm"),
    }
    if key in fixed:
        return fixed[key]
    if head == "lids":
        return (f"Eyelid gap on closing — {'right' if field == 'R' else 'left'} eye", "mm")
    if head == "eye":
        eye, _, what = field.partition(".")
        side = "Right" if eye == "R" else "Left"
        names = {"fissure_height_mm": "lid opening", "scleral_show_mm": "sclera above the iris",
                 "fissure_width_mm": "eye width"}
        return (f"{side} eye — {names.get(what, what)}", "mm")
    return key, ""


def snapshot(result: PhotoExamResult, taken_at: Optional[str] = None) -> ExamSnapshot:
    """The measured values of an exam, each with its error — nothing that identifies the patient."""
    v: Dict[str, Measured] = {}
    for c in result.cells:
        if c.status == "OK" and c.horizontal_pd is not None and c.vertical_pd is not None:
            v[f"cell.{c.position}.horizontal_pd"] = c.horizontal_pd
            v[f"cell.{c.position}.vertical_pd"] = c.vertical_pd
    tilt = result.measurements.tilt
    if tilt is not None:
        for side in ("right", "left"):
            m = getattr(tilt, side)
            if m is not None:
                v[f"tilt.{side}"] = m
    hp = result.head_posture
    if hp is not None and hp.status == "OK":
        for name, m in (("face_turn", hp.face_turn_deg), ("head_tilt", hp.head_tilt_deg), ("chin", hp.chin_deg)):
            if m is not None:
                v[f"posture.{name}"] = m
    lids = result.eyelid_closure
    if lids is not None and lids.status == "OK":
        for e, m in lids.gap_mm.items():
            v[f"lids.{e}"] = m
    pr = result.protrusion
    if pr is not None and pr.status == "OK" and pr.difference_mm is not None:
        v["protrusion.difference"] = pr.difference_mm
    for e, em in result.measurements.eyes.items():
        for name in ("fissure_height_mm", "scleral_show_mm", "fissure_width_mm"):
            m = getattr(em, name)
            if m is not None:
                v[f"eye.{e}.{name}"] = m
    cl = result.classification
    return ExamSnapshot(taken_at=taken_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        protocol=cl.protocol or "", referral_tier=cl.referral_tier, headline=cl.headline,
                        values=v, versions=dict(result.versions))


def compare(before: ExamSnapshot, after: ExamSnapshot, kb: KnowledgeBase) -> ExamComparison:
    """Every value in either exam: before, after, and the change with its error."""
    k = float(kb.threshold("decision_margin_k").value)          # type: ignore[arg-type]
    order = list(before.values) + [key for key in after.values if key not in before.values]
    changes: List[Change] = []
    for key in order:
        b, a = before.values.get(key), after.values.get(key)
        label, unit = _label(key)
        if b is None or a is None:
            changes.append(Change(key=key, label=label, unit=unit, before=b, after=a))
            continue
        d = a.value - b.value
        err = math.hypot(a.error, b.error)
        conf = min((a.confidence, b.confidence), key=lambda c: {"LOW": 0, "MODERATE": 1, "HIGH": 2}[c])
        changes.append(Change(key=key, label=label, unit=unit, before=b, after=a,
                              change=Measured(value=d, error=err, confidence=conf),
                              beyond_error=abs(d) > k * err))
    moved = [c for c in changes if c.beyond_error]
    both = [c for c in changes if c.change is not None]
    if not both:
        summary = "The two exams share no measured value to compare."
    elif moved:
        summary = (f"{len(moved)} of {len(both)} values changed beyond {k:g} × their error: "
                   + "; ".join(f"{c.label} {c.change.value:+.1f} ± {c.change.error:.1f} {c.unit}"  # type: ignore[union-attr]
                               for c in moved[:4]) + ("…" if len(moved) > 4 else "") + ".")
    else:
        summary = f"No value changed beyond {k:g} × its error ({len(both)} compared)."
    notes = ["Changes combine both exams' errors as independent — conservative: a systematic term the "
             "two exams share (the Hirschberg ratio, the method) would partly cancel."]
    if before.versions.get("photo_exam") != after.versions.get("photo_exam"):
        notes.append(f"The exams were analysed by different versions "
                     f"({before.versions.get('photo_exam', '?')} → {after.versions.get('photo_exam', '?')}).")
    return ExamComparison(before_taken_at=before.taken_at, after_taken_at=after.taken_at, decision_margin_k=k,
                          changes=changes, summary=summary, notes=notes)
