"""
BeanHealth CLR — Nine-photo examination: plain-language classification
======================================================================

Reads the rules engine's findings and the per-muscle actions into the words
a referral letter uses: what deviation, how large, comitant or not, which
pattern, which muscle / nerve it points to, and how soon to refer.

It adds no clinical rule of its own. Every threshold behind a finding is the
engine's (KB); muscle names and nerves come from the KB muscle table; the
size tiers from the screening KB's severity thresholds; ICD-10 codes from
the screening KB; and the referral tiers and timeframes are the project's
referral table (CLAUDE.md §4 module 6, utils/constants.py), the same the
single-photo screen uses. Wording stays "consistent with" / "suggests":
decision support, not a diagnosis.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from exam.engine.findings import EngineResult, Finding
from exam.kb.derive import fellow
from exam.kb.loader import KnowledgeBase
from exam.models import ExamMeasurements, Measured, lowest_confidence, pd_to_degrees
from exam.photos.models import (GAZE_POSITIONS, Classification, FixingEye, MuscleAction, SuspectedCause,
                               protocol_name)
from utils.constants import REFERRAL_TEXT, TIMEFRAME

EYE_WORD = {"R": "right", "L": "left"}
# Which muscle's primary action a duction direction tests is read from the KB
# muscle table (_muscles_for); these are only the engine's direction names.
DIRECTIONS = ("abduction", "adduction", "elevation", "depression")


def _muscles_for(kb: KnowledgeBase, action: str) -> List[str]:
    return [code for code, m in kb.muscles.items() if action in m.actions.primary]


def _eye_of(param: str, affected: Optional[str]) -> Optional[str]:
    if affected is None:
        return None
    return affected if param == "affected" else fellow(affected)


def _severity(kb: KnowledgeBase, degrees: float) -> str:
    t = {s.id: float(s.value) for s in kb.screening.severity_thresholds}   # type: ignore[arg-type]
    if degrees >= t["severity_severe_deg"]:
        return "SEVERE"
    if degrees >= t["severity_moderate_deg"]:
        return "MODERATE"
    if degrees >= t["severity_mild_deg"]:
        return "MILD"
    return "NORMAL"


def _rules_out_squint(kb: KnowledgeBase, h: Optional[Measured], v: Optional[Measured]) -> bool:
    """Every read axis stays below the mild-severity bound even at value ± k × error."""
    k = float(kb.scalar("decision_margin_k").value)                         # type: ignore[arg-type]
    bound = {s.id: float(s.value) for s in kb.screening.severity_thresholds}["severity_mild_deg"]  # type: ignore[arg-type]
    return all(abs(pd_to_degrees(abs(x.value) + k * x.error)) < bound for x in (h, v) if x is not None)


def _reading(h: Optional[Measured], v: Optional[Measured]) -> str:
    parts = [f"{name} {x.value:+.0f} ± {x.error:.0f} PD" for name, x in (("horizontal", h), ("vertical", v)) if x is not None]
    return ", ".join(parts)


def _icd(kb: KnowledgeBase, condition: str) -> Optional[str]:
    for e in kb.screening.icd10:
        if e.value.condition == condition:
            return f"{e.value.code} ({condition}; {e.review_status.replace('_', ' ')})"
    return None


def _reported(engine: EngineResult, rule_id: str) -> List[Finding]:
    return [f for f in engine.findings if f.rule_id == rule_id and f.status == "REPORTED"]


def _structures(f: Finding, kb: KnowledgeBase) -> List[SuspectedCause]:
    """Muscles (and their nerves) a REPORTED pattern rests on: limited ductions and the 3-step muscle."""
    out: List[SuspectedCause] = []
    for o in f.features:
        if o.state != "PRESENT":
            continue
        if o.feature == "duction_limited":
            eye = _eye_of(o.params.get("eye", "affected"), f.affected_eye)
            for code in _muscles_for(kb, o.params["direction"]):
                m = kb.muscles[code]
                out.append(SuspectedCause(
                    label=f"{EYE_WORD.get(eye or '', '').capitalize()} {m.name.lower()} — limited {o.params['direction']}",
                    structure=f"{eye}-{code}", nerve=m.nerve, eye=eye, basis=[f.label, o.detail],   # type: ignore[arg-type]
                    confidence=f.confidence, status="SUPPORTED"))
        elif o.feature == "parks_isolates_muscle" and f.affected_eye:
            code = o.params["muscle"]
            m = kb.muscles[code]
            out.append(SuspectedCause(
                label=f"{EYE_WORD[f.affected_eye].capitalize()} {m.name.lower()} weakness (3-step test)",
                structure=f"{f.affected_eye}-{code}", nerve=m.nerve, eye=f.affected_eye,      # type: ignore[arg-type]
                basis=[f.label, o.detail], confidence=f.confidence, status="SUPPORTED"))
    if not out and f.rule_id == "parks_3_step" and f.muscle and "-" in f.muscle:
        eye, code = f.muscle.split("-", 1)
        m = kb.muscles.get(code) if hasattr(kb.muscles, "get") else None
        if m is not None and eye in EYE_WORD:
            out.append(SuspectedCause(
                label=f"{EYE_WORD[eye].capitalize()} {m.name.lower()} weakness (3-step test)",
                structure=f.muscle, nerve=m.nerve, eye=eye, basis=[f.label, f.wording],   # type: ignore[arg-type]
                confidence=f.confidence, status="SUPPORTED"))
    return out


def classify(m: ExamMeasurements, engine: EngineResult, actions: Sequence[MuscleAction], fix: FixingEye,
             kb: KnowledgeBase, draft_ids: Sequence[str],
             photographed: Optional[Sequence[str]] = None, turned: Sequence[str] = ()) -> Classification:
    primary = m.grid.cells["primary"]                                     # type: ignore[index]
    h, v = primary.horizontal_pd, primary.vertical_pd
    dir_h = next(iter(_reported(engine, "direction_horizontal")), None)
    dir_v = next(iter(_reported(engine, "direction_vertical")), None)

    parts: List[str] = []
    icd: List[str] = []
    deviating: Optional[str] = None
    if dir_h is not None and dir_h.abnormal and h is not None:
        kind = "esotropia" if h.value > 0 else "exotropia"
        deviating = fellow(fix.eye) if fix.eye else None
        parts.append(kind.capitalize())
        code = _icd(kb, kind)
        if code:
            icd.append(code)
    if dir_v is not None and dir_v.abnormal and v is not None:
        parts.append("right hypertropia" if v.value > 0 else "left hypertropia")
        code = _icd(kb, "hypertropia")
        if code:
            icd.append(code)
    primary_read = h is not None or v is not None
    if parts:
        deviation_type = " with ".join(parts)
    elif primary_read and _rules_out_squint(kb, h, v):
        deviation_type = "No manifest deviation measured in primary gaze"
    elif primary_read:
        # Not distinguishable from zero, yet the error is wide enough to hide a squint:
        # "no deviation" would reassure on a reading that cannot.
        k = float(kb.scalar("decision_margin_k").value)                     # type: ignore[arg-type]
        deviation_type = ("Undetermined — the straight-ahead reading is within its decision margin "
                          f"({_reading(h, v)}; a deviation counts only beyond {k:g} × its ± error); "
                          "retake for a closer reading")
    else:
        deviation_type = "Not measured — the straight-ahead photo gave no reading"

    largest_deg = max((abs(pd_to_degrees(x.value)) for x in (h, v) if x is not None), default=0.0)
    size: Optional[str] = (_severity(kb, largest_deg) if parts else "NORMAL") if primary_read else None

    comitance = "Not determined"
    c = next((f for f in engine.findings if f.rule_id == "comitance"), None)
    if c is not None and c.status == "REPORTED":
        comitance = "Incomitant (changes with gaze)" if c.abnormal else "Comitant (stable across gaze)"
    elif c is not None:
        comitance = "Undetermined — the gaze-to-gaze differences are within measurement error"

    patterns = [f"{f.label}{' (' + EYE_WORD[f.affected_eye] + ' eye)' if f.affected_eye else ''}"
                for f in engine.findings
                if f.status == "REPORTED" and f.abnormal and f.kind in ("pattern", "red_flag")]

    suspected: List[SuspectedCause] = []
    for f in engine.findings:
        if f.status != "REPORTED" or not f.abnormal or f.kind not in ("pattern", "red_flag"):
            continue
        structs = _structures(f, kb)
        if structs:
            suspected.extend(structs)
        else:
            suspected.append(SuspectedCause(label=f.label, structure=f.rule_id, eye=f.affected_eye,   # type: ignore[arg-type]
                                            basis=[f.wording], confidence=f.confidence, status="SUPPORTED"))
    for a in actions:
        if a.state in ("UNDERACTING", "OVERACTING") and a.ratio is not None:
            eye = a.muscle.split("-")[0]
            word = "underaction" if a.state == "UNDERACTING" else "overaction"
            if any(s.structure == a.muscle for s in suspected):
                continue
            suspected.append(SuspectedCause(
                label=f"{EYE_WORD[eye].capitalize()} {a.name.lower()} {word}", structure=a.muscle,
                nerve=a.nerve, eye=eye, basis=[f"{a.gaze} gaze: {a.detail}"],    # type: ignore[arg-type]
                confidence=a.ratio.confidence, status="POSSIBLE"))

    ref = engine.referral
    if ref.decision == "REFER":
        tier = "URGENT" if ref.urgent or size == "SEVERE" else "ROUTINE"
        text, timeframe = f"{REFERRAL_TEXT[tier]}. {ref.advice}", TIMEFRAME[tier]
    elif ref.decision == "REPEAT_TEST":
        tier, text, timeframe = "REPEAT", ref.advice, "Repeat the photos before referring"
    else:
        tier, text, timeframe = "NORMAL", f"{REFERRAL_TEXT['NORMAL']}. {ref.advice}", TIMEFRAME["NORMAL"]

    if tier == "URGENT":
        headline = f"Urgent referral — {deviation_type.lower()}"
    elif tier == "ROUTINE":
        headline = f"Refer to ophthalmology — {deviation_type.lower()}"
    elif tier == "REPEAT":
        missing = [g.replace("_", " ") for g in engine.quality.insufficient_positions]
        if missing:
            headline = f"Add or retake the photos for: {', '.join(missing)} — the gaze comparisons need them"
            text = (f"{len(missing)} gaze position(s) could not be measured, so comitance, patterns and palsies "
                    f"cannot be decided. Retake them with the head still and the eyes turned well toward each target.")
        else:
            headline = "Repeat the photos — the findings are borderline or low confidence"
    else:
        headline = "No deviation or pattern detected beyond measurement error"
    if fix.refusal is not None:
        # No eye could be taken as fixing: no deviation was read from any photo,
        # so "no deviation" or "only these positions missing" would mislead.
        if tier in ("URGENT", "ROUTINE"):
            text = f"{text} No deviation was read: {fix.detail}"
        else:
            tier, timeframe = "REPEAT", "Repeat the photos before referring"
            headline = "Retake the straight-ahead photo with the flash on — no deviation could be read"
            text = fix.detail
    if suspected and tier in ("URGENT", "ROUTINE"):
        top = [s for s in suspected if s.status == "SUPPORTED"] or suspected
        headline += f"; consistent with {top[0].label.lower()}"

    total = len(m.grid.cells)
    measured = sum(1 for c in m.grid.cells.values() if c.status != "INSUFFICIENT_DATA")
    read = sum(1 for a in actions if a.state != "NOT_READ")
    shot = [p for p in (photographed if photographed is not None else m.grid.cells) if p in GAZE_POSITIONS]
    protocol = protocol_name(shot, turned)
    patterns_note, suspected_note = _coverage_notes(engine, measured, total, read, len(actions),
                                                    len(shot), protocol)

    return Classification(
        headline=headline, deviation_type=deviation_type, deviating_eye=deviating,   # type: ignore[arg-type]
        primary_horizontal=h, primary_vertical=v, size_tier=size, comitance=comitance, patterns=patterns,
        suspected=suspected, icd10=icd, referral_tier=tier, referral_text=text, timeframe=timeframe,  # type: ignore[arg-type]
        draft_values_used=list(draft_ids), positions_measured=measured, positions_total=total,
        positions_photographed=len(shot), protocol=protocol,
        muscles_read=read, muscles_total=len(actions), patterns_note=patterns_note, suspected_note=suspected_note)


def _coverage_notes(engine: EngineResult, measured: int, total: int, read: int, muscles: int,
                    shot: Optional[int] = None, protocol: str = "nine-gaze") -> Tuple[str, str]:
    """What an empty pattern / cause list means: none found, none confirmed, or not assessed."""
    open_patterns = any(f.kind in ("pattern", "red_flag") and f.status == "INCONCLUSIVE" for f in engine.findings)
    shot = total if shot is None else shot
    if measured == 0:
        patterns = "Not assessed — no gaze position could be measured"
    elif measured == shot < total:
        patterns = (f"Not assessed beyond the {protocol} protocol — {total - shot} gaze position(s) "
                    "were not photographed")
    elif measured < total:
        patterns = f"Not assessed — only {measured} of {total} gaze positions measured"
    elif open_patterns:
        patterns = "None confirmed — some stay inconclusive within measurement error"
    else:
        patterns = "None found"
    if measured == 0 and read == 0:
        suspected = "Not assessed — no deviation or eye movement could be measured."
    elif measured < total or read < muscles:
        of = f"{shot} photographed ({protocol})" if shot < total else f"{total}"
        suspected = (f"None indicated so far — {measured} of {of} gaze positions and {read} of {muscles} "
                     "muscle actions measured.")
    else:
        suspected = "None indicated by the measurements."
    return patterns, suspected


def draft_entries(engine: EngineResult, kb: KnowledgeBase, measurement_ids: Sequence[str]) -> List[str]:
    """KB ids behind any finding, or behind the photo measurement, that are not clinician-approved."""
    ids: Dict[str, str] = {}
    for f in engine.findings:
        for e in f.kb_entries:
            if e.review_status != "approved":
                ids[e.id] = e.review_status
    for i in measurement_ids:
        status = kb.scalar(i).review_status
        if status != "approved":
            ids[i] = status
    return [f"{i} ({s.replace('_', ' ')})" for i, s in ids.items()]


def overall_confidence(values: Sequence[Optional[Measured]]) -> str:
    return lowest_confidence([v.confidence for v in values if v is not None])
