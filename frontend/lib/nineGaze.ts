/**
 * BeanHealth CLR — nine-photo examination: display helpers
 *
 * Layout, labels and number formatting shared by the upload grid, the
 * step-by-step results and the printed referral report. No clinical values
 * live here: every threshold and conversion comes back from the server (KB).
 */

import type {
  ExamEye,
  ExamGaze,
  NineFinding,
  NineGazePosition,
  NineHeadPosture,
  NineMeasured,
  NineReferralTier,
} from "./types";

/**
 * Grid as the examiner sees the patient (the clinic convention for 9-gaze
 * montages): the LEFT column is the patient's RIGHT gaze.
 */
export const EXAMINER_GRID: ExamGaze[][] = [
  ["up_right", "up", "up_left"],
  ["right", "primary", "left"],
  ["down_right", "down", "down_left"],
];

export const TILTS: NineGazePosition[] = ["tilt_right", "tilt_left"];
/** Monocular fixation: cover one eye, the other looks at the light — each eye's own kappa. */
export const COVERS: NineGazePosition[] = ["cover_L", "cover_R"];
/** The patient's own head posture, before it is straightened for the straight-ahead photo. */
export const POSTURE: NineGazePosition[] = ["head_posture"];
/** Both eyes gently closed: any gap left between the lids. */
export const LIDS: NineGazePosition[] = ["lids_closed", "protrusion_view"];
/** Five-direction head position: the eyes stay on the light while the head turns. */
export const HEAD_TURNS: NineGazePosition[] = ["head_turn_right", "head_turn_left", "head_turn_up", "head_turn_down"];

export const POSITION_LABEL: Record<NineGazePosition, string> = {
  primary:    "Straight ahead",
  right:      "Looks to their right",
  left:       "Looks to their left",
  up:         "Looks up",
  down:       "Looks down",
  up_right:   "Up and to their right",
  up_left:    "Up and to their left",
  down_right: "Down and to their right",
  down_left:  "Down and to their left",
  tilt_right: "Head tilted to right shoulder",
  tilt_left:  "Head tilted to left shoulder",
  cover_L:    "Left eye covered (right eye's kappa)",
  cover_R:    "Right eye covered (left eye's kappa)",
  head_posture: "Own head posture (before straightening)",
  lids_closed:  "Eyes gently closed",
  protrusion_view: "Head tilted back (protrusion)",
  head_turn_right: "Face turned to their right",
  head_turn_left:  "Face turned to their left",
  head_turn_up:    "Chin up",
  head_turn_down:  "Chin down",
};

/** Arrow showing where the eyes should point in the photo (examiner's view: their right = image left). */
export const POSITION_ARROW: Record<NineGazePosition, string> = {
  primary: "●", right: "←", left: "→", up: "↑", down: "↓",
  up_right: "↖", up_left: "↗", down_right: "↙", down_left: "↘",
  tilt_right: "⤾", tilt_left: "⤿",
  cover_L: "◐", cover_R: "◑", head_posture: "☺", lids_closed: "◡", protrusion_view: "⌃",
  head_turn_right: "↶", head_turn_left: "↷", head_turn_up: "⤒", head_turn_down: "⤓",
};

export const EYE_WORD: Record<ExamEye, string> = { R: "Right", L: "Left" };

/** Head posture components in words: "16° ± 2.5° to the patient's left". */
export function postureParts(hp: NineHeadPosture | null | undefined): { label: string; text: string; beyond: boolean }[] {
  if (!hp || hp.status !== "OK") return [];
  const a = (m: NineMeasured) => `${Math.abs(m.value).toFixed(0)}° ± ${m.error.toFixed(1)}°`;
  const out: { label: string; text: string; beyond: boolean }[] = [];
  if (hp.face_turn_deg) out.push({ label: "Face turn", beyond: hp.beyond_error.includes("face_turn"),
    text: `${a(hp.face_turn_deg)} to the patient's ${hp.face_turn_deg.value > 0 ? "right" : "left"}` });
  if (hp.head_tilt_deg) out.push({ label: "Head tilt", beyond: hp.beyond_error.includes("head_tilt"),
    text: `${a(hp.head_tilt_deg)} toward the ${hp.head_tilt_deg.value > 0 ? "right" : "left"} shoulder` });
  if (hp.chin_deg) out.push({ label: "Chin", beyond: hp.beyond_error.includes("chin"),
    text: `${hp.chin_deg.value > 0 ? "up" : "down"} ${a(hp.chin_deg)}` });
  return out;
}

export const fmt = (v: number | null | undefined, d = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? "–" : v.toFixed(d);

export const signed = (v: number | null | undefined, d = 2) =>
  v === null || v === undefined ? "–" : `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}`;

/** "12.3 ± 2.1 PD exo" for a horizontal cell, "4.0 ± 1.8 PD R hyper" for a vertical one. */
export function pdText(m: NineMeasured | null | undefined, axis: "h" | "v", k = 2): string {
  if (!m) return "–";
  const size = `${Math.abs(m.value).toFixed(1)} ± ${m.error.toFixed(1)} PD`;
  if (Math.abs(m.value) <= k * m.error) return `${size} (within error)`;
  if (axis === "h") return `${size} ${m.value > 0 ? "eso" : "exo"}`;
  return `${size} ${m.value > 0 ? "R hyper" : "L hyper"}`;
}

export function beyond(m: NineMeasured | null | undefined, k = 2): boolean {
  return !!m && Math.abs(m.value) > k * m.error;
}

/**
 * Prism dioptres → degrees. A prism dioptre deflects light 1 cm at 1 m, so
 * the angle is atan(PD / 100): a unit definition, not a clinical value.
 */
export const pdToDeg = (pd: number) => (Math.atan(pd / 100) * 180) / Math.PI;

/** One PD error carried through the conversion at value pd (degrees, ≥ 0). */
const degError = (pd: number, errPd: number) =>
  (errPd * 180) / Math.PI / (100 * (1 + (pd / 100) ** 2));

/** "11.7° ± 1.2° (≈ 20.7 ± 2.1 Δ)" — the size only; the direction is said by the caller. */
export function degPdText(m: NineMeasured | null | undefined): string {
  if (!m) return "–";
  const a = Math.abs(m.value);
  return `${pdToDeg(a).toFixed(1)}° ± ${degError(a, m.error).toFixed(1)}° (≈ ${a.toFixed(1)} ± ${m.error.toFixed(1)} Δ)`;
}

export interface GazePart { text: string; within: boolean }

/**
 * One gaze's reading in words, each axis on its own:
 *   "Exodeviation (eyes turned out) 11.7° ± 1.2° (≈ 20.7 ± 2.1 Δ)"
 *   "Right eye higher 1.5° ± 0.6° (≈ 2.7 ± 1.0 Δ)"
 * An axis within k × its error says so instead of naming a direction.
 * A gaze photo cannot tell a tropia from a phoria, so it says "deviation".
 */
export function gazeParts(h: NineMeasured | null | undefined, v: NineMeasured | null | undefined, k = 2): GazePart[] {
  const parts: GazePart[] = [];
  if (h) {
    parts.push(beyond(h, k)
      ? { text: `${h.value > 0 ? "Esodeviation (eyes turned in)" : "Exodeviation (eyes turned out)"} ${degPdText(h)}`, within: false }
      : { text: `Horizontal within measurement error: ${degPdText(h)}`, within: true });
  }
  if (v) {
    parts.push(beyond(v, k)
      ? { text: `${v.value > 0 ? "Right eye higher" : "Left eye higher"} ${degPdText(v)}`, within: false }
      : { text: `Vertical within measurement error: ${degPdText(v)}`, within: true });
  }
  return parts;
}

/** The one-line summary of a gaze: its abnormal axes, or that none is beyond error. */
export function gazeSentence(h: NineMeasured | null | undefined, v: NineMeasured | null | undefined, k = 2): string {
  if (!h && !v) return "not measured";
  const hot = gazeParts(h, v, k).filter((p) => !p.within);
  return hot.length ? hot.map((p) => p.text).join(" · ") : "Both eyes: no deviation beyond measurement error";
}

export const REVIEW_LABEL: Record<string, string> = {
  draft:                  "Draft — needs clinician review",
  needs_clinician_review: "Needs clinician review",
  approved:               "Clinician approved",
};

/** KB entries behind a finding that no clinician has approved yet. */
export function unapproved(f: NineFinding) {
  return f.kb_entries.filter((e) => e.review_status !== "approved");
}

export const TIER_STYLE: Record<NineReferralTier, { label: string; tone: string; dot: string }> = {
  URGENT:  { label: "URGENT referral",  tone: "bg-red-50 border-red-200 text-red-700",       dot: "bg-red-500" },
  ROUTINE: { label: "Routine referral", tone: "bg-orange-50 border-orange-200 text-orange-700", dot: "bg-orange-400" },
  MONITOR: { label: "Monitor",          tone: "bg-amber-50 border-amber-200 text-amber-700",  dot: "bg-amber-400" },
  REPEAT:  { label: "Repeat the photos", tone: "bg-sky-50 border-sky-200 text-sky-800",       dot: "bg-sky-500" },
  NORMAL:  { label: "No referral",      tone: "bg-emerald-50 border-emerald-200 text-emerald-700", dot: "bg-emerald-500" },
};

/** Plain words for refusal / flag / reason codes the server returns. */
const CODE_TEXT: Record<string, string> = {
  no_face: "no face found",
  iris_edge_not_found: "iris edge not traced",
  iris_size_mismatch: "the irises differ in size (an edge is hidden)",
  face_found_after_padding: "face touched the photo edge",
  no_reflex_R: "no light reflex in the right eye",
  no_reflex_L: "no light reflex in the left eye",
  small_iris: "iris too small in the photo (LOW confidence)",
  head_moved: "head moved compared with the straight-ahead photo",
  gaze_not_reached: "eyes barely moved from straight ahead",
  gaze_opposite_to_label: "eyes moved the OTHER way — wrong slot or mirrored photo",
  pupil_not_found_R: "right pupil not separable from the iris",
  pupil_not_found_L: "left pupil not separable from the iris",
  not_uploaded: "no photo",
  primary_not_measured: "the straight-ahead photo could not be measured",
  no_reflex: "no light reflex in both eyes",
  kb_default_hirschberg: "default Hirschberg ratio",
  photo_not_measured: "photo not measured",
  light_not_at_camera: "no reflex from a light at the camera — retake with the flash on",
  reflex_disagrees_with_iris_position: "the reflexes disagree with where the irises sit — a reflex was mislocated",
  orbit_check_unavailable: "iris position between the eye corners not measured",
  ambiguous_reflex: "more than one bright spot could be the reflex",
  ambiguous_reflex_R: "right eye: more than one bright spot could be the reflex",
  duplicate_photo: "the same image as an earlier photo of this gaze: counted once, not averaged",
  from_head_turn: "taken as a head turn with the eyes on the light: stands in for this gaze",
  iris_retraced_shared_size: "irises re-traced at one shared size (face mesh sized them unequally)",
  twin_light_reflex: "two lights: each reflex read as its pair's midpoint",
  ambiguous_reflex_L: "left eye: more than one bright spot could be the reflex",
};

export function codeText(code: string | null | undefined): string {
  if (!code) return "";
  if (code.startsWith("photo_refused:")) return `photo refused: ${codeText(code.slice(14))}`;
  return CODE_TEXT[code] ?? code.replace(/_/g, " ");
}

/** Pretty "R-LR" → "Right lateral rectus". */
export function muscleName(id: string, name: string): string {
  const eye = id.startsWith("R-") ? "Right" : "Left";
  return `${eye} ${name.toLowerCase()}`;
}

/** Engine reason text, worded for photos (the engine speaks of video frames). */
export function reasonText(detail: string): string {
  return detail
    .replace(/(\w+) gaze has too few valid frames \(\d+\)/g, (_m, g: string) => `${g.replace("_", " ")} gaze: no measured photo`)
    .replace(/too few valid frames/g, "no measured photo");
}
