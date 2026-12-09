/**
 * BeanHealth CLR — camera capture for the nine-gaze photo exam: pure helpers
 * ==========================================================================
 *
 * The operator holds the phone (rear camera, torch on) in front of the
 * patient. The patient keeps the head still and follows a target with the
 * eyes; the phone takes each gaze photo itself once every check is green
 * (components/NineGazeCamera). The photos then go to /exam/photos/analyse
 * exactly like uploaded ones.
 *
 * Every threshold here is an INTERFACE threshold — when the guide calls a
 * frame good enough to take — set a little tighter than the server's own QC
 * (exam/kb/data/capture.yaml: photo_head_still_tolerance_deg 6°,
 * photo_min_iris_radius_px 18, photo_min_excursion_mm 1.0) so that a photo the
 * phone accepts is one the server measures. The server still checks every
 * photo; nothing here is a clinical value.
 *
 * Laterality: "R"/"L" is the patient's eye. Frames are unmirrored, so the
 * patient's right eye is on the image left, and "looks to their right" moves
 * the irises toward the image left.
 */

import type { ExamEye, ExamHeadPose, NineGazePosition } from "./types";
import { IRIS_RADIUS_MM } from "./liveMetrics.ts";

export type V3 = [number, number, number];

// ── Protocols ───────────────────────────────────────────────────────────────

export type ProtocolId = "nine" | "five" | "headturn" | "custom";

/** Primary first (every gaze is read against it), then the cardinal gazes, then the obliques. */
export const NINE_ORDER: NineGazePosition[] = [
  "primary", "right", "left", "up", "down", "up_right", "up_left", "down_right", "down_left",
];
export const FIVE_ORDER: NineGazePosition[] = ["primary", "right", "left", "up", "down"];
export const TILT_ORDER: NineGazePosition[] = ["tilt_right", "tilt_left"];
/** Monocular fixation, named by the covered eye: each photo measures the OPEN eye's own kappa. */
export const COVER_ORDER: NineGazePosition[] = ["cover_L", "cover_R"];
export const POSTURE_ORDER: NineGazePosition[] = ["head_posture"];
/** Eyes gently closed — taken last, after every open-eye photo. */
export const LIDS_ORDER: NineGazePosition[] = ["lids_closed"];
/** Head tilted back, eyes on the light: relative protrusion of the eyes. */
export const PROTRUSION_ORDER: NineGazePosition[] = ["protrusion_view"];
/** Five-direction head position: straight ahead, then the head turns with the eyes on the light. */
export const HEAD_TURN_ORDER: NineGazePosition[] = ["head_turn_right", "head_turn_left", "head_turn_up", "head_turn_down"];
export const isHeadTurn = (p: NineGazePosition): boolean => p.startsWith("head_turn_");
/** The covered eye of a cover position (null for every other position). */
export const coveredEye = (p: NineGazePosition): ExamEye | null =>
  p === "cover_R" ? "R" : p === "cover_L" ? "L" : null;

export const PROTOCOL_LABEL: Record<ProtocolId, string> = {
  nine: "Nine gaze positions",
  five: "Five gaze positions",
  headturn: "Five head directions",
  custom: "Custom",
};

/**
 * The capture order for a protocol, with the head tilts and cover photos
 * appended when asked. The head-posture photo comes FIRST: the patient's own
 * posture, before the head is straightened for the straight-ahead photo.
 */
export function captureOrder(id: ProtocolId, tilts: boolean, custom: NineGazePosition[] = [],
                             covers = false, posture = false, lids = false, protrusion = false): NineGazePosition[] {
  const base = id === "nine" ? NINE_ORDER : id === "five" ? FIVE_ORDER
    : id === "headturn" ? ["primary" as NineGazePosition, ...HEAD_TURN_ORDER]
    : NINE_ORDER.filter((p) => p === "primary" || custom.includes(p));
  const withTilts = tilts || (id === "custom" && custom.some((p) => p.startsWith("tilt_")));
  const withCovers = covers || (id === "custom" && custom.some((p) => p.startsWith("cover_")));
  const withPosture = posture || (id === "custom" && custom.includes("head_posture"));
  const withLids = lids || (id === "custom" && custom.includes("lids_closed"));
  const withProtrusion = protrusion || (id === "custom" && custom.includes("protrusion_view"));
  return [...(withPosture ? POSTURE_ORDER : []), ...base, ...(withTilts ? TILT_ORDER : []), ...(withCovers ? COVER_ORDER : []),
          ...(withProtrusion ? PROTRUSION_ORDER : []), ...(withLids ? LIDS_ORDER : [])];
}

// ── Thresholds (interface, see the header) ──────────────────────────────────

/** Iris radius in the full frame below this → "move closer" (server: 18 px). */
export const MIN_IRIS_PX = 22;
/** Primary photo: head facing the camera within this (degrees). */
export const FACING_TOLERANCE_DEG = 10;
/** Gaze photos: head yaw / pitch within this of the primary photo's (server: 6°). */
export const HEAD_STILL_DEG = 5;
/** Gaze photos: both eyes' mean shift along the asked direction at least this (mm; server: 1.0). */
export const MIN_SHIFT_MM = 1.5;
/** Vertical gazes move the iris less against the canthi (the lids follow): this fraction of MIN_SHIFT_MM. */
export const VERTICAL_SHIFT_FACTOR = 0.6;
/** Head tilts: roll at least this toward the asked shoulder (degrees). */
export const MIN_TILT_DEG = 20;
/** Head tilts: yaw within this of the primary photo's (a tilt, not a turn). */
export const TILT_YAW_DEG = 10;
/** Head turns: yaw (left / right) or pitch (up / down) at least this, the other axis within FACING_TOLERANCE_DEG. */
export const MIN_TURN_DEG = 15;
/** Every check green for this long before the photo is taken (ms). */
export const HOLD_MS = 700;

// ── Landmarks ───────────────────────────────────────────────────────────────

/** Face-mesh indices, patient's eye: iris ring (centre first), outer and inner canthus. */
export const EYE_LANDMARKS: Record<ExamEye, { iris: number[]; outer: number; inner: number }> = {
  R: { iris: [468, 469, 470, 471, 472], outer: 33, inner: 133 },
  L: { iris: [473, 474, 475, 476, 477], outer: 263, inner: 362 },
};

export interface EyeGeometry {
  centre: [number, number];      // iris centre (px)
  radius: number;                // iris radius (px)
  canthiMid: [number, number];   // midpoint of the eye's own corners (px)
  /** Iris centre from the canthi midpoint, mm (by this eye's iris scale): right + = patient's right, up + = up. */
  rightMm: number;
  upMm: number;
}

export function eyeGeometry(points: V3[], eye: ExamEye): EyeGeometry {
  const L = EYE_LANDMARKS[eye];
  const [c, ...ring] = L.iris.map((i) => points[i]);
  const radius = ring.reduce((s, p) => s + Math.hypot(p[0] - c[0], p[1] - c[1]), 0) / ring.length;
  const o = points[L.outer], n = points[L.inner];
  const mid: [number, number] = [(o[0] + n[0]) / 2, (o[1] + n[1]) / 2];
  const mmPerPx = radius > 0 ? IRIS_RADIUS_MM / radius : 0;
  return {
    centre: [c[0], c[1]],
    radius,
    canthiMid: mid,
    rightMm: -(c[0] - mid[0]) * mmPerPx,    // the patient's right is the image left
    upMm: -(c[1] - mid[1]) * mmPerPx,
  };
}

/** Unit direction each gaze asks of the eyes, (right, up) in the patient's frame. */
export const GAZE_VECTOR: Partial<Record<NineGazePosition, [number, number]>> = {
  right: [1, 0], left: [-1, 0], up: [0, 1], down: [0, -1],
  up_right: [Math.SQRT1_2, Math.SQRT1_2], up_left: [-Math.SQRT1_2, Math.SQRT1_2],
  down_right: [Math.SQRT1_2, -Math.SQRT1_2], down_left: [-Math.SQRT1_2, -Math.SQRT1_2],
};

/** The reference a gaze photo is checked against: the primary photo's head and eyes. */
export interface CaptureRef {
  pose: ExamHeadPose;
  eyes: Record<ExamEye, { rightMm: number; upMm: number }>;
}

/** Both eyes' mean shift from the reference (mm), and its part along the asked direction. */
export function gazeShift(ref: CaptureRef, now: Record<ExamEye, EyeGeometry>, position: NineGazePosition) {
  const dr = ((now.R.rightMm - ref.eyes.R.rightMm) + (now.L.rightMm - ref.eyes.L.rightMm)) / 2;
  const du = ((now.R.upMm - ref.eyes.R.upMm) + (now.L.upMm - ref.eyes.L.upMm)) / 2;
  const v = GAZE_VECTOR[position];
  if (!v) return { rightMm: dr, upMm: du, along: 0, needed: 0 };
  // Asked shift: the horizontal part at full size, the vertical part scaled down.
  const needed = MIN_SHIFT_MM * Math.hypot(v[0], v[1] * VERTICAL_SHIFT_FACTOR);
  const along = dr * v[0] + du * v[1];
  return { rightMm: dr, upMm: du, along, needed };
}

// ── Checks ──────────────────────────────────────────────────────────────────

export type CheckId = "face" | "size" | "head" | "gaze" | "cover" | "reflex";

export interface Check {
  id: CheckId;
  ok: boolean;
  label: string;          // chip text
  hint: string | null;    // what to do when not ok
}

export const CHECK_LABEL: Record<CheckId, string> = {
  face: "Face", size: "Distance", head: "Head", gaze: "Eyes", cover: "Eye covered", reflex: "Light reflex",
};

export interface FrameState {
  pose: ExamHeadPose | null;
  eyes: Record<ExamEye, EyeGeometry> | null;
  /** Reflex seen in each eye (null = not checked this frame). */
  reflex: Record<ExamEye, boolean> | null;
}

/** Where the patient is asked to look, in their own terms. */
const ASK: Partial<Record<NineGazePosition, string>> = {
  right: "to their right", left: "to their left", up: "up", down: "down",
  up_right: "up and to their right", up_left: "up and to their left",
  down_right: "down and to their right", down_left: "down and to their left",
};
const words = (g: NineGazePosition) => ASK[g] ?? g;

/**
 * What the frame still lacks for this position. Order matters: the first
 * failing check is the one the prompt speaks about.
 */
export function frameChecks(position: NineGazePosition, f: FrameState, ref: CaptureRef | null): Check[] {
  const checks: Check[] = [];
  const add = (id: CheckId, ok: boolean, hint: string | null) => checks.push({ id, ok, label: CHECK_LABEL[id], hint: ok ? null : hint });

  if (!f.pose || !f.eyes) {
    add("face", false, "Point the camera at the patient's face");
    return checks;
  }
  add("face", true, null);
  const covered = coveredEye(position);
  const open: ExamEye | null = covered === "R" ? "L" : covered === "L" ? "R" : null;
  // A cover photo is sized on the open eye only (the face mesh still places the covered one).
  const r = open ? f.eyes[open].radius : Math.min(f.eyes.R.radius, f.eyes.L.radius);
  add("size", r >= MIN_IRIS_PX, "Move the phone closer to the eyes");

  const p = f.pose;
  if (position === "head_posture") {
    // No head check: the posture is the patient's own, whatever it is.
  } else if (position === "primary" || position === "lids_closed" || covered) {
    const ok = Math.abs(p.yaw_deg) <= FACING_TOLERANCE_DEG && Math.abs(p.pitch_deg) <= FACING_TOLERANCE_DEG;
    add("head", ok, Math.abs(p.yaw_deg) > Math.abs(p.pitch_deg)
      ? "Turn the head to face the camera" : "Level the chin with the camera");
  } else if (position === "protrusion_view") {
    const ok = p.pitch_deg >= MIN_TURN_DEG && Math.abs(p.yaw_deg) <= FACING_TOLERANCE_DEG;
    add("head", ok, Math.abs(p.yaw_deg) > FACING_TOLERANCE_DEG ? "Keep the face toward the camera"
      : "Tilt the head further back — eyes stay on the light");
  } else if (isHeadTurn(position)) {
    // + yaw = face toward the patient's right; + pitch = chin up.
    const side = position === "head_turn_right" || position === "head_turn_left";
    const want = position === "head_turn_right" || position === "head_turn_up" ? 1 : -1;
    const turn = side ? p.yaw_deg : p.pitch_deg, other = side ? p.pitch_deg : p.yaw_deg;
    const ok = turn * want >= MIN_TURN_DEG && Math.abs(other) <= FACING_TOLERANCE_DEG;
    add("head", ok, Math.abs(other) > FACING_TOLERANCE_DEG ? (side ? "Keep the chin level" : "Keep the face toward the camera")
      : side ? `Turn the face further to their ${want > 0 ? "right" : "left"} — eyes stay on the light`
      : `Chin further ${want > 0 ? "up" : "down"} — eyes stay on the light`);
  } else if (position.startsWith("tilt_")) {
    const want = position === "tilt_right" ? 1 : -1;
    const yawOk = !ref || Math.abs(p.yaw_deg - ref.pose.yaw_deg) <= TILT_YAW_DEG;
    const ok = p.roll_deg * want >= MIN_TILT_DEG && yawOk;
    add("head", ok, !yawOk ? "Tilt the head, don't turn it"
      : `Tilt the head toward the ${want > 0 ? "right" : "left"} shoulder`);
  } else if (ref) {
    const dy = p.yaw_deg - ref.pose.yaw_deg, dp = p.pitch_deg - ref.pose.pitch_deg;
    const ok = Math.abs(dy) <= HEAD_STILL_DEG && Math.abs(dp) <= HEAD_STILL_DEG;
    add("head", ok, Math.abs(dy) >= Math.abs(dp)
      ? `Head turned ${Math.round(Math.abs(dy))}° — keep it still, move the eyes only`
      : `Chin moved ${Math.round(Math.abs(dp))}° — keep it still, move the eyes only`);
  }

  // Eyes closed: no gaze to check and no reflex to find.
  if (position === "lids_closed") return checks;

  if (GAZE_VECTOR[position] && ref) {
    const s = gazeShift(ref, f.eyes, position);
    add("gaze", s.along >= s.needed, s.along < -s.needed / 2
      ? "The eyes moved the other way" : `Ask the patient to look ${words(position)} — further`);
  }

  if (f.reflex && covered && open) {
    const side = (e: ExamEye) => (e === "R" ? "right" : "left");
    // The covered eye must show no light: otherwise both eyes see the light and the open one need not be fixing.
    add("cover", !f.reflex[covered], `Cover the ${side(covered)} eye fully — a hand or card over it`);
    add("reflex", f.reflex[open], `No light reflex in the ${side(open)} eye — it looks at the light, torch on`);
    return checks;
  }
  if (f.reflex) {
    const both = f.reflex.R && f.reflex.L;
    add("reflex", both, f.reflex.R || f.reflex.L
      ? `No light reflex in the ${f.reflex.R ? "left" : "right"} eye — turn the torch on, hold it by the lens`
      : "No light reflex — turn the torch on");
  }
  return checks;
}

export const allOk = (checks: Check[]) => checks.length > 0 && checks.every((c) => c.ok);

/** The instruction for a position, in the patient's terms. */
export function promptFor(position: NineGazePosition): { title: string; sub: string } {
  switch (position) {
    case "primary": return { title: "Look straight at the light", sub: "Head facing the camera, chin level" };
    case "tilt_right": return { title: "Tilt the head to the right shoulder", sub: "Eyes stay on the light" };
    case "tilt_left": return { title: "Tilt the head to the left shoulder", sub: "Eyes stay on the light" };
    case "head_posture": return { title: "Look at the light", sub: "Head as they usually hold it — don't straighten it yet" };
    case "cover_L": return { title: "Cover the LEFT eye", sub: "The right eye looks at the light" };
    case "cover_R": return { title: "Cover the RIGHT eye", sub: "The left eye looks at the light" };
    case "lids_closed": return { title: "Close both eyes gently", sub: "As if asleep — don't squeeze. Head facing the camera" };
    case "protrusion_view": return { title: "Tilt the head back", sub: "Chin up, eyes stay on the light" };
    case "head_turn_right": return { title: "Turn the face to their right", sub: "Eyes stay on the light" };
    case "head_turn_left": return { title: "Turn the face to their left", sub: "Eyes stay on the light" };
    case "head_turn_up": return { title: "Lift the chin", sub: "Eyes stay on the light" };
    case "head_turn_down": return { title: "Lower the chin", sub: "Eyes stay on the light" };
    default: return { title: `Look ${words(position)}`, sub: "Head still — move the eyes only" };
  }
}

// ── Standardised crop ───────────────────────────────────────────────────────

export interface Box { x: number; y: number; w: number; h: number }

/** Eye strip aspect (width ÷ height) — the same for every photo, so the montage lines up. */
export const STRIP_ASPECT = 3.2;
/** The strip spans the outer canthi plus this fraction of their spacing on each side. */
export const STRIP_MARGIN = 0.28;

/**
 * Both eyes in one fixed-aspect box, centred on the eyes and turned with the
 * head's roll — the same framing for every gaze (the montage and review).
 */
export function eyeStrip(points: V3[], width: number, height: number): Box & { angle: number } {
  const o = points[EYE_LANDMARKS.R.outer], q = points[EYE_LANDMARKS.L.outer];
  const span = Math.hypot(q[0] - o[0], q[1] - o[1]);
  const w = span * (1 + 2 * STRIP_MARGIN), h = w / STRIP_ASPECT;
  const cx = (o[0] + q[0]) / 2, cy = (o[1] + q[1]) / 2;
  const angle = Math.atan2(q[1] - o[1], q[0] - o[0]);
  const x = Math.max(0, Math.min(width - w, cx - w / 2));
  const y = Math.max(0, Math.min(height - h, cy - h / 2));
  return { x, y, w, h, angle };
}

/** The face box plus a margin — what is uploaded (the server needs the whole face). */
export function faceBox(points: V3[], width: number, height: number, margin = 0.35): Box {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of points) { x0 = Math.min(x0, p[0]); y0 = Math.min(y0, p[1]); x1 = Math.max(x1, p[0]); y1 = Math.max(y1, p[1]); }
  const mx = (x1 - x0) * margin, my = (y1 - y0) * margin;
  const bx0 = Math.max(0, Math.floor(x0 - mx)), by0 = Math.max(0, Math.floor(y0 - my));
  const bx1 = Math.min(width, Math.ceil(x1 + mx)), by1 = Math.min(height, Math.ceil(y1 + my));
  return { x: bx0, y: by0, w: bx1 - bx0, h: by1 - by0 };
}
