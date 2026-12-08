/**
 * BeanHealth CLR — self nine-gaze test: pure helpers
 * ==================================================
 *
 * The self test is the nine-gaze photo exam (POST /exam/photos/analyse) taken
 * by the patient on themselves with the front camera: the head is locked in
 * one place, the eyes move to nine points in the room, and the whole set is
 * repeated to see how well the readings repeat.
 *
 *  - Distance: the outer eye corners' spacing in the frame shrinks with
 *    distance. One ruler measurement at a known distance gives the person's
 *    constant (spacing × distance); after that the phone reads its distance
 *    from the face alone.
 *  - Face lock: head facing the camera (yaw/pitch within LOCK_TOLERANCE_DEG),
 *    at the calibrated distance, face centred where it was at calibration.
 *  - Repeatability: each repetition is one analysis; the spread across
 *    repetitions is compared with the error the server states for one.
 *
 * Every threshold here is an interface threshold (how still is "still" for
 * the guide), not a clinical value: the analysis uses the server's KB.
 */

import type { ExamGaze, ExamHeadPose, NineGazeResult } from "./types";

type V3 = [number, number, number];

/** Outer eye corners (face mesh): the patient's right, then left. */
const OUTER_CANTHI: [number, number] = [33, 263];

/** Head turned or tilted up/down more than this (degrees) is not locked. */
export const LOCK_TOLERANCE_DEG = 5;
/** Distance off the target by more than this fraction is not locked. */
export const LOCK_DISTANCE_FRACTION = 0.07;
/** Eye midpoint further than this (fraction of frame width) from its calibrated place is not locked. */
export const LOCK_CENTRE_FRACTION = 0.06;

/**
 * While the eyes are on a room point the head is only checked against where it
 * was when it locked, and loosely: the face mesh's head angle moves a few
 * degrees with the eyes and lids alone. These catch a head that really moved;
 * the server still measures the head change between photos (head_change_deg).
 */
export const HOLD_TOLERANCE_DEG = 9;
export const HOLD_DISTANCE_FRACTION = 0.1;
export const HOLD_CENTRE_FRACTION = 0.08;

export const DISTANCE_CAL_KEY = "beanhealth.self.distanceCal";

/** Where the head was when it locked. */
export interface HeadRef {
  pose: ExamHeadPose;
  distanceCm: number | null;
  centre: [number, number];
}

/**
 * Whether the head is still where it locked, while the eyes look away.
 * reason: why not (shown and spoken), null when held.
 */
export function holdState(
  ref: HeadRef, pose: ExamHeadPose | null, distanceCm: number | null, centre: [number, number] | null,
): { held: boolean; reason: string | null } {
  if (!pose || !centre) return { held: false, reason: "The phone lost sight of your face" };
  const dYaw = pose.yaw_deg - ref.pose.yaw_deg, dPitch = pose.pitch_deg - ref.pose.pitch_deg;
  if (Math.abs(dYaw) > HOLD_TOLERANCE_DEG) return { held: false, reason: `Head turned ${Math.round(Math.abs(dYaw))}°` };
  if (Math.abs(dPitch) > HOLD_TOLERANCE_DEG) return { held: false, reason: `Chin moved ${Math.round(Math.abs(dPitch))}°` };
  if (ref.distanceCm !== null && distanceCm !== null
      && Math.abs(distanceCm - ref.distanceCm) > HOLD_DISTANCE_FRACTION * ref.distanceCm) {
    return { held: false, reason: `Head moved ${distanceCm > ref.distanceCm ? "back" : "closer"}` };
  }
  if (Math.hypot(centre[0] - ref.centre[0], centre[1] - ref.centre[1]) > HOLD_CENTRE_FRACTION) {
    return { held: false, reason: "Head moved sideways" };
  }
  return { held: true, reason: null };
}

/** What one ruler measurement records about this person, this camera. */
export interface DistanceCal {
  /** Outer-canthal spacing ÷ frame width, × distance in cm. */
  k: number;
  /** The distance measured with the ruler (cm). */
  distanceCm: number;
  /** Frame width ÷ height at calibration: another camera mode changes the field of view. */
  aspect: number;
  /** Eye midpoint at calibration, as a fraction of frame width and height. */
  centre: [number, number];
  /** Spread of the calibration frames (fraction of k, one SD). */
  scatter: number;
  /** ISO time of the measurement. */
  at: string;
}

/** Outer-canthal spacing in px, corrected for the head's turn. */
export function canthalSpanPx(points: V3[], pose: ExamHeadPose | null): number {
  const [a, b] = OUTER_CANTHI.map((i) => points[i]);
  const span = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const yaw = pose ? (pose.yaw_deg * Math.PI) / 180 : 0;
  return span / Math.max(0.5, Math.cos(yaw));
}

/** Midpoint between the two outer eye corners, as a fraction of the frame. */
export function eyeMidpoint(points: V3[], width: number, height: number): [number, number] {
  const [a, b] = OUTER_CANTHI.map((i) => points[i]);
  return [(a[0] + b[0]) / 2 / width, (a[1] + b[1]) / 2 / height];
}

function mean(v: number[]): number {
  return v.reduce((s, x) => s + x, 0) / v.length;
}

/** Sample standard deviation; null below two values. */
export function sd(v: number[]): number | null {
  if (v.length < 2) return null;
  const m = mean(v);
  return Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1));
}

function median(v: number[]): number {
  const s = [...v].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

/**
 * The calibration from frames taken at a measured distance: span is the
 * canthal spacing (px) per frame, width/height the frame size.
 */
export function calibrateDistance(
  spans: number[], centres: [number, number][], width: number, height: number, distanceCm: number, at: string,
): DistanceCal | null {
  if (spans.length < 5 || !(distanceCm > 0) || !(width > 0)) return null;
  const norm = spans.map((s) => s / width);
  const m = median(norm);
  return {
    k: m * distanceCm,
    distanceCm,
    aspect: width / height,
    centre: [median(centres.map((c) => c[0])), median(centres.map((c) => c[1]))],
    scatter: (sd(norm) ?? 0) / m,
    at,
  };
}

/** Distance (cm) from the canthal spacing, or null when the camera mode differs from the calibration's. */
export function distanceFrom(cal: DistanceCal, spanPx: number, width: number, height: number): number | null {
  if (!(spanPx > 0)) return null;
  if (Math.abs(width / height - cal.aspect) > 0.02) return null;
  return cal.k / (spanPx / width);
}

export function loadDistanceCal(storage: Pick<Storage, "getItem"> | null): DistanceCal | null {
  try {
    const raw = storage?.getItem(DISTANCE_CAL_KEY);
    if (!raw) return null;
    const v = JSON.parse(raw) as Partial<DistanceCal>;
    return typeof v.k === "number" && typeof v.distanceCm === "number" && typeof v.aspect === "number"
      && Array.isArray(v.centre) ? (v as DistanceCal) : null;
  } catch {
    return null;
  }
}

export interface LockState {
  locked: boolean;
  /** What to do next, most important first; empty when locked. */
  hints: string[];
}

/**
 * Whether the face is locked: facing the camera, at the target distance and
 * where it was at calibration. Hints are for someone watching their own
 * mirrored picture: "your right" is the patient's right.
 */
export function lockState(
  pose: ExamHeadPose | null, distanceCm: number | null, centre: [number, number] | null,
  cal: DistanceCal, targetCm: number,
): LockState {
  if (!pose || !centre) return { locked: false, hints: ["Face the phone so it can see both eyes"] };
  const hints: string[] = [];
  if (distanceCm === null) hints.push("Camera mode changed since the distance was measured: measure it again");
  else if (Math.abs(distanceCm - targetCm) > LOCK_DISTANCE_FRACTION * targetCm) {
    hints.push(distanceCm > targetCm ? `Come closer (${Math.round(distanceCm)} cm)` : `Move back (${Math.round(distanceCm)} cm)`);
  }
  // The picture is unmirrored: the eye midpoint moving to image-left is the patient moving to their right.
  const dx = centre[0] - cal.centre[0], dy = centre[1] - cal.centre[1];
  if (Math.abs(dx) > LOCK_CENTRE_FRACTION) hints.push(`Move your head to your ${dx > 0 ? "right" : "left"}`);
  // Eyes lower in the picture than at calibration: the camera sits too high.
  if (Math.abs(dy) > LOCK_CENTRE_FRACTION) hints.push(dy > 0 ? "Lower the phone, or sit taller" : "Raise the phone, or sit lower");
  if (Math.abs(pose.yaw_deg) > LOCK_TOLERANCE_DEG) hints.push(`Turn your face to your ${pose.yaw_deg > 0 ? "left" : "right"}`);
  if (Math.abs(pose.pitch_deg) > LOCK_TOLERANCE_DEG) hints.push(pose.pitch_deg > 0 ? "Lower your chin" : "Raise your chin");
  return { locked: hints.length === 0, hints };
}

/** The tracker dot, in the mirrored picture: x + = toward the patient's right, y + = chin up. Degrees. */
export function trackerDot(pose: ExamHeadPose): { x: number; y: number } {
  return { x: pose.yaw_deg, y: pose.pitch_deg };
}

// ── The sequence ────────────────────────────────────────────────────────────

/** One circuit round the room, starting straight at the camera. */
export const SELF_GAZES: ExamGaze[] = [
  "primary", "up", "up_right", "right", "down_right", "down", "down_left", "left", "up_left",
];

const GAZE_WORDS: Record<ExamGaze, string> = {
  primary: "the camera",
  up: "your up point",
  up_right: "your up-right point",
  right: "your right point",
  down_right: "your down-right point",
  down: "your down point",
  down_left: "your down-left point",
  left: "your left point",
  up_left: "your up-left point",
};

/** What the phone says for a gaze. */
export function gazeInstruction(g: ExamGaze): string {
  return g === "primary"
    ? "Keep your head still. Look at the camera."
    : `Head still. Eyes only: look at ${GAZE_WORDS[g]}.`;
}

export function gazeShort(g: ExamGaze): string {
  return g === "primary" ? "Camera" : GAZE_WORDS[g].replace("your ", "").replace(" point", "");
}

// ── Repeatability ───────────────────────────────────────────────────────────

/** One quantity across repetitions: each repetition's value, their mean and SD, and the mean stated error. */
export interface Spread {
  values: (number | null)[];
  mean: number | null;
  sd: number | null;
  statedError: number | null;
}

function spread(values: (number | null)[], errors: (number | null)[]): Spread {
  const v = values.filter((x): x is number => x !== null);
  const e = errors.filter((x): x is number => x !== null);
  return { values, mean: v.length ? mean(v) : null, sd: sd(v), statedError: e.length ? mean(e) : null };
}

export interface GazeRepeatability {
  gaze: ExamGaze;
  horizontalPd: Spread;    // + eso, − exo
  verticalPd: Spread;      // + right hyper
  /** How far each eye turned from straight ahead (degrees), from the excursion step. */
  excursionDeg: Record<"R" | "L", Spread>;
}

/** Per gaze, how the repetitions agree. */
export function repeatability(results: (NineGazeResult | null)[]): GazeRepeatability[] {
  return SELF_GAZES.map((gaze) => {
    const cells = results.map((r) => r?.cells.find((c) => c.position === gaze) ?? null);
    const exc = results.map((r) => r?.excursions.find((x) => x.position === gaze) ?? null);
    const h = cells.map((c) => (c?.status === "OK" ? c.horizontal_pd : null));
    const v = cells.map((c) => (c?.status === "OK" ? c.vertical_pd : null));
    const eyeDeg = (eye: "R" | "L") => spread(
      exc.map((x) => (x?.status === "OK" ? x.eyes[eye]?.degrees ?? null : null)), [],
    );
    return {
      gaze,
      horizontalPd: spread(h.map((m) => m?.value ?? null), h.map((m) => m?.error ?? null)),
      verticalPd: spread(v.map((m) => m?.value ?? null), v.map((m) => m?.error ?? null)),
      excursionDeg: { R: eyeDeg("R"), L: eyeDeg("L") },
    };
  });
}

/**
 * The analysis without any picture in it (the server returns crops of each
 * eye): what the "Save data" file holds.
 */
export function withoutImages(r: NineGazeResult): Omit<NineGazeResult, "photos"> & { photos: { observation: NineGazeResult["photos"][number]["observation"] }[] } {
  return { ...r, photos: r.photos.map((p) => ({ observation: p.observation })) };
}
