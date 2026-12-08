/**
 * Unit tests for lib/selfTest.ts — distance from the face, the face lock and
 * the repeatability summary of the self nine-gaze test.
 *
 *   npm test
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  calibrateDistance, canthalSpanPx, distanceFrom, gazeInstruction, holdState, loadDistanceCal, lockState, repeatability, sd,
  SELF_GAZES, trackerDot, withoutImages, DISTANCE_CAL_KEY,
} from "../lib/selfTest.ts";
import type { DistanceCal } from "../lib/selfTest.ts";
import type { NineGazeResult } from "../lib/types.ts";

type V3 = [number, number, number];

/** 478 points with the outer canthi (33, 263) `span` px apart round (cx, cy). */
function face(span: number, cx = 500, cy = 400): V3[] {
  const pts: V3[] = Array.from({ length: 478 }, () => [cx, cy, 0]);
  pts[33] = [cx - span / 2, cy, 0];
  pts[263] = [cx + span / 2, cy, 0];
  return pts;
}

const pose = (yaw: number, pitch: number) => ({ yaw_deg: yaw, pitch_deg: pitch, roll_deg: 0 });

const cal: DistanceCal = { k: 0.3 * 30, distanceCm: 30, aspect: 1000 / 800, centre: [0.5, 0.5], scatter: 0.01, at: "2026-12-08T00:00:00Z" };

test("canthal span is corrected for the head's turn", () => {
  assert.equal(canthalSpanPx(face(300), pose(0, 0)), 300);
  assert.ok(Math.abs(canthalSpanPx(face(300 * Math.cos(Math.PI / 6)), pose(30, 0)) - 300) < 1e-9);
});

test("distance: one ruler reading, then distance from the face", () => {
  const c = calibrateDistance(Array(10).fill(300), Array(10).fill([0.5, 0.5]), 1000, 800, 30, "t");
  assert.ok(c);
  assert.ok(Math.abs(c.k - 9) < 1e-12);
  assert.ok(c.scatter < 1e-12);
  // Half the spacing → twice as far.
  assert.ok(Math.abs((distanceFrom(c, 150, 1000, 800) ?? 0) - 60) < 1e-9);
  // Same field of view at another resolution: same distance.
  assert.ok(Math.abs((distanceFrom(c, 600, 2000, 1600) ?? 0) - 30) < 1e-9);
  // Another aspect ratio is another camera mode: no distance rather than a wrong one.
  assert.equal(distanceFrom(c, 300, 1000, 1000), null);
});

test("calibration needs enough frames and a distance", () => {
  assert.equal(calibrateDistance([300, 300], [[0.5, 0.5], [0.5, 0.5]], 1000, 800, 30, "t"), null);
  assert.equal(calibrateDistance(Array(10).fill(300), Array(10).fill([0.5, 0.5]), 1000, 800, 0, "t"), null);
});

test("stored calibration round-trips; junk is ignored", () => {
  const store = (v: string | null) => ({ getItem: (k: string) => (k === DISTANCE_CAL_KEY ? v : null) });
  assert.deepEqual(loadDistanceCal(store(JSON.stringify(cal))), cal);
  assert.equal(loadDistanceCal(store("{oops")), null);
  assert.equal(loadDistanceCal(store(JSON.stringify({ k: 1 }))), null);
  assert.equal(loadDistanceCal(null), null);
});

test("locked when facing the camera, at the distance, where calibrated", () => {
  assert.deepEqual(lockState(pose(2, -3), 30.5, [0.51, 0.49], cal, 30), { locked: true, hints: [] });
});

test("lock hints say what to do, in the patient's terms", () => {
  assert.deepEqual(lockState(null, null, null, cal, 30).locked, false);
  assert.match(lockState(pose(0, 0), 35, [0.5, 0.5], cal, 30).hints[0], /Come closer/);
  assert.match(lockState(pose(0, 0), 25, [0.5, 0.5], cal, 30).hints[0], /Move back/);
  // Unmirrored picture: eyes at image-right of their place → the patient has moved to their left.
  assert.match(lockState(pose(0, 0), 30, [0.6, 0.5], cal, 30).hints[0], /to your right/);
  // Eyes low in the picture → the camera is too high.
  assert.match(lockState(pose(0, 0), 30, [0.5, 0.6], cal, 30).hints[0], /Lower the phone/);
  // Face turned to the patient's right (yaw +) → turn back to the left.
  assert.match(lockState(pose(9, 0), 30, [0.5, 0.5], cal, 30).hints[0], /to your left/);
  assert.match(lockState(pose(0, 9), 30, [0.5, 0.5], cal, 30).hints[0], /Lower your chin/);
  assert.match(lockState(pose(0, 0), null, [0.5, 0.5], cal, 30).hints[0], /measure it again/);
});

test("tracker dot: mirrored like the picture, chin up is up", () => {
  assert.deepEqual(trackerDot(pose(4, -2)), { x: 4, y: -2 });
});

test("the sequence starts at the camera and visits all nine gazes once", () => {
  assert.equal(SELF_GAZES[0], "primary");
  assert.equal(new Set(SELF_GAZES).size, 9);
  assert.match(gazeInstruction("primary"), /camera/);
  assert.match(gazeInstruction("up_right"), /up-right/);
});

test("sd is the sample SD and needs two values", () => {
  assert.equal(sd([1]), null);
  assert.ok(Math.abs((sd([1, 3]) ?? 0) - Math.SQRT2) < 1e-12);
});

function result(h: number, err: number, deg: number): NineGazeResult {
  const m = (value: number) => ({ value, error: err, confidence: "HIGH" as const });
  return {
    cells: SELF_GAZES.map((position) => ({ position, status: "OK", horizontal_pd: m(h), vertical_pd: m(0) })),
    excursions: SELF_GAZES.filter((g) => g !== "primary").map((position) => ({
      position, status: "OK", eyes: { R: { degrees: deg }, L: { degrees: deg + 1 } },
    })),
    photos: [{ observation: { position: "primary" }, images: { overview: "data:..." } }],
  } as unknown as NineGazeResult;
}

test("repeatability: mean, SD across rounds and the stated error", () => {
  const rows = repeatability([result(2, 1.5, 20), result(4, 1.5, 22), null]);
  const up = rows.find((r) => r.gaze === "up")!;
  assert.deepEqual(up.horizontalPd.values, [2, 4, null]);
  assert.equal(up.horizontalPd.mean, 3);
  assert.ok(Math.abs((up.horizontalPd.sd ?? 0) - Math.SQRT2) < 1e-12);
  assert.equal(up.horizontalPd.statedError, 1.5);
  assert.equal(up.excursionDeg.R.mean, 21);
  assert.equal(up.excursionDeg.L.mean, 22);
  assert.equal(rows.find((r) => r.gaze === "primary")!.excursionDeg.R.mean, null);
});

test("saved data keeps the measurements and drops every picture", () => {
  const out = withoutImages(result(1, 1, 1));
  assert.deepEqual(out.photos, [{ observation: { position: "primary" } }]);
  assert.ok(!JSON.stringify(out).includes("data:"));
});

test("hold: the head is checked against where it locked, loosely", () => {
  const ref = { pose: pose(3, -4), distanceCm: 30, centre: [0.5, 0.5] as [number, number] };
  // Eyes on a room point shift the mesh's head angle a few degrees: still held.
  assert.deepEqual(holdState(ref, pose(8, 2), 31, [0.52, 0.49]), { held: true, reason: null });
  // Held even though the absolute angle is past the 5° lock: only the change counts.
  assert.equal(holdState(ref, pose(10, -10), 30, [0.5, 0.5]).held, true);
  assert.match(holdState(ref, pose(15, -4), 30, [0.5, 0.5]).reason ?? "", /Head turned 12°/);
  assert.match(holdState(ref, pose(3, 7), 30, [0.5, 0.5]).reason ?? "", /Chin moved 11°/);
  assert.match(holdState(ref, pose(3, -4), 34, [0.5, 0.5]).reason ?? "", /back/);
  assert.match(holdState(ref, pose(3, -4), 26, [0.5, 0.5]).reason ?? "", /closer/);
  assert.match(holdState(ref, pose(3, -4), 30, [0.6, 0.5]).reason ?? "", /sideways/);
  assert.match(holdState(ref, null, null, null).reason ?? "", /lost sight/);
});
