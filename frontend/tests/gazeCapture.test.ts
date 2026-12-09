/**
 * Unit tests for lib/gazeCapture.ts — when the camera takes a gaze photo.
 *
 *   npm test
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  allOk, captureOrder, eyeGeometry, eyeStrip, frameChecks, gazeShift, MIN_IRIS_PX, promptFor, STRIP_ASPECT,
} from "../lib/gazeCapture.ts";
import type { CaptureRef, FrameState, V3 } from "../lib/gazeCapture.ts";
import type { ExamHeadPose } from "../lib/types.ts";

/**
 * A face with the patient's right eye at image x≈400 and left at x≈600,
 * irises of radius r, both irises shifted by (dx, dy) image px from their
 * canthi midpoints.
 */
function face(r = 30, dx = 0, dy = 0): V3[] {
  const pts: V3[] = Array.from({ length: 478 }, () => [500, 500, 0] as V3);
  const eye = (cx: number, iris: number[], outer: number, inner: number, outerX: number, innerX: number) => {
    pts[outer] = [outerX, 400, 0];
    pts[inner] = [innerX, 400, 0];
    const c: V3 = [cx + dx, 400 + dy, 0];
    pts[iris[0]] = c;
    [[r, 0], [0, r], [-r, 0], [0, -r]].forEach(([ox, oy], i) => { pts[iris[i + 1]] = [c[0] + ox, c[1] + oy, 0]; });
  };
  eye(400, [468, 469, 470, 471, 472], 33, 133, 340, 460);
  eye(600, [473, 474, 475, 476, 477], 263, 362, 660, 540);
  return pts;
}

const pose = (yaw = 0, pitch = 0, roll = 0): ExamHeadPose => ({ yaw_deg: yaw, pitch_deg: pitch, roll_deg: roll });

function state(points: V3[], p: ExamHeadPose, reflex = { R: true, L: true }): FrameState {
  return { pose: p, eyes: { R: eyeGeometry(points, "R"), L: eyeGeometry(points, "L") }, reflex };
}

function refFrom(points: V3[], p: ExamHeadPose): CaptureRef {
  const R = eyeGeometry(points, "R"), L = eyeGeometry(points, "L");
  return { pose: p, eyes: { R: { rightMm: R.rightMm, upMm: R.upMm }, L: { rightMm: L.rightMm, upMm: L.upMm } } };
}

test("protocols: primary first; five is the cardinal set; tilts appended on request", () => {
  assert.deepEqual(captureOrder("five", false), ["primary", "right", "left", "up", "down"]);
  assert.equal(captureOrder("nine", false).length, 9);
  assert.equal(captureOrder("nine", false)[0], "primary");
  assert.deepEqual(captureOrder("five", true).slice(-2), ["tilt_right", "tilt_left"]);
  assert.deepEqual(captureOrder("custom", false, ["down", "up"]), ["primary", "up", "down"]);
});

test("geometry: looking to the patient's right moves the iris to the image left = rightMm > 0", () => {
  const g = eyeGeometry(face(30, -12, 0), "R");
  assert.ok(Math.abs(g.radius - 30) < 1e-9);
  assert.ok(g.rightMm > 0);
  assert.ok(Math.abs(g.rightMm - 12 * 5.75 / 30) < 1e-9);
  assert.ok(eyeGeometry(face(30, 0, -10), "L").upMm > 0);
});

test("primary: all green when facing, close enough and both reflexes seen", () => {
  const pts = face();
  assert.ok(allOk(frameChecks("primary", state(pts, pose()), null)));
  const turned = frameChecks("primary", state(pts, pose(15)), null);
  assert.equal(turned.find((c) => c.id === "head")?.ok, false);
  const small = frameChecks("primary", state(face(MIN_IRIS_PX - 2), pose()), null);
  assert.match(small.find((c) => c.id === "size")!.hint!, /closer/);
  const noReflex = frameChecks("primary", state(pts, pose(), { R: true, L: false }), null);
  assert.match(noReflex.find((c) => c.id === "reflex")!.hint!, /left eye/);
});

test("no face: one failing check that says where to point", () => {
  const c = frameChecks("right", { pose: null, eyes: null, reflex: null }, null);
  assert.equal(c.length, 1);
  assert.equal(c[0].ok, false);
});

test("gaze: green only once the eyes moved far enough the asked way, head still", () => {
  const ref = refFrom(face(), pose());
  // 12 px at r = 30 → 2.3 mm to the patient's right
  assert.ok(allOk(frameChecks("right", state(face(30, -12), pose(1, 1)), ref)));
  // not far enough
  assert.equal(frameChecks("right", state(face(30, -4), pose()), ref).find((c) => c.id === "gaze")?.ok, false);
  // the wrong way
  assert.match(frameChecks("right", state(face(30, 12), pose()), ref).find((c) => c.id === "gaze")!.hint!, /other way/);
  // head turned instead
  assert.equal(frameChecks("right", state(face(30, -12), pose(8)), ref).find((c) => c.id === "head")?.ok, false);
  // up needs less shift than sideways
  const s = gazeShift(ref, state(face(30, 0, -6), pose()).eyes!, "up");
  assert.ok(s.needed < gazeShift(ref, state(face(), pose()).eyes!, "right").needed);
  assert.ok(allOk(frameChecks("up", state(face(30, 0, -6), pose()), ref)));
});

test("tilt: roll toward the asked shoulder, not a turn", () => {
  const ref = refFrom(face(), pose());
  assert.ok(allOk(frameChecks("tilt_right", state(face(), pose(0, 0, 25)), ref)));
  assert.equal(frameChecks("tilt_left", state(face(), pose(0, 0, 25)), ref).find((c) => c.id === "head")?.ok, false);
  assert.match(frameChecks("tilt_right", state(face(), pose(20, 0, 25)), ref).find((c) => c.id === "head")!.hint!, /don't turn/);
});

test("the eye strip has one fixed aspect and spans both eyes", () => {
  const b = eyeStrip(face(), 1000, 800);
  assert.ok(Math.abs(b.w / b.h - STRIP_ASPECT) < 1e-9);
  assert.ok(b.x < 340 && b.x + b.w > 660);
  assert.equal(b.angle, 0);
});

test("cover photos: appended after the tilts, left eye covered first", () => {
  assert.deepEqual(captureOrder("five", false, [], true).slice(-2), ["cover_L", "cover_R"]);
  assert.deepEqual(captureOrder("five", true, [], true).slice(-4), ["tilt_right", "tilt_left", "cover_L", "cover_R"]);
  assert.ok(!captureOrder("nine", true).some((p) => p.startsWith("cover_")));
});

test("cover: green only when the covered eye shows no light and the open one does", () => {
  const pts = face();
  // Left eye covered, right eye on the light.
  assert.ok(allOk(frameChecks("cover_L", state(pts, pose(), { R: true, L: false }), null)));
  const uncovered = frameChecks("cover_L", state(pts, pose(), { R: true, L: true }), null);
  assert.equal(uncovered.find((c) => c.id === "cover")?.ok, false);
  assert.match(uncovered.find((c) => c.id === "cover")!.hint!, /Cover the left eye/);
  const dark = frameChecks("cover_L", state(pts, pose(), { R: false, L: false }), null);
  assert.equal(dark.find((c) => c.id === "reflex")?.ok, false);
  // Head must face the camera, as for the straight-ahead photo.
  assert.equal(frameChecks("cover_R", state(pts, pose(15), { R: false, L: true }), null).find((c) => c.id === "head")?.ok, false);
});

test("head posture: taken first, before the straight-ahead photo; no head check", () => {
  assert.deepEqual(captureOrder("five", false, [], false, true).slice(0, 2), ["head_posture", "primary"]);
  // A turned, tilted head is the point of this photo: still all green.
  assert.ok(allOk(frameChecks("head_posture", state(face(), pose(18, -6, 12)), null)));
  assert.equal(frameChecks("head_posture", state(face(), pose(), { R: true, L: false }), null).find((c) => c.id === "reflex")?.ok, false);
});

test("eyelid closure is taken last, needs the head facing, and asks for no reflex", () => {
  const order = captureOrder("five", false, [], false, false, true);
  assert.equal(order[order.length - 1], "lids_closed");
  assert.ok(!captureOrder("five", false).includes("lids_closed"));
  // Eyes closed: no light reflex in either eye is expected.
  assert.ok(allOk(frameChecks("lids_closed", state(face(), pose(), { R: false, L: false }), null)));
  assert.equal(frameChecks("lids_closed", state(face(), pose(25, 0, 0)), null).find((c) => c.id === "head")?.ok, false);
  assert.equal(promptFor("lids_closed").title, "Close both eyes gently");
});

test("five-direction head turns: straight ahead then four turns, head must turn, eyes on the light", () => {
  assert.deepEqual(captureOrder("headturn", false), ["primary", "head_turn_right", "head_turn_left", "head_turn_up", "head_turn_down"]);
  // Face turned 20° to the patient's right (+ yaw), chin level.
  assert.equal(frameChecks("head_turn_right", state(face(), pose(20, 0, 0)), null).find((c) => c.id === "head")?.ok, true);
  assert.equal(frameChecks("head_turn_right", state(face(), pose(-20, 0, 0)), null).find((c) => c.id === "head")?.ok, false);
  assert.equal(frameChecks("head_turn_up", state(face(), pose(0, 18, 0)), null).find((c) => c.id === "head")?.ok, true);
  assert.equal(frameChecks("head_turn_down", state(face(), pose(0, 5, 0)), null).find((c) => c.id === "head")?.ok, false);
  // No gaze check (the eyes stay on the light); the reflex is checked in both eyes.
  const c = frameChecks("head_turn_left", state(face(), pose(-20, 0, 0), { R: true, L: false }), null);
  assert.ok(!c.some((x) => x.id === "gaze"));
  assert.equal(c.find((x) => x.id === "reflex")?.ok, false);
});

test("protrusion view: chin up at least 15°, face toward the camera", () => {
  const order = captureOrder("five", false, [], false, false, true, true);
  assert.deepEqual(order.slice(-2), ["protrusion_view", "lids_closed"]);
  assert.equal(frameChecks("protrusion_view", state(face(), pose(0, 22, 0)), null).find((c) => c.id === "head")?.ok, true);
  assert.equal(frameChecks("protrusion_view", state(face(), pose(0, 8, 0)), null).find((c) => c.id === "head")?.ok, false);
  assert.equal(frameChecks("protrusion_view", state(face(), pose(20, 22, 0)), null).find((c) => c.id === "head")?.ok, false);
});
