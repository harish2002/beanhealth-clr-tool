/**
 * Unit tests for lib/nineGaze.ts — degrees + prism-dioptre readout.
 *
 *   npm test
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { degPdText, gazeParts, gazeSentence, pdToDeg } from "../lib/nineGaze.ts";
import type { NineMeasured } from "../lib/types.ts";

const m = (value: number, error: number): NineMeasured =>
  ({ value, error, confidence: "MODERATE" }) as NineMeasured;

test("PD to degrees is atan(PD / 100)", () => {
  assert.equal(pdToDeg(0), 0);
  assert.ok(Math.abs(pdToDeg(100) - 45) < 1e-9);
  // the worked pairs a 9-gaze app shows: 9.5 Δ ≈ 5.42°, 48.3 Δ ≈ 25.78°
  assert.ok(Math.abs(pdToDeg(9.5) - 5.43) < 0.01);
  assert.ok(Math.abs(pdToDeg(48.3) - 25.78) < 0.01);
});

test("the readout carries the error in both units", () => {
  assert.equal(degPdText(m(-20.7, 2.1)), "11.7° ± 1.2° (≈ 20.7 ± 2.1 Δ)");
  assert.equal(degPdText(null), "–");
});

test("each axis is named by its sign, or said to be within error", () => {
  const [h, v] = gazeParts(m(-20.7, 2.1), m(2.7, 1.0));
  assert.match(h.text, /^Exodeviation/);
  assert.equal(h.within, false);
  assert.match(v.text, /^Right eye higher/);
  assert.match(gazeParts(m(10, 2), m(-6, 1))[0].text, /^Esodeviation/);
  assert.match(gazeParts(m(10, 2), m(-6, 1))[1].text, /^Left eye higher/);
  const [h2] = gazeParts(m(3, 2), null);
  assert.equal(h2.within, true);
  assert.match(h2.text, /within measurement error/);
});

test("the sentence names only the axes beyond error", () => {
  assert.equal(gazeSentence(m(1, 2), m(0.5, 1)), "Both eyes: no deviation beyond measurement error");
  assert.equal(gazeSentence(m(-20.7, 2.1), m(0.5, 1)), "Exodeviation (eyes turned out) 11.7° ± 1.2° (≈ 20.7 ± 2.1 Δ)");
  assert.equal(gazeSentence(null, null), "not measured");
});

test("head posture in words: sign → side, within-error parts marked", async () => {
  const { postureParts } = await import("../lib/nineGaze.ts");
  const m = (value: number) => ({ value, error: 2.5, confidence: "MODERATE" as const });
  const parts = postureParts({ status: "OK", reason: null, face_turn_deg: m(-16), head_tilt_deg: m(8), chin_deg: m(-3),
    beyond_error: ["face_turn", "head_tilt"], summary: "", takes: 1 });
  assert.deepEqual(parts.map((p) => p.text), [
    "16° ± 2.5° to the patient's left", "8° ± 2.5° toward the right shoulder", "down 3° ± 2.5°"]);
  assert.deepEqual(parts.map((p) => p.beyond), [true, true, false]);
  assert.deepEqual(postureParts(null), []);
});
