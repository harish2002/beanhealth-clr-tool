/** Tamil / Hindi camera guidance: every position and check has text in each language. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { captureOrder, type Check, type CheckId } from "../lib/gazeCapture.ts";
import { GUIDE_LANGS, hintIn, promptIn, statusIn } from "../lib/gazeLang.ts";

const ALL = captureOrder("nine", true, [], true, true, true);
const LATIN = /[A-Za-z]/;

test("every position has a prompt in every language, local ones without English words", () => {
  assert.equal(ALL.length, 15);
  for (const lang of GUIDE_LANGS) {
    for (const pos of ALL) {
      const p = promptIn(pos, lang);
      assert.ok(p.title && p.sub, `${lang} ${pos}`);
      if (lang !== "en") assert.ok(!LATIN.test(p.title + p.sub), `${lang} ${pos}: ${p.title}`);
    }
    assert.ok(statusIn(lang).done);
  }
});

test("hints follow the check and the position; right and left are the patient's", () => {
  const bad = (id: CheckId): Check => ({ id, ok: false, label: id, hint: "english hint" });
  assert.equal(hintIn(bad("gaze"), "up_right", "en"), "english hint");
  assert.ok(hintIn(bad("gaze"), "right", "ta")!.includes("வலது"));
  assert.ok(hintIn(bad("gaze"), "left", "hi")!.includes("बाईं"));
  assert.notEqual(hintIn(bad("head"), "tilt_left", "hi"), hintIn(bad("head"), "up", "hi"));
  assert.equal(hintIn({ ...bad("face"), ok: true }, "primary", "ta"), null);
  for (const lang of ["ta", "hi"] as const)
    for (const id of ["face", "size", "head", "gaze", "cover", "reflex"] as CheckId[])
      assert.ok(!LATIN.test(hintIn(bad(id), "down_left", lang)!), `${lang} ${id}`);
});
