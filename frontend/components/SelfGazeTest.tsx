"use client";

/**
 * BeanHealth CLR — self nine-gaze test (front camera, head still, eyes move)
 * ==========================================================================
 *
 * For testing the nine-gaze photo exam on yourself, with no stand or printed
 * board:
 *
 *  1. Distance, once: hold the phone at a measured distance (a ruler); the
 *     phone records how far apart your eye corners are in the picture. From
 *     then on it reads the distance from your face (lib/selfTest).
 *  2. Lock: the tracker at the top shows your head angle (dot in the box), the
 *     distance and where your face sits; the picture below shows the outline
 *     your face should fill.
 *  3. Once locked, the phone talks: look at the camera, then at nine points in
 *     the room, eyes only, and it takes photos while the head stays where it
 *     locked (lib/selfTest holdState, looser than the lock: the face mesh's
 *     head angle moves a little with the eyes alone). If the head really
 *     moves, it stops and asks you to line up again.
 *     The screen never changes brightness during a round: in a dim room it is
 *     what lights the face, and a darker screen loses the face and changes the
 *     camera's exposure between photos. The white circle at the top is the
 *     brightest thing on it and makes the corneal reflex.
 *  4. Repeat. Each repetition is analysed by /exam/photos/analyse (photos are
 *     processed in memory there and discarded); the results page shows how
 *     well the repetitions agree against the error the server states.
 *
 * Photos are cropped to the face before upload and kept only until analysed.
 * No head tilts here (Parks–Bielschowsky is left out of the self test).
 */

import { useCallback, useEffect, useRef, useState } from "react";
import type { FaceMesh, Results } from "@mediapipe/face_mesh";
import { analyseNineGaze } from "@/lib/api";
import { headPose } from "@/lib/examLandmarks";
import { ExamVoice, VOICE_RATES } from "@/lib/examVoice";
import type { VoiceSpeed } from "@/lib/examVoice";
import {
  DISTANCE_CAL_KEY, LOCK_TOLERANCE_DEG, SELF_GAZES, calibrateDistance, canthalSpanPx, distanceFrom, eyeMidpoint,
  gazeInstruction, gazeShort, holdState, loadDistanceCal, lockState, repeatability, trackerDot, withoutImages,
} from "@/lib/selfTest";
import type { DistanceCal, HeadRef, LockState, Spread } from "@/lib/selfTest";
import NineGazeSteps from "@/components/NineGazeSteps";
import type { ExamGaze, ExamHeadPose, NineGazeResult } from "@/lib/types";

type V3 = [number, number, number];
type Stage = "setup" | "measure" | "test" | "results";
type Phase = "intro" | "lock" | "instructing" | "settle" | "shoot" | "rest";

const LOCK_HOLD_MS = 900;      // locked this long before the first instruction
const SETTLE_MS = 1100;        // after an instruction, time for the eyes to get there
const PHOTO_GAP_MS = 450;      // between photos of one gaze
const LOST_MS = 1500;          // head off the lock this long → line up again
const REST_MS = 4000;          // between repetitions
const UI_EVERY_MS = 120;
const CAL_FRAMES = 30;
const CROP_MARGIN = 0.35;      // photo crop: the face box plus this much on every side
const JPEG_QUALITY = 0.92;

const INTRO =
  "Self test. Line your face up with the outline until the dot is in the box. " +
  "Then keep your head still for the whole round. I will tell you where to look: move only your eyes, " +
  "and hold until you hear the chime.";

interface Live {
  pose: ExamHeadPose | null;
  distanceCm: number | null;
  lock: LockState | null;
  fps: number | null;
}

interface Rep {
  n: number;
  photos: number;
  distanceCm: number | null;
  status: "analysing" | "done" | "failed";
  result: NineGazeResult | null;
  error: string | null;
  files: Partial<Record<ExamGaze, File[]>>;
}

interface Run {
  phase: Phase;
  rep: number;                  // 0-based repetition in progress
  gi: number;                   // index into SELF_GAZES
  photos: Partial<Record<ExamGaze, Promise<File | null>[]>>;
  t0: number;
  nextShot: number;
  lockedSince: number | null;
  lostSince: number | null;
  lastBeep: number;
  token: number;
  distances: number[];
  /** Where the head locked; the photos check against it. */
  ref: HeadRef | null;
}

const newRun = (): Run => ({
  phase: "intro", rep: 0, gi: 0, photos: {}, t0: 0, nextShot: 0, lockedSince: null, lostSince: null,
  lastBeep: 0, token: 0, distances: [], ref: null,
});

function storage(): Storage | null {
  try { return window.localStorage; } catch { return null; }
}

/** The frame cropped to the face (plus a margin), as a JPEG file. */
function facePhoto(frame: HTMLCanvasElement, points: V3[], name: string): Promise<File | null> {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of points) { x0 = Math.min(x0, p[0]); y0 = Math.min(y0, p[1]); x1 = Math.max(x1, p[0]); y1 = Math.max(y1, p[1]); }
  const mx = (x1 - x0) * CROP_MARGIN, my = (y1 - y0) * CROP_MARGIN;
  const cx0 = Math.max(0, Math.floor(x0 - mx)), cy0 = Math.max(0, Math.floor(y0 - my));
  const cx1 = Math.min(frame.width, Math.ceil(x1 + mx)), cy1 = Math.min(frame.height, Math.ceil(y1 + my));
  const crop = document.createElement("canvas");
  crop.width = cx1 - cx0;
  crop.height = cy1 - cy0;
  crop.getContext("2d")?.drawImage(frame, cx0, cy0, crop.width, crop.height, 0, 0, crop.width, crop.height);
  return new Promise((resolve) => {
    crop.toBlob((b) => resolve(b ? new File([b], name, { type: "image/jpeg" }) : null), "image/jpeg", JPEG_QUALITY);
  });
}

export default function SelfGazeTest() {
  const [stage, setStage] = useState<Stage>("setup");
  const [cal, setCal] = useState<DistanceCal | null>(null);
  const [rulerCm, setRulerCm] = useState("30");
  const [reps, setReps] = useState(3);
  const [perGaze, setPerGaze] = useState(2);
  const [voiceSpeed, setVoiceSpeed] = useState<VoiceSpeed>("normal");
  const [live, setLive] = useState<Live>({ pose: null, distanceCm: null, lock: null, fps: null });
  const [phase, setPhase] = useState<Phase>("intro");
  const [lostReason, setLostReason] = useState<string | null>(null);
  const [progress, setProgress] = useState({ rep: 0, gi: 0, shots: 0 });
  const [calProgress, setCalProgress] = useState<number | null>(null);
  const [repList, setRepList] = useState<Rep[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [viewRep, setViewRep] = useState<number | null>(null);

  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const frameRef = useRef<HTMLCanvasElement | null>(null);
  const fmRef = useRef<FaceMesh | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const busyRef = useRef(false);
  const voiceRef = useRef<ExamVoice | null>(null);
  const runRef = useRef<Run>(newRun());
  const stageRef = useRef<Stage>("setup");
  const calRef = useRef<DistanceCal | null>(null);
  const settingsRef = useRef({ reps: 3, perGaze: 2 });
  const calSamples = useRef<{ spans: number[]; centres: [number, number][] } | null>(null);
  const tickRef = useRef({ lastUi: 0, times: [] as number[] });
  const queueRef = useRef<Promise<void>>(Promise.resolve());
  stageRef.current = stage;
  calRef.current = cal;
  settingsRef.current = { reps, perGaze };

  useEffect(() => {
    setCal(loadDistanceCal(storage()));
    try {
      const v = storage()?.getItem("beanhealth.exam.voiceSpeed");
      if (v && v in VOICE_RATES) setVoiceSpeed(v as VoiceSpeed);
    } catch { /* default */ }
  }, []);

  useEffect(() => { if (voiceRef.current) voiceRef.current.rate = VOICE_RATES[voiceSpeed]; }, [voiceSpeed]);

  // ── Overlay: the face outline and eye marks for the locked position ──────

  const drawOverlay = useCallback((W: number, H: number, locked: boolean) => {
    const canvas = overlayRef.current, video = videoRef.current, c = calRef.current;
    if (!canvas || !video) return;
    const cw = video.clientWidth, ch = video.clientHeight;
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, cw, ch);
    if (!c) return;
    const s = Math.max(cw / W, ch / H), ox = (cw - W * s) / 2, oy = (ch - H * s) / 2;
    // At the target distance the eye corners are this far apart; a face is about 1.7× as wide.
    const span = (c.k / c.distanceCm) * W * s;
    const ex = ox + c.centre[0] * W * s, ey = oy + c.centre[1] * H * s;
    const fw = span * 1.75, fh = fw * 1.38;
    ctx.lineWidth = 3;
    ctx.strokeStyle = locked ? "#22c55e" : "rgba(255,255,255,0.85)";
    ctx.setLineDash(locked ? [] : [10, 8]);
    ctx.beginPath();
    ctx.ellipse(ex, ey + fh * 0.12, fw / 2, fh / 2, 0, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.lineWidth = 2;
    for (const side of [-1, 1]) {
      ctx.beginPath();
      ctx.arc(ex + side * span * 0.35, ey, span * 0.07, 0, 2 * Math.PI);
      ctx.stroke();
    }
  }, []);

  // ── The test's step on every processed frame ─────────────────────────────

  const voice = () => voiceRef.current;

  const startGaze = useCallback(() => {
    const run = runRef.current;
    const g = SELF_GAZES[run.gi];
    const token = ++run.token;
    run.phase = "instructing";
    run.photos[g] = [];
    run.lostSince = null;
    setPhase("instructing");
    setProgress({ rep: run.rep, gi: run.gi, shots: 0 });
    void (voice()?.say(gazeInstruction(g)) ?? Promise.resolve()).then(() => {
      if (runRef.current.token !== token || runRef.current.phase !== "instructing") return;
      runRef.current.phase = "settle";
      runRef.current.t0 = performance.now();
      setPhase("settle");
    });
  }, []);

  const analyse = useCallback((n: number, files: Partial<Record<ExamGaze, File[]>>) => {
    queueRef.current = queueRef.current.then(async () => {
      setRepList((l) => l.map((r) => (r.n === n ? { ...r, status: "analysing", error: null } : r)));
      try {
        const result = await analyseNineGaze(files, null);
        setRepList((l) => l.map((r) => (r.n === n ? { ...r, status: "done", result, files: {} } : r)));
      } catch (e) {
        const msg = e instanceof Error ? e.message : "NETWORK_ERROR";
        setRepList((l) => l.map((r) => (r.n === n ? { ...r, status: "failed", error:
          msg === "TIMEOUT" ? "The analysis took too long." : msg === "NETWORK_ERROR" ? "The server could not be reached." : msg } : r)));
      }
    });
  }, []);

  const finishRep = useCallback(async (now: number) => {
    const run = runRef.current;
    const n = run.rep + 1;
    const pending = run.photos;
    const dist = run.distances.length ? run.distances.reduce((a, b) => a + b, 0) / run.distances.length : null;
    run.photos = {};
    run.distances = [];
    const total = settingsRef.current.reps;
    if (n < total) {
      Object.assign(run, { phase: "rest", rep: n, gi: 0, t0: now, lockedSince: null });
      setPhase("rest");
      setProgress({ rep: n, gi: 0, shots: 0 });
      void voice()?.say(`Round ${n} done. Sit back for a moment, then look at the screen and line up again.`);
    } else {
      run.phase = "rest";
      run.token++;
      void voice()?.say("All rounds done. You can pick up the phone.");
      setStage("results");
    }
    const files: Partial<Record<ExamGaze, File[]>> = {};
    let count = 0;
    for (const [g, ps] of Object.entries(pending) as [ExamGaze, Promise<File | null>[]][]) {
      const got = (await Promise.all(ps)).filter((f): f is File => f !== null);
      if (got.length) { files[g] = got; count += got.length; }
    }
    setRepList((l) => [...l, { n, photos: count, distanceCm: dist, status: "analysing", result: null, error: null, files }]);
    analyse(n, files);
  }, [analyse]);

  const testTick = useCallback((
    now: number, lock: LockState, points: V3[] | null, pose: ExamHeadPose | null,
    distance: number | null, centre: [number, number] | null,
  ) => {
    const run = runRef.current;
    const v = voice();
    switch (run.phase) {
      case "intro":
      case "instructing":
        return;
      case "rest":
        if (stageRef.current === "test" && now - run.t0 > REST_MS) { run.phase = "lock"; setPhase("lock"); }
        return;
      case "lock":
        if (lock.locked) {
          run.lockedSince ??= now;
          if (now - run.lockedSince > LOCK_HOLD_MS && pose && centre) {
            run.lockedSince = null;
            run.ref = { pose, distanceCm: distance, centre };
            setLostReason(null);
            startGaze();
          }
          else if (now - run.lastBeep > 140) { v?.beep(1250, 45); run.lastBeep = now; }
        } else {
          run.lockedSince = null;
        }
        return;
      case "settle":
        if (now - run.t0 > SETTLE_MS) { run.phase = "shoot"; run.nextShot = now; setPhase("shoot"); }
        return;
      case "shoot": {
        const g = SELF_GAZES[run.gi];
        const hold = run.ref ? holdState(run.ref, pose, distance, centre) : { held: lock.locked, reason: null };
        if (!hold.held || !points || !frameRef.current) {
          run.lostSince ??= now;
          if (now - run.lastBeep > 450) { v?.beep(240, 160); run.lastBeep = now; }
          if (now - run.lostSince > LOST_MS) {
            const why = hold.reason ?? "Your head moved";
            run.token++;
            run.photos[g] = [];
            run.phase = "lock";
            run.lostSince = null;
            run.ref = null;
            setPhase("lock");
            setLostReason(why);
            void v?.say(`${why}. Look at the screen and line up again.`);
          }
          return;
        }
        run.lostSince = null;
        if (now < run.nextShot) return;
        const shots = run.photos[g] ?? (run.photos[g] = []);
        shots.push(facePhoto(frameRef.current, points, `${g}_${run.rep + 1}_${shots.length + 1}.jpg`));
        if (distance !== null) run.distances.push(distance);
        run.nextShot = now + PHOTO_GAP_MS;
        v?.beep(990, 30, 0.12);
        setProgress({ rep: run.rep, gi: run.gi, shots: shots.length });
        if (shots.length >= settingsRef.current.perGaze) {
          v?.chime();
          if (run.gi + 1 < SELF_GAZES.length) { run.gi++; startGaze(); }
          else void finishRep(now);
        }
        return;
      }
    }
  }, [finishRep, startGaze]);

  const processResults = useCallback((r: Results) => {
    const frame = frameRef.current;
    const c = calRef.current;
    if (!frame) return;
    const now = performance.now();
    const W = frame.width, H = frame.height;
    const t = tickRef.current;
    t.times.push(now);
    while (t.times.length > 30) t.times.shift();

    const lms = r.multiFaceLandmarks?.[0];
    const points: V3[] | null = lms && lms.length >= 478 ? lms.map((q) => [q.x * W, q.y * H, q.z * W]) : null;
    const pose = points ? headPose(points) : null;
    const span = points ? canthalSpanPx(points, pose) : null;
    const centre = points ? eyeMidpoint(points, W, H) : null;
    const distance = c && span ? distanceFrom(c, span, W, H) : null;
    const lock = c ? lockState(pose, distance, centre, c, c.distanceCm) : null;

    const st = stageRef.current;
    if (st === "measure" && calSamples.current && points && pose && span && centre
        && Math.abs(pose.yaw_deg) <= LOCK_TOLERANCE_DEG && Math.abs(pose.pitch_deg) <= LOCK_TOLERANCE_DEG) {
      const s = calSamples.current;
      s.spans.push(span);
      s.centres.push(centre);
      setCalProgress(s.spans.length / CAL_FRAMES);
      if (s.spans.length >= CAL_FRAMES) {
        const d = Number(rulerCm);
        const next = calibrateDistance(s.spans, s.centres, W, H, d, new Date().toISOString());
        calSamples.current = null;
        setCalProgress(null);
        if (next) {
          setCal(next);
          calRef.current = next;
          try { storage()?.setItem(DISTANCE_CAL_KEY, JSON.stringify(next)); } catch { /* kept for this visit only */ }
          voiceRef.current?.chime();
        }
      }
    }
    if (st === "test" && lock) testTick(now, lock, points, pose, distance, centre);
    drawOverlay(W, H, lock?.locked ?? false);
    if (now - t.lastUi > UI_EVERY_MS) {
      t.lastUi = now;
      const spanT = t.times.length > 1 ? t.times[t.times.length - 1] - t.times[0] : 0;
      setLive({ pose, distanceCm: distance, lock, fps: spanT > 0 ? ((t.times.length - 1) * 1000) / spanT : null });
    }
  }, [drawOverlay, rulerCm, testTick]);

  const processRef = useRef(processResults);
  processRef.current = processResults;

  // ── Camera, Face Mesh, frame loop ────────────────────────────────────────

  const cameraOn = stage === "measure" || stage === "test";

  useEffect(() => {
    if (!cameraOn || fmRef.current) return;
    let cancelled = false;
    (async () => {
      try {
        const { FaceMesh: Ctor } = await import("@mediapipe/face_mesh");
        if (cancelled) return;
        const fm = new Ctor({ locateFile: (f: string) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4/${f}` });
        fm.setOptions({ maxNumFaces: 1, refineLandmarks: true, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
        fm.onResults((res) => processRef.current(res));
        fmRef.current = fm;
      } catch (e) {
        console.warn("[SelfGazeTest] Face Mesh failed to load:", e);
        setError("The face-tracking model could not be loaded. Check your connection and reload.");
      }
    })();
    return () => { cancelled = true; };
  }, [cameraOn]);

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach((tr) => tr.stop());
    fmRef.current?.close().catch(() => undefined);
    fmRef.current = null;
    voiceRef.current?.close();
  }, []);

  useEffect(() => {
    if (!cameraOn) {
      streamRef.current?.getTracks().forEach((tr) => tr.stop());
      streamRef.current = null;
      return;
    }
    if (streamRef.current) return;
    (async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 3840 }, height: { ideal: 2160 }, frameRate: { ideal: 30 } },
          audio: false,
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : "Camera access was denied.");
      }
    })();
  }, [cameraOn]);

  useEffect(() => {
    if (!cameraOn) return;
    let alive = true, raf = 0;
    const tick = async () => {
      if (!alive) return;
      const video = videoRef.current, fm = fmRef.current;
      if (video && fm && video.readyState >= 2 && video.videoWidth && !busyRef.current) {
        frameRef.current ??= document.createElement("canvas");
        const frame = frameRef.current;
        if (frame.width !== video.videoWidth || frame.height !== video.videoHeight) {
          frame.width = video.videoWidth;
          frame.height = video.videoHeight;
        }
        frame.getContext("2d", { willReadFrequently: true })?.drawImage(video, 0, 0);
        busyRef.current = true;
        try { await fm.send({ image: frame }); } catch (e) { console.warn("[SelfGazeTest] frame failed:", e); }
        finally { busyRef.current = false; }
      }
      if (alive) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => { alive = false; cancelAnimationFrame(raf); };
  }, [cameraOn]);

  // Nobody touches the phone during the test: keep the screen awake.
  useEffect(() => {
    if (!cameraOn || !("wakeLock" in navigator)) return;
    let lock: WakeLockSentinel | null = null, alive = true;
    const acquire = () => {
      if (document.visibilityState !== "visible") return;
      navigator.wakeLock.request("screen").then((l) => { if (alive) lock = l; else void l.release(); }).catch(() => undefined);
    };
    acquire();
    document.addEventListener("visibilitychange", acquire);
    return () => { alive = false; document.removeEventListener("visibilitychange", acquire); void lock?.release().catch(() => undefined); };
  }, [cameraOn]);

  // ── Flow ────────────────────────────────────────────────────────────────

  const unlockVoice = () => {
    voiceRef.current ??= new ExamVoice();
    voiceRef.current.rate = VOICE_RATES[voiceSpeed];
    voiceRef.current.unlock();
    return voiceRef.current;
  };

  const startTest = () => {
    setError(null);
    const v = unlockVoice();
    const run = newRun();
    runRef.current = run;
    setPhase("intro");
    setProgress({ rep: 0, gi: 0, shots: 0 });
    setRepList([]);
    setViewRep(null);
    setStage("test");
    void v.say(INTRO).then(() => {
      if (runRef.current === run && run.phase === "intro") { run.phase = "lock"; setPhase("lock"); }
    });
  };

  const startMeasure = () => {
    setError(null);
    unlockVoice();
    calSamples.current = null;
    setCalProgress(null);
    setStage("measure");
  };

  const stop = () => {
    runRef.current.token++;
    runRef.current.phase = "rest";
    voiceRef.current?.silence();
    setStage(repList.length ? "results" : "setup");
  };

  const saveData = () => {
    const data = {
      kind: "beanhealth.self_gaze_test",
      saved_at: new Date().toISOString(),
      distance_calibration: cal,
      photos_per_gaze: perGaze,
      repetitions: repList.map((r) => ({
        n: r.n, photos: r.photos, distance_cm: r.distanceCm, status: r.status,
        result: r.result ? withoutImages(r.result) : null,
      })),
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `self-gaze-test-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  };

  // ── Render ──────────────────────────────────────────────────────────────

  if (stage === "setup" || stage === "results") {
    return (
      <div className="space-y-6">
        {stage === "results" && (
          <ResultsView reps={repList} perGaze={perGaze} onRetry={(n) => {
            const r = repList.find((x) => x.n === n);
            if (r) analyse(n, r.files);
          }} viewRep={viewRep} setViewRep={setViewRep} onSave={saveData} />
        )}
        <div className="surface-raised p-5 sm:p-6 max-w-xl space-y-5">
          <div>
            <p className="eyebrow">Self test · eyes only</p>
            <h2 className="display-md mt-1">{stage === "results" ? "Run it again" : "Test the nine-gaze exam on yourself"}</h2>
            <p className="lede text-[14px] mt-2">
              Front camera. Your head stays still; only your eyes move to nine points in the room. Repeat it a few
              times to see whether the readings repeat. No stand, no printout.
            </p>
          </div>

          <ol className="text-[13px] text-ink-700 space-y-1.5 list-decimal pl-5">
            <li>Prop the phone upright at eye level (books, a mug), screen facing you, brightness at maximum.</li>
            <li>Choose 8 points on the walls around the phone: up, down, left, right and the 4 corners, about 25–30° out
              (2 m away that is about 1 m to the side). Use the same points every round.</li>
            <li>Sit so your face fills the outline and the dot is in the box. Keep the head there.</li>
            <li>Listen: look where it says, eyes only, until the chime.</li>
          </ol>

          <div className="rounded-md border border-ink-100 p-3 space-y-2">
            <p className="text-[13px] font-semibold text-ink-900">Distance (once)</p>
            {cal ? (
              <p className="text-[12.5px] text-ink-600">
                Measured at {cal.distanceCm} cm on {new Date(cal.at).toLocaleDateString()} · ±{(cal.scatter * 100).toFixed(1)}% between frames.
                The test locks you at this distance.
              </p>
            ) : (
              <p className="text-[12.5px] text-ink-600">
                Needed once: hold the phone at a measured distance from your eyes; the phone learns how big your face
                is there.
              </p>
            )}
            <label className="block text-[12.5px] text-ink-700">
              Distance you will measure with a ruler (cm, screen to eyes)
              <input type="number" inputMode="decimal" min={20} max={60} step={1} value={rulerCm}
                     onChange={(e) => setRulerCm(e.target.value)}
                     className="mt-1 block w-28 border border-ink-200 rounded-md px-3 py-1.5" />
            </label>
            <button className="btn-secondary" onClick={startMeasure}>{cal ? "Measure again" : "Measure distance"}</button>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <label className="text-[12.5px] text-ink-700">Rounds
              <select className="mt-1 block w-full border border-ink-200 rounded-md px-2 py-1.5 bg-white" value={reps}
                      onChange={(e) => setReps(Number(e.target.value))}>
                {[1, 2, 3, 4, 5].map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
            </label>
            <label className="text-[12.5px] text-ink-700">Photos per gaze
              <select className="mt-1 block w-full border border-ink-200 rounded-md px-2 py-1.5 bg-white" value={perGaze}
                      onChange={(e) => setPerGaze(Number(e.target.value))}>
                {[1, 2, 3].map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
            </label>
            <label className="text-[12.5px] text-ink-700">Voice
              <select className="mt-1 block w-full border border-ink-200 rounded-md px-2 py-1.5 bg-white" value={voiceSpeed}
                      onChange={(e) => setVoiceSpeed(e.target.value as VoiceSpeed)}>
                <option value="slow">Slow</option><option value="normal">Normal</option><option value="fast">Fast</option>
              </select>
            </label>
          </div>

          {error && <p className="text-[13px] text-red-600">{error}</p>}
          <button className="btn-primary w-full" disabled={!cal} onClick={startTest}>
            {cal ? "Start the test" : "Measure the distance first"}
          </button>
          <p className="text-[11.5px] text-ink-400">
            Photos are cropped to your face, sent for analysis after each round, and not stored. Decision support, not a diagnosis.
          </p>
        </div>
      </div>
    );
  }

  // Camera stages: fixed full screen, nothing scrolls. Top: the light. Then the tracker. Then your picture.
  // Eyes on a room point: the screen stays exactly as bright (it lights the face); only the words change.
  const looking = stage === "test" && (phase === "instructing" || phase === "settle" || phase === "shoot");
  const gaze = SELF_GAZES[progress.gi];
  const lock = live.lock;
  const facing = live.pose !== null && Math.abs(live.pose.yaw_deg) <= LOCK_TOLERANCE_DEG
    && Math.abs(live.pose.pitch_deg) <= LOCK_TOLERANCE_DEG;
  const hint = stage === "measure"
    ? (!live.pose ? "Face the phone so it can see both eyes"
      : !facing ? "Face the camera straight: dot in the box"
        : calProgress !== null ? "Measuring — hold still, look at the camera"
          : `Hold the phone ${rulerCm} cm from your eyes, then tap Measure`)
    : phase === "intro" ? "Listen…"
      : phase === "rest" ? "Round done — sit back, then line up again"
        : looking ? `Eyes on: ${gazeShort(gaze)} · head still`
          : lock?.locked ? "Locked — hold still"
            : lostReason ? `${lostReason} — line up again: ${lock?.hints[0] ?? "dot in the box"}`
              : lock?.hints[0] ?? "Face the phone";

  return (
    <div className="fixed inset-0 z-50 bg-black text-white flex flex-col select-none">
      {/* 1 · The light: the screen's own lamp for the corneal reflex, just under the camera. */}
      <div className="flex-none relative h-[13dvh] flex items-start justify-center pt-[2dvh]">
        <div className="rounded-full bg-white shadow-[0_0_40px_10px_rgba(255,255,255,0.6)]"
             style={{ width: "min(9dvh, 20vw)", height: "min(9dvh, 20vw)" }} aria-label="Light" />
        <button className="absolute left-3 top-3 rounded-full bg-white/10 text-white/70 text-[12px] px-3 py-1.5" onClick={stop}>
          ✕ {repList.length ? "Stop" : "Exit"}
        </button>
        <span className="absolute right-3 top-3 rounded-full bg-white/10 text-white/60 text-[11.5px] font-mono px-3 py-1.5">
          {stage === "test" ? `Round ${progress.rep + 1}/${reps}` : "Distance"}
        </span>
      </div>

      {/* 2 · The tracker: dot in the box, distance, what to do. */}
      <div className="flex-none px-3 pb-2">
        <div className="rounded-xl bg-neutral-900 border border-white/10 p-2.5 flex gap-3 items-stretch">
          <Tracker pose={live.pose} locked={lock?.locked ?? false} />
          <div className="flex-1 min-w-0 flex flex-col gap-1.5">
            <DistanceBar cm={live.distanceCm} target={cal?.distanceCm ?? Number(rulerCm)} measuring={stage === "measure"} />
            <p className={`text-[14px] font-semibold leading-snug ${looking ? "text-white" : lock?.locked && stage === "test" ? "text-emerald-400" : "text-amber-300"}`}>{hint}</p>
            {stage === "test" && <GazeDots gi={progress.gi} phase={phase} />}
            {stage === "test" && phase !== "lock" && phase !== "intro" && phase !== "rest" && (
              <p className="text-[12px] text-white/60">Now: {gazeShort(gaze)} · photo {Math.min(progress.shots + 1, perGaze)}/{perGaze}</p>
            )}
          </div>
        </div>
      </div>

      {/* 3 · Your picture, mirrored like a mirror, with the outline to fill. */}
      <div className="flex-1 min-h-0 relative mx-3 mb-3 rounded-xl overflow-hidden bg-neutral-950">
        <div className="absolute inset-0 -scale-x-100">
          <video ref={videoRef} playsInline muted className="w-full h-full object-cover" />
          <canvas ref={overlayRef} className="absolute inset-0 w-full h-full pointer-events-none" />
        </div>
        {stage === "measure" && (
          <div className="absolute inset-x-3 bottom-3 flex flex-col gap-2">
            {cal && calProgress === null && (
              <p className="rounded-md bg-black/60 px-3 py-2 text-[12.5px]">Saved: {cal.distanceCm} cm. Now reading {live.distanceCm ? `${live.distanceCm.toFixed(1)} cm` : "–"}.</p>
            )}
            <div className="flex gap-2">
              <button className="btn-primary flex-1" disabled={calProgress !== null || !live.pose}
                      onClick={() => { calSamples.current = { spans: [], centres: [] }; setCalProgress(0); }}>
                {calProgress !== null ? `Measuring ${Math.round(calProgress * 100)}%` : `Measure at ${rulerCm} cm`}
              </button>
              <button className="btn-secondary" onClick={() => setStage("setup")}>{cal ? "Done" : "Cancel"}</button>
            </div>
          </div>
        )}
        {error && <p className="absolute inset-x-3 top-3 rounded-md bg-red-600/90 px-3 py-2 text-[13px]">{error}</p>}
      </div>
    </div>
  );
}

// ── The tracker pieces ─────────────────────────────────────────────────────

const MAP = 120, MC = MAP / 2, PX_PER_DEG = 2.4;   // ±25° across the map

function Tracker({ pose, locked }: { pose: ExamHeadPose | null; locked: boolean }) {
  const at = (deg: number) => MC + Math.max(-24, Math.min(24, deg)) * PX_PER_DEG;
  const box = LOCK_TOLERANCE_DEG * PX_PER_DEG;
  const dot = pose ? trackerDot(pose) : null;
  return (
    <svg viewBox={`0 0 ${MAP} ${MAP}`} className="h-[19dvh] max-h-[150px] w-auto flex-none" role="img"
         aria-label="Head angle: keep the dot in the box">
      <rect x="0.5" y="0.5" width={MAP - 1} height={MAP - 1} rx="10" fill="#0a0a0a" stroke="#333" />
      <line x1={MC} y1="8" x2={MC} y2={MAP - 8} stroke="#262626" />
      <line x1="8" y1={MC} x2={MAP - 8} y2={MC} stroke="#262626" />
      <rect x={MC - box} y={MC - box} width={2 * box} height={2 * box} rx="4"
            fill={locked ? "#064e3b" : "#1e293b"} stroke={locked ? "#22c55e" : "#60a5fa"} strokeWidth="2" />
      {/* Mirrored like your picture: turn your face to your right and the dot goes right. */}
      {dot && <circle cx={at(dot.x)} cy={at(-dot.y)} r="6" fill={locked ? "#22c55e" : "#f59e0b"} stroke="#000" strokeWidth="1.5" />}
      <text x={MC} y="7" textAnchor="middle" fontSize="7" fill="#737373">chin up</text>
      <text x={MC} y={MAP - 2} textAnchor="middle" fontSize="7" fill="#737373">chin down</text>
    </svg>
  );
}

function DistanceBar({ cm, target, measuring }: { cm: number | null; target: number; measuring: boolean }) {
  const lo = target * 0.75, hi = target * 1.25;
  const pos = (v: number) => `${Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100))}%`;
  const ok = cm !== null && Math.abs(cm - target) <= 0.07 * target;
  return (
    <div>
      <div className="flex justify-between text-[11px] text-white/50">
        <span>closer</span>
        <span className={`font-mono text-[12.5px] ${ok ? "text-emerald-400" : "text-white/80"}`}>
          {measuring && cm === null ? "–" : cm === null ? "distance ?" : `${cm.toFixed(1)} cm`} · target {target}
        </span>
        <span>farther</span>
      </div>
      <div className="relative h-2.5 mt-1 rounded-full bg-white/10">
        <div className="absolute inset-y-0 rounded-full bg-emerald-500/40" style={{ left: pos(target * 0.93), right: `calc(100% - ${pos(target * 1.07)})` }} />
        {cm !== null && <div className={`absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3.5 h-3.5 rounded-full border border-black ${ok ? "bg-emerald-400" : "bg-amber-400"}`} style={{ left: pos(cm) }} />}
      </div>
    </div>
  );
}

function GazeDots({ gi, phase }: { gi: number; phase: Phase }) {
  return (
    <div className="flex gap-1" aria-label={`Gaze ${gi + 1} of ${SELF_GAZES.length}`}>
      {SELF_GAZES.map((g, i) => (
        <span key={g} title={gazeShort(g)} className={`h-2 flex-1 rounded-full ${
          i < gi ? "bg-emerald-500" : i === gi && phase !== "lock" && phase !== "intro" ? "bg-amber-400" : "bg-white/15"}`} />
      ))}
    </div>
  );
}

// ── Results: how well the rounds agree ──────────────────────────────────────

function fmtSpread(s: Spread, digits = 1): string {
  if (s.mean === null) return "–";
  return `${s.mean.toFixed(digits)}${s.sd !== null ? ` ± ${s.sd.toFixed(digits)}` : ""}`;
}

function Agreement({ s }: { s: Spread }) {
  if (s.sd === null || s.statedError === null) return <span className="text-ink-400">–</span>;
  const ok = s.sd <= s.statedError;
  return <span className={ok ? "text-emerald-700" : "text-amber-700"}>{ok ? "within" : "wider"} (±{s.statedError.toFixed(1)})</span>;
}

function ResultsView({ reps, perGaze, onRetry, viewRep, setViewRep, onSave }: {
  reps: Rep[]; perGaze: number; onRetry: (n: number) => void;
  viewRep: number | null; setViewRep: (n: number | null) => void; onSave: () => void;
}) {
  const results = reps.map((r) => r.result);
  const rows = repeatability(results);
  const pending = reps.some((r) => r.status === "analysing");
  const shown = reps.find((r) => r.n === viewRep)?.result ?? null;
  return (
    <div className="space-y-4">
      <div className="surface-raised p-5 space-y-3">
        <p className="eyebrow">Self test · repeatability</p>
        <h2 className="display-md text-[20px]">{reps.length} round{reps.length === 1 ? "" : "s"} · {perGaze} photo{perGaze === 1 ? "" : "s"} per gaze</h2>
        <ul className="text-[13px] space-y-1.5">
          {reps.map((r) => (
            <li key={r.n} className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
              <span className="font-semibold text-ink-900">Round {r.n}</span>
              <span className="text-ink-500">{r.photos} photos{r.distanceCm ? ` · ${r.distanceCm.toFixed(1)} cm` : ""}</span>
              {r.status === "analysing" && <span className="text-ink-500">analysing…</span>}
              {r.status === "failed" && (
                <span className="text-red-600">{r.error} <button className="underline" onClick={() => onRetry(r.n)}>Retry</button></span>
              )}
              {r.result && <span className="text-ink-700">{r.result.classification.headline}</span>}
              {r.result && (
                <button className="text-blue-600 hover:underline" onClick={() => setViewRep(viewRep === r.n ? null : r.n)}>
                  {viewRep === r.n ? "Hide steps" : "Show steps"}
                </button>
              )}
            </li>
          ))}
        </ul>
        {pending && <p className="text-[12px] text-ink-400">Each round takes about 1 minute to analyse.</p>}
      </div>

      <div className="surface-raised p-5 space-y-2 overflow-x-auto">
        <p className="eyebrow">Per gaze · mean ± SD across rounds</p>
        <p className="text-[12px] text-ink-500">
          Deviation in PD (+ eso / − exo; + right hyper). &ldquo;within&rdquo; = the rounds scatter no more than the error the
          analysis states for one round, in brackets. Eye turn = how far each eye moved from straight ahead.
        </p>
        <table className="w-full text-[12.5px] min-w-[560px]">
          <thead className="text-left text-ink-400">
            <tr>
              <th className="font-normal py-1">Gaze</th>
              <th className="font-normal">Horizontal PD</th><th className="font-normal">vs error</th>
              <th className="font-normal">Vertical PD</th><th className="font-normal">vs error</th>
              <th className="font-normal">Eye turn R / L (°)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.gaze} className="border-t border-ink-100">
                <td className="py-1.5 pr-2 text-ink-900">{gazeShort(row.gaze)}</td>
                <td className="font-mono">{fmtSpread(row.horizontalPd)}</td>
                <td><Agreement s={row.horizontalPd} /></td>
                <td className="font-mono">{fmtSpread(row.verticalPd)}</td>
                <td><Agreement s={row.verticalPd} /></td>
                <td className="font-mono">{row.gaze === "primary" ? "—" : `${fmtSpread(row.excursionDeg.R, 0)} / ${fmtSpread(row.excursionDeg.L, 0)}`}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="flex flex-wrap gap-2 pt-2">
          <button className="btn-secondary" disabled={!reps.some((r) => r.result)} onClick={onSave}>Save data (JSON, no photos)</button>
        </div>
      </div>

      {shown && (
        <div>
          <p className="eyebrow mb-2">Round {viewRep} · every step</p>
          <NineGazeSteps result={shown} />
        </div>
      )}
    </div>
  );
}
