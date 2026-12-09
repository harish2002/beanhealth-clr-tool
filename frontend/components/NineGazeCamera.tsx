"use client";

/**
 * BeanHealth CLR — nine-gaze photos taken with the camera
 * =======================================================
 *
 * Full-screen viewfinder for the operator. The phone (rear camera, torch on)
 * faces the patient; the patient keeps the head still and follows a target
 * with the eyes. Every frame the face mesh gives:
 *
 *   - a fixed-aspect box over both eyes (the same framing for every gaze),
 *   - each iris circle and its centre, the light reflex when one is seen,
 *   - the head's direction from the nose,
 *
 * and the checks of lib/gazeCapture turn green one by one: face, distance,
 * head (facing for the first photo, still against it for the rest), eyes
 * (moved far enough the asked way) and light reflex. All green for HOLD_MS
 * and the photo is taken by itself — the ring round the shutter shows the
 * hold — or the operator presses the shutter. Each gaze can take up to three
 * photos (the server averages them). The montage of standardised eye strips
 * fills as it goes; tapping a cell retakes it.
 *
 * Photos are cropped to the face and kept in memory only, until "Use these
 * photos" hands them to the nine-gaze page, which uploads them on "Analyse".
 */

import { useCallback, useEffect, useRef, useState } from "react";
import type { FaceMesh, Results } from "@mediapipe/face_mesh";
import { headPose } from "@/lib/examLandmarks";
import { detectReflex, rgbaToGray } from "@/lib/eyeVision";
import { ExamVoice, voiceFor } from "@/lib/examVoice";
import { hintIn, LANG_LABEL, promptIn, SPEECH_LANG, statusIn, type GuideLang } from "@/lib/gazeLang";
import { EXAMINER_GRID, POSITION_ARROW, POSITION_LABEL } from "@/lib/nineGaze";
import {
  COVER_ORDER, GAZE_VECTOR, HEAD_TURN_ORDER, HOLD_MS, LIDS_ORDER, PROTRUSION_ORDER, POSTURE_ORDER, TILT_ORDER, allOk, coveredEye, eyeGeometry, eyeStrip, faceBox, frameChecks, promptFor,
} from "@/lib/gazeCapture";
import type { CaptureRef, Check, EyeGeometry, V3 } from "@/lib/gazeCapture";
import type { ExamEye, ExamHeadPose, NineGazePosition } from "@/lib/types";

export interface CameraShot { file: File; strip: string }
export type CameraPhotos = Partial<Record<NineGazePosition, CameraShot[]>>;

const EYES: ExamEye[] = ["R", "L"];
const REFLEX_EVERY = 3;        // reflex search on every third frame (cost)
const UI_EVERY_MS = 100;
const TAKE_GAP_MS = 450;       // between the takes of one gaze
const JPEG_QUALITY = 0.92;
const STRIP_W = 480;           // montage strip width (px)
const C = { ok: "#2dd4bf", wait: "rgba(255,255,255,0.75)", iris: "#4ade80", reflex: "#fbbf24", aim: "#f87171" };

interface Live { checks: Check[]; pose: ExamHeadPose | null; hold: number; fps: number | null }

interface Props {
  order: NineGazePosition[];
  takes: number;
  auto: boolean;
  voice: boolean;
  /** Language of the on-screen and spoken guidance. */
  lang?: GuideLang;
  initial?: CameraPhotos;
  onDone: (photos: CameraPhotos) => void;
  onClose: () => void;
}

/** A level strip of both eyes, STRIP_W wide, as a JPEG data URL. */
function stripImage(frame: HTMLCanvasElement, points: V3[]): string {
  const b = eyeStrip(points, frame.width, frame.height);
  const out = document.createElement("canvas");
  out.width = STRIP_W;
  out.height = Math.round(STRIP_W * b.h / b.w);
  const g = out.getContext("2d");
  if (g) {
    const s = STRIP_W / b.w;
    g.translate(out.width / 2, out.height / 2);
    g.scale(s, s);
    g.rotate(-b.angle);
    g.drawImage(frame, -(b.x + b.w / 2), -(b.y + b.h / 2));
  }
  return out.toDataURL("image/jpeg", 0.85);
}

function facePhoto(frame: HTMLCanvasElement, points: V3[] | null, name: string): Promise<File | null> {
  const b = points ? faceBox(points, frame.width, frame.height) : { x: 0, y: 0, w: frame.width, h: frame.height };
  const crop = document.createElement("canvas");
  crop.width = b.w;
  crop.height = b.h;
  crop.getContext("2d")?.drawImage(frame, b.x, b.y, b.w, b.h, 0, 0, b.w, b.h);
  return new Promise((resolve) => {
    crop.toBlob((blob) => resolve(blob ? new File([blob], name, { type: "image/jpeg" }) : null), "image/jpeg", JPEG_QUALITY);
  });
}

export default function NineGazeCamera({ order, takes, auto, voice, lang = "en", initial = {}, onDone, onClose }: Props) {
  const [phase, setPhase] = useState<"capture" | "review">("capture");
  const [idx, setIdx] = useState(() => Math.max(0, order.findIndex((p) => (initial[p]?.length ?? 0) < takes)));
  const [shots, setShots] = useState<CameraPhotos>(initial);
  const [facing, setFacing] = useState<"environment" | "user">("environment");
  const [torch, setTorch] = useState<boolean | null>(null);
  const [live, setLive] = useState<Live>({ checks: [], pose: null, hold: 0, fps: null });
  const [flash, setFlash] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [last, setLast] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const frameRef = useRef<HTMLCanvasElement | null>(null);
  const fmRef = useRef<FaceMesh | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const busyRef = useRef(false);
  const voiceRef = useRef<ExamVoice | null>(null);
  const refRef = useRef<CaptureRef | null>(null);
  const shotsRef = useRef<CameraPhotos>(initial);
  const idxRef = useRef(idx);
  const takingRef = useRef(false);
  const greenSince = useRef<number | null>(null);
  const lastPoints = useRef<V3[] | null>(null);
  const reflexRef = useRef<Partial<Record<ExamEye, { ok: boolean; at: [number, number] | null }>>>({});
  const tick = useRef({ n: 0, lastUi: 0, times: [] as number[] });
  const skipped = useRef(new Set<NineGazePosition>());

  const position = order[idx];
  const mirrored = facing === "user";
  idxRef.current = idx;

  // No installed voice for the language: show the text only (another language's voice would garble it).
  const [noVoice, setNoVoice] = useState(false);
  const say = useCallback((text: string) => { if (voice && !noVoice) void voiceRef.current?.say(text); }, [voice, noVoice]);

  useEffect(() => {
    if (voice) {
      voiceRef.current = new ExamVoice();
      voiceRef.current.lang = SPEECH_LANG[lang];
      voiceRef.current.unlock();
    }
    return () => { voiceRef.current?.close(); voiceRef.current = null; };
  }, [voice, lang]);

  useEffect(() => {
    if (!voice || lang === "en" || typeof window === "undefined" || !window.speechSynthesis) { setNoVoice(false); return; }
    // Voices load asynchronously on some browsers.
    const check = () => setNoVoice(!voiceFor(SPEECH_LANG[lang]));
    check();
    window.speechSynthesis.addEventListener("voiceschanged", check);
    return () => window.speechSynthesis.removeEventListener("voiceschanged", check);
  }, [voice, lang]);

  useEffect(() => {
    if (phase !== "capture" || !position) return;
    const p = promptIn(position, lang);
    say(`${p.title}. ${p.sub}.`);
    greenSince.current = null;
  }, [phase, position, say, lang]);

  // ── Taking a photo ──────────────────────────────────────────────────────

  const advance = useCallback(() => {
    const open = (p: NineGazePosition) => (shotsRef.current[p]?.length ?? 0) < takes && !skipped.current.has(p);
    const next = order.findIndex((p, i) => i > idxRef.current && open(p));
    const any = next >= 0 ? next : order.findIndex(open);
    if (any >= 0) setIdx(any);
    else { setPhase("review"); say(statusIn(lang).done); }
  }, [order, takes, say, lang]);

  const take = useCallback(async (points: V3[] | null, pose: ExamHeadPose | null, eyes: Record<ExamEye, EyeGeometry> | null) => {
    const frame = frameRef.current;
    const pos = order[idxRef.current];
    if (!frame || !pos || takingRef.current) return;
    takingRef.current = true;
    const n = (shotsRef.current[pos]?.length ?? 0) + 1;
    const strip = points ? stripImage(frame, points) : frame.toDataURL("image/jpeg", 0.6);
    const file = await facePhoto(frame, points, `${pos}-${n}.jpg`);
    if (!file) { takingRef.current = false; return; }
    if (pos === "primary" && pose && eyes) {
      refRef.current = { pose, eyes: { R: { rightMm: eyes.R.rightMm, upMm: eyes.R.upMm }, L: { rightMm: eyes.L.rightMm, upMm: eyes.L.upMm } } };
    }
    shotsRef.current = { ...shotsRef.current, [pos]: [...(shotsRef.current[pos] ?? []), { file, strip }].slice(0, takes) };
    setShots(shotsRef.current);
    setLast(strip);
    setFlash(true);
    setTimeout(() => setFlash(false), 160);
    navigator.vibrate?.(40);
    voiceRef.current?.chime();
    greenSince.current = null;
    const done = (shotsRef.current[pos]?.length ?? 0) >= takes;
    setTimeout(() => { takingRef.current = false; if (done) advance(); }, TAKE_GAP_MS);
  }, [order, takes, advance]);

  // ── Each frame ──────────────────────────────────────────────────────────

  const draw = useCallback((points: V3[] | null, eyes: Record<ExamEye, EyeGeometry> | null, pose: ExamHeadPose | null, green: boolean) => {
    const cv = overlayRef.current, frame = frameRef.current;
    if (!cv || !frame) return;
    const dpr = window.devicePixelRatio || 1;
    const cw = cv.clientWidth, ch = cv.clientHeight;
    if (cv.width !== Math.round(cw * dpr) || cv.height !== Math.round(ch * dpr)) { cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr); }
    const g = cv.getContext("2d");
    if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, cw, ch);
    // object-cover mapping, frame px → screen px
    const s = Math.max(cw / frame.width, ch / frame.height);
    const ox = (cw - frame.width * s) / 2, oy = (ch - frame.height * s) / 2;
    const X = (x: number) => ox + x * s, Y = (y: number) => oy + y * s;

    if (!points || !eyes) {
      g.setLineDash([8, 8]);
      g.strokeStyle = "rgba(255,255,255,0.55)";
      g.lineWidth = 2;
      g.beginPath();
      g.ellipse(cw / 2, ch * 0.45, cw * 0.28, ch * 0.3, 0, 0, Math.PI * 2);
      g.stroke();
      g.setLineDash([]);
      return;
    }

    // Eye box: viewfinder corners, turned with the head's roll.
    const b = eyeStrip(points, frame.width, frame.height);
    g.save();
    g.translate(X(b.x + b.w / 2), Y(b.y + b.h / 2));
    g.rotate(b.angle);
    const w = b.w * s, h = b.h * s, k = Math.min(w, h) * 0.28;
    g.strokeStyle = green ? C.ok : C.wait;
    g.lineWidth = 3;
    g.lineCap = "round";
    for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      g.beginPath();
      g.moveTo(sx * w / 2, sy * (h / 2 - k));
      g.lineTo(sx * w / 2, sy * h / 2);
      g.lineTo(sx * (w / 2 - k), sy * h / 2);
      g.stroke();
    }
    g.restore();

    // Irises, centres, reflexes. In a cover photo the covered eye gets a dashed
    // ring: it should show no reflex, and its iris is not read.
    const covered = coveredEye(order[idxRef.current] ?? "primary");
    for (const e of EYES) {
      const ey = eyes[e];
      if (e === covered) {
        g.setLineDash([5, 5]);
        g.strokeStyle = reflexRef.current[e]?.ok ? C.aim : C.wait;
        g.lineWidth = 2;
        g.beginPath();
        g.arc(X(ey.centre[0]), Y(ey.centre[1]), ey.radius * s * 1.6, 0, Math.PI * 2);
        g.stroke();
        g.setLineDash([]);
        continue;
      }
      g.strokeStyle = C.iris;
      g.lineWidth = 2;
      g.beginPath();
      g.arc(X(ey.centre[0]), Y(ey.centre[1]), ey.radius * s, 0, Math.PI * 2);
      g.stroke();
      g.fillStyle = C.iris;
      g.beginPath();
      g.arc(X(ey.centre[0]), Y(ey.centre[1]), 2.5, 0, Math.PI * 2);
      g.fill();
      const r = reflexRef.current[e];
      if (r?.ok && r.at) {
        g.fillStyle = C.reflex;
        g.beginPath();
        g.arc(X(r.at[0]), Y(r.at[1]), 3.5, 0, Math.PI * 2);
        g.fill();
      }
    }

    // Head direction from the nose tip.
    if (pose) {
      const n = points[1];
      const L = Math.min(cw, ch) * 0.12;
      // Face-forward direction in the image: yaw + = toward the patient's right
      // (image left), pitch + = chin up. The canvas is mirrored with the video.
      const yaw = (pose.yaw_deg * Math.PI) / 180, pitch = (pose.pitch_deg * Math.PI) / 180;
      const dx = -Math.sin(yaw) * Math.cos(pitch) * L;
      const dy = -Math.sin(pitch) * L;
      g.strokeStyle = C.aim;
      g.lineWidth = 2.5;
      g.beginPath();
      g.moveTo(X(n[0]), Y(n[1]));
      g.lineTo(X(n[0]) + dx, Y(n[1]) + dy);
      g.stroke();
      g.fillStyle = C.aim;
      g.beginPath();
      g.arc(X(n[0]), Y(n[1]), 3, 0, Math.PI * 2);
      g.fill();
    }
  }, []);

  const onResults = useCallback((r: Results) => {
    const frame = frameRef.current;
    if (!frame) return;
    const now = performance.now();
    const W = frame.width, H = frame.height;
    const t = tick.current;
    t.n++;
    t.times.push(now);
    while (t.times.length > 30) t.times.shift();

    const lms = r.multiFaceLandmarks?.[0];
    const points: V3[] | null = lms && lms.length >= 478 ? lms.map((q) => [q.x * W, q.y * H, q.z * W]) : null;
    let pose: ExamHeadPose | null = null;
    let eyes: Record<ExamEye, EyeGeometry> | null = null;
    if (points) {
      try { pose = headPose(points); } catch { pose = null; }
      eyes = { R: eyeGeometry(points, "R"), L: eyeGeometry(points, "L") };
    }
    lastPoints.current = points;

    if (points && eyes && t.n % REFLEX_EVERY === 0) {
      const ctx = frame.getContext("2d", { willReadFrequently: true });
      for (const e of EYES) {
        const ey = eyes[e];
        const half = Math.max(8, Math.round(ey.radius * 1.6));
        const x0 = Math.max(0, Math.floor(ey.centre[0]) - half), y0 = Math.max(0, Math.floor(ey.centre[1]) - half);
        const x1 = Math.min(W, Math.floor(ey.centre[0]) + half), y1 = Math.min(H, Math.floor(ey.centre[1]) + half);
        if (!ctx || x1 - x0 < 8 || y1 - y0 < 8) { reflexRef.current[e] = { ok: false, at: null }; continue; }
        const img = ctx.getImageData(x0, y0, x1 - x0, y1 - y0);
        const res = detectReflex(rgbaToGray(img.data), x1 - x0, y1 - y0,
          { x: ey.centre[0] - x0, y: ey.centre[1] - y0 }, ey.radius);
        reflexRef.current[e] = res.status === "ok" ? { ok: true, at: [res.pos.x + x0, res.pos.y + y0] } : { ok: false, at: null };
      }
    } else if (!points) {
      reflexRef.current = {};
    }
    const rf = reflexRef.current;
    const reflex = rf.R && rf.L ? { R: rf.R.ok, L: rf.L.ok } : null;

    const pos = order[idxRef.current];
    const checks = pos ? frameChecks(pos, { pose, eyes, reflex }, refRef.current) : [];
    const green = allOk(checks) && !!reflex;
    let hold = 0;
    if (green && !takingRef.current) {
      greenSince.current ??= now;
      hold = Math.min(1, (now - greenSince.current) / HOLD_MS);
      if (auto && hold >= 1) void take(points, pose, eyes);
    } else if (!green) {
      greenSince.current = null;
    }
    draw(points, eyes, pose, green);
    if (now - t.lastUi > UI_EVERY_MS) {
      t.lastUi = now;
      const span = t.times.length > 1 ? t.times[t.times.length - 1] - t.times[0] : 0;
      setLive({ checks, pose, hold: auto ? hold : 0, fps: span > 0 ? ((t.times.length - 1) * 1000) / span : null });
    }
  }, [order, auto, take, draw]);

  const resultsRef = useRef(onResults);
  resultsRef.current = onResults;

  // ── Face mesh, camera, frame loop ───────────────────────────────────────

  const cameraOn = phase === "capture";

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const { FaceMesh: FaceMeshCtor } = await import("@mediapipe/face_mesh");
        if (cancelled) return;
        const fm = new FaceMeshCtor({ locateFile: (f: string) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4/${f}` });
        fm.setOptions({ maxNumFaces: 1, refineLandmarks: true, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
        fm.onResults((r) => resultsRef.current(r));
        fmRef.current = fm;
      } catch (e) {
        console.warn("[NineGazeCamera] Face Mesh failed to load:", e);
        setError("The face-tracking model could not be loaded. Check the connection and try again.");
      }
    })();
    return () => { cancelled = true; void fmRef.current?.close().catch(() => undefined); fmRef.current = null; };
  }, []);

  useEffect(() => {
    if (!cameraOn) return;
    let stopped = false;
    (async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: facing }, width: { ideal: 3840 }, height: { ideal: 2160 }, frameRate: { ideal: 30 } },
          audio: false,
        });
        if (stopped) { stream.getTracks().forEach((t) => t.stop()); return; }
        streamRef.current = stream;
        if (videoRef.current) { videoRef.current.srcObject = stream; await videoRef.current.play(); }
        const track = stream.getVideoTracks()[0];
        const caps = (track.getCapabilities?.() ?? {}) as MediaTrackCapabilities & { torch?: boolean };
        if (caps.torch) {
          try { await track.applyConstraints({ advanced: [{ torch: true } as MediaTrackConstraintSet] }); setTorch(true); }
          catch { setTorch(false); }
        } else setTorch(null);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Camera access was denied.");
      }
    })();
    return () => {
      stopped = true;
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    };
  }, [cameraOn, facing]);

  useEffect(() => {
    if (!cameraOn) return;
    let alive = true, raf = 0;
    const loop = async () => {
      if (!alive) return;
      const video = videoRef.current, fm = fmRef.current;
      if (video && fm && video.readyState >= 2 && video.videoWidth && !busyRef.current) {
        frameRef.current ??= document.createElement("canvas");
        const frame = frameRef.current;
        if (frame.width !== video.videoWidth || frame.height !== video.videoHeight) { frame.width = video.videoWidth; frame.height = video.videoHeight; }
        frame.getContext("2d", { willReadFrequently: true })?.drawImage(video, 0, 0);
        busyRef.current = true;
        try { await fm.send({ image: frame }); } catch (e) { console.warn("[NineGazeCamera] frame failed:", e); }
        finally { busyRef.current = false; }
      }
      if (alive) raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => { alive = false; cancelAnimationFrame(raf); };
  }, [cameraOn]);

  useEffect(() => {
    if (!cameraOn || !("wakeLock" in navigator)) return;
    let lock: WakeLockSentinel | null = null, alive = true;
    navigator.wakeLock.request("screen").then((l) => { if (alive) lock = l; else void l.release(); }).catch(() => undefined);
    return () => { alive = false; void lock?.release().catch(() => undefined); };
  }, [cameraOn]);

  const toggleTorch = useCallback(async () => {
    const track = streamRef.current?.getVideoTracks()[0];
    if (!track || torch === null) return;
    try { await track.applyConstraints({ advanced: [{ torch: !torch } as MediaTrackConstraintSet] }); setTorch(!torch); }
    catch { setTorch(null); }
  }, [torch]);

  const skip = () => {
    if (position) skipped.current.add(position);
    advance();
  };

  const retake = (pos: NineGazePosition) => {
    skipped.current.delete(pos);
    shotsRef.current = { ...shotsRef.current, [pos]: [] };
    if (pos === "primary") refRef.current = null;
    setShots(shotsRef.current);
    setIdx(order.indexOf(pos));
    setPhase("capture");
  };

  // ── View ────────────────────────────────────────────────────────────────

  const prompt = position ? promptIn(position, lang) : null;
  const english = position && lang !== "en" ? promptFor(position) : null;
  const status = statusIn(lang);
  const firstBadHint = (c: Check | undefined) => (c && position ? hintIn(c, position, lang) : null);
  const firstBad = live.checks.find((c) => !c.ok);
  const done = order.filter((p) => (shots[p]?.length ?? 0) >= takes).length;
  const gv = position ? GAZE_VECTOR[position] : undefined;
  // Target dot: where the patient should look, as the screen shows them.
  const target = gv ? { x: 50 + gv[0] * (mirrored ? 1 : -1) * 34, y: 45 - gv[1] * 30 } : null;
  const R = 34, circ = 2 * Math.PI * R;

  return (
    <div className="fixed inset-0 z-50 bg-black text-white flex flex-col select-none" role="dialog" aria-label="Nine-gaze camera">
      {/* Top bar */}
      <div className="flex items-center gap-3 px-4 py-3 bg-black/80 backdrop-blur z-10">
        <button type="button" onClick={onClose} aria-label="Close camera" className="w-9 h-9 rounded-full bg-white/10 text-lg">×</button>
        <div className="flex-1 min-w-0">
          <p className="text-[14px] font-semibold leading-tight">{phase === "review" ? "Review the photos" : "Gaze photos"}</p>
          <p className="text-[11.5px] text-white/60 tabular">{done} of {order.length} positions · {takes} photo{takes > 1 ? "s" : ""} each</p>
        </div>
        {phase === "capture" && <>
          <button type="button" onClick={toggleTorch} disabled={torch === null}
                  className={`h-9 px-3 rounded-full text-[12px] ${torch ? "bg-amber-400 text-black" : "bg-white/10"} disabled:opacity-40`}>
            {torch === null ? "No torch" : torch ? "Torch on" : "Torch off"}
          </button>
          <button type="button" onClick={() => setFacing(facing === "user" ? "environment" : "user")} aria-label="Switch camera"
                  className="w-9 h-9 rounded-full bg-white/10 text-[15px]">⟲</button>
          {!!shots.primary?.length && (
            <button type="button" onClick={() => setPhase("review")} className="h-9 px-3 rounded-full bg-teal-400 text-black text-[12px] font-semibold">Review</button>
          )}
        </>}
      </div>

      {phase === "capture" && (
        <>
          <div className="relative flex-1 overflow-hidden">
            <video ref={videoRef} playsInline muted className="absolute inset-0 w-full h-full object-cover"
                   style={mirrored ? { transform: "scaleX(-1)" } : undefined} />
            <canvas ref={overlayRef} className="absolute inset-0 w-full h-full pointer-events-none"
                    style={mirrored ? { transform: "scaleX(-1)" } : undefined} />
            {flash && <div className="absolute inset-0 bg-white/80 pointer-events-none" />}

            {target && (
              <div className="absolute pointer-events-none" style={{ left: `${target.x}%`, top: `${target.y}%`, transform: "translate(-50%,-50%)" }}>
                <span className="block w-6 h-6 rounded-full bg-amber-400/90 ring-4 ring-amber-400/30 animate-pulse" />
              </div>
            )}

            {/* Montage progress — examiner's view (left column = patient's right). Tap to retake. */}
            <div className="absolute top-3 right-3 rounded-xl bg-black/55 backdrop-blur p-1.5">
              <div className="grid grid-cols-3 gap-1">
                {EXAMINER_GRID.flat().map((p) => {
                  const inOrder = order.includes(p);
                  const n = shots[p]?.length ?? 0;
                  return (
                    <button key={p} type="button" disabled={!inOrder} onClick={() => retake(p)} title={POSITION_LABEL[p]}
                            className={`w-7 h-5 rounded text-[10px] leading-5 ${!inOrder ? "bg-white/5 text-white/20"
                              : p === position ? "bg-amber-400 text-black font-bold"
                              : n >= takes ? "bg-teal-400/90 text-black" : "bg-white/15 text-white/80"}`}>
                      {POSITION_ARROW[p]}
                    </button>
                  );
                })}
              </div>
              {[POSTURE_ORDER, HEAD_TURN_ORDER, TILT_ORDER, COVER_ORDER, PROTRUSION_ORDER, LIDS_ORDER].filter((g) => g.some((p) => order.includes(p))).map((group) => (
                <div key={group[0]} className="flex gap-1 mt-1 justify-center">
                  {group.map((p) => (
                    <button key={p} type="button" onClick={() => retake(p)} title={POSITION_LABEL[p]}
                            className={`w-[46px] h-5 rounded text-[10px] ${p === position ? "bg-amber-400 text-black font-bold"
                              : (shots[p]?.length ?? 0) >= takes ? "bg-teal-400/90 text-black" : "bg-white/15"}`}>
                      {POSITION_ARROW[p]}
                    </button>
                  ))}
                </div>
              ))}
            </div>
            {live.fps !== null && <p className="absolute bottom-2 left-3 text-[10px] text-white/40 tabular">{live.fps.toFixed(0)} fps</p>}
            {error && <p role="alert" className="absolute inset-x-4 top-4 rounded-lg bg-red-600/90 px-3 py-2 text-[13px]">{error}</p>}
          </div>

          {/* Instruction, checks, shutter */}
          <div className="bg-neutral-950 px-4 pt-3 pb-5 space-y-2.5">
            {prompt && (
              <div>
                <p className="text-[18px] font-semibold leading-tight">
                  <span className="mr-2 text-amber-300">{POSITION_ARROW[position]}</span>{prompt.title}
                </p>
                <p className="text-[12.5px] text-white/60 mt-0.5">{prompt.sub}</p>
                {english && <p className="text-[11px] text-white/40 mt-0.5">{english.title} — {english.sub}</p>}
                {noVoice && <p className="text-[11px] text-amber-300/80 mt-0.5">No {LANG_LABEL[lang]} voice on this device — text only.</p>}
              </div>
            )}
            <div className="flex flex-wrap gap-1.5">
              {live.checks.map((c) => (
                <span key={c.id} className={`rounded-full px-2.5 py-1 text-[11.5px] font-medium ${c.ok ? "bg-teal-400/15 text-teal-300" : "bg-white/10 text-white/60"}`}>
                  {c.ok ? "✓" : "·"} {c.label}
                </span>
              ))}
            </div>
            <p className={`text-[12.5px] min-h-[18px] ${firstBad ? "text-amber-300" : "text-teal-300"}`}>
              {firstBadHint(firstBad) ?? (live.checks.length ? (auto ? status.hold : status.ready) : "")}
              {firstBad && lang !== "en" && <span className="block text-[11px] text-white/40">{firstBad.hint}</span>}
            </p>
            <div className="flex items-center justify-between pt-1">
              <div className="w-16 h-12 rounded-md overflow-hidden bg-white/5 border border-white/10">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                {last && <img src={last} alt="Last photo" className="w-full h-full object-cover" />}
              </div>
              <button type="button" aria-label="Take photo" disabled={!position}
                      onClick={() => {
                        const pts = lastPoints.current;
                        const pose = pts ? (() => { try { return headPose(pts); } catch { return null; } })() : null;
                        void take(pts, pose, pts ? { R: eyeGeometry(pts, "R"), L: eyeGeometry(pts, "L") } : null);
                      }}
                      className="relative w-20 h-20 rounded-full flex items-center justify-center">
                <svg viewBox="0 0 80 80" className="absolute inset-0 -rotate-90">
                  <circle cx="40" cy="40" r={R} fill="none" stroke="rgba(255,255,255,0.25)" strokeWidth="5" />
                  <circle cx="40" cy="40" r={R} fill="none" stroke="#2dd4bf" strokeWidth="5" strokeLinecap="round"
                          strokeDasharray={circ} strokeDashoffset={circ * (1 - live.hold)} />
                </svg>
                <span className="w-14 h-14 rounded-full bg-white" />
              </button>
              <button type="button" onClick={skip} className="w-16 text-[12px] text-white/70">Skip ›</button>
            </div>
          </div>
        </>
      )}

      {phase === "review" && (
        <div className="flex-1 overflow-y-auto bg-neutral-950 px-4 py-4">
          <p className="text-[12px] text-white/60 mb-2">Examiner&apos;s view — the left column is the patient&apos;s right. Tap a photo to retake it.</p>
          <div className="grid grid-cols-3 gap-1.5 max-w-xl mx-auto">
            {EXAMINER_GRID.flat().map((p) => <ReviewCell key={p} pos={p} shots={shots[p]} inOrder={order.includes(p)} onRetake={() => retake(p)} />)}
          </div>
          {[POSTURE_ORDER, HEAD_TURN_ORDER, TILT_ORDER, COVER_ORDER, PROTRUSION_ORDER, LIDS_ORDER].filter((g) => g.some((p) => order.includes(p))).map((group) => (
            <div key={group[0]} className="grid grid-cols-2 gap-1.5 max-w-xl mx-auto mt-1.5">
              {group.map((p) => <ReviewCell key={p} pos={p} shots={shots[p]} inOrder onRetake={() => retake(p)} />)}
            </div>
          ))}
          <div className="max-w-xl mx-auto flex gap-2 mt-4">
            <button type="button" className="flex-1 h-11 rounded-xl bg-white/10 text-[14px]" onClick={() => setPhase("capture")}>Back to camera</button>
            <button type="button" disabled={!shots.primary?.length} onClick={() => onDone(shots)}
                    className="flex-1 h-11 rounded-xl bg-teal-400 text-black font-semibold text-[14px] disabled:opacity-40">Use these photos</button>
          </div>
        </div>
      )}
    </div>
  );
}

function ReviewCell({ pos, shots, inOrder, onRetake }: { pos: NineGazePosition; shots?: CameraShot[]; inOrder: boolean; onRetake: () => void }) {
  if (!inOrder) return <div className="rounded-lg bg-white/[0.03] aspect-[3.2/1.6]" />;
  const first = shots?.[0];
  return (
    <button type="button" onClick={onRetake} className="rounded-lg overflow-hidden bg-white/5 border border-white/10 text-left">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      {first ? <img src={first.strip} alt={POSITION_LABEL[pos]} className="w-full aspect-[3.2/1] object-cover" />
             : <div className="w-full aspect-[3.2/1] flex items-center justify-center text-[11px] text-white/40">not taken</div>}
      <p className="px-1.5 py-1 text-[10.5px] text-white/70 leading-tight">
        {POSITION_ARROW[pos]} {POSITION_LABEL[pos]}{shots && shots.length > 1 ? ` · ${shots.length}` : ""}
      </p>
    </button>
  );
}
