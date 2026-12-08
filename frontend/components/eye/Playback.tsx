"use client";
import { useEffect, useState } from "react";
import { nerves, nerveIds, type Nerve } from "./anatomy";

import PlaybackEyes from "./PlaybackEyes";

const patterns = {
  III: {
    target: "Attempted inward gaze",
    note: "With complete right CN III palsy, the right eye rests down and out and has limited inward movement. The upper lid may droop.",
    start: [-19, 9],
    end: [-17, 9],
    fellow: [23, 0],
  },
  IV: {
    target: "Attempted down-and-in gaze",
    note: "The right eye adducts but has difficulty depressing in adduction. It remains higher than the fellow eye in this example.",
    start: [0, -3],
    end: [18, 0],
    fellow: [18, 12],
  },
  VI: {
    target: "Attempted right gaze",
    note: "The right eye starts turned inward and has limited outward movement. The fellow eye follows the target to the patient’s right.",
    start: [13, 0],
    end: [8, 0],
    fellow: [-24, 0],
  },
};
export default function Playback({ initial }: { initial: Nerve }) {
  const [id, setId] = useState<Nerve>(initial),
    [t, setT] = useState(0),
    [running, play] = useState(false);
  useEffect(() => {
    if (!running) return;
    let last = performance.now();
    const timer = window.setInterval(() => {
      const now = performance.now(),
        dt = (now - last) / 2400;
      last = now;
      setT((p) => Math.min(1, p + dt));
    }, 30);
    return () => clearInterval(timer);
  }, [running]);
  useEffect(() => {
    if (t >= 1) play(false);
  }, [t]);
  const p = patterns[id],
    s = t * t * (3 - 2 * t);
  return (
    <div className="eye-card playback">
      <div className="eye-sidebar">
        <h1>Movement playback</h1>
        <p>Choose a right-sided palsy.</p>
        <div className="eye-options">
          {nerveIds.map((n) => (
            <button
              className="eye-option"
              aria-pressed={id === n}
              key={n}
              onClick={() => {
                setId(n);
                play(false);
                setT(0);
              }}
            >
              {nerves[n]} <small>CN {n}</small>
            </button>
          ))}
        </div>
      </div>
      <div className="eye-work">
        <PlaybackEyes
          nerve={id}
          right={p.start.map((a, i) => a + (p.end[i] - a) * s)}
          left={p.fellow.map((a) => a * s)}
        />
        <div className="eye-detail">
          <p className="eyebrow-muted">Illustrative palsy pattern</p>
          <h2>{p.target}</h2>
          <p>{p.note}</p>
          <div className="eye-controls">
            <button
              className="btn-primary"
              onClick={() => {
                if (t === 1) setT(0);
                play(!running);
              }}
            >
              {running ? "Pause" : t === 1 ? "Replay" : "Play movement"}
            </button>
            <input
              aria-label="Palsy playback position"
              type="range"
              min="0"
              max="1"
              step=".01"
              value={t}
              onChange={(e) => {
                play(false);
                setT(Number(e.target.value));
              }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
