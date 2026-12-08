"use client";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useState } from "react";
import { TopBar } from "@/components/ui/Chrome";
import { muscles, nerves } from "@/components/eye/anatomy";
import Playback from "@/components/eye/Playback";
import "./style.css";
const Orbit = dynamic(() => import("@/components/eye/Orbit"), {
  ssr: false,
  loading: () => <div className="orbit-canvas">Loading orbit…</div>,
});
export default function Explorer() {
  const [playback, setPlayback] = useState(false),
    [index, select] = useState(0);
  const m = muscles[index];
  return (
    <>
      <TopBar
        right={
          <Link className="btn-primary btn-sm" href="/screening">
            Start screening →
          </Link>
        }
      />
      <main className="eye-page">
        <Link href="/" className="eye-back">
          ← Screening overview
        </Link>
        <h1>Eye explorer</h1>
        <div className="eye-tabs">
          <button aria-pressed={!playback} onClick={() => setPlayback(false)}>
            Extraocular muscle atlas
          </button>
          <button aria-pressed={playback} onClick={() => setPlayback(true)}>
            Movement playback
          </button>
        </div>
        {playback ? (
          <Playback />
        ) : (
          <div className="eye-card">
            <div className="eye-sidebar">
              <h2>Select a muscle</h2>
              {muscles.map((item, i) => (
                <button
                  className="eye-option"
                  key={item.name}
                  aria-pressed={i === index}
                  onClick={() => select(i)}
                >
                  {item.name}
                  <small>CN {item.nerve}</small>
                </button>
              ))}
            </div>
            <div className="eye-work">
              <div className="eye-stage">
                <div className="eye-stamp">Right orbit · {m.view} preset</div>
                <Orbit index={index} onPick={select} />
                <div className="eye-legend">
                  <span>Selected muscle</span>
                  <span>Motor branch · depth overlay</span>
                </div>
              </div>
              <div className="eye-detail" aria-live="polite">
                <div className="eyebrow-muted">
                  Drag to rotate · select a muscle to change view
                </div>
                <h2>{m.name}</h2>
                <p className="eye-nerve">
                  {nerves[m.nerve]} nerve · CN {m.nerve}
                  {m.division && " · " + m.division}
                </p>
                <p>{m.actions}</p>
              </div>
            </div>
          </div>
        )}
      </main>
    </>
  );
}
