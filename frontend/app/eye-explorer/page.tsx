"use client";
import dynamic from "next/dynamic";
import Image from "next/image";
import Link from "next/link";
import { useState } from "react";
import { TopBar } from "@/components/ui/Chrome";
import { muscles, nerves, type Nerve } from "@/components/eye/anatomy";
import Playback from "@/components/eye/Playback";
import "./style.css";

const Orbit = dynamic(() => import("@/components/eye/Orbit"), {
  ssr: false,
  loading: () => <div className="orbit-canvas">Loading 3D model…</div>,
});
const plates = [
  "lateral",
  "medial",
  "superior",
  "inferior",
  "superior-oblique",
  "inferior-oblique",
];
export default function Explorer() {
  const [index, select] = useState(0),
    [rotate, setRotate] = useState(false);
  const [playback, setPlayback] = useState<Nerve | null>(null);
  const m = muscles[index];
  return (
    <>
      <TopBar
        right={
          <Link href="/screening" className="btn-primary btn-sm">
            Start screening →
          </Link>
        }
      />
      <main className="eye-page">
        <nav className="eye-tabs" aria-label="Eye explorer">
          <Link href="/">← Overview</Link>
          <button aria-pressed={!playback} onClick={() => setPlayback(null)}>
            Extraocular muscle atlas
          </button>
          <button
            aria-pressed={!!playback}
            onClick={() => setPlayback(m.nerve)}
          >
            Movement playback
          </button>
        </nav>
        {playback ? (
          <Playback initial={playback} />
        ) : (
          <div className="eye-card">
            <aside className="eye-sidebar">
              <h1>Explore eye movement</h1>
              <div
                className="eye-options"
                role="group"
                aria-label="Select a muscle"
              >
                {muscles.map((item, i) => (
                  <button
                    className="eye-option"
                    key={item.name}
                    aria-pressed={index === i}
                    onClick={() => select(i)}
                  >
                    {item.name}
                    <small>CN {item.nerve}</small>
                  </button>
                ))}
              </div>
            </aside>
            <section className="eye-work" aria-label="Right orbit">
              <div className="atlas-toolbar">
                <span>
                  Right eye · {m.view} {rotate ? "preset" : "view"}
                </span>
                <div className="view-switch">
                  <button
                    aria-pressed={!rotate}
                    onClick={() => setRotate(false)}
                  >
                    Atlas plate
                  </button>
                  <button aria-pressed={rotate} onClick={() => setRotate(true)}>
                    Rotate in 3D
                  </button>
                </div>
              </div>
              <div className="eye-stage">
                {rotate ? (
                  <Orbit index={index} onPick={select} />
                ) : (
                  <Image
                    className="atlas-plate"
                    key={index}
                    fill
                    priority
                    unoptimized
                    src={"/eye-atlas/" + plates[index] + ".jpg"}
                    alt={m.name + " in cobalt with its motor branch in gold"}
                  />
                )}
              </div>
              <div className="eye-detail" aria-live="polite">
                <div>
                  <h2>{m.name}</h2>
                  <p className="eye-nerve">
                    {nerves[m.nerve]} nerve · CN {m.nerve}
                    {m.division && " · " + m.division}
                  </p>
                  <p>{m.actions}</p>
                </div>
                <button
                  className="btn-primary"
                  onClick={() => setPlayback(m.nerve)}
                >
                  ▸ View palsy playback
                </button>
              </div>
              <div className="eye-legend">
                <span>Selected muscle</span>
                <span>Motor branch{rotate ? " · depth overlay" : ""}</span>
              </div>
            </section>
          </div>
        )}
      </main>
    </>
  );
}
