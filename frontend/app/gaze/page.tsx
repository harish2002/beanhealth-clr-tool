"use client";

/**
 * /gaze — Nine-gaze photo examination.
 *
 * Upload the nine gaze photos (head still, eyes move, flash or torch at the
 * camera) or one clinic composite, optionally two head tilts. The server
 * measures every step; this page shows each one, then the classification
 * and referral, and prints the referral report.
 */

import { nerveIds } from "@/components/eye/anatomy";
import { useState } from "react";
import Link from "next/link";
import { TopBar } from "@/components/ui/Chrome";
import NineGazeUpload, { type NineGazeUploadValue } from "@/components/NineGazeUpload";
import NineGazeSteps from "@/components/NineGazeSteps";
import NineGazeReport from "@/components/NineGazeReport";
import { analyseNineGaze } from "@/lib/api";
import type { NineGazeResult } from "@/lib/types";

const ERROR_TEXT: Record<string, string> = {
  TIMEOUT: "The analysis took too long. Try fewer or smaller photos, or try again.",
  NETWORK_ERROR: "Could not reach the analysis server. Check the connection and try again.",
};

export default function GazePage({searchParams}: {searchParams: {focus?: string | string[]}}) {
  const requested = typeof searchParams.focus === "string" ? searchParams.focus.split(",") : [];
  const focus = nerveIds.filter(id => requested.includes(id));
  const [upload, setUpload] = useState<NineGazeUploadValue>({ photos: {}, composite: null, mode: "separate" });
  const [name, setName] = useState("");
  const [age, setAge] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<NineGazeResult | null>(null);
  const [view, setView] = useState<"steps" | "report">("steps");
  const [examDate] = useState(() => new Date().toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }));

  const ready = upload.mode === "separate" && !!upload.photos.primary?.length;

  async function analyse() {
    setBusy(true);
    setError(null);
    try {
      const r = await analyseNineGaze(upload.photos, null);
      setResult(r);
      setView("report");
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (e) {
      const msg = e instanceof Error ? e.message : "NETWORK_ERROR";
      setError(ERROR_TEXT[msg] ?? (msg.startsWith("SERVER_") ? "The server could not analyse these photos." : msg));
      console.error("[gaze] analysis failed:", e);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="min-h-screen bg-white flex flex-col">
      <div className="no-print"><TopBar /></div>
      <div className="border-b border-ink-100 bg-ink-50/60 no-print">
        <div className="max-w-6xl mx-auto px-5 sm:px-6 py-3.5 flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-[14px] font-semibold text-ink-900">Nine-gaze photo examination</p>
            <p className="text-[11.5px] text-ink-400">Deviation in every gaze, eye movements, lids — every step shown · photos are not stored</p>
          </div>
          {result && (
            <div className="flex flex-wrap gap-2">
              <button type="button" onClick={() => setView(view === "steps" ? "report" : "steps")} className="btn-secondary">
                {view === "steps" ? "Referral report" : "View analysis"}
              </button>
              {view === "report" && <button type="button" onClick={() => window.print()} className="btn-primary">Print / save PDF</button>}
              <button type="button" className="btn-secondary" onClick={() => setResult(null)}>Retake for this patient</button>
              <button type="button" onClick={() => { setName(""); setAge(""); setResult(null); setUpload({ photos: {}, composite: null, mode: upload.mode }); }} className="btn-secondary">Start new patient</button>
            </div>
          )}
        </div>
      </div>

      <main className="flex-1 px-4 sm:px-6 py-6 md:py-8 print:p-0">
        <div className="max-w-6xl mx-auto print:max-w-none">
          {focus.length > 0 && <section className="mb-5 rounded-xl border border-clinical-100 bg-clinical-50 p-4">
            <h2 className="font-semibold">Selected nerve review · {focus.map(id => "CN " + id).join(", ")}</h2>
            {result && <ul className="mt-2 grid gap-1 sm:grid-cols-2 text-sm">{result.muscle_actions.filter(action =>
              focus.some(id => action.nerve.split(" ").slice(0,2).join(" ") === "CN " + id)
            ).map(action => <li key={action.muscle}>{action.muscle} · {action.name} · {action.state.toLowerCase().replace(/_/g," ")}</li>)}</ul>}
          </section>}
          {!result && (
            <div className="grid lg:grid-cols-[1fr_300px] gap-8">
              <fieldset disabled={busy}>
                <NineGazeUpload value={upload} onChange={setUpload} />
              </fieldset>
              <aside className="space-y-4">
                <div className="rounded-xl border border-ink-100 p-4 space-y-3">
                  <p className="text-[12px] font-semibold text-ink-900">Patient (printed on the report only)</p>
                  <label className="block">Name or label<input disabled={busy} value={name} onChange={(e) => setName(e.target.value)} placeholder="Name or label" className="field" /></label>
                  <label className="block">Age (years)<input disabled={busy} value={age} onChange={(e) => setAge(e.target.value.replace(/[^0-9]/g, "").slice(0, 3))} placeholder="Age (years)" inputMode="numeric" className="field" /></label>
                </div>
                <div className="rounded-xl border border-ink-100 p-4 text-[12px] text-ink-600 space-y-1.5">
                  <p className="font-semibold text-ink-900">Taking the photos</p>
                  <p>Phone at about 40 cm, flash or torch on, at eye level.</p>
                  <p>Keep the head still; the patient follows a target with the eyes only — about 30° to each side, up and down.</p>
                  <p>Take up to 3 photos of each gaze: between photos, let the patient look away and back to the target. They are averaged, which makes small differences between gazes measurable.</p>
                  <p>Lift the upper lids gently for down-gaze if they cover the iris.</p>
                  <p>Remove glasses. Use the rear camera; photos must not be mirrored.</p>
                  <p>Testing on yourself? <Link href="/self" className="text-blue-600 underline">Self test</Link> takes these with the front camera and repeats them.</p>
                </div>
                {error && <p role="alert" className="text-[12.5px] text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-2">{error}</p>}
                <button type="button" disabled={!ready || busy} onClick={analyse} className="btn-primary w-full disabled:opacity-40">
                  {busy ? "Analysing…" : "Analyse"}
                </button>
                {!ready && <p className="text-[11.5px] text-ink-400">{upload.mode === "composite" ? "Confirm the grid to review the nine photos." : "Add at least the straight-ahead photo."}</p>}
                {busy && <p className="text-[11.5px] text-ink-500">Tracing each iris and reflex at full resolution — about 2–4 s per photo.</p>}
              </aside>
            </div>
          )}

          {result && view === "steps" && <NineGazeSteps result={result} />}
          {result && view === "report" && (
            <NineGazeReport result={result} patientName={name} patientAge={age} examDate={examDate} />
          )}
        </div>
      </main>
    </div>
  );
}
