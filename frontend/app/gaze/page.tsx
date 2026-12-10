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
import EyeStripCard from "@/components/EyeStripCard";
import NineGazeCompare from "@/components/NineGazeCompare";
import NineGazeCamera, { type CameraPhotos } from "@/components/NineGazeCamera";
import { captureOrder, NINE_ORDER, PROTOCOL_LABEL, type ProtocolId } from "@/lib/gazeCapture";
import { GUIDE_LANGS, LANG_LABEL, type GuideLang } from "@/lib/gazeLang";
import { POSITION_ARROW, POSITION_LABEL } from "@/lib/nineGaze";
import type { NineGazePosition } from "@/lib/types";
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

  const [camera, setCamera] = useState(false);
  const [protocol, setProtocol] = useState<ProtocolId>("nine");
  const [custom, setCustom] = useState<NineGazePosition[]>(["right", "left", "up", "down"]);
  const [tilts, setTilts] = useState(false);
  const [covers, setCovers] = useState(false);
  const [posture, setPosture] = useState(false);
  const [lids, setLids] = useState(false);
  const [lang, setLang] = useState<GuideLang>("en");
  const [protrusion, setProtrusion] = useState(false);
  const [takes, setTakes] = useState(2);
  const [auto, setAuto] = useState(true);
  const [voice, setVoice] = useState(true);
  const [shots, setShots] = useState<CameraPhotos>({});
  const order = captureOrder(protocol, tilts, custom, covers, posture, lids, protrusion);

  function acceptCameraPhotos(p: CameraPhotos) {
    setShots(p);
    const photos = { ...upload.photos };
    for (const [pos, list] of Object.entries(p) as [NineGazePosition, CameraPhotos[NineGazePosition]][]) {
      if (list?.length) photos[pos] = list.map((x) => x.file);
    }
    setUpload({ photos, composite: null, mode: "separate" });
    setCamera(false);
  }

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
            <p className="text-[11.5px] text-ink-400">Deviation in every gaze, eye movements, lids — every step shown · photos are not stored ·{" "}
              <Link href="/gaze/demo" className="underline">demo reports</Link></p>
          </div>
          {result && (
            <div className="flex flex-wrap gap-2">
              <button type="button" onClick={() => setView(view === "steps" ? "report" : "steps")} className="btn-secondary">
                {view === "steps" ? "Referral report" : "View analysis"}
              </button>
              {view === "report" && <button type="button" onClick={() => window.print()} className="btn-primary">Print / save PDF</button>}
              <button type="button" className="btn-secondary" onClick={() => setResult(null)}>Retake for this patient</button>
              <button type="button" onClick={() => { setName(""); setAge(""); setResult(null); setShots({}); setUpload({ photos: {}, composite: null, mode: upload.mode }); }} className="btn-secondary">Start new patient</button>
            </div>
          )}
        </div>
      </div>

      <main className="flex-1 px-4 sm:px-6 py-6 md:py-8 print:p-0">
        <div className="max-w-6xl mx-auto print:max-w-none">
          {focus.length > 0 && <section className="mb-5 rounded-xl border border-clinical-100 bg-clinical-50 p-4">
            <h2 className="font-semibold">Selected nerve review · {focus.map(id => "CN " + id).join(", ")}</h2>
            {result && <ul className="mt-2 grid gap-1 sm:grid-cols-2 text-sm">{result.muscle_actions.filter(action =>
              focus.some(id => new RegExp("\\bCN\\s*" + id + "\\b").test(action.nerve))
            ).map(action => <li key={action.muscle}>{action.muscle} · {action.name} · {action.state.toLowerCase().replace(/_/g," ")}</li>)}</ul>}
          </section>}
          {!result && (
            <div className="grid lg:grid-cols-[1fr_300px] gap-8">
              <div className="space-y-5">
                <section className="rounded-2xl border border-clinical-100 bg-clinical-50/40 p-4 sm:p-5" aria-label="Take the photos with the camera">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <p className="text-[14px] font-semibold text-ink-900">Take the photos with this phone</p>
                      <p className="text-[12px] text-ink-500 mt-0.5 max-w-[520px]">
                        The camera tracks the face, boxes both eyes and checks the head, the gaze and the light reflex;
                        each photo is taken by itself once all are green. Photos stay on this phone until you press Analyse.
                      </p>
                    </div>
                    <button type="button" disabled={busy} onClick={() => setCamera(true)} className="btn-primary">
                      {Object.keys(shots).length ? "Continue with the camera" : "Open camera"}
                    </button>
                  </div>
                  <div className="mt-3 flex flex-wrap gap-2" role="radiogroup" aria-label="Protocol">
                    {(["nine", "five", "headturn", "custom"] as ProtocolId[]).map((id) => (
                      <button key={id} type="button" role="radio" aria-checked={protocol === id} onClick={() => setProtocol(id)}
                              className={`rounded-full border px-3 py-1.5 text-[12.5px] ${protocol === id ? "border-clinical-600 bg-white text-clinical-700 font-semibold" : "border-ink-200 text-ink-600"}`}>
                        {PROTOCOL_LABEL[id]}
                      </button>
                    ))}
                  </div>
                  {protocol === "custom" && (
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {NINE_ORDER.filter((p) => p !== "primary").map((p) => {
                        const on = custom.includes(p);
                        return (
                          <button key={p} type="button" aria-pressed={on}
                                  onClick={() => setCustom(on ? custom.filter((x) => x !== p) : [...custom, p])}
                                  className={`rounded-md border px-2 py-1 text-[11.5px] ${on ? "border-clinical-600 bg-white text-clinical-700" : "border-ink-200 text-ink-500"}`}>
                            {POSITION_ARROW[p]} {POSITION_LABEL[p]}
                          </button>
                        );
                      })}
                      <span className="text-[11.5px] text-ink-400 self-center">Straight ahead is always taken.</span>
                    </div>
                  )}
                  <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2 text-[12.5px] text-ink-700">
                    <label className="flex items-center gap-1.5"><input type="checkbox" checked={tilts} onChange={(e) => setTilts(e.target.checked)} /> Head tilts (3-step test)</label>
                    <label className="flex items-center gap-1.5" title="Cover each eye in turn: the open eye's reflex is its own kappa, so the reading no longer assumes both eyes' kappa are equal">
                      <input type="checkbox" checked={covers} onChange={(e) => setCovers(e.target.checked)} /> Cover each eye (kappa per eye)</label>
                    <label className="flex items-center gap-1.5" title="Taken first, before the head is straightened: face turn, head tilt and chin angle against the straight-ahead photo">
                      <input type="checkbox" checked={posture} onChange={(e) => setPosture(e.target.checked)} /> Own head posture (taken first)</label>
                    <label className="flex items-center gap-1.5" title="Taken last: both eyes gently closed — any gap left between the lids, in mm">
                      <input type="checkbox" checked={lids} onChange={(e) => setLids(e.target.checked)} /> Eyelid closure (taken last)</label>
                    <label className="flex items-center gap-1.5" title="Head tilted back, eyes on the light: how much further forward one eye sits than the other (mm, relative only)">
                      <input type="checkbox" checked={protrusion} onChange={(e) => setProtrusion(e.target.checked)} /> Protrusion view (chin up)</label>
                    <label className="flex items-center gap-1.5"><input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} /> Take by itself when ready</label>
                    <label className="flex items-center gap-1.5"><input type="checkbox" checked={voice} onChange={(e) => setVoice(e.target.checked)} /> Spoken instructions</label>
                    <label className="flex items-center gap-1.5">Language
                      <select value={lang} onChange={(e) => setLang(e.target.value as GuideLang)} className="field !w-auto !py-1 !px-2">
                        {GUIDE_LANGS.map((l) => <option key={l} value={l}>{LANG_LABEL[l]}</option>)}
                      </select></label>
                    <label className="flex items-center gap-1.5">Photos per gaze
                      <select value={takes} onChange={(e) => setTakes(Number(e.target.value))} className="field !w-auto !py-1 !px-2">
                        {[1, 2, 3].map((n) => <option key={n} value={n}>{n}</option>)}
                      </select>
                    </label>
                  </div>
                  <p className="mt-2 text-[11.5px] text-ink-400">{order.length} positions: {order.map((p) => POSITION_ARROW[p]).join(" ")}</p>
                </section>
                <fieldset disabled={busy}>
                  <NineGazeUpload value={upload} onChange={setUpload} />
                </fieldset>
              </div>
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
                  <p>Cover photos: a hand or card fully over one eye, the other looking at the light. They measure each eye&apos;s own kappa.</p>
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

          {camera && (
            <NineGazeCamera order={order} takes={takes} auto={auto} voice={voice} lang={lang} initial={shots}
                            onDone={acceptCameraPhotos} onClose={() => setCamera(false)} />
          )}

          {result && view === "steps" && <EyeStripCard result={result} />}
          {result && view === "steps" && <NineGazeSteps result={result} />}
          {result && view === "report" && (
            <NineGazeReport result={result} patientName={name} patientAge={age} examDate={examDate} />
          )}
          {/* The printed report opens with its own header; method B's second reading follows it. */}
          {result && view === "report" && <div className="mt-6"><EyeStripCard result={result} /></div>}
          {result?.snapshot && <NineGazeCompare snapshot={result.snapshot} />}
        </div>
      </main>
    </div>
  );
}
