"use client";

/**
 * Nine-photo upload: a 3 × 3 grid laid out as the examiner sees the patient
 * (left column = the patient's RIGHT gaze), two optional head-tilt slots, or
 * one clinic composite instead. Each slot takes up to MAX_TAKES photos of the
 * same gaze (the server averages them); each confirmed montage adds one photo
 * to every slot. Nothing is sent until "Analyse" is pressed.
 */

import { useEffect, useRef, useState } from "react";
import GazeCrop from "./GazeCrop";
import type { ExamGaze, NineGazePosition } from "@/lib/types";
import { COVERS, EXAMINER_GRID, HEAD_TURNS, LIDS, POSITION_ARROW, POSITION_LABEL, POSTURE, TILTS } from "@/lib/nineGaze";

export const MAX_TAKES = 3;

export interface NineGazeUploadValue {
  photos:    Partial<Record<NineGazePosition, File[]>>;
  composite: File | null;
  mode:      "separate" | "composite";
}

function useObjectUrl(file: File | null | undefined): string | null {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    if (!file) { setUrl(null); return; }
    const u = URL.createObjectURL(file);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);
  return url;
}

function Thumb({ file, onRemove }: { file: File; onRemove: () => void }) {
  const url = useObjectUrl(file);
  return (
    <span className="relative inline-block h-7 w-9 rounded overflow-hidden border border-white/40 bg-ink-900">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      {url && <img src={url} alt="" className="h-full w-full object-cover" />}
      <button type="button" onClick={onRemove} aria-label="Remove this photo"
              className="absolute inset-0 text-[11px] text-white bg-black/50 opacity-0 hover:opacity-100 focus:opacity-100">×</button>
    </span>
  );
}

function Slot({ position, files, onFiles, small = false }: {
  position: NineGazePosition; files: File[]; onFiles: (f: File[]) => void; small?: boolean;
}) {
  const input = useRef<HTMLInputElement>(null);
  const file = files[0];
  const url = useObjectUrl(file);
  const add = (picked: File[]) => { if (picked.length) onFiles([...files, ...picked].slice(0, MAX_TAKES)); };
  const full = files.length >= MAX_TAKES;
  const [drag, setDrag] = useState(false);
  const primary = position === "primary";
  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); add(Array.from(e.dataTransfer.files ?? [])); }}
      className={`relative rounded-xl border ${drag ? "border-clinical-500 bg-clinical-50" : primary ? "border-ink-300" : "border-ink-200"}
        ${url ? "bg-ink-900" : "bg-ink-50/60"} overflow-hidden ${small ? "aspect-[4/3]" : "aspect-[4/3]"} group`}
    >
      <button type="button" onClick={() => !full && input.current?.click()}
              className="absolute inset-0 w-full h-full flex flex-col items-center justify-center text-center p-2"
              aria-label={`Choose photo: ${POSITION_LABEL[position]}`}>
        {url ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={url} alt="" className="absolute inset-0 w-full h-full object-contain opacity-90" />
        ) : (
          <>
            <span className="text-[22px] leading-none text-ink-400" aria-hidden>{POSITION_ARROW[position]}</span>
            <span className="mt-1.5 text-[11.5px] font-medium text-ink-700 leading-tight">{POSITION_LABEL[position]}</span>
            <span className="mt-0.5 text-[10.5px] text-ink-400">{primary ? "required" : "tap or drop"} · up to {MAX_TAKES}</span>
          </>
        )}
      </button>
      {url && (
        <div className="absolute inset-x-0 bottom-0 bg-ink-900/70 px-2 py-1 space-y-1">
          <div className="flex items-center justify-between gap-1">
            <span className="text-[10.5px] text-white font-medium truncate">{POSITION_ARROW[position]} {POSITION_LABEL[position]}</span>
            <span className="text-[10.5px] text-white/80 tabular">{files.length}/{MAX_TAKES}</span>
          </div>
          <div className="flex items-center gap-1">
            {files.map((f, i) => <Thumb key={`${f.name}-${i}`} file={f} onRemove={() => onFiles(files.filter((_, j) => j !== i))} />)}
            {!full && (
              <button type="button" onClick={() => input.current?.click()}
                      className="h-7 w-9 rounded border border-dashed border-white/60 text-white text-[14px] leading-none"
                      aria-label={`Add another photo: ${POSITION_LABEL[position]}`}>+</button>
            )}
          </div>
        </div>
      )}
      <input ref={input} type="file" accept="image/jpeg,image/png" multiple className="hidden"
             onChange={(e) => { add(Array.from(e.target.files ?? [])); e.target.value = ""; }} />
    </div>
  );
}

export default function NineGazeUpload({ value, onChange }: {
  value: NineGazeUploadValue; onChange: (v: NineGazeUploadValue) => void;
}) {
  const set = (pos: NineGazePosition, files: File[]) => {
    const photos = { ...value.photos };
    if (files.length) photos[pos] = files; else delete photos[pos];
    onChange({ ...value, photos });
  };
  const compositeUrl = useObjectUrl(value.composite);
  const compositeInput = useRef<HTMLInputElement>(null);
  const count = EXAMINER_GRID.flat().filter((p) => value.photos[p]?.length).length;
  const takes = Math.min(...EXAMINER_GRID.flat().map((p) => value.photos[p]?.length ?? 0));

  return (
    <div className="space-y-5">
      <div className="inline-flex rounded-lg border border-ink-200 p-0.5 bg-ink-50" role="tablist">
        {(["separate", "composite"] as const).map((m) => (
          <button key={m} type="button" role="tab" aria-selected={value.mode === m}
                  onClick={() => onChange({ ...value, mode: m })}
                  className={`px-3.5 py-1.5 rounded-md text-[12.5px] font-medium ${value.mode === m ? "bg-white shadow-sm text-ink-900" : "text-ink-500"}`}>
            {m === "separate" ? "Nine separate photos" : "One 3 × 3 composite"}
          </button>
        ))}
      </div>

      {value.mode === "separate" ? (
        <div>
          <div className="flex items-baseline justify-between mb-2">
            <p className="text-[12px] text-ink-500">
              Laid out as you look at the patient: the <b>left column is the patient&apos;s right</b>.
            </p>
            <p className="text-[12px] text-ink-400 tabular">{count}/9{takes > 1 ? ` · ${takes} photos each` : ""}</p>
          </div>
          <div className="grid grid-cols-3 gap-2 sm:gap-3 max-w-[640px]">
            {EXAMINER_GRID.flat().map((pos: ExamGaze) => (
              <Slot key={pos} position={pos} files={value.photos[pos] ?? []} onFiles={(f) => set(pos, f)} />
            ))}
          </div>
        </div>
      ) : (
        <div className="max-w-[640px]">
          <p className="text-[12px] text-ink-500 mb-2">
            Align the grid with the nine photos, exclude any footer, and check each gaze label.
            Confirm up to {MAX_TAKES} montages of the same patient: each adds one photo to every gaze, and they are averaged.
          </p>
          {compositeUrl && <GazeCrop key={compositeUrl} url={compositeUrl} onConfirm={tiles => {
            // Each confirmed montage adds one photo to every gaze (up to MAX_TAKES).
            const photos = { ...value.photos };
            for (const [pos, tile] of Object.entries(tiles) as [NineGazePosition, File][]) {
              photos[pos] = [...(photos[pos] ?? []), tile].slice(0, MAX_TAKES);
            }
            onChange({ ...value, mode: "separate", composite: null, photos });
          }} />}
          <button type="button" className="btn-secondary mt-2" onClick={() => compositeInput.current?.click()}>
            {compositeUrl ? "Choose another montage" : "Choose composite image"}
          </button>
          <input ref={compositeInput} type="file" accept="image/jpeg,image/png" className="hidden"
                 onChange={(e) => { onChange({ ...value, composite: e.target.files?.[0] ?? null }); e.target.value = ""; }} />
        </div>
      )}

      <div>
        <p className="text-[12px] text-ink-500 mb-2">
          Optional — head tilts, eyes straight ahead (Bielschowsky; needed for the 3-step test):
        </p>
        <div className="grid grid-cols-3 gap-2 sm:gap-3 max-w-[640px]">
          {TILTS.map((pos) => (
            <Slot key={pos} position={pos} files={value.photos[pos] ?? []} onFiles={(f) => set(pos, f)} small />
          ))}
        </div>
      </div>

      <div>
        <p className="text-[12px] text-ink-500 mb-2">
          Optional — cover each eye in turn, the other looking at the light (measures each eye&apos;s own kappa
          instead of assuming both are equal; 2–3 photos each):
        </p>
        <div className="grid grid-cols-3 gap-2 sm:gap-3 max-w-[640px]">
          {COVERS.map((pos) => (
            <Slot key={pos} position={pos} files={value.photos[pos] ?? []} onFiles={(f) => set(pos, f)} small />
          ))}
        </div>
      </div>

      <div>
        <p className="text-[12px] text-ink-500 mb-2">
          Optional — the patient&apos;s own head posture, looking at the light, taken before you straighten the head
          (face turn, head tilt and chin angle, against the straight-ahead photo):
        </p>
        <div className="grid grid-cols-3 gap-2 sm:gap-3 max-w-[640px]">
          {POSTURE.map((pos) => (
            <Slot key={pos} position={pos} files={value.photos[pos] ?? []} onFiles={(f) => set(pos, f)} small />
          ))}
        </div>
      </div>

      <div>
        <p className="text-[12px] text-ink-500 mb-2">
          Optional — five-direction head position: the eyes stay on the light while the head turns. Each turn stands
          in for the gaze the eyes then hold (face to their right → their left gaze), when that gaze has no photo:
        </p>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 sm:gap-3 max-w-[860px]">
          {HEAD_TURNS.map((pos) => (
            <Slot key={pos} position={pos} files={value.photos[pos] ?? []} onFiles={(f) => set(pos, f)} small />
          ))}
        </div>
      </div>

      <div>
        <p className="text-[12px] text-ink-500 mb-2">
          Optional — both eyes gently closed, head facing the camera (any gap left between the lids, in mm); and the
          head tilted back, chin up, eyes on the light (relative protrusion of the eyes, right minus left):
        </p>
        <div className="grid grid-cols-3 gap-2 sm:gap-3 max-w-[640px]">
          {LIDS.map((pos) => (
            <Slot key={pos} position={pos} files={value.photos[pos] ?? []} onFiles={(f) => set(pos, f)} small />
          ))}
        </div>
      </div>
    </div>
  );
}
