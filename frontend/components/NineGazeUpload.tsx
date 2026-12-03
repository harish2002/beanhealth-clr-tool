"use client";

/**
 * Nine-photo upload: a 3 × 3 grid laid out as the examiner sees the patient
 * (left column = the patient's RIGHT gaze), two optional head-tilt slots, or
 * one clinic composite instead. Nothing is sent until "Analyse" is pressed.
 */

import { useEffect, useRef, useState } from "react";
import type { ExamGaze, NineGazePosition } from "@/lib/types";
import { EXAMINER_GRID, POSITION_ARROW, POSITION_LABEL, TILTS } from "@/lib/nineGaze";

export interface NineGazeUploadValue {
  photos:    Partial<Record<NineGazePosition, File>>;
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

function Slot({ position, file, onFile, small = false }: {
  position: NineGazePosition; file?: File; onFile: (f: File | null) => void; small?: boolean;
}) {
  const input = useRef<HTMLInputElement>(null);
  const url = useObjectUrl(file);
  const [drag, setDrag] = useState(false);
  const primary = position === "primary";
  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files?.[0]; if (f) onFile(f); }}
      className={`relative rounded-xl border ${drag ? "border-clinical-500 bg-clinical-50" : primary ? "border-ink-300" : "border-ink-200"}
        ${url ? "bg-ink-900" : "bg-ink-50/60"} overflow-hidden ${small ? "aspect-[4/3]" : "aspect-[4/3]"} group`}
    >
      <button type="button" onClick={() => input.current?.click()}
              className="absolute inset-0 w-full h-full flex flex-col items-center justify-center text-center p-2"
              aria-label={`Choose photo: ${POSITION_LABEL[position]}`}>
        {url ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={url} alt="" className="absolute inset-0 w-full h-full object-cover opacity-90" />
        ) : (
          <>
            <span className="text-[22px] leading-none text-ink-400" aria-hidden>{POSITION_ARROW[position]}</span>
            <span className="mt-1.5 text-[11.5px] font-medium text-ink-700 leading-tight">{POSITION_LABEL[position]}</span>
            <span className="mt-0.5 text-[10.5px] text-ink-400">{primary ? "required" : "tap or drop"}</span>
          </>
        )}
      </button>
      {url && (
        <div className="absolute inset-x-0 bottom-0 flex items-center justify-between gap-1 bg-ink-900/70 px-2 py-1">
          <span className="text-[10.5px] text-white font-medium truncate">{POSITION_ARROW[position]} {POSITION_LABEL[position]}</span>
          <button type="button" onClick={() => onFile(null)} className="text-[10.5px] text-white/80 hover:text-white underline">
            remove
          </button>
        </div>
      )}
      <input ref={input} type="file" accept="image/jpeg,image/png" className="hidden"
             onChange={(e) => { onFile(e.target.files?.[0] ?? null); e.target.value = ""; }} />
    </div>
  );
}

export default function NineGazeUpload({ value, onChange }: {
  value: NineGazeUploadValue; onChange: (v: NineGazeUploadValue) => void;
}) {
  const set = (pos: NineGazePosition, f: File | null) => {
    const photos = { ...value.photos };
    if (f) photos[pos] = f; else delete photos[pos];
    onChange({ ...value, photos });
  };
  const compositeUrl = useObjectUrl(value.composite);
  const compositeInput = useRef<HTMLInputElement>(null);
  const count = EXAMINER_GRID.flat().filter((p) => value.photos[p]).length;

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
            <p className="text-[12px] text-ink-400 tabular">{count}/9</p>
          </div>
          <div className="grid grid-cols-3 gap-2 sm:gap-3 max-w-[640px]">
            {EXAMINER_GRID.flat().map((pos: ExamGaze) => (
              <Slot key={pos} position={pos} file={value.photos[pos]} onFile={(f) => set(pos, f)} />
            ))}
          </div>
        </div>
      ) : (
        <div className="max-w-[640px]">
          <p className="text-[12px] text-ink-500 mb-2">
            One montage of the nine gazes. It is split into nine tiles; the layout (examiner&apos;s or patient&apos;s view)
            is checked against where the eyes actually moved.
          </p>
          <button type="button" onClick={() => compositeInput.current?.click()}
                  className="relative w-full aspect-[4/3] rounded-xl border border-dashed border-ink-300 bg-ink-50/60 overflow-hidden flex items-center justify-center">
            {compositeUrl
              // eslint-disable-next-line @next/next/no-img-element
              ? <img src={compositeUrl} alt="Composite" className="absolute inset-0 w-full h-full object-contain bg-ink-900" />
              : <span className="text-[12.5px] text-ink-500">Choose the composite image</span>}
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
            <Slot key={pos} position={pos} file={value.photos[pos]} onFile={(f) => set(pos, f)} small />
          ))}
        </div>
      </div>
    </div>
  );
}
