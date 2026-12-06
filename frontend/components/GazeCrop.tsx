"use client";

import { useRef, useState } from "react";
import { EXAMINER_GRID, POSITION_LABEL } from "@/lib/nineGaze";
import type { ExamGaze } from "@/lib/types";

export default function GazeCrop({ url, onConfirm }: {
  url: string; onConfirm: (tiles: Partial<Record<ExamGaze, File>>) => void;
}) {
  const image = useRef<HTMLImageElement>(null);
  const [edges, setEdges] = useState({ left: 0, top: 0, right: 0, bottom: 0 });
  const [ready, setReady] = useState(false);
  const [reverse, setReverse] = useState(false);
  const [error, setError] = useState("");
  const positions = EXAMINER_GRID.flatMap(row => reverse ? [...row].reverse() : row);
  const width = 100 - edges.left - edges.right;
  const height = 100 - edges.top - edges.bottom;

  function confirm() {
    const img = image.current;
    if (!img || !ready) return;
    try {
      const tiles: Partial<Record<ExamGaze, File>> = {};
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error();
      const x = (col: number) => Math.round(img.naturalWidth * (edges.left + width * col / 3) / 100);
      const y = (row: number) => Math.round(img.naturalHeight * (edges.top + height * row / 3) / 100);
      positions.forEach((pos, i) => {
        const col = i % 3, row = Math.floor(i / 3);
        canvas.width = x(col + 1) - x(col);
        canvas.height = y(row + 1) - y(row);
        ctx.drawImage(img, x(col), y(row), canvas.width, canvas.height, 0, 0, canvas.width, canvas.height);
        const pixels = atob(canvas.toDataURL("image/png").split(",")[1]);
        tiles[pos] = new File([Uint8Array.from(pixels, c => c.charCodeAt(0))], pos + ".png", { type: "image/png" });
      });
      onConfirm(tiles);
    } catch { setError("Could not prepare the tiles. Choose a smaller montage or upload separate photos."); }
  }

  return <div className="space-y-3">
    <div className="relative">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img ref={image} src={url} alt="Original nine-gaze montage" className="block w-full" onError={() => setError("This image could not be opened. Choose a JPEG or PNG.")} onLoad={e => {
        const img = e.currentTarget;
        setEdges({ left: 0, right: 0, top: 0, bottom: Math.min(45, Math.max(0, 100 * (1 - img.naturalWidth / img.naturalHeight))) });
        setReady(true);
      }} />
      <div className="absolute grid grid-cols-3 grid-rows-3" style={{left: edges.left+"%", top: edges.top+"%", width:width+"%", height:height+"%"}}>
        {positions.map(pos => <div key={pos} className="border border-white"><span className="bg-black/75 text-white text-xs px-1">{POSITION_LABEL[pos]}</span></div>)}
      </div>
    </div>
    <div className="grid grid-cols-2 gap-2">{(Object.keys(edges) as (keyof typeof edges)[]).map(edge =>
      <label key={edge} className="text-sm capitalize">{edge} trim
        <input className="block w-full" type="range" min="0" max="45" step="0.1" value={edges[edge]} onChange={e => setEdges({...edges, [edge]: Number(e.target.value)})} />
      </label>)}</div>
    <label className="block text-sm"><input type="checkbox" checked={reverse} onChange={e=>setReverse(e.target.checked)} /> Swap left and right column labels</label>
    <button disabled={!ready} type="button" className="btn-secondary" onClick={confirm}>Use these nine tiles</button>
    {error && <p role="alert">{error}</p>}
  </div>;
}
