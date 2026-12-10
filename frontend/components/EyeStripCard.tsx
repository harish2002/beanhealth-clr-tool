"use client";

/**
 * Two readings of the same photos, side by side.
 *   Method A — face model + traced iris edge (feeds findings and referral).
 *   Method B — the eyes alone (exam.photos.eyestrip): works on eye-only clinic
 *              strips where A refuses; shown, never referred on.
 */

import type { EyeStripGaze, NineGazeResult, NineMeasured } from "@/lib/types";
import { EXAMINER_GRID, POSITION_ARROW } from "@/lib/nineGaze";

const SHORT: Record<string, string> = {
  primary: "Straight", right: "Right", left: "Left", up: "Up", down: "Down",
  up_right: "Up-right", up_left: "Up-left", down_right: "Down-right", down_left: "Down-left",
};

function dev(m: NineMeasured | null | undefined, k = 2): string {
  if (!m) return "not read";
  const size = `${Math.abs(m.value).toFixed(0)} ± ${m.error.toFixed(0)} PD`;
  if (Math.abs(m.value) <= k * m.error) return `within error (${m.value >= 0 ? "+" : "−"}${size})`;
  return `${m.value > 0 ? "Eso" : "Exo"} ${size}`;
}

function cellText(g: EyeStripGaze | undefined): string {
  if (!g) return "no photo";
  if (g.deviation_pd) return dev(g.deviation_pd);
  const full = (["R", "L"] as const).filter((e) => g.eyes[e]?.reaches_corner);
  if (full.length === 2) return "Both eyes reach the corner";
  if (full.length === 1) return `${full[0] === "R" ? "Right" : "Left"} eye reaches the corner`;
  return "—";
}

export default function EyeStripCard({ result }: { result: NineGazeResult }) {
  const b = result.eye_strip;
  if (!b) return null;
  const a = result.classification;
  const aPrimary = result.cells.find((c) => c.position === "primary");
  const aRead = result.cells.filter((c) => c.status === "OK").length;
  const gz = Object.fromEntries(b.gazes.map((g) => [g.position, g]));
  const bPrimary = gz["primary"] as EyeStripGaze | undefined;
  const bRead = b.gazes.filter((g) => g.read).length;
  const side = b.gazes.filter((g) => !["primary", "up", "down"].includes(g.position));
  const reach = side.reduce((n, g) => n + (["R", "L"] as const).filter((e) => g.eyes[e]?.reaches_corner).length, 0);
  const aFailed = aRead === 0;

  return (
    <section className="mt-4 rounded-xl border border-ink-200 bg-white px-4 py-3 text-[12.5px] break-inside-avoid">
      <h2 className="text-[11px] uppercase tracking-[0.14em] text-ink-500 font-semibold">Two readings of the same photos</h2>
      {aFailed && (
        <p className="mt-1 text-[12px] text-amber-800 bg-amber-50 border border-amber-200 rounded-md px-2 py-1">
          Method A could not read these photos. Method B result shown.
        </p>
      )}
      <table className="mt-2 w-full tabular">
        <thead>
          <tr className="text-left text-[11px] text-ink-400">
            <th className="font-medium py-1 pr-2"></th>
            <th className="font-medium py-1 pr-2">A · face model</th>
            <th className="font-medium py-1">B · eyes only</th>
          </tr>
        </thead>
        <tbody className="align-top">
          <tr className="border-t border-ink-100">
            <td className="py-1 pr-2 text-ink-500">Straight ahead</td>
            <td className="py-1 pr-2 font-semibold">{aPrimary?.status === "OK" ? dev(aPrimary.horizontal_pd) : "not read"}</td>
            <td className="py-1 font-semibold">
              {dev(bPrimary?.deviation_pd)}
              {bPrimary?.method && <span className="font-normal text-ink-400"> · {bPrimary.method === "reflex" ? "light reflex" : "iris position"}</span>}
            </td>
          </tr>
          <tr className="border-t border-ink-100">
            <td className="py-1 pr-2 text-ink-500">Gazes read</td>
            <td className="py-1 pr-2">{aRead} of {result.cells.length}</td>
            <td className="py-1">{bRead} of {b.gazes.length}</td>
          </tr>
          <tr className="border-t border-ink-100">
            <td className="py-1 pr-2 text-ink-500">Movements</td>
            <td className="py-1 pr-2">{a.muscles_read} of {a.muscles_total} muscles</td>
            <td className="py-1">{side.length ? `${reach} of ${2 * side.length} reach the corner` : "—"}</td>
          </tr>
          <tr className="border-t border-ink-100">
            <td className="py-1 pr-2 text-ink-500">Used for referral</td>
            <td className="py-1 pr-2">Yes</td>
            <td className="py-1">No (not validated)</td>
          </tr>
        </tbody>
      </table>

      <div className="mt-3 grid grid-cols-3 gap-1 text-[11px] tabular">
        {EXAMINER_GRID.flat().map((pos) => (
          <div key={pos} className={`rounded-md border px-1.5 py-1 ${gz[pos]?.read ? "border-ink-300" : "border-ink-100 text-ink-400"}`}>
            <span className="text-ink-400">{POSITION_ARROW[pos]} {SHORT[pos]}</span><br />
            <span className={gz[pos]?.read ? "font-semibold" : ""}>{cellText(gz[pos] as EyeStripGaze | undefined)}</span>
          </div>
        ))}
      </div>

      {b.image && (
        <details className="mt-2">
          <summary className="cursor-pointer text-[12px] font-medium">Method B marks</summary>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={b.image} alt="Method B: iris circles, eye corners and reflexes on each gaze photo" className="mt-1 w-full rounded-md" />
          <p className="text-[10.5px] text-ink-500 mt-1">Blue = right eye, orange = left eye. Green dot = eye corner (hollow = covered by the iris). Magenta = light reflex.</p>
        </details>
      )}
      <p className="mt-2 text-[10.5px] text-ink-400">{b.limitations.join(" ")}</p>
    </section>
  );
}
