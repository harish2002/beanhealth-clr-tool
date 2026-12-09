"use client";

/**
 * Before / after: save this exam's measured values to a file (no images, no
 * name), and load an earlier file to see every change ± its error. Nothing is
 * stored on the server; the comparison is computed and returned.
 */

import { useState } from "react";
import { compareNineGaze, readExamFile } from "@/lib/api";
import type { NineExamComparison, NineExamSnapshot } from "@/lib/types";

const day = (iso: string) => iso.slice(0, 10);

export function saveExamFile(snapshot: NineExamSnapshot) {
  const blob = new Blob([JSON.stringify(snapshot, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `beanhealth-exam-${day(snapshot.taken_at)}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
}

export default function NineGazeCompare({ snapshot }: { snapshot: NineExamSnapshot }) {
  const [cmp, setCmp] = useState<NineExamComparison | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function load(file: File | undefined) {
    if (!file) return;
    setErr(null); setBusy(true);
    try {
      const before = await readExamFile(file);
      setCmp(await compareNineGaze(before, snapshot));
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Could not compare the exams.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="mt-6 rounded-2xl border border-ink-100 bg-white p-4 sm:p-5 no-print">
      <div className="flex flex-wrap items-center gap-2 justify-between">
        <div>
          <p className="text-[11px] uppercase tracking-[0.12em] text-ink-400 font-semibold">Before / after</p>
          <p className="text-[12.5px] text-ink-600">Save this exam&apos;s values (no photos, no name), or compare with an earlier saved exam.</p>
        </div>
        <div className="flex gap-2">
          <button type="button" className="btn-secondary" onClick={() => saveExamFile(snapshot)}>Save exam file</button>
          <label className={`btn-primary cursor-pointer ${busy ? "opacity-50 pointer-events-none" : ""}`}>
            {busy ? "Comparing…" : "Compare with earlier exam"}
            <input type="file" accept="application/json,.json" className="hidden"
                   onChange={(e) => { void load(e.target.files?.[0]); e.target.value = ""; }} />
          </label>
        </div>
      </div>
      {err && <p className="mt-3 text-[12.5px] text-red-700">{err}</p>}
      {cmp && <ComparisonTable cmp={cmp} />}
    </section>
  );
}

/** Every value both exams measured: before, after, change ± error. */
export function ComparisonTable({ cmp }: { cmp: NineExamComparison }) {
  const rows = cmp.changes.filter((c) => c.change);
  return (
        <div className="mt-4">
          <p className="text-[13px] text-ink-900 font-semibold">{day(cmp.before_taken_at)} → {day(cmp.after_taken_at)}</p>
          <p className="text-[12.5px] text-ink-600 mb-2">{cmp.summary}</p>
          <div className="overflow-x-auto">
            <table className="text-[12.5px] tabular w-full">
              <thead>
                <tr className="text-left text-[11px] text-ink-400 border-b border-ink-100">
                  <th className="py-1 pr-4 font-medium">Measure</th><th className="pr-4 font-medium">Before</th>
                  <th className="pr-4 font-medium">After</th><th className="pr-4 font-medium">Change</th><th />
                </tr>
              </thead>
              <tbody>
                {rows.map((c) => (
                  <tr key={c.key} className="border-b border-ink-50">
                    <td className="py-1 pr-4 text-ink-700">{c.label}</td>
                    <td className="pr-4 text-ink-500">{c.before!.value.toFixed(1)} ± {c.before!.error.toFixed(1)}</td>
                    <td className="pr-4 text-ink-500">{c.after!.value.toFixed(1)} ± {c.after!.error.toFixed(1)}</td>
                    <td className={`pr-4 ${c.beyond_error ? "font-semibold text-ink-900" : "text-ink-500"}`}>
                      {c.change!.value >= 0 ? "+" : "−"}{Math.abs(c.change!.value).toFixed(1)} ± {c.change!.error.toFixed(1)} {c.unit}</td>
                    <td className="text-[11px] text-ink-400">{c.beyond_error ? `beyond ${cmp.decision_margin_k} × error` : "within error"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {cmp.notes.map((n) => <p key={n} className="mt-2 text-[11.5px] text-ink-400">{n}</p>)}
        </div>
  );
}
