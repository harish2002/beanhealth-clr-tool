"use client";

/**
 * Demo reports: synthetic exams, one per feature, computed by the real
 * measurement and rules engine (backend exam/sim/photo_demo.py → public/demo).
 * Every screen is marked synthetic — these are not patients.
 */

import { useEffect, useState } from "react";
import { TopBar } from "@/components/ui/Chrome";
import NineGazeSteps from "@/components/NineGazeSteps";
import NineGazeReport from "@/components/NineGazeReport";
import { ComparisonTable } from "@/components/NineGazeCompare";
import type { NineExamComparison, NineGazeResult } from "@/lib/types";

interface DemoCase { id: string; title: string; shows: string; headline: string; referral_tier: string }

export default function GazeDemoPage({ searchParams }: { searchParams: { case?: string | string[] } }) {
  const want = typeof searchParams.case === "string" ? searchParams.case : null;
  const [cases, setCases] = useState<DemoCase[]>([]);
  const [id, setId] = useState<string | null>(want);
  const [view, setView] = useState<"report" | "steps">("report");
  const [result, setResult] = useState<NineGazeResult | null>(null);
  const [cmp, setCmp] = useState<NineExamComparison | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        const r = await fetch("/demo/index.json");
        const d = (await r.json()) as { cases: DemoCase[] };
        setCases(d.cases);
        setId((cur) => cur ?? d.cases[0]?.id ?? null);
      } catch {
        setErr("Demo cases could not be loaded.");
      }
    })();
  }, []);

  useEffect(() => {
    if (!id) return;
    setResult(null); setCmp(null);
    void (async () => {
      try {
        const r = await fetch(`/demo/${id}.json`);
        if (id === "comparison") setCmp((await r.json()) as NineExamComparison);
        else setResult((await r.json()) as NineGazeResult);
      } catch {
        setErr("This demo case could not be loaded.");
      }
    })();
  }, [id]);

  const current = cases.find((c) => c.id === id);
  return (
    <div className="min-h-screen bg-white flex flex-col">
      <div className="no-print"><TopBar /></div>
      <div className="border-b border-amber-200 bg-amber-50 no-print">
        <div className="max-w-6xl mx-auto px-5 sm:px-6 py-2.5 text-[12.5px] text-amber-900">
          <strong>Synthetic demo — not a patient.</strong> Eye positions are made up to show each feature; the
          measurements, rules engine and report are the real ones.
        </div>
      </div>
      <div className="border-b border-ink-100 bg-ink-50/60 no-print">
        <div className="max-w-6xl mx-auto px-5 sm:px-6 py-3 flex flex-wrap gap-2 items-center">
          {cases.map((c) => (
            <button key={c.id} type="button" aria-pressed={c.id === id} onClick={() => setId(c.id)}
                    className={c.id === id ? "btn-primary" : "btn-secondary"}>{c.title}</button>
          ))}
        </div>
      </div>
      <main className="flex-1 px-4 sm:px-6 py-6 print:p-0">
        <div className="max-w-6xl mx-auto print:max-w-none">
          {err && <p className="text-[13px] text-red-700">{err}</p>}
          {current && (
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4 no-print">
              <div>
                <p className="text-[15px] font-semibold text-ink-900">{current.title}</p>
                <p className="text-[12.5px] text-ink-500">{current.shows}</p>
              </div>
              {result && (
                <div className="flex gap-2">
                  <button type="button" className="btn-secondary" onClick={() => setView(view === "steps" ? "report" : "steps")}>
                    {view === "steps" ? "Referral report" : "Step-by-step"}</button>
                  {view === "report" && <button type="button" className="btn-primary" onClick={() => window.print()}>Print / save PDF</button>}
                </div>
              )}
            </div>
          )}
          {result && view === "steps" && <NineGazeSteps result={result} />}
          {result && view === "report" && (
            <NineGazeReport result={result} patientName="Synthetic demo" patientAge="—" examDate={(result.snapshot?.taken_at ?? "").slice(0, 10)} />
          )}
          {cmp && (
            <section className="rounded-2xl border border-ink-100 bg-white p-4 sm:p-5">
              <p className="text-[11px] uppercase tracking-[0.12em] text-ink-400 font-semibold">Before / after</p>
              <ComparisonTable cmp={cmp} />
            </section>
          )}
        </div>
      </main>
    </div>
  );
}
