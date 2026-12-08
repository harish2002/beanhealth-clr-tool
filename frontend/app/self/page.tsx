"use client";

import SelfGazeTest from "@/components/SelfGazeTest";
import { TopBar } from "@/components/ui/Chrome";

/**
 * Self nine-gaze test — front camera, head still, eyes move, several rounds.
 * Each round goes to the nine-gaze photo analysis; the page shows how well the
 * rounds repeat.
 */
export default function SelfTestPage() {
  return (
    <div className="min-h-screen bg-white flex flex-col">
      <TopBar />
      <div className="border-b border-ink-100 bg-ink-50/60">
        <div className="max-w-6xl mx-auto px-5 sm:px-6 py-3.5">
          <p className="text-[14px] font-semibold text-ink-900">Self test · nine gazes, eyes only</p>
          <p className="text-[11.5px] text-ink-400">Front camera · head locked by the tracker · repeat to check the readings repeat</p>
        </div>
      </div>
      <main className="flex-1 px-4 sm:px-6 py-6 md:py-8">
        <div className="max-w-6xl mx-auto">
          <SelfGazeTest />
        </div>
      </main>
    </div>
  );
}
