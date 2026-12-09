"use client";
import Link from "next/link";
import { useState } from "react";
import { TopBar } from "@/components/ui/Chrome";
import { nerveIds, nerves, type Nerve } from "@/components/eye/anatomy";
export default function Screening() {
  const [focus, setFocus] = useState<Nerve[]>([...nerveIds]);
  return (
    <>
      <TopBar />
      <main className="max-w-3xl mx-auto px-5 py-12">
        <Link href="/eye-explorer" className="text-clinical-600">
          ← Eye explorer
        </Link>
        <h1 className="font-display text-5xl mt-8 mb-4">
          Nerve-focused eye-movement review
        </h1>
        <p className="text-ink-600">
          Choose the nerves whose muscles to list first in the nine-gaze photo examination. The full examination runs for every selection, and a clinician interprets the result.
        </p>
        <fieldset className="my-7 border border-ink-100 rounded-xl p-5">
          <legend className="px-2 font-semibold">Screening focus</legend>
          <label className="flex gap-3 items-center py-2">
            <input
              type="checkbox"
              checked={focus.length === 3}
              onChange={() => setFocus(focus.length === 3 ? [] : [...nerveIds])}
            />{" "}
            All three nerves
          </label>
          {nerveIds.map((id) => (
            <label
              key={id}
              className="flex gap-3 items-center border-t border-ink-100 py-3"
            >
              <input
                type="checkbox"
                checked={focus.includes(id)}
                onChange={() =>
                  setFocus(
                    focus.includes(id)
                      ? focus.filter((n) => n !== id)
                      : [...focus, id],
                  )
                }
              />
              CN {id} · {nerves[id]} nerve
            </label>
          ))}
        </fieldset>
        {focus.length ? (
          <Link href={"/gaze?focus=" + focus.join(",")} className="btn-primary">
            Continue to nine-gaze photos →
          </Link>
        ) : (
          <button disabled className="btn-primary opacity-50">
            Select at least one nerve
          </button>
        )}
        <div className="mt-10 border-t border-ink-100 pt-5">
          <h2 className="font-display text-2xl mb-3">Other examinations</h2>
          <div className="flex flex-wrap gap-3">
            <Link className="btn-secondary" href="/exam">
              Guided gaze examination
            </Link>
            <Link className="btn-secondary" href="/patient">
              Torch screening
            </Link>
          </div>
        </div>
      </main>
    </>
  );
}
