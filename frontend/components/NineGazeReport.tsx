"use client";

/**
 * Nine-photo examination — printable referral report (A4).
 *
 * Page 1 is the referral: how soon, what was found, what it points to, and
 * the nine photos with each gaze's reading. Page 2 is the evidence: the
 * deviation grid with errors, muscle actions, lids and pupils, every finding
 * with the knowledge-base values behind it (draft values labelled), blank
 * fields for the clinician's own measurements, limitations and versions.
 * The patient's name is printed only; it is never sent or stored.
 */

import type { ExamEye, ExamGaze, NineGazeResult } from "@/lib/types";
import {
  EXAMINER_GRID, EYE_WORD, POSITION_ARROW, POSITION_LABEL, REVIEW_LABEL, TIER_STYLE,
  codeText, gazeParts, gazeSentence, muscleName, pdText, pdToDeg, postureParts, reasonText, unapproved,
} from "@/lib/nineGaze";

const EYES: ExamEye[] = ["R", "L"];

function H({ children }: { children: React.ReactNode }) {
  return <h2 className="text-[10px] uppercase tracking-[0.14em] text-ink-400 font-semibold mb-1.5">{children}</h2>;
}

export default function NineGazeReport({ result, patientName, patientAge, examDate }: {
  result: NineGazeResult; patientName: string; patientAge: string; examDate: string;
}) {
  const c = result.classification;
  const tier = TIER_STYLE[c.referral_tier];
  const cells = Object.fromEntries(result.cells.map((x) => [x.position, x]));
  const strips = Object.fromEntries(result.photos.filter((p) => p.observation.take === 1).map((p) => [p.observation.position, p.images.strip]));
  const primary = result.photos.find(p => p.observation.position === "primary" && p.observation.take === 1);
  const eyes = result.measurements.eyes;
  const ek = result.fixing_eye.eye_kappa;
  const kappas = ek && Object.keys(ek).length ? ek : null;
  const findings = result.engine.findings.filter((f) => f.status === "REPORTED" ? f.abnormal : true);
  const actions = result.muscle_actions.filter((a) => a.state !== "NOT_READ");
  const drafts = c.draft_values_used;

  return (
    <article className="nine-report bg-white text-ink-900 max-w-[820px] mx-auto px-6 py-6 print:p-0 print:max-w-none text-[12px] print:text-[10.5px] leading-snug">
      {/* ── Page 1 — referral ─────────────────────────────────────────── */}
      <header className="flex items-start justify-between gap-4 border-b-2 border-ink-900 pb-2.5">
        <div>
          <p className="text-[10px] uppercase tracking-[0.16em] text-ink-500 font-semibold">BeanHealth · Nine-gaze examination</p>
          <h1 className="text-[20px] print:text-[17px] font-bold mt-0.5">Ocular motility referral report</h1>
        </div>
        <dl className="text-right text-[11px] tabular">
          <div><dt className="inline text-ink-400">Patient </dt><dd className="inline font-semibold">{patientName || "—"}</dd></div>
          <div><dt className="inline text-ink-400">Age </dt><dd className="inline">{patientAge || "—"}</dd></div>
          <div><dt className="inline text-ink-400">Date </dt><dd className="inline">{examDate}</dd></div>
        </dl>
      </header>

      <section className={`mt-3 rounded-lg border px-3.5 py-2.5 break-inside-avoid ${tier.tone}`}>
        <p className="text-[10.5px] uppercase tracking-[0.14em] font-bold">{tier.label} — {c.timeframe}</p>
        <p className="text-[15px] print:text-[13.5px] font-semibold text-ink-900 mt-0.5">{c.headline}</p>
        <p className="text-[11.5px] text-ink-700 mt-0.5">{c.referral_text}</p>
        <p className="text-[15px] font-semibold mt-2">{c.positions_measured} of {c.positions_photographed ?? c.positions_total} gaze positions measured{c.protocol ? ` · ${c.protocol} protocol` : ""}</p>
        <p>{result.cells.filter(x => x.status === "OK").map(x => POSITION_LABEL[x.position]).join(" · ")}</p>
        {result.positions.map((o) => ({ o, warn: o.flags.filter((f) => f !== "from_head_turn") }))
          .filter(({ o, warn }) => warn.length && cells[o.position]?.status === "OK").map(({ o, warn }) =>
          <p key={o.position}>{POSITION_LABEL[o.position]} · {warn.map(codeText).join(", ")}</p>)}
        <p>{c.muscles_read} of {c.muscles_total} muscle actions measured</p>
      </section>
      {primary && <details className="no-print my-3">
        <summary className="cursor-pointer font-semibold">Review straight-ahead photo</summary>
        <div className="flex gap-2">{EYES.map(eye => primary.images.zoom[eye] &&
          <img key={eye} src={primary.images.zoom[eye]} alt={EYE_WORD[eye] + " eye with landmarks"} className="w-2/5 max-w-48" />)}</div>
        {!Object.values(primary.images.zoom).some(Boolean) && <p>Eye close-ups unavailable.</p>}
      </details>}

      <section className="mt-3 grid grid-cols-2 gap-x-6 gap-y-1.5 break-inside-avoid">
        <div><H>Deviation (primary gaze)</H>
          <p className="font-semibold">{c.deviation_type}{c.deviating_eye ? ` — ${EYE_WORD[c.deviating_eye].toLowerCase()} eye` : ""}</p>
          <p className="tabular text-ink-600">H {pdText(c.primary_horizontal, "h")} · V {pdText(c.primary_vertical, "v")} · size {c.size_tier ?? "not measured"}</p>
          {gazeParts(c.primary_horizontal, c.primary_vertical).map((p, i) =>
            <p key={i} className={`tabular ${p.within ? "text-ink-400" : "font-medium"}`}>{p.text}</p>)}
        </div>
        <div><H>Comitance and patterns</H>
          <p>{c.comitance}</p>
          <p className="text-ink-600">{c.patterns.length ? c.patterns.join(" · ") : c.patterns_note}</p>
        </div>
        {result.head_posture && (
          <div className="col-span-2"><H>Head posture (own posture against straight ahead)</H>
            {result.head_posture.status === "OK"
              ? <p className="tabular">{postureParts(result.head_posture).map((p, i) =>
                  <span key={p.label} className={p.beyond ? "font-semibold" : "text-ink-500"}>{i ? " · " : ""}{p.label} {p.text}{p.beyond ? "" : " (within error)"}</span>)}</p>
              : <p className="text-ink-600">{result.head_posture.summary}</p>}
          </div>
        )}
        {result.eyelid_closure && (
          <div className="col-span-2"><H>Eyelid closure (eyes gently closed, LOW confidence)</H>
            <p className="text-ink-600">{result.eyelid_closure.summary}</p></div>
        )}
        {result.protrusion && (
          <div className="col-span-2"><H>Relative protrusion (R − L, head tilted back, LOW confidence)</H>
            <p className="text-ink-600">{result.protrusion.summary}</p></div>
        )}
        <div className="col-span-2 mt-1"><H>Possible underlying abnormality</H>
          {c.suspected.length === 0 ? <p className="text-ink-600">{c.suspected_note}</p> : (
            <ul className="space-y-0.5">
              {c.suspected.map((s, i) => (
                <li key={i}><b>{s.label}</b>{s.nerve ? ` — ${s.nerve}` : ""}
                  <span className="text-ink-500"> ({s.status === "SUPPORTED" ? "supported by the findings" : "possible"}; {s.basis[0]})</span></li>
              ))}
            </ul>
          )}
          {c.icd10.length > 0 && <p className="text-[10.5px] text-ink-500 mt-1">ICD-10: {c.icd10.join(" · ")}</p>}
        </div>
      </section>

      <section className="mt-3 break-inside-avoid">
        <H>The nine gazes (examiner&apos;s view — left column is the patient&apos;s right) · H + eso / − exo, V + right hyper, PD (Δ); degrees = atan(Δ ÷ 100)</H>
        <div className="grid grid-cols-3 gap-1.5">
          {EXAMINER_GRID.flat().map((pos: ExamGaze) => {
            const cell = cells[pos];
            return (
              <figure key={pos} className="rounded-md border border-ink-200 overflow-hidden">
                {strips[pos]
                  // eslint-disable-next-line @next/next/no-img-element
                  ? <img src={strips[pos] as string} alt={POSITION_LABEL[pos]} className="w-full h-[62px] print:h-[48px] object-cover bg-ink-900" />
                  : <div className="w-full h-[62px] print:h-[48px] bg-ink-50 flex items-center justify-center text-[10px] text-ink-400">no photo</div>}
                <figcaption className="px-1.5 py-1 text-[10px] tabular leading-tight">
                  <span className="text-ink-500">{POSITION_ARROW[pos]} {POSITION_LABEL[pos]}</span><br />
                  {cell?.status === "OK"
                    ? <><b>H {cell.horizontal_pd!.value >= 0 ? "+" : "−"}{Math.abs(cell.horizontal_pd!.value).toFixed(1)}±{cell.horizontal_pd!.error.toFixed(1)} · V {cell.vertical_pd!.value >= 0 ? "+" : "−"}{Math.abs(cell.vertical_pd!.value).toFixed(1)}±{cell.vertical_pd!.error.toFixed(1)}</b>
                        <br /><span className="text-ink-600">{gazeSentence(cell.horizontal_pd, cell.vertical_pd)}</span></>
                    : <span className="text-ink-400">{codeText(cell?.reason)}</span>}
                </figcaption>
              </figure>
            );
          })}
        </div>
        <p className="text-[9.5px] text-ink-500 mt-1">Marks on each photo: green circle = traced iris edge, blue cross = iris centre, amber = light reflex, yellow = eye corners, magenta = lids.</p>
      </section>

      <section className="mt-3 rounded-lg border border-ink-300 px-3 py-2 break-inside-avoid">
        <H>For the ophthalmologist — please record</H>
        <div className="grid grid-cols-2 gap-x-6 gap-y-2.5 text-[11px] text-ink-700">
          <p>Prism cover test, near: ______________ PD</p>
          <p>Prism cover test, distance: ______________ PD</p>
          <p>Diagnosis: ________________________________</p>
          <p>Agrees with this report: yes / no / partly</p>
          <p>Name / signature: __________________________</p>
          <p>Date: ______________</p>
        </div>
      </section>

      {/* ── Page 2 — evidence ─────────────────────────────────────────── */}
      <div className="print:break-before-page mt-6 print:mt-0">
        <section className="break-inside-avoid">
          <H>Measurements</H>
          <div className="grid grid-cols-2 gap-x-6">
            <table className="w-full tabular text-[10.5px]">
              <thead className="text-ink-400"><tr className="border-b border-ink-200"><th className="text-left py-0.5">Gaze</th><th className="text-right">H (PD)</th><th className="text-right">H (°)</th><th className="text-right">V (PD)</th><th className="text-right">V (°)</th><th className="text-right">Conf.</th></tr></thead>
              <tbody>
                {result.cells.map((x) => (
                  <tr key={x.position} className="border-b border-ink-50">
                    <td className="py-0.5">{POSITION_LABEL[x.position]}</td>
                    {x.status === "OK" ? <>
                      <td className="text-right">{x.horizontal_pd!.value.toFixed(1)} ± {x.horizontal_pd!.error.toFixed(1)}</td>
                      <td className="text-right">{(Math.sign(x.horizontal_pd!.value) * pdToDeg(Math.abs(x.horizontal_pd!.value))).toFixed(1)}</td>
                      <td className="text-right">{x.vertical_pd!.value.toFixed(1)} ± {x.vertical_pd!.error.toFixed(1)}</td>
                      <td className="text-right">{(Math.sign(x.vertical_pd!.value) * pdToDeg(Math.abs(x.vertical_pd!.value))).toFixed(1)}</td>
                      <td className="text-right">{x.confidence}</td>
                    </> : <td colSpan={5} className="text-right text-ink-400">{codeText(x.reason)}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
            <div>
              <table className="w-full tabular text-[10.5px]">
                <thead className="text-ink-400"><tr className="border-b border-ink-200"><th className="text-left py-0.5">Lids and pupils</th><th className="text-right">Right</th><th className="text-right">Left</th></tr></thead>
                <tbody>
                  {([["Fissure width mm", "fissure_width_mm", 1], ["Fissure height mm", "fissure_height_mm", 1], ["Lid to iris top mm", "scleral_show_mm", 1],
                     ["Pupil mm", "pupil_diameter_mm", 1], ["Fissure, adduction ÷ primary", "fissure_ratio_adduction", 2]] as const).map(([l, key, d]) => (
                    <tr key={key} className="border-b border-ink-50"><td className="py-0.5">{l}</td>
                      {EYES.map((e) => { const m = eyes[e]?.[key]; return <td key={e} className="text-right">{m ? `${m.value.toFixed(d)} ± ${m.error.toFixed(d)}` : "–"}</td>; })}
                    </tr>
                  ))}
                  {(["abduction", "adduction", "elevation", "depression"] as const).map((dname) => (
                    <tr key={dname} className="border-b border-ink-50"><td className="py-0.5">Duction, {dname} (× yoke)</td>
                      {EYES.map((e) => { const m = eyes[e]?.ductions?.[dname]; return <td key={e} className="text-right">{m ? `${m.value.toFixed(2)} ± ${m.error.toFixed(2)}` : "–"}</td>; })}
                    </tr>
                  ))}
                  {kappas && ([["Kappa, nasal mm (fellow covered)", "nasal_mm"], ["Kappa, down mm", "down_mm"]] as const).map(([l, key]) => (
                    <tr key={key} className="border-b border-ink-50"><td className="py-0.5">{l}</td>
                      {EYES.map((e) => { const m = kappas[e]?.[key]; return <td key={e} className="text-right">{m ? `${m.value >= 0 ? "+" : "−"}${Math.abs(m.value).toFixed(2)} ± ${m.error.toFixed(2)}` : "–"}</td>; })}
                    </tr>
                  ))}
                </tbody>
              </table>
              {kappas && result.fixing_eye.kappa_difference_detail && (
                <p className="text-[9.5px] text-ink-500 mt-1">{result.fixing_eye.kappa_difference_detail}</p>
              )}
            </div>
          </div>
        </section>

        {actions.length > 0 && (
          <section className="mt-3 break-inside-avoid">
            <H>Muscle actions (eye&apos;s movement in the muscle&apos;s field ÷ its yoke&apos;s)</H>
            <p className="tabular text-[10.5px] leading-relaxed">
              {actions.map((a) => `${muscleName(a.muscle, a.name)} ${a.ratio ? a.ratio.value.toFixed(2) : "–"} (${a.state.toLowerCase().replace("inconclusive", "within error")})`).join(" · ")}
            </p>
          </section>
        )}

        <section className="mt-3">
          <H>Findings and the values behind them</H>
          <ul className="space-y-1">
            {findings.map((f, i) => (
              <li key={i} className="break-inside-avoid">
                <b>{f.label}{f.affected_eye ? ` (${EYE_WORD[f.affected_eye].toLowerCase()} eye)` : ""}</b>
                {" — "}{f.status === "REPORTED" ? "found" : "inconclusive"}, {f.confidence.toLowerCase()} confidence.{" "}
                <span className="text-ink-600">{f.status === "REPORTED" ? f.wording : f.reasons.map((r) => reasonText(r.detail)).join("; ")}</span>
                {unapproved(f).some((e) => e.review_status === "draft") && (
                  <span className="ml-1 inline-block border border-amber-300 bg-amber-50 text-amber-800 rounded px-1 text-[9.5px]">
                    Draft — needs clinician review: {unapproved(f).filter((e) => e.review_status === "draft").map((e) => e.id).join(", ")}
                  </span>
                )}
              </li>
            ))}
          </ul>
        </section>

        {drafts.length > 0 && (
          <p className="mt-2 text-[10px] text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1 break-inside-avoid">
            Values from published literature or engineering estimates, not yet confirmed by a clinician, were used: {drafts.join(", ")}.
          </p>
        )}

        <section className="mt-3 break-inside-avoid">
          <H>Limitations</H>
          <ul className="list-disc pl-4 text-[10px] text-ink-600 space-y-0.5">
            {result.limitations.map((l, i) => <li key={i}>{l}</li>)}
          </ul>
        </section>

        <footer className="mt-3 border-t border-ink-200 pt-2 text-[9.5px] text-ink-500 leading-relaxed break-inside-avoid">
          {result.engine.positioning} Hirschberg ratio {result.hirschberg_pd_per_mm.value.toFixed(1)} ± {result.hirschberg_pd_per_mm.error.toFixed(1)} PD/mm (knowledge-base default).
          {" "}Photos were processed in memory and not stored. Versions: {Object.entries(result.versions).filter(([key]) => key !== "kb_sha256").map(([key, v]) => `${key} ${v}`).join(" · ")} · KB {result.versions.kb_sha256?.slice(0, 12)}.
          {" "}Review status legend: {REVIEW_LABEL.draft}; {REVIEW_LABEL.needs_clinician_review}.
        </footer>
      </div>
    </article>
  );
}
