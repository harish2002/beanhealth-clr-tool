"use client";

/**
 * Nine-photo examination — every step of the analysis, in order:
 *
 *   1  Photos and gaze check       what each photo is and whether the eyes went where its label says
 *   2  Iris edge                   the traced edge points and fitted circle, per eye
 *   3  Corneal light reflex        where the reflex sits against the iris centre, in mm
 *   4  Deviation per gaze          the grid, with the working and the error budget of every cell
 *   5  Eye movements               each eye's excursion, ductions and per-muscle action vs the yoke
 *   6  Lids and pupils
 *   7  Rules engine                every finding, its evidence vs threshold, and the KB values behind it
 *   8  Classification              deviation, size, comitance, patterns, suspected muscle / nerve, referral
 */

import { useState } from "react";
import type { ExamEye, ExamGaze, NineCell, NineGazeResult, NineMeasured, NinePhotoObservation } from "@/lib/types";
import {
  EXAMINER_GRID, EYE_WORD, POSITION_ARROW, POSITION_LABEL, REVIEW_LABEL, TIER_STYLE,
  beyond, codeText, fmt, gazeParts, muscleName, pdText, pdToDeg, postureParts, reasonText, signed, unapproved,
} from "@/lib/nineGaze";

const EYES: ExamEye[] = ["R", "L"];

function Step({ n, title, sub, children }: { n: number; title: string; sub: string; children: React.ReactNode }) {
  return (
    <section className="border-t border-ink-100 pt-6">
      <div className="flex items-start gap-3 mb-4">
        <span className="shrink-0 w-7 h-7 rounded-full bg-ink-900 text-white text-[12.5px] font-semibold flex items-center justify-center tabular">{n}</span>
        <div>
          <h2 className="text-[16px] font-semibold text-ink-900">{title}</h2>
          <p className="text-[12.5px] text-ink-500 mt-0.5 max-w-[760px]">{sub}</p>
        </div>
      </div>
      {children}
    </section>
  );
}

function Badge({ tone, children }: { tone: "ok" | "warn" | "bad" | "info" | "muted"; children: React.ReactNode }) {
  const t = {
    ok: "bg-emerald-50 text-emerald-700 border-emerald-200",
    warn: "bg-amber-50 text-amber-800 border-amber-200",
    bad: "bg-red-50 text-red-700 border-red-200",
    info: "bg-clinical-50 text-clinical-700 border-clinical-100",
    muted: "bg-ink-50 text-ink-500 border-ink-100",
  }[tone];
  return <span className={`inline-block border rounded-full px-2 py-0.5 text-[10.5px] font-medium ${t}`}>{children}</span>;
}

function Img({ src, alt, className = "" }: { src?: string | null; alt: string; className?: string }) {
  if (!src) return <div className={`bg-ink-50 border border-ink-100 rounded-lg flex items-center justify-center text-[11px] text-ink-400 ${className}`}>not available</div>;
  // eslint-disable-next-line @next/next/no-img-element
  return <img src={src} alt={alt} className={`rounded-lg border border-ink-100 bg-ink-900 ${className}`} />;
}

const Legend = () => (
  <p className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-ink-500 mt-2">
    <span><span className="text-cyan-500">●</span> traced iris edge</span>
    <span><span className="text-emerald-600">○</span> fitted iris circle</span>
    <span><span className="text-blue-600">✚</span> iris centre (reference)</span>
    <span><span className="text-amber-500">●</span> light reflex</span>
    <span><span className="text-ink-400">—</span> centre → reflex</span>
    <span><span className="text-yellow-500">●—●</span> eye corners</span>
    <span><span className="text-fuchsia-500">⌒</span> lid contour</span>
  </p>
);

function photoBadges(o: NinePhotoObservation) {
  if (o.status === "REFUSED") return <Badge tone="bad">{codeText(o.refusal)}</Badge>;
  const bad = o.flags.filter((f) => ["gaze_opposite_to_label", "no_reflex_R", "no_reflex_L"].includes(f));
  const warn = o.flags.filter((f) => ["small_iris", "head_moved", "gaze_not_reached", "face_found_after_padding",
                                      "ambiguous_reflex_R", "ambiguous_reflex_L", "duplicate_photo",
                                      "iris_retraced_shared_size", "twin_light_reflex"].includes(f));
  return (
    <span className="flex flex-wrap gap-1">
      {bad.length === 0 && warn.length === 0 && <Badge tone="ok">measured</Badge>}
      {o.flags.includes("from_head_turn") && <Badge tone="ok">head turn</Badge>}
      {bad.map((f) => <Badge key={f} tone="bad">{codeText(f)}</Badge>)}
      {warn.map((f) => <Badge key={f} tone="warn">{codeText(f)}</Badge>)}
    </span>
  );
}

/** The reflex reading checked against where the irises sit between the eye corners. */
function OrbitCheck({ cell }: { cell: NineCell }) {
  if (cell.orbit_nasal_mm === null || cell.orbit_expected_mm === null) return null;
  const off = cell.status !== "OK";
  return (
    <p className={`text-[11.5px] ${off ? "text-amber-800" : "text-ink-500"}`}>
      Check against the eye corners: the irises sit {signed(cell.orbit_nasal_mm)} mm (combined, nasal +); this deviation
      would put them at {signed(cell.orbit_expected_mm)} mm.{off ? " Too far apart — a reflex was mislocated, so this gaze is not read." : ""}
    </p>
  );
}

/** Each axis in words, degrees first with prism dioptres beside; within-error axes greyed. */
function ReadoutLines({ h, v, k }: { h: NineCell["horizontal_pd"]; v: NineCell["vertical_pd"]; k: number }) {
  const parts = gazeParts(h, v, k);
  if (!parts.length) return null;
  return (
    <span className="block mt-1 space-y-0.5">
      {parts.map((p, i) => (
        <span key={i} className={`block text-[12px] ${p.within ? "text-ink-400" : "text-ink-900 font-medium"}`}>{p.text}</span>
      ))}
    </span>
  );
}

const KAPPA_REASON: Record<string, string> = {
  not_uploaded: "no cover photo",
  no_reflex: "no light reflex in the open eye",
  ambiguous_reflex: "more than one possible reflex",
  small_iris: "iris too small in the photo",
  not_fixating_light: "the open eye was not looking at the light",
};
const kappaReason = (r: string | null) =>
  !r ? "" : r.startsWith("photo_refused:") ? `photo not usable (${r.slice(14).replace(/_/g, " ")})` : KAPPA_REASON[r] ?? r;

/** Monocular fixation: each eye's own kappa from its cover photo, and the difference the cells use. */
function KappaCard({ fix }: { fix: NineGazeResult["fixing_eye"] }) {
  const ek = fix.eye_kappa ?? {};
  if (!Object.keys(ek).length) return null;
  const pm = (m: NineMeasured | null | undefined) => (m ? `${signed(m.value)} ± ${fmt(m.error, 2)}` : "–");
  return (
    <div className="mt-3 rounded-xl border border-ink-100 p-3.5">
      <p className="text-[11px] uppercase tracking-[0.12em] text-ink-400 font-semibold mb-2">Kappa per eye — cover photos</p>
      <div className="grid sm:grid-cols-2 gap-2">
        {EYES.map((e) => {
          const kk = ek[e];
          return (
            <div key={e} className="rounded-lg bg-ink-50/60 px-3 py-2 text-[12px] tabular">
              <p className="font-medium text-ink-800">{EYE_WORD[e]} eye <span className="text-ink-400 font-normal">· {e === "R" ? "left" : "right"} eye covered</span></p>
              {kk?.status === "OK"
                ? <p className="text-ink-700">{pm(kk.nasal_mm)} mm nasal · {pm(kk.down_mm)} mm down{kk.takes > 1 ? ` · ${kk.takes} photos` : ""}</p>
                : <p className="text-amber-700">Not measured: {kappaReason(kk?.reason ?? null)}</p>}
            </div>
          );
        })}
      </div>
      {fix.kappa_difference_h && (
        <p className="text-[12px] text-ink-700 mt-2 tabular">
          Used in every cell: Δκ {pm(fix.kappa_difference_h)} mm (horizontal), Δδ {pm(fix.kappa_difference_v)} mm (vertical).
        </p>
      )}
      {fix.kappa_difference_detail && <p className="text-[11.5px] text-ink-500 mt-1.5">{fix.kappa_difference_detail}</p>}
    </div>
  );
}

function GridCell({ cell, k }: { cell?: NineCell; k: number }) {
  if (!cell || cell.status !== "OK") {
    return <div className="h-full rounded-lg border border-ink-100 bg-ink-50/70 p-2 text-[11px] text-ink-400">{codeText(cell?.reason) || "no photo"}</div>;
  }
  const h = cell.horizontal_pd, v = cell.vertical_pd;
  const hot = beyond(h, k) || beyond(v, k);
  return (
    <div className={`h-full rounded-lg border p-2 ${hot ? "border-orange-200 bg-orange-50/60" : "border-ink-100 bg-white"}`}>
      <p className="text-[10px] uppercase tracking-wide text-ink-400">{POSITION_ARROW[cell.position]} {cell.position.replace("_", " ")}</p>
      <p className="text-[12.5px] font-semibold text-ink-900 tabular mt-0.5">H {h ? `${h.value >= 0 ? "+" : "−"}${Math.abs(h.value).toFixed(1)}` : "–"} <span className="font-normal text-ink-400">± {fmt(h?.error)} Δ{h ? ` · ${pdToDeg(Math.abs(h.value)).toFixed(1)}°` : ""}</span></p>
      <p className="text-[12.5px] font-semibold text-ink-900 tabular">V {v ? `${v.value >= 0 ? "+" : "−"}${Math.abs(v.value).toFixed(1)}` : "–"} <span className="font-normal text-ink-400">± {fmt(v?.error)} Δ{v ? ` · ${pdToDeg(Math.abs(v.value)).toFixed(1)}°` : ""}</span></p>
      {cell.confidence === "LOW" && <p className="text-[10px] text-amber-700 mt-0.5">LOW confidence</p>}
    </div>
  );
}

export default function NineGazeSteps({ result }: { result: NineGazeResult }) {
  const [openCell, setOpenCell] = useState<string>("primary");
  const k = 2;
  const cells = Object.fromEntries(result.cells.map((c) => [c.position, c])) as Record<string, NineCell>;
  const photos = result.photos;
  const perPosition = photos.reduce<Record<string, number>>((n, p) => ({ ...n, [p.observation.position]: (n[p.observation.position] ?? 0) + 1 }), {});
  const label = (o: NinePhotoObservation) =>
    `${POSITION_ARROW[o.position]} ${POSITION_LABEL[o.position]}${(perPosition[o.position] ?? 1) > 1 ? ` · photo ${o.take} of ${perPosition[o.position]}` : ""}`;
  const key = (o: NinePhotoObservation) => `${o.position}-${o.take}`;
  const exc = Object.fromEntries(result.excursions.map((g) => [g.position, g]));
  const sel = cells[openCell];
  const c = result.classification;
  const tier = TIER_STYLE[c.referral_tier];
  const eyes = result.measurements.eyes;

  return (
    <div className="space-y-8">
      {/* Summary first: what the steps below lead to */}
      <div className={`rounded-xl border px-4 py-3.5 ${tier.tone}`}>
        <p className="text-[11px] uppercase tracking-[0.14em] font-semibold">{tier.label} · {c.timeframe}</p>
        <p className="text-[17px] font-semibold mt-1 text-ink-900">{c.headline}</p>
        <p className="text-[12.5px] mt-1 text-ink-700">{c.referral_text}</p>
        <p className="text-[11.5px] mt-1.5 text-ink-600 tabular">Measured: {c.positions_measured} of {c.positions_photographed ?? c.positions_total} gaze positions{c.protocol ? ` (${c.protocol} protocol)` : ""} · {c.muscles_read} of {c.muscles_total} muscle actions</p>
      </div>

      <Step n={1} title="Photos and gaze check"
            sub="Each photo is placed by its label, then checked: did both eyes move the way the label says, did the head stay still, is there a light reflex in each eye?">
        {result.layout_note && <p className="text-[12px] text-clinical-700 bg-clinical-50 border border-clinical-100 rounded-lg px-3 py-2 mb-3">{result.layout_note}</p>}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
          {photos.map(({ observation: o, images }) => (
            <figure key={key(o)} className="space-y-1.5">
              <Img src={images.overview} alt={label(o)} className="w-full aspect-[4/3] object-contain" />
              <figcaption>
                <p className="text-[12px] font-medium text-ink-800">{label(o)}</p>
                <div className="mt-1">{photoBadges(o)}</div>
                {o.refusal_detail && <p className="text-[11px] text-red-700 mt-1">{o.refusal_detail}</p>}
              </figcaption>
            </figure>
          ))}
        </div>
      </Step>

      <Step n={2} title="Iris edge"
            sub="The face mesh gives a first guess; the iris edge is then traced on the full-resolution photo along its left and right arcs only (the lids rarely cover them) and a circle is fitted. Its centre is the reference every measurement is taken from — the pupil is not used, as it cannot be told from a dark iris.">
        <div className="space-y-4">
          {photos.filter((p) => p.observation.status === "OK" || p.observation.eyes.R).map(({ observation: o, images }) => (
            <div key={key(o)} className="grid sm:grid-cols-[160px_1fr] gap-3 items-start">
              <p className="text-[12.5px] font-medium text-ink-800">{label(o)}</p>
              <div className="grid grid-cols-2 gap-3">
                {EYES.map((e) => {
                  const pe = o.eyes[e];
                  return (
                    <div key={e} className="space-y-1">
                      <div className="grid grid-cols-2 gap-1.5">
                        <Img src={images.zoom_raw[e]} alt={`${EYE_WORD[e]} eye`} className="w-full aspect-square object-cover" />
                        <Img src={images.zoom[e]} alt={`${EYE_WORD[e]} eye, annotated`} className="w-full aspect-square object-cover" />
                      </div>
                      <p className="text-[11px] text-ink-500 tabular">
                        <b className="text-ink-700">{EYE_WORD[e]}</b>{" "}
                        {pe?.iris_radius_px
                          ? <>r {fmt(pe.iris_radius_px)} px · {pe.edge_points} edge points · scatter {fmt(pe.edge_residual_px, 2)} px · {fmt(pe.mm_per_px, 3)} mm/px</>
                          : <span className="text-red-700">{pe?.edge_refusal ?? "not traced"}</span>}
                      </p>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
        <Legend />
      </Step>

      <Step n={3} title="Corneal light reflex"
            sub="The brightest small round spot inside each iris (top 3% of brightness, then location, size and roundness filters), refined to a sub-pixel centroid. Its offset from the iris centre, in mm by that eye's own iris size and turned into the head's frame, is what the Hirschberg reading uses.">
        <div className="overflow-x-auto">
          <table className="w-full text-[12px] tabular">
            <thead className="text-ink-400 text-[10.5px] uppercase tracking-wide">
              <tr className="border-b border-ink-100">
                <th className="text-left py-1.5 pr-3 font-medium">Photo</th>
                <th className="text-right px-2 font-medium">R nasal mm</th><th className="text-right px-2 font-medium">R down mm</th>
                <th className="text-right px-2 font-medium">L nasal mm</th><th className="text-right px-2 font-medium">L down mm</th>
                <th className="text-left pl-3 font-medium">Strip</th>
              </tr>
            </thead>
            <tbody>
              {photos.map(({ observation: o, images }) => (
                <tr key={key(o)} className="border-b border-ink-50 align-middle">
                  <td className="py-2 pr-3 whitespace-nowrap text-ink-700">{label(o)}</td>
                  {EYES.flatMap((e) => [
                    <td key={`${e}n`} className="text-right px-2">{o.eyes[e]?.reflex_px ? signed(o.eyes[e]?.reflex_nasal_mm)
                      : o.eyes[e]?.reflex_refusal === "covered" ? <span className="text-ink-400">covered</span>
                      : <span className="text-red-600">none</span>}</td>,
                    <td key={`${e}d`} className="text-right px-2">{signed(o.eyes[e]?.reflex_down_mm)}</td>,
                  ])}
                  <td className="pl-3 py-1"><Img src={images.strip} alt="Both eyes" className="h-14 w-auto max-w-[320px] object-contain" /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-[11.5px] text-ink-500 mt-2">{result.fixing_eye.detail}</p>
        <KappaCard fix={result.fixing_eye} />
      </Step>

      <Step n={4} title="Deviation in each gaze"
            sub={`Photographic Hirschberg: each eye's turn is (kappa − reflex offset) × the Hirschberg ratio; the deviation is the sum over both eyes, so the version every gaze photo asks for cancels and no target angle is needed. Ratio in use: ${fmt(result.hirschberg_pd_per_mm.value, 1)} ± ${fmt(result.hirschberg_pd_per_mm.error, 1)} PD/mm (KB default). H + = eso, − = exo; V + = right hyper. Examiner's view.`}>
        <div className="grid lg:grid-cols-[minmax(0,420px)_1fr] gap-5">
          <div className="grid grid-cols-3 gap-1.5">
            {EXAMINER_GRID.flat().map((pos: ExamGaze) => (
              <button key={pos} type="button" onClick={() => setOpenCell(pos)}
                      className={`text-left rounded-lg ${openCell === pos ? "ring-2 ring-clinical-500" : ""}`}>
                <GridCell cell={cells[pos]} k={k} />
              </button>
            ))}
          </div>
          <div className="rounded-xl border border-ink-100 p-4 text-[12.5px]">
            <p className="text-[11px] uppercase tracking-[0.12em] text-ink-400 font-semibold mb-2">Working — {POSITION_LABEL[openCell as ExamGaze] ?? openCell}</p>
            {sel?.status === "OK" ? (
              <div className="space-y-1.5 tabular text-ink-700">
                {result.fixing_eye.kappa_difference_h ? (<>
                  <p>κ (fixing eye) = {signed(sel.kappa_mm)} mm · Δκ = {signed(sel.kappa_difference_mm)} mm · n<sub>R</sub> = {signed(sel.n_right_mm)} · n<sub>L</sub> = {signed(sel.n_left_mm)} mm</p>
                  <p>H: 2κ + Δκ − n<sub>R</sub> − n<sub>L</sub> = {signed(sel.horizontal_mm)} mm → <b>{pdText(sel.horizontal_pd, "h", k)}</b></p>
                  <p>V: d<sub>R</sub> − d<sub>L</sub> − Δδ = {signed(sel.d_right_mm)} − ({signed(sel.d_left_mm)}) − ({signed(sel.kappa_difference_v_mm)}) = {signed(sel.vertical_mm)} mm → <b>{pdText(sel.vertical_pd, "v", k)}</b></p>
                </>) : (<>
                  <p>κ (both eyes) = {signed(sel.kappa_mm)} mm · n<sub>R</sub> = {signed(sel.n_right_mm)} · n<sub>L</sub> = {signed(sel.n_left_mm)} mm</p>
                  <p>H: 2κ − n<sub>R</sub> − n<sub>L</sub> = {signed(sel.horizontal_mm)} mm → <b>{pdText(sel.horizontal_pd, "h", k)}</b></p>
                  <p>V: d<sub>R</sub> − d<sub>L</sub> = {signed(sel.d_right_mm)} − ({signed(sel.d_left_mm)}) = {signed(sel.vertical_mm)} mm → <b>{pdText(sel.vertical_pd, "v", k)}</b></p>
                </>)}
                <ReadoutLines h={sel.horizontal_pd} v={sel.vertical_pd} k={k} />
                <div className="pt-2">
                  <p className="text-[11px] uppercase tracking-wide text-ink-400 mb-1">Horizontal error budget (PD, one sigma)</p>
                  {Object.entries(sel.error_terms_pd).map(([name, v]) => (
                    <div key={name} className="flex items-center gap-2">
                      <span className="w-40 text-ink-500">{name.replace(/_/g, " ")}</span>
                      <span className="h-1.5 rounded bg-clinical-500" style={{ width: `${Math.min(100, v * 18)}px` }} />
                      <span>{v.toFixed(2)}</span>
                    </div>
                  ))}
                </div>
                <OrbitCheck cell={sel} />
                <p className="text-[11.5px] text-ink-500 pt-1">
                  {sel.takes > 1 || sel.primary_takes > 1
                    ? `Averaged from ${sel.takes} photo${sel.takes === 1 ? "" : "s"} of this gaze${sel.position === "primary" ? "" : ` and ${sel.primary_takes} straight-ahead`}: the photo error falls by √n, never below the photos' own spread.`
                    : "One photo of this gaze: add up to 3, re-fixating between them, to shrink the photo error."}
                </p>
                <p className="text-[11.5px] text-ink-500 pt-1">Confidence {sel.confidence}: {sel.confidence_reasons.map(codeText).join(", ")}.
                  The ratio, kappa and primary-photo parts are shared by every cell and cancel when two gazes are compared.</p>
              </div>
            ) : (
              <div className="space-y-1.5 text-ink-500">
                <p>Not measured: {codeText(sel?.reason) || "no photo"}.</p>
                {sel?.reason === "reflex_disagrees_with_iris_position" && <OrbitCheck cell={sel} />}
                {sel?.reason === "light_not_at_camera" && <p className="text-[11.5px]">{result.fixing_eye.detail}</p>}
              </div>
            )}
          </div>
        </div>
      </Step>

      <Step n={5} title="Eye movements — ductions and muscle actions"
            sub="Each eye's movement from the straight-ahead photo, measured as its iris centre against its own eye corners (the traced iris edge; the face-mesh iris, at LOW confidence, when the edge is hidden). A duction is that eye's movement over its partner's (yoke) in the same photo: 1.00 = equal. Each muscle is read in its own field of action, as in version grading.">
        <div className="grid lg:grid-cols-2 gap-5">
          <div className="grid grid-cols-3 gap-1.5">
            {EXAMINER_GRID.flat().map((pos) => {
              const g = exc[pos];
              if (pos === "primary") return <div key={pos} className="rounded-lg border border-ink-100 bg-ink-50 p-2 text-[11px] text-ink-400 flex items-center justify-center">reference</div>;
              return (
                <div key={pos} className={`rounded-lg border p-2 text-[11.5px] tabular ${g?.status === "OK" ? "border-ink-100" : "border-ink-100 bg-ink-50/70 text-ink-400"}`}>
                  <p className="text-[10px] uppercase tracking-wide text-ink-400">{POSITION_ARROW[pos]} {pos.replace("_", " ")}</p>
                  {g?.eyes.R && g.eyes.L ? (
                    <>
                      <p>R {fmt(g.eyes.R.degrees, 0)}° · L {fmt(g.eyes.L.degrees, 0)}°</p>
                      <p className="text-ink-400">{fmt(g.eyes.R.along_mm)} / {fmt(g.eyes.L.along_mm)} mm</p>
                    </>
                  ) : <p>–</p>}
                  {g?.source === "face_mesh" && g.eyes.R && <p className="text-[10px] text-amber-700">face-mesh iris (edge not traced) · LOW</p>}
                  {g?.status !== "OK" && <p className="text-[10px] text-amber-700">{codeText(g?.reason)}</p>}
                </div>
              );
            })}
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-[12px] tabular">
              <thead className="text-ink-400 text-[10.5px] uppercase tracking-wide">
                <tr className="border-b border-ink-100">
                  <th className="text-left py-1.5 font-medium">Muscle (nerve)</th><th className="text-left px-2 font-medium">Field</th>
                  <th className="text-right px-2 font-medium">× yoke</th><th className="text-left pl-2 font-medium">Reading</th>
                </tr>
              </thead>
              <tbody>
                {result.muscle_actions.map((a) => (
                  <tr key={a.muscle} className="border-b border-ink-50">
                    <td className="py-1.5 pr-2">{muscleName(a.muscle, a.name)} <span className="text-ink-400">({a.nerve})</span></td>
                    <td className="px-2 text-ink-500">{POSITION_ARROW[a.gaze]}</td>
                    <td className="text-right px-2">{a.ratio ? `${a.ratio.value.toFixed(2)} ± ${a.ratio.error.toFixed(2)}` : "–"}</td>
                    <td className="pl-2">
                      {a.state === "UNDERACTING" ? <Badge tone="bad">underacting</Badge>
                        : a.state === "OVERACTING" ? <Badge tone="warn">overacting</Badge>
                        : a.state === "NORMAL" ? <Badge tone="ok">normal</Badge>
                        : a.state === "INCONCLUSIVE" ? <Badge tone="info">within error</Badge>
                        : <Badge tone="muted">not read</Badge>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </Step>

      <Step n={6} title={result.head_posture ? "Lids, pupils and head posture" : "Lids and pupils"}
            sub="From the straight-ahead photo, by each eye's iris scale: palpebral fissure width (corner to corner) and height, the upper lid's distance from the top of the iris (+ = white of the eye showing above it), and the pupil when it separates from the iris. The fissure ratio compares the eye looking toward the nose with straight ahead.">
        <table className="text-[12.5px] tabular">
          <thead className="text-ink-400 text-[10.5px] uppercase tracking-wide">
            <tr className="border-b border-ink-100"><th className="text-left py-1.5 pr-6 font-medium">Measure</th><th className="text-right px-4 font-medium">Right</th><th className="text-right px-4 font-medium">Left</th></tr>
          </thead>
          <tbody>
            {([
              ["Fissure width (mm)", "fissure_width_mm"],
              ["Fissure height (mm)", "fissure_height_mm"],
              ["Upper lid to iris top (mm)", "scleral_show_mm"],
              ["Pupil diameter (mm)", "pupil_diameter_mm"],
              ["Fissure in adduction ÷ primary", "fissure_ratio_adduction"],
            ] as const).map(([label, key]) => (
              <tr key={key} className="border-b border-ink-50">
                <td className="py-1.5 pr-6 text-ink-700">{label}</td>
                {EYES.map((e) => {
                  const m = eyes[e]?.[key];
                  return <td key={e} className="text-right px-4">{m ? `${m.value.toFixed(key === "fissure_ratio_adduction" ? 2 : 1)} ± ${m.error.toFixed(key === "fissure_ratio_adduction" ? 2 : 1)}` : "–"}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
        {result.head_posture && (
          <div className="mt-4 rounded-xl border border-ink-100 p-3.5 max-w-xl">
            <p className="text-[11px] uppercase tracking-[0.12em] text-ink-400 font-semibold mb-2">Head posture — own posture against straight ahead</p>
            {result.head_posture.status === "OK" ? (
              <table className="text-[12.5px] tabular mb-2">
                <tbody>
                  {postureParts(result.head_posture).map((p) => (
                    <tr key={p.label} className="border-b border-ink-50">
                      <td className="py-1 pr-6 text-ink-700">{p.label}</td>
                      <td className={p.beyond ? "font-semibold text-ink-900" : "text-ink-500"}>{p.text}</td>
                      <td className="pl-4 text-[11px] text-ink-400">{p.beyond ? "beyond measurement error" : "within error"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : null}
            <p className="text-[11.5px] text-ink-500">{result.head_posture.summary}</p>
          </div>
        )}
        {result.eyelid_closure && (
          <div className="mt-4 rounded-xl border border-ink-100 p-3.5 max-w-xl">
            <p className="text-[11px] uppercase tracking-[0.12em] text-ink-400 font-semibold mb-2">Eyelid closure — eyes gently closed</p>
            {result.eyelid_closure.status === "OK" ? (
              <table className="text-[12.5px] tabular mb-2">
                <tbody>
                  {EYES.map((e) => {
                    const g = result.eyelid_closure?.gap_mm[e];
                    const open = result.eyelid_closure?.beyond_error.includes(e) ?? false;
                    return (
                      <tr key={e} className="border-b border-ink-50">
                        <td className="py-1 pr-6 text-ink-700">{e === "R" ? "Right" : "Left"} eye — gap between the lids</td>
                        <td className={open ? "font-semibold text-ink-900" : "text-ink-500"}>{g ? `${g.value.toFixed(1)} ± ${g.error.toFixed(1)} mm` : "–"}</td>
                        <td className="pl-4 text-[11px] text-ink-400">{g ? (open ? "gap beyond measurement error" : "closed within error") : "not read"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            ) : null}
            <p className="text-[11.5px] text-ink-500">{result.eyelid_closure.summary} Face-mesh lids on closed eyes are not validated (LOW confidence).</p>
          </div>
        )}
        {result.protrusion && (
          <div className="mt-4 rounded-xl border border-ink-100 p-3.5 max-w-xl">
            <p className="text-[11px] uppercase tracking-[0.12em] text-ink-400 font-semibold mb-2">Protrusion — right minus left, head tilted back</p>
            {result.protrusion.status === "OK" && result.protrusion.difference_mm ? (
              <table className="text-[12.5px] tabular mb-2">
                <tbody>
                  <tr className="border-b border-ink-50">
                    <td className="py-1 pr-6 text-ink-700">Relative protrusion (R − L)</td>
                    <td className={result.protrusion.beyond_error ? "font-semibold text-ink-900" : "text-ink-500"}>
                      {signed(result.protrusion.difference_mm.value, 1)} ± {result.protrusion.difference_mm.error.toFixed(1)} mm</td>
                    <td className="pl-4 text-[11px] text-ink-400">{result.protrusion.beyond_error ? "beyond measurement error" : "within error"}</td>
                  </tr>
                  {result.protrusion.pitch_change_deg && (
                    <tr className="border-b border-ink-50">
                      <td className="py-1 pr-6 text-ink-700">Head tilt used</td>
                      <td className="text-ink-500">{signed(result.protrusion.pitch_change_deg.value, 0)}° ± {result.protrusion.pitch_change_deg.error.toFixed(1)}°</td>
                      <td />
                    </tr>
                  )}
                </tbody>
              </table>
            ) : null}
            <p className="text-[11.5px] text-ink-500">{result.protrusion.summary} Relative only — not an exophthalmometer reading.</p>
          </div>
        )}
      </Step>

      <Step n={7} title="Rules engine"
            sub="Every finding is a comparison against a knowledge-base threshold that must clear k = 2 × its measurement error to count; within the error it stays INCONCLUSIVE. LOW-confidence findings never refer. Each threshold shows its review status.">
        <div className="space-y-2.5">
          {result.engine.findings.map((f, i) => {
            const drafts = unapproved(f).filter((e) => e.review_status === "draft");
            return (
              <div key={`${f.rule_id}${f.affected_eye}${i}`} className="rounded-lg border border-ink-100 p-3">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-[13px] font-semibold text-ink-900">{f.label}{f.affected_eye ? ` — ${EYE_WORD[f.affected_eye].toLowerCase()} eye` : ""}</span>
                  <Badge tone={f.status === "REPORTED" ? (f.abnormal ? "bad" : "ok") : "info"}>{f.status === "REPORTED" ? (f.abnormal ? "found" : "normal") : "inconclusive"}</Badge>
                  <Badge tone="muted">{f.confidence}</Badge>
                  {f.urgency && <Badge tone="bad">URGENT</Badge>}
                  {drafts.length > 0 && <Badge tone="warn">uses draft values</Badge>}
                </div>
                <p className="text-[12px] text-ink-600 mt-1">{f.wording}</p>
                {f.evidence.length > 0 && (
                  <ul className="mt-1.5 text-[11.5px] text-ink-500 tabular space-y-0.5">
                    {f.evidence.slice(0, 4).map((ev, j) => (
                      <li key={j}>{ev.quantity} = {ev.value.toFixed(2)} ± {ev.error.toFixed(2)} {ev.unit}
                        {ev.threshold !== null && ev.threshold_id && <> vs {ev.threshold} ({ev.threshold_id})</>}</li>
                    ))}
                  </ul>
                )}
                {f.reasons.length > 0 && <p className="text-[11.5px] text-sky-800 mt-1">{f.reasons.map((r) => reasonText(r.detail)).join("; ")}</p>}
                {unapproved(f).length > 0 && (
                  <p className="text-[10.5px] text-ink-400 mt-1.5">
                    KB: {unapproved(f).map((e) => `${e.id} (${REVIEW_LABEL[e.review_status]})`).join(" · ")}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </Step>

      <Step n={8} title="Classification and suspected cause"
            sub="The findings above in plain words. Decision support — not a diagnosis.">
        <dl className="grid sm:grid-cols-2 gap-x-8 gap-y-2.5 text-[13px]">
          <div><dt className="text-ink-400 text-[11px] uppercase tracking-wide">Deviation</dt><dd className="font-semibold text-ink-900">{c.deviation_type}{c.deviating_eye ? ` (${EYE_WORD[c.deviating_eye].toLowerCase()} eye deviating)` : ""}</dd></div>
          <div><dt className="text-ink-400 text-[11px] uppercase tracking-wide">Primary gaze</dt><dd className="tabular">H {pdText(c.primary_horizontal, "h")} · V {pdText(c.primary_vertical, "v")}<ReadoutLines h={c.primary_horizontal} v={c.primary_vertical} k={k} /></dd></div>
          <div><dt className="text-ink-400 text-[11px] uppercase tracking-wide">Size</dt><dd>{c.size_tier ?? "not measured"}</dd></div>
          <div><dt className="text-ink-400 text-[11px] uppercase tracking-wide">Comitance</dt><dd>{c.comitance}</dd></div>
          <div className="sm:col-span-2"><dt className="text-ink-400 text-[11px] uppercase tracking-wide">Patterns</dt><dd>{c.patterns.length ? c.patterns.join(" · ") : c.patterns_note}</dd></div>
          <div className="sm:col-span-2">
            <dt className="text-ink-400 text-[11px] uppercase tracking-wide mb-1">Possible underlying abnormality</dt>
            <dd>
              {c.suspected.length === 0 ? c.suspected_note : (
                <ul className="space-y-1.5">
                  {c.suspected.map((s, i) => (
                    <li key={i} className="flex flex-wrap items-baseline gap-2">
                      <Badge tone={s.status === "SUPPORTED" ? "bad" : "warn"}>{s.status === "SUPPORTED" ? "supported" : "possible"}</Badge>
                      <span className="font-medium">{s.label}</span>
                      {s.nerve && <span className="text-ink-500">— {s.nerve}</span>}
                      <span className="text-[11.5px] text-ink-400">({s.basis[0]})</span>
                    </li>
                  ))}
                </ul>
              )}
            </dd>
          </div>
          {c.icd10.length > 0 && <div className="sm:col-span-2"><dt className="text-ink-400 text-[11px] uppercase tracking-wide">ICD-10</dt><dd className="text-[12.5px]">{c.icd10.join(" · ")}</dd></div>}
        </dl>
        {c.draft_values_used.length > 0 && (
          <p className="mt-4 text-[11.5px] text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
            Values not yet reviewed by a clinician were used: {c.draft_values_used.join(", ")}.
          </p>
        )}
      </Step>
    </div>
  );
}
