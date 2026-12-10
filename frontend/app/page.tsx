"use client";

import dynamic from "next/dynamic";
import Image from "next/image";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { muscles, nerves, plates } from "@/components/eye/anatomy";
import { ArrowRight, BrandMark, SiteFooter } from "@/components/ui/Chrome";
import InstallApp from "@/components/ui/InstallApp";
import BatchScreening from "@/components/BatchScreening";
import "./landing.css";

const Orbit = dynamic(() => import("@/components/eye/Orbit"), {
  ssr: false,
  loading: () => <p>Loading 3D anatomy…</p>,
});

const capabilities = [
  [
    "Capture protocols",
    "Choose nine gazes, five gazes or a custom sequence. Capture on the phone, upload separate photos or import a 3 × 3 composite.",
  ],
  [
    "Camera guidance",
    "Frame checks and retake prompts guide the operator. Tamil and Hindi instructions are shown and spoken, with English underneath.",
  ],
  [
    "Additional views",
    "Use cover photos for per-eye kappa, head tilts for the three-step test and a habitual-posture photo for head position.",
  ],
  [
    "Movement analysis",
    "Review horizontal and vertical deviation in degrees and prism dioptres, estimated uncertainty, muscle actions and A/V patterns.",
  ],
  [
    "Lids and pupils",
    "Review lid and pupil measurements. An optional closed-eye photo estimates the remaining lid gap and its uncertainty.",
  ],
  [
    "Referral documentation",
    "Inspect each analysis step and its rule. Print a report showing the protocol, gaze coverage and findings for clinician review.",
  ],
  [
    "App installation",
    "Install the app on a supported device. The app shell opens offline. Photo analysis requires a connection.",
  ],
];
const routes = [
  [
    "/patient",
    "Quick torch screen",
    "Capture a light reflex for an annotated screen and referral tier.",
  ],
  [
    "/exam",
    "Guided live exam",
    "Follow the gaze sequence with the phone on a stand.",
  ],
  [
    "/screening",
    "Nerve-focused review",
    "Select cranial nerves III, IV or VI for focused review.",
  ],
  [
    "/self",
    "Guided self-test",
    "Use the front camera and follow the gaze prompts.",
  ],
];

export default function LandingPage() {
  const [selected, setSelected] = useState(0);
  const [rotate, setRotate] = useState(false);
  const atlas = useRef<HTMLDivElement>(null);
  const muscle = muscles[selected];

  useEffect(() => {
    const media = matchMedia(
      "(min-width: 901px) and (prefers-reduced-motion: no-preference)",
    );
    let frame = 0;

    function update() {
      frame = 0;
      if (!atlas.current) return;
      const progress = media.matches
        ? Math.max(
            0,
            Math.min(
              1,
              1 -
                (atlas.current.parentElement?.getBoundingClientRect().top ??
                  0) /
                  innerHeight,
            ),
          )
        : 0;
      atlas.current.style.setProperty("--travel", String(progress));
    }
    function schedule() {
      if (!frame) frame = requestAnimationFrame(update);
    }
    update();
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule);
    media.addEventListener("change", schedule);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
      media.removeEventListener("change", schedule);
    };
  }, []);

  return (
    <div className="clr-home">
      <header className="clr-header">
        <div className="clr-shell clr-bar">
          <BrandMark />
          <nav aria-label="Landing page sections">
            <a href="#explorer">Eye Explorer</a>
            <a href="#report">Referral report</a>
            <a href="#features">Features</a>
          </nav>
          <Link className="clr-button" href="/gaze">
            Start exam <ArrowRight />
          </Link>
        </div>
      </header>
      <main>
        <section className="clr-shell clr-opening" aria-labelledby="problem">
          <div className="clr-intro">
            <p className="clr-kicker">
              Eye alignment · Clinical decision support
            </p>
            <h1 id="problem">
              A squint referral needs <em>more than “squint present.”</em>
            </h1>
            <p className="clr-lead">
              How far does the eye turn, and does the angle change when the
              patient looks to one side? A short referral note can leave both
              questions unanswered.
            </p>
            <p className="clr-purpose">
              BeanHealth CLR guides a smartphone exam across nine gazes and puts
              the estimated angles, their uncertainty and the photographs in one
              report for the clinician.
            </p>
            <div className="clr-actions">
              <Link className="clr-button" href="/gaze">
                Start nine-gaze exam <ArrowRight />
              </Link>
              <Link className="clr-link" href="/patient">
                Quick torch screen
              </Link>
            </div>
            <a href="#capture" className="clr-down">
              <span aria-hidden>↓</span> Follow the examination
            </a>
          </div>
          <aside className="clr-note" aria-label="Example referral note">
            <p className="clr-kicker">Referral note · Example</p>
            <blockquote>“Squint present.”</blockquote>
            <dl>
              {[
                "Angle in primary gaze",
                "Change in side gaze",
                "Baseline for follow-up",
              ].map((label) => (
                <div key={label}>
                  <dt>{label}</dt>
                  <dd>Unrecorded</dd>
                </div>
              ))}
            </dl>
          </aside>
        </section>
        <section id="capture" className="clr-section">
          <div className="clr-shell clr-report">
            <div>
              <p className="clr-kicker">Guided capture</p>
              <h2>
                Look straight ahead.
                <br />
                Now follow the target.
              </h2>
              <p className="clr-lead">
                The straight-ahead photo gives the clinician a starting point.
                The operator keeps the head still and moves the fixation target
                through the other eight positions.
              </p>
            </div>
            <figure className="clr-gazes clr-reveal">
              <div aria-hidden="true">
                {["↖", "↑", "↗", "←", "•", "→", "↙", "↓", "↘"].map((dir) => (
                  <span key={dir}>{dir}</span>
                ))}
              </div>
              <figcaption>
                Nine positions of gaze. The camera prompts a retake when the eye
                or light reflex is unclear.
              </figcaption>
            </figure>
          </div>
        </section>
        <div className="clr-shell clr-story">
          <section className="clr-measure">
            <p className="clr-kicker">Measurement</p>
            <h2>Where does alignment change?</h2>
            <p className="clr-lead">
              For each readable gaze, the software compares the corneal light
              reflex with the centre of the iris. It reports the estimated
              deviation in prism dioptres and degrees, alongside its
              uncertainty.
            </p>
            <p className="clr-purpose">
              A change in side gaze gives the clinician a movement to examine.
              For example, the lateral rectus turns the eye outward. Explore its
              action and nerve supply below.
            </p>
          </section>
          <section id="explorer" className="clr-explorer">
            <p className="clr-kicker">Eye Explorer</p>
            <div aria-live="polite">
              <h2>{muscle.name}</h2>
              <p className="clr-nerve">
                {nerves[muscle.nerve]} nerve · CN {muscle.nerve}
              </p>
              <p>{muscle.actions}</p>
            </div>
            <div
              className="clr-muscles"
              role="group"
              aria-label="Select an eye muscle"
            >
              {muscles.map((m, i) => (
                <button
                  key={m.name}
                  aria-pressed={i === selected}
                  onClick={() => setSelected(i)}
                >
                  {m.name}
                </button>
              ))}
            </div>
          </section>
          <div className="clr-atlas" ref={atlas}>
            <div className="clr-atlas-actions">
              <button
                type="button"
                className="clr-view"
                aria-pressed={rotate}
                aria-controls="landing-eye-stage"
                onClick={() => setRotate(!rotate)}
              >
                {rotate ? "View atlas plate" : "Rotate in 3D"}
              </button>
              {rotate && <span>Drag to rotate</span>}
            </div>
            <figure>
              <div className="clr-plate" id="landing-eye-stage">
                {rotate ? (
                  <Orbit index={selected} onPick={setSelected} />
                ) : (
                  <Image
                    key={selected}
                    src={"/eye-atlas/" + plates[selected] + ".jpg"}
                    alt={
                      muscle.name +
                      " highlighted in blue, with its motor nerve in gold."
                    }
                    fill
                    sizes="(max-width: 680px) calc(100vw - 40px), (max-width: 900px) 640px, (max-width: 1400px) 50vw, 660px"
                    loading="lazy"
                    unoptimized
                  />
                )}
              </div>
              <figcaption>
                <span>
                  Right orbit <b>/</b> {muscle.view}{" "}
                  {rotate ? "preset" : "view"}
                </span>
                <span>Illustration</span>
              </figcaption>
            </figure>
            <Link className="clr-link" href="/eye-explorer">
              Open 3D atlas and palsy playback <ArrowRight />
            </Link>
          </div>
        </div>
        <section className="clr-section" id="report">
          <div className="clr-shell clr-report">
            <div>
              <p className="clr-kicker">The referral</p>
              <h2>The next clinician can see what changed.</h2>
              <p className="clr-lead">
                The referral now carries the photographs, the measurements the
                camera could support, and the positions that need another
                attempt. The clinician can compare those findings with a prism
                cover exam.
              </p>
              <Link href="/gaze" className="clr-button clr-report-cta">
                Start a nine-gaze report <ArrowRight />
              </Link>
            </div>
            <figure className="clr-paper clr-reveal">
              <figcaption>
                <span className="clr-kicker">Illustrative report</span>
                <h3>Nine-gaze examination</h3>
                <p>Synthetic example · Examiner’s view</p>
              </figcaption>
              <Image
                src="/referral-example.webp"
                width={1161}
                height={612}
                alt="Synthetic report grid showing which gaze positions produced a measurement and which require a retake."
              />
              <p>
                Only the straight-ahead reading was measurable in this example.
                The other views need a retake.
              </p>
            </figure>
          </div>
        </section>
        <section className="clr-section" id="features">
          <div className="clr-shell">
            <p className="clr-kicker">Examination tools</p>
            <h2>Inside the examination</h2>
            <div className="clr-features">
              {capabilities.map(([title, body]) => (
                <details key={title}>
                  <summary>{title}</summary>
                  <p>{body}</p>
                </details>
              ))}
            </div>
            <InstallApp />
            <div className="clr-routes">
              {routes.map(([href, title, body]) => (
                <Link href={href} key={href}>
                  <h3>
                    {title} <ArrowRight />
                  </h3>
                  <p>{body}</p>
                </Link>
              ))}
            </div>
            <details className="clr-batch">
              <summary>Bulk photo pre-screening</summary>
              <div>
                <BatchScreening />
              </div>
            </details>
          </div>
        </section>
      </main>
      <SiteFooter showDevLink />
    </div>
  );
}
