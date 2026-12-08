"use client";
import { useEffect, useRef, useState } from "react";
import type { Nerve } from "./anatomy";

// Coordinates in the face plate's 620-unit reference frame. Each mask follows
// the inner lid margin so that the iris disappears behind the lids in gaze.
const apertures = [
  aperture(
    145,
    123,
    "M72 127 C89 99 121 90 145 95 C176 95 198 114 215 136 C187 151 139 158 106 149 Q83 143 72 127Z",
  ),
  aperture(
    478,
    123,
    "M404 136 C422 112 444 95 477 95 C509 92 535 108 548 126 C534 149 493 155 462 152 Q421 149 404 136Z",
  ),
];
function aperture(cx: number, cy: number, path: string) {
  return { cx, cy, path };
}
type Offset = readonly number[];
export default function PlaybackEyes({
  nerve,
  right,
  left,
}: {
  nerve: Nerve;
  right: Offset;
  left: Offset;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [images, setImages] = useState<HTMLImageElement[] | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    let active = true;
    Promise.all(
      ["face", "iris"].map(
        (name) =>
          new Promise<HTMLImageElement>((resolve, reject) => {
            const image = new window.Image();
            image.onload = () => resolve(image);
            image.onerror = reject;
            image.src = "/eye-atlas/" + name + ".jpg";
          }),
      ),
    )
      .then((loaded) => {
        if (active) setImages(loaded);
      })
      .catch(() => {
        if (active) setError(true);
      });
    return () => {
      active = false;
    };
  }, []);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx || !images) return;
    const [face, iris] = images,
      w = 620,
      h = w / 3;
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.drawImage(face, 0, 0, w, h);
    apertures.forEach(({ cx, cy, path }, i) => {
      const [dx, dy] = i === 0 ? right : left;
      const x = cx + 1.48 * dx,
        y = cy + dy;
      ctx.save();
      ctx.clip(new Path2D(path));
      ctx.beginPath();
      ctx.ellipse(x, y, 35 - Math.abs(dx) * 0.12, 35, 0, 0, Math.PI * 2);
      ctx.clip();
      ctx.drawImage(
        iris,
        8,
        8,
        496,
        496,
        x - 35 + Math.abs(dx) * 0.12,
        y - 35,
        70 - Math.abs(dx) * 0.24,
        70,
      );
      const shade = ctx.createLinearGradient(0, 94, 0, 145);
      shade.addColorStop(0, "rgba(26,14,10,.41)");
      shade.addColorStop(0.65, "rgba(30,20,16,0)");
      ctx.fillStyle = shade;
      ctx.fillRect(x - 36, y - 36, 72, 72);
      ctx.restore();
    });
    if (nerve === "III") {
      // Stretch the photographed upper lid from its crease, keeping both canthi fixed.
      const scale = face.width / w;
      for (let x = 74; x < 215; x += 0.5) {
        const u = (x - 74) / 141,
          arch = Math.sin(Math.PI * u);
        const margin = 126 + 10 * u - 35 * arch;
        const crease = margin - 24 * arch;
        const height = margin - crease;
        if (height < 0.1) continue;
        ctx.drawImage(
          face,
          x * scale,
          crease * scale,
          0.5 * scale,
          height * scale,
          x,
          crease,
          0.52,
          height + 21 * arch,
        );
      }
    }
  }, [images, nerve, right, left]);
  return (
    <figure className="playback-figure">
      <figcaption>Anterior view · patient facing you</figcaption>
      {error ? (
        <p>Eye illustration could not load. Reload the page to retry.</p>
      ) : (
        <canvas
          width={1240}
          height={414}
          ref={canvas}
          role="img"
          aria-label={"Animated right CN " + nerve + " palsy and fellow eye"}
        />
      )}
      <div className="eye-sides">
        <span>Right · affected</span>
        <span>Left · fellow</span>
      </div>
    </figure>
  );
}
