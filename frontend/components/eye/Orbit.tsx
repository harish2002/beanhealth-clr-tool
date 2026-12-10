"use client";
import Image from "next/image";
import { useEffect, useRef, useState } from "react";
import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { muscles, plates } from "./anatomy";
import styles from "./Orbit.module.css";

const v = (p: number[]) => new T.Vector3(...(p as [number, number, number]));
const center = new T.Vector3(0, 0, -0.75);
function tissue(curve: T.CatmullRomCurve3, index: number, active: boolean) {
  const pos: number[] = [],
    colors: number[] = [],
    uv: number[] = [],
    indices: number[] = [];
  const steps = 84,
    sides = 64;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps,
      p = curve.getPointAt(t),
      tangent = curve.getTangentAt(t);
    const radial = new T.Vector3(p.x, p.y, 0).normalize();
    const wide = new T.Vector3().crossVectors(radial, tangent).normalize();
    const thin = new T.Vector3().crossVectors(tangent, wide).normalize();
    const tendon = t > (index === 4 ? 0.57 : 0.84);
    const width =
      index === 4 && tendon
        ? 0.047
        : 0.08 + 0.21 * Math.sin(Math.PI * t * 0.86);
    for (let j = 0; j <= sides; j++) {
      const a = (2 * Math.PI * j) / sides;
      const point = p
        .clone()
        .addScaledVector(wide, width * Math.cos(a))
        .addScaledVector(
          thin,
          (0.018 + 0.055 * Math.sin(Math.PI * t)) * Math.sin(a),
        );
      // Fan the distal rectus tendon over the scleral curvature and blend its edge into the globe.
      if (index < 4 && t > 0.62) {
        const surface = point
          .clone()
          .normalize()
          .multiplyScalar(
            1 +
              0.048 * (1 - T.MathUtils.smoothstep(t, 0.75, 1)) +
              0.009 * Math.sin(a),
          );
        point.lerp(surface, T.MathUtils.smoothstep(t, 0.62, 0.94));
      }
      pos.push(...point.toArray());
      uv.push(t, j / sides);
      const shade =
        0.86 +
        0.08 * Math.cos(19 * a + 0.7 * Math.sin(4 * t)) +
        0.06 * Math.cos(8 * a);
      colors.push(
        ...new T.Color(active ? 0x3e5dd4 : 0xe9a399)
          .lerp(
            new T.Color(0xf3e2d6),
            Math.max(
              1 - T.MathUtils.smoothstep(t, 0, 0.16),
              T.MathUtils.smoothstep(
                t,
                index === 4 ? 0.49 : 0.74,
                index === 4 ? 0.61 : 0.91,
              ),
            ),
          )
          .multiplyScalar(shade)
          .toArray(),
      );
      if (i && j) {
        const b = i * (sides + 1) + j;
        indices.push(b - 1, b - sides - 2, b, b, b - sides - 2, b - sides - 1);
      }
    }
  }
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.Float32BufferAttribute(pos, 3));
  g.setAttribute("color", new T.Float32BufferAttribute(colors, 3));
  g.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
  g.setIndex(indices);
  g.computeVertexNormals();
  return g;
}
export default function Orbit({
  index,
  onPick,
}: {
  index: number;
  onPick: (i: number) => void;
}) {
  const host = useRef<HTMLDivElement>(null),
    selected = useRef(index),
    choose = useRef(onPick);
  const focus = useRef<(i: number) => void>();
  const [lost, setLost] = useState(false);
  useEffect(() => {
    selected.current = index;
    choose.current = onPick;
    focus.current?.(index);
  }, [index, onPick]);
  useEffect(() => {
    const el = host.current!;
    let renderer: T.WebGLRenderer;
    try {
      renderer = new T.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      setLost(true);
      return;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    el.appendChild(renderer.domElement);
    const scene = new T.Scene(),
      cam = new T.PerspectiveCamera(34, 1, 0.1, 40);
    const controls = new OrbitControls(cam, renderer.domElement);
    controls.target.copy(center);
    controls.enablePan = false;
    controls.enableZoom = false;
    controls.rotateSpeed = 0.65;
    const light = new T.DirectionalLight(0xffffff, 2.4);
    light.position.set(-3, 5, 6);
    scene.add(light, new T.HemisphereLight(0xffffff, 0xcfc6be, 2));
    function ball(radius: number, color: number, z: number, scale: number[]) {
      const m = new T.Mesh(
        new T.SphereGeometry(radius, 72, 48),
        new T.MeshStandardMaterial({ color, roughness: 0.38 }),
      );
      m.scale.copy(v(scale));
      m.position.z = z;
      scene.add(m);
      return m;
    }
    const loader = new T.TextureLoader();
    function texture(name: string) {
      const map = loader.load("/eye-atlas/" + name + ".jpg");
      map.colorSpace = T.SRGBColorSpace;
      map.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      return map;
    }
    const sclera = texture("sclera"),
      muscle = texture("muscle"),
      iris = texture("iris");
    const globe = ball(1, 0xffffff, 0, [1, 1, 1]);
    globe.material.map = sclera;
    globe.material.roughness = 0.45;
    // A projecting corneal cap allows the iris to foreshorten in side view.
    const cap = new T.SphereGeometry(1.026, 96, 32, 0, Math.PI * 2, 0, 0.46);
    cap.rotateX(Math.PI / 2);
    const position = cap.getAttribute("position"),
      uv = cap.getAttribute("uv");
    for (let i = 0; i < position.count; i++)
      uv.setXY(i, 0.5 + position.getX(i) / 0.94, 0.5 + position.getY(i) / 0.94);
    scene.add(
      new T.Mesh(
        cap,
        new T.MeshStandardMaterial({ map: iris, roughness: 0.15 }),
      ),
    );
    const annulus = new T.Mesh(
      new T.TorusGeometry(0.245, 0.061, 20, 64),
      new T.MeshStandardMaterial({ color: 0xe3d3be }),
    );
    annulus.position.z = -2.65;
    scene.add(annulus);
    const optic = new T.CatmullRomCurve3([
      new T.Vector3(0.14, 0, -0.94),
      new T.Vector3(0.06, -0.06, -1.65),
      new T.Vector3(0.14, 0.02, -2.24),
      new T.Vector3(0, 0, -2.72),
    ]);
    scene.add(
      new T.Mesh(
        new T.TubeGeometry(optic, 36, 0.104, 20, false),
        new T.MeshStandardMaterial({ color: 0xe8dbc2, roughness: 0.75 }),
      ),
    );
    const bodies: T.Mesh<T.BufferGeometry, T.MeshStandardMaterial>[] = [];
    const fibers: T.Group[] = [];
    const palettes: T.BufferAttribute[][] = [];
    muscles.forEach((m, i) => {
      const path = new T.CatmullRomCurve3(m.path.map(v));
      const geo = tissue(path, i, false),
        selectedGeo = tissue(path, i, true);
      palettes.push([
        geo.getAttribute("color") as T.BufferAttribute,
        selectedGeo.getAttribute("color") as T.BufferAttribute,
      ]);
      selectedGeo.dispose();
      const body = new T.Mesh(
        geo,
        new T.MeshStandardMaterial({
          vertexColors: true,
          bumpMap: muscle,
          bumpScale: 0.018,

          side: T.DoubleSide,
          roughness: 0.66,
        }),
      );
      bodies.push(body);
      scene.add(body);
      const group = new T.Group(),
        end = v(m.entry);
      const bend = end.clone().multiplyScalar(0.55);
      bend.z = -1.65;
      bend.y -= 0.12;
      const route = new T.CatmullRomCurve3([
        new T.Vector3(0.08, 0.06, -2.73),
        bend.clone().add(new T.Vector3(0, 0.045, -0.35)),
        bend,
        end,
      ]);
      // Draw the selected deep motor branch through the muscle as an atlas overlay.
      const branch = new T.Mesh(
        new T.TubeGeometry(route, 48, 0.019, 10, false),
        new T.MeshStandardMaterial({
          color: 0xe8a119,
          emissive: 0x493006,
          depthTest: false,
        }),
      );
      branch.renderOrder = 2;
      group.add(branch);
      // Short terminal twigs indicate the motor entry without covering the muscle belly.
      const side = v([-end.y, end.x, 0]).normalize();
      for (const sign of [-1, 1]) {
        const tip = end.clone().addScaledVector(side, 0.085 * sign);
        tip.z += 0.14;
        const fork = new T.CatmullRomCurve3([
          route.getPoint(0.94),
          end.clone().lerp(tip, 0.5),
          tip,
        ]);
        const twig = new T.Mesh(
          new T.TubeGeometry(fork, 12, 0.009, 8, false),
          branch.material.clone(),
        );
        twig.renderOrder = 2;
        group.add(twig);
      }
      fibers.push(group);
      scene.add(group);
    });
    const pulley = new T.Mesh(
      new T.TorusGeometry(0.1, 0.034, 12, 30),
      new T.MeshStandardMaterial({ color: 0xe2cfad }),
    );
    pulley.position.set(0.89, 0.93, 0.57);
    scene.add(pulley);
    // Fit the full model inside the limiting dimension at any orbit angle.
    const vertex = new T.Vector3();
    let radiusSquared = 0;
    scene.updateMatrixWorld(true);
    scene.traverse((object) => {
      if (!(object instanceof T.Mesh)) return;
      const points = object.geometry.getAttribute("position");
      for (let i = 0; i < points.count; i++) {
        vertex.fromBufferAttribute(points, i).applyMatrix4(object.matrixWorld);
        radiusSquared = Math.max(
          radiusSquared,
          vertex.distanceToSquared(center),
        );
      }
    });
    const paddedRadius = Math.sqrt(radiusSquared) * 1.12;
    let distance = 1;
    let goal: T.Vector3 | null = null;
    const orient = (i: number) => {
      bodies.forEach((b, j) => {
        b.geometry.setAttribute("color", palettes[j][j === i ? 1 : 0]);
        fibers[j].visible = j === i;
      });
      goal = v(muscles[i].camera)
        .add(new T.Vector3(0, 0, 0.75))
        .normalize();
    };
    focus.current = orient;
    orient(selected.current);
    cam.position.copy(goal!).add(center);
    controls.update();
    controls.addEventListener("start", () => {
      goal = null;
    });
    let sx = 0,
      sy = 0;
    const down = (e: PointerEvent) => {
      sx = e.clientX;
      sy = e.clientY;
    };
    const up = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - sx, e.clientY - sy) > 5) return;
      const box = el.getBoundingClientRect(),
        ray = new T.Raycaster();
      ray.setFromCamera(
        new T.Vector2(
          (2 * (e.clientX - box.left)) / box.width - 1,
          1 - (2 * (e.clientY - box.top)) / box.height,
        ),
        cam,
      );
      const hit = ray.intersectObjects(scene.children, false)[0];
      const idx = bodies.indexOf(hit?.object as (typeof bodies)[number]);
      if (idx >= 0) choose.current(idx);
    };
    el.addEventListener("pointerdown", down);
    el.addEventListener("pointerup", up);
    function fitCamera() {
      const { clientWidth: width, clientHeight: height } = el;
      if (!width || !height) return;
      cam.aspect = width / height;
      const verticalHalfAngle = T.MathUtils.degToRad(cam.fov / 2);
      const horizontalHalfAngle = Math.atan(
        Math.tan(verticalHalfAngle) * cam.aspect,
      );
      distance =
        paddedRadius /
        Math.sin(Math.min(verticalHalfAngle, horizontalHalfAngle));
      cam.position.sub(center).setLength(distance).add(center);
      cam.updateProjectionMatrix();
      // The host owns the layout. Resize only the drawing buffer.
      renderer.setSize(width, height, false);
    }
    fitCamera();
    const resize = new ResizeObserver(fitCamera);
    resize.observe(el);
    let frame = 0;
    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    function draw() {
      if (goal) {
        const dir = cam.position.clone().sub(center).normalize(),
          target = goal;
        const rot = new T.Quaternion().setFromUnitVectors(dir, target);
        dir.applyQuaternion(
          new T.Quaternion().slerp(rot, reduced.matches ? 1 : 0.095),
        );
        cam.position.copy(dir).multiplyScalar(distance).add(center);
        if (dir.distanceToSquared(target) < 0.00001) goal = null;
      }
      controls.update();
      renderer.render(scene, cam);
      frame = requestAnimationFrame(draw);
    }
    draw();
    return () => {
      cancelAnimationFrame(frame);
      focus.current = undefined;
      resize.disconnect();
      controls.dispose();
      el.removeEventListener("pointerdown", down);
      el.removeEventListener("pointerup", up);
      scene.traverse((obj) => {
        if (obj instanceof T.Mesh || obj instanceof T.Line) {
          obj.geometry.dispose();
          obj.material.dispose();
        }
      });
      [sclera, muscle, iris].forEach((map) => map.dispose());
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, []);
  return (
    <div
      ref={host}
      className={`orbit-canvas ${styles.host}`}
      role="group"
      aria-label={muscles[index].name + " in the right orbit"}
    >
      {lost && (
        <>
          <Image
            fill
            unoptimized
            src={"/eye-atlas/" + plates[index] + ".jpg"}
            alt={muscles[index].name + " highlighted in the atlas"}
          />
          <p className={styles.fallback} role="status">
            3D is unavailable. Showing the atlas illustration.
          </p>
        </>
      )}
    </div>
  );
}
