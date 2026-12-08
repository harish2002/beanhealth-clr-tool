"use client";
import { useEffect, useRef, useState } from "react";
import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { muscles } from "./anatomy";

const v = (p: number[]) => new T.Vector3(...(p as [number, number, number]));
const center = new T.Vector3(0, 0, -0.75);
function tissue(curve: T.CatmullRomCurve3, index: number) {
  const pos: number[] = [],
    colors: number[] = [],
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
        : 0.065 + 0.15 * Math.sin(Math.PI * t * 0.86);
    for (let j = 0; j <= sides; j++) {
      const a = (2 * Math.PI * j) / sides;
      pos.push(
        ...p
          .clone()
          .addScaledVector(wide, width * Math.cos(a))
          .addScaledVector(thin, 0.055 * Math.sin(a))
          .toArray(),
      );
      const shade =
        0.86 +
        0.08 * Math.cos(19 * a + 0.7 * Math.sin(4 * t)) +
        0.06 * Math.cos(8 * a);
      colors.push(
        ...new T.Color(tendon ? 0xf6e8d7 : 0xffffff)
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
    ball(1, 0xfbf5e9, 0, [1, 1, 1]);
    ball(0.42, 0x344e50, 0.91, [1, 1, 0.26]);
    // Radial iris fibres follow the curved anterior surface.
    for (let i = 0; i < 150; i++) {
      const a = i * 2.39996,
        r = 0.37 + 0.032 * Math.sin(i * 1.19);
      const pts = [0.16, 0.25, r].map(
        (s, k) =>
          new T.Vector3(
            s * Math.cos(a + 0.014 * k),
            s * Math.sin(a + 0.014 * k),
            0.915 + 0.11 * Math.sqrt(1 - (s / 0.42) ** 2),
          ),
      );
      scene.add(
        new T.Line(
          new T.BufferGeometry().setFromPoints(pts),
          new T.LineBasicMaterial({ color: i % 3 ? 0x809690 : 0x736e51 }),
        ),
      );
    }
    ball(0.164, 0x111722, 1.019, [1, 1, 0.15]);
    const glint = ball(0.041, 0xffffff, 1.036, [1, 0.72, 0.3]);
    glint.position.setX(-0.08);
    glint.position.y = 0.08;
    const bodies: T.Mesh<T.BufferGeometry, T.MeshStandardMaterial>[] = [];
    const fibers: T.Group[] = [];
    muscles.forEach((m, i) => {
      const path = new T.CatmullRomCurve3(m.path.map(v));
      const body = new T.Mesh(
        tissue(path, i),
        new T.MeshStandardMaterial({
          vertexColors: true,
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
      const route = new T.CatmullRomCurve3([
        new T.Vector3(0.08, 0.06, -2.73),
        bend,
        end,
      ]);
      // Draw the selected deep motor branch through the muscle as an atlas overlay.
      const branch = new T.Mesh(
        new T.TubeGeometry(route, 48, 0.03, 10, false),
        new T.MeshStandardMaterial({
          color: 0xe8a119,
          emissive: 0x493006,
          depthTest: false,
        }),
      );
      branch.renderOrder = 2;
      group.add(branch);
      // Surface marker locates the motor entry even when the nerve runs deep.
      const marker = new T.Mesh(
        new T.SphereGeometry(0.073, 20, 16),
        new T.MeshStandardMaterial({ color: 0xffbf36, depthTest: false }),
      );
      marker.renderOrder = 3;
      marker.position.copy(end);
      group.add(marker);
      fibers.push(group);
      scene.add(group);
    });
    const pulley = new T.Mesh(
      new T.TorusGeometry(0.1, 0.034, 12, 30),
      new T.MeshStandardMaterial({ color: 0xe2cfad }),
    );
    pulley.position.set(0.89, 0.93, 0.57);
    scene.add(pulley);
    let goal: T.Vector3 | null = null;
    const orient = (i: number) => {
      bodies.forEach((b, j) => {
        b.material.color.set(j === i ? 0x315acd : 0xca9189);
        fibers[j].visible = j === i;
      });
      goal = v(muscles[i].camera).normalize().multiplyScalar(6.4).add(center);
    };
    focus.current = orient;
    orient(selected.current);
    cam.position.copy(goal!);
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
    const resize = new ResizeObserver(() => {
      cam.aspect = el.clientWidth / el.clientHeight;
      cam.updateProjectionMatrix();
      renderer.setSize(el.clientWidth, el.clientHeight);
    });
    resize.observe(el);
    let frame = 0;
    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    function draw() {
      if (goal) {
        const dir = cam.position.clone().sub(center).normalize(),
          target = goal.clone().sub(center).normalize();
        const rot = new T.Quaternion().setFromUnitVectors(dir, target);
        dir.applyQuaternion(
          new T.Quaternion().slerp(rot, reduced.matches ? 1 : 0.095),
        );
        cam.position.copy(dir.multiplyScalar(6.4).add(center));
        if (cam.position.distanceTo(goal) < 0.008) goal = null;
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
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, []);
  return (
    <div
      ref={host}
      className="orbit-canvas"
      aria-label={muscles[index].name + " in the right orbit. Drag to rotate."}
    >
      {lost && (
        <p>
          3D rendering requires WebGL. Select a muscle to explore its action and
          motor supply below.
        </p>
      )}
    </div>
  );
}
