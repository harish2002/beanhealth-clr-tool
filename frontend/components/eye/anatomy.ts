export const nerves = {
  III: "Oculomotor",
  IV: "Trochlear",
  VI: "Abducens",
} as const;
export type Nerve = keyof typeof nerves;
export const nerveIds = Object.keys(nerves) as Nerve[];
type Point = [number, number, number];
interface Muscle {
  name: string;
  nerve: Nerve;
  division?: string;
  actions: string;
  view: string;
  camera: Point;
  path: Point[];
  entry: Point;
}
// Right orbit, with +X nasal, +Y superior and +Z anterior. Units are globe radii.
function rectus(x: number, y: number): Point[] {
  return [
    [x * 0.24, y * 0.24, -2.65],
    [x * 0.58, y * 0.58, -1.72],
    [x * 0.94, y * 0.94, -0.75],
    [x * 1.035, y * 1.035, -0.12],
    [x * 0.99, y * 0.99, 0.34],
    [x * 0.9, y * 0.9, 0.52],
  ];
}
export const muscles: Muscle[] = [
  {
    name: "Lateral rectus",
    nerve: "VI",
    actions: "Turns the eye outward (abduction).",
    view: "Lateral",
    camera: [-4, 0.3, 1.5],
    path: rectus(-1, 0),
    entry: [-0.81, 0.02, -1.12],
  },
  {
    name: "Medial rectus",
    nerve: "III",
    division: "Inferior division",
    actions: "Turns the eye toward the nose (adduction).",
    view: "Medial",
    camera: [4, 0.3, 1.5],
    path: rectus(1, 0),
    entry: [0.81, -0.02, -1.12],
  },
  {
    name: "Superior rectus",
    nerve: "III",
    division: "Superior division",
    actions: "Elevates, intorts and adducts the eye.",
    view: "Superior",
    camera: [0.05, 4, 1.25],
    path: rectus(0, 1),
    entry: [0.02, 0.81, -1.12],
  },
  {
    name: "Inferior rectus",
    nerve: "III",
    division: "Inferior division",
    actions: "Depresses, extorts and adducts the eye.",
    view: "Inferior",
    camera: [0.05, -4, 1.25],
    path: rectus(0, -1),
    entry: [0.03, -0.81, -1.12],
  },
  {
    name: "Superior oblique",
    nerve: "IV",
    actions:
      "Intorts, depresses and abducts the eye. Its tendon changes direction at the trochlea.",
    view: "Superomedial",
    camera: [2.1, 3.4, 1.6],
    path: [
      [0.22, 0.34, -2.55],
      [0.62, 0.76, -1.45],
      [0.81, 0.87, -0.25],
      [0.89, 0.93, 0.58],
      [0.67, 0.92, 0.43],
      [0.18, 1.04, 0.04],
      [-0.49, 0.85, -0.37],
    ],
    entry: [0.64, 0.79, -1.3],
  },
  {
    name: "Inferior oblique",
    nerve: "III",
    division: "Inferior division",
    actions:
      "Extorts, elevates and abducts the eye. It curves beneath the globe from the nasal orbital floor.",
    view: "Inferolateral",
    camera: [-1.8, -3.4, 1.6],
    path: [
      [0.83, -0.78, 0.65],
      [0.48, -0.94, 0.4],
      [0.01, -1.08, 0.08],
      [-0.52, -0.89, -0.18],
      [-0.84, -0.48, -0.38],
    ],
    entry: [0.01, -1.08, 0.08],
  },
];

export const plates = ["lateral", "medial", "superior", "inferior", "superior-oblique", "inferior-oblique"] as const;
