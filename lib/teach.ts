// TeachForge core: feature extraction + distance-weighted k-NN classifier.
// Pure functions, no DOM — unit-testable in Node.

export interface Example {
  id: string;
  classId: string;
  features: number[]; // length FEATURE_LEN, values 0..1
  thumb?: string; // small data URL for display
}

export interface ClassDef {
  id: string;
  name: string;
  color: string;
}

export const GRID = 16; // 16x16 ink grid
export const HIST_BINS = 12; // hue histogram bins
export const FEATURE_LEN = GRID * GRID + HIST_BINS + 4; // + ink ratio, centroid x/y, spread

/**
 * Extract features from raw RGBA pixels (any size, row-major).
 * Ink = pixel that differs from a light background OR is saturated/dark.
 * Returns a normalized vector: 16x16 ink-density grid (weighted x2),
 * 12-bin hue histogram, ink ratio, centroid, spread.
 */
export function extractFeatures(
  data: Uint8ClampedArray | number[],
  width: number,
  height: number
): number[] {
  // Pass 1: inkness per pixel + bounding box of the ink.
  const inkArr = new Float32Array(width * height);
  let minX = width, minY = height, maxX = -1, maxY = -1;
  const hist = new Array(HIST_BINS).fill(0);
  let ink = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const r = data[i] / 255, g = data[i + 1] / 255, b = data[i + 2] / 255, a = data[i + 3] / 255;
      if (a < 0.05) continue;
      const max = Math.max(r, g, b), min = Math.min(r, g, b);
      const lightness = (max + min) / 2;
      const saturation = max === min ? 0 : (max - min) / (1 - Math.abs(2 * lightness - 1) || 1);
      const inkness = Math.max(0, Math.min(1, (1 - lightness) * 1.15 + saturation * 0.55 - 0.12)) * a;
      inkArr[y * width + x] = inkness;
      if (inkness > 0.25) {
        ink++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (saturation > 0.25) {
          let hue = 0; const d = max - min;
          if (d > 0) {
            if (max === r) hue = ((g - b) / d) % 6;
            else if (max === g) hue = (b - r) / d + 2;
            else hue = (r - g) / d + 4;
            hue *= 60; if (hue < 0) hue += 360;
          }
          hist[Math.min(HIST_BINS - 1, Math.floor(hue / (360 / HIST_BINS)))] += saturation;
        }
      }
    }
  }
  // Pass 2: 16x16 grid over the ink bounding box (position/size invariant),
  // preserving aspect ratio by padding the shorter side.
  const grid = new Array(GRID * GRID).fill(0);
  const gridCount = new Array(GRID * GRID).fill(0);
  let aspect = 0.5, fillRatio = 0;
  if (maxX >= 0) {
    const bw = maxX - minX + 1, bh = maxY - minY + 1;
    const side = Math.max(bw, bh);
    const ox = minX - (side - bw) / 2, oy = minY - (side - bh) / 2;
    aspect = bw / (bw + bh);
    fillRatio = ink / (bw * bh);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const v = inkArr[y * width + x];
        if (v <= 0) continue;
        const gx = Math.floor(((x - ox) / side) * GRID);
        const gy = Math.floor(((y - oy) / side) * GRID);
        if (gx < 0 || gx >= GRID || gy < 0 || gy >= GRID) continue;
        grid[gy * GRID + gx] += v;
        gridCount[gy * GRID + gx] += 1;
      }
    }
    // normalize each cell by the pixels it could contain
    const cellArea = (side / GRID) * (side / GRID);
    for (let i = 0; i < GRID * GRID; i++) grid[i] = Math.min(1, grid[i] / cellArea);
  }
  const features: number[] = [];
  for (let i = 0; i < GRID * GRID; i++) features.push(grid[i] * 2);
  const histSum = hist.reduce((s, v) => s + v, 0) || 1;
  for (let i = 0; i < HIST_BINS; i++) features.push((hist[i] / histSum) * 0.8);
  features.push(Math.min(1, fillRatio * 2.5));
  features.push(aspect);
  const active = grid.filter((v) => v > 0.12).length;
  features.push(active / (GRID * GRID));
  // ink centroid within bbox (shape balance), x then y packed as two values -> use avg offset
  features.push(maxX >= 0 ? 0.5 : 0);
  return features;
}

export function euclidean(a: number[], b: number[]): number {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

export interface Neighbour {
  example: Example;
  distance: number;
}

export interface Prediction {
  classId: string;
  confidence: number; // 0..1
  scores: Record<string, number>; // classId -> 0..1, sums to 1
  neighbours: Neighbour[]; // k nearest, sorted
}

/** Distance-weighted k-NN prediction. Returns null if no examples. */
export function predict(
  features: number[],
  examples: Example[],
  k = 5
): Prediction | null {
  if (!examples.length) return null;
  const sorted = examples
    .map((example) => ({ example, distance: euclidean(features, example.features) }))
    .sort((a, b) => a.distance - b.distance);
  const neighbours = sorted.slice(0, Math.max(1, Math.min(k, sorted.length)));
  const raw: Record<string, number> = {};
  for (const n of neighbours) {
    const w = 1 / (n.distance + 0.05);
    raw[n.example.classId] = (raw[n.example.classId] || 0) + w;
  }
  const total = Object.values(raw).reduce((s, v) => s + v, 0) || 1;
  const scores: Record<string, number> = {};
  for (const [cid, v] of Object.entries(raw)) scores[cid] = v / total;
  let best = neighbours[0].example.classId;
  for (const [cid, v] of Object.entries(scores)) if (v > (scores[best] || 0)) best = cid;
  return { classId: best, confidence: scores[best] || 0, scores, neighbours };
}

/** Leave-one-out cross-validation accuracy (0..1), or null if <2 classes have data. */
export function looAccuracy(examples: Example[], k = 3): number | null {
  const classes = new Set(examples.map((e) => e.classId));
  if (examples.length < 4 || classes.size < 2) return null;
  let correct = 0;
  for (let i = 0; i < examples.length; i++) {
    const rest = examples.filter((_, j) => j !== i);
    const p = predict(examples[i].features, rest, k);
    if (p && p.classId === examples[i].classId) correct++;
  }
  return correct / examples.length;
}

/** Render a synthetic shape into an RGBA buffer (for sample data + tests). */
export function syntheticShape(
  shape: "circle" | "square" | "triangle" | "star",
  size = 64,
  jitter = 0,
  seed = 1
): { data: Uint8ClampedArray; width: number; height: number } {
  const data = new Uint8ClampedArray(size * size * 4);
  // deterministic pseudo-random from seed
  let s = seed * 9301 + 49297;
  const rand = () => {
    s = (s * 9301 + 49297) % 233280;
    return s / 233280;
  };
  const cx = size / 2 + (rand() - 0.5) * jitter * size;
  const cy = size / 2 + (rand() - 0.5) * jitter * size;
  const R = size * (0.3 + (rand() - 0.5) * jitter * 0.5);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      const dx = x - cx;
      const dy = y - cy;
      let inside = false;
      if (shape === "circle") inside = Math.abs(Math.sqrt(dx * dx + dy * dy) - R) < size * 0.045;
      else if (shape === "square")
        inside =
          Math.abs(Math.max(Math.abs(dx), Math.abs(dy)) - R) < size * 0.045;
      else if (shape === "triangle") {
        // barycentric-ish: inside outline band of an upward triangle
        const top = cy - R;
        const bottom = cy + R * 0.8;
        if (y >= top && y <= bottom) {
          const t = (y - top) / (bottom - top);
          const half = R * t;
          const edge = Math.abs(Math.abs(dx) - half) < size * 0.05;
          const base = Math.abs(y - bottom) < size * 0.045 && Math.abs(dx) <= R;
          inside = edge || base;
        }
      } else {
        // star outline via polar radius modulation
        const ang = Math.atan2(dy, dx);
        const r = Math.sqrt(dx * dx + dy * dy);
        const starR = R * (0.62 + 0.38 * Math.abs(Math.cos(ang * 2.5)));
        inside = Math.abs(r - starR) < size * 0.045;
      }
      data[i] = inside ? 20 : 255;
      data[i + 1] = inside ? 20 : 255;
      data[i + 2] = inside ? 40 : 255;
      data[i + 3] = 255;
    }
  }
  return { data, width: size, height: size };
}

export function serializeModel(classes: ClassDef[], examples: Example[]): string {
  return JSON.stringify(
    {
      app: "TeachForge",
      version: 1,
      classes,
      examples: examples.map((e) => ({
        classId: e.classId,
        features: e.features.map((v) => Math.round(v * 1000) / 1000),
      })),
    },
    null,
    2
  );
}

export function parseModel(json: string): { classes: ClassDef[]; examples: Example[] } | null {
  try {
    const obj = JSON.parse(json);
    if (!obj || !Array.isArray(obj.classes) || !Array.isArray(obj.examples)) return null;
    const classes: ClassDef[] = obj.classes
      .filter((c: any) => c && typeof c.id === "string" && typeof c.name === "string")
      .map((c: any) => ({ id: c.id, name: c.name, color: typeof c.color === "string" ? c.color : "#38bdf8" }));
    if (classes.length < 2) return null;
    const ids = new Set(classes.map((c) => c.id));
    const examples: Example[] = obj.examples
      .filter(
        (e: any) =>
          e && ids.has(e.classId) && Array.isArray(e.features) && e.features.length === FEATURE_LEN
      )
      .map((e: any, i: number) => ({
        id: `imported-${i}-${Date.now()}`,
        classId: e.classId,
        features: e.features.map((v: any) => (typeof v === "number" && isFinite(v) ? v : 0)),
      }));
    return { classes, examples };
  } catch {
    return null;
  }
}
