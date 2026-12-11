/**
 * Problem definitions: domain size, flow parameters, obstacle geometry and the
 * per-cell flag grid shared by the CPU reference and the GPU solver.
 *
 * Cell (x, y, z) has flat index x + nx * (y + ny * z). Cell centres sit at
 * integer coordinates; walls are explicit cell layers and the no-slip surface
 * lies half-way between a wall cell and its fluid neighbour.
 */

import type { Collision } from './params';

export type ProblemType = 'cavity' | 'channel' | 'oscillating';

export const FLAG = {
  FLUID: 0,
  WALL: 1,
  LID: 2,
  OBSTACLE: 3,
  INLET: 4,
  OUTLET: 5,
} as const;

export function isSolidFlag(f: number): boolean {
  return f === FLAG.WALL || f === FLAG.LID || f === FLAG.OBSTACLE;
}

export interface SphereMotion {
  cx: number;
  cy: number;
  cz: number;
  r: number;
  /** Vertical amplitude in cells. */
  amplitude: number;
  /** Period in time steps. */
  period: number;
}

export interface Problem {
  name: string;
  type: ProblemType;
  nx: number;
  ny: number;
  nz: number;
  reynolds: number;
  uMax: number;
  /** Static obstacle mask, one byte per cell (1 = solid). */
  obstacle: Uint8Array;
  /** Only for type 'oscillating'. */
  sphere?: SphereMotion;
  /** Smagorinsky constant for the subgrid model (0 or undefined: off). */
  smagorinsky?: number;
  /** Collision operator (default: regularized). */
  collision?: Collision;
}

export const cellIndex = (nx: number, ny: number, x: number, y: number, z: number) => x + nx * (y + ny * z);

/** Characteristic length used for the Reynolds number: height of the fluid region. */
export const characteristicLength = (p: Problem) => p.ny - 2;

/**
 * Normalised inlet profile, 1 on the duct axis and 0 on the walls located
 * half-way between the wall cells and the first fluid cells.
 */
export function inletProfile(y: number, z: number, ny: number, nz: number): number {
  const yp = (y - 0.5) / (ny - 2);
  const zp = (z - 0.5) / (nz - 2);
  const v = 16 * yp * (1 - yp) * zp * (1 - zp);
  return v > 0 ? v : 0;
}

/** Position and velocity of the oscillating sphere at a given time step. */
export function sphereState(s: SphereMotion, step: number): { cy: number; vy: number } {
  const w = (2 * Math.PI) / s.period;
  return { cy: s.cy + s.amplitude * Math.sin(w * step), vy: s.amplitude * w * Math.cos(w * step) };
}

export function insideSphere(s: SphereMotion, cy: number, x: number, y: number, z: number): boolean {
  const dx = x - s.cx;
  const dy = y - cy;
  const dz = z - s.cz;
  return dx * dx + dy * dy + dz * dz < s.r * s.r;
}

/** Build the flag grid for a problem at time step 0. */
export function buildFlags(p: Problem): Uint32Array {
  const { nx, ny, nz } = p;
  const flags = new Uint32Array(nx * ny * nz);
  const sphere = p.sphere ? sphereState(p.sphere, 0) : undefined;
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const i = cellIndex(nx, ny, x, y, z);
        const sideWall = y === 0 || y === ny - 1 || z === 0 || z === nz - 1;
        let f: number = FLAG.FLUID;
        if (p.type === 'cavity') {
          const anyFace = sideWall || x === 0 || x === nx - 1;
          if (anyFace) f = y === ny - 1 && x > 0 && x < nx - 1 && z > 0 && z < nz - 1 ? FLAG.LID : FLAG.WALL;
          else if (p.obstacle[i]) f = FLAG.OBSTACLE;
        } else {
          if (sideWall) f = FLAG.WALL;
          else if (x === 0) f = FLAG.INLET;
          else if (x === nx - 1) f = FLAG.OUTLET;
          else if (p.obstacle[i]) f = FLAG.OBSTACLE;
          else if (p.sphere && sphere && insideSphere(p.sphere, sphere.cy, x, y, z)) f = FLAG.OBSTACLE;
        }
        flags[i] = f;
      }
    }
  }
  return flags;
}

/** Number of (y, z) columns that contain an obstacle cell: frontal area seen by the flow. */
export function frontalArea(p: Problem, flags: Uint32Array): number {
  const { nx, ny, nz } = p;
  let area = 0;
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        if (flags[cellIndex(nx, ny, x, y, z)] === FLAG.OBSTACLE) {
          area++;
          break;
        }
      }
    }
  }
  return area;
}

// ---------------------------------------------------------------------------
// Procedural presets
// ---------------------------------------------------------------------------

export type PresetId = 'sphere' | 'cavity' | 'oscillating' | 'cylinder' | 'cube';

export const PRESETS: { id: PresetId; label: string }[] = [
  { id: 'sphere', label: 'Sphere in a duct' },
  { id: 'cavity', label: 'Lid-driven cavity' },
  { id: 'oscillating', label: 'Oscillating sphere' },
  { id: 'cylinder', label: 'Finite cylinder' },
  { id: 'cube', label: 'Cube' },
];

/** Build a procedural preset. `res` is the number of cells along y. */
export function makePreset(id: PresetId, res: number): Problem {
  const ny = res;
  const nz = res;
  if (id === 'cavity') {
    return {
      name: 'Lid-driven cavity',
      type: 'cavity',
      nx: res,
      ny,
      nz,
      reynolds: 400,
      uMax: 0.1,
      obstacle: new Uint8Array(res * ny * nz),
    };
  }
  const nx = Math.round(res * 2.5);
  const obstacle = new Uint8Array(nx * ny * nz);
  const cx = Math.round(nx * 0.25);
  const cy = (ny - 1) / 2;
  const cz = (nz - 1) / 2;
  const r = res / 8;
  const base = { type: 'channel' as ProblemType, nx, ny, nz, reynolds: 600, uMax: 0.1, obstacle };
  const fill = (inside: (x: number, y: number, z: number) => boolean) => {
    for (let z = 0; z < nz; z++)
      for (let y = 0; y < ny; y++)
        for (let x = 0; x < nx; x++) if (inside(x, y, z)) obstacle[cellIndex(nx, ny, x, y, z)] = 1;
  };
  switch (id) {
    case 'sphere':
      fill((x, y, z) => (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 < r * r);
      return { ...base, name: 'Sphere in a duct' };
    case 'cylinder': {
      const half = nz * 0.3;
      fill((x, y, z) => (x - cx) ** 2 + (y - cy) ** 2 < r * r && Math.abs(z - cz) < half);
      return { ...base, name: 'Finite cylinder' };
    }
    case 'cube': {
      const h = r;
      fill((x, y, z) => Math.abs(x - cx) < h && Math.abs(y - cy) < h && Math.abs(z - cz) < h);
      return { ...base, name: 'Cube' };
    }
    case 'oscillating':
      return {
        ...base,
        name: 'Oscillating sphere',
        type: 'oscillating',
        reynolds: 400,
        sphere: { cx, cy, cz, r, amplitude: r, period: 16 * res },
      };
  }
}

// ---------------------------------------------------------------------------
// Reference text format
// ---------------------------------------------------------------------------

export interface ParseOptions {
  /** Uniform resampling factor applied to the file's grid (1 = keep). */
  scale: number;
  /** Depth (cells along z) used when extruding a 2D file. */
  nz: number;
  /** Fraction of the depth covered by an extruded 2D obstacle (1 = wall to wall). */
  span: number;
}

/**
 * Parse a problem file in the format of the 2D reference implementation:
 *
 *   <type>             1 = lid-driven cavity, 2 = channel, 3 = oscillating ball
 *   <nx> <ny> [<nz>]
 *   <Re> <steps> <U>
 *   <x> <y> [<z>]      one obstacle cell per line
 *
 * 2D files use matrix coordinates (y grows downwards); they are flipped so
 * that y points up and extruded along z.
 */
export function parseProblemFile(text: string, name: string, opts: ParseOptions): Problem {
  const lines = text.split(/\r?\n/).map((l) => l.trim());
  let li = 0;
  const next = () => {
    while (li < lines.length && lines[li] === '') li++;
    if (li >= lines.length) throw new Error('Unexpected end of file');
    return lines[li++].split(/\s+/).map(Number);
  };
  const [typeNum] = next();
  const dims = next();
  const [reynolds, , uMax] = next();
  if (![1, 2, 3].includes(typeNum)) throw new Error(`Unknown problem type ${typeNum}`);
  if (dims.length !== 2 && dims.length !== 3) throw new Error('Expected 2 or 3 grid dimensions');
  if (dims.some((d) => !Number.isFinite(d) || d < 4)) throw new Error('Invalid grid dimensions');
  if (!Number.isFinite(reynolds) || !Number.isFinite(uMax)) throw new Error('Invalid Re / U line');
  const is3d = dims.length === 3;

  const [sx, sy] = dims;
  const sz = is3d ? dims[2] : 1;
  const src = new Uint8Array(sx * sy * sz);
  for (; li < lines.length; li++) {
    if (lines[li] === '') continue;
    const c = lines[li].split(/\s+/).map(Number);
    const x = c[0];
    const y = is3d ? c[1] : sy - 1 - c[1];
    const z = is3d ? c[2] : 0;
    if ([x, y, z].some((v) => !Number.isInteger(v))) throw new Error(`Bad obstacle line ${li + 1}`);
    if (x < 0 || y < 0 || z < 0 || x >= sx || y >= sy || z >= sz) continue;
    src[x + sx * (y + sy * z)] = 1;
  }

  const s = opts.scale;
  const nx = Math.max(8, Math.round(sx * s));
  const ny = Math.max(8, Math.round(sy * s));
  const nz = is3d ? Math.max(8, Math.round(sz * s)) : Math.max(8, Math.round(opts.nz));
  const obstacle = new Uint8Array(nx * ny * nz);
  const zc = (nz - 1) / 2;
  const halfSpan = (opts.span * (nz - 2)) / 2;
  for (let z = 0; z < nz; z++) {
    if (!is3d && Math.abs(z - zc) > halfSpan) continue;
    const oz = is3d ? Math.min(sz - 1, Math.floor((z + 0.5) / s)) : 0;
    for (let y = 0; y < ny; y++) {
      const oy = Math.min(sy - 1, Math.floor((y + 0.5) / s));
      for (let x = 0; x < nx; x++) {
        const ox = Math.min(sx - 1, Math.floor((x + 0.5) / s));
        if (src[ox + sx * (oy + sy * oz)]) obstacle[cellIndex(nx, ny, x, y, z)] = 1;
      }
    }
  }

  const type: ProblemType = typeNum === 1 ? 'cavity' : typeNum === 2 ? 'channel' : 'oscillating';
  const problem: Problem = { name, type, nx, ny, nz, reynolds, uMax, obstacle };
  if (type === 'oscillating') {
    const r = Math.max(3, 12 * s);
    problem.sphere = {
      cx: nx / 2,
      cy: (ny - 1) / 2,
      cz: (nz - 1) / 2,
      r,
      amplitude: r,
      period: 1000,
    };
    obstacle.fill(0);
  }
  return problem;
}
