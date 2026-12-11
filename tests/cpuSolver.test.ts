import { describe, expect, it } from 'vitest';
import { CpuSolver } from '../src/lbm/cpuSolver';
import { computeParams } from '../src/lbm/params';
import { cellIndex, makePreset, type Problem } from '../src/lbm/problems';

function emptyChannel(nx: number, ny: number, nz: number, uMax: number, reynolds: number): Problem {
  return { name: 'duct', type: 'channel', nx, ny, nz, reynolds, uMax, obstacle: new Uint8Array(nx * ny * nz) };
}

/** Analytic Poiseuille velocity in a rectangular duct [0,a]x[0,b], normalised by its centre value. */
function ductProfile(y: number, z: number, a: number, b: number): number {
  const u = (yy: number, zz: number) => {
    let s = 0;
    for (let k = 1; k < 80; k += 2) {
      const beta = (k * Math.PI) / a;
      s += (1 / k ** 3) * (1 - Math.cosh(beta * (zz - b / 2)) / Math.cosh((beta * b) / 2)) * Math.sin(beta * yy);
    }
    return s;
  };
  return u(y, z) / u(a / 2, b / 2);
}

describe('CPU reference solver', () => {
  it('keeps a fluid at rest at rest', () => {
    const p = makePreset('cavity', 10);
    const s = new CpuSolver(p, { ...computeParams('cavity', 8, 100, 0), uMax: 0 });
    s.run(20);
    const m = s.macro(cellIndex(10, 10, 5, 5, 5));
    expect(m.rho).toBeCloseTo(1, 6);
    expect(Math.hypot(m.ux, m.uy, m.uz)).toBeLessThan(1e-7);
  });

  it('conserves mass in the closed lid-driven cavity', () => {
    const s = new CpuSolver(makePreset('cavity', 12));
    const m0 = s.totalMass();
    s.run(300);
    expect(Math.abs(s.totalMass() - m0) / m0).toBeLessThan(1e-5);
  });

  it('drives a cavity vortex in the lid direction', () => {
    const p = makePreset('cavity', 16);
    const s = new CpuSolver(p, { ...computeParams('cavity', 14, 100, 0.1), sigma: 1 });
    s.run(400);
    const top = s.macro(cellIndex(16, 16, 8, 14, 8));
    const bottom = s.macro(cellIndex(16, 16, 8, 2, 8));
    expect(top.ux).toBeGreaterThan(0.02);
    expect(bottom.ux).toBeLessThan(0);
    expect(Number.isFinite(top.rho)).toBe(true);
  });

  it.each(['regularized', 'trt'] as const)('develops duct Poiseuille flow matching the analytic profile (%s)', (collision) => {
    const nx = 24, ny = 14, nz = 14;
    const p = emptyChannel(nx, ny, nz, 0.05, 20);
    const s = new CpuSolver(p, { ...computeParams('channel', ny - 2, 20, 0.05, 0, collision), sigma: 1 });
    s.run(1500);
    const x = 18; // past the entrance length
    const centre = s.macro(cellIndex(nx, ny, x, 6, 6)).ux; // (6.5, 6.5) is the true centre
    const a = ny - 2, b = nz - 2;
    let maxErr = 0;
    for (let z = 1; z < nz - 1; z++)
      for (let y = 1; y < ny - 1; y++) {
        const ux = s.macro(cellIndex(nx, ny, x, y, z)).ux;
        const ref = ductProfile(y - 0.5, z - 0.5, a, b) / ductProfile(5.5, 5.5, a, b);
        maxErr = Math.max(maxErr, Math.abs(ux / centre - ref));
      }
    expect(maxErr).toBeLessThan(0.01);
  }, 60000);

  it('applies a drag force on a sphere in the flow direction', () => {
    const p = makePreset('sphere', 16);
    const s = new CpuSolver(p, { ...computeParams('channel', 14, 50, 0.05), sigma: 1 });
    s.run(200);
    const [fx, fy, fz] = s.obstacleForce();
    expect(fx).toBeGreaterThan(0);
    expect(Math.abs(fy)).toBeLessThan(fx * 0.1);
    expect(Math.abs(fz)).toBeLessThan(fx * 0.1);
  });

  it('moves the oscillating sphere and stays stable', () => {
    const p = makePreset('oscillating', 12);
    const s = new CpuSolver(p);
    s.run(100);
    let finite = true;
    for (let i = 0; i < s.n; i += 97) if (!Number.isFinite(s.macro(i).rho)) finite = false;
    expect(finite).toBe(true);
  });
});

describe('stability', () => {
  it('runs a sphere in a duct at Re 300 on a coarse grid (regularized collision)', () => {
    const p = { ...makePreset('sphere', 16), reynolds: 300 };
    const s = new CpuSolver(p, { ...computeParams('channel', 14, 300, 0.1), sigma: 100 });
    s.run(1000);
    for (let i = 0; i < s.n; i += 3) expect(Number.isFinite(s.macro(i).ux)).toBe(true);
  }, 60000);
});

describe('Smagorinsky subgrid model', () => {
  const finite = (s: CpuSolver) => {
    for (let i = 0; i < s.n; i++) if (!Number.isFinite(s.macro(i).rho)) return false;
    return true;
  };

  it('keeps an under-resolved high-Re cavity stable', () => {
    const p = makePreset('cavity', 16);
    const base = computeParams('cavity', 14, 20000, 0.15);
    const les = new CpuSolver(p, { ...base, smagorinsky: 0.12, sigma: 1 });
    les.run(1500);
    expect(finite(les)).toBe(true);
  }, 60000);

  it('does not change a fluid at rest', () => {
    const p = makePreset('cavity', 10);
    const s = new CpuSolver(p, { ...computeParams('cavity', 8, 100, 0, 0.1), uMax: 0 });
    s.run(10);
    expect(Math.abs(s.macro(cellIndex(10, 10, 5, 5, 5)).rho - 1)).toBeLessThan(1e-6);
  });
});
