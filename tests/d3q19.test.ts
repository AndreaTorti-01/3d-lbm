import { describe, expect, it } from 'vitest';
import { CX, CY, CZ, OPP, Q, W, feq } from '../src/lbm/d3q19';
import { computeParams } from '../src/lbm/params';

describe('D3Q19', () => {
  it('has 19 directions with weights summing to one', () => {
    expect(Q).toBe(19);
    expect(W.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });

  it('pairs every direction with its opposite', () => {
    for (let q = 0; q < Q; q++) {
      const o = OPP[q];
      expect(OPP[o]).toBe(q);
      expect([CX[o] + CX[q], CY[o] + CY[q], CZ[o] + CZ[q]]).toEqual([0, 0, 0]);
      expect(W[o]).toBe(W[q]);
    }
  });

  it('has isotropic second moments with cs^2 = 1/3', () => {
    const c = [CX, CY, CZ];
    for (let a = 0; a < 3; a++)
      for (let b = 0; b < 3; b++) {
        let m = 0;
        for (let q = 0; q < Q; q++) m += W[q] * c[a][q] * c[b][q];
        expect(m).toBeCloseTo(a === b ? 1 / 3 : 0, 12);
      }
  });

  it('equilibrium reproduces density and momentum', () => {
    const rho = 1.03, ux = 0.05, uy = -0.02, uz = 0.01;
    let r = 0, mx = 0, my = 0, mz = 0;
    for (let q = 0; q < Q; q++) {
      const f = feq(q, rho, ux, uy, uz);
      r += f; mx += CX[q] * f; my += CY[q] * f; mz += CZ[q] * f;
    }
    expect(r).toBeCloseTo(rho, 12);
    expect(mx).toBeCloseTo(rho * ux, 12);
    expect(my).toBeCloseTo(rho * uy, 12);
    expect(mz).toBeCloseTo(rho * uz, 12);
  });
});

describe('params', () => {
  it('follows the reference TRT relations', () => {
    const p = computeParams('cavity', 100, 1000, 0.2);
    expect(p.nu).toBeCloseTo(0.02, 12);
    expect(p.tau).toBeCloseTo(0.56, 12);
    expect((p.tau - 0.5) * (p.tauMinus - 0.5)).toBeCloseTo(0.25, 12);
    expect(p.omegaPlus).toBeCloseTo(1 / p.tau, 12);
  });

  it('warns about unstable settings', () => {
    expect(computeParams('cavity', 20, 10000, 0.1).warnings.length).toBeGreaterThan(0);
    expect(computeParams('cavity', 64, 100, 0.25).warnings.some((w) => w.includes('Mach'))).toBe(true);
  });
});
