import { describe, expect, it } from 'vitest';
import { FLAG, buildFlags, cellIndex, frontalArea, inletProfile, makePreset, parseProblemFile } from '../src/lbm/problems';

describe('problems', () => {
  it('builds channel flags with walls, inlet, outlet and obstacle', () => {
    const p = makePreset('sphere', 16);
    const f = buildFlags(p);
    const { nx, ny } = p;
    expect(f[cellIndex(nx, ny, 0, 8, 8)]).toBe(FLAG.INLET);
    expect(f[cellIndex(nx, ny, nx - 1, 8, 8)]).toBe(FLAG.OUTLET);
    expect(f[cellIndex(nx, ny, 5, 0, 8)]).toBe(FLAG.WALL);
    expect(f[cellIndex(nx, ny, 0, 0, 0)]).toBe(FLAG.WALL);
    expect(f[cellIndex(nx, ny, Math.round(nx * 0.25), 8, 8)]).toBe(FLAG.OBSTACLE);
    expect(frontalArea(p, f)).toBeGreaterThan(0);
  });

  it('builds a closed cavity with a lid on top', () => {
    const p = makePreset('cavity', 8);
    const f = buildFlags(p);
    expect(f[cellIndex(8, 8, 4, 7, 4)]).toBe(FLAG.LID);
    expect(f[cellIndex(8, 8, 0, 7, 4)]).toBe(FLAG.WALL);
    expect(f[cellIndex(8, 8, 4, 4, 4)]).toBe(FLAG.FLUID);
  });

  it('inlet profile peaks at 1 on the axis and vanishes at the walls', () => {
    expect(inletProfile(5.5, 5.5, 12, 12)).toBeCloseTo(1, 12);
    expect(inletProfile(0.5, 5, 12, 12)).toBe(0);
    expect(inletProfile(1, 1, 12, 12)).toBeGreaterThan(0);
  });

  it('parses and extrudes a 2D reference file', () => {
    const text = '2\n20 10\n100.0 8000 0.1\n5 2\n5 3\n';
    const p = parseProblemFile(text, 'test', { scale: 1, nz: 10, span: 1 });
    expect([p.nx, p.ny, p.nz, p.type, p.reynolds, p.uMax]).toEqual([20, 10, 10, 'channel', 100, 0.1]);
    // row 2 in matrix coordinates becomes y = 10 - 1 - 2 = 7
    expect(p.obstacle[cellIndex(20, 10, 5, 7, 5)]).toBe(1);
    expect(p.obstacle[cellIndex(20, 10, 5, 2, 5)]).toBe(0);
  });

  it('parses a 3D file', () => {
    const p = parseProblemFile('1\n10 10 10\n100 1000 0.1\n4 4 4\n', 'c', { scale: 1, nz: 0, span: 1 });
    expect(p.type).toBe('cavity');
    expect(p.obstacle[cellIndex(10, 10, 4, 4, 4)]).toBe(1);
  });

  it('rejects malformed files', () => {
    expect(() => parseProblemFile('7\n10 10\n1 1 1\n', 'x', { scale: 1, nz: 8, span: 1 })).toThrow();
    expect(() => parseProblemFile('1\n10\n1 1 1\n', 'x', { scale: 1, nz: 8, span: 1 })).toThrow();
  });
});
