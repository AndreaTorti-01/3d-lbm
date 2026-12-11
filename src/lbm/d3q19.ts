/**
 * D3Q19 velocity set.
 *
 * Direction 0 is the rest population; the others come in opposite pairs
 * (1,2), (3,4), ... so that opposite(q) = q odd ? q + 1 : q - 1.
 *
 * Axes: x is the main flow direction, y points up, z points towards the viewer.
 */
export const Q = 19;

export const CX = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0] as const;
export const CY = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1] as const;
export const CZ = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1] as const;

const W0 = 1 / 3;
const W1 = 1 / 18;
const W2 = 1 / 36;

export const W: readonly number[] = CX.map((_, q) => {
  const n = Math.abs(CX[q]) + Math.abs(CY[q]) + Math.abs(CZ[q]);
  return n === 0 ? W0 : n === 1 ? W1 : W2;
});

export const OPP: readonly number[] = CX.map((_, q) => (q === 0 ? 0 : q % 2 === 1 ? q + 1 : q - 1));

/** Second-order equilibrium for direction q. */
export function feq(q: number, rho: number, ux: number, uy: number, uz: number): number {
  const cu = 3 * (CX[q] * ux + CY[q] * uy + CZ[q] * uz);
  const usq = 1.5 * (ux * ux + uy * uy + uz * uz);
  return W[q] * rho * (1 + cu + 0.5 * cu * cu - usq);
}
