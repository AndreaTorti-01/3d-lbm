/**
 * Plain TypeScript D3Q19 TRT solver. It implements exactly the same algorithm
 * as the WGSL kernels (pull streaming, ping-pong buffers, same boundary
 * conditions) and is used as a reference in tests and in the GPU check page.
 * It is far too slow for interactive use.
 */
import { CX, CY, CZ, OPP, Q, W, feq } from './d3q19';
import { LAMBDA_TRT, computeParams, effectiveTau, rampedVelocity, type SimParams } from './params';
import {
  FLAG,
  buildFlags,
  characteristicLength,
  inletProfile,
  insideSphere,
  isSolidFlag,
  sphereState,
  type Problem,
} from './problems';

export class CpuSolver {
  readonly n: number;
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  readonly params: SimParams;
  readonly flags: Uint32Array;
  /** Post-collision populations, structure-of-arrays: f[q * n + i]. */
  f: Float32Array;
  private fNext: Float32Array;
  step = 0;

  constructor(
    readonly problem: Problem,
    params?: SimParams,
  ) {
    this.nx = problem.nx;
    this.ny = problem.ny;
    this.nz = problem.nz;
    this.n = this.nx * this.ny * this.nz;
    this.params = params ?? computeParams(
        problem.type,
        characteristicLength(problem),
        problem.reynolds,
        problem.uMax,
        problem.smagorinsky ?? 0,
        problem.collision,
      );
    this.flags = buildFlags(problem);
    this.f = new Float32Array(Q * this.n);
    this.fNext = new Float32Array(Q * this.n);
    for (let q = 0; q < Q; q++) this.f.fill(W[q], q * this.n, (q + 1) * this.n);
  }

  /** Lid / inlet velocity at the current step. */
  uNow(): number {
    return rampedVelocity(this.params.uMax, this.params.sigma, this.step);
  }

  /** Velocity of the moving obstacle at the current step (only y is non-zero). */
  obstacleVy(): number {
    return this.problem.sphere ? sphereState(this.problem.sphere, this.step).vy : 0;
  }

  /** Re-voxelise the oscillating sphere and refill uncovered cells. */
  private moveObstacle(): void {
    const s = this.problem.sphere;
    if (!s) return;
    const { nx, ny, nz, n, flags, f } = this;
    const { cy, vy } = sphereState(s, this.step);
    for (let z = 0; z < nz; z++)
      for (let y = 0; y < ny; y++)
        for (let x = 0; x < nx; x++) {
          const i = x + nx * (y + ny * z);
          const flag = flags[i];
          if (flag !== FLAG.FLUID && flag !== FLAG.OBSTACLE) continue;
          const inside = insideSphere(s, cy, x, y, z);
          if (inside) flags[i] = FLAG.OBSTACLE;
          else if (flag === FLAG.OBSTACLE) {
            flags[i] = FLAG.FLUID;
            for (let q = 0; q < Q; q++) f[q * n + i] = feq(q, 1, 0, vy, 0);
          }
        }
  }

  /** Advance one time step. */
  stepOnce(): void {
    this.moveObstacle();
    const { nx, ny, nz, n, flags, f, fNext } = this;
    const { omegaPlus: op0, omegaMinus: om0, smagorinsky: cs, tau: tau0, collision } = this.params;
    const regularized = collision === 'regularized';
    const u = this.uNow();
    const vyObs = this.obstacleVy();
    const sx = 1;
    const sy = nx;
    const sz = nx * ny;
    const fl = new Float64Array(Q);
    const fe = new Float64Array(Q);

    for (let z = 0; z < nz; z++)
      for (let y = 0; y < ny; y++)
        for (let x = 0; x < nx; x++) {
          const i = x + nx * (y + ny * z);
          const flag = flags[i];
          if (isSolidFlag(flag)) {
            for (let q = 0; q < Q; q++) fNext[q * n + i] = f[q * n + i];
            continue;
          }
          if (flag === FLAG.INLET) {
            // Velocity inlet, non-equilibrium extrapolation (Guo et al. 2002): density and
            // non-equilibrium part from the downstream neighbour, imposed velocity.
            const j = i + sx;
            let rho = 0,
              jx = 0,
              jy = 0,
              jz = 0;
            for (let q = 0; q < Q; q++) {
              const v = f[q * n + j];
              rho += v;
              jx += CX[q] * v;
              jy += CY[q] * v;
              jz += CZ[q] * v;
            }
            const ux = u * inletProfile(y, z, ny, nz);
            for (let q = 0; q < Q; q++)
              fNext[q * n + i] = feq(q, rho, ux, 0, 0) + f[q * n + j] - feq(q, rho, jx / rho, jy / rho, jz / rho);
            continue;
          }
          if (flag === FLAG.OUTLET) {
            // Pressure outlet (rho = 1) with velocity and non-equilibrium part copied upstream.
            const j = i - sx;
            let rho = 0,
              ux = 0,
              uy = 0,
              uz = 0;
            for (let q = 0; q < Q; q++) {
              const v = f[q * n + j];
              rho += v;
              ux += CX[q] * v;
              uy += CY[q] * v;
              uz += CZ[q] * v;
            }
            ux /= rho;
            uy /= rho;
            uz /= rho;
            for (let q = 0; q < Q; q++)
              fNext[q * n + i] = feq(q, 1, ux, uy, uz) + f[q * n + j] - feq(q, rho, ux, uy, uz);
            continue;
          }

          // Fluid: pull streaming with half-way bounce-back.
          let rho = 0,
            ux = 0,
            uy = 0,
            uz = 0;
          for (let q = 0; q < Q; q++) {
            const src = i - CX[q] * sx - CY[q] * sy - CZ[q] * sz;
            const sflag = flags[src];
            let v: number;
            if (isSolidFlag(sflag)) {
              v = f[OPP[q] * n + i];
              if (sflag === FLAG.LID) v += 6 * W[q] * CX[q] * u;
              else if (sflag === FLAG.OBSTACLE) v += 6 * W[q] * CY[q] * vyObs;
            } else {
              v = f[q * n + src];
            }
            fl[q] = v;
            rho += v;
            ux += CX[q] * v;
            uy += CY[q] * v;
            uz += CZ[q] * v;
          }
          ux /= rho;
          uy /= rho;
          uz /= rho;
          for (let q = 0; q < Q; q++) fe[q] = feq(q, rho, ux, uy, uz);
          let omegaPlus = op0;
          let omegaMinus = om0;
          // Non-equilibrium momentum flux Pi_ab = sum_q c_qa c_qb (f_q - feq_q).
          let pxx = 0, pyy = 0, pzz = 0, pxy = 0, pxz = 0, pyz = 0;
          if (cs > 0 || regularized) {
            for (let q = 1; q < Q; q++) {
              const d = fl[q] - fe[q];
              pxx += CX[q] * CX[q] * d;
              pyy += CY[q] * CY[q] * d;
              pzz += CZ[q] * CZ[q] * d;
              pxy += CX[q] * CY[q] * d;
              pxz += CX[q] * CZ[q] * d;
              pyz += CY[q] * CZ[q] * d;
            }
          }
          if (cs > 0) {
            const piNorm = Math.sqrt(2 * (pxx * pxx + pyy * pyy + pzz * pzz + 2 * (pxy * pxy + pxz * pxz + pyz * pyz)));
            const tau = effectiveTau(tau0, cs, piNorm, rho);
            omegaPlus = 1 / tau;
            omegaMinus = 1 / (LAMBDA_TRT / (tau - 0.5) + 0.5);
          }
          if (regularized) {
            // f = feq + (1 - omega) f1, with f1 = w/(2 cs^4) (c c - cs^2 I) : Pi.
            const tr = (pxx + pyy + pzz) / 3;
            for (let q = 0; q < Q; q++) {
              const cx = CX[q], cy = CY[q], cz = CZ[q];
              const cc = cx * cx * pxx + cy * cy * pyy + cz * cz * pzz + 2 * (cx * cy * pxy + cx * cz * pxz + cy * cz * pyz);
              fNext[q * n + i] = fe[q] + (1 - omegaPlus) * 4.5 * W[q] * (cc - tr);
            }
            continue;
          }
          fNext[i] = fl[0] - omegaPlus * (fl[0] - fe[0]);
          for (let q = 1; q < Q; q += 2) {
            const o = q + 1;
            const fp = 0.5 * (fl[q] + fl[o]);
            const fm = 0.5 * (fl[q] - fl[o]);
            const ep = 0.5 * (fe[q] + fe[o]);
            const em = 0.5 * (fe[q] - fe[o]);
            fNext[q * n + i] = fl[q] - omegaPlus * (fp - ep) - omegaMinus * (fm - em);
            fNext[o * n + i] = fl[o] - omegaPlus * (fp - ep) + omegaMinus * (fm - em);
          }
        }

    this.fNext = f;
    this.f = fNext;
    this.step++;
  }

  run(steps: number): void {
    for (let s = 0; s < steps; s++) this.stepOnce();
  }

  /** Density and velocity of a cell, from the current populations. */
  macro(i: number): { rho: number; ux: number; uy: number; uz: number } {
    let rho = 0,
      ux = 0,
      uy = 0,
      uz = 0;
    for (let q = 0; q < Q; q++) {
      const v = this.f[q * this.n + i];
      rho += v;
      ux += CX[q] * v;
      uy += CY[q] * v;
      uz += CZ[q] * v;
    }
    return { rho, ux: ux / rho, uy: uy / rho, uz: uz / rho };
  }

  /** Total mass of the non-solid cells. */
  totalMass(): number {
    let m = 0;
    for (let i = 0; i < this.n; i++) {
      if (isSolidFlag(this.flags[i])) continue;
      for (let q = 0; q < Q; q++) m += this.f[q * this.n + i];
    }
    return m;
  }

  /**
   * Force exerted by the fluid on the obstacle (momentum exchange method),
   * evaluated on the current post-collision populations. The obstacle
   * velocity is the one that the next step will use.
   */
  obstacleForce(): [number, number, number] {
    const { nx, ny, nz, n, flags, f } = this;
    const vy = this.obstacleVy();
    let fx = 0,
      fy = 0,
      fz = 0;
    for (let z = 0; z < nz; z++)
      for (let y = 0; y < ny; y++)
        for (let x = 0; x < nx; x++) {
          const i = x + nx * (y + ny * z);
          if (flags[i] !== FLAG.FLUID) continue;
          for (let q = 1; q < Q; q++) {
            const j = i + CX[q] + nx * (CY[q] + ny * CZ[q]);
            if (flags[j] !== FLAG.OBSTACLE) continue;
            const m = 2 * f[q * n + i] - 6 * W[q] * CY[q] * vy;
            fx += CX[q] * m;
            fy += CY[q] * m;
            fz += CZ[q] * m;
          }
        }
    return [fx, fy, fz];
  }
}
