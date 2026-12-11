import type { ProblemType } from './problems';

/** TRT "magic" parameter, as in the 2D reference implementation. */
export const LAMBDA_TRT = 1 / 4;

/**
 * Collision operator. 'trt' is the two-relaxation-time model of the 2D
 * reference code; 'regularized' is BGK applied after projecting the
 * non-equilibrium part onto its second-order (momentum flux) moments, which
 * removes the ghost modes that make low-viscosity 3D runs blow up.
 */
export type Collision = 'regularized' | 'trt';

export interface SimParams {
  collision: Collision;
  /** Viscosity in lattice units. */
  nu: number;
  tau: number;
  tauMinus: number;
  omegaPlus: number;
  omegaMinus: number;
  /** Width of the Gaussian start-up ramp, in time steps. */
  sigma: number;
  /** Peak (lid or inlet centreline) velocity in lattice units. */
  uMax: number;
  /** Mean velocity used to build the Reynolds number and force coefficients. */
  uMean: number;
  mach: number;
  /** Smagorinsky constant (0 disables the subgrid model). */
  smagorinsky: number;
  warnings: string[];
}

/** Default Smagorinsky constant when the subgrid model is enabled. */
export const DEFAULT_SMAGORINSKY = 0.1;

/** Mean velocity of the 3D duct profile 16 y'(1-y') z'(1-z') relative to its peak. */
export const DUCT_MEAN_FACTOR = 4 / 9;

/**
 * Derive relaxation parameters from the Reynolds number, following the
 * reference code: nu = U L / Re, where L is the height of the fluid region
 * (ny minus the two wall layers) and U is the lid velocity or, for the
 * channel problems, the mean velocity of the parabolic inlet.
 */
export function computeParams(
  type: ProblemType,
  length: number,
  reynolds: number,
  uMax: number,
  smagorinsky = 0,
  collision: Collision = 'regularized',
): SimParams {
  const uMean = type === 'cavity' ? uMax : uMax * DUCT_MEAN_FACTOR;
  const nu = (uMean * length) / reynolds;
  const tau = 0.5 + 3 * nu;
  const tauMinus = LAMBDA_TRT / (tau - 0.5) + 0.5;
  const mach = uMax * Math.sqrt(3);
  const warnings: string[] = [];
  if (tau < 0.51 && smagorinsky === 0) warnings.push(`tau = ${tau.toFixed(4)} is very close to 0.5: the simulation may blow up (lower Re or raise U / resolution).`);
  if (mach > 0.3) warnings.push(`Mach = ${mach.toFixed(2)} is too high for the weakly compressible LBM (keep U below ~0.15).`);
  return {
    collision,
    nu,
    tau,
    tauMinus,
    omegaPlus: 1 / tau,
    omegaMinus: 1 / tauMinus,
    sigma: 10 * length,
    uMax,
    uMean,
    mach,
    smagorinsky,
    warnings,
  };
}

/**
 * Smagorinsky-corrected relaxation time. `piNorm` is sqrt(2 Pi:Pi), with Pi the
 * non-equilibrium momentum flux; see Hou et al. (1996).
 */
export function effectiveTau(tau0: number, cs: number, piNorm: number, rho: number): number {
  return 0.5 * (tau0 + Math.sqrt(tau0 * tau0 + (18 * cs * cs * piNorm) / rho));
}

/** Velocity ramp used by the reference: U (1 - exp(-t^2 / 2 sigma^2)). */
export function rampedVelocity(uMax: number, sigma: number, step: number): number {
  return uMax * (1 - Math.exp(-(step * step) / (2 * sigma * sigma)));
}
