/**
 * Runs the same small problems on the WGSL solver and on the CPU reference,
 * then compares the populations of every non-solid cell and the obstacle
 * force. Results go to the page and to `window.__checkResult`.
 */
import { CpuSolver } from './lbm/cpuSolver';
import { Q } from './lbm/d3q19';
import { computeParams, type Collision } from './lbm/params';
import { characteristicLength, isSolidFlag, makePreset, type PresetId } from './lbm/problems';
import { initGpu } from './gpu/context';
import { GpuSimulation } from './gpu/simulation';

const log = document.getElementById('log')!;
const lines: string[] = [];
const say = (s: string) => {
  lines.push(s);
  log.textContent = lines.join('\n');
};

interface CaseResult {
  name: string;
  maxDiff: number;
  forceRelDiff: number;
  flagMismatch: number;
  pass: boolean;
}

async function runCase(
  device: GPUDevice,
  id: PresetId,
  res: number,
  steps: number,
  les: number,
  collision: Collision,
): Promise<CaseResult> {
  // Moderate Re: at very low tau tiny rounding differences grow and the comparison becomes meaningless.
  const problem = { ...makePreset(id, res), reynolds: 60 };
  const params = {
    ...computeParams(problem.type, characteristicLength(problem), problem.reynolds, problem.uMax, les, collision),
    sigma: 20,
  };
  const cpu = new CpuSolver(problem, params);
  const gpu = new GpuSimulation(device, problem, params);
  let left = steps;
  while (left > 0) {
    const k = Math.min(left, 32);
    gpu.run(k, { forces: left === k });
    left -= k;
  }
  cpu.run(steps);
  const fGpu = await gpu.readPopulations();
  const flagsGpu = await gpu.readFlags();
  await device.queue.onSubmittedWorkDone();
  let force = gpu.takeForce();
  for (let t = 0; t < 50 && !force; t++) {
    await new Promise((r) => setTimeout(r, 20));
    force = gpu.takeForce();
  }
  let maxDiff = 0;
  let flagMismatch = 0;
  for (let i = 0; i < cpu.n; i++) {
    if (flagsGpu[i] !== cpu.flags[i]) flagMismatch++;
    if (isSolidFlag(cpu.flags[i])) continue;
    for (let q = 0; q < Q; q++) {
      const d = Math.abs(fGpu[q * cpu.n + i] - cpu.f[q * cpu.n + i]);
      if (!(d <= maxDiff)) maxDiff = Number.isNaN(d) ? Infinity : d;
    }
  }
  let forceRelDiff = 0;
  if (gpu.frontalArea > 0) {
    const fc = cpu.obstacleForce();
    if (!force) forceRelDiff = Infinity;
    else {
      const norm = Math.hypot(...fc) || 1;
      forceRelDiff = Math.hypot(force.fx - fc[0], force.fy - fc[1], force.fz - fc[2]) / norm;
    }
  }
  gpu.destroy();
  const pass = maxDiff < 1e-4 && forceRelDiff < 1e-3 && flagMismatch === 0;
  return { name: `${id} ${collision} res=${res} steps=${steps}${les ? ` LES Cs=${les}` : ''}`, maxDiff, forceRelDiff, flagMismatch, pass };
}

async function main() {
  const { device, adapter } = await initGpu();
  say(`adapter: ${adapter.info?.vendor ?? '?'} ${adapter.info?.architecture ?? ''}`);
  device.addEventListener('uncapturederror', (e) => say(`GPU error: ${(e as GPUUncapturedErrorEvent).error.message}`));
  const results: CaseResult[] = [];
  for (const [id, res, steps, les, collision] of [
    ['sphere', 16, 200, 0, 'trt'],
    ['cavity', 14, 200, 0, 'trt'],
    ['oscillating', 16, 120, 0, 'trt'],
    ['sphere', 16, 200, 0.1, 'trt'],
    ['sphere', 16, 200, 0, 'regularized'],
    ['cavity', 14, 200, 0.15, 'regularized'],
    ['oscillating', 16, 120, 0.1, 'regularized'],
  ] as [PresetId, number, number, number, Collision][]) {
    const r = await runCase(device, id, res, steps, les, collision);
    results.push(r);
    say(
      `${r.pass ? 'PASS' : 'FAIL'}  ${r.name}: max|df| = ${r.maxDiff.toExponential(2)}, ` +
        `force rel. diff = ${r.forceRelDiff.toExponential(2)}, flag mismatches = ${r.flagMismatch}`,
    );
  }
  (window as unknown as { __checkResult: unknown }).__checkResult = results;
}

main().catch((e) => {
  say(`ERROR: ${e instanceof Error ? e.message : String(e)}`);
  (window as unknown as { __checkResult: unknown }).__checkResult = { error: String(e) };
});
