/**
 * GPU simulation: owns the population buffers (ping-pong), the flag grid,
 * the per-step uniforms and the compute pipelines, and produces the 3D
 * textures that the renderer samples.
 */
import { Q, W } from '../lbm/d3q19';
import { computeParams, rampedVelocity, type SimParams } from '../lbm/params';
import { buildFlags, characteristicLength, frontalArea, sphereState, type Problem } from '../lbm/problems';
import {
  UNIFORM_SIZE,
  UNIFORM_STRIDE,
  WORKGROUP,
  derivedShader,
  forceShader,
  lbmShader,
  macroShader,
  obstacleShader,
  reduceShader,
} from './shaders/lbm';

/** Upper bound for steps encoded in one command buffer. */
export const MAX_STEPS_PER_SUBMIT = 64;

export interface ForceSample {
  step: number;
  fx: number;
  fy: number;
  fz: number;
}

/** Bytes of GPU memory a problem needs (both population buffers dominate). */
export function gpuBytesFor(nx: number, ny: number, nz: number): number {
  const n = nx * ny * nz;
  return n * (2 * Q * 4 + 4 + 2 * 8);
}

type Slot = 'uniform' | 'read' | 'rw' | 'tex3d' | 'store3d';

function layoutEntry(binding: number, slot: Slot): GPUBindGroupLayoutEntry {
  const visibility = GPUShaderStage.COMPUTE;
  switch (slot) {
    case 'uniform':
      return { binding, visibility, buffer: { type: 'uniform', hasDynamicOffset: true } };
    case 'read':
      return { binding, visibility, buffer: { type: 'read-only-storage' } };
    case 'rw':
      return { binding, visibility, buffer: { type: 'storage' } };
    case 'tex3d':
      return { binding, visibility, texture: { sampleType: 'float', viewDimension: '3d' } };
    case 'store3d':
      return {
        binding,
        visibility,
        storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
      };
  }
}

interface Kernel {
  pipeline: GPUComputePipeline;
  layout: GPUBindGroupLayout;
}

function makeKernel(device: GPUDevice, code: string, label: string, slots: Slot[]): Kernel {
  const layout = device.createBindGroupLayout({ entries: slots.map((s, i) => layoutEntry(i, s)), label });
  const module = device.createShaderModule({ code, label });
  const pipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module, entryPoint: 'main' },
    label,
  });
  return { pipeline, layout };
}

export class GpuSimulation {
  readonly n: number;
  readonly params: SimParams;
  readonly frontalArea: number;
  readonly velTex: GPUTexture;
  readonly scalarTex: GPUTexture;
  step = 0;

  private readonly fBuf: [GPUBuffer, GPUBuffer];
  private readonly flagBuf: GPUBuffer;
  private readonly uniformBuf: GPUBuffer;
  private readonly partialBuf: GPUBuffer;
  private readonly forceBuf: GPUBuffer;
  private readonly forceReadBuf: GPUBuffer;
  private forcePending = false;
  private cur = 0;
  private readonly dispatch: [number, number];

  private readonly lbmPipe: GPUComputePipeline;
  private readonly obstaclePipe: GPUComputePipeline;
  private readonly macroPipe: GPUComputePipeline;
  private readonly derivedPipe: GPUComputePipeline;
  private readonly forcePipe: GPUComputePipeline;
  private readonly reducePipe: GPUComputePipeline;
  private readonly layouts = new Map<GPUComputePipeline, GPUBindGroupLayout>();
  private readonly lbmBG: [GPUBindGroup, GPUBindGroup];
  private readonly obstacleBG: [GPUBindGroup, GPUBindGroup];
  private readonly macroBG: [GPUBindGroup, GPUBindGroup];
  private readonly forceBG: [GPUBindGroup, GPUBindGroup];
  private readonly derivedBG: GPUBindGroup;
  private readonly reduceBG: GPUBindGroup;

  constructor(
    private readonly device: GPUDevice,
    readonly problem: Problem,
    params?: SimParams,
  ) {
    const { nx, ny, nz } = problem;
    this.n = nx * ny * nz;
    this.params = params ?? computeParams(
        problem.type,
        characteristicLength(problem),
        problem.reynolds,
        problem.uMax,
        problem.smagorinsky ?? 0,
        problem.collision,
      );
    this.dispatch = [Math.ceil((nx * ny) / WORKGROUP), nz];

    const flags = buildFlags(problem);
    this.frontalArea = frontalArea(problem, flags);
    // A fluid cell downstream of the centre, watched to detect a diverging run.
    const probe = Math.floor(nx * 0.8) + nx * (Math.floor(ny / 2) + ny * Math.floor(nz / 2));
    this.probeCell = flags[probe] === 0 ? probe : flags.indexOf(0);

    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const fBytes = Q * this.n * 4;
    const f0 = new Float32Array(Q * this.n);
    for (let q = 0; q < Q; q++) f0.fill(W[q], q * this.n, (q + 1) * this.n);
    this.fBuf = [0, 1].map((k) => {
      const b = device.createBuffer({ size: fBytes, usage: storage, label: `f${k}` });
      device.queue.writeBuffer(b, 0, f0);
      return b;
    }) as [GPUBuffer, GPUBuffer];
    this.flagBuf = device.createBuffer({ size: this.n * 4, usage: storage, label: 'flags' });
    device.queue.writeBuffer(this.flagBuf, 0, flags);
    this.uniformBuf = device.createBuffer({
      size: UNIFORM_STRIDE * (MAX_STEPS_PER_SUBMIT + 1),
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      label: 'step uniforms',
    });
    this.partialBuf = device.createBuffer({
      size: this.dispatch[0] * this.dispatch[1] * 16,
      usage: GPUBufferUsage.STORAGE,
      label: 'force partials',
    });
    this.forceBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.forceReadBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

    const texDesc = (label: string): GPUTextureDescriptor => ({
      label,
      size: [nx, ny, nz],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.velTex = device.createTexture(texDesc('velocity'));
    this.scalarTex = device.createTexture(texDesc('scalars'));

    const kernel = (code: string, label: string, slots: Slot[]) => {
      const k = makeKernel(device, code, label, slots);
      this.layouts.set(k.pipeline, k.layout);
      return k.pipeline;
    };
    this.lbmPipe = kernel(lbmShader(), 'lbm', ['uniform', 'read', 'read', 'rw']);
    this.obstaclePipe = kernel(obstacleShader(), 'obstacle', ['uniform', 'rw', 'rw']);
    this.macroPipe = kernel(macroShader(), 'macro', ['uniform', 'read', 'read', 'store3d']);
    this.derivedPipe = kernel(derivedShader(), 'derived', ['uniform', 'read', 'tex3d', 'store3d']);
    this.forcePipe = kernel(forceShader(), 'force', ['uniform', 'read', 'read', 'rw']);
    this.reducePipe = kernel(reduceShader(), 'reduce', ['read', 'rw']);

    const ubind = { buffer: this.uniformBuf, size: UNIFORM_SIZE };
    const bg = (pipe: GPUComputePipeline, resources: GPUBindingResource[]) =>
      device.createBindGroup({
        layout: this.layouts.get(pipe)!,
        entries: resources.map((resource, binding) => ({ binding, resource })),
      });
    const pair = (fn: (src: GPUBuffer, dst: GPUBuffer) => GPUBindGroup) =>
      [fn(this.fBuf[0], this.fBuf[1]), fn(this.fBuf[1], this.fBuf[0])] as [GPUBindGroup, GPUBindGroup];

    this.lbmBG = pair((s, d) => bg(this.lbmPipe, [ubind, { buffer: this.flagBuf }, { buffer: s }, { buffer: d }]));
    this.obstacleBG = pair((s) => bg(this.obstaclePipe, [ubind, { buffer: this.flagBuf }, { buffer: s }]));
    this.macroBG = pair((s) =>
      bg(this.macroPipe, [ubind, { buffer: this.flagBuf }, { buffer: s }, this.velTex.createView()]),
    );
    this.forceBG = pair((s) =>
      bg(this.forcePipe, [ubind, { buffer: this.flagBuf }, { buffer: s }, { buffer: this.partialBuf }]),
    );
    this.derivedBG = bg(this.derivedPipe, [
      ubind,
      { buffer: this.flagBuf },
      this.velTex.createView(),
      this.scalarTex.createView(),
    ]);
    this.reduceBG = bg(this.reducePipe, [{ buffer: this.partialBuf }, { buffer: this.forceBuf }]);
  }

  /** Fill one uniform slot with the state of time step `step`. */
  private uniformsFor(step: number, out: DataView, offset: number): void {
    const { nx, ny, nz } = this.problem;
    const p = this.params;
    const s = this.problem.sphere;
    const sph = s ? sphereState(s, step) : { cy: 0, vy: 0 };
    out.setUint32(offset + 0, nx, true);
    out.setUint32(offset + 4, ny, true);
    out.setUint32(offset + 8, nz, true);
    out.setUint32(offset + 12, this.n, true);
    out.setFloat32(offset + 16, p.omegaPlus, true);
    out.setFloat32(offset + 20, p.omegaMinus, true);
    out.setFloat32(offset + 24, rampedVelocity(p.uMax, p.sigma, step), true);
    out.setFloat32(offset + 28, sph.vy, true);
    out.setFloat32(offset + 32, s?.cx ?? 0, true);
    out.setFloat32(offset + 36, sph.cy, true);
    out.setFloat32(offset + 40, s?.cz ?? 0, true);
    out.setFloat32(offset + 44, s?.r ?? 0, true);
    out.setUint32(offset + 48, s ? 1 : 0, true);
    out.setUint32(offset + 52, step, true);
    out.setFloat32(offset + 56, 18 * p.smagorinsky * p.smagorinsky, true);
    out.setUint32(offset + 60, p.collision === 'regularized' ? 1 : 0, true);
  }

  /**
   * Run `steps` LBM steps, refresh the render textures and, if requested,
   * evaluate the obstacle force. Submits one command buffer.
   */
  run(steps: number, opts: { forces?: boolean } = {}): void {
    steps = Math.max(0, Math.min(MAX_STEPS_PER_SUBMIT, Math.floor(steps)));
    const data = new DataView(new ArrayBuffer(UNIFORM_STRIDE * (steps + 1)));
    for (let k = 0; k <= steps; k++) this.uniformsFor(this.step + k, data, k * UNIFORM_STRIDE);
    this.device.queue.writeBuffer(this.uniformBuf, 0, data.buffer);

    const enc = this.device.createCommandEncoder({ label: 'simulation' });
    const pass = enc.beginComputePass();
    const [gx, gy] = this.dispatch;
    for (let k = 0; k < steps; k++) {
      const off = [k * UNIFORM_STRIDE];
      if (this.problem.sphere) {
        pass.setPipeline(this.obstaclePipe);
        pass.setBindGroup(0, this.obstacleBG[this.cur], off);
        pass.dispatchWorkgroups(gx, gy);
      }
      pass.setPipeline(this.lbmPipe);
      pass.setBindGroup(0, this.lbmBG[this.cur], off);
      pass.dispatchWorkgroups(gx, gy);
      this.cur ^= 1;
    }
    this.step += steps;
    const last = [steps * UNIFORM_STRIDE];
    pass.setPipeline(this.macroPipe);
    pass.setBindGroup(0, this.macroBG[this.cur], last);
    pass.dispatchWorkgroups(gx, gy);
    pass.setPipeline(this.derivedPipe);
    pass.setBindGroup(0, this.derivedBG, last);
    pass.dispatchWorkgroups(gx, gy);
    const doForces = opts.forces && !this.forcePending && this.frontalArea > 0;
    if (doForces) {
      pass.setPipeline(this.forcePipe);
      pass.setBindGroup(0, this.forceBG[this.cur], last);
      pass.dispatchWorkgroups(gx, gy);
      pass.setPipeline(this.reducePipe);
      pass.setBindGroup(0, this.reduceBG);
      pass.dispatchWorkgroups(1);
    }
    pass.end();
    if (doForces) enc.copyBufferToBuffer(this.forceBuf, 0, this.forceReadBuf, 0, 16);
    this.device.queue.submit([enc.finish()]);
    if (doForces) this.readForce();
  }

  private latestForce: ForceSample | null = null;
  private readonly probeCell: number;
  private probePending = false;
  private probeBuf: GPUBuffer | null = null;
  /** False once the solution has diverged (NaN / Inf). */
  healthy = true;

  /** Asynchronously check one cell for NaN; updates `healthy`. */
  checkHealth(): void {
    if (this.probePending || this.probeCell < 0) return;
    this.probePending = true;
    this.probeBuf ??= this.device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const buf = this.probeBuf;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.fBuf[this.cur], this.probeCell * 4, buf, 0, 4);
    this.device.queue.submit([enc.finish()]);
    buf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const v = new Float32Array(buf.getMappedRange())[0];
        buf.unmap();
        if (!Number.isFinite(v)) this.healthy = false;
      })
      .catch(() => {})
      .finally(() => {
        this.probePending = false;
      });
  }

  private readForce(): void {
    this.forcePending = true;
    const step = this.step;
    this.forceReadBuf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const v = new Float32Array(this.forceReadBuf.getMappedRange().slice(0));
        this.forceReadBuf.unmap();
        this.latestForce = { step, fx: v[0], fy: v[1], fz: v[2] };
      })
      .catch(() => {})
      .finally(() => {
        this.forcePending = false;
      });
  }

  /** Returns the newest force sample once (null if none arrived since the last call). */
  takeForce(): ForceSample | null {
    const f = this.latestForce;
    this.latestForce = null;
    return f;
  }

  /** Copy the current populations back to the CPU (for testing). */
  async readPopulations(): Promise<Float32Array> {
    const size = Q * this.n * 4;
    const read = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.fBuf[this.cur], 0, read, 0, size);
    this.device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(read.getMappedRange().slice(0));
    read.destroy();
    return out;
  }

  /** Copy the current flag grid back to the CPU (for testing). */
  async readFlags(): Promise<Uint32Array> {
    const size = this.n * 4;
    const read = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.flagBuf, 0, read, 0, size);
    this.device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(read.getMappedRange().slice(0));
    read.destroy();
    return out;
  }

  destroy(): void {
    for (const b of [...this.fBuf, this.flagBuf, this.uniformBuf, this.partialBuf, this.forceBuf]) b.destroy();
    if (!this.forcePending) this.forceReadBuf.destroy();
    if (!this.probePending) this.probeBuf?.destroy();
    this.velTex.destroy();
    this.scalarTex.destroy();
  }
}
