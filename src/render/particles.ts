/** Tracer particles: GPU buffers and the advection compute pass. */
import type { GpuSimulation } from '../gpu/simulation';
import particlesWgsl from './shaders/particles.wgsl?raw';

export class Particles {
  readonly particleBuf: GPUBuffer;
  readonly trailBuf: GPUBuffer;
  readonly paramBuf: GPUBuffer;
  head = 0;
  private needsReset = true;
  private readonly pipeline: GPUComputePipeline;
  private readonly bindGroup: GPUBindGroup;
  private seed = 1;

  constructor(
    private readonly device: GPUDevice,
    private readonly sim: GpuSimulation,
    readonly count: number,
    readonly trailLen: number,
    sampler: GPUSampler,
  ) {
    this.particleBuf = device.createBuffer({ size: count * 16, usage: GPUBufferUsage.STORAGE, label: 'particles' });
    this.trailBuf = device.createBuffer({ size: count * trailLen * 16, usage: GPUBufferUsage.STORAGE, label: 'trails' });
    this.paramBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const module = device.createShaderModule({ code: particlesWgsl, label: 'particles' });
    this.pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'update' } });
    this.bindGroup = device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.paramBuf } },
        { binding: 1, resource: { buffer: this.particleBuf } },
        { binding: 2, resource: { buffer: this.trailBuf } },
        { binding: 3, resource: sim.velTex.createView() },
        { binding: 4, resource: sim.scalarTex.createView() },
        { binding: 5, resource: sampler },
      ],
    });
  }

  reset(): void {
    this.needsReset = true;
  }

  /** Advance particles by `dt` time steps (0 = paused: nothing to do unless resetting). */
  encode(enc: GPUCommandEncoder, dt: number): void {
    if (dt <= 0 && !this.needsReset) return;
    if (!this.needsReset) this.head = (this.head + 1) % this.trailLen;
    const { nx, ny, nz } = this.sim.problem;
    const maxAge = (nx * 2.5) / Math.max(this.sim.params.uMean, 0.01);
    const buf = new ArrayBuffer(48);
    const u = new Uint32Array(buf);
    const f = new Float32Array(buf);
    u[0] = this.count;
    u[1] = this.trailLen;
    u[2] = this.head;
    u[3] = this.needsReset ? 1 : 0;
    f[4] = dt;
    f[5] = (this.seed = (this.seed * 1.618034) % 1) + 0.001;
    f[6] = maxAge;
    u[7] = this.sim.problem.type === 'cavity' ? 0 : 1;
    f.set([nx, ny, nz, 0], 8);
    this.device.queue.writeBuffer(this.paramBuf, 0, buf);
    const pass = enc.beginComputePass({ label: 'particles' });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(this.count / 64));
    pass.end();
    this.needsReset = false;
  }

  destroy(): void {
    this.particleBuf.destroy();
    this.trailBuf.destroy();
    this.paramBuf.destroy();
  }
}
