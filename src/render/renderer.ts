/**
 * Frame composition:
 *  1. particle advection (compute)
 *  2. opaque pass: obstacle isosurface (ray-marched, writes depth), domain box,
 *     particle trails (blended, depth-tested)
 *  3. volume pass: ray-marched scalar field composited over pass 2, with rays
 *     stopped at the depth written in pass 2.
 */
import type { GpuSimulation } from '../gpu/simulation';
import type { OrbitCamera } from './camera';
import { Particles } from './particles';
import commonWgsl from './shaders/common.wgsl?raw';
import linesWgsl from './shaders/lines.wgsl?raw';
import surfaceWgsl from './shaders/surface.wgsl?raw';
import trailsWgsl from './shaders/trails.wgsl?raw';
import volumeWgsl from './shaders/volume.wgsl?raw';

export type VolumeChannel = 0 | 1 | 2;

export interface RenderSettings {
  showVolume: boolean;
  volumeChannel: VolumeChannel;
  volumeLo: number;
  volumeHi: number;
  volumeOpacity: number;
  /** Samples per voxel along each ray. */
  volumeQuality: number;
  colormap: 0 | 1 | 2;
  showSurface: boolean;
  showBox: boolean;
  showParticles: boolean;
  particleCount: number;
  trailLength: number;
  trailWidth: number;
  trailAlpha: number;
  /** Upper end of the speed colour scale for trails. */
  speedHi: number;
}

const DEPTH_FORMAT: GPUTextureFormat = 'depth32float';
const VIEW_SIZE = 256;

export class Renderer {
  private readonly context: GPUCanvasContext;
  private readonly format: GPUTextureFormat;
  private readonly sampler: GPUSampler;
  private readonly viewBuf: GPUBuffer;
  private readonly trailParamBuf: GPUBuffer;
  private readonly surfacePipe: GPURenderPipeline;
  private readonly volumePipe: GPURenderPipeline;
  private readonly linesPipe: GPURenderPipeline;
  private readonly trailsPipe: GPURenderPipeline;
  private readonly linesViewBG: GPUBindGroup;
  private readonly trailsViewBG: GPUBindGroup;
  private depthTex: GPUTexture | null = null;
  private sim: GpuSimulation | null = null;
  private particles: Particles | null = null;
  private simBGs: { surface: GPUBindGroup; trails: GPUBindGroup | null; volume: GPUBindGroup | null } | null = null;
  private lineBuf: GPUBuffer | null = null;
  private lineCount = 0;
  private frame = 0;
  /** Horizontal image-centre shift in NDC (see OrbitCamera.viewProj). */
  shiftX = 0;

  constructor(
    private readonly device: GPUDevice,
    private readonly canvas: HTMLCanvasElement,
  ) {
    this.context = canvas.getContext('webgpu') as GPUCanvasContext;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device, format: this.format, alphaMode: 'opaque' });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.viewBuf = device.createBuffer({ size: VIEW_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.trailParamBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    const mod = (code: string, label: string) =>
      device.createShaderModule({ code: commonWgsl + '\n' + code, label });
    const surfaceMod = mod(surfaceWgsl, 'surface');
    const volumeMod = mod(volumeWgsl, 'volume');
    const linesMod = mod(linesWgsl, 'lines');
    const trailsMod = mod(trailsWgsl, 'trails');
    const blendOver: GPUBlendState = {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    };
    const premultOver: GPUBlendState = {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    };

    this.surfacePipe = device.createRenderPipeline({
      label: 'surface',
      layout: 'auto',
      vertex: { module: surfaceMod, entryPoint: 'fullscreenVs' },
      fragment: { module: surfaceMod, entryPoint: 'surfaceFs', targets: [{ format: this.format }] },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    });
    this.linesPipe = device.createRenderPipeline({
      label: 'lines',
      layout: 'auto',
      vertex: {
        module: linesMod,
        entryPoint: 'linesVs',
        buffers: [
          {
            arrayStride: 28,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x4' },
            ],
          },
        ],
      },
      fragment: { module: linesMod, entryPoint: 'linesFs', targets: [{ format: this.format, blend: blendOver }] },
      primitive: { topology: 'line-list' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'less' },
    });
    this.trailsPipe = device.createRenderPipeline({
      label: 'trails',
      layout: 'auto',
      vertex: { module: trailsMod, entryPoint: 'trailsVs' },
      fragment: { module: trailsMod, entryPoint: 'trailsFs', targets: [{ format: this.format, blend: blendOver }] },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'less' },
    });
    this.volumePipe = device.createRenderPipeline({
      label: 'volume',
      layout: 'auto',
      vertex: { module: volumeMod, entryPoint: 'fullscreenVs' },
      fragment: { module: volumeMod, entryPoint: 'volumeFs', targets: [{ format: this.format, blend: premultOver }] },
    });

    const viewOnly = (pipe: GPURenderPipeline) =>
      device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.viewBuf } }],
      });
    this.linesViewBG = viewOnly(this.linesPipe);
    this.trailsViewBG = viewOnly(this.trailsPipe);
  }

  /** Attach a simulation (and rebuild what depends on its size). */
  setSimulation(sim: GpuSimulation, settings: RenderSettings): void {
    this.particles?.destroy();
    this.particles = null;
    this.sim = sim;
    const surface = this.device.createBindGroup({
      layout: this.surfacePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.viewBuf } },
        { binding: 1, resource: sim.scalarTex.createView() },
        { binding: 2, resource: this.sampler },
      ],
    });
    this.simBGs = { surface, trails: null, volume: null };
    this.configureParticles(settings);
    this.buildBoxLines(sim);
  }

  /** (Re)create particle buffers when count or trail length change. */
  configureParticles(settings: RenderSettings): void {
    if (!this.sim || !this.simBGs) return;
    const count = Math.max(64, Math.round(settings.particleCount));
    const len = Math.max(2, Math.round(settings.trailLength));
    if (this.particles && this.particles.count === count && this.particles.trailLen === len) return;
    this.particles?.destroy();
    this.particles = new Particles(this.device, this.sim, count, len, this.sampler);
    this.simBGs.trails = this.device.createBindGroup({
      layout: this.trailsPipe.getBindGroupLayout(1),
      entries: [
        { binding: 0, resource: { buffer: this.trailParamBuf } },
        { binding: 1, resource: { buffer: this.particles.trailBuf } },
      ],
    });
  }

  resetParticles(): void {
    this.particles?.reset();
  }

  private buildBoxLines(sim: GpuSimulation): void {
    const corners = (sx: number, sy: number, sz: number) => [sx, sy, sz];
    const grey = [0.55, 0.6, 0.68, 0.55];
    const accent = sim.problem.type === 'cavity' ? [1.0, 0.6, 0.2, 0.95] : [0.3, 0.9, 0.5, 0.95];
    const verts: number[] = [];
    const edge = (a: number[], b: number[], c: number[]) => verts.push(...a, ...c, ...b, ...c);
    for (const s1 of [-1, 1])
      for (const s2 of [-1, 1]) {
        // edges along x, y, z
        const ex = [corners(-1, s1, s2), corners(1, s1, s2)];
        const ey = [corners(s1, -1, s2), corners(s1, 1, s2)];
        const ez = [corners(s1, s2, -1), corners(s1, s2, 1)];
        // Lid edges (top, y = +1) for the cavity; inlet edges (x = -1) for channels.
        const lidX = sim.problem.type === 'cavity' && s1 === 1;
        const lidZ = sim.problem.type === 'cavity' && s2 === 1;
        const inletY = sim.problem.type !== 'cavity' && s1 === -1;
        const inletZ = sim.problem.type !== 'cavity' && s1 === -1;
        edge(ex[0], ex[1], lidX ? accent : grey);
        edge(ey[0], ey[1], inletY ? accent : grey);
        edge(ez[0], ez[1], inletZ || lidZ ? accent : grey);
      }
    const data = new Float32Array(verts);
    this.lineBuf?.destroy();
    this.lineBuf = this.device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.lineBuf, 0, data);
    this.lineCount = data.length / 7;
  }

  private ensureSize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h || !this.depthTex) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.depthTex?.destroy();
      this.depthTex = this.device.createTexture({
        size: [w, h],
        format: DEPTH_FORMAT,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      if (this.simBGs) this.simBGs.volume = null;
    }
    if (this.sim && this.simBGs && !this.simBGs.volume) {
      this.simBGs.volume = this.device.createBindGroup({
        layout: this.volumePipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.viewBuf } },
          { binding: 1, resource: this.sim.scalarTex.createView() },
          { binding: 2, resource: this.sampler },
          { binding: 3, resource: this.depthTex.createView() },
        ],
      });
    }
  }

  private writeView(camera: OrbitCamera, s: RenderSettings): void {
    const sim = this.sim!;
    const { nx, ny, nz } = sim.problem;
    const maxDim = Math.max(nx, ny, nz);
    const { viewProj, invViewProj, eye } = camera.viewProj(this.canvas.width / this.canvas.height, this.shiftX);
    const f = new Float32Array(VIEW_SIZE / 4);
    f.set(viewProj, 0);
    f.set(invViewProj, 16);
    f.set([eye[0], eye[1], eye[2], 1], 32);
    f.set([nx / maxDim / 2, ny / maxDim / 2, nz / maxDim / 2, maxDim], 36);
    f.set([nx, ny, nz, this.frame], 40);
    f.set([this.canvas.width, this.canvas.height, 1 / this.canvas.width, 1 / this.canvas.height], 44);
    f.set([s.volumeChannel, s.volumeLo, s.volumeHi, s.showVolume ? s.volumeOpacity : 0], 48);
    f.set([s.colormap, s.showSurface ? 1 : 0, s.volumeQuality, s.trailWidth], 52);
    f.set([0.78, 0.8, 0.85, 1], 56);
    this.device.queue.writeBuffer(this.viewBuf, 0, f);
  }

  /** Draw a frame; `stepsAdvanced` is how many time steps the solver ran since the last frame. */
  render(camera: OrbitCamera, s: RenderSettings, stepsAdvanced: number): void {
    if (!this.sim || !this.simBGs) return;
    this.ensureSize();
    this.frame++;
    this.writeView(camera, s);
    const enc = this.device.createCommandEncoder({ label: 'frame' });
    if (s.showParticles && this.particles) this.particles.encode(enc, stepsAdvanced);

    const colorView = this.context.getCurrentTexture().createView();
    const opaque = enc.beginRenderPass({
      colorAttachments: [{ view: colorView, clearValue: [0.045, 0.05, 0.065, 1], loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: this.depthTex!.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    if (s.showSurface) {
      opaque.setPipeline(this.surfacePipe);
      opaque.setBindGroup(0, this.simBGs.surface);
      opaque.draw(3);
    }
    if (s.showBox && this.lineBuf) {
      opaque.setPipeline(this.linesPipe);
      opaque.setBindGroup(0, this.linesViewBG);
      opaque.setVertexBuffer(0, this.lineBuf);
      opaque.draw(this.lineCount);
    }
    if (s.showParticles && this.particles && this.simBGs.trails) {
      const p = this.particles;
      const buf = new ArrayBuffer(32);
      const u = new Uint32Array(buf);
      const f = new Float32Array(buf);
      u[0] = p.count;
      u[1] = p.trailLen;
      u[2] = p.head;
      f[4] = s.speedHi;
      f[5] = s.trailAlpha;
      this.device.queue.writeBuffer(this.trailParamBuf, 0, buf);
      opaque.setPipeline(this.trailsPipe);
      opaque.setBindGroup(0, this.trailsViewBG);
      opaque.setBindGroup(1, this.simBGs.trails);
      opaque.draw(6, p.count * (p.trailLen - 1));
    }
    opaque.end();

    if (s.showVolume && s.volumeOpacity > 0 && this.simBGs.volume) {
      const vol = enc.beginRenderPass({
        colorAttachments: [{ view: colorView, loadOp: 'load', storeOp: 'store' }],
      });
      vol.setPipeline(this.volumePipe);
      vol.setBindGroup(0, this.simBGs.volume);
      vol.draw(3);
      vol.end();
    }
    this.device.queue.submit([enc.finish()]);
  }

  destroy(): void {
    this.particles?.destroy();
    this.lineBuf?.destroy();
    this.depthTex?.destroy();
    this.viewBuf.destroy();
    this.trailParamBuf.destroy();
  }
}
