import { initGpu, WebGpuUnavailableError, type GpuContext } from './gpu/context';
import { GpuSimulation, MAX_STEPS_PER_SUBMIT, gpuBytesFor } from './gpu/simulation';
import { Q } from './lbm/d3q19';
import { DEFAULT_SMAGORINSKY, rampedVelocity, type Collision } from './lbm/params';
import { PRESETS, makePreset, parseProblemFile, type PresetId, type Problem } from './lbm/problems';
import { OrbitCamera } from './render/camera';
import { Renderer, type RenderSettings, type VolumeChannel } from './render/renderer';
import { ForceChart } from './ui/chart';
import { button, checkbox, el, numberField, section, select, slider } from './ui/controls';

// ---------------------------------------------------------------------------
// Problem sources
// ---------------------------------------------------------------------------

interface FileSource {
  file: string;
  label: string;
  /** Fraction of the depth spanned by an extruded 2D obstacle. */
  span: number;
  /** Depth relative to the (scaled) height for 2D files. */
  depth: number;
  /** Velocity override: the 2D runs used U up to 0.2, too fast for a 3D run at modest resolution. */
  u?: number;
}

const FILES: FileSource[] = [
  { file: 'airfoil_01.txt', label: 'Airfoil 01 – finite wing (2D file)', span: 0.55, depth: 0.8, u: 0.1 },
  { file: 'airfoil_02.txt', label: 'Airfoil 02 – finite wing (2D file)', span: 0.55, depth: 0.6, u: 0.1 },
  { file: 'ball.txt', label: 'Ball → finite cylinder (2D file)', span: 0.6, depth: 0.8, u: 0.1 },
  { file: 'cavity.txt', label: 'Cavity obstacle, extruded (2D file)', span: 1, depth: 0.5, u: 0.1 },
  { file: 'lid-driven-cavity.txt', label: 'Lid-driven cavity (2D file)', span: 1, depth: 1, u: 0.1 },
  { file: 'moving_ball.txt', label: 'Moving ball (2D file)', span: 1, depth: 1, u: 0.1 },
];

type SourceKey = `preset:${PresetId}` | `file:${string}` | 'upload';

interface Upload {
  name: string;
  text: string;
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

const settings: RenderSettings = {
  showVolume: true,
  volumeChannel: 2,
  volumeLo: 0,
  volumeHi: 1,
  volumeOpacity: 1.2,
  volumeQuality: 1.5,
  colormap: 0,
  showSurface: true,
  showBox: true,
  showParticles: true,
  particleCount: 3000,
  trailLength: 24,
  trailWidth: 1.4,
  trailAlpha: 0.55,
  speedHi: 0.12,
};

/** Volume range sliders are fractions of a per-field scale derived from the flow. */
const volumeFrac = { lo: 0.12, hi: 0.75 };

const state = {
  source: 'preset:sphere' as SourceKey,
  res: 64,
  reynolds: 600,
  u: 0.1,
  stepsPerFrame: 16,
  les: true,
  collision: 'regularized' as Collision,
  running: true,
  singleStep: false,
  upload: null as Upload | null,
};

let gpu: GpuContext;
let sim: GpuSimulation | null = null;
let renderer: Renderer;
let camera: OrbitCamera;
let chart: ForceChart;
let fieldScale = [1, 1, 1];
let busy: Promise<unknown> | null = null;

const $ = (id: string) => document.getElementById(id)!;

function fatal(msg: string): void {
  const f = $('fatal');
  f.hidden = false;
  f.textContent = msg;
}

// ---------------------------------------------------------------------------
// Building problems
// ---------------------------------------------------------------------------

const les = () => (state.les ? DEFAULT_SMAGORINSKY : 0);

async function loadProblem(): Promise<Problem> {
  const key = state.source;
  if (key.startsWith('preset:')) {
    const p = makePreset(key.slice(7) as PresetId, state.res);
    return { ...p, reynolds: state.reynolds, uMax: state.u, smagorinsky: les(), collision: state.collision };
  }
  let text: string;
  let name: string;
  let span = 1;
  let depth = 1;
  if (key === 'upload') {
    if (!state.upload) throw new Error('No file uploaded');
    ({ text, name } = state.upload);
    span = 0.6;
  } else {
    const src = FILES.find((f) => `file:${f.file}` === key)!;
    const resp = await fetch(`${import.meta.env.BASE_URL}data/${src.file}`);
    if (!resp.ok) throw new Error(`Could not load ${src.file}`);
    text = await resp.text();
    name = src.label;
    span = src.span;
    depth = src.depth;
  }
  // Scale the file so that its height matches the chosen resolution.
  const header = text.trim().split(/\r?\n/)[1].trim().split(/\s+/).map(Number);
  const scale = state.res / header[1];
  const p = parseProblemFile(text, name, { scale, nz: state.res * depth, span });
  return { ...p, reynolds: state.reynolds, uMax: state.u, smagorinsky: les(), collision: state.collision };
}

/** Fill Re / U from the selected source's defaults. */
async function applySourceDefaults(): Promise<void> {
  const key = state.source;
  if (key.startsWith('preset:')) {
    const p = makePreset(key.slice(7) as PresetId, 16);
    state.reynolds = p.reynolds;
    state.u = p.uMax;
  } else {
    let text = state.upload?.text ?? '';
    let uOverride: number | undefined;
    if (key !== 'upload') {
      const src = FILES.find((f) => `file:${f.file}` === key)!;
      uOverride = src.u;
      text = await (await fetch(`${import.meta.env.BASE_URL}data/${src.file}`)).text();
    }
    const [re, , u] = text.trim().split(/\r?\n/)[2].trim().split(/\s+/).map(Number);
    if (Number.isFinite(re)) state.reynolds = re;
    if (Number.isFinite(u)) state.u = uOverride ?? u;
  }
  ui.re.value = String(state.reynolds);
  ui.u.value = String(state.u);
}

async function rebuild(): Promise<void> {
  const problem = await loadProblem();
  const { nx, ny, nz } = problem;
  const fBytes = Q * nx * ny * nz * 4;
  if (fBytes > gpu.maxStorageBinding) {
    throw new Error(
      `Grid ${nx}×${ny}×${nz} needs ${(fBytes / 2 ** 20).toFixed(0)} MiB per population buffer, ` +
        `but this GPU allows ${(gpu.maxStorageBinding / 2 ** 20).toFixed(0)} MiB. Lower the resolution.`,
    );
  }
  sim?.destroy();
  sim = new GpuSimulation(gpu.device, problem);
  const maxDim = Math.max(nx, ny, nz);
  const charLen = problem.sphere ? problem.sphere.r * 2 : Math.max(4, ny / 8);
  const u = sim.params.uMax;
  fieldScale = [1.3 * u, (2.5 * u) / charLen, ((u / charLen) ** 2) * 0.6];
  settings.speedHi = 1.1 * u;
  if (problem.type === 'cavity' && settings.volumeChannel === 2) setChannel(1);
  updateVolumeRange();
  renderer.setSimulation(sim, settings);
  chart.clear();
  shownDiverged = false;
  $('chart-box').hidden = sim.frontalArea === 0;
  camera.target.fill(0);
  // Fit the domain's bounding sphere in view.
  const radius = Math.hypot(nx, ny, nz) / (2 * maxDim);
  camera.distance = (1.08 * radius) / Math.sin(camera.fovY / 2);
  camera.version++;
  showWarnings();
}

function showWarnings(): void {
  const box = $('warnings');
  box.replaceChildren();
  if (!sim) return;
  const msgs = [...sim.params.warnings];
  if (!sim.healthy) msgs.unshift('The simulation diverged (NaN). Lower Re or U, or raise the resolution, then press Reset.');
  for (const m of msgs) box.append(el('div', {}, m));
}

function updateVolumeRange(): void {
  const s = fieldScale[settings.volumeChannel];
  settings.volumeLo = volumeFrac.lo * s;
  settings.volumeHi = Math.max(volumeFrac.hi, volumeFrac.lo + 0.01) * s;
}

function setChannel(c: VolumeChannel): void {
  settings.volumeChannel = c;
  if (ui?.channel) ui.channel.value = String(c);
}

function requestRebuild(): void {
  const run = async () => {
    try {
      await rebuild();
    } catch (e) {
      $('warnings').replaceChildren(el('div', {}, e instanceof Error ? e.message : String(e)));
    }
  };
  busy = (busy ?? Promise.resolve()).then(run);
}

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------

const ui = {} as {
  re: HTMLInputElement;
  u: HTMLInputElement;
  play: HTMLButtonElement;
  channel: HTMLSelectElement;
};

function buildUi(): void {
  const root = $('controls');

  const sim0 = section(root, 'Simulation');
  const sources: { value: SourceKey; label: string }[] = [
    ...PRESETS.map((p) => ({ value: `preset:${p.id}` as SourceKey, label: p.label })),
    ...FILES.map((f) => ({ value: `file:${f.file}` as SourceKey, label: f.label })),
  ];
  const srcSelect = select(sim0, 'Problem', sources, state.source, async (v) => {
    state.source = v;
    await applySourceDefaults();
    requestRebuild();
  });
  const fileInput = el('input', { type: 'file', accept: '.txt,text/plain' });
  fileInput.addEventListener('change', async () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    state.upload = { name: file.name, text: await file.text() };
    if (![...srcSelect.options].some((o) => o.value === 'upload')) srcSelect.append(el('option', { value: 'upload' }, 'Uploaded file'));
    srcSelect.value = 'upload';
    state.source = 'upload';
    try {
      await applySourceDefaults();
      requestRebuild();
    } catch (e) {
      $('warnings').replaceChildren(el('div', {}, `Could not read file: ${e instanceof Error ? e.message : e}`));
    }
  });
  sim0.append(el('label', { class: 'row', title: 'A problem file in the format of the 2D reference code (2D files are extruded along z)' }, el('span', {}, 'Load file'), fileInput));

  const memLabel = () => {
    const ratio = state.source === 'preset:cavity' ? 1 : 2.5;
    const mb = gpuBytesFor(Math.round(state.res * ratio), state.res, state.res) / 2 ** 20;
    return `${state.res} · ${mb.toFixed(0)} MiB`;
  };
  slider(sim0, 'Resolution', { min: 24, max: 192, step: 8, value: state.res, format: memLabel, title: 'Cells across the height of the domain' }, (v) => {
    state.res = v;
  });
  ui.re = numberField(sim0, 'Reynolds', { min: 1, max: 100000, step: 10, value: state.reynolds, title: 'Based on the height of the fluid region and the mean inlet (or lid) velocity' });
  ui.u = numberField(sim0, 'Velocity U', { min: 0.005, max: 0.3, step: 0.005, value: state.u, title: 'Peak inlet / lid velocity in lattice units (keep ≤ 0.15)' });
  const apply = () => {
    state.reynolds = Math.max(1, Number(ui.re.value) || state.reynolds);
    state.u = Math.min(0.3, Math.max(0.001, Number(ui.u.value) || state.u));
    requestRebuild();
  };
  ui.re.addEventListener('change', apply);
  ui.u.addEventListener('change', apply);
  slider(sim0, 'Steps / frame', { min: 1, max: MAX_STEPS_PER_SUBMIT, step: 1, value: state.stepsPerFrame }, (v) => {
    state.stepsPerFrame = v;
  });
  select<Collision>(
    sim0,
    'Collision',
    [
      { value: 'regularized', label: 'Regularized BGK' },
      { value: 'trt', label: 'TRT (2D reference)' },
    ],
    state.collision,
    (v) => {
      state.collision = v;
      requestRebuild();
    },
  );
  const lesBox = checkbox(sim0, 'Turbulence model (Smagorinsky LES)', state.les, (v) => {
    state.les = v;
    requestRebuild();
  });
  lesBox.parentElement!.title =
    'Adds subgrid eddy viscosity where the flow is under-resolved, which keeps high-Re runs stable.';
  const btns = el('div', { class: 'buttons' });
  ui.play = button(btns, 'Pause', () => {
    state.running = !state.running;
    ui.play.textContent = state.running ? 'Pause' : 'Play';
  });
  button(btns, 'Step', () => {
    state.running = false;
    ui.play.textContent = 'Play';
    state.singleStep = true;
  });
  const reset = button(btns, 'Reset', apply, 'Rebuild the problem with the current settings');
  reset.classList.add('primary');
  sim0.append(btns);

  const vol = section(root, 'Volume');
  checkbox(vol, 'Show volume', settings.showVolume, (v) => (settings.showVolume = v));
  ui.channel = select(
    vol,
    'Field',
    [
      { value: '2', label: 'Q-criterion (vortices)' },
      { value: '1', label: 'Vorticity |ω|' },
      { value: '0', label: 'Speed |u|' },
    ],
    String(settings.volumeChannel),
    (v) => {
      settings.volumeChannel = Number(v) as VolumeChannel;
      updateVolumeRange();
    },
  );
  slider(vol, 'Low', { min: 0, max: 1, step: 0.01, value: volumeFrac.lo, format: (v) => v.toFixed(2) }, (v) => {
    volumeFrac.lo = v;
    updateVolumeRange();
  });
  slider(vol, 'High', { min: 0.02, max: 2, step: 0.01, value: volumeFrac.hi, format: (v) => v.toFixed(2) }, (v) => {
    volumeFrac.hi = v;
    updateVolumeRange();
  });
  slider(vol, 'Opacity', { min: 0, max: 4, step: 0.05, value: settings.volumeOpacity, format: (v) => v.toFixed(2) }, (v) => (settings.volumeOpacity = v));
  slider(vol, 'Quality', { min: 0.5, max: 4, step: 0.25, value: settings.volumeQuality, format: (v) => `${v}×`, title: 'Samples per voxel along each ray' }, (v) => (settings.volumeQuality = v));
  select(
    vol,
    'Colormap',
    [
      { value: '0', label: 'Turbo' },
      { value: '1', label: 'Inferno' },
      { value: '2', label: 'Viridis' },
    ],
    String(settings.colormap),
    (v) => (settings.colormap = Number(v) as 0 | 1 | 2),
  );

  const geo = section(root, 'Obstacle & domain');
  checkbox(geo, 'Show obstacle surface', settings.showSurface, (v) => (settings.showSurface = v));
  checkbox(geo, 'Show domain box', settings.showBox, (v) => (settings.showBox = v));
  geo.append(el('p', { class: 'note' }, 'Green edges mark the inlet, orange edges the moving lid.'));

  const part = section(root, 'Particles');
  checkbox(part, 'Show particles', settings.showParticles, (v) => (settings.showParticles = v));
  slider(part, 'Count', { min: 500, max: 50000, step: 500, value: settings.particleCount }, (v) => {
    settings.particleCount = v;
    renderer.configureParticles(settings);
  });
  slider(part, 'Trail length', { min: 2, max: 96, step: 1, value: settings.trailLength }, (v) => {
    settings.trailLength = v;
    renderer.configureParticles(settings);
  });
  slider(part, 'Width (px)', { min: 0.5, max: 5, step: 0.1, value: settings.trailWidth, format: (v) => v.toFixed(1) }, (v) => (settings.trailWidth = v));
  slider(part, 'Opacity', { min: 0.05, max: 1, step: 0.05, value: settings.trailAlpha, format: (v) => v.toFixed(2) }, (v) => (settings.trailAlpha = v));
  const pb = el('div', { class: 'buttons' });
  button(pb, 'Respawn particles', () => renderer.resetParticles());
  part.append(pb);

  const help = section(root, 'Help', false);
  help.append(
    el('p', { class: 'note' }, 'Drag to orbit, right-drag or shift-drag to pan, wheel or pinch to zoom.'),
    el('p', { class: 'note' }, 'Resolution, Reynolds and U take effect on Reset. Re is based on the duct height and mean inlet velocity, as in the 2D reference code.'),
    el('p', { class: 'note' }, 'Problem files use the 2D reference format: type (1 cavity, 2 channel, 3 oscillating ball), grid size (2 or 3 numbers), "Re steps U", then one obstacle cell per line.'),
  );
}

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------

let lastTime = performance.now();
let fpsAvg = 0;
let mlupsAvg = 0;
let frameNo = 0;
let gpuIdle = true;
let shownDiverged = false;

function frame(now: number): void {
  requestAnimationFrame(frame);
  const dt = Math.max(1e-3, (now - lastTime) / 1000);
  lastTime = now;
  frameNo++;
  if (!sim) return;

  let steps = 0;
  // Back-pressure: only queue new simulation work when the GPU has caught up.
  if (gpuIdle && sim.healthy) {
    steps = state.running ? state.stepsPerFrame : state.singleStep ? 1 : 0;
    state.singleStep = false;
    if (steps > 0) {
      sim.run(steps, { forces: frameNo % 4 === 0 });
      gpuIdle = false;
      gpu.device.queue
        .onSubmittedWorkDone()
        .catch((e) => console.warn('onSubmittedWorkDone failed', e))
        .finally(() => (gpuIdle = true));
    }
  }
  const panel = $('panel');
  const panelRight = window.innerWidth > 700 ? panel.offsetLeft + panel.offsetWidth : 0;
  renderer.shiftX = panelRight / window.innerWidth;
  renderer.render(camera, settings, steps);
  if (frameNo % 30 === 0) sim.checkHealth();
  if (!sim.healthy && !shownDiverged) {
    shownDiverged = true;
    showWarnings();
  }

  const f = sim.takeForce();
  if (f && sim.healthy && Number.isFinite(f.fx)) {
    const p = sim.params;
    // Reference: the approach velocity on the duct axis (peak inlet velocity).
    const uRef = rampedVelocity(p.uMax, p.sigma, f.step);
    if (uRef > 0.3 * p.uMax) {
      const k = 2 / (uRef * uRef * sim.frontalArea);
      chart.push(f.step, [f.fx * k, f.fy * k, f.fz * k]);
    }
  }

  fpsAvg = fpsAvg * 0.95 + (1 / dt) * 0.05;
  mlupsAvg = mlupsAvg * 0.95 + ((steps * sim.n) / dt / 1e6) * 0.05;
  if (frameNo % 10 === 0) {
    const { nx, ny, nz } = sim.problem;
    const p = sim.params;
    $('stats').textContent =
      `${sim.problem.name}\n` +
      `grid ${nx}×${ny}×${nz} = ${(sim.n / 1e6).toFixed(2)} M cells\n` +
      `step ${sim.step}   ${fpsAvg.toFixed(0)} fps   ~${mlupsAvg.toFixed(0)} MLUPS\n` +
      `Re ${sim.problem.reynolds}   U ${p.uMax}   τ ${p.tau.toFixed(4)}   Ma ${p.mach.toFixed(2)}${p.smagorinsky ? `   LES Cs ${p.smagorinsky}` : ""}\n` +
      `collision: ${p.collision === 'trt' ? 'TRT' : 'regularized BGK'}`;
  }
}

async function main(): Promise<void> {
  try {
    gpu = await initGpu();
  } catch (e) {
    fatal(e instanceof WebGpuUnavailableError ? e.message : `WebGPU initialisation failed: ${e}`);
    return;
  }
  gpu.device.addEventListener('uncapturederror', (e) => {
    console.error((e as GPUUncapturedErrorEvent).error.message);
  });
  gpu.device.lost.then((info) => {
    if (info.reason !== 'destroyed') fatal(`The GPU device was lost: ${info.message}. Reload the page.`);
  });
  const canvas = $('view') as HTMLCanvasElement;
  renderer = new Renderer(gpu.device, canvas);
  camera = new OrbitCamera(canvas);
  chart = new ForceChart($('chart') as HTMLCanvasElement, [
    { label: 'Cd', color: '#ff7a59' },
    { label: 'Cl', color: '#5ec8a0' },
    { label: 'Cz', color: '#7aa2ff' },
  ]);
  // Allow deep links such as ?problem=preset:cavity&res=48
  const q = new URLSearchParams(location.search);
  const qp = q.get('problem') as SourceKey | null;
  if (qp && (qp.startsWith('preset:') || qp.startsWith('file:'))) state.source = qp;
  if (q.get('res')) state.res = Math.max(16, Math.min(256, Number(q.get('res')) || state.res));
  if (q.get('steps')) state.stepsPerFrame = Math.max(1, Math.min(MAX_STEPS_PER_SUBMIT, Number(q.get('steps')) || 16));
  if (q.get('les') === '0') state.les = false;
  if (q.get('collision') === 'trt') state.collision = 'trt';
  if (q.get('particles')) settings.particleCount = Math.max(64, Number(q.get('particles')) || settings.particleCount);
  if (q.get('field')) settings.volumeChannel = (Math.max(0, Math.min(2, Number(q.get('field')))) || 0) as VolumeChannel;
  buildUi();
  await applySourceDefaults();
  if (q.get('re')) ui.re.value = q.get('re')!;
  if (q.get('u')) ui.u.value = q.get('u')!;
  state.reynolds = Number(ui.re.value);
  state.u = Number(ui.u.value);
  (document.querySelector('#controls select') as HTMLSelectElement).value = state.source;

  try {
    await rebuild();
  } catch (e) {
    fatal(e instanceof Error ? e.message : String(e));
    return;
  }
  // Exposed for automated screenshots / debugging.
  (window as unknown as Record<string, unknown>).__lbm = { get sim() { return sim; }, get chart() { return chart; }, state, settings, camera };
  requestAnimationFrame(frame);
}

main();
