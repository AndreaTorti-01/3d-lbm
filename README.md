# 3D Lattice Boltzmann in the browser

A 3D extension of the 2D C++/CUDA [Lattice-Boltzmann-Method](https://github.com/AndreaTorti-01/Lattice-Boltzmann-Method) solver. It is ported to **WebGPU compute shaders** and driven from TypeScript, with live volume rendering, a shaded obstacle surface and tracer particles on a canvas.

- **Lattice**: D3Q19, with pull streaming on ping-pong buffers in a structure-of-arrays layout. The WGSL loops are unrolled from the TypeScript constants.
- **Collision**: regularized BGK (default) or TRT with Λ = 1/4 as in the 2D code. An optional Smagorinsky LES model keeps high-Re runs stable.
- **Problems**:
  - lid-driven cavity
  - duct with obstacles (sphere, finite cylinder, cube, or any file in the 2D reference format, extruded along z)
  - oscillating sphere
- **Forces**: momentum exchange on the obstacle, shown live as Cd / Cl / Cz.
- **Rendering**:
  - ray-marched volume of speed, vorticity or Q-criterion
  - ray-marched obstacle isosurface
  - RK2-advected particle trails
  - orbit camera

## Running

You need Node 20+ and a browser with WebGPU: Chrome/Edge 113+, Safari 26+, or Firefox 141+ on Windows. The page must be served from `localhost` or over https.

```bash
npm install
```

```bash
npm run dev
```

Then open the printed URL. To produce a static build, which works from any static host (GitHub Pages, etc.):

```bash
npm run build
```

The output goes to `dist/`. Preview it with:

```bash
npm run preview
```

### Controls
- **Mouse**: drag to orbit, right-drag or shift-drag to pan, wheel to zoom. Touch: one finger orbits, pinch zooms.
- **When settings apply**: Resolution, Reynolds and U take effect on **Reset**. The collision operator and LES apply immediately, which rebuilds the problem.
- **Steps / frame**: trades simulation speed for frame rate.
- **Load file**: accepts a problem file in the reference format (see below).
- **Deep links**: settings can be set from the URL, e.g. `?problem=preset:cavity&res=48&steps=32`. Other keys:
  - `re` and `u`
  - `les=0` (disables LES)
  - `collision=trt`
  - `field=0|1|2` (speed, vorticity, Q-criterion)
  - `particles=N`
  - `problem=file:airfoil_01.txt`

### Problem files
These are the same text files as in the 2D project:

```
<type>              1 = lid-driven cavity, 2 = channel, 3 = oscillating ball
<nx> <ny> [<nz>]    2D files are extruded along z
<Re> <steps> <U>    steps is ignored: the browser runs until paused
<x> <y> [<z>]       one obstacle cell per line (2D files use matrix rows, y down)
```

2D files are rescaled so that their height matches the chosen resolution. Their obstacle spans part of the depth, so an airfoil becomes a finite wing with tip vortices.

## How it maps to the 2D reference code

| 2D C++/CUDA | 3D WebGPU |
|---|---|
| D2Q9 | D3Q19 |
| TRT, Λ = 1/4 | Regularized BGK by default; the same TRT is selectable |
| ν = U·ny/Re (×2/3 for the parabolic inlet) | ν = U·H/Re with H = ny − 2 (×4/9: mean of the 3D duct profile 16y′(1−y′)z′(1−z′)) |
| Start-up ramp U(1 − exp(−t²/2σ²)), σ = 10·ny | same |
| Zou-He walls / lid / inlet / outlet | Half-way bounce-back walls, moving-wall bounce-back lid, velocity inlet and pressure outlet using non-equilibrium extrapolation (Guo et al. 2002) |
| Push streaming (CUDA `step2`) | Pull streaming, fused with collision in one kernel |
| Momentum exchange, `atomicAdd`, adj = −2/0.04 | Momentum exchange with a two-pass workgroup reduction (WGSL has no float atomics). Coefficients use the centre-line inlet velocity and the projected frontal area |
| Oscillating ball (flagged as inaccurate) | Moving-wall bounce-back with the sphere velocity; uncovered cells are refilled at equilibrium |
| Text output + Python plots | Live rendering and chart |

Why these changes:
- **Zou-He**: in 3D, Zou-He needs separate formulas for 6 faces, 12 edges and 8 corners per boundary type. The bounce-back family plus extrapolation covers every case with one rule.
- **TRT → regularized BGK**: TRT (Λ = 1/4) diverged on coarse 3D grids at the moderate Reynolds numbers that make interesting wakes. A sphere at Re 300 on a 40×16×16 grid blew up after about 400 steps. Regularized BGK projects the non-equilibrium part onto the momentum-flux tensor, which removes the ghost modes behind that instability. The Smagorinsky model (Cs = 0.1) handles the rest. `tests/cpuSolver.test.ts` keeps both as regression tests.

## Layout

```
src/lbm/           physics, no GPU
  d3q19.ts         velocity set, equilibrium
  params.ts        Re → relaxation rates, LES helper, ramp
  problems.ts      presets, flag grid, reference-format parser
  cpuSolver.ts     plain TypeScript reference solver (tests / GPU check only)
src/gpu/
  shaders/lbm.ts   WGSL generators: LBM step, moving obstacle, macro/derived fields, forces
  simulation.ts    buffers, pipelines, per-step uniforms (dynamic offsets), force read-back
  context.ts       adapter/device setup
src/render/        camera, renderer, particles, WGSL render shaders
src/ui/            control helpers, force chart
src/main.ts        app wiring and main loop
src/check.ts       GPU-vs-CPU comparison page (check.html)
public/data/       problem files from the 2D project
```

## Testing

```bash
npm run typecheck
```

```bash
npm test
```

`npm test` runs the CPU-solver tests:
- lattice symmetries
- mass conservation
- cavity flow
- duct Poiseuille flow against the analytic series (within 1%)
- obstacle forces
- stability regressions
- parser cases

To check that the WGSL solver matches the CPU reference (max |Δf| ≈ 1e-6 on every problem type and collision variant), run:

```bash
npm run check:gpu
```

It drives `check.html` in headless Chromium with software WebGPU. It needs Playwright with Chromium installed globally or locally. You can also open `/check.html` in any WebGPU browser.

To take a headless screenshot after a given number of steps (slow with software rendering; use small grids):

```bash
npm run build
```

```bash
node scripts/screenshot.mjs out.png "problem=preset:sphere&res=32&steps=64" 2000 960 600
```
