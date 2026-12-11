/**
 * WGSL source for the simulation kernels. The D3Q19 loops are unrolled here
 * from the TypeScript constants in `lbm/d3q19.ts`, so the CPU reference and
 * the shaders always share one velocity set.
 */
import { CX, CY, CZ, OPP, Q, W } from '../../lbm/d3q19';
import { LAMBDA_TRT } from '../../lbm/params';
import { FLAG } from '../../lbm/problems';

/** Byte stride between per-step uniform blocks (minUniformBufferOffsetAlignment). */
export const UNIFORM_STRIDE = 256;
/** Size of the StepUniforms struct in bytes. */
export const UNIFORM_SIZE = 64;
export const WORKGROUP = 64;

const qs = Array.from({ length: Q }, (_, q) => q);
const num = (v: number) => (Number.isInteger(v) ? `${v}.0` : `${v}`);

/** c_q . (ax, ay, az) as a WGSL expression, or null when it is identically zero. */
function cdot(q: number, ax: string, ay: string, az: string): string | null {
  const terms: string[] = [];
  const add = (c: number, a: string) => {
    if (c === 1) terms.push(`+${a}`);
    else if (c === -1) terms.push(`-${a}`);
  };
  add(CX[q], ax);
  add(CY[q], ay);
  add(CZ[q], az);
  if (terms.length === 0) return null;
  const s = terms.join(' ');
  return `(${s.startsWith('+') ? s.slice(1) : s})`;
}

/** Equilibrium for direction q, assuming `usq = 1.5 u.u` is in scope. */
function feqExpr(q: number, rho: string, ux: string, uy: string, uz: string): string {
  const cu = cdot(q, ux, uy, uz);
  const w = num(W[q]);
  if (!cu) return `${w} * ${rho} * (1.0 - usq)`;
  return `${w} * ${rho} * (1.0 + 3.0 * ${cu} + 4.5 * ${cu} * ${cu} - usq)`;
}

const COMMON = /* wgsl */ `
const FLUID: u32 = ${FLAG.FLUID}u;
const WALL: u32 = ${FLAG.WALL}u;
const LID: u32 = ${FLAG.LID}u;
const OBSTACLE: u32 = ${FLAG.OBSTACLE}u;
const INLET: u32 = ${FLAG.INLET}u;
const OUTLET: u32 = ${FLAG.OUTLET}u;

struct StepUniforms {
  nx: u32, ny: u32, nz: u32, n: u32,
  omegaPlus: f32, omegaMinus: f32, uNow: f32, obsVy: f32,
  sphere: vec4f,      // centre xyz, radius
  movingSphere: u32, step: u32, les: f32,  // les = 18 Cs^2 (0: off)
  regularized: u32,                          // 1: regularized BGK, 0: TRT
};

fn isSolid(f: u32) -> bool { return f >= WALL && f <= OBSTACLE; }
`;

/** Sum density and momentum of the populations f0..f18 already in scope. */
function momentsCode(prefix: string): string {
  const rho = qs.map((q) => `${prefix}${q}`).join(' + ');
  const comp = (c: readonly number[]) =>
    qs
      .filter((q) => c[q] !== 0)
      .map((q) => `${c[q] > 0 ? '+' : '-'} ${prefix}${q}`)
      .join(' ')
      .replace(/^\+ /, '');
  return `
  let rho_${prefix} = ${rho};
  let ux_${prefix} = (${comp(CX)}) / rho_${prefix};
  let uy_${prefix} = (${comp(CY)}) / rho_${prefix};
  let uz_${prefix} = (${comp(CZ)}) / rho_${prefix};`;
}

/** Non-equilibrium momentum flux Pi (assigned to the vars pxx..pyz) from f1..f18 and rho_f, u_f. */
function piCode(): string {
  const comps: [string, readonly number[], readonly number[]][] = [
    ['xx', CX, CX],
    ['yy', CY, CY],
    ['zz', CZ, CZ],
    ['xy', CX, CY],
    ['xz', CX, CZ],
    ['yz', CY, CZ],
  ];
  const lines = qs
    .filter((q) => q > 0)
    .map((q) => `    let d${q} = f${q} - (${feqExpr(q, 'rho_f', 'ux_f', 'uy_f', 'uz_f')});`);
  for (const [name, a, b] of comps) {
    const terms = qs
      .filter((q) => q > 0 && a[q] * b[q] !== 0)
      .map((q) => `${a[q] * b[q] > 0 ? '+' : '-'} d${q}`)
      .join(' ')
      .replace(/^\+ /, '');
    lines.push(`    p${name} = ${terms};`);
  }
  return lines.join('\n');
}

function regularizedCode(): string {
  return qs
    .map((q) => {
      const [cx, cy, cz] = [CX[q], CY[q], CZ[q]];
      const terms: string[] = [];
      const add = (coef: number, v: string) => {
        if (coef !== 0) terms.push(`${coef > 0 ? '+' : '-'} ${Math.abs(coef) === 1 ? '' : `${num(Math.abs(coef))} * `}${v}`);
      };
      add(cx * cx, 'pxx');
      add(cy * cy, 'pyy');
      add(cz * cz, 'pzz');
      add(2 * cx * cy, 'pxy');
      add(2 * cx * cz, 'pxz');
      add(2 * cy * cz, 'pyz');
      const cc = terms.length ? terms.join(' ').replace(/^\+ /, '') : '0.0';
      return `    fDst[${q}u * n + i] = ${feqExpr(q, 'rho_f', 'ux_f', 'uy_f', 'uz_f')} + k * ${num(W[q])} * ((${cc}) - tr);`;
    })
    .join('\n');
}

export function lbmShader(): string {
  const readNeighbour = (prefix: string, idx: string) =>
    qs.map((q) => `  let ${prefix}${q} = fSrc[${q}u * n + ${idx}];`).join('\n');

  const pull = qs
    .map((q) => {
      const o = OPP[q];
      const off = `${-CX[q]} + ${-CY[q]} * sy + ${-CZ[q]} * sz`;
      const lid = CX[q] !== 0 ? ` + select(0.0, ${num(6 * W[q] * CX[q])} * u.uNow, sf == LID)` : '';
      const obs = CY[q] !== 0 ? ` + select(0.0, ${num(6 * W[q] * CY[q])} * u.obsVy, sf == OBSTACLE)` : '';
      if (q === 0) return `  let f0 = fSrc[i];`;
      return `  var f${q}: f32;
  {
    let s = u32(ii + ${off});
    let sf = flags[s];
    if (isSolid(sf)) { f${q} = fSrc[${o}u * n + i]${lid}${obs}; } else { f${q} = fSrc[${q}u * n + s]; }
  }`;
    })
    .join('\n');

  const collide = [`  fDst[i] = f0 - op * (f0 - (${feqExpr(0, 'rho_f', 'ux_f', 'uy_f', 'uz_f')}));`];
  for (let q = 1; q < Q; q += 2) {
    const o = q + 1;
    collide.push(`  {
    let eq = ${feqExpr(q, 'rho_f', 'ux_f', 'uy_f', 'uz_f')};
    let eo = ${feqExpr(o, 'rho_f', 'ux_f', 'uy_f', 'uz_f')};
    let dp = op * 0.5 * ((f${q} + f${o}) - (eq + eo));
    let dm = om * 0.5 * ((f${q} - f${o}) - (eq - eo));
    fDst[${q}u * n + i] = f${q} - dp - dm;
    fDst[${o}u * n + i] = f${o} - dp + dm;
  }`);
  }

  return /* wgsl */ `${COMMON}
@group(0) @binding(0) var<uniform> u: StepUniforms;
@group(0) @binding(1) var<storage, read> flags: array<u32>;
@group(0) @binding(2) var<storage, read> fSrc: array<f32>;
@group(0) @binding(3) var<storage, read_write> fDst: array<f32>;

fn inletProfile(y: u32, z: u32) -> f32 {
  let yp = (f32(y) - 0.5) / f32(u.ny - 2u);
  let zp = (f32(z) - 0.5) / f32(u.nz - 2u);
  return max(16.0 * yp * (1.0 - yp) * zp * (1.0 - zp), 0.0);
}

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let plane = u.nx * u.ny;
  if (gid.x >= plane) { return; }
  let i = gid.x + gid.y * plane;
  let flag = flags[i];
  if (isSolid(flag)) { return; }
  let n = u.n;
  let y = gid.x / u.nx;
  let z = gid.y;

  if (flag == INLET) {
    // Velocity inlet with non-equilibrium extrapolation from the downstream neighbour.
    let j = i + 1u;
${readNeighbour('g', 'j')}
${momentsCode('g')}
    let ux = u.uNow * inletProfile(y, z);
    let usqIn = 1.5 * ux * ux;
    let usq = 1.5 * (ux_g * ux_g + uy_g * uy_g + uz_g * uz_g);
${qs
  .map(
    (q) =>
      `    fDst[${q}u * n + i] = g${q} + (${feqExpr(q, 'rho_g', 'ux', '0.0', '0.0').replace('usq', 'usqIn')}) - (${feqExpr(q, 'rho_g', 'ux_g', 'uy_g', 'uz_g')});`,
  )
  .join('\n')}
    return;
  }

  if (flag == OUTLET) {
    let j = i - 1u;
${readNeighbour('g', 'j')}
${momentsCode('g')}
    let usq = 1.5 * (ux_g * ux_g + uy_g * uy_g + uz_g * uz_g);
${qs
  .map(
    (q) =>
      `    fDst[${q}u * n + i] = g${q} + (${feqExpr(q, '1.0', 'ux_g', 'uy_g', 'uz_g')}) - (${feqExpr(q, 'rho_g', 'ux_g', 'uy_g', 'uz_g')});`,
  )
  .join('\n')}
    return;
  }

  let ii = i32(i);
  let sy = i32(u.nx);
  let sz = i32(plane);
${pull}
${momentsCode('f')}
  let usq = 1.5 * (ux_f * ux_f + uy_f * uy_f + uz_f * uz_f);
  var op = u.omegaPlus;
  var om = u.omegaMinus;
  var pxx = 0.0; var pyy = 0.0; var pzz = 0.0; var pxy = 0.0; var pxz = 0.0; var pyz = 0.0;
  if (u.les > 0.0 || u.regularized == 1u) {
${piCode()}
  }
  if (u.les > 0.0) {
    // Smagorinsky: relaxation time from the non-equilibrium momentum flux.
    let piNorm = sqrt(2.0 * (pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz)));
    let tau0 = 1.0 / u.omegaPlus;
    let tau = 0.5 * (tau0 + sqrt(tau0 * tau0 + u.les * piNorm / rho_f));
    op = 1.0 / tau;
    om = 1.0 / (${num(LAMBDA_TRT)} / (tau - 0.5) + 0.5);
  }
  if (u.regularized == 1u) {
    // Regularized BGK: f = feq + (1 - omega) w/(2 cs^4) (c c - cs^2 I) : Pi.
    let tr = (pxx + pyy + pzz) / 3.0;
    let k = (1.0 - op) * 4.5;
${regularizedCode()}
    return;
  }
${collide.join('\n')}
}
`;
}

/** Re-voxelise the oscillating sphere; cells it uncovers are refilled at equilibrium. */
export function obstacleShader(): string {
  return /* wgsl */ `${COMMON}
@group(0) @binding(0) var<uniform> u: StepUniforms;
@group(0) @binding(1) var<storage, read_write> flags: array<u32>;
@group(0) @binding(2) var<storage, read_write> f: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let plane = u.nx * u.ny;
  if (gid.x >= plane) { return; }
  let i = gid.x + gid.y * plane;
  let flag = flags[i];
  if (flag != FLUID && flag != OBSTACLE) { return; }
  let p = vec3f(f32(gid.x % u.nx), f32(gid.x / u.nx), f32(gid.y));
  let d = p - u.sphere.xyz;
  if (dot(d, d) < u.sphere.w * u.sphere.w) {
    flags[i] = OBSTACLE;
  } else if (flag == OBSTACLE) {
    flags[i] = FLUID;
    let n = u.n;
    let usq = 1.5 * u.obsVy * u.obsVy;
${qs.map((q) => `    f[${q}u * n + i] = ${feqExpr(q, '1.0', '0.0', 'u.obsVy', '0.0')};`).join('\n')}
  }
}
`;
}

/** Writes (ux, uy, uz, rho) of every cell into a 3D texture for rendering. */
export function macroShader(): string {
  return /* wgsl */ `${COMMON}
@group(0) @binding(0) var<uniform> u: StepUniforms;
@group(0) @binding(1) var<storage, read> flags: array<u32>;
@group(0) @binding(2) var<storage, read> fSrc: array<f32>;
@group(0) @binding(3) var velTex: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let plane = u.nx * u.ny;
  if (gid.x >= plane) { return; }
  let i = gid.x + gid.y * plane;
  let coord = vec3u(gid.x % u.nx, gid.x / u.nx, gid.y);
  let flag = flags[i];
  if (isSolid(flag)) {
    let v = select(0.0, u.obsVy, flag == OBSTACLE);
    textureStore(velTex, coord, vec4f(0.0, v, 0.0, 1.0));
    return;
  }
  let n = u.n;
${qs.map((q) => `  let g${q} = fSrc[${q}u * n + i];`).join('\n')}
${momentsCode('g')}
  textureStore(velTex, coord, vec4f(ux_g, uy_g, uz_g, rho_g));
}
`;
}

/**
 * Derived scalars for the renderer: speed, vorticity magnitude, Q-criterion
 * and an obstacle indicator (walls are left out so the domain can be seen).
 */
export function derivedShader(): string {
  return /* wgsl */ `${COMMON}
@group(0) @binding(0) var<uniform> u: StepUniforms;
@group(0) @binding(1) var<storage, read> flags: array<u32>;
@group(0) @binding(2) var velTex: texture_3d<f32>;
@group(0) @binding(3) var scalarTex: texture_storage_3d<rgba16float, write>;

fn vel(p: vec3i) -> vec3f {
  let c = clamp(p, vec3i(0), vec3i(i32(u.nx) - 1, i32(u.ny) - 1, i32(u.nz) - 1));
  return textureLoad(velTex, c, 0).xyz;
}

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let plane = u.nx * u.ny;
  if (gid.x >= plane) { return; }
  let i = gid.x + gid.y * plane;
  let p = vec3i(i32(gid.x % u.nx), i32(gid.x / u.nx), i32(gid.y));
  let flag = flags[i];
  let solid = select(0.0, 1.0, flag == OBSTACLE);
  if (isSolid(flag)) {
    textureStore(scalarTex, p, vec4f(0.0, 0.0, 0.0, solid));
    return;
  }
  let dx = 0.5 * (vel(p + vec3i(1, 0, 0)) - vel(p - vec3i(1, 0, 0)));
  let dy = 0.5 * (vel(p + vec3i(0, 1, 0)) - vel(p - vec3i(0, 1, 0)));
  let dz = 0.5 * (vel(p + vec3i(0, 0, 1)) - vel(p - vec3i(0, 0, 1)));
  // Velocity gradient J[a][b] = d u_a / d x_b; columns are dx, dy, dz.
  let J = mat3x3f(dx, dy, dz);
  let w = vec3f(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
  // Q = 0.5 (|Omega|^2 - |S|^2) = -0.5 tr(J J)
  let JJ = J * J;
  let q = -0.5 * (JJ[0][0] + JJ[1][1] + JJ[2][2]);
  textureStore(scalarTex, p, vec4f(length(vel(p)), length(w), q, solid));
}
`;
}

/**
 * Momentum-exchange force on the obstacle, first pass: every workgroup
 * reduces its cells' contributions into one partial sum.
 */
export function forceShader(): string {
  const terms = qs
    .filter((q) => q > 0)
    .map((q) => {
      const off = `${CX[q]} + ${CY[q]} * sy + ${CZ[q]} * sz`;
      const corr = CY[q] !== 0 ? ` - ${num(6 * W[q] * CY[q])} * u.obsVy` : '';
      return `  if (flags[u32(ii + ${off})] == OBSTACLE) { acc += vec3f(${CX[q]}.0, ${CY[q]}.0, ${CZ[q]}.0) * (2.0 * fSrc[${q}u * n + i]${corr}); }`;
    })
    .join('\n');
  return /* wgsl */ `${COMMON}
@group(0) @binding(0) var<uniform> u: StepUniforms;
@group(0) @binding(1) var<storage, read> flags: array<u32>;
@group(0) @binding(2) var<storage, read> fSrc: array<f32>;
@group(0) @binding(3) var<storage, read_write> partials: array<vec4f>;

var<workgroup> scratch: array<vec3f, ${WORKGROUP}>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let plane = u.nx * u.ny;
  var acc = vec3f(0.0);
  if (gid.x < plane) {
    let i = gid.x + gid.y * plane;
    if (flags[i] == FLUID) {
      let n = u.n;
      let ii = i32(i);
      let sy = i32(u.nx);
      let sz = i32(plane);
${terms}
    }
  }
  scratch[li] = acc;
  workgroupBarrier();
  for (var s = ${WORKGROUP / 2}u; s > 0u; s = s >> 1u) {
    if (li < s) { scratch[li] += scratch[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u) { partials[wid.x + wid.y * nwg.x] = vec4f(scratch[0], 0.0); }
}
`;
}

/** Second pass: one workgroup sums all partials. */
export function reduceShader(): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> partials: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> result: vec4f;

var<workgroup> scratch: array<vec4f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var acc = vec4f(0.0);
  let count = arrayLength(&partials);
  for (var k = li; k < count; k += 256u) { acc += partials[k]; }
  scratch[li] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (li < s) { scratch[li] += scratch[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u) { result = scratch[0]; }
}
`;
}
