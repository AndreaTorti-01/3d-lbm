// Shared by all render shaders.
//
// World space: the domain is a box centred on the origin whose longest side
// is 1. Cell centre p (integer cell coordinates) maps to
//   world = (p + 0.5) / maxDim - boxHalf,
// and to texture coordinates uvw = (p + 0.5) / dims.

struct View {
  viewProj: mat4x4f,
  invViewProj: mat4x4f,
  eye: vec4f,
  boxHalf: vec4f,   // xyz: half extents, w: maxDim
  dims: vec4f,      // xyz: nx, ny, nz, w: frame counter
  viewport: vec4f,  // width, height, 1/width, 1/height
  volume: vec4f,    // x: channel (0 speed, 1 vorticity, 2 Q), y: lo, z: hi, w: opacity
  options: vec4f,   // x: colormap, y: surface on, z: volume quality (samples per voxel), w: trail width px
  surfaceColor: vec4f,
};

@group(0) @binding(0) var<uniform> view: View;

fn worldToUvw(p: vec3f) -> vec3f {
  return (p + view.boxHalf.xyz) / (2.0 * view.boxHalf.xyz);
}

fn cellToWorld(c: vec3f) -> vec3f {
  return (c + 0.5) / view.boxHalf.w - view.boxHalf.xyz;
}

// Ray through a pixel, from the near plane.
struct Ray { origin: vec3f, dir: vec3f };

fn pixelRay(fragCoord: vec2f) -> Ray {
  let ndc = vec2f(fragCoord.x * view.viewport.z * 2.0 - 1.0, 1.0 - fragCoord.y * view.viewport.w * 2.0);
  let pNear = view.invViewProj * vec4f(ndc, 0.0, 1.0);
  let pFar = view.invViewProj * vec4f(ndc, 1.0, 1.0);
  let a = pNear.xyz / pNear.w;
  let b = pFar.xyz / pFar.w;
  return Ray(a, normalize(b - a));
}

// Slab test against the domain box; returns (tEnter, tExit), empty if x > y.
fn intersectBox(r: Ray) -> vec2f {
  let inv = 1.0 / r.dir;
  let t0 = (-view.boxHalf.xyz - r.origin) * inv;
  let t1 = (view.boxHalf.xyz - r.origin) * inv;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  return vec2f(max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), min(min(tmax.x, tmax.y), tmax.z));
}

fn depthOf(p: vec3f) -> f32 {
  let c = view.viewProj * vec4f(p, 1.0);
  return c.z / c.w;
}

// Polynomial fits of common colormaps (t in [0, 1]).
fn viridis(t: f32) -> vec3f {
  let c0 = vec3f(0.2777273272234177, 0.005407344544966578, 0.3340998053353061);
  let c1 = vec3f(0.1050930431085774, 1.404613529898575, 1.384590162594685);
  let c2 = vec3f(-0.3308618287255563, 0.214847559468213, 0.09509516302823659);
  let c3 = vec3f(-4.634230498983486, -5.799100973351585, -19.33244095627987);
  let c4 = vec3f(6.228269936347081, 14.17993336680509, 56.69055260068105);
  let c5 = vec3f(4.776384997670288, -13.74514537774601, -65.35303263337234);
  let c6 = vec3f(-5.435455855934631, 4.645852612178535, 26.3124352495832);
  return c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6)))));
}

fn inferno(t: f32) -> vec3f {
  let c0 = vec3f(0.0002189403691192265, 0.001651004631001012, -0.01948089843709184);
  let c1 = vec3f(0.1065134194856116, 0.5639564367884091, 3.932712388889277);
  let c2 = vec3f(11.60249308247187, -3.972853965665698, -15.9423941062914);
  let c3 = vec3f(-41.70399613139459, 17.43639888205313, 44.35414519872813);
  let c4 = vec3f(77.162935699427, -33.40235894210092, -81.80730925738993);
  let c5 = vec3f(-71.31942824499214, 32.62606426397723, 73.20951985803202);
  let c6 = vec3f(25.13112622477341, -12.24266895238567, -23.07032500287172);
  return c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6)))));
}

fn turbo(t: f32) -> vec3f {
  let r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  let g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  let b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  return vec3f(r, g, b);
}

fn colormap(t: f32) -> vec3f {
  let x = clamp(t, 0.0, 1.0);
  let m = u32(view.options.x);
  var c: vec3f;
  if (m == 0u) { c = turbo(x); } else if (m == 1u) { c = inferno(x); } else { c = viridis(x); }
  return clamp(c, vec3f(0.0), vec3f(1.0));
}

fn hash(p: vec2f) -> f32 {
  let q = fract(p * vec2f(0.1031, 0.1030));
  let r = q + dot(q, q.yx + 33.33);
  return fract((r.x + r.y) * r.x);
}

struct FullscreenOut { @builtin(position) pos: vec4f };

@vertex
fn fullscreenVs(@builtin(vertex_index) vi: u32) -> FullscreenOut {
  let uv = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  return FullscreenOut(vec4f(uv * 2.0 - 1.0, 0.0, 1.0));
}
