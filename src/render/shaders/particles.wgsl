// Tracer particles: RK2 advection through the trilinearly sampled velocity
// field, with a ring buffer of past positions drawn as screen-space ribbons.
// Positions are in cell coordinates; velocities in cells per time step.

struct ParticleParams {
  count: u32,
  trailLen: u32,
  head: u32,        // ring slot written this frame
  reset: u32,       // 1: respawn everything
  dt: f32,          // time steps advanced since the last update
  seed: f32,
  maxAge: f32,      // in time steps
  inletSpawn: u32,  // 1: spawn on the inlet plane (channel problems)
  dims: vec4f,
};

@group(0) @binding(0) var<uniform> pp: ParticleParams;
@group(0) @binding(1) var<storage, read_write> particles: array<vec4f>;  // xyz position, w age
@group(0) @binding(2) var<storage, read_write> trails: array<vec4f>;     // xyz position, w speed
@group(0) @binding(3) var velTex: texture_3d<f32>;
@group(0) @binding(4) var scalarTex: texture_3d<f32>;
@group(0) @binding(5) var linearSampler: sampler;

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

var<private> rngState: u32;

fn rand() -> f32 {
  rngState = pcg(rngState);
  return f32(rngState) / 4294967295.0;
}

fn sampleVel(p: vec3f) -> vec3f {
  return textureSampleLevel(velTex, linearSampler, (p + 0.5) / pp.dims.xyz, 0.0).xyz;
}

fn insideSolid(p: vec3f) -> bool {
  return textureSampleLevel(scalarTex, linearSampler, (p + 0.5) / pp.dims.xyz, 0.0).w > 0.5;
}

fn outside(p: vec3f) -> bool {
  let lo = vec3f(0.5);
  let hi = pp.dims.xyz - 1.5;
  return any(p < lo) || any(p > hi);
}

fn spawn() -> vec3f {
  let d = pp.dims.xyz;
  if (pp.inletSpawn == 1u) {
    return vec3f(1.0 + rand() * 2.0, 1.5 + rand() * (d.y - 4.0), 1.5 + rand() * (d.z - 4.0));
  }
  return vec3f(1.0 + rand() * (d.x - 3.0), 1.0 + rand() * (d.y - 3.0), 1.0 + rand() * (d.z - 3.0));
}

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (id >= pp.count) { return; }
  rngState = pcg(id * 9781u + u32(pp.seed * 1000003.0));
  var p = particles[id];
  var respawn = pp.reset == 1u;
  if (respawn) {
    // Fill the volume at start so the picture is not empty while the flow develops.
    let d = pp.dims.xyz;
    p = vec4f(1.0 + rand() * (d.x - 3.0), 1.0 + rand() * (d.y - 3.0), 1.0 + rand() * (d.z - 3.0), rand() * pp.maxAge);
    if (insideSolid(p.xyz)) { p = vec4f(spawn(), 0.0); }
  } else {
    let sub = u32(clamp(ceil(pp.dt / 3.0), 1.0, 24.0));
    let h = pp.dt / f32(sub);
    var x = p.xyz;
    for (var k = 0u; k < sub; k++) {
      let v1 = sampleVel(x);
      let v2 = sampleVel(x + 0.5 * h * v1);
      x += h * v2;
    }
    p = vec4f(x, p.w + pp.dt);
    if (outside(x) || insideSolid(x) || p.w > pp.maxAge) {
      p = vec4f(spawn(), 0.0);
      respawn = true;
    }
  }
  particles[id] = p;
  let speed = length(sampleVel(p.xyz));
  let base = id * pp.trailLen;
  if (respawn) {
    for (var k = 0u; k < pp.trailLen; k++) { trails[base + k] = vec4f(p.xyz, speed); }
  } else {
    trails[base + pp.head] = vec4f(p.xyz, speed);
  }
}
