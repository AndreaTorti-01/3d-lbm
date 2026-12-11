// Volume rendering: front-to-back emission/absorption ray-march of the
// selected scalar, stopped at the opaque geometry drawn in the first pass.

@group(0) @binding(1) var scalarTex: texture_3d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var depthTex: texture_depth_2d;

fn scalarAt(p: vec3f) -> f32 {
  let s = textureSampleLevel(scalarTex, linearSampler, worldToUvw(p), 0.0);
  let c = u32(view.volume.x);
  if (c == 0u) { return s.x; }
  if (c == 1u) { return s.y; }
  return s.z;
}

@fragment
fn volumeFs(@builtin(position) fragCoord: vec4f) -> @location(0) vec4f {
  let ray = pixelRay(fragCoord.xy);
  var span = intersectBox(ray);
  if (span.x >= span.y || view.volume.w <= 0.0) { discard; }

  // Stop at opaque geometry (obstacle surface, box lines).
  let d = textureLoad(depthTex, vec2i(fragCoord.xy), 0);
  if (d < 1.0) {
    let ndc = vec2f(fragCoord.x * view.viewport.z * 2.0 - 1.0, 1.0 - fragCoord.y * view.viewport.w * 2.0);
    let q = view.invViewProj * vec4f(ndc, d, 1.0);
    span.y = min(span.y, dot(q.xyz / q.w - ray.origin, ray.dir));
  }

  let voxel = 1.0 / view.boxHalf.w;
  let dt = voxel / max(view.options.z, 0.25);
  let jitter = hash(fragCoord.xy + fract(view.dims.w * 0.618034) * 117.0);
  var t = span.x + jitter * dt;
  var acc = vec4f(0.0);
  let lo = view.volume.y;
  let range = max(view.volume.z - lo, 1e-9);
  // Opacity per voxel length, so the image does not depend on the sampling rate.
  let density = view.volume.w * (dt / voxel);
  for (var k = 0; k < 4096; k++) {
    if (t >= span.y || acc.a > 0.985) { break; }
    let v = (scalarAt(ray.origin + ray.dir * t) - lo) / range;
    if (v > 0.0) {
      let x = min(v, 1.0);
      let a = 1.0 - exp(-density * x * x * 0.6);
      let c = colormap(x);
      acc += vec4f(c * a, a) * (1.0 - acc.a);
    }
    t += dt;
  }
  if (acc.a <= 0.0) { discard; }
  return acc;
}
